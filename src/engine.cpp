#include <map>
#include "luna/engine.h"
#include "luna/embed.h"
#include "luna/gpu.h"
#include "luna/sysinfo.h"
#include "luna/quant.h"
#include "luna/jsonval.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace luna {

// ===========================================================================
// Identidade
// ===========================================================================
ModelIdentity make_identity(GgufFile& g, const IArchBackend& b, const std::string& path) {
    ModelIdentity id;
    id.file = std::filesystem::path(path).stem().string();
    id.arch = g.arch();
    id.name = g.get_str("general.name", "");
    if (id.name.empty()) id.name = id.file;

    std::array<uint64_t, 64> by_type{};
    uint64_t total = 0;
    for (auto& t : g.tensors()) {
        total += t.n_elements;
        if ((int)t.type < 64) by_type[(int)t.type] += t.n_elements;
    }
    // Alguns GGUF guardam a matriz de embeddings duas vezes (token_embd e output)
    // mesmo quando ela é compartilhada. Se os bytes forem idênticos, conta uma vez.
    {
        const TensorInfo *te = nullptr, *ow = nullptr;
        for (auto& t : g.tensors()) {
            if (t.name == "token_embd.weight") te = &t;
            else if (t.name == "output.weight") ow = &t;
        }
        if (te && ow && te->type == ow->type && te->n_elements == ow->n_elements && te->data && ow->data) {
            size_t rb = ggml_row_bytes(te->type, (int)te->n_elements);
            if (std::memcmp(te->data, ow->data, std::min<size_t>(rb, 1u << 20)) == 0) {
                total -= ow->n_elements;
                if ((int)ow->type < 64) by_type[(int)ow->type] -= ow->n_elements;
            }
        }
    }
    id.params = (double)total;
    id.size_label = g.get_str("general.size_label", "");
    int best = 0;
    for (int i = 1; i < 64; ++i) if (by_type[i] > by_type[best]) best = i;
    id.quant = ggml_type_name((GgmlType)best);

    id.ctx_train = (int)g.get_int(g.arch() + ".context_length", 0);
    id.ctx_max = b.max_seq_len();
    id.vocab = b.vocab_size();
    return id;
}

static std::string params_str(double p) {
    char buf[32];
    if (p >= 1e9) std::snprintf(buf, sizeof(buf), "%.1fB", p / 1e9);
    else          std::snprintf(buf, sizeof(buf), "%.0fM", p / 1e6);
    return buf;
}

int context_budget(const ChatState& S) {
    int mx = S.backend ? S.backend->max_seq_len() : 512;
    int b = S.ctx_budget > 0 ? S.ctx_budget : 2048;
    int r = std::min(b, mx);
    // Antes: std::max(64, std::min(b, mx)) — com um modelo de ctx 32
    // (ou 128, como o MiniGPT, com --ctx pequeno) o orçamento voltava
    // MAIOR que o limite do modelo e o forward escrevia fora do KV cache.
    if (mx < 16) return mx;
    return std::max(16, r);
}

std::string identity_report(const ChatState& S) {
    const ModelIdentity& d = S.identity;
    char buf[512];
    std::string o;
    auto line = [&](const char* k, const std::string& v) {
        std::snprintf(buf, sizeof(buf), "  %-12s: %s\n", k, v.c_str());
        o += buf;
    };
    line("nome", d.name);
    line("arquivo", d.file);
    line("arquitetura", d.arch);
    line("parametros", d.size_label.empty() ? "~" + params_str(d.params)
                                            : d.size_label + " (rotulo do arquivo; " + params_str(d.params) + " de valores guardados)");
    line("quantizacao", d.quant);
    std::string ctx = "janela ativa " + std::to_string(S.backend ? context_budget(S) : 0) + " tokens (limite do KV cache: " + std::to_string(d.ctx_max) + ")";
    if (d.ctx_train > 0) ctx += "; treinado p/ " + std::to_string(d.ctx_train);
    line("contexto", ctx);
    line("vocabulario", std::to_string(d.vocab) + " tokens");
    if (S.brain) {
        std::snprintf(buf, sizeof(buf), "%zu lembrancas, %.1f KB em %s",
                      S.brain->size(), S.brain->file_bytes() / 1024.0, S.brain->dir().c_str());
        line("cerebro", buf);
    } else line("cerebro", "desligado");
    if (!S.session.empty())
        line("sessao", S.session + " (" + std::to_string(S.history.size()) + " turnos)");
    return o;
}

bool load_model_smart(ChatState& S, const std::string& path, bool verbose) {
    S.model_path = path;

    // Outro modelo = outros pesos na GPU: limpa o cache de pesos da GPU
    // (1.6.0). Sem isso, um tensor novo no mesmo endereço de mmap poderia
    // reutilizar um buffer de GPU com o conteúdo do modelo antigo.
    gpu_cache_clear();

    {   // RAM antes de mapear o arquivo
        std::error_code ec;
        uint64_t file_mb = (uint64_t)std::filesystem::file_size(path, ec) / (1024 * 1024);
        if (!ec) {
            MemInfo mem = get_mem_info();
            if (mem.ok) {
                char fbuf[32], abuf[32], tbuf[32];
                format_mb_cstr(file_mb, fbuf, sizeof(fbuf));
                format_mb_cstr(mem.available_mb, abuf, sizeof(abuf));
                format_mb_cstr(mem.total_mb, tbuf, sizeof(tbuf));
                if (verbose) std::fprintf(stderr, "[mem] modelo: %s | RAM livre: %s de %s\n", fbuf, abuf, tbuf);
                if (file_mb + 300 > mem.available_mb)
                    std::fprintf(stderr, "[mem] AVISO: modelo (%s) e RAM livre (%s) estao apertados -- "
                                         "pode ficar lento (swap) ou falhar ao carregar.\n", fbuf, abuf);
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    if (verbose) std::fprintf(stderr, "Carregando %s...\n", path.c_str());

    if (!S.gguf.load(path)) {
        std::fprintf(stderr, "falha ao carregar '%s' (arquivo corrompido ou nao e GGUF valido)\n", path.c_str());
        return false;
    }
    {
        // Formato sem dequantização: o matmul devolveria zeros e o modelo
        // "rodaria" gerando lixo sem avisar. Tipos reconhecidos mas sem
        // suporte (IQ com grade, variantes de GPU, removidos) são
        // recusados aqui com o motivo em pt-BR.
        std::map<uint32_t, int> bad;
        for (const auto& t : S.gguf.tensors())
            if (!get_dequant(t.type)) bad[(uint32_t)t.type]++;
        if (!bad.empty()) {
            std::fprintf(stderr, "este modelo usa formato(s) de quantizacao sem suporte no luna:\n");
            for (auto& kv : bad) {
                GgmlType t = (GgmlType)kv.first;
                std::fprintf(stderr, "  %s em %d tensor(es)", ggml_type_name(t), kv.second);
                const char* motivo = ggml_type_unsupported_reason(t);
                if (motivo) std::fprintf(stderr, " -- %s", motivo);
                std::fprintf(stderr, "\n");
            }
            std::fprintf(stderr, "suportados: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K "
                                 "Q1_0 Q2_0 IQ4_NL IQ4_XS TQ1_0 TQ2_0 MXFP4 NVFP4 F8_E4M3 I8 I16 I32 I64 F64. "
                                 "Baixe esse modelo em Q4_K_M ou Q8_0.\n");
            return false;
        }
    }
    S.backend = create_backend(S.gguf.arch());
    if (!S.backend) {
        std::string msg = arch_support_message(S.gguf.arch());
        std::fprintf(stderr, "arquitetura '%s' nao suportada neste build\n",
                     S.gguf.arch().c_str());
        if (!msg.empty()) std::fprintf(stderr, "%s\n", msg.c_str());
        return false;
    }
    if (!S.backend->load(S.gguf)) {
        std::fprintf(stderr, "backend '%s' falhou ao carregar os pesos\n", S.gguf.arch().c_str());
        return false;
    }
    S.identity = make_identity(S.gguf, *S.backend, path);
    if (S.backend->vocab_size() <= 0 || S.backend->max_seq_len() <= 0 || !S.backend->logits()) {
        std::fprintf(stderr, "backend '%s' carregou, mas com vocab/contexto invalido (vocab=%d ctx=%d)\n",
                     S.gguf.arch().c_str(), S.backend->vocab_size(), S.backend->max_seq_len());
        return false;
    }
    if (verbose) {
        double tl = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "modelo pronto em %.1fs: %s (%s, ~%s, %s)\n", tl,
                     S.identity.name.c_str(), S.identity.arch.c_str(),
                     params_str(S.identity.params).c_str(), S.identity.quant.c_str());
    }
    return true;
}

// ===========================================================================
// Prompt
// ===========================================================================

// Tamanho do lote de prefill: quantos tokens são processados de uma vez.
// 1 = comportamento antigo (um token por vez). 32 = padrão.
static int prefill_batch() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("LUNA_BATCH");
        cached = (e && *e) ? std::atoi(e) : 32;
        if (cached < 1) cached = 1;
        if (cached > 32) cached = 32;   // = MAX_BATCH dos backends
    }
    return cached;
}

// Processa tokens[start..end) em lotes. Com lote > 1, os pesos do modelo são
// lidos da RAM uma vez por lote em vez de uma vez por token.
static void prefill(ChatState& S, const std::vector<int32_t>& toks, int start, int end) {
    // Sem este teto, rebuild_context com prompt de sistema maior que a
    // janela mandava forward() para posições além do KV cache (o backend
    // ignorava uma a uma, enchendo o stderr de avisos, e a geração saía
    // com logits velhos — 0 tokens gerados).
    const int limite = S.backend ? S.backend->max_seq_len() : 0;
    if (end > limite) end = limite;
    if (start >= end) return;
    const int batch = prefill_batch();
    int pos = start;
    if (batch <= 1) {
        for (int i = start; i < end; ++i) S.backend->forward(toks[i], pos++);
        return;
    }
    for (int i = start; i < end; i += batch) {
        const int n = std::min(batch, end - i);
        S.backend->forward_batch(toks.data() + i, n, pos);
        pos += n;
    }
}

// O prompt de sistema é reprocessado a CADA início de conversa — logo, cada
// token dele é latência. O padrão é curto; LUNA_SYS_PROMPT=full traz a versão
// verbosa (com todos os detalhes do modelo) e LUNA_SYS_PROMPT="texto" usa um
// prompt próprio.
static bool is_gpt2_model(const ChatState& S) {
    return arch_family(S.identity.arch) == "gpt2";
}

static std::string sys_text(const ChatState& S) {
    const ModelIdentity& d = S.identity;
    const char* custom = std::getenv("LUNA_SYS_PROMPT");
    std::string body;
    if (custom && *custom) {
        if (std::strcmp(custom, "full") == 0) {
            body = "Voce e " + d.name + ", modelo " + d.arch + " (~" + params_str(d.params) +
                   " parametros, " + d.quant + ") rodando localmente neste aparelho via luna-lite. "
                   "Responda em portugues, de forma breve. Lembrancas de conversas passadas aparecem em "
                   "[Lembrancas relevantes]; use-as e nao invente outras.";
        } else {
            body = custom;
        }
    } else {
        const std::string sz = d.size_label.empty() ? "~" + params_str(d.params) : d.size_label;
        body = "Voce e " + d.name + ", modelo " + d.arch + " (" + sz + " parametros, " + d.quant +
               ") rodando localmente neste aparelho via luna-lite. "
               "Responda em portugues, de forma breve. "
               "Lembrancas passadas vem em [Lembrancas relevantes]; use-as e nao invente outras.";
    }
    // GPT-2 (ex: MiniGPT) não tem tokens <|im_start|>/<|im_end|>: eles
    // virariam pedaços de BPE / seriam descartados e comeriam o contexto
    // curto (128 tokens) à toa. Usa texto puro, que o tokenizer por
    // caractere codifica 1:1.
    // Contexto curto (<= 256): o prompt de sistema completo tem ~180
    // caracteres — num tokenizer por caractere isso já é mais que a
    // janela inteira. Usa a versão curta (~40 tokens) e deixa espaço
    // para a pergunta e para a resposta.
    if (is_gpt2_model(S) && context_budget(S) <= 128) return "";
    if (is_gpt2_model(S) && context_budget(S) <= 256)
        return "Voce e " + d.name + ". Responda em portugues, de forma breve.\n\n";
    if (is_gpt2_model(S)) return body + "\n\n";
    std::string t = S.backend->chat_template();
    std::string pre = (t == "lfm2" || t == "lfm3") ? "<|startoftext|>" : "";
    return pre + "<|im_start|>system\n" + body + "<|im_end|>\n";
}

// Qwen3 "pensa" por padrão. Desligar = abrir a resposta com um bloco <think> vazio,
// que é o que o template oficial faz com enable_thinking=false.
static bool empty_think_needed(const ChatState& S) {
    return !S.think && arch_family(S.identity.arch) == "qwen3";
}

static std::string user_chunk_for(const ChatState& S, const std::string& user_msg) {
    if (is_gpt2_model(S)) return user_msg;
    std::string c = "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
    if (empty_think_needed(S)) c += "<think>\n\n</think>\n\n";
    return c;
}

static std::string turn_text(const ChatState& S, const Turn& t) {
    if (is_gpt2_model(S)) return t.user + "\n" + t.assistant + "\n";
    return user_chunk_for(S, t.user) + t.assistant + "<|im_end|>\n";
}

// Tira o raciocínio (<think>...</think>) do que vai pro histórico e pro cérebro.
static std::string strip_think(const std::string& s) {
    std::string o = s;
    for (;;) {
        size_t a = o.find("<think>");
        if (a == std::string::npos) break;
        size_t b = o.find("</think>", a);
        if (b == std::string::npos) { o.erase(a); break; }   // pensamento cortado no limite de tokens
        o.erase(a, b + 8 - a);
    }
    size_t i = 0;
    while (i < o.size() && (o[i] == '\n' || o[i] == ' ')) ++i;
    return o.substr(i);
}

// Quantos bytes do começo de `s` formam UTF-8 completo (o resto é um caractere cortado).
static size_t utf8_complete_prefix(const std::string& s) {
    size_t n = s.size(), i = n;
    for (int back = 0; i > 0 && back < 4; ++back) {
        --i;
        unsigned char c = (unsigned char)s[i];
        if ((c & 0xC0) != 0x80) {
            size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            return (n - i >= need) ? n : i;
        }
    }
    return n;
}

// Versão segura pra LOG: um token pode ser só um pedaço de um emoji (o modelo
// emite os 4 bytes do emoji em tokens separados). Imprimir esse byte cru faz o
// terminal mostrar "" — o texto que vai pro usuário continua correto
// (a saída de verdade espera o caractere ficar completo), mas o log fica
// feio. Aqui os bytes incompletos viram '?'.
static std::string utf8_safe(const std::string& s) {
    std::string o;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        int len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        bool ok = len > 0 && i + (size_t)len <= s.size();
        if (ok)
            for (int k = 1; k < len; ++k)
                if (((unsigned char)s[i + k] & 0xC0) != 0x80) { ok = false; break; }
        if (ok) { o.append(s, i, len); i += (size_t)len; }
        else    { o += '?'; ++i; }
    }
    return o;
}

// ===========================================================================
// Utilitários de texto
// ===========================================================================
static std::string utf8_cut(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t n = max_bytes;
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) --n;
    return s.substr(0, n);
}

static std::string episode_text(const Turn& t) {
    return "Usuario: " + utf8_cut(t.user, 500) + "\nAssistente: " + utf8_cut(t.assistant, 500);
}

// Frases que viram "fato" explícito no cérebro.
static bool extract_user_fact(const std::string& msg, std::string& fact, float& imp) {
    std::string f = brain_fold(msg);
    struct Lead { const char* phrase; int words; };
    static const Lead leads[] = {
        {"lembre que", 2}, {"lembra que", 2}, {"lembre se que", 3}, {"anote que", 2},
        {"guarde que", 2}, {"memorize que", 2}, {"nao esqueca que", 3},
    };
    for (auto& l : leads) {
        if (f.rfind(l.phrase, 0) == 0) {
            size_t p = 0;
            for (int i = 0; i < l.words && p != std::string::npos; ++i) {
                p = msg.find(' ', p);
                if (p != std::string::npos) ++p;
            }
            if (p == std::string::npos || p >= msg.size()) return false;
            fact = msg.substr(p);
            imp = 2.0f;
            return true;
        }
    }
    static const char* self[] = {"meu nome e", "me chamo", "eu me chamo", "eu moro", "eu trabalho",
                                 "eu gosto", "eu odeio", "eu tenho", "meu aniversario", "minha idade"};
    if (msg.size() < 300 && msg.find('?') == std::string::npos) {
        for (auto s : self) {
            if (f.rfind(s, 0) == 0) { fact = msg; imp = 1.5f; return true; }
        }
    }
    return false;
}

uint64_t remember(ChatState& S, const std::string& text, float importance) {
    if (!S.brain) return 0;
    return S.brain->add("fato", text, importance);
}

// ===========================================================================
// Janela de contexto
// ===========================================================================
static int reserve_for(const ChatState& S, int budget) {
    // Antes: budget/3 + 16 — com budget 128 e max_tokens 200, a reserva
    // era 58 tokens, mais da metade da janela, e sobrava quase nada
    // para o prompt do sistema + a pergunta.
    return std::min(S.max_tokens, budget / 4) + 8;
}

// Reconstrói a janela: system + turnos recentes que cabem (no máximo 40%
// do espaço livre, pra não recompor a cada mensagem), deixando `incoming`
// tokens de folga pra mensagem que vai entrar. O resto continua na sessão e
// no cérebro — sai da janela, não da memória.
static void rebuild_context(ChatState& S, int incoming, bool verbose) {
    const Tokenizer& tok = S.backend->tokenizer();
    int budget = context_budget(S);
    S.backend->reset();

    auto sys_ids = tok.encode(sys_text(S));
    int reserve = reserve_for(S, budget);
    if ((int)sys_ids.size() > budget - reserve) {
        std::fprintf(stderr, "[ctx] aviso: prompt do sistema tem %zu tokens e a janela so tem %d — cortado para caber\n",
                     sys_ids.size(), budget);
        sys_ids.resize(std::max(0, budget - reserve));
    }
    S.sys_tokens = (int)sys_ids.size();
    int free_space = budget - S.sys_tokens - reserve;
    int keep_budget = std::max(0, std::min(free_space - incoming, free_space * 2 / 5));

    std::vector<std::vector<int32_t>> kept;
    int used = 0;
    size_t from = S.history.size();
    for (size_t i = S.history.size(); i-- > 0;) {
        auto ids = tok.encode(turn_text(S, S.history[i]));
        if (used + (int)ids.size() > keep_budget) break;
        used += (int)ids.size();
        kept.push_back(std::move(ids));
        from = i;
    }
    std::reverse(kept.begin(), kept.end());
    S.active_from = from;

    S.tokens_seen = sys_ids;
    for (auto& k : kept) S.tokens_seen.insert(S.tokens_seen.end(), k.begin(), k.end());

    if (verbose && !S.history.empty())
        std::fprintf(stderr, "[ctx] recompondo janela: %zu tokens a reprocessar (%zu turnos recentes; %zu antigos ficam so no cerebro/sessao) -- pode demorar\n",
                     S.tokens_seen.size(), S.history.size() - from, from);

    const bool slow = S.tokens_seen.size() > 48;
    if (slow) std::fprintf(stderr, "[ctx] lendo %zu tokens de contexto (prompt do sistema + conversa)...\n", S.tokens_seen.size());
    auto tp = std::chrono::steady_clock::now();
    prefill(S, S.tokens_seen, 0, (int)S.tokens_seen.size());
    S.cached_pos = (int)S.tokens_seen.size();
    S.initialized = true;
    if (slow) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        std::fprintf(stderr, "[ctx] contexto pronto em %.1fs (%.1f tok/s, lote %d)\n",
                     dt, dt > 0 ? S.cached_pos / dt : 0, prefill_batch());
    }
}

void chat_init(ChatState& S, bool verbose) {
    if (S.initialized) return;
    rebuild_context(S, 0, verbose);
    if (verbose) std::fprintf(stderr, "[inf] contexto pronto: %d tokens (system: %d)\n", S.cached_pos, S.sys_tokens);
}

void reset_conversation(ChatState& S) {
    S.history.clear();
    S.active_from = 0;
    if (!S.session.empty()) session_clear(S.brain_dir, S.session);
    S.tokens_seen.clear();
    S.cached_pos = 0;
    S.initialized = false;
    if (S.backend) S.backend->reset();
}

void set_session(ChatState& S, const std::string& name) {
    S.session = session_sanitize(name);
    S.history = session_load(S.brain_dir, S.session);
    S.active_from = 0;
    S.tokens_seen.clear();
    S.cached_pos = 0;
    S.initialized = false;
}

// ===========================================================================
// Geração
// ===========================================================================

// "lexico"|"semantico"|"hibrido" -> SearchMode (2.0.0). Usado pela flag
// --recall (main.cpp) e por LUNA_RECALL_MODO (aqui).
bool recall_mode_from_string(const std::string& s, SearchMode& out) {
    if (s == "lexico")    { out = SearchMode::Lexical;  return true; }
    if (s == "semantico") { out = SearchMode::Semantic; return true; }
    if (s == "hibrido")   { out = SearchMode::Hybrid;   return true; }
    return false;
}

static const char* recall_mode_name(SearchMode m) {
    switch (m) {
        case SearchMode::Semantic: return "semantico";
        case SearchMode::Hybrid:   return "hibrido";
        default:                   return "lexico";
    }
}

// Modo efetivo do recall neste turno. Precedência: flag --recall (já
// resolvida em S.recall_mode com recall_mode_explicit) > LUNA_RECALL_MODO
// > padrão do ChatState (híbrido). Valor inválido na env é ignorado.
static SearchMode effective_recall_mode(const ChatState& S) {
    if (S.recall_mode_explicit) return S.recall_mode;
    if (const char* e = std::getenv("LUNA_RECALL_MODO")) {
        SearchMode m;
        if (recall_mode_from_string(e, m)) return m;
    }
    return S.recall_mode;
}

static std::string build_recall_block(ChatState& S, const std::string& user_msg) {
    // LUNA_RECALL=N limita quantas lembrancas entram na mensagem (0 = nenhuma).
    // Cada uma custa ~80-90 tokens de prefill (varios segundos num celular) e
    // fica na janela de contexto; num modelo pequeno lembranca fora de hora
    // tambem pode atrapalhar a resposta.
    S.last_recalls.clear();
    S.last_recall_mode = SearchMode::Lexical;
    int k = S.recall_k;
    if (const char* e = std::getenv("LUNA_RECALL")) k = std::atoi(e);
    // Cérebro vazio ou recall desligado: zero custo — nem o embedding da
    // pergunta é calculado (o comportamento de antes, sem forward extra).
    if (!S.brain || k <= 0 || S.brain->size() == 0) return "";

    const SearchMode mode = effective_recall_mode(S);
    const bool want_semantic = mode != SearchMode::Lexical;
    const bool has_emb = S.brain->embedding_count() > 0;

    std::vector<Recall> hits;
    if (want_semantic && has_emb && S.backend) {
        // Um forward por turno (sem LM head): o embedding da pergunta.
        // ATENÇÃO — embed_tokens dá reset() no backend e processa a
        // pergunta nas posições 0..n-1 do KV cache, por cima do que o
        // chat_init já tinha pré-preenchido (prompt do sistema +
        // histórico). Por isso o prefill deste turno reprocessa a janela
        // inteira (cached_pos = 0): sem isso a geração leria K/V da
        // pergunta no lugar do prompt do sistema. Custa um prefill a
        // mais por turno; só acontece quando o recall semântico/híbrido
        // realmente roda (cérebro com embeddings e recall ligado).
        Embedding q;
        std::string err;
        const bool ok = embed_text(*S.backend, user_msg, 128, "last", q, &err);
        S.cached_pos = 0;
        if (ok) {
            // O score combinado do híbrido é 0..1 (o do léxico é BM25
            // bruto, sem teto): o limiar do léxico (0.6) barraria até
            // um acerto semântico forte (cos 0.85, sem palavra em comum,
            // dá ~0.46). No híbrido usa-se metade do limiar; no
            // semântico puro o limiar é o cosseno mínimo, direto.
            const float min_score = (mode == SearchMode::Hybrid)
                                        ? S.recall_min_score * 0.5f
                                        : S.recall_min_score;
            hits = S.brain->search_mode(user_msg, k + 4, min_score, mode, &q.vec);
            S.last_recall_mode = mode;
        } else {
            std::fprintf(stderr, "[cerebro] nao consegui embutir a pergunta (%s) -- recall lexico\n",
                         err.c_str());
            hits = S.brain->search(user_msg, k + 4, S.recall_min_score);
        }
    } else {
        // Sem embeddings (cérebro antigo, sem `reindexar`) ou sem modelo:
        // o híbrido/semântico cai para o léxico, sem erro. O semântico
        // puro avisa, porque nele o léxico muda o que a busca significa;
        // no híbrido (padrão) o aviso seria ruído a cada turno.
        if (want_semantic && !has_emb && mode == SearchMode::Semantic)
            std::fprintf(stderr, "[cerebro] modo semantico pedido, mas nenhuma lembranca tem embedding -- recall lexico (rode 'luna brain reindexar -m <modelo>')\n");
        hits = S.brain->search(user_msg, k + 4, S.recall_min_score);
    }
    if (hits.empty()) return "";

    // Não repete o que já está dentro da janela (turnos ativos recentes).
    std::vector<std::string> in_window;
    for (size_t i = S.active_from; i < S.history.size(); ++i) in_window.push_back(episode_text(S.history[i]));

    std::string block;
    int n = 0;
    for (auto& h : hits) {
        if (n >= k) break;
        if (std::find(in_window.begin(), in_window.end(), h.text) != in_window.end()) continue;
        std::string t = h.text;
        for (auto& c : t) if (c == '\n') c = '|';
        block += "- " + utf8_cut(t, 280) + "\n";
        S.last_recalls.push_back(h);   // as que de fato foram injetadas
        ++n;
    }
    if (block.empty()) { S.last_recalls.clear(); return ""; }
    return "[Lembrancas relevantes]\n" + block + "[Fim das lembrancas]\n";
}

std::string chat_reply(ChatState& S, const std::string& user_msg_in,
                        bool stream_stdout, bool live_stats,
                        const TokenCallback& on_token) {
    chat_init(S, live_stats);
    const Tokenizer& tok = S.backend->tokenizer();
    const int budget = context_budget(S);
    const int reserve = reserve_for(S, budget);
    const int max_in = std::max(16, budget - S.sys_tokens - reserve);

    // 1) lembranças -> mensagem aumentada
    std::string user_msg = user_msg_in;
    std::string recall = build_recall_block(S, user_msg);
    if (live_stats && !recall.empty()) {
        // Modo efetivo: só mostra quando não foi o léxico de sempre.
        std::fprintf(stderr, "[cerebro] %d lembranca(s) relevante(s) injetada(s)%s\n",
                     (int)S.last_recalls.size(),
                     S.last_recall_mode != SearchMode::Lexical
                         ? (std::string(" (") + recall_mode_name(S.last_recall_mode) + ")").c_str()
                         : "");
    }
    auto encode_user = [&](const std::string& rec, const std::string& msg) {
        return tok.encode(user_chunk_for(S, rec + msg));
    };
    auto user_ids = encode_user(recall, user_msg);

    // 2) mensagem grande demais pra janela: tira lembranças, depois encurta
    const int cap = max_in;
    if ((int)user_ids.size() > cap && !recall.empty()) {
        recall.clear();
        S.last_recalls.clear();   // não foram injetadas, não são "usadas"
        user_ids = encode_user(recall, user_msg);
    }
    while ((int)user_ids.size() > cap && user_msg.size() > 32) {
        user_msg = utf8_cut(user_msg, user_msg.size() * 8 / 10) + " [...]";
        user_ids = encode_user(recall, user_msg);
        if (live_stats) std::fprintf(stderr, "[ctx] mensagem maior que a janela -- encurtada pra caber\n");
    }

    // 3) janela cheia: compacta (turnos antigos saem da janela, ficam no cérebro)
    if ((int)S.tokens_seen.size() + (int)user_ids.size() + reserve > budget)
        rebuild_context(S, (int)user_ids.size(), live_stats);

    S.tokens_seen.insert(S.tokens_seen.end(), user_ids.begin(), user_ids.end());
    const int new_tok = (int)S.tokens_seen.size() - S.cached_pos;

    auto t0 = std::chrono::steady_clock::now();
    prefill(S, S.tokens_seen, S.cached_pos, (int)S.tokens_seen.size());
    S.cached_pos = (int)S.tokens_seen.size();
    int pos = S.cached_pos;
    if (live_stats) {
        double t_pref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[inf] prefill %d tok em %.2fs (%.1f tok/s) | janela %d/%d\n",
                     new_tok, t_pref, t_pref > 0 ? new_tok / t_pref : 0, pos, budget);
    }

    Sampler sampler(S.sampling);
    sampler.set_special_ids(tok.bos_id(), tok.eos_id());
    std::vector<float> logits(S.backend->vocab_size());
    std::string out;
    // Modo JSON (2.0.0, frente 3): o rastreador acompanha o texto
    // gerado e a geração para no primeiro objeto que fechar; `raw`
    // guarda tudo que o modelo gerou (inclusive o preâmbulo antes do
    // '{') para depuração quando o JSON não se forma. json_ok é
    // reescrito a cada turno — fora do modo JSON não tem sentido.
    S.json_ok = false;
    JsonTracker json_tracker;
    std::string raw;
    const int32_t eos_id = tok.eos_id();
    const int32_t im_end_id = tok.id_of("<|im_end|>");
    const int hard_limit = std::min(budget, S.backend->max_seq_len()) - 2;

    auto t1 = std::chrono::steady_clock::now();
    auto t_prev = t1;
    int gen = 0;
    std::string pending;   // bytes de um caractere UTF-8 ainda incompleto (emoji/acento partido entre tokens)
    for (int s = 0; s < S.max_tokens && pos < hard_limit; ++s) {
        std::memcpy(logits.data(), S.backend->logits(), logits.size() * sizeof(float));
        int32_t nx = sampler.sample(logits, S.backend->vocab_size(), S.tokens_seen);

        S.tokens_seen.push_back(nx);
        S.backend->forward(nx, pos);
        ++pos;
        S.cached_pos = pos;

        const std::string& ts = tok.token_str(nx);
        bool is_stop = (nx == eos_id || nx == im_end_id) ||
            ts == "<|endoftext|>" || ts == "<|im_end|>" || ts == "<|eot_id|>" ||
            ts == "<|startoftext|>" || ts == "<start_of_turn>" || ts == "<end_of_turn>";
        if (is_stop) {
            if (ts == "<|im_end|>" && pos < hard_limit && !is_gpt2_model(S)) {
                for (int32_t nid : tok.encode("\n")) {
                    if (pos >= hard_limit) break;
                    S.tokens_seen.push_back(nid);
                    S.backend->forward(nid, pos);
                    ++pos;
                    S.cached_pos = pos;
                }
            }
            break;
        }

        std::string piece = tok.decode({nx}, false);
        ++gen;
        raw += piece;

        auto now = std::chrono::steady_clock::now();
        double dt_ms = std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;

        if (S.json_mode) {
            json_tracker.feed(piece);
            if (!json_tracker.started()) {
                // Preâmbulo antes do primeiro '{' (ex: "Aqui está o
                // JSON:"): descartado — não vai para a saída, para o
                // stream nem para o callback. O on_token vazio mantém
                // a contagem de tokens gerados (usage) correta.
                if (on_token) on_token("", gen, dt_ms);
                continue;
            }
            // Só os bytes novos DO OBJETO seguem adiante: nada depois
            // do '}' final vaza para a saída ou para o stream.
            piece = json_tracker.take_new();
            if (piece.empty()) {
                if (on_token) on_token("", gen, dt_ms);
                if (json_tracker.complete()) break;
                continue;
            }
        }

        out += piece;
        pending += piece;
        size_t cut = utf8_complete_prefix(pending);
        std::string emit = pending.substr(0, cut);
        pending.erase(0, cut);

        if (stream_stdout && !emit.empty()) { std::fputs(emit.c_str(), stdout); std::fflush(stdout); }
        if (on_token) on_token(emit, gen, dt_ms);

        // Linha de depuracao POR TOKEN (tempo, media): so com LUNA_TRACE=1.
        // Ligada por padrao ela vai pro stderr no meio do texto da resposta
        // e deixa o chat ilegivel no terminal.
        static const bool trace_tokens = [] {
            const char* e = std::getenv("LUNA_TRACE");
            return e && std::atoi(e) > 0;
        }();
        if (live_stats && trace_tokens) {
            double avg = std::chrono::duration<double>(now - t1).count();
            std::string disp;
            const std::string safe = utf8_safe(piece);
            for (char c : safe) {
                if (c == '\n') disp += "\\n";
                else if (c == '\t') disp += "\\t";
                else if ((unsigned char)c < 0x20) continue;
                else disp += c;
            }
            std::string shown = "\"" + disp + "\"";
            std::fprintf(stderr, "  [%3d] %-18s %6.0fms   (media ate aqui: %.1f tok/s)\n",
                         gen, shown.c_str(), dt_ms, avg > 0 ? gen / avg : 0);
        }

        // JSON completo: para aqui — o resto que o modelo diria não
        // interessa (e o rastreador já ignoraria o que viesse depois
        // do '}').
        if (S.json_mode && json_tracker.complete()) break;
    }
    if (!pending.empty() && stream_stdout) { std::fputs(pending.c_str(), stdout); std::fflush(stdout); }
    if (live_stats) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        if (stream_stdout) { std::fputc('\n', stdout); std::fflush(stdout); }  // resumo em linha propria
        std::fprintf(stderr, "[inf] %d tokens em %.2fs = %.2f tok/s\n", gen, el, el > 0 ? gen / el : 0);
    }
    // Modo JSON: o rastreador para no primeiro fechamento que zera o
    // saldo, mas só o validador diz se o texto é JSON de verdade (ex:
    // {"a":]} zera o saldo e é inválido). Sem JSON válido, a resposta
    // é o texto parcial cru (para depuração) e json_ok fica false —
    // o chamador avisa, em vez de entregar JSON quebrado como válido.
    if (S.json_mode) {
        if (json_tracker.complete() && json_is_valid(json_tracker.json())) {
            out = json_tracker.json();
            S.json_ok = true;
        } else {
            out = raw;
        }
    }
    // Sem o guarda, um "<think>...</think>" dentro de um VALOR string
    // do JSON seria apagado; no modo JSON o preâmbulo (onde o
    // pensamento mora) já foi descartado pelo rastreador.
    if (S.think && !S.json_mode) out = strip_think(out);

    // 4) memória: sessão + cérebro
    if (!out.empty()) {
        Turn turn{user_msg_in, out};
        S.history.push_back(turn);
        if (!S.session.empty()) session_append(S.brain_dir, S.session, turn);
        if (S.brain) {
            S.brain->add("episodio", episode_text(turn), 0.8f);
            std::string fact; float imp = 1.f;
            if (extract_user_fact(user_msg_in, fact, imp)) {
                if (S.brain->add("fato", fact, imp) && live_stats)
                    std::fprintf(stderr, "[cerebro] fato guardado: %s\n", utf8_cut(fact, 80).c_str());
            }
        }
    }
    return out;
}

bool save_text_to_file(const std::string& path, const std::string& text) {
    std::error_code ec;
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << text;
    return (bool)f;
}

}
