#include "luna/cerebro_integracao.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <utility>

namespace luna::cerebro {

static std::string sanitizar(std::string s) {
    for (auto& c : s) { if (c == '<') c = '('; else if (c == '>') c = ')'; }
    return s;
}
static std::string norm(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { o += (char)std::tolower(c); ++i; }
        else if (c == 0xC3 && i + 1 < s.size()) {
            unsigned char d = (unsigned char)s[i+1];
            char m = '?';
            if (d >= 0xA0 && d <= 0xA5) m='a'; else if (d==0xA7) m='c';
            else if (d >= 0xA8 && d <= 0xAB) m='e'; else if (d >= 0xAC && d <= 0xAF) m='i';
            else if (d >= 0xB2 && d <= 0xB6) m='o'; else if (d >= 0xB9 && d <= 0xBC) m='u';
            else if (d >= 0x80 && d <= 0x85) m='a'; else if (d==0x87) m='c';
            else if (d >= 0x88 && d <= 0x8B) m='e'; else if (d >= 0x8C && d <= 0x8F) m='i';
            else if (d >= 0x92 && d <= 0x96) m='o'; else if (d >= 0x99 && d <= 0x9C) m='u';
            o += m; i += 2;
        } else { o += '?'; ++i; while (i < s.size() && ((unsigned char)s[i] & 0xC0) == 0x80) ++i; }
    }
    return o;
}
static std::set<std::string> palavras_conteudo(const std::string& s) {
    static const std::set<std::string> stop = {"o","a","os","as","um","uma","de","do","da","dos","das","em","no","na","nos","nas","e","ou","que","qual","quais","quem","como","quando","onde","por","para","pra","com","sem","meu","minha","seu","sua","voce","eu","ele","ela","isso","isto","esta","este","sao","foi","ser","ter","tem","me","te","se","ao","aos","muito","mais","ja","nao","sim","bem","dia","oi","ola"};
    std::set<std::string> out; std::string cur;
    auto flush = [&]{ if (cur.size() >= 3 && !stop.count(cur)) out.insert(cur); cur.clear(); };
    for (char c : norm(s)) { if (std::isalnum((unsigned char)c)) cur += c; else flush(); }
    flush(); return out;
}
static bool saudacao_curta(const std::string& fala) {
    auto p = palavras_conteudo(fala);
    std::string n = norm(fala);
    return p.empty() || n.find("bom dia") != std::string::npos ||
           n.find("boa tarde") != std::string::npos || n.find("boa noite") != std::string::npos;
}


// Fato guardado ("gato do usuário: Biscoito") vira afirmação simples
// ("O gato dele se chama Biscoito."). Nada de rótulo nem de palavra de
// engrenagem: modelo pequeno repete o que lê, então o contexto tem de
// parecer conversa, não manual interno.
static std::string fato_para_frase(const std::string& fato) {
    const size_t dois = fato.find(':');
    if (dois == std::string::npos) {
        std::string f = sanitizar(fato);
        if (!f.empty() && f.back() != '.') f += '.';
        return f;
    }
    const std::string chave = norm(fato.substr(0, dois));
    std::string valor = sanitizar(fato.substr(dois + 1));
    const size_t a = valor.find_first_not_of(" \t");
    if (a != std::string::npos) valor = valor.substr(a);
    if (valor.empty()) return "";
    auto frase = [&](const std::string& molde) {
        std::string f = molde + valor;
        if (f.back() != '.') f += '.';
        return f;
    };
    if (chave.find("nome do usuario") != std::string::npos)
        return frase("Você conversa com ");
    if (chave.find("gato do usuario") != std::string::npos)
        return frase("O gato dele se chama ");
    if (chave.find("gata do usuario") != std::string::npos)
        return frase("A gata dele se chama ");
    if (chave.find("cachorro do usuario") != std::string::npos)
        return frase("O cachorro dele se chama ");
    if (chave.find("cachorra do usuario") != std::string::npos)
        return frase("A cachorra dele se chama ");
    if (chave.find("cidade do usuario") != std::string::npos)
        return frase("Ele mora em ");
    if (chave.find("idade do usuario") != std::string::npos)
        return frase("Ele tem ");
    if (chave.find("gosto do usuario") != std::string::npos)
        return frase("Ele gosta de ");
    // Chave desconhecida: afirmação curta com a chave como veio.
    return frase(sanitizar(fato.substr(0, dois)) + ": ");
}

// A fala pede este fato? (gatilho estreito, anti-atrator: "nome do seu
// criador" não puxa o nome do usuário; "meu nome" puxa.)
static bool fato_pedido(const std::string& chave_norm,
                        const std::string& fala_norm) {
    auto tem = [&](const char* trecho) {
        return fala_norm.find(trecho) != std::string::npos;
    };
    if (chave_norm.find("nome do usuario") != std::string::npos)
        return tem("meu nome") || tem("me chamo") || tem("como me chama");
    if (chave_norm.find("gato") != std::string::npos)
        return tem("meu gato") || tem("minha gata") || tem("nome do gato") ||
               tem("nome da gata");
    if (chave_norm.find("cachorr") != std::string::npos)
        return tem("meu cachorro") || tem("minha cachorra") ||
               tem("nome do cachorro") || tem("nome da cachorra");
    if (chave_norm.find("cidade") != std::string::npos)
        return tem("onde eu moro") || tem("minha cidade") || tem("eu moro");
    if (chave_norm.find("idade") != std::string::npos)
        return tem("minha idade") || tem("quantos anos eu");
    if (chave_norm.find("gosto") != std::string::npos)
        return tem("eu gosto") || tem("do que eu gosto");
    return false;
}

// Humor em palavra simples, só quando perguntado.
static std::string frase_humor(const std::string& nome) {
    const std::string n = norm(nome);
    static const std::pair<const char*, const char*> mapa[] = {
        {"calma", "calma"}, {"satisfacao", "satisfeita"},
        {"diversao", "alegre"}, {"interesse", "curiosa"},
        {"confusao", "confusa"}, {"constrangimento", "sem graça"},
        {"admiracao", "admirada"}, {"alivio", "aliviada"},
        {"ansiedade", "ansiosa"}, {"anseio", "ansiosa"},
        {"espanto", "espantada"}, {"surpresa", "surpresa"},
        {"estranhamento", "estranhando"}, {"excitacao", "animada"},
        {"medo", "com medo"}, {"horror", "assustada"},
        {"nostalgia", "nostálgica"}, {"raiva", "irritada"},
        {"tedio", "entediada"}, {"tristeza", "triste"},
        {"dor empatica", "comovida"}, {"desejo", "com vontade"},
        {"encantamento", "encantada"}, {"apreciacao", "apreciando"},
    };
    for (auto& [chave, adjetivo] : mapa) {
        if (n.find(chave) != std::string::npos)
            return std::string("Agora você está ") + adjetivo + ".";
    }
    return "Agora o seu humor é " + sanitizar(nome) + ".";
}

std::string dir_padrao(const std::string& opt_dir) {
    if (!opt_dir.empty()) return opt_dir;
    if (const char* e = std::getenv("LUNA_CEREBRO_DIR"); e && *e) return e;
    if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.luna/cerebro";
    return ".luna/cerebro";
}

bool abrir(Integracao& ig, const std::string& dir, bool verbose) {
    ig.dir = dir;
    if (!ig.memoria.abrir(dir)) {
        if (verbose) std::fprintf(stderr, "[cerebro] nao consegui abrir a memoria em '%s' -- cerebro desligado\n", dir.c_str());
        return false;
    }
    if (!ig.emocao.abrir(dir) && verbose)
        std::fprintf(stderr, "[cerebro] emocao corrompida -- recomecando em calma\n");
    ig.vocab_ok = ig.vocabulario.abrir(dir);
    ig.opiniao.abrir(dir);
    ig.sono.abrir(dir);
    ig.ramificacoes.abrir(dir);
    if (!ig.vocab_ok && verbose)
        std::fprintf(stderr, "[cerebro] vocabulario ilegivel -- palavras novas nao serao guardadas\n");
    if (verbose)
        std::fprintf(stderr, "[cerebro] ligado (beta): %zu episodio(s), %zu fato(s), emocao %s, dir %s\n",
                     ig.memoria.total_episodios(), ig.memoria.fatos().size(),
                     ig.emocao.atual().nome.c_str(), dir.c_str());
    return true;
}

std::string sinal_sistema(const Integracao& ig) {
    // Só afirmações simples + honestidade curta. Sem nomear a
    // engrenagem: o que está aqui o modelo pode repetir em voz alta.
    std::string o;
    for (auto& f : ig.memoria.fatos()) {
        const std::string frase = fato_para_frase(f);
        if (frase.empty()) continue;
        if (!o.empty() && o.size() + frase.size() > 520) break;
        if (!o.empty()) o += ' ';
        o += frase;
    }
    if (!o.empty()) o += ' ';
    o += "Se não souber algo, diga que não sabe, sem inventar nomes, "
         "lugares ou datas.";
    return o;
}

std::string sinal_turno(Integracao& ig, const std::string& fala,
                        std::string& contexto_conhecido) {
    // contexto_conhecido é âncora do gate (não vai ao modelo): fatos
    // crus "chave: valor" + episódios relevantes.
    contexto_conhecido.clear();
    for (auto& f : ig.memoria.fatos()) contexto_conhecido += f + "\n";

    const std::string nf = norm(fala);
    const bool pede_estado =
        nf.find("como voce esta") != std::string::npos ||
        nf.find("como voce se sente") != std::string::npos ||
        nf.find("como vai voce") != std::string::npos ||
        nf.find("voce esta bem") != std::string::npos ||
        nf.find("seu humor") != std::string::npos;

    // Saudação pura: nada é injetado (anti-atrator 1.8.2).
    if (saudacao_curta(fala) && !pede_estado) return "";

    std::string bloco;
    auto junta = [&](const std::string& frase) {
        if (frase.empty()) return;
        if (!bloco.empty()) bloco += ' ';
        bloco += frase;
    };
    if (!saudacao_curta(fala)) {
        const auto alvo = palavras_conteudo(fala);
        int n_fatos = 0;
        for (auto& f : ig.memoria.fatos()) {
            if (n_fatos >= 3) break;
            bool relevante = fato_pedido(norm(f), nf);
            if (!relevante) {
                for (auto& w : alvo) {
                    if (w == "nome" || w == "usuario") continue;
                    if (palavras_conteudo(f).count(w)) {
                        relevante = true;
                        break;
                    }
                }
            }
            if (!relevante) continue;
            junta(fato_para_frase(f));
            ++n_fatos;
        }
        int n_ep = 0;
        for (auto& ep : ig.memoria.recordar(fala, 12)) {
            // Galhos não misturam: lembrança episódica só do galho atual.
            // (Fatos/identidade são do cérebro e valem em todos os galhos.)
            if (ep.origem != "chat:galho:" + ig.galho_id) continue;
            if (n_ep >= 2) break;
            auto pw = palavras_conteudo(ep.usuario + " " + ep.resposta);
            bool comum = false;
            for (auto& w : alvo) if (pw.count(w)) { comum = true; break; }
            if (!comum) continue;  // sem relevância, sem lembrança
            const std::string nep = norm(ep.usuario);
            if (n_fatos > 0 &&
                (nep.find("meu nome") != std::string::npos ||
                 nep.find("se chama") != std::string::npos)) {
                contexto_conhecido += ep.usuario + "\n" + ep.resposta + "\n";
                continue;
            }
            std::string dito = sanitizar(ep.usuario);
            if (dito.size() > 160) dito = dito.substr(0, 160);
            const bool pergunta =
                ep.usuario.find('?') != std::string::npos;
            junta(std::string(pergunta ? "Ele já perguntou: "
                                       : "Ele já contou: ") +
                  dito);
            contexto_conhecido += ep.usuario + "\n" + ep.resposta + "\n";
            ++n_ep;
        }
    }
    // Opiniao: tema extraido de "acha de X"/"opiniao sobre X"; frase
    // natural, sem rotulo de engrenagem. Sem experiencia, nada entra.
    {
        std::string tema;
        for (const char* marca : {"acha de ", "opiniao sobre ", "opinião sobre "}) {
            size_t pos = nf.find(marca);
            if (pos != std::string::npos) { tema = fala.substr(pos + std::string(marca).size()); break; }
        }
        while (!tema.empty() && (tema.back()=='?'||tema.back()=='.'||tema.back()==' ')) tema.pop_back();
        if (!tema.empty()) {
            ig.tema_atual = tema;
            auto op = ig.opiniao.opiniao(tema);
            if (op.tem)
                junta(std::string(op.valencia < 0 ? "Você não gosta de " : "Você gosta de ") + tema +
                      " por experiência própria; se perguntarem, diga sua posição.");
            else
                junta("Você ainda não tem opinião própria sobre " + tema +
                      "; se perguntarem, admita isso sem inventar.");
        }
    }
    // Humor só quando perguntado; nunca por intensidade sozinha.
    if (pede_estado) {
        junta(frase_humor(ig.emocao.atual().nome));
        ig.emocao_injetada = ig.emocao.atual().nome;
    }
    return bloco;
}

std::string pos_turno(Integracao& ig, const std::string& fala,
                      const std::string& resposta,
                      const std::string& contexto_conhecido,
                      const std::string& origem,
                      std::string& resposta_honesta,
                      bool& fatos_mudaram) {
    size_t fatos_antes = ig.memoria.fatos().size();
    VereditoGate v = conferir(fala, resposta, contexto_conhecido);
    // Corrigida (metalinguagem removida ou frase certa) é o que fica
    // guardado; a nota devolvida é a frase natural a mostrar.
    resposta_honesta = !v.resposta_corrigida.empty()
                           ? v.resposta_corrigida
                           : (v.aceita ? resposta : v.nota);
    ig.ultimo_gate = v.aceita ? "aceita" : ("rejeitada: " + v.nota);
    if (ig.vocab_ok && !v.palavras_novas.empty()) {
        ig.vocabulario.registrar(v.palavras_novas, origem);
        ig.vocabulario.salvar();
    }
    if (!ig.tema_atual.empty())
        ig.opiniao.detectar_e_registrar(fala, ig.tema_atual, origem);
    // Emoção perguntada e não nomeada pelo modelo: o cérebro nomeia o
    // próprio estado funcional (nota honesta, sem fingir sentimento).
    std::string nota_emocao;
    if (!ig.emocao_injetada.empty() && v.aceita) {
        const std::string nr = norm(resposta);
        const std::string ne = norm(ig.emocao_injetada);
        if (nr.find(ne) == std::string::npos) {
            // "Agora você está calma." (sinal) -> "Estou calma, Senhor."
            std::string humor = frase_humor(ig.emocao_injetada);
            const std::string pre = "Agora você está ";
            std::string adjetivo = humor.rfind(pre, 0) == 0
                ? humor.substr(pre.size()) : ig.emocao_injetada;
            if (!adjetivo.empty() && adjetivo.back() == '.') adjetivo.pop_back();
            nota_emocao = "Estou " + adjetivo + ", Senhor.";
            resposta_honesta = nota_emocao;
        }
    }
    ig.emocao_injetada.clear();  // vale só pro turno em que foi injetada
    ig.memoria.registrar(fala, resposta_honesta, origem);
    ig.emocao.atualizar(fala, resposta_honesta);
    fatos_mudaram = ig.memoria.fatos().size() != fatos_antes;
    if (!nota_emocao.empty()) {
        ig.ultimo_gate = "emocao nomeada pelo cerebro";
        return nota_emocao;
    }
    return v.aceita ? std::string() : v.nota;
}

std::string relatorio(const Integracao& ig) {
    auto est = ig.emocao.atual();
    return "cerebro (beta) em " + ig.dir + "\n" + ig.memoria.relatorio() +
           "\nemocao funcional: " + est.nome + " (" + est.motivo + ")" +
           "\npalavras reconstruídas: " + std::to_string(ig.vocabulario.total()) +
           "\n" + ig.opiniao.relatorio() +
           "\n" + ig.ramificacoes.relatorio(ig.galho_id) +
           "ultimo gate: " + (ig.ultimo_gate.empty() ? std::string("(nenhum turno ainda)") : ig.ultimo_gate) + "\n";
}
std::string palavras(const Integracao& ig) { return ig.vocabulario.relatorio(); }

} // namespace luna::cerebro
