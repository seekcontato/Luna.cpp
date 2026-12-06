#pragma once
#include <string>
#include <vector>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <cstdint>
#include <cstdio>

namespace luna {

// -----------------------------------------------------------------------------
// Cérebro: memória de longo prazo em disco, sem limite prático de tamanho.
//
// O modelo só enxerga uma janela de contexto pequena (limitada pelo KV cache
// na RAM). O cérebro é o que fica FORA dessa janela: tudo que foi dito e
// lembrado é gravado em disco (memories.jsonl, só-acrescenta) e, a cada
// mensagem, as lembranças mais relevantes são buscadas (BM25 sobre palavras,
// sem dependência externa) e entregues ao modelo dentro do contexto.
//
// Isso NÃO é um contexto de 1 milhão de tokens — é memória de 1 milhão (ou
// mais) de lembranças com recuperação por relevância. A busca padrão é por
// palavras (BM25, com acento/plural normalizados); desde a 1.7.0 ela
// também pode ser semântica (cosseno do embedding da lembrança) ou
// híbrida (meio BM25, meio cosseno) — ver SearchMode em brain.h e o
// comando `luna brain buscar --modo ...`.
// -----------------------------------------------------------------------------

struct Memory {
    uint64_t    id = 0;
    int64_t     ts = 0;
    std::string kind;        // "fato" (explícito), "episodio" (trecho de conversa)
    std::string text;
    float       importance = 1.0f;
    bool        deleted = false;
    // Embedding semântico (1.7.0): vetor normalizado (norma 1) do texto,
    // guardado no memories.jsonl junto com a lembrança. Vazio = a
    // lembrança ainda não foi indexada (busca léxica continua valendo).
    std::vector<float> embedding;
    std::string embed_model; // modelo que gerou o vetor (ex: "Qwen2.5-0.5B")
    bool has_embedding() const { return !embedding.empty(); }
};

struct Recall {
    uint64_t    id = 0;
    float       score = 0.f;
    int64_t     ts = 0;
    std::string kind;
    std::string text;
    // Componentes do score (1.7.0), para mostrar de onde veio o ranking:
    // bm25 = score BM25 bruto (0 quando não houve termo em comum),
    // cos_sim = similaridade de cosseno (-1..1; 0 quando a lembrança não
    // tem embedding). No modo léxico, cos_sim fica 0; no semântico, bm25
    // fica 0; no híbrido, os dois são preenchidos.
    float       bm25 = 0.f;
    float       cos_sim = 0.f;
};

// Modo de busca do cérebro (1.7.0).
enum class SearchMode {
    Lexical,   // BM25 por palavras (o de sempre)
    Semantic,  // só cosseno do embedding (lembranças sem embedding ficam fora)
    Hybrid,    // 0.5 * BM25 normalizado + 0.5 * cosseno normalizado
};

class Brain {
public:
    ~Brain();
    // Cria o diretório se não existir e carrega memories.jsonl.
    bool open(const std::string& dir);
    const std::string& dir() const { return dir_; }

    // Retorna o id novo, ou 0 se texto vazio / duplicado exato.
    uint64_t add(const std::string& kind, const std::string& text, float importance = 1.0f);
    bool     forget(uint64_t id);

    std::vector<Recall> search(const std::string& query, int k, float min_score = 0.f) const;
    // Busca com modo explícito. No modo semântico/híbrido, query_emb é o
    // embedding da pergunta (normalizado); sem ele, o modo semântico
    // devolve vazio e o híbrido cai para o léxico. min_score, no modo
    // semântico, é o cosseno mínimo (padrão 0 = qualquer semelhança
    // positiva); no híbrido, é o score combinado mínimo (0..1).
    std::vector<Recall> search_mode(const std::string& query, int k, float min_score,
                                    SearchMode mode, const std::vector<float>* query_emb = nullptr) const;
    // Busca só por cosseno: ranqueia as lembranças COM embedding.
    std::vector<Recall> search_semantic(const std::vector<float>& query_emb, int k,
                                        float min_score = 0.f) const;
    std::vector<Recall> recent(int n) const;
    bool get(uint64_t id, Memory& out) const;

    // ---- Embeddings (1.7.0) ----
    // Grava o embedding de uma lembrança (linha {"emb_id":...} no
    // memories.jsonl, só-acrescenta como o resto do arquivo). O vetor é
    // copiado; devolve false se o id não existe ou o vetor é vazio.
    bool set_embedding(uint64_t id, const std::vector<float>& vec, const std::string& model);
    // Quantas lembranças vivas já têm embedding, e a dimensão dele
    // (0 quando nenhuma tem).
    size_t embedding_count() const;
    int    embedding_dim() const;
    // Calcula o embedding das lembranças vivas que ainda não têm um,
    // chamando embed(texto) para cada uma. Devolve quantas foram
    // indexadas; *failed (quando não nulo) conta as que falharam
    // (embed() devolveu vetor vazio) e seguem sem embedding.
    // O modelo que gerou os vetores vai em `model` (só para registro).
    size_t reindex_missing(const std::function<std::vector<float>(const std::string&)>& embed,
                           const std::string& model, size_t* failed = nullptr);

    size_t   size() const;           // lembranças vivas
    uint64_t file_bytes() const;     // tamanho de memories.jsonl

private:
    mutable std::mutex mu_;
    std::string dir_;
    FILE*       out_ = nullptr;

    std::vector<Memory>                          docs_;
    std::unordered_map<uint64_t, uint32_t>       id_to_idx_;
    std::vector<uint32_t>                        doc_len_;
    std::unordered_map<std::string, std::vector<std::pair<uint32_t, uint16_t>>> postings_;
    std::unordered_set<size_t>                   text_hashes_;
    uint64_t next_id_ = 1;
    uint64_t live_ = 0;
    uint64_t total_len_ = 0;

    void index_doc(uint32_t idx);
    bool write_line(const std::string& line);
    // BM25 bruto por documento (sem importância e sem filtro) — base
    // comum do modo léxico e do híbrido.
    std::unordered_map<uint32_t, float> bm25_raw(const std::string& query) const;
};

// "~/.luna/brain" (ou $LUNA_BRAIN_DIR; cai pra ./brain se não achar HOME)
std::string default_brain_dir();

// Texto em minúsculas, sem acento, separado por espaço — usado na busca e
// na detecção de frases tipo "lembre que ...".
std::string brain_fold(const std::string& s);

// ---- Sessões: histórico de conversa salvo em disco, uma por nome ----
struct Turn { std::string user, assistant; };

std::vector<Turn>        session_load(const std::string& brain_dir, const std::string& name);
bool                     session_append(const std::string& brain_dir, const std::string& name, const Turn& t);
bool                     session_clear(const std::string& brain_dir, const std::string& name);
std::vector<std::string> session_list(const std::string& brain_dir);
std::string              session_sanitize(const std::string& name);

}
