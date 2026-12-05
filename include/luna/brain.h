#pragma once
#include <string>
#include <vector>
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
// mais) de lembranças com recuperação por relevância. A busca é por
// palavras (com acento/plural normalizados), não semântica.
// -----------------------------------------------------------------------------

struct Memory {
    uint64_t    id = 0;
    int64_t     ts = 0;
    std::string kind;        // "fato" (explícito), "episodio" (trecho de conversa)
    std::string text;
    float       importance = 1.0f;
    bool        deleted = false;
};

struct Recall {
    uint64_t    id = 0;
    float       score = 0.f;
    int64_t     ts = 0;
    std::string kind;
    std::string text;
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
    std::vector<Recall> recent(int n) const;
    bool get(uint64_t id, Memory& out) const;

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
