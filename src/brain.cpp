#include "luna/brain.h"
#include "luna/jsonlite.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>

namespace fs = std::filesystem;

namespace luna {

// ---------------------------------------------------------------------------
// Normalização de texto: minúsculas, sem acento (Latin-1 em UTF-8), tudo que
// não é letra/dígito vira separador.
// ---------------------------------------------------------------------------
static char fold_latin1(unsigned cp) {
    if ((cp >= 0xC0 && cp <= 0xC5) || (cp >= 0xE0 && cp <= 0xE5)) return 'a';
    if (cp == 0xC7 || cp == 0xE7) return 'c';
    if ((cp >= 0xC8 && cp <= 0xCB) || (cp >= 0xE8 && cp <= 0xEB)) return 'e';
    if ((cp >= 0xCC && cp <= 0xCF) || (cp >= 0xEC && cp <= 0xEF)) return 'i';
    if (cp == 0xD1 || cp == 0xF1) return 'n';
    if ((cp >= 0xD2 && cp <= 0xD6) || (cp >= 0xF2 && cp <= 0xF6)) return 'o';
    if ((cp >= 0xD9 && cp <= 0xDC) || (cp >= 0xF9 && cp <= 0xFC)) return 'u';
    if (cp == 0xDD || cp == 0xFD || cp == 0xFF) return 'y';
    return 0;
}

std::string brain_fold(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = (unsigned char)s[i];
        char r = 0;
        if (c < 0x80) {
            if (std::isalnum(c)) r = (char)std::tolower(c);
        } else if (c == 0xC3 && i + 1 < s.size()) {
            r = fold_latin1(0xC0 + ((unsigned char)s[i + 1] - 0x80));
            ++i;
        } else {
            while (i + 1 < s.size() && ((unsigned char)s[i + 1] & 0xC0) == 0x80) ++i;
        }
        if (r) out += r;
        else if (!out.empty() && out.back() != ' ') out += ' ';
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

static const std::set<std::string>& stopwords() {
    static const std::set<std::string> sw = {
        "que","com","nao","uma","dos","como","mas","foi","ele","das","tem","seu","sua","ser",
        "quando","muito","nos","ainda","para","por","mais","pelo","pela","isso","esse","essa",
        "este","esta","aqui","onde","qual","quem","voce","eles","elas","meu","minha","nem",
        "the","and","for","are","with","that","this","you","was","have","not","from","what",
        "usuario","assistente"
    };
    return sw;
}

static std::vector<std::string> terms_of(const std::string& text) {
    std::string f = brain_fold(text);
    std::vector<std::string> out;
    size_t p = 0;
    while (p < f.size()) {
        size_t e = f.find(' ', p);
        if (e == std::string::npos) e = f.size();
        std::string w = f.substr(p, e - p);
        p = e + 1;
        if (w.size() < 3 || stopwords().count(w)) continue;
        if (w.size() > 6) w.resize(6);   // "stem" bruto: memoria/memorias/memorizar casam
        out.push_back(std::move(w));
    }
    return out;
}

std::string default_brain_dir() {
    if (const char* e = std::getenv("LUNA_BRAIN_DIR")) if (*e) return e;
#if defined(_WIN32)
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (home && *home) return (fs::path(home) / ".luna" / "brain").string();
    return "brain";
}

// ---------------------------------------------------------------------------
Brain::~Brain() { if (out_) std::fclose(out_); }

bool Brain::write_line(const std::string& line) {
    if (!out_) return false;
    std::fwrite(line.data(), 1, line.size(), out_);
    std::fputc('\n', out_);
    return std::fflush(out_) == 0;
}

void Brain::index_doc(uint32_t idx) {
    const Memory& m = docs_[idx];
    std::unordered_map<std::string, uint16_t> tf;
    uint32_t len = 0;
    for (auto& t : terms_of(m.text)) {
        auto& c = tf[t];
        if (c < 65535) ++c;
        ++len;
    }
    doc_len_[idx] = len;
    total_len_ += len;
    for (auto& kv : tf) postings_[kv.first].emplace_back(idx, kv.second);
}

bool Brain::open(const std::string& dir) {
    std::lock_guard<std::mutex> lk(mu_);
    dir_ = dir;
    std::error_code ec;
    fs::create_directories(fs::path(dir) / "sessions", ec);
    if (ec) return false;

    std::string path = (fs::path(dir) / "memories.jsonl").string();
    {
        std::ifstream f(path, std::ios::binary);
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            double did = 0;
            std::string tmp;
            if (line.find("\"del\"") != std::string::npos && json::get_number(line, "del", did)) {
                auto it = id_to_idx_.find((uint64_t)did);
                if (it != id_to_idx_.end() && !docs_[it->second].deleted) {
                    docs_[it->second].deleted = true;
                    --live_;
                    total_len_ -= doc_len_[it->second];
                }
                continue;
            }
            Memory m;
            double n = 0;
            if (!json::get_number(line, "id", n)) continue;
            m.id = (uint64_t)n;
            if (json::get_number(line, "ts", n)) m.ts = (int64_t)n;
            if (json::get_number(line, "imp", n)) m.importance = (float)n;
            json::get_string(line, "kind", m.kind);
            if (!json::get_string(line, "text", m.text)) continue;
            uint32_t idx = (uint32_t)docs_.size();
            id_to_idx_[m.id] = idx;
            if (m.id >= next_id_) next_id_ = m.id + 1;
            text_hashes_.insert(std::hash<std::string>{}(m.text));
            docs_.push_back(std::move(m));
            doc_len_.push_back(0);
            index_doc(idx);
            ++live_;
        }
    }
    out_ = std::fopen(path.c_str(), "ab");
    return out_ != nullptr;
}

uint64_t Brain::add(const std::string& kind, const std::string& text, float importance) {
    std::lock_guard<std::mutex> lk(mu_);
    if (text.empty() || !out_) return 0;
    // Importância fora da faixa (NaN, negativa, gigante) distorcia o
    // ranking do BM25 para sempre: trava em [0, 5].
    if (!(importance >= 0.f)) importance = 1.0f;
    if (importance > 5.f) importance = 5.f;
    size_t h = std::hash<std::string>{}(text);
    if (text_hashes_.count(h)) return 0;

    Memory m;
    m.id = next_id_++;
    m.ts = (int64_t)std::time(nullptr);
    m.kind = kind;
    m.text = text;
    m.importance = importance;

    char head[96];
    std::snprintf(head, sizeof(head), "{\"id\":%llu,\"ts\":%lld,\"imp\":%.2f,\"kind\":\"",
                  (unsigned long long)m.id, (long long)m.ts, importance);
    std::string line = std::string(head) + json::escape(kind) + "\",\"text\":\"" + json::escape(text) + "\"}";
    if (!write_line(line)) return 0;

    text_hashes_.insert(h);
    uint32_t idx = (uint32_t)docs_.size();
    id_to_idx_[m.id] = idx;
    docs_.push_back(m);
    doc_len_.push_back(0);
    index_doc(idx);
    ++live_;
    return m.id;
}

bool Brain::forget(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = id_to_idx_.find(id);
    if (it == id_to_idx_.end() || docs_[it->second].deleted) return false;
    if (!write_line("{\"del\":" + std::to_string((unsigned long long)id) + "}")) return false;
    docs_[it->second].deleted = true;
    text_hashes_.erase(std::hash<std::string>{}(docs_[it->second].text));
    --live_;
    total_len_ -= doc_len_[it->second];
    return true;
}

static Recall to_recall(const Memory& m, float score) {
    Recall r;
    r.id = m.id; r.score = score; r.ts = m.ts; r.kind = m.kind; r.text = m.text;
    return r;
}

std::vector<Recall> Brain::search(const std::string& query, int k, float min_score) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Recall> out;
    if (live_ == 0 || k <= 0) return out;

    auto qterms = terms_of(query);
    std::sort(qterms.begin(), qterms.end());
    qterms.erase(std::unique(qterms.begin(), qterms.end()), qterms.end());
    if (qterms.empty()) return out;

    const float k1 = 1.2f, b = 0.75f;
    float avgdl = live_ ? (float)total_len_ / (float)live_ : 1.f;
    if (avgdl < 1.f) avgdl = 1.f;

    std::unordered_map<uint32_t, float> score;
    for (auto& t : qterms) {
        auto it = postings_.find(t);
        if (it == postings_.end()) continue;
        float df = (float)it->second.size();
        float idf = std::log(1.f + ((float)live_ - df + 0.5f) / (df + 0.5f));
        if (idf < 0.05f) idf = 0.05f;
        for (auto& pr : it->second) {
            if (docs_[pr.first].deleted) continue;
            float tf = (float)pr.second;
            float dl = (float)doc_len_[pr.first];
            score[pr.first] += idf * (tf * (k1 + 1.f)) / (tf + k1 * (1.f - b + b * dl / avgdl));
        }
    }

    std::vector<std::pair<float, uint32_t>> ranked;
    ranked.reserve(score.size());
    for (auto& kv : score) {
        const Memory& m = docs_[kv.first];
        float s = kv.second * (0.75f + 0.25f * m.importance);
        if (s >= min_score) ranked.emplace_back(s, kv.first);
    }
    size_t take = std::min<size_t>((size_t)k, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + take, ranked.end(),
        [](auto& a, auto& c) { return a.first != c.first ? a.first > c.first : a.second > c.second; });
    for (size_t i = 0; i < take; ++i) out.push_back(to_recall(docs_[ranked[i].second], ranked[i].first));
    return out;
}

std::vector<Recall> Brain::recent(int n) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Recall> out;
    for (size_t i = docs_.size(); i-- > 0 && (int)out.size() < n;)
        if (!docs_[i].deleted) out.push_back(to_recall(docs_[i], 0.f));
    return out;
}

bool Brain::get(uint64_t id, Memory& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = id_to_idx_.find(id);
    if (it == id_to_idx_.end() || docs_[it->second].deleted) return false;
    out = docs_[it->second];
    return true;
}

size_t Brain::size() const { std::lock_guard<std::mutex> lk(mu_); return (size_t)live_; }

uint64_t Brain::file_bytes() const {
    std::error_code ec;
    auto n = fs::file_size(fs::path(dir_) / "memories.jsonl", ec);
    return ec ? 0 : (uint64_t)n;
}

// ---------------------------------------------------------------------------
// Sessões
// ---------------------------------------------------------------------------
std::string session_sanitize(const std::string& name) {
    std::string out;
    for (char c : name)
        if (std::isalnum((unsigned char)c) || c == '-' || c == '_') out += c;
    if (out.empty()) out = "padrao";
    if (out.size() > 64) out.resize(64);
    return out;
}

static std::string session_path(const std::string& dir, const std::string& name) {
    return (fs::path(dir) / "sessions" / (session_sanitize(name) + ".jsonl")).string();
}

std::vector<Turn> session_load(const std::string& dir, const std::string& name) {
    std::vector<Turn> out;
    std::ifstream f(session_path(dir, name), std::ios::binary);
    std::string line;
    while (std::getline(f, line)) {
        Turn t;
        if (json::get_string(line, "u", t.user) && json::get_string(line, "a", t.assistant))
            out.push_back(std::move(t));
    }
    return out;
}

bool session_append(const std::string& dir, const std::string& name, const Turn& t) {
    std::error_code ec;
    fs::create_directories(fs::path(dir) / "sessions", ec);
    std::ofstream f(session_path(dir, name), std::ios::binary | std::ios::app);
    if (!f) return false;
    f << "{\"u\":\"" << json::escape(t.user) << "\",\"a\":\"" << json::escape(t.assistant) << "\"}\n";
    return (bool)f;
}

bool session_clear(const std::string& dir, const std::string& name) {
    std::error_code ec;
    fs::remove(session_path(dir, name), ec);
    return !ec;
}

std::vector<std::string> session_list(const std::string& dir) {
    std::vector<std::string> out;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(fs::path(dir) / "sessions", ec)) {
        if (e.is_regular_file() && e.path().extension() == ".jsonl")
            out.push_back(e.path().stem().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

}
