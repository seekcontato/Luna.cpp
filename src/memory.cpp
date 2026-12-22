#include "luna/memory.h"
#include "luna/jsonlite.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace luna {
namespace {
namespace fs = std::filesystem;

constexpr size_t kMaxMemoryBytes = 2048;
constexpr size_t kMaxLineBytes = 8192;

std::string trim(std::string s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::unordered_set<std::string> terms(const std::string& text) {
    static const std::unordered_set<std::string> stop = {
        "a", "as", "o", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
        "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "que", "e", "ou",
        "ao", "aos", "se", "me", "te", "lhe", "isso", "essa", "esse", "aquele", "aquela",
        "eu", "tu", "ele", "ela", "meu", "minha", "seu", "sua", "the", "a", "an", "of",
        "to", "in", "on", "for", "and", "or", "is", "are", "what", "how", "who", "when"
    };
    std::unordered_set<std::string> out;
    std::string word;
    auto flush = [&] {
        if (word.size() >= 2 && !stop.count(word)) out.insert(word);
        word.clear();
    };
    for (unsigned char c : text) {
        if (c >= 0x80 || std::isalnum(c)) word.push_back((char)std::tolower(c));
        else flush();
    }
    flush();
    return out;
}

bool replace_file(const fs::path& tmp, const fs::path& dst, std::string* error) {
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (!ec) return true;
#if defined(_WIN32)
    // std::filesystem::rename não substitui destino no Windows; mantém o
    // caminho normal atômico nos sistemas POSIX e usa fallback no Windows.
    std::error_code remove_ec;
    fs::remove(dst, remove_ec);
    ec.clear();
    fs::rename(tmp, dst, ec);
#endif
    if (ec) {
        if (error) *error = "não foi possível substituir o arquivo de memória: " + ec.message();
        return false;
    }
    return true;
}

} // namespace

MemoryStore::MemoryStore(std::string path)
    : path_(path.empty() ? default_path() : std::move(path)) {}

std::string MemoryStore::default_path() {
    if (const char* override_path = std::getenv("LUNA_MEMORY_FILE"))
        if (*override_path) return override_path;
    const char* home = std::getenv("HOME");
    if (!home || !*home) home = std::getenv("USERPROFILE");
    if (!home || !*home) return {};
    return (fs::path(home) / ".luna" / "memories.jsonl").string();
}

bool MemoryStore::load(std::string* error) {
    entries_.clear();
    next_id_ = 1;
    if (path_.empty()) {
        if (error) *error = "diretório pessoal indisponível; defina LUNA_MEMORY_FILE";
        return false;
    }
    std::ifstream in(path_, std::ios::binary);
    if (!in) {
        std::error_code ec;
        if (!fs::exists(path_, ec)) return true;
        if (error) *error = "não foi possível ler o arquivo de memória";
        return false;
    }
    std::string line;
    size_t count = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line.size() > kMaxLineBytes || ++count > 10000 || line.back() != '}') continue;
        double id_num = 0;
        std::string text;
        if (!json::get_number(line, "id", id_num) || id_num < 1 ||
            !json::get_string(line, "text", text) || text.empty() || text.size() > kMaxMemoryBytes)
            continue;
        const uint64_t id = (uint64_t)id_num;
        entries_.push_back({id, std::move(text)});
        if (id >= next_id_) next_id_ = id + 1;
    }
    if (in.bad()) {
        if (error) *error = "erro durante a leitura do arquivo de memória";
        return false;
    }
    return true;
}

bool MemoryStore::write_all(std::string* error) {
    if (path_.empty()) {
        if (error) *error = "diretório pessoal indisponível; defina LUNA_MEMORY_FILE";
        return false;
    }
    const fs::path dst(path_);
    std::error_code ec;
    if (!dst.parent_path().empty()) fs::create_directories(dst.parent_path(), ec);
    if (ec) {
        if (error) *error = "não foi possível criar a pasta privada de memória: " + ec.message();
        return false;
    }
    fs::path tmp = dst;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            if (error) *error = "não foi possível criar o arquivo temporário de memória";
            return false;
        }
        for (const auto& e : entries_)
            out << "{\"id\":" << e.id << ",\"text\":\"" << json::escape(e.text) << "\"}\n";
        out.flush();
        if (!out) {
            if (error) *error = "falha ao gravar o arquivo de memória";
            out.close();
            fs::remove(tmp, ec);
            return false;
        }
    }
    fs::permissions(tmp, fs::perms::owner_read | fs::perms::owner_write,
                    fs::perm_options::replace, ec);
    ec.clear();
    if (!replace_file(tmp, dst, error)) {
        fs::remove(tmp, ec);
        return false;
    }
    ec.clear();
    fs::permissions(dst, fs::perms::owner_read | fs::perms::owner_write,
                    fs::perm_options::replace, ec);
    return true;
}

bool MemoryStore::add(const std::string& raw, uint64_t* id, std::string* error) {
    std::string text = trim(raw);
    if (text.empty()) {
        if (error) *error = "a nota está vazia";
        return false;
    }
    if (text.size() > kMaxMemoryBytes) {
        if (error) *error = "a nota excede o limite de 2.048 bytes";
        return false;
    }
    std::string load_error;
    if (!load(&load_error)) {
        if (error) *error = load_error;
        return false;
    }
    MemoryEntry entry{next_id_++, std::move(text)};
    entries_.push_back(entry);
    if (!write_all(error)) {
        entries_.pop_back();
        --next_id_;
        return false;
    }
    if (id) *id = entry.id;
    return true;
}

bool MemoryStore::erase(uint64_t id, std::string* error) {
    std::string load_error;
    if (!load(&load_error)) {
        if (error) *error = load_error;
        return false;
    }
    auto it = std::find_if(entries_.begin(), entries_.end(), [&](const MemoryEntry& e) { return e.id == id; });
    if (it == entries_.end()) {
        if (error) *error = "não existe memória com esse id";
        return false;
    }
    const MemoryEntry removed = *it;
    entries_.erase(it);
    if (!write_all(error)) {
        entries_.push_back(removed);
        return false;
    }
    return true;
}

bool MemoryStore::clear(std::string* error) {
    std::string load_error;
    if (!load(&load_error)) {
        if (error) *error = load_error;
        return false;
    }
    auto old = std::move(entries_);
    entries_.clear();
    if (!write_all(error)) {
        entries_ = std::move(old);
        return false;
    }
    return true;
}

std::vector<MemoryEntry> MemoryStore::recall(const std::string& query, size_t limit) const {
    std::vector<MemoryEntry> result;
    const auto q = terms(query);
    if (q.empty() || limit == 0) return result;
    std::vector<std::pair<double, size_t>> scores;
    scores.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto m = terms(entries_[i].text);
        if (m.empty()) continue;
        size_t overlap = 0;
        for (const auto& t : q) if (m.count(t)) ++overlap;
        if (!overlap) continue;
        double score = (double)overlap / std::sqrt((double)q.size() * (double)m.size());
        if (entries_[i].text.find(query) != std::string::npos) score += 0.25;
        if (score >= 0.12) scores.emplace_back(score, i);
    }
    std::stable_sort(scores.begin(), scores.end(), [&](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return entries_[a.second].id > entries_[b.second].id;
    });
    for (size_t i = 0; i < std::min(limit, scores.size()); ++i)
        result.push_back(entries_[scores[i].second]);
    return result;
}

} // namespace luna
