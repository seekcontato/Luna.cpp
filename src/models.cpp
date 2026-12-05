#include "luna/models.h"
#include "luna/gguf.h"
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <set>

namespace fs = std::filesystem;

namespace luna {

static std::string to_lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

static bool is_gguf_file(const fs::path& p) {
    return to_lower(p.extension().string()) == ".gguf";
}

static ModelEntry entry_from_path(const fs::path& p) {
    ModelEntry m;
    m.path = p.string();
    m.filename = p.filename().string();
    std::error_code szec;
    m.size_mb = (uint64_t)fs::file_size(p, szec) / (1024 * 1024);

    // Leitura rápida só pra pegar a arquitetura — GgufFile usa mmap,
    // então isso não copia o arquivo inteiro pra memória, só lê os
    // metadados do início do arquivo.
    GgufFile g;
    if (g.load(m.path)) { m.arch = g.arch(); m.load_ok = true; }
    else { m.arch = "?"; m.load_ok = false; }
    return m;
}

std::vector<ModelEntry> discover_models(const std::string& dir) {
    std::vector<ModelEntry> out;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return out;

    for (auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        auto p = entry.path();
        if (!is_gguf_file(p)) continue;
        out.push_back(entry_from_path(p));
    }

    std::sort(out.begin(), out.end(), [](const ModelEntry& a, const ModelEntry& b) {
        return a.filename < b.filename;
    });
    return out;
}

bool resolve_model_path(const std::string& query,
                         const std::vector<std::string>& search_dirs,
                         std::string& out_path,
                         std::vector<ModelEntry>& candidates) {
    candidates.clear();

    // 1) caminho direto que já existe — usa sem procurar em nada
    std::error_code ec;
    if (fs::exists(query, ec) && fs::is_regular_file(query, ec)) {
        out_path = query;
        return true;
    }

    // 2) procura por substring (case-insensitive) do nome do arquivo em
    //    cada diretório de busca
    std::string q = to_lower(query);
    for (auto& dir : search_dirs) {
        for (auto& m : discover_models(dir)) {
            if (to_lower(m.filename).find(q) != std::string::npos)
                candidates.push_back(m);
        }
    }

    if (candidates.size() == 1) {
        out_path = candidates[0].path;
        return true;
    }
    return false; // 0 ou >1 — chamador decide o que mostrar
}

// ---------------------------------------------------------------------------
// Busca de modelos (scan)
// ---------------------------------------------------------------------------

static std::string home_dir() {
    const char* h = std::getenv("HOME");
    if (h && *h) return h;
    h = std::getenv("USERPROFILE");  // Windows
    if (h && *h) return h;
    return "";
}

static void add_unique(std::vector<std::string>& out, const std::string& dir) {
    if (dir.empty()) return;
    for (auto& d : out) if (d == dir) return;
    out.push_back(dir);
}

std::vector<std::string> default_model_dirs() {
    std::vector<std::string> dirs;
    // Variável de ambiente primeiro: o usuário manda onde estão os modelos.
    // Aceita vários caminhos separados por ':' (PATH do Unix).
    if (const char* env = std::getenv("LUNA_MODELS_DIR")) {
        std::string s = env;
        size_t pos = 0;
        while (pos <= s.size()) {
            size_t sep = s.find(':', pos);
            add_unique(dirs, trim(s.substr(pos, sep == std::string::npos ? sep : sep - pos)));
            if (sep == std::string::npos) break;
            pos = sep + 1;
        }
    }
    add_unique(dirs, "models");
    add_unique(dirs, "Modelos");  // pasta "Modelos" do Android (ex: /storage/emulated/0/Modelos)
    add_unique(dirs, ".");
    std::string home = home_dir();
    if (!home.empty()) {
        add_unique(dirs, home + "/models");
        add_unique(dirs, home + "/Modelos");
        add_unique(dirs, home + "/.luna/models");
        add_unique(dirs, home + "/Download");
        add_unique(dirs, home + "/storage/downloads");  // Termux: storage compartilhado
        add_unique(dirs, home + "/storage/shared/Modelos");  // Termux: /storage/emulated/0/Modelos
    }
    add_unique(dirs, "/sdcard/Download");
    add_unique(dirs, "/storage/emulated/0/Download");
    add_unique(dirs, "/storage/emulated/0/Modelos");  // pasta "Modelos" do Android
    return dirs;
}

// Pastas que claramente não guardam modelos: entrar nelas só faria o
// scan varrer o celular/PC inteiro à toa (e travar no Termux).
static bool skip_dir_name(const std::string& name) {
    static const char* skip[] = {
        ".git", ".cache", ".Trash", "node_modules", "__pycache__",
        "Android", "DCIM", "Pictures", "Music", "Movies", "Alarms",
        "Ringtones", "Notifications", "Podcasts",
    };
    std::string low = to_lower(name);
    for (auto* s : skip) if (low == s) return true;
    // Pastas ocultas (começam com '.') também não guardam modelos —
    // a raiz em si (ex: ~/.luna/models) já é passada explicitamente,
    // então pular as subpastas ocultas não perde nada.
    if (!name.empty() && name[0] == '.') return true;
    return false;
}

std::vector<ModelEntry> scan_models(const std::vector<std::string>& roots, int max_depth) {
    std::vector<ModelEntry> out;
    if (max_depth < 0) max_depth = 0;
    const size_t kMaxFiles = 1000;
    std::set<std::string> seen;  // caminho canônico: mesma pasta por dois nomes não duplica

    for (auto& root : roots) {
        std::error_code ec;
        if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
        fs::path canon = fs::canonical(root, ec);
        if (ec) canon = fs::absolute(root, ec);
        std::string canon_str = canon.string();
        if (!seen.insert(canon_str).second) continue;  // raiz já varrida por outro nome

        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        fs::recursive_directory_iterator end;
        for (; it != end; it.increment(ec)) {
            if (ec) break;
            if (out.size() >= kMaxFiles) break;
            const fs::path& p = it->path();
            std::error_code sec;
            if (it->is_directory(sec)) {
                if (it.depth() > max_depth) { it.disable_recursion_pending(); continue; }
                if (skip_dir_name(p.filename().string())) it.disable_recursion_pending();
                continue;
            }
            if (it.depth() > max_depth) continue;
            if (!it->is_regular_file(sec)) continue;
            if (!is_gguf_file(p)) continue;
            // Mesmo arquivo alcançado por dois caminhos (link, bind mount).
            fs::path fcanon = fs::canonical(p, sec);
            std::string key = sec ? p.string() : fcanon.string();
            if (!seen.insert(key).second) continue;
            out.push_back(entry_from_path(p));
        }
    }

    std::sort(out.begin(), out.end(), [](const ModelEntry& a, const ModelEntry& b) {
        if (a.filename != b.filename) return a.filename < b.filename;
        return a.path < b.path;
    });
    return out;
}

std::vector<ModelEntry> scan_models_default() {
    return scan_models(default_model_dirs(), 3);
}

bool select_model_by_input(const std::vector<ModelEntry>& models,
                           const std::string& input,
                           std::string& out_path,
                           std::vector<ModelEntry>& candidates) {
    candidates.clear();
    std::string s = trim(input);
    if (s.empty() || models.empty()) return false;

    // Número: posição na lista (1 = primeiro).
    bool all_digits = true;
    for (char c : s) if (!std::isdigit((unsigned char)c)) all_digits = false;
    if (all_digits) {
        long n = std::strtol(s.c_str(), nullptr, 10);
        if (n >= 1 && n <= (long)models.size()) {
            out_path = models[(size_t)n - 1].path;
            return true;
        }
        return false;  // fora da lista: não adivinha
    }

    // Nome parcial (sem diferenciar maiúsculas/minúsculas).
    std::string q = to_lower(s);
    for (auto& m : models) {
        if (to_lower(m.filename).find(q) != std::string::npos ||
            to_lower(m.path).find(q) != std::string::npos)
            candidates.push_back(m);
    }
    if (candidates.size() == 1) {
        out_path = candidates[0].path;
        return true;
    }
    return false;  // 0 ou >1 — chamador mostra as opções
}

}
