#include "luna/cerebro_ramificacoes.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace luna::cerebro {
namespace {

constexpr const char* kCabecalho = "# luna-cerebro-ramificacoes v1";
constexpr const char* kArquivo = "ramificacoes.tsv";
constexpr std::size_t kMaxTurnos = 60;     // por galho; o resto vira resumo
constexpr std::size_t kMaxResumo = 1600;   // caracteres
constexpr std::size_t kMaxGalhos = 64;

std::string escapar(const std::string& t) {
    std::string o;
    for (char c : t) {
        switch (c) {
            case '\\': o += "\\\\"; break;
            case '\t': o += "\\t"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            default: o += c; break;
        }
    }
    return o;
}
std::string desescapar(const std::string& t) {
    std::string o;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (t[i] == '\\' && i + 1 < t.size()) {
            char n = t[++i];
            o += (n == 't' ? '\t' : n == 'n' ? '\n' : n == 'r' ? '\r' : n);
        } else o += t[i];
    }
    return o;
}
std::vector<std::string> campos(const std::string& linha) {
    std::vector<std::string> out;
    std::size_t ini = 0;
    for (;;) {
        std::size_t tab = linha.find('\t', ini);
        if (tab == std::string::npos) { out.push_back(desescapar(linha.substr(ini))); break; }
        out.push_back(desescapar(linha.substr(ini, tab - ini)));
        ini = tab + 1;
    }
    return out;
}
long long agora() { return (long long)std::time(nullptr); }

// Resumo extrativo dos turnos que saem do teto: só o que o usuário disse
// (fato/decisão mora na fala dele), curto e sem inventar nada.
std::string resumir_extrativo(const std::vector<std::pair<std::string, std::string>>& velhos,
                              const std::string& resumo_atual) {
    std::string o = resumo_atual;
    for (auto& t : velhos) {
        std::string fala = t.first;
        if (fala.size() > 120) fala = fala.substr(0, 120) + "...";
        if (!o.empty()) o += ' ';
        o += "Ele disse: " + fala;
        if (o.size() > kMaxResumo) break;
    }
    if (o.size() > kMaxResumo) o = o.substr(o.size() - kMaxResumo);
    return o;
}

} // namespace

std::string Ramificacoes::slug(const std::string& nome) {
    std::string o;
    for (std::size_t i = 0; i < nome.size();) {
        unsigned char c = (unsigned char)nome[i];
        if (c < 0x80) {
            if (std::isalnum(c)) o += (char)std::tolower(c);
            else if (!o.empty() && o.back() != '-') o += '-';
            ++i;
        } else if (c == 0xC3 && i + 1 < nome.size()) {
            unsigned char d = (unsigned char)nome[i + 1];
            char m = '-';
            if ((d >= 0xA0 && d <= 0xA5) || (d >= 0x80 && d <= 0x85)) m = 'a';
            else if (d == 0xA7 || d == 0x87) m = 'c';
            else if ((d >= 0xA8 && d <= 0xAB) || (d >= 0x88 && d <= 0x8B)) m = 'e';
            else if ((d >= 0xAC && d <= 0xAF) || (d >= 0x8C && d <= 0x8F)) m = 'i';
            else if ((d >= 0xB2 && d <= 0xB6) || (d >= 0x92 && d <= 0x96)) m = 'o';
            else if ((d >= 0xB9 && d <= 0xBC) || (d >= 0x99 && d <= 0x9C)) m = 'u';
            if (m == '-') { if (!o.empty() && o.back() != '-') o += '-'; }
            else o += m;
            i += 2;
        } else {
            if (!o.empty() && o.back() != '-') o += '-';
            ++i;
            while (i < nome.size() && ((unsigned char)nome[i] & 0xC0) == 0x80) ++i;
        }
        if (o.size() >= 48) break;
    }
    while (!o.empty() && o.back() == '-') o.pop_back();
    return o.empty() ? std::string("principal") : o;
}

bool Ramificacoes::abrir(const std::string& dir) {
    dir_ = dir;
    galhos_.clear();
    ativo_.clear();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;
    std::ifstream f(std::filesystem::path(dir) / kArquivo);
    if (!f) return true;  // nenhum galho ainda
    std::string linha;
    while (std::getline(f, linha)) {
        if (linha.empty() || linha[0] == '#') continue;
        auto c = campos(linha);
        if (c.size() >= 2 && c[0] == "A") {
            ativo_ = c[1];
        } else if (c.size() >= 6 && c[0] == "G") {
            Galho g;
            g.id = c[1]; g.nome = c[2];
            g.criada = std::atoll(c[3].c_str());
            g.atualizada = std::atoll(c[4].c_str());
            g.resumo = c[5];
            galhos_.push_back(std::move(g));
        } else if (c.size() >= 4 && c[0] == "T") {
            for (auto& g : galhos_)
                if (g.id == c[1]) { g.turnos.emplace_back(c[2], c[3]); break; }
        }
    }
    return true;
}

const Galho* Ramificacoes::obter(const std::string& id_ou_nome) const {
    const std::string s = slug(id_ou_nome);
    for (auto& g : galhos_) if (g.id == id_ou_nome || g.id == s) return &g;
    return nullptr;
}

Galho Ramificacoes::criar_ou_retomar(const std::string& nome, bool& novo) {
    if (const Galho* g = obter(nome)) { novo = false; return *g; }
    novo = true;
    Galho g;
    g.nome = nome.empty() ? "principal" : nome;
    g.id = slug(g.nome);
    // Colisão de slug com nome diferente: sufixo numérico estável.
    for (int n = 2; obter(g.id); ++n) g.id = slug(g.nome) + "-" + std::to_string(n);
    g.criada = g.atualizada = agora();
    return g;
}

bool Ramificacoes::salvar_galho(Galho galho, bool tornar_ativo) {
    if (galho.turnos.size() > kMaxTurnos) {
        std::size_t excesso = galho.turnos.size() - kMaxTurnos;
        std::vector<std::pair<std::string, std::string>> velhos(
            galho.turnos.begin(), galho.turnos.begin() + (long)excesso);
        galho.resumo = resumir_extrativo(velhos, galho.resumo);
        galho.turnos.erase(galho.turnos.begin(), galho.turnos.begin() + (long)excesso);
    }
    if (galho.resumo.size() > kMaxResumo)
        galho.resumo = galho.resumo.substr(galho.resumo.size() - kMaxResumo);
    galho.atualizada = agora();
    bool achou = false;
    for (auto& g : galhos_)
        if (g.id == galho.id) { g = galho; achou = true; break; }
    if (!achou) {
        if (galhos_.size() >= kMaxGalhos) {
            // Sai o galho mais antigo que não é o ativo.
            auto it = std::min_element(galhos_.begin(), galhos_.end(),
                [&](const Galho& a, const Galho& b) {
                    if (a.id == ativo_) return false;
                    if (b.id == ativo_) return true;
                    return a.atualizada < b.atualizada;
                });
            if (it != galhos_.end() && it->id != ativo_) galhos_.erase(it);
        }
        galhos_.push_back(galho);
    }
    if (tornar_ativo) ativo_ = galho.id;
    return gravar();
}

bool Ramificacoes::definir_ativo(const std::string& id) {
    if (!obter(id)) return false;
    ativo_ = id;
    return gravar();
}

bool Ramificacoes::gravar() const {
    if (dir_.empty()) return false;
    auto destino = std::filesystem::path(dir_) / kArquivo;
    auto tmp = destino;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f << kCabecalho << "\n";
        if (!ativo_.empty()) f << "A\t" << escapar(ativo_) << "\n";
        for (auto& g : galhos_) {
            f << "G\t" << escapar(g.id) << '\t' << escapar(g.nome) << '\t'
              << g.criada << '\t' << g.atualizada << '\t' << escapar(g.resumo) << "\n";
            for (auto& t : g.turnos)
                f << "T\t" << escapar(g.id) << '\t' << escapar(t.first)
                  << '\t' << escapar(t.second) << "\n";
        }
        if (!f) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, destino, ec);
    if (ec) { std::filesystem::remove(tmp, ec); return false; }
    return true;
}

std::string Ramificacoes::relatorio(const std::string& ativo_id) const {
    if (galhos_.empty()) return "ramificacoes de contexto: nenhum galho ainda\n";
    std::string o = "ramificacoes de contexto (" + std::to_string(galhos_.size()) + " galho(s)):\n";
    for (auto& g : galhos_) {
        o += "  " + std::string(g.id == ativo_id ? "* " : "  ") + g.nome +
             " [" + g.id + "] — " + std::to_string(g.turnos.size()) + " turno(s)" +
             (g.resumo.empty() ? "" : ", com resumo") +
             (g.id == ativo_id ? "  <- atual" : "") + "\n";
    }
    return o;
}

} // namespace luna::cerebro
