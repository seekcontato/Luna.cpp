#include "luna/cerebro_integracao.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <set>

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
    if (!ig.vocab_ok && verbose)
        std::fprintf(stderr, "[cerebro] vocabulario ilegivel -- palavras novas nao serao guardadas\n");
    if (verbose)
        std::fprintf(stderr, "[cerebro] ligado (beta): %zu episodio(s), %zu fato(s), emocao %s, dir %s\n",
                     ig.memoria.total_episodios(), ig.memoria.fatos().size(),
                     ig.emocao.atual().nome.c_str(), dir.c_str());
    return true;
}

std::string sinal_sistema(const Integracao& ig) {
    std::string o = "Voce tem um cerebro local (memoria, emocao funcional e identidade) que envia sinais. "
                    "Use os fatos abaixo nas respostas: se perguntarem algo que esta neles, responda com o fato. "
                    "Nao invente fato que nao esteja neles; admita quando nao souber. "
                    "Seu estado emocional e funcional, nao sentimento humano.";
    auto fatos = ig.memoria.fatos();
    if (!fatos.empty()) {
        o += " Fatos conhecidos sobre o usuario:";
        for (auto& f : fatos) { o += " " + sanitizar(f) + ";"; if (o.size() > 600) break; }
    }
    if (o.size() > 700) o.resize(700);
    return o;
}

std::string sinal_turno(Integracao& ig, const std::string& fala,
                        std::string& contexto_conhecido) {
    contexto_conhecido.clear();
    for (auto& f : ig.memoria.fatos()) contexto_conhecido += f + "\n";
    std::string bloco;
    if (!saudacao_curta(fala)) {
        auto alvo_fato = palavras_conteudo(fala);
        for (auto& f : ig.memoria.fatos()) {
            auto pw = palavras_conteudo(f);
            bool comum = false;
            for (auto& w : alvo_fato) if (pw.count(w)) { comum = true; break; }
            if (comum) bloco += "[fato conhecido] " + sanitizar(f) + "\n";
        }
        auto alvo = palavras_conteudo(fala);
        int n = 0;
        for (auto& ep : ig.memoria.recordar(fala, 6)) {
            auto pw = palavras_conteudo(ep.usuario + " " + ep.resposta);
            bool comum = false;
            for (auto& w : alvo) if (pw.count(w)) { comum = true; break; }
            if (!comum) continue;  // anti-atrator 1.8.2: sem relevancia, sem recall
            bloco += "[lembranca] " + sanitizar(ep.usuario) + "\n";
            contexto_conhecido += ep.usuario + "\n" + ep.resposta + "\n";
            if (++n >= 3) break;
        }
    }
    auto est = ig.emocao.atual();
    bool basal = est.nome == "calma" && est.intensidade <= 0.55;
    std::string nf = norm(fala);
    bool pede_estado = nf.find("como voce esta") != std::string::npos ||
                       nf.find("como voce se sente") != std::string::npos ||
                       nf.find("seu humor") != std::string::npos;
    if (pede_estado || (!basal && est.intensidade >= 0.75 && est.nome != ig.emocao_injetada)) {
        bloco += sanitizar(ig.emocao.sinais()) + "\n";
        ig.emocao_injetada = est.nome;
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
    resposta_honesta = v.aceita ? resposta : v.nota;
    ig.ultimo_gate = v.aceita ? "aceita" : ("rejeitada: " + v.nota);
    if (ig.vocab_ok && !v.palavras_novas.empty()) {
        ig.vocabulario.registrar(v.palavras_novas, origem);
        ig.vocabulario.salvar();
    }
    ig.memoria.registrar(fala, resposta_honesta, origem);
    ig.emocao.atualizar(fala, resposta_honesta);
    fatos_mudaram = ig.memoria.fatos().size() != fatos_antes;
    return v.aceita ? std::string() : v.nota;
}

std::string relatorio(const Integracao& ig) {
    auto est = ig.emocao.atual();
    return "cerebro (beta) em " + ig.dir + "\n" + ig.memoria.relatorio() +
           "\nemocao funcional: " + est.nome + " (" + est.motivo + ")" +
           "\npalavras reconstruídas: " + std::to_string(ig.vocabulario.total()) +
           "\nultimo gate: " + (ig.ultimo_gate.empty() ? std::string("(nenhum turno ainda)") : ig.ultimo_gate) + "\n";
}
std::string palavras(const Integracao& ig) { return ig.vocabulario.relatorio(); }

} // namespace luna::cerebro
