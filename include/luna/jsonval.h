#pragma once
// Validador de JSON + rastreador incremental de objeto JSON (2.0.0,
// frente 3 — saída estruturada).
//
// O jsonlite.h só lê campos de um JSON que já se presume válido; aqui
// está o que faltava: dizer se um texto É um JSON completo e
// bem-formado, e acompanhar a geração token a token até o primeiro
// objeto fechar. Sem dependências externas, sem alocação por token
// além do buffer do próprio rastreador.
//
// O validador é estrito no que importa para o modo JSON (objeto
// fechado, string fechada, sem vírgula a mais, sem texto fora do
// objeto, número na gramática do JSON, escapes válidos); ele valida
// FORMA, não conteúdo ou semântica — {"nome": 123} é JSON válido,
// mesmo que o chamador esperasse uma string.
#include <string>

namespace luna {

// ---------------------------------------------------------------------------
// Validador estrito (um valor JSON + só espaços em volta).
// ---------------------------------------------------------------------------
namespace jsonval_detail {

inline void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
}

inline bool hex4(const std::string& s, size_t p) {
    if (p + 4 > s.size()) return false;
    for (size_t i = 0; i < 4; ++i) {
        char c = s[p + i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    }
    return true;
}

// String JSON estrita: escapes só os permitidos (\" \\ \/ \b \f \n \r
// \t \uXXXX com 4 hexadecimais). Devolve false se truncada ou com
// escape inválido. (O parse_string do jsonlite aceita qualquer
// caractere depois de '\', o que aqui seria frouxo demais.)
inline bool parse_string_strict(const std::string& s, size_t& p) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    while (p < s.size()) {
        unsigned char c = (unsigned char)s[p];
        if (c == '"') { ++p; return true; }
        if (c < 0x20) return false;  // controle cru dentro de string
        if (c == '\\') {
            if (p + 1 >= s.size()) return false;
            char n = s[p + 1];
            if (n == '"' || n == '\\' || n == '/' || n == 'b' || n == 'f' ||
                n == 'n' || n == 'r' || n == 't') { p += 2; continue; }
            if (n == 'u') {
                if (!hex4(s, p + 2)) return false;
                p += 6;
                continue;
            }
            return false;  // escape desconhecido, ex: \q
        }
        ++p;
    }
    return false;  // fechou sem aspa
}

// Número na gramática do JSON: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
// ("01" e "1." são inválidos; o strtod aceitaria, por isso a checagem é manual.)
inline bool parse_number_strict(const std::string& s, size_t& p) {
    size_t start = p;
    if (p < s.size() && s[p] == '-') ++p;
    if (p >= s.size()) return false;
    if (s[p] == '0') ++p;
    else if (s[p] >= '1' && s[p] <= '9') { while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p; }
    else return false;
    if (p < s.size() && s[p] == '.') {
        ++p;
        if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
        ++p;
        if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
        if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    }
    return p > start;
}

inline bool parse_value(const std::string& s, size_t& p);

inline bool parse_object(const std::string& s, size_t& p) {
    ++p;  // '{'
    skip_ws(s, p);
    if (p < s.size() && s[p] == '}') { ++p; return true; }
    while (p < s.size()) {
        if (!parse_string_strict(s, p)) return false;  // chave tem que ser string
        skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        skip_ws(s, p);
        if (!parse_value(s, p)) return false;
        skip_ws(s, p);
        if (p < s.size() && s[p] == ',') { ++p; skip_ws(s, p); continue; }
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        return false;
    }
    return false;
}

inline bool parse_array(const std::string& s, size_t& p) {
    ++p;  // '['
    skip_ws(s, p);
    if (p < s.size() && s[p] == ']') { ++p; return true; }
    while (p < s.size()) {
        if (!parse_value(s, p)) return false;
        skip_ws(s, p);
        if (p < s.size() && s[p] == ',') { ++p; skip_ws(s, p); continue; }
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        return false;
    }
    return false;
}

inline bool parse_value(const std::string& s, size_t& p) {
    skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '{') return parse_object(s, p);
    if (c == '[') return parse_array(s, p);
    if (c == '"') return parse_string_strict(s, p);
    if (c == 't') { if (s.compare(p, 4, "true") == 0) { p += 4; return true; } return false; }
    if (c == 'f') { if (s.compare(p, 5, "false") == 0) { p += 5; return true; } return false; }
    if (c == 'n') { if (s.compare(p, 4, "null") == 0) { p += 4; return true; } return false; }
    return parse_number_strict(s, p);
}

}  // namespace jsonval_detail

inline bool json_is_valid(const std::string& s) {
    size_t p = 0;
    jsonval_detail::skip_ws(s, p);
    if (!jsonval_detail::parse_value(s, p)) return false;
    jsonval_detail::skip_ws(s, p);
    return p == s.size();  // nada além do valor (nem texto, nem outro valor)
}

// ---------------------------------------------------------------------------
// Rastreador incremental de objeto JSON, para a geração token a token.
//
// Alimenta-se com cada pedaço decodificado (feed) e diz quando o
// primeiro objeto JSON fechou (complete). O texto antes do primeiro
// '{' (ex: "Aqui está o JSON:") é descartado — take_new() só devolve
// bytes a partir do '{'. '{' e '}' dentro de strings (com escapes)
// não contam para o saldo, porque JSON em string não é estrutura.
//
// O rastreador para no PRIMEIRO fechamento que zera o saldo; ele não
// garante que o texto é JSON válido (ex: {"a":]} zera o saldo e é
// inválido) — a autoridade final é json_is_valid() sobre json().
// Por isso o motor só afirma JSON válido depois de validar.
// ---------------------------------------------------------------------------
class JsonTracker {
public:
    // Alimenta com o próximo pedaço de texto gerado. Depois que o
    // objeto fechou (complete), feed() não faz mais nada: o resto da
    // geração é ignorado — o motor para ali mesmo.
    void feed(const std::string& piece) {
        if (complete_) return;
        for (size_t i = 0; i < piece.size(); ++i) {
            char c = piece[i];
            buf_ += c;
            if (!started_) {
                if (c == '{') {
                    started_ = true;
                    first_brace_ = buf_.size() - 1;
                    depth_ = 1;
                }
                continue;
            }
            if (in_str_) {
                if (esc_) esc_ = false;
                else if (c == '\\') esc_ = true;
                else if (c == '"') in_str_ = false;
                continue;
            }
            if (c == '"') in_str_ = true;
            else if (c == '{' || c == '[') ++depth_;
            else if (c == '}' || c == ']') {
                if (--depth_ == 0) {
                    complete_ = true;
                    end_ = buf_.size();  // posição após o '}' que fechou
                    return;
                }
            }
        }
    }

    bool started() const { return started_; }    // já viu o primeiro '{'
    bool complete() const { return complete_; }   // o objeto fechou (saldo 0)

    // O objeto, do primeiro '{' ao '}' final. Se ainda não fechou,
    // devolve o parcial (do '{' até onde chegou); se nem começou,
    // devolve vazio.
    std::string json() const {
        if (!started_) return "";
        if (complete_) return buf_.substr(first_brace_, end_ - first_brace_);
        return buf_.substr(first_brace_);
    }

    // Bytes novos do objeto desde a última chamada de take_new()
    // (ou desde o início). É o que o motor emite no stream: o
    // preâmbulo nunca aparece aqui, e nada depois do '}' final
    // aparece — um token "...} resto" só entrega até o '}'.
    std::string take_new() {
        std::string j = json();
        if (consumed_ >= j.size()) return "";
        std::string out = j.substr(consumed_);
        consumed_ = j.size();
        return out;
    }

private:
    std::string buf_;          // tudo que foi alimentado (inclui o preâmbulo)
    size_t first_brace_ = 0;   // índice do primeiro '{' em buf_
    size_t end_ = 0;           // índice após o '}' que zerou o saldo
    size_t consumed_ = 0;      // bytes de json() já entregues por take_new()
    int depth_ = 0;            // saldo de { [ fora de strings
    bool started_ = false;
    bool complete_ = false;
    bool in_str_ = false;
    bool esc_ = false;
};

}  // namespace luna
