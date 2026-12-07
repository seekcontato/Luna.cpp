#pragma once
// JSON minimalista (só o que o projeto precisa: escapar texto e ler campos
// simples de objetos planos). Não é um parser genérico, de propósito.
#include <string>
#include <vector>
#include <cstdlib>
#include <cstdio>

namespace luna { namespace json {

inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)(unsigned char)c);
                    out += buf;
                } else out += c;
        }
    }
    return out;
}

inline void append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
    else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
}

inline void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
}

// Lê uma string JSON a partir da aspa de abertura (p aponta para '"').
// Trata escapes, \uXXXX e surrogate pairs (ex: "\ud83d\ude00" vira o
// emoji). Devolve false se a string está truncada/malformada; nesse
// caso p fica onde parou e `out` não é confiável.
inline bool parse_string(const std::string& s, size_t& p, std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    std::string val;
    while (p < s.size() && s[p] != '"') {
        if (s[p] == '\\' && p + 1 < s.size()) {
            char n = s[p + 1];
            if (n == 'n') { val += '\n'; p += 2; }
            else if (n == 't') { val += '\t'; p += 2; }
            else if (n == 'r') { val += '\r'; p += 2; }
            else if (n == 'u' && p + 5 < s.size()) {
                unsigned cp = (unsigned)std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                p += 6;
                if (cp >= 0xD800 && cp < 0xDC00 && p + 5 < s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                    unsigned lo = (unsigned)std::strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    p += 6;
                }
                append_utf8(val, cp);
            } else { val += n; p += 2; }
        } else { val += s[p]; ++p; }
    }
    if (p >= s.size()) return false;  // fechou sem aspa
    ++p;  // consome a aspa de fechamento
    out = val;
    return true;
}

// Pula um valor JSON qualquer (string, objeto, array, número, true,
// false, null) a partir de p. Usado para ignorar campos desconhecidos
// sem confundir uma chave dentro de uma string com uma chave de verdade.
inline bool skip_value(const std::string& s, size_t& p) {
    skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '"') { std::string tmp; return parse_string(s, p, tmp); }
    if (c == '{') {
        ++p;
        skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (p < s.size()) {
            std::string k;
            skip_ws(s, p);
            if (!parse_string(s, p, k)) return false;
            skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!skip_value(s, p)) return false;
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        ++p;
        skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (p < s.size()) {
            if (!skip_value(s, p)) return false;
            skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            return false;
        }
        return false;
    }
    // literal/número: consome até a próxima vírgula, fecha-chave/colchete
    // ou fim (o chamador valida o que veio, aqui só se anda).
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
           s[p] != ' ' && s[p] != '\t' && s[p] != '\n' && s[p] != '\r') ++p;
    return true;
}

// Procura "chave" entre as chaves do objeto JSON de nível 0 e
// posiciona `pos` logo depois do ':' dela. Anda valor por valor
// (parse_string/skip_value), então NÃO confunde uma chave dentro do
// texto de uma string com uma chave de verdade — um `find` cru
// acharia `"messages": ...` dentro do conteúdo de uma mensagem.
// Todos os corpos que o luna lê são objetos planos no nível 0
// (linhas do memories.jsonl, corpos de POST), então a busca vale
// para get_string/get_number/get_bool/get_float_array também.
inline bool find_top_key(const std::string& body, const std::string& key, size_t& pos) {
    size_t p = 0;
    skip_ws(body, p);
    if (p >= body.size() || body[p] != '{') return false;
    ++p;
    while (p < body.size()) {
        skip_ws(body, p);
        if (p < body.size() && body[p] == '}') return false;
        std::string k;
        if (!parse_string(body, p, k)) return false;
        skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') return false;
        ++p;
        if (k == key) { pos = p; return true; }
        if (!skip_value(body, p)) return false;
        skip_ws(body, p);
        if (p < body.size() && body[p] == ',') { ++p; continue; }
        if (p < body.size() && body[p] == '}') return false;
        return false;
    }
    return false;
}

inline bool get_string(const std::string& body, const std::string& key, std::string& out) {
    size_t p = 0;
    if (!find_top_key(body, key, p)) return false;
    skip_ws(body, p);
    return parse_string(body, p, out);
}

// Extrai os pares (role, content) do array "messages" de uma requisição
// no formato OpenAI: {"messages":[{"role":"user","content":"..."}, ...]}.
// - Campos desconhecidos são ignorados (skip_value), então um "content"
//   com `"role": ...` dentro do texto não confunde o parser.
// - "content" pode ser string ou array de partes [{"type":"text",
//   "text":"..."}, ...] (o formato que alguns clientes OpenAI mandam):
//   as partes de texto são concatenadas; outros tipos são ignorados.
// - "content": null vira string vazia; mensagem sem "role" é ignorada.
// Devolve false se "messages" não existe, não é um array, ou o JSON
// está malformado/truncado.
inline bool get_messages(const std::string& body,
                         std::vector<std::pair<std::string, std::string>>& out) {
    size_t p = 0;
    if (!find_top_key(body, "messages", p)) return false;
    skip_ws(body, p);
    if (p >= body.size() || body[p] != '[') return false;
    ++p;
    out.clear();
    skip_ws(body, p);
    if (p < body.size() && body[p] == ']') { ++p; return true; }  // array vazio
    while (p < body.size()) {
        skip_ws(body, p);
        if (p >= body.size() || body[p] != '{') return false;
        ++p;
        std::string role, content;
        bool has_role = false;
        skip_ws(body, p);
        if (p < body.size() && body[p] == '}') { ++p; }
        else {
            while (p < body.size()) {
                std::string k;
                skip_ws(body, p);
                if (!parse_string(body, p, k)) return false;
                skip_ws(body, p);
                if (p >= body.size() || body[p] != ':') return false;
                ++p;
                skip_ws(body, p);
                if (k == "role") {
                    if (p >= body.size() || body[p] != '"') return false;
                    if (!parse_string(body, p, role)) return false;
                    has_role = true;
                } else if (k == "content") {
                    if (p < body.size() && body[p] == '"') {
                        if (!parse_string(body, p, content)) return false;
                    } else if (p < body.size() && body[p] == '[') {
                        ++p;  // array de partes
                        skip_ws(body, p);
                        if (p < body.size() && body[p] == ']') { ++p; }
                        else {
                            while (p < body.size()) {
                                skip_ws(body, p);
                                if (p >= body.size() || body[p] != '{') return false;
                                ++p;
                                std::string ptype, ptext;
                                skip_ws(body, p);
                                if (p < body.size() && body[p] == '}') { ++p; }
                                else {
                                    while (p < body.size()) {
                                        std::string pk;
                                        skip_ws(body, p);
                                        if (!parse_string(body, p, pk)) return false;
                                        skip_ws(body, p);
                                        if (p >= body.size() || body[p] != ':') return false;
                                        ++p;
                                        skip_ws(body, p);
                                        if (pk == "type" || pk == "text") {
                                            if (p < body.size() && body[p] == '"') {
                                                std::string v;
                                                if (!parse_string(body, p, v)) return false;
                                                if (pk == "type") ptype = v; else ptext = v;
                                            } else if (!skip_value(body, p)) return false;
                                        } else if (!skip_value(body, p)) return false;
                                        skip_ws(body, p);
                                        if (p < body.size() && body[p] == ',') { ++p; continue; }
                                        if (p < body.size() && body[p] == '}') { ++p; break; }
                                        return false;
                                    }
                                }
                                if (ptype == "text") content += ptext;
                                skip_ws(body, p);
                                if (p < body.size() && body[p] == ',') { ++p; continue; }
                                if (p < body.size() && body[p] == ']') { ++p; break; }
                                return false;
                            }
                        }
                    } else if (!skip_value(body, p)) return false;  // null, número, ...
                } else if (!skip_value(body, p)) return false;
                skip_ws(body, p);
                if (p < body.size() && body[p] == ',') { ++p; continue; }
                if (p < body.size() && body[p] == '}') { ++p; break; }
                return false;
            }
        }
        if (has_role) out.push_back({role, content});
        skip_ws(body, p);
        if (p < body.size() && body[p] == ',') { ++p; continue; }
        if (p < body.size() && body[p] == ']') { ++p; return true; }
        return false;
    }
    return false;
}

// Lê "chave" como string única ("chave":"texto") ou array de strings
// ("chave":["a","b"]) — o campo "input" do /v1/embeddings aceita os
// dois formatos. Devolve false se a chave não existe, o valor não é
// string nem array de strings, ou o JSON está malformado/truncado.
inline bool get_string_array(const std::string& body, const std::string& key,
                             std::vector<std::string>& out) {
    size_t p = 0;
    if (!find_top_key(body, key, p)) return false;
    skip_ws(body, p);
    if (p >= body.size()) return false;
    out.clear();
    if (body[p] == '"') {
        std::string v;
        if (!parse_string(body, p, v)) return false;
        out.push_back(v);
        return true;
    }
    if (body[p] != '[') return false;
    ++p;
    skip_ws(body, p);
    if (p < body.size() && body[p] == ']') { ++p; return true; }
    while (p < body.size()) {
        skip_ws(body, p);
        if (p >= body.size() || body[p] != '"') return false;
        std::string v;
        if (!parse_string(body, p, v)) return false;
        out.push_back(v);
        skip_ws(body, p);
        if (p < body.size() && body[p] == ',') { ++p; continue; }
        if (p < body.size() && body[p] == ']') { ++p; return true; }
        return false;
    }
    return false;
}

inline bool get_number(const std::string& body, const std::string& key, double& out) {
    size_t p = 0;
    if (!find_top_key(body, key, p)) return false;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    char* end = nullptr;
    out = std::strtod(body.c_str() + p, &end);
    return end != body.c_str() + p;
}

inline bool get_bool(const std::string& body, const std::string& key, bool& out) {
    size_t p = 0;
    if (!find_top_key(body, key, p)) return false;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    if (body.compare(p, 4, "true") == 0) { out = true; return true; }
    if (body.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

// Lê um array de números ("chave":[1.5,-2,...]) — usado para os
// embeddings guardados no memories.jsonl. Devolve false se a chave não
// existe ou o array está malformado/truncado.
inline bool get_float_array(const std::string& body, const std::string& key,
                            std::vector<float>& out) {
    size_t p = 0;
    if (!find_top_key(body, key, p)) return false;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    if (p >= body.size() || body[p] != '[') return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == ',')) ++p;
        if (p >= body.size()) return false;
        if (body[p] == ']') return true;
        char* end = nullptr;
        double v = std::strtod(body.c_str() + p, &end);
        if (end == body.c_str() + p) return false;
        out.push_back((float)v);
        p = (size_t)(end - body.c_str());
    }
    return false;
}

}}
