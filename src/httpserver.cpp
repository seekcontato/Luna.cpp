#include "luna/httpserver.h"
#include "luna/engine.h"
#include "luna/models.h"
#include "luna/brain.h"
#include "luna/jsonlite.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>
#include <csignal>
#include <chrono>

#if defined(_WIN32)
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #pragma comment(lib, "ws2_32.lib")
  using sock_t = SOCKET;
  #define LUNA_INVALID_SOCK INVALID_SOCKET
  #define LUNA_CLOSESOCK closesocket
#else
  #include <sys/socket.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <arpa/inet.h>
  #include <unistd.h>
  using sock_t = int;
  #define LUNA_INVALID_SOCK (-1)
  #define LUNA_CLOSESOCK close
#endif

namespace luna {

// -----------------------------------------------------------------------------
// Página de chat embutida — HTML/CSS/JS puro, sem nenhuma dependência
// externa (nem CDN), então funciona mesmo sem internet (só a rede local
// entre o navegador e onde o luna-lite está rodando). Dá pra abrir do PC
// que está rodando o servidor, ou de outro aparelho na mesma rede (ex:
// celular acessando o servidor rodando no PC, ou vice-versa).
// -----------------------------------------------------------------------------
static const char* HTML_PAGE = R"HTML(<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>luna-lite</title>
<style>
  :root {
    --bg: #0f1115; --panel: #171a21; --text: #e8e8ea; --muted: #8a8f98;
    --accent: #4f8cff; --bubble-user: #2a3142; --bubble-ai: #1b1f28;
    --border: #262b36;
  }
  @media (prefers-color-scheme: light) {
    :root { --bg:#f5f6f8; --panel:#fff; --text:#1a1d23; --muted:#6b7280;
             --accent:#2f6fed; --bubble-user:#e6edff; --bubble-ai:#f1f2f4;
             --border:#e3e5e9; }
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--bg); color: var(--text);
    font-family: -apple-system, system-ui, "Segoe UI", Roboto, sans-serif;
    display: flex; flex-direction: column;
    padding-top: env(safe-area-inset-top, 0px);
    padding-bottom: env(safe-area-inset-bottom, 0px);
  }
  header {
    padding: 14px 16px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel);
  }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; }
  header .model { font-size: 12px; color: var(--muted); }
  #log { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 10px; }
  .msg { max-width: 85%; padding: 10px 13px; border-radius: 12px; line-height: 1.45; font-size: 14.5px; white-space: pre-wrap; word-wrap: break-word; }
  .user { align-self: flex-end; background: var(--bubble-user); border-bottom-right-radius: 3px; }
  .ai   { align-self: flex-start; background: var(--bubble-ai); border: 1px solid var(--border); border-bottom-left-radius: 3px; }
  .stats { font-size: 11px; color: var(--muted); margin-top: 4px; }
  #bar { display: flex; gap: 8px; padding: 10px 12px; border-top: 1px solid var(--border); background: var(--panel); }
  #prompt { flex: 1; resize: none; border-radius: 10px; border: 1px solid var(--border); background: var(--bg); color: var(--text); padding: 10px 12px; font-size: 14.5px; font-family: inherit; max-height: 120px; }
  button { border: none; border-radius: 10px; padding: 0 16px; background: var(--accent); color: #fff; font-size: 14px; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: .5; }
  button.ghost { background: transparent; color: var(--muted); border: 1px solid var(--border); font-weight: 500; padding: 0 10px; }
  #toolbar { display:flex; gap:6px; padding: 6px 12px 0; }
</style>
</head>
<body>
<header>
  <h1>&#x1F319; luna-lite</h1>
  <span class="model" id="modelName">carregando...</span>
</header>
<div id="toolbar">
  <button class="ghost" onclick="clearChat()">limpar conversa</button>
  <button class="ghost" onclick="remember()">lembrar...</button>
  <button class="ghost" onclick="searchBrain()">memorias</button>
  <button class="ghost" onclick="saveLast()">salvar ultima resposta</button>
</div>
<div id="log"></div>
<div id="bar">
  <textarea id="prompt" rows="1" placeholder="Pergunta..."></textarea>
  <button id="send" onclick="send()">Enviar</button>
</div>
<script>
let lastReply = "";
let pendingReset = false;

function fmtParams(p) { return p >= 1e9 ? (p/1e9).toFixed(1) + 'B' : Math.round(p/1e6) + 'M'; }

function refreshIdentity() {
  fetch('/api/identity').then(r => r.json()).then(d => {
    const el = document.getElementById('modelName');
    if (!d.loaded) { el.textContent = '(nenhum modelo)'; return; }
    el.textContent = d.name + ' | ' + d.arch + ' ~' + fmtParams(d.params) + ' ' + d.quant +
      ' | janela ' + d.ctx_active + ' | ' + (d.brain === null ? 'sem cerebro' : d.brain + ' lembrancas') +
      ' | sessao ' + d.session;
  }).catch(() => {});
}
refreshIdentity();

fetch('/api/history').then(r => r.json()).then(d => {
  (d.turns || []).forEach(t => { addMsg('user', t.u); addMsg('ai', t.a); });
}).catch(() => {});

function addMsg(role, text) {
  const log = document.getElementById('log');
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'user' : 'ai');
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function clearChat() {
  pendingReset = true;   // apaga a conversa no servidor na proxima mensagem; o cerebro fica
  document.getElementById('log').innerHTML = '';
}

async function remember() {
  const t = prompt('o que o modelo deve lembrar?');
  if (!t) return;
  const r = await fetch('/api/brain', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                       body: JSON.stringify({text: t})});
  const d = await r.json();
  alert(d.ok ? 'lembrado (id ' + d.id + ')' : (d.error || 'erro'));
  refreshIdentity();
}

async function searchBrain() {
  const q = prompt('buscar nas memorias (vazio = mais recentes):', '');
  if (q === null) return;
  const r = await fetch('/api/brain?q=' + encodeURIComponent(q));
  const d = await r.json();
  if (!d.enabled) { alert('cerebro desligado'); return; }
  alert(d.count + ' lembrancas no total\n\n' + (d.results.map(x => '[' + x.id + '] ' + x.text.replace(/\n/g, ' | ').slice(0, 140)).join('\n') || '(nada)'));
}

async function saveLast() {
  if (!lastReply) { alert('nada pra salvar ainda'); return; }
  const name = prompt('salvar como (dentro de outputs/):', 'resposta.txt');
  if (!name) return;
  const r = await fetch('/api/save', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: lastReply, filename: name})
  });
  const d = await r.json();
  alert(d.ok ? ('salvo em ' + d.path) : ('erro: ' + d.error));
}

async function send() {
  const box = document.getElementById('prompt');
  const text = box.value.trim();
  if (!text) return;
  box.value = '';
  addMsg('user', text);
  const btn = document.getElementById('send');
  btn.disabled = true;

  const aiDiv = addMsg('ai', '');
  const textSpan = document.createElement('span');
  const statSpan = document.createElement('div');
  statSpan.className = 'stats';
  statSpan.textContent = 'gerando...';
  aiDiv.appendChild(textSpan);
  aiDiv.appendChild(statSpan);

  let accumulated = '';

  try {
    const resp = await fetch('/api/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt: text, reset: pendingReset})
    });
    pendingReset = false;

    if (!resp.ok || !resp.body) {
      const d = await resp.json().catch(() => ({error: 'resposta invalida'}));
      textSpan.textContent = '[erro] ' + (d.error || resp.status);
      statSpan.textContent = '';
      btn.disabled = false;
      return;
    }

    // Le o stream de linhas JSON (ndjson) conforme elas chegam -- cada
    // chunk pode trazer uma linha inteira, um pedaco de linha, ou varias
    // linhas de uma vez, entao bufferiza e processa por "\n".
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl);
        buf = buf.slice(nl + 1);
        if (!line.trim()) continue;
        let ev;
        try { ev = JSON.parse(line); } catch (e) { continue; }

        if (ev.type === 'token') {
          accumulated += ev.text;
          textSpan.textContent = accumulated;
          statSpan.textContent = ev.n + ' tok | ultimo: ' + ev.dt_ms.toFixed(0) + 'ms | ' + ev.tok_per_s.toFixed(1) + ' tok/s';
          aiDiv.scrollIntoView({block: 'nearest'});
        } else if (ev.type === 'done') {
          lastReply = ev.text;
          textSpan.textContent = ev.text;
          statSpan.textContent = ev.tokens + ' tokens em ' + ev.elapsed_s.toFixed(1) + 's (' + ev.tok_per_s.toFixed(1) + ' tok/s media)' +
                                  (ev.saved_to ? ' -- salvo em ' + ev.saved_to : '');
        } else if (ev.error) {
          textSpan.textContent = '[erro] ' + ev.error;
          statSpan.textContent = '';
        }
      }
    }
  } catch (e) {
    textSpan.textContent = accumulated || ('[erro de rede] ' + e);
    statSpan.textContent = '';
  }
  btn.disabled = false;
  box.focus();
  refreshIdentity();
}

document.getElementById('prompt').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
</script>
</body>
</html>
)HTML";

// -----------------------------------------------------------------------------
// JSON minimalista — só o suficiente pro schema fixo que essa API usa.
// Não é um parser JSON genérico de propósito (evita puxar dependência
// externa só pra isso).
// -----------------------------------------------------------------------------
static std::string json_escape(const std::string& s) {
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
                if ((unsigned char)c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
                else out += c;
        }
    }
    return out;
}

// (leitura de strings JSON: usa luna::json::get_string, que trata \u)

static bool json_get_number(const std::string& body, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p);
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    char* end = nullptr;
    out = std::strtod(body.c_str() + p, &end);
    return end != body.c_str() + p;
}

static bool json_get_bool(const std::string& body, const std::string& key, bool& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p);
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    if (body.compare(p, 4, "true") == 0) { out = true; return true; }
    if (body.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

// -----------------------------------------------------------------------------
// HTTP mínimo: lê a request line + headers, acha Content-Length, lê o
// corpo. Suporta só GET e POST, que é tudo que essa API precisa.
// -----------------------------------------------------------------------------
struct HttpRequest {
    std::string method, path, body;
};

static bool recv_all(sock_t fd, std::string& buf, size_t want_at_least) {
    char tmp[4096];
    while (buf.size() < want_at_least) {
#if defined(_WIN32)
        int n = recv(fd, tmp, sizeof(tmp), 0);
#else
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return buf.size() > 0;
        buf.append(tmp, (size_t)n);
    }
    return true;
}

static bool read_request(sock_t fd, HttpRequest& req) {
    std::string buf;
    char tmp[4096];
    size_t header_end = std::string::npos;
    // lê até achar o fim dos headers (\r\n\r\n), com um teto de segurança
    while (header_end == std::string::npos && buf.size() < (1 << 20)) {
#if defined(_WIN32)
        int n = recv(fd, tmp, sizeof(tmp), 0);
#else
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        header_end = buf.find("\r\n\r\n");
    }
    if (header_end == std::string::npos) return false;

    std::string headers = buf.substr(0, header_end);
    std::string rest = buf.substr(header_end + 4);

    size_t line_end = headers.find("\r\n");
    std::string request_line = headers.substr(0, line_end);
    size_t sp1 = request_line.find(' ');
    size_t sp2 = request_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = request_line.substr(0, sp1);
    req.path = request_line.substr(sp1 + 1, sp2 - sp1 - 1);

    size_t content_length = 0;
    static constexpr size_t kMaxBody = 4u << 20;  // 4 MB: prompt + JSON
    size_t p = 0;
    while (p < headers.size()) {
        size_t nl = headers.find("\r\n", p);
        if (nl == std::string::npos) nl = headers.size();
        std::string line = headers.substr(p, nl - p);
        std::string lower = line;
        for (auto& c : lower) c = (char)std::tolower((unsigned char)c);
        if (lower.rfind("content-length:", 0) == 0) {
            long long v = std::atoll(line.c_str() + 15);
            if (v < 0) return false;
            content_length = (size_t)v;
            if (content_length > kMaxBody) return false;  // 413 seria o ideal; fechar já basta aqui
        }
        p = nl + 2;
    }

    req.body = rest;
    if (req.body.size() < content_length) {
        recv_all(fd, req.body, content_length);
    }
    return true;
}

static void send_response(sock_t fd, int status, const char* status_text,
                           const std::string& content_type, const std::string& body) {
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n";
    resp += "Content-Type: " + content_type + "\r\n";
    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    resp += "Connection: close\r\n";
    resp += "Access-Control-Allow-Origin: *\r\n";
    resp += "\r\n";
    resp += body;
#if defined(_WIN32)
    send(fd, resp.data(), (int)resp.size(), 0);
#else
    send(fd, resp.data(), resp.size(), 0);
#endif
}

static bool send_raw(sock_t fd, const std::string& data) {
    // send() pode enviar só parte dos bytes: sem o loop, respostas
    // grandes (stream de tokens) saíam cortadas no meio, sem erro.
    size_t sent = 0;
    while (sent < data.size()) {
#if defined(_WIN32)
        int n = send(fd, data.data() + sent, (int)(data.size() - sent), 0);
        if (n <= 0) return false;
#else
        ssize_t n = send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) return false;
#endif
        sent += (size_t)n;
    }
    return true;
}

// Nome de arquivo seguro dentro de outputs/: só letras, dígitos,
// '-', '_' e '.', sem "..", sem barras e com teto de tamanho. Antes,
// só as barras eram removidas — ".." passava e "outputs/.." era
// tentado (falhava, mas por acidente, não por validação).
static std::string sanitize_filename(const std::string& name) {
    std::string base;
    for (char c : name) {
        unsigned char u = (unsigned char)c;
        if ((u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9') ||
            c == '-' || c == '_' || c == '.')
            base += c;
    }
    while (!base.empty() && base.front() == '.') base.erase(base.begin());
    if (base.empty() || base == "..") base = "resposta.txt";
    if (base.size() > 128) base.resize(128);
    return base;
}

// ---- Streaming de verdade via HTTP chunked transfer encoding ----
// Cada chunk: "<tamanho em hex>\r\n<dados>\r\n" ; termina com "0\r\n\r\n".
// É isso que deixa o navegador (via fetch + ReadableStream) mostrar cada
// token assim que ele é gerado, em vez de esperar a resposta inteira —
// o mesmo princípio por trás do streaming que o DeepSeek/ChatGPT mostram.
static void send_chunked_headers(sock_t fd) {
    std::string head =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/x-ndjson; charset=utf-8\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n" // desliga buffering se tiver um proxy tipo nginx na frente
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n"
        "\r\n";
    send_raw(fd, head);
}

static bool send_chunk(sock_t fd, const std::string& data) {
    if (data.empty()) return true;
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%zx\r\n", data.size());
    if (!send_raw(fd, hex)) return false;
    if (!send_raw(fd, data)) return false;
    return send_raw(fd, "\r\n");
}

static void send_chunked_end(sock_t fd) {
    send_raw(fd, "0\r\n\r\n");
}

// -----------------------------------------------------------------------------
// Estado compartilhado do servidor: um modelo carregado por vez, acesso
// serializado por mutex (o motor de inferência não é thread-safe pra
// chamadas concorrentes de forward() no mesmo ChatState).
// -----------------------------------------------------------------------------
static ChatState   g_state;
static std::mutex  g_mutex;
static std::string g_models_dir;
static Brain       g_brain;

// Resposta é um stream de linhas JSON (newline-delimited JSON, "ndjson"):
// uma linha por token assim que ele é gerado — {"type":"token",...} — e
// uma linha final {"type":"done",...} com o resumo. É assim que o
// navegador consegue mostrar o texto aparecendo em tempo real, igual o
// DeepSeek/ChatGPT fazem, em vez de esperar a resposta inteira pronta.
static void handle_generate(const HttpRequest& req, sock_t fd) {
    std::string prompt;
    if (!json::get_string(req.body, "prompt", prompt) || prompt.empty()) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"error\":\"campo 'prompt' obrigatorio\"}");
        return;
    }
    double max_tokens = 200, temp = 0.7;
    bool reset = false;
    json_get_number(req.body, "max_tokens", max_tokens);
    json_get_number(req.body, "temp", temp);
    json_get_bool(req.body, "reset", reset);
    // Valores fora da faixa (ex: max_tokens=-5, temp=99) antes iam direto
    // para o sampler/motor. Trava em limites seguros.
    if (!(max_tokens >= 1)) max_tokens = 200;
    if (max_tokens > 4096) max_tokens = 4096;
    if (!(temp >= 0.f) || temp > 2.f) temp = 0.7;

    std::string save_as;
    bool has_save = json::get_string(req.body, "save_as", save_as);

    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_state.backend) {
        send_response(fd, 503, "Service Unavailable", "application/json", "{\"error\":\"nenhum modelo carregado\"}");
        return;
    }
    if (reset) reset_conversation(g_state);   // apaga a conversa; o cerebro fica
    g_state.sampling.temperature = (float)temp;
    g_state.sampling.repeat_penalty = 1.25f;
    g_state.max_tokens = (int)max_tokens;
    chat_init(g_state, false);

    send_chunked_headers(fd);
    bool conn_alive = true;
    int generated_tokens = 0;

    auto t0 = std::chrono::steady_clock::now();
    std::string text = chat_reply(g_state, prompt, /*stream_stdout=*/false, /*live_stats=*/false,
        [&](const std::string& piece, int n_so_far, double dt_ms) {
            if (!conn_alive) return; // se o navegador fechou a aba, para de tentar mandar
            generated_tokens = n_so_far;
            double avg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::string line = "{\"type\":\"token\",\"text\":\"" + json_escape(piece) + "\","
                                "\"n\":" + std::to_string(n_so_far) + ","
                                "\"dt_ms\":" + std::to_string(dt_ms) + ","
                                "\"tok_per_s\":" + std::to_string(avg > 0 ? n_so_far/avg : 0.0) + "}\n";
            conn_alive = send_chunk(fd, line);
        });
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::string saved_field;
    if (has_save && !save_as.empty()) {
        std::string base = sanitize_filename(save_as);
        std::string out_path = "outputs/" + base;
        if (save_text_to_file(out_path, text)) {
            saved_field = ",\"saved_to\":\"" + json_escape(out_path) + "\"";
        } else {
            saved_field = ",\"save_error\":\"nao foi possivel escrever o arquivo\"";
        }
    }

    // Antes, "tokens" era uma estimativa (tamanho/3): a contagem real
    // já vem do callback, token a token.
    int approx_tokens = generated_tokens;
    std::string done_line = "{\"type\":\"done\",\"text\":\"" + json_escape(text) + "\","
                             "\"tokens\":" + std::to_string(approx_tokens) + ","
                             "\"elapsed_s\":" + std::to_string(el) + ","
                             "\"tok_per_s\":" + std::to_string(el > 0 ? approx_tokens/el : 0.0) +
                             saved_field + "}\n";
    if (conn_alive) send_chunk(fd, done_line);
    send_chunked_end(fd);
}

static void handle_models(sock_t fd) {
    auto models = discover_models(g_models_dir);
    std::string body = "{\"loaded\":\"" + json_escape(g_state.model_path) + "\",\"models\":[";
    for (size_t i = 0; i < models.size(); ++i) {
        if (i) body += ",";
        body += "{\"filename\":\"" + json_escape(models[i].filename) + "\","
                "\"arch\":\"" + json_escape(models[i].arch) + "\","
                "\"size_mb\":" + std::to_string(models[i].size_mb) + "}";
    }
    body += "]}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

static void handle_save(const HttpRequest& req, sock_t fd) {
    std::string text, filename;
    if (!json::get_string(req.body, "text", text) || !json::get_string(req.body, "filename", filename)) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"campos 'text' e 'filename' obrigatorios\"}");
        return;
    }
    std::string base = sanitize_filename(filename);
    std::string out_path = "outputs/" + base;
    bool ok = save_text_to_file(out_path, text);
    std::string body = ok
        ? "{\"ok\":true,\"path\":\"" + json_escape(out_path) + "\"}"
        : "{\"ok\":false,\"error\":\"nao foi possivel escrever o arquivo\"}";
    send_response(fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error", "application/json; charset=utf-8", body);
}

static std::string url_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) { o += (char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16); i += 2; }
        else if (s[i] == '+') o += ' ';
        else o += s[i];
    }
    return o;
}

static std::string query_param(const std::string& query, const std::string& key) {
    size_t p = 0;
    while (p < query.size()) {
        size_t e = query.find('&', p);
        if (e == std::string::npos) e = query.size();
        std::string kv = query.substr(p, e - p);
        size_t eq = kv.find('=');
        if (eq != std::string::npos && kv.substr(0, eq) == key) return url_decode(kv.substr(eq + 1));
        p = e + 1;
    }
    return "";
}

static std::string recall_json(const Recall& r) {
    return "{\"id\":" + std::to_string((unsigned long long)r.id) + ",\"kind\":\"" + json_escape(r.kind) +
           "\",\"score\":" + std::to_string(r.score) + ",\"text\":\"" + json_escape(r.text) + "\"}";
}

static void handle_identity(sock_t fd) {
    std::lock_guard<std::mutex> lock(g_mutex);
    const ModelIdentity& d = g_state.identity;
    std::string body = "{\"loaded\":" + std::string(g_state.backend ? "true" : "false") +
        ",\"name\":\"" + json_escape(d.name) + "\",\"arch\":\"" + json_escape(d.arch) +
        "\",\"quant\":\"" + json_escape(d.quant) + "\",\"params\":" + std::to_string(d.params) +
        ",\"ctx_train\":" + std::to_string(d.ctx_train) + ",\"ctx_max\":" + std::to_string(d.ctx_max) +
        ",\"ctx_active\":" + std::to_string(g_state.backend ? context_budget(g_state) : 0) +
        ",\"session\":\"" + json_escape(g_state.session) + "\",\"turns\":" + std::to_string(g_state.history.size()) +
        ",\"brain\":" + (g_state.brain ? std::to_string(g_state.brain->size()) : std::string("null")) + "}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

static void handle_history(sock_t fd) {
    std::lock_guard<std::mutex> lock(g_mutex);
    size_t from = g_state.history.size() > 40 ? g_state.history.size() - 40 : 0;
    std::string body = "{\"turns\":[";
    for (size_t i = from; i < g_state.history.size(); ++i) {
        if (i > from) body += ",";
        body += "{\"u\":\"" + json_escape(g_state.history[i].user) + "\",\"a\":\"" + json_escape(g_state.history[i].assistant) + "\"}";
    }
    body += "]}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

static void handle_brain_get(const std::string& query, sock_t fd) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_state.brain) { send_response(fd, 200, "OK", "application/json", "{\"enabled\":false,\"count\":0,\"results\":[]}"); return; }
    std::string q = query_param(query, "q");
    auto rs = q.empty() ? g_state.brain->recent(20) : g_state.brain->search(q, 20, 0.f);
    std::string body = "{\"enabled\":true,\"count\":" + std::to_string(g_state.brain->size()) + ",\"results\":[";
    for (size_t i = 0; i < rs.size(); ++i) { if (i) body += ","; body += recall_json(rs[i]); }
    body += "]}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

static void handle_brain_add(const HttpRequest& req, sock_t fd) {
    std::string text;
    double imp = 2.0;
    json::get_number(req.body, "importance", imp);
    if (!json::get_string(req.body, "text", text) || text.empty()) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"campo 'text' obrigatorio\"}");
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    uint64_t id = g_state.brain ? remember(g_state, text, (float)imp) : 0;
    std::string body = id ? "{\"ok\":true,\"id\":" + std::to_string((unsigned long long)id) + "}"
                          : "{\"ok\":false,\"error\":\"nada gravado (cerebro desligado, vazio ou ja existe)\"}";
    send_response(fd, id ? 200 : 409, id ? "OK" : "Conflict", "application/json; charset=utf-8", body);
}

static void handle_brain_forget(const HttpRequest& req, sock_t fd) {
    double id = 0;
    json::get_number(req.body, "id", id);
    std::lock_guard<std::mutex> lock(g_mutex);
    bool ok = g_state.brain && id > 0 && g_state.brain->forget((uint64_t)id);
    send_response(fd, ok ? 200 : 404, ok ? "OK" : "Not Found", "application/json",
                  ok ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"id nao encontrado\"}");
}

static void handle_connection(sock_t fd) {
    HttpRequest req;
    if (read_request(fd, req)) {
        std::string path = req.path, query;
        size_t qm = path.find('?');
        if (qm != std::string::npos) { query = path.substr(qm + 1); path = path.substr(0, qm); }

        if (req.method == "GET" && path == "/") {
            send_response(fd, 200, "OK", "text/html; charset=utf-8", HTML_PAGE);
        } else if (req.method == "GET" && path == "/api/models") {
            handle_models(fd);
        } else if (req.method == "GET" && path == "/api/identity") {
            handle_identity(fd);
        } else if (req.method == "GET" && path == "/api/history") {
            handle_history(fd);
        } else if (req.method == "GET" && path == "/api/brain") {
            handle_brain_get(query, fd);
        } else if (req.method == "POST" && path == "/api/brain") {
            handle_brain_add(req, fd);
        } else if (req.method == "POST" && path == "/api/brain/forget") {
            handle_brain_forget(req, fd);
        } else if (req.method == "POST" && path == "/api/generate") {
            handle_generate(req, fd);
        } else if (req.method == "POST" && path == "/api/save") {
            handle_save(req, fd);
        } else if (req.method == "OPTIONS") {
            send_response(fd, 204, "No Content", "text/plain", "");
        } else {
            send_response(fd, 404, "Not Found", "application/json", "{\"error\":\"rota nao encontrada\"}");
        }
    }
    LUNA_CLOSESOCK(fd);
}

int run_http_server(int port, const std::string& initial_model, const std::string& models_dir,
                     const std::string& brain_dir, const std::string& session,
                     int ctx, bool use_brain) {
    g_models_dir = models_dir;
    g_state.brain_dir = brain_dir;
    g_state.ctx_budget = ctx;
    if (use_brain) {
        if (g_brain.open(brain_dir)) g_state.brain = &g_brain;
        else std::fprintf(stderr, "[cerebro] nao consegui abrir '%s' -- seguindo sem memoria\n", brain_dir.c_str());
    }

#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2,2), &wsa) != 0) {
        std::fprintf(stderr, "falha ao iniciar winsock\n");
        return 1;
    }
#endif

    if (!initial_model.empty()) {
        if (load_model_smart(g_state, initial_model, true)) {
            set_session(g_state, session);
            std::fprintf(stderr, "[sessao] '%s': %zu turnos | cerebro: %s\n", g_state.session.c_str(), g_state.history.size(),
                         g_state.brain ? (std::to_string(g_state.brain->size()) + " lembrancas").c_str() : "desligado");
        } else {
            std::fprintf(stderr, "nao foi possivel carregar o modelo inicial — servidor sobe sem modelo, use /api/models pra ver as opcoes\n");
        }
    } else {
        std::fprintf(stderr, "nenhum modelo inicial passado (-m) — suba com -m ou use um endpoint depois de implementar troca de modelo\n");
    }

    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == LUNA_INVALID_SOCK) { std::fprintf(stderr, "falha ao criar socket\n"); return 1; }

    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY; // escuta em todas as interfaces — dá
                                        // pra acessar de outro aparelho na
                                        // mesma rede local, não só localhost
    addr.sin_port = htons((uint16_t)port);

    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) {
        std::fprintf(stderr, "falha ao fazer bind na porta %d (ja esta em uso?)\n", port);
        return 1;
    }
    if (listen(srv, 16) != 0) {
        std::fprintf(stderr, "falha ao escutar na porta %d\n", port);
        return 1;
    }

    std::fprintf(stderr,
        "\nluna-lite servidor rodando em http://0.0.0.0:%d\n"
        "  - nesse mesmo aparelho: http://localhost:%d\n"
        "  - de outro aparelho na mesma rede: http://<ip-deste-aparelho>:%d\n"
        "Ctrl+C pra parar.\n\n", port, port, port);

    while (true) {
        sockaddr_in cli{};
#if defined(_WIN32)
        int cli_len = sizeof(cli);
#else
        socklen_t cli_len = sizeof(cli);
#endif
        sock_t fd = accept(srv, (sockaddr*)&cli, &cli_len);
        if (fd == LUNA_INVALID_SOCK) continue;
        // Uma thread por conexão — simples, e como as requisições reais
        // (geração) serializam no g_mutex de qualquer forma, não tem
        // problema de corrida; só paraleliza a parte de I/O de rede.
        std::thread(handle_connection, fd).detach();
    }

    LUNA_CLOSESOCK(srv);
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}

}
