#include "luna/httpserver.h"
#include "luna/engine.h"
#include "luna/models.h"
#include "luna/brain.h"
#include "luna/embed.h"
#include "luna/jsonlite.h"
#include "luna/quant.h"
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <utility>
#include <system_error>
#include <csignal>
#include <chrono>
#include <filesystem>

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
<html lang="pt-BR" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>luna-lite — chat</title>
<style>
  :root, [data-theme="dark"] {
    --bg: #0f1115; --panel: #171a21; --text: #e8e8ea; --muted: #8a8f98;
    --accent: #4f8cff; --accent-text: #fff;
    --bubble-user: #2a3142; --bubble-ai: #1b1f28;
    --border: #262b36; --input: #0f1115;
    --code-bg: #0b0d11; --code-border: #2a2f3a; --code-text: #d6deeb;
    --danger: #e5484d;
  }
  [data-theme="light"] {
    --bg: #f5f6f8; --panel: #ffffff; --text: #1a1d23; --muted: #6b7280;
    --accent: #2f6fed; --accent-text: #fff;
    --bubble-user: #e6edff; --bubble-ai: #f1f2f4;
    --border: #e3e5e9; --input: #ffffff;
    --code-bg: #1e2430; --code-border: #2a2f3a; --code-text: #d6deeb;
    --danger: #d92d20;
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
    padding: 10px 14px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    background: var(--panel); gap: 8px;
  }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .brand .moon { font-size: 20px; }
  .brand h1 { font-size: 15px; margin: 0; font-weight: 600; line-height: 1.2; }
  .brand .model { font-size: 12px; color: var(--muted); display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 62vw; }
  button { border: none; border-radius: 10px; padding: 0 14px; min-height: 38px; background: var(--accent); color: var(--accent-text); font-size: 14px; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  button.ghost { background: transparent; color: var(--muted); border: 1px solid var(--border); font-weight: 500; padding: 0 10px; min-height: 32px; font-size: 13px; }
  button.danger { background: var(--danger); }
  button.iconbtn { background: transparent; color: var(--text); border: 1px solid var(--border); min-width: 38px; padding: 0 8px; font-size: 16px; }
  #controls, #sessionbar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding: 8px 12px 0; font-size: 13px; color: var(--muted);
  }
  #tokenbar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding: 8px 12px 0; font-size: 13px; color: var(--muted);
  }
  #controls label, #sessionbar label, #tokenbar label { display: flex; align-items: center; gap: 6px; }
  select, input[type="number"], input[type="text"], input[type="password"] {
    background: var(--input); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 8px; font-size: 13.5px; font-family: inherit;
  }
  select { max-width: 52vw; }
  input[type="number"] { width: 70px; }
  input[type="text"] { width: 130px; }
  #tokenInput { width: 200px; }
  #status { margin: 8px 12px 0; padding: 8px 10px; border-radius: 8px; font-size: 13px; background: var(--bubble-ai); border: 1px solid var(--border); }
  #status.error { border-color: var(--danger); color: var(--danger); }
  #log { flex: 1; overflow-y: auto; padding: 16px 12px; display: flex; flex-direction: column; gap: 10px; }
  .msg { max-width: 88%; padding: 10px 13px; border-radius: 12px; line-height: 1.5; font-size: 14.5px; word-wrap: break-word; overflow-wrap: break-word; }
  .user { align-self: flex-end; background: var(--bubble-user); border-bottom-right-radius: 3px; white-space: pre-wrap; }
  .ai { align-self: flex-start; background: var(--bubble-ai); border: 1px solid var(--border); border-bottom-left-radius: 3px; }
  .ai .body p { margin: 0 0 8px; }
  .ai .body p:last-child { margin-bottom: 0; }
  .ai .body code { background: var(--code-bg); color: var(--code-text); padding: 1px 5px; border-radius: 5px; font-size: 13px; font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
  .codeblock { margin: 8px 0; border: 1px solid var(--code-border); border-radius: 8px; overflow: hidden; }
  .codeblock .codehead { display: flex; justify-content: space-between; align-items: center; background: var(--code-bg); padding: 4px 8px; font-size: 12px; color: var(--muted); }
  .codeblock .codehead button { min-height: 24px; padding: 0 8px; font-size: 12px; border-radius: 6px; }
  .codeblock pre { margin: 0; padding: 10px; background: var(--code-bg); overflow-x: auto; }
  .codeblock pre code { background: none; padding: 0; font-size: 13px; line-height: 1.45; }
  .actions { display: flex; gap: 6px; margin-top: 8px; }
  .actions button { min-height: 26px; padding: 0 9px; font-size: 12px; border-radius: 7px; background: transparent; color: var(--muted); border: 1px solid var(--border); font-weight: 500; }
  .stats { font-size: 11px; color: var(--muted); margin-top: 6px; }
  .recall-list { margin-top: 8px; padding-top: 6px; border-top: 1px dashed var(--border); font-size: 12px; color: var(--muted); }
  .recall-title { font-weight: 600; margin-bottom: 2px; }
  .recall-item { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .recall-id { font-weight: 600; color: var(--text); }
  .typing { display: inline-flex; gap: 4px; padding: 6px 2px; }
  .typing span { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); animation: blink 1.2s infinite; }
  .typing span:nth-child(2) { animation-delay: .2s; }
  .typing span:nth-child(3) { animation-delay: .4s; }
  @keyframes blink { 0%, 80%, 100% { opacity: .25; } 40% { opacity: 1; } }
  #bar { display: flex; gap: 8px; padding: 10px 12px; border-top: 1px solid var(--border); background: var(--panel); }
  #prompt { flex: 1; resize: none; border-radius: 10px; border: 1px solid var(--border); background: var(--input); color: var(--text); padding: 10px 12px; font-size: 14.5px; font-family: inherit; max-height: 140px; }
  footer { padding: 6px 12px calc(8px + env(safe-area-inset-bottom, 0px)); font-size: 11.5px; color: var(--muted); text-align: center; background: var(--panel); border-top: 1px solid var(--border); }
  .hidden { display: none !important; }
  @media (min-width: 700px) { .msg { max-width: 75%; } #log { padding: 16px 24px; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="moon">&#x1F319;</span>
    <div>
      <h1>luna-lite</h1>
      <span class="model" id="modelName">carregando...</span>
    </div>
  </div>
  <button class="iconbtn" id="themeBtn" onclick="toggleTheme()" title="Alternar tema claro/escuro">&#x2600;&#xFE0F;</button>
</header>
<div id="tokenbar" class="hidden">
  <label>Token do servidor
    <input id="tokenInput" type="password" placeholder="token" autocomplete="off" spellcheck="false">
  </label>
  <button class="ghost" onclick="saveToken()">usar token</button>
  <span id="tokenMsg"></span>
</div>
<div id="controls">
  <label>Modelo
    <select id="modelSelect" onchange="switchModel()"><option value="">carregando modelos...</option></select>
  </label>
  <label>Temperatura <input id="tempInput" type="number" min="0" max="2" step="0.1" value="0.7"></label>
  <label>M&aacute;x. tokens <input id="maxInput" type="number" min="1" max="4096" step="1" value="200"></label>
  <label title="Pedir só um objeto JSON válido na resposta (a página mostra como bloco de código)">JSON <input id="jsonCheck" type="checkbox"></label>
</div>
<div id="sessionbar">
  <label>Sess&atilde;o <input id="sessionInput" type="text" value="web" spellcheck="false"></label>
  <button class="ghost" onclick="switchSession()">trocar sess&atilde;o</button>
  <button class="ghost" onclick="clearChat()">nova conversa</button>
  <button class="ghost" onclick="regenerate()">regenerar &uacute;ltima</button>
  <button class="ghost" onclick="remember()">lembrar...</button>
  <button class="ghost" onclick="searchBrain()">mem&oacute;rias</button>
  <button class="ghost" onclick="saveLast()">salvar &uacute;ltima</button>
</div>
<div id="status" class="hidden"></div>
<div id="log"></div>
<div id="bar">
  <textarea id="prompt" rows="1" placeholder="Pergunta..."></textarea>
  <button id="stopBtn" class="danger hidden" onclick="stopGeneration()">Parar</button>
  <button id="send" onclick="send()">Enviar</button>
</div>
<footer>&#x26A0;&#xFE0F; __AUTH_FOOTER__</footer>
<script>
let lastReply = "";
let lastUserPrompt = "";
let abortCtrl = null;
let generating = false;
let statusTimer = null;

// ---- token (2.0.0, frente 4): o servidor pode exigir
// Authorization: Bearer. O token fica só no sessionStorage (some ao
// fechar a aba) — nunca em localStorage. AUTH_REQUIRED vem do
// servidor, que substitui __AUTH_REQUIRED__ por true/false ao servir
// a página (sem token, a página é exatamente a de antes).
const AUTH_REQUIRED = __AUTH_REQUIRED__;
function getToken() {
  try { return sessionStorage.getItem('luna-token') || ''; } catch (e) { return ''; }
}
function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  const t = getToken();
  if (t) h['Authorization'] = 'Bearer ' + t;
  return h;
}
// Todo fetch passa por aqui: anexa o token (se houver) e, num 401,
// mostra o campo de token com a mensagem — o servidor pede token.
async function apiFetch(url, opts) {
  opts = opts || {};
  opts.headers = authHeaders(opts.headers);
  const r = await fetch(url, opts);
  if (r.status === 401) showTokenBar(true);
  return r;
}
function showTokenBar(withMsg) {
  const bar = document.getElementById('tokenbar');
  bar.classList.remove('hidden');
  if (withMsg) document.getElementById('tokenMsg').textContent = 'este servidor pede um token — digite o token para continuar';
  document.getElementById('tokenInput').focus();
}
function saveToken() {
  const t = document.getElementById('tokenInput').value.trim();
  if (!t) { document.getElementById('tokenMsg').textContent = 'digite o token'; return; }
  try { sessionStorage.setItem('luna-token', t); } catch (e) {}
  document.getElementById('tokenbar').classList.add('hidden');
  document.getElementById('tokenMsg').textContent = '';
  refreshIdentity(); loadModels(); loadHistory();
}
if (AUTH_REQUIRED && !getToken()) showTokenBar(false);

function showStatus(msg, isError) {
  const el = document.getElementById('status');
  el.textContent = msg;
  el.className = isError ? 'error' : '';
  el.classList.remove('hidden');
  clearTimeout(statusTimer);
  statusTimer = setTimeout(() => el.classList.add('hidden'), 8000);
}

function fmtParams(p) { return p >= 1e9 ? (p/1e9).toFixed(1) + 'B' : Math.round(p/1e6) + 'M'; }

// ---- tema claro/escuro (escuro por padrão; escolha salva no navegador) ----
function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  document.getElementById('themeBtn').innerHTML = t === 'dark' ? '&#x2600;&#xFE0F;' : '&#x1F319;';
  try { localStorage.setItem('luna-theme', t); } catch (e) {}
}
function toggleTheme() {
  applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
}
try {
  const saved = localStorage.getItem('luna-theme');
  if (saved === 'light' || saved === 'dark') applyTheme(saved); else applyTheme('dark');
} catch (e) { applyTheme('dark'); }

// ---- escape + markdown mínimo (o escape vem SEMPRE antes da formatação) ----
// Todo texto do usuário e do modelo passa por escapeHtml antes de virar
// HTML. Sem isso, uma mensagem com <script> viraria tag de verdade na
// página. O markdown só formata o texto JÁ escapado.
function escapeHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
function renderInline(escaped) {
  let s = escaped.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*\n])\*([^*]+)\*/g, '$1<em>$2</em>');
  return s;
}
function renderMarkdown(raw) {
  // Blocos de código cercados por ``` (primeira linha pode ser a linguagem).
  const chunks = raw.split('```');
  const out = [];
  for (let i = 0; i < chunks.length; i++) {
    if (i % 2 === 1) {
      let code = chunks[i].replace(/^\n/, '');
      let lang = '';
      const nl = code.indexOf('\n');
      if (nl > 0 && /^[a-zA-Z0-9_+-]{1,20}$/.test(code.slice(0, nl).trim())) {
        lang = code.slice(0, nl).trim();
        code = code.slice(nl + 1);
      }
      out.push('<div class="codeblock"><div class="codehead"><span>' + escapeHtml(lang || 'código') +
        '</span><button onclick="copyCode(this)">copiar</button></div><pre><code>' +
        escapeHtml(code.replace(/\n$/, '')) + '</code></pre></div>');
    } else {
      out.push(renderInline(escapeHtml(chunks[i])).replace(/\n/g, '<br>'));
    }
  }
  return out.join('');
}

function copyText(text, btn) {
  const done = () => { if (btn) { const old = btn.textContent; btn.textContent = 'copiado!'; setTimeout(() => btn.textContent = old, 1200); } };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
  } else fallbackCopy(text, done);
}
function fallbackCopy(text, done) {
  const ta = document.createElement('textarea');
  ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
  document.body.appendChild(ta); ta.select();
  try { document.execCommand('copy'); } catch (e) {}
  document.body.removeChild(ta); done();
}
function copyCode(btn) {
  const code = btn.closest('.codeblock').querySelector('code').textContent;
  copyText(code, btn);
}

function scrollLog() {
  const log = document.getElementById('log');
  log.scrollTop = log.scrollHeight;
}

function addMsg(role, rawText) {
  const log = document.getElementById('log');
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'user' : 'ai');
  if (role === 'user') {
    div.textContent = rawText;  // texto do usuário: sempre como texto, nunca HTML
  } else {
    div.dataset.raw = rawText;
    const body = document.createElement('div');
    body.className = 'body';
    body.innerHTML = renderMarkdown(rawText);
    div.appendChild(body);
    const actions = document.createElement('div');
    actions.className = 'actions';
    const copyBtn = document.createElement('button');
    copyBtn.textContent = 'copiar resposta';
    copyBtn.onclick = () => copyText(div.dataset.raw, copyBtn);
    actions.appendChild(copyBtn);
    div.appendChild(actions);
  }
  log.appendChild(div);
  scrollLog();
  return div;
}

function refreshIdentity() {
  apiFetch('/api/identity').then(r => r.json()).then(d => {
    const el = document.getElementById('modelName');
    if (!d.loaded) { el.textContent = '(nenhum modelo)'; return; }
    el.textContent = d.name + ' | ' + d.arch + ' ~' + fmtParams(d.params) + ' ' + d.quant +
      ' | janela ' + d.ctx_active + ' | ' + (d.brain === null ? 'sem cérebro' : d.brain + ' lembranças') +
      ' | sessão ' + d.session;
    const sess = document.getElementById('sessionInput');
    if (sess && d.session) sess.value = d.session;
  }).catch(() => {});
}

function loadModels() {
  apiFetch('/api/models').then(r => r.json()).then(d => {
    const sel = document.getElementById('modelSelect');
    sel.innerHTML = '';
    const runnable = (d.models || []).filter(m => m.runnable !== false && m.ok !== false);
    if (!runnable.length) {
      const o = document.createElement('option');
      o.value = ''; o.textContent = '(nenhum modelo encontrado)';
      sel.appendChild(o); return;
    }
    runnable.forEach(m => {
      const o = document.createElement('option');
      o.value = m.filename;
      o.textContent = m.filename + ' (' + m.arch + ', ' + m.size_mb + ' MB)';
      if (d.loaded && d.loaded.endsWith('/' + m.filename)) o.selected = true;
      sel.appendChild(o);
    });
  }).catch(() => {
    const sel = document.getElementById('modelSelect');
    sel.innerHTML = '<option value="">(erro ao listar modelos)</option>';
  });
}

function loadHistory() {
  apiFetch('/api/history').then(r => r.json()).then(d => {
    (d.turns || []).forEach(t => {
      addMsg('user', t.u);
      const div = addMsg('ai', t.a);
      const st = document.createElement('div');
      st.className = 'stats';
      div.appendChild(st);
      lastReply = t.a; lastUserPrompt = t.u;
    });
  }).catch(() => {});
}
refreshIdentity();
loadModels();
loadHistory();

function setGenerating(on) {
  generating = on;
  document.getElementById('send').disabled = on;
  document.getElementById('stopBtn').classList.toggle('hidden', !on);
  document.getElementById('modelSelect').disabled = on;
}

function clearChat() {
  if (generating) return;
  apiFetch('/api/reset', {method: 'POST'}).then(r => r.json()).then(d => {
    if (d.ok) { document.getElementById('log').innerHTML = ''; lastReply = ''; lastUserPrompt = ''; }
    else showStatus(d.error || 'não consegui limpar', true);
  }).catch(() => showStatus('erro de rede ao limpar', true));
}

function switchSession() {
  if (generating) return;
  const name = document.getElementById('sessionInput').value.trim();
  if (!name) { showStatus('digite um nome de sessão', true); return; }
  apiFetch('/api/session', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name})}).then(r => r.json()).then(d => {
    if (d.ok) {
      document.getElementById('log').innerHTML = ''; lastReply = ''; lastUserPrompt = '';
      loadHistory(); refreshIdentity();
      showStatus('sessão "' + d.session + '" (' + d.turns + ' turnos)');
    } else showStatus(d.error || 'não consegui trocar de sessão', true);
  }).catch(() => showStatus('erro de rede ao trocar de sessão', true));
}

async function switchModel() {
  if (generating) return;
  const sel = document.getElementById('modelSelect');
  const name = sel.value;
  if (!name) return;
  sel.disabled = true;
  showStatus('trocando de modelo para ' + name + '... (a conversa atual é limpa)');
  try {
    const r = await apiFetch('/api/model', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model: name})});
    const d = await r.json();
    if (d.ok) {
      document.getElementById('log').innerHTML = ''; lastReply = ''; lastUserPrompt = '';
      refreshIdentity();
      showStatus('modelo trocado: ' + d.name + ' (' + d.arch + ')');
    } else {
      showStatus('não trocou: ' + (d.error || r.status), true);
      loadModels(); // volta a seleção para o modelo carregado
    }
  } catch (e) { showStatus('erro de rede ao trocar de modelo', true); }
  sel.disabled = false;
}

async function remember() {
  const t = prompt('o que o modelo deve lembrar?');
  if (!t) return;
  const r = await apiFetch('/api/brain', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: t})});
  const d = await r.json();
  showStatus(d.ok ? 'lembrado (id ' + d.id + ')' : (d.error || 'erro'), !d.ok);
  refreshIdentity();
}

async function searchBrain() {
  const q = prompt('buscar nas memórias (vazio = mais recentes):', '');
  if (q === null) return;
  const r = await apiFetch('/api/brain?q=' + encodeURIComponent(q));
  const d = await r.json();
  if (!d.enabled) { showStatus('cérebro desligado', true); return; }
  showStatus(d.count + ' lembranças no total — ' + (d.results.map(x => '[' + x.id + '] ' + x.text.replace(/\n/g, ' | ').slice(0, 140)).join(' | ') || '(nada)'));
}

async function saveLast() {
  if (!lastReply) { showStatus('nada pra salvar ainda', true); return; }
  const name = prompt('salvar como (dentro de outputs/):', 'resposta.txt');
  if (!name) return;
  const r = await apiFetch('/api/save', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: lastReply, filename: name})
  });
  const d = await r.json();
  showStatus(d.ok ? ('salvo em ' + d.path) : ('erro: ' + d.error), !d.ok);
}

function stopGeneration() {
  if (abortCtrl) abortCtrl.abort();
}

async function regenerate() {
  if (generating || !lastUserPrompt) { if (!lastUserPrompt) showStatus('nada pra regenerar ainda', true); return; }
  const log = document.getElementById('log');
  const ais = log.querySelectorAll('.msg.ai');
  if (ais.length) ais[ais.length - 1].remove();
  await send(lastUserPrompt, true);
}

async function send(promptOverride, skipUserBubble) {
  const box = document.getElementById('prompt');
  const text = (promptOverride !== undefined ? promptOverride : box.value).trim();
  if (!text || generating) return;
  if (promptOverride === undefined) box.value = '';
  lastUserPrompt = text;
  if (!skipUserBubble) addMsg('user', text);

  const log = document.getElementById('log');
  const aiDiv = document.createElement('div');
  aiDiv.className = 'msg ai';
  const body = document.createElement('div');
  body.className = 'body';
  const typing = document.createElement('div');
  typing.className = 'typing';
  typing.innerHTML = '<span></span><span></span><span></span>';
  body.appendChild(typing);
  aiDiv.appendChild(body);
  const statSpan = document.createElement('div');
  statSpan.className = 'stats';
  statSpan.textContent = 'digitando...';
  aiDiv.appendChild(statSpan);
  log.appendChild(aiDiv);
  scrollLog();

  const temp = Math.min(2, Math.max(0, parseFloat(document.getElementById('tempInput').value) || 0.7));
  const maxTok = Math.min(4096, Math.max(1, parseInt(document.getElementById('maxInput').value) || 200));
  // JSON (2.0.0, frente 3): marcado, pede só um objeto JSON válido;
  // desmarcado, não manda o campo e vale o padrão do servidor.
  const wantJson = document.getElementById('jsonCheck').checked;
  const reqBody = {prompt: text, temp: temp, max_tokens: maxTok};
  if (wantJson) reqBody.json = true;

  abortCtrl = new AbortController();
  setGenerating(true);
  let accumulated = '';
  let gotToken = false;
  let aborted = false;

  try {
    const resp = await apiFetch('/api/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(reqBody),
      signal: abortCtrl.signal
    });

    if (!resp.ok || !resp.body) {
      const d = await resp.json().catch(() => ({error: 'resposta inválida'}));
      body.textContent = '[erro] ' + (d.error || resp.status);
      statSpan.textContent = '';
      setGenerating(false); box.focus(); return;
    }

    // Lê o stream de linhas JSON (ndjson) conforme elas chegam — cada
    // chunk pode trazer uma linha inteira, um pedaço de linha, ou várias
    // linhas de uma vez, então bufferiza e processa por "\n".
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
          if (!gotToken) { gotToken = true; body.innerHTML = ''; }
          accumulated += ev.text;
          body.textContent = accumulated;  // durante o stream: texto puro
          statSpan.textContent = ev.n + ' tok | último: ' + ev.dt_ms.toFixed(0) + 'ms | ' + ev.tok_per_s.toFixed(1) + ' tok/s';
          aiDiv.scrollIntoView({block: 'nearest'});
        } else if (ev.type === 'done') {
          lastReply = ev.text;
          aiDiv.dataset.raw = ev.text;
          // JSON (2.0.0, frente 3): resposta válida vira bloco de
          // código; inválida mostra o aviso do servidor e o texto
          // parcial como texto comum (nunca como JSON válido).
          if (ev.json_ok === true) {
            body.innerHTML = renderMarkdown('```json\n' + ev.text + '\n```');
          } else if (ev.json_ok === false) {
            showStatus(ev.error || 'a resposta não é um JSON válido', true);
            body.innerHTML = renderMarkdown(ev.text);
          } else {
            body.innerHTML = renderMarkdown(ev.text);  // fim: texto escapado + markdown
          }
          statSpan.textContent = ev.tokens + ' tokens em ' + ev.elapsed_s.toFixed(1) + 's (' + ev.tok_per_s.toFixed(1) + ' tok/s média)' +
                                  (ev.json_ok === true ? ' — JSON válido' : ev.json_ok === false ? ' — JSON inválido' : '') +
                                  (ev.saved_to ? ' — salvo em ' + ev.saved_to : '');
          const actions = document.createElement('div');
          actions.className = 'actions';
          const copyBtn = document.createElement('button');
          copyBtn.textContent = 'copiar resposta';
          copyBtn.onclick = () => copyText(aiDiv.dataset.raw, copyBtn);
          actions.appendChild(copyBtn);
          aiDiv.appendChild(actions);
          // Lembranças usadas neste turno (2.0.0): seção discreta abaixo
          // da resposta, com id e texto curto. textContent, nunca
          // innerHTML: o texto da lembrança pode conter HTML.
          if (ev.recall && ev.recall.length) {
            const recDiv = document.createElement('div');
            recDiv.className = 'recall-list';
            const title = document.createElement('div');
            title.className = 'recall-title';
            title.textContent = 'lembranças usadas';
            recDiv.appendChild(title);
            ev.recall.forEach(r => {
              const item = document.createElement('div');
              item.className = 'recall-item';
              const idSpan = document.createElement('span');
              idSpan.className = 'recall-id';
              idSpan.textContent = '[' + r.id + ']';
              item.appendChild(idSpan);
              const txt = document.createElement('span');
              const t = (r.text || '');
              txt.textContent = ' ' + (t.length > 120 ? t.slice(0, 120) + '…' : t);
              item.appendChild(txt);
              recDiv.appendChild(item);
            });
            aiDiv.appendChild(recDiv);
          }
        } else if (ev.error) {
          body.textContent = '[erro] ' + ev.error;
          statSpan.textContent = '';
        }
      }
    }
  } catch (e) {
    aborted = (e && e.name === 'AbortError');
    if (aborted) {
      statSpan.textContent = accumulated ? '(interrompido)' : '(interrompido antes do primeiro token)';
      if (accumulated) { body.innerHTML = renderMarkdown(accumulated); aiDiv.dataset.raw = accumulated; lastReply = accumulated; }
      else body.textContent = '';
    } else {
      body.textContent = accumulated || ('[erro de rede] ' + e);
      statSpan.textContent = '';
    }
  }
  setGenerating(false);
  box.focus();
  refreshIdentity();
}

const promptBox = document.getElementById('prompt');
promptBox.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
promptBox.addEventListener('input', () => {
  promptBox.style.height = 'auto';
  promptBox.style.height = Math.min(140, promptBox.scrollHeight) + 'px';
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
    std::string auth;  // valor do header Authorization (vazio se ausente)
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
        } else if (lower.rfind("authorization:", 0) == 0) {
            // Guarda o header pra autenticação (2.0.0, frente 4): o
            // valor depois dos ':', sem espaços nas pontas.
            std::string v = line.substr(14);
            size_t b = v.find_first_not_of(" \t");
            size_t e = v.find_last_not_of(" \t");
            req.auth = (b == std::string::npos) ? "" : v.substr(b, e - b + 1);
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
                           const std::string& content_type, const std::string& body,
                           const std::string& extra_headers = "") {
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n";
    resp += "Content-Type: " + content_type + "\r\n";
    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    resp += "Connection: close\r\n";
    resp += "Access-Control-Allow-Origin: *\r\n";
    if (!extra_headers.empty()) resp += extra_headers;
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
static void send_chunked_headers(sock_t fd, const char* content_type = "application/x-ndjson; charset=utf-8") {
    std::string head =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: ";
    head += content_type;
    head += "\r\n"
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

// Token de autenticação do servidor (2.0.0, frente 4): vazio = sem
// autenticação (comportamento de antes). Nunca é impresso em log.
static std::string g_auth_token;

// Comparação em tempo constante: tamanho e bytes com XOR acumulado —
// um `==` direto vaza, pelo tempo, quantos bytes iniciais batem.
static bool token_equal(const std::string& a, const std::string& b) {
    unsigned diff = (unsigned)(a.size() ^ b.size());
    size_t n = std::max(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        unsigned char x = i < a.size() ? (unsigned char)a[i] : 0;
        unsigned char y = i < b.size() ? (unsigned char)b[i] : 0;
        diff |= (unsigned)(x ^ y);
    }
    return diff == 0;
}

// "Bearer <token>" (o esquema não diferencia maiúscula/minúscula).
// Sem token configurado, tudo passa como antes.
static bool token_ok(const HttpRequest& req) {
    if (g_auth_token.empty()) return true;
    const std::string& h = req.auth;
    if (h.size() <= 7) return false;
    std::string scheme = h.substr(0, 7);
    for (auto& c : scheme) c = (char)std::tolower((unsigned char)c);
    if (scheme != "bearer ") return false;
    return token_equal(h.substr(7), g_auth_token);
}

// A página é a mesma de antes, com dois trechos substituídos na hora
// de servir: AUTH_REQUIRED (true/false) e o texto do rodapé. Sem
// token, o rodapé é o aviso de antes e o campo de token não aparece.
static std::string render_page() {
    std::string page = HTML_PAGE;
    auto repl = [&](const std::string& from, const std::string& to) {
        size_t p = page.find(from);
        if (p != std::string::npos) page.replace(p, from.size(), to);
    };
    if (g_auth_token.empty()) {
        repl("__AUTH_REQUIRED__", "false");
        repl("__AUTH_FOOTER__", "Servidor sem autentica&ccedil;&atilde;o &mdash; qualquer pessoa na mesma rede pode usar. S&oacute; use na sua rede local.");
    } else {
        repl("__AUTH_REQUIRED__", "true");
        repl("__AUTH_FOOTER__", "Acesso protegido por token &mdash; sem HTTPS, o token viaja em texto puro na rede local. S&oacute; use na sua rede local.");
    }
    return page;
}

// recall_json é definido mais abaixo (junto do /api/brain); o generate
// usa antes — declaração antecipada (2.0.0: campo "recall" no done).
static std::string recall_json(const Recall& r);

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
    // JSON (2.0.0, frente 3): "json":true pede só um objeto JSON
    // válido; ausente, vale o padrão do servidor (--json no serve);
    // "json":false desliga por requisição. Usa json::get_bool (busca
    // no nível 0): um "\"json\": true" dentro do texto do prompt não
    // pode virar parâmetro.
    bool want_json = false;
    bool json_requested = json::get_bool(req.body, "json", want_json);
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
    // O modo JSON desta requisição não vaza para as próximas: salva o
    // padrão do servidor, usa o da requisição, restaura depois.
    if (!json_requested) want_json = g_state.json_mode;
    const bool saved_json_mode = g_state.json_mode;
    g_state.json_mode = want_json;
    chat_init(g_state, false);

    send_chunked_headers(fd);
    bool conn_alive = true;
    int generated_tokens = 0;

    auto t0 = std::chrono::steady_clock::now();
    std::string text = chat_reply(g_state, prompt, /*stream_stdout=*/false, /*live_stats=*/false,
        [&](const std::string& piece, int n_so_far, double dt_ms) {
            generated_tokens = n_so_far;
            // Peça vazia = token de preâmbulo descartado no modo JSON
            // (ou token que só completou um caractere UTF-8): conta
            // para as estatísticas, mas não vira linha de token.
            if (piece.empty()) return;
            if (!conn_alive) return; // se o navegador fechou a aba, para de tentar mandar
            double avg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::string line = "{\"type\":\"token\",\"text\":\"" + json_escape(piece) + "\","
                                "\"n\":" + std::to_string(n_so_far) + ","
                                "\"dt_ms\":" + std::to_string(dt_ms) + ","
                                "\"tok_per_s\":" + std::to_string(avg > 0 ? n_so_far/avg : 0.0) + "}\n";
            conn_alive = send_chunk(fd, line);
        });
    // O json_ok é do chat_reply desta requisição; o modo volta ao
    // padrão do servidor antes de montar o done.
    const bool json_ok = g_state.json_ok;
    g_state.json_mode = saved_json_mode;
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
    // "recall" (2.0.0): as lembranças injetadas neste turno — as mesmas
    // que o chat_reply guardou em last_recalls. Sempre presente (lista
    // vazia quando nenhuma foi usada), para a página mostrar a seção
    // "lembranças usadas" sem quebrar o formato ndjson.
    int approx_tokens = generated_tokens;
    std::string recall_field = ",\"recall\":[";
    for (size_t i = 0; i < g_state.last_recalls.size(); ++i) {
        if (i) recall_field += ",";
        recall_field += recall_json(g_state.last_recalls[i]);
    }
    recall_field += "]";
    // JSON (2.0.0, frente 3): o done só afirma JSON válido depois de
    // passar pelo validador (json_ok vem do chat_reply). Sem JSON
    // válido, o erro é explícito e o texto parcial vai no campo
    // "text" para depuração, marcado como inválido — nunca como se
    // fosse JSON válido. Os campos só aparecem quando o modo JSON
    // estava EFETIVAMENTE ligado nesta requisição (pedido ou padrão
    // do servidor): com "json":false, o done é o de antes, sem eles.
    std::string json_field;
    if (want_json) {
        json_field = ",\"json_ok\":";
        json_field += json_ok ? "true" : "false";
        if (!json_ok) {
            json_field += ",\"error\":\"resposta nao e um JSON valido: o modelo nao fechou um objeto JSON dentro de " +
                std::to_string((int)max_tokens) + " tokens (aumente max_tokens ou reformule o pedido para pedir so JSON)\"";
        }
    }
    std::string done_line = "{\"type\":\"done\",\"text\":\"" + json_escape(text) + "\","
                             "\"tokens\":" + std::to_string(approx_tokens) + ","
                             "\"elapsed_s\":" + std::to_string(el) + ","
                             "\"tok_per_s\":" + std::to_string(el > 0 ? approx_tokens/el : 0.0) +
                             recall_field + json_field + saved_field + "}\n";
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
                "\"runnable\":" + std::string(is_runnable_model(models[i]) ? "true" : "false") + ","
                "\"ok\":" + std::string(models[i].load_ok ? "true" : "false") + ","
                "\"size_mb\":" + std::to_string(models[i].size_mb) + "}";
    }
    body += "]}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

// Validação barata antes de trocar o modelo no servidor: lê o header
// GGUF (mmap, sem carregar pesos), confere arquitetura e quantizações.
// Sem isso, um arquivo ruim derrubaria o modelo atual antes de falhar —
// e no celular, com pouca RAM, carregar dois modelos ao mesmo tempo para
// validar (um rascunho + o atual) poderia estourar a memória.
static std::string validate_model_file(const std::string& path) {
    GgufFile g;
    if (!g.load(path)) return "nao consegui ler o arquivo (corrompido ou nao e GGUF)";
    std::string arch = g.arch();
    if (!create_backend(arch)) {
        std::string msg = arch_support_message(arch);
        return "arquitetura '" + arch + "' sem backend" + (msg.empty() ? "" : " -- " + msg);
    }
    for (const auto& t : g.tensors()) {
        if (!get_dequant(t.type)) {
            const char* motivo = ggml_type_unsupported_reason((GgmlType)t.type);
            return std::string("quantizacao sem suporte: ") + ggml_type_name((GgmlType)t.type) +
                   (motivo ? std::string(" -- ") + motivo : "");
        }
    }
    return "";
}

// POST /api/model {"model": "<nome, parte do nome ou caminho>"}
// Troca o modelo carregado sem reiniciar o servidor. Outro modelo =
// outra conversa: o histórico é limpo (reset_conversation). Se a troca
// falhar na validação, o modelo atual continua carregado. Se falhar
// DEPOIS da validação (só falta de tensor no backend), o servidor fica
// sem modelo mas vivo — outro /api/model carrega um modelo bom.
struct ModelSwitch {
    bool ok = false;
    std::string path;      // caminho resolvido (se ok)
    std::string error;     // mensagem (se !ok)
    int status = 404;      // 404 nao encontrado/ambiguo, 422 invalido
    std::vector<ModelEntry> candidates;
};

// Resolve o pedido ("nome, parte do nome ou caminho") e valida o
// arquivo (header GGUF, arquitetura com backend, quantizações) SEM
// tocar no modelo carregado. É o passo comum do /api/model e dos
// endpoints OpenAI (/v1/chat/completions, /v1/embeddings), que usam
// a mesma resolução de nome que o CLI.
static ModelSwitch resolve_model_for_switch(const std::string& query) {
    ModelSwitch sw;
    std::vector<std::string> dirs;
    if (!g_models_dir.empty()) dirs.push_back(g_models_dir);
    for (auto& d : default_model_dirs()) dirs.push_back(d);
    std::string path;
    std::vector<ModelEntry> candidates;
    if (!resolve_model_path(query, dirs, path, candidates, ResolveKind::Runnable)) {
        sw.error = "modelo nao encontrado ou ambiguo";
        sw.status = 404;
        sw.candidates = candidates;
        return sw;
    }
    std::string bad = validate_model_file(path);
    if (!bad.empty()) {
        sw.error = bad;
        sw.status = 422;
        return sw;
    }
    sw.ok = true;
    sw.path = path;
    return sw;
}

// Carrega `path` no estado global (quem chama segura o g_mutex).
// No sucesso, limpa a conversa (outro modelo = outra conversa). Na
// falha, descarrega o modelo atual e deixa o servidor sem modelo mas
// vivo — igual ao /api/model fazia antes da extração.
static bool load_model_into_server(const std::string& path) {
    if (!load_model_smart(g_state, path, false)) {
        g_state.backend.reset();
        g_state.model_path.clear();
        g_state.identity = ModelIdentity{};
        g_state.tokens_seen.clear();
        g_state.cached_pos = 0;
        g_state.initialized = false;
        return false;
    }
    reset_conversation(g_state);
    return true;
}

static void handle_model(const HttpRequest& req, sock_t fd) {
    std::string query;
    if (!json::get_string(req.body, "model", query) || query.empty()) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"campo 'model' obrigatorio (nome, parte do nome ou caminho)\"}");
        return;
    }
    ModelSwitch sw = resolve_model_for_switch(query);
    if (!sw.ok) {
        std::string body = "{\"ok\":false,\"error\":\"" + json_escape(sw.error) + "\"";
        if (!sw.candidates.empty()) {
            body += ",\"candidates\":[";
            for (size_t i = 0; i < sw.candidates.size(); ++i) {
                if (i) body += ",";
                body += "\"" + json_escape(sw.candidates[i].filename) + "\"";
            }
            body += "]";
        }
        body += "}";
        send_response(fd, sw.status == 404 ? 404 : 422, sw.status == 404 ? "Not Found" : "Unprocessable Entity", "application/json", body);
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!load_model_into_server(sw.path)) {
        send_response(fd, 503, "Service Unavailable", "application/json", "{\"ok\":false,\"error\":\"falha ao carregar o modelo (o modelo anterior foi descarregado)\"}");
        return;
    }
    const ModelIdentity& d = g_state.identity;
    std::string body = "{\"ok\":true,\"name\":\"" + json_escape(d.name) + "\",\"arch\":\"" + json_escape(d.arch) +
        "\",\"quant\":\"" + json_escape(d.quant) + "\",\"params\":" + std::to_string(d.params) + "}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

// POST /api/reset — limpa a conversa atual (janela + sessão). O cérebro fica.
static void handle_reset(sock_t fd) {
    std::lock_guard<std::mutex> lock(g_mutex);
    reset_conversation(g_state);
    send_response(fd, 200, "OK", "application/json", "{\"ok\":true}");
}

// POST /api/session {"name": "<nome>"} — troca a sessão e carrega o
// histórico salvo dela (o conceito já existe no CLI: `luna sessions`).
static void handle_session(const HttpRequest& req, sock_t fd) {
    std::string name;
    if (!json::get_string(req.body, "name", name) || name.empty()) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"campo 'name' obrigatorio\"}");
        return;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    set_session(g_state, name);
    std::string body = "{\"ok\":true,\"session\":\"" + json_escape(g_state.session) + "\",\"turns\":" + std::to_string(g_state.history.size()) + "}";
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

// ===========================================================================
// API compatível com OpenAI (2.0.0, frente 1) + /api/embed
//
//   GET  /v1/models           lista os modelos rodáveis no formato OpenAI
//   POST /v1/chat/completions chat (com ou sem stream SSE)
//   POST /v1/embeddings       embeddings no formato OpenAI
//   POST /api/embed           o mesmo embedding, no formato simples do luna
//
// Decisões de desenho (o resto está documentado em MELHORIAS.md §22.6):
// - A API OpenAI é STATELESS: o contexto de cada requisição é montado
//   a partir do `messages` enviado, sem tocar na sessão persistida do
//   servidor. O `chat_reply` grava o turno na sessão e no cérebro, por
//   isso durante a chamada a sessão fica vazia e o cérebro fica nulo —
//   nada é persistido — e o estado da sessão web é restaurado depois.
//   O preço disso: o contexto em cache da sessão web é invalidado e o
//   próximo turno dela reprocessa a janela inteira.
// - Mensagens `system` (e `developer`) do cliente NÃO viram o system
//   prompt do motor — o `sys_text` é fixo por modelo e o motor não
//   troca o system por requisição sem reconstruir o estado. Elas
//   viram um prefixo "[Sistema]\n<texto>" na PRIMEIRA mensagem de
//   usuário do contexto montado.
// - O histórico enviado vira turnos sintéticos (pares user/assistant
//   antes da última mensagem de usuário); a última mensagem de usuário
//   é o prompt. Mensagem `assistant` sem user anterior e mensagem
//   `assistant` depois da última de usuário são ignoradas.
// - Sem recall do cérebro nestas rotas (o recall precisaria do cérebro
//   ligado durante o chat_reply, e o chat_reply gravaria o episódio).
//   A página web (/api/generate) continua com recall e sessão.
// - `usage.prompt_tokens` é contado de verdade: no primeiro token
//   gerado, cached_pos - n_so_far é exatamente o tamanho do prompt
//   que foi para o prefill. Só quando NENHUM token é gerado (o modelo
//   para no primeiro token) usa-se o fallback abaixo.
// ===========================================================================

static void send_openai_error(sock_t fd, int status, const char* status_text,
                              const std::string& message, const std::string& type,
                              const std::string& code) {
    std::string body = "{\"error\":{\"message\":\"" + json_escape(message) + "\",\"type\":\"" +
                       json_escape(type) + "\",\"code\":\"" + json_escape(code) + "\"}}";
    send_response(fd, status, status_text, "application/json; charset=utf-8", body);
}

// Lê response_format.type do corpo (2.0.0, frente 3 — saída
// estruturada). Devolve true quando o campo está ausente (type_out
// fica vazio = comportamento atual) ou é "json_object"/"text".
// Devolve false + err quando o campo existe mas é inválido: não é um
// objeto, não tem "type", ou o type não é suportado (json_schema, por
// exemplo, não é — o luna não valida contra um schema).
static bool parse_response_format(const std::string& body, std::string& type_out, std::string& err) {
    size_t p = 0;
    if (!json::find_top_key(body, "response_format", p)) return true;  // ausente
    json::skip_ws(body, p);
    if (p >= body.size() || body[p] != '{') {
        err = "response_format deve ser um objeto {\"type\": \"json_object\" ou \"text\"}";
        return false;
    }
    std::string sub = body.substr(p);  // do '{' em diante; find_top_key só lê este objeto
    std::string t;
    if (!json::get_string(sub, "type", t)) {
        err = "response_format sem campo 'type' (use \"json_object\" ou \"text\")";
        return false;
    }
    if (t != "json_object" && t != "text") {
        err = "response_format.type '" + t + "' nao suportado (use \"json_object\" ou \"text\")";
        return false;
    }
    type_out = t;
    return true;
}

// Erro OpenAI a partir do status que o ensure_openai_model devolveu:
// 404 = modelo não encontrado/ambíguo, 503 = sem modelo carregado,
// qualquer outro = requisição inválida (ex: arquivo inválido, que no
// /api/model é 422 e aqui vira 400).
static void send_openai_error_for_status(sock_t fd, int status, const std::string& message) {
    if (status == 404)
        send_openai_error(fd, 404, "Not Found", message, "invalid_request_error", "model_not_found");
    else if (status == 503)
        send_openai_error(fd, 503, "Service Unavailable", message, "service_unavailable", "model_not_loaded");
    else
        send_openai_error(fd, 400, "Bad Request", message, "invalid_request_error", "invalid_request_error");
}

// O `id` do modelo na API OpenAI é o nome do arquivo .gguf — é o que
// o luna resolve, e é o que o cliente vê no /v1/models.
static std::string model_id_of_path(const std::string& path) {
    size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

// mtime do arquivo em segundos desde a época Unix (o `created` do
// /v1/models). Os relógios de arquivo e de sistema podem ter épocas
// diferentes (no MSVC o file_clock nasce em 1601): alinha pelos
// "agora" dos dois relógios, que é o truque padrão pré-clock_cast.
static long long file_mtime_epoch(const std::string& path) {
    std::error_code ec;
    auto ft = std::filesystem::last_write_time(path, ec);
    if (ec) return 0;
    auto sys = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
        ft - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
    long long s = (long long)std::chrono::duration_cast<std::chrono::seconds>(sys.time_since_epoch()).count();
    return s > 0 ? s : 0;
}

static std::string new_chatcmpl_id() {
    static std::atomic<unsigned long long> counter{0};
    unsigned long long n = counter.fetch_add(1);
    unsigned long long t = (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count();
    char buf[48];
    std::snprintf(buf, sizeof(buf), "chatcmpl-%llx%llx", t, n);
    return buf;
}

// Garante o modelo pedido para um endpoint OpenAI. `query` vazio = usa
// o carregado (e falha com 503 se não há nenhum). Outro modelo =
// resolve + valida + carrega, igual ao /api/model (e limpa a conversa
// da sessão web, como ele). Se o pedido já é o carregado, não recarrega
// nem limpa nada. NÃO segura o g_mutex ao voltar: quem chama tranca
// para gerar/embutir.
static bool ensure_openai_model(const std::string& query, std::string& err, int& status) {
    if (query.empty()) {
        if (!g_state.backend) {
            err = "nenhum modelo carregado no servidor (use /api/model ou suba o serve com -m)";
            status = 503;
            return false;
        }
        return true;
    }
    ModelSwitch sw = resolve_model_for_switch(query);
    if (!sw.ok) {
        err = sw.error;
        status = sw.status == 422 ? 400 : sw.status;  // 404 nao encontrado/ambiguo, 422 invalido -> 400
        return false;
    }
    if (sw.path == g_state.model_path) return true;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (sw.path == g_state.model_path) return true;  // outra thread trocou antes
    if (!load_model_into_server(sw.path)) {
        err = "falha ao carregar o modelo '" + model_id_of_path(sw.path) + "' (o modelo anterior foi descarregado)";
        status = 503;
        return false;
    }
    return true;
}

// Mesma condição de parada do chat_reply (engine.cpp): token de parada
// do modelo ou um dos marcadores de fim de turno.
static bool is_stop_token(const Tokenizer& tok, int32_t id) {
    if (id == tok.eos_id() || id == tok.id_of("<|im_end|>")) return true;
    const std::string& ts = tok.token_str(id);
    return ts == "<|endoftext|>" || ts == "<|im_end|>" || ts == "<|eot_id|>" ||
           ts == "<|startoftext|>" || ts == "<start_of_turn>" || ts == "<end_of_turn>";
}

// tokens_seen depois do chat_reply: [prompt][gerados][stop?][\n?].
// O token de parada vai para tokens_seen mas não conta como gerado, e
// depois de <|im_end|> o motor anexa encode("\n"). Sem descontar os
// dois, o prompt_tokens sairia 1-2 tokens maior que o real. Só é usado
// quando nenhum token foi gerado (sem callback, sem como medir por
// dentro); com >= 1 token o valor exato vem do callback.
static int prompt_tokens_after_reply(const ChatState& S, int generated) {
    const Tokenizer& tok = S.backend->tokenizer();
    int total = (int)S.tokens_seen.size();
    int end = total;
    int n_nl = (int)tok.encode("\n").size();  // 1 em geral
    if (end > n_nl && S.tokens_seen[(size_t)end - 1 - (size_t)n_nl] == tok.id_of("<|im_end|>"))
        end -= 1 + n_nl;  // [im_end][\n...]
    else if (end > 0 && is_stop_token(tok, S.tokens_seen[(size_t)end - 1]))
        end -= 1;  // [stop] sem "\n" depois
    int p = end - generated;
    return p > 0 ? p : 0;
}

static void handle_v1_models(sock_t fd) {
    auto models = discover_models(g_models_dir);
    std::string body = "{\"object\":\"list\",\"data\":[";
    bool first = true;
    for (auto& m : models) {
        if (!is_runnable_model(m)) continue;  // mmproj e arquivo quebrado ficam de fora
        if (!first) body += ",";
        first = false;
        body += "{\"id\":\"" + json_escape(m.filename) + "\",\"object\":\"model\",\"created\":" +
                std::to_string(file_mtime_epoch(m.path)) + ",\"owned_by\":\"luna-lite\"}";
    }
    body += "]}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

static void handle_v1_chat_completions(const HttpRequest& req, sock_t fd) {
    std::string model;
    json::get_string(req.body, "model", model);
    std::vector<std::pair<std::string, std::string>> msgs;
    if (!json::get_messages(req.body, msgs)) {
        send_openai_error(fd, 400, "Bad Request", "campo 'messages' obrigatorio (array de {role, content})",
                          "invalid_request_error", "invalid_request_error");
        return;
    }
    // A última mensagem de usuário com conteúdo é a que o modelo responde.
    int last_user = -1;
    for (int i = (int)msgs.size() - 1; i >= 0; --i)
        if (msgs[(size_t)i].first == "user" && !msgs[(size_t)i].second.empty()) { last_user = i; break; }
    if (msgs.empty() || last_user < 0) {
        send_openai_error(fd, 400, "Bad Request", "campo 'messages' vazio ou sem mensagem de usuario com conteudo",
                          "invalid_request_error", "invalid_request_error");
        return;
    }
    // Mesmos tetos do /api/generate (0-2, 1-4096); campos desconhecidos
    // são ignorados. Usa json::get_* (find_key): um "temperature" dentro
    // do texto de uma mensagem não pode virar parâmetro.
    double max_tokens = 200, temp = 0.7;
    bool stream = false;
    json::get_number(req.body, "max_tokens", max_tokens);
    json::get_number(req.body, "temperature", temp);
    json::get_bool(req.body, "stream", stream);
    if (!(max_tokens >= 1)) max_tokens = 200;
    if (max_tokens > 4096) max_tokens = 4096;
    if (!(temp >= 0.f) || temp > 2.f) temp = 0.7;

    // JSON (2.0.0, frente 3): response_format {"type":"json_object"}
    // pede só um objeto JSON válido; {"type":"text"} é o comportamento
    // atual; ausente, vale o padrão do servidor (--json no serve).
    // Type desconhecido é erro 400, não ignorado em silêncio: o
    // cliente pediu algo que o servidor não faz.
    std::string response_format_type;
    std::string fmt_err;
    if (!parse_response_format(req.body, response_format_type, fmt_err)) {
        send_openai_error(fd, 400, "Bad Request", fmt_err, "invalid_request_error", "invalid_request_error");
        return;
    }
    const bool format_given = !response_format_type.empty();
    const bool format_json = response_format_type == "json_object";

    std::string err;
    int status = 0;
    if (!ensure_openai_model(model, err, status)) {
        send_openai_error_for_status(fd, status, err);
        return;
    }

    // Monta o contexto stateless a partir do `messages` enviado.
    std::string system_text;
    for (auto& m : msgs)
        if ((m.first == "system" || m.first == "developer") && !m.second.empty()) {
            if (!system_text.empty()) system_text += "\n";
            system_text += m.second;
        }
    std::string prompt = msgs[(size_t)last_user].second;
    std::vector<Turn> synth;
    for (int i = 0; i < last_user;) {
        if (msgs[(size_t)i].first == "user") {
            std::string u = msgs[(size_t)i].second;
            std::string a;
            if (i + 1 < last_user && msgs[(size_t)i + 1].first == "assistant") { a = msgs[(size_t)i + 1].second; i += 2; }
            else ++i;
            synth.push_back(Turn{u, a});
        } else ++i;
    }
    if (!system_text.empty()) {
        std::string prefix = "[Sistema]\n" + system_text + "\n\n";
        if (!synth.empty()) synth[0].user = prefix + synth[0].user;
        else prompt = prefix + prompt;
    }

    const std::string req_id = new_chatcmpl_id();
    const long long created = (long long)std::time(nullptr);

    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_state.backend) {
        send_openai_error(fd, 503, "Service Unavailable", "nenhum modelo carregado no servidor",
                          "service_unavailable", "model_not_loaded");
        return;
    }
    const std::string model_id = model_id_of_path(g_state.model_path);

    // Salva o estado da sessão web e instala o contexto sintético.
    // session="" + brain=nullptr: o chat_reply não grava nada na sessão
    // em disco nem no cérebro (sem episódio, sem recall) — a requisição
    // OpenAI não toca na conversa do servidor.
    std::vector<Turn> saved_history = g_state.history;
    std::string saved_session = g_state.session;
    Brain* saved_brain = g_state.brain;
    size_t saved_active_from = g_state.active_from;
    int saved_sys_tokens = g_state.sys_tokens;
    int saved_max_tokens = g_state.max_tokens;
    SamplingParams saved_sampling = g_state.sampling;
    std::vector<Recall> saved_recalls = g_state.last_recalls;
    bool saved_json_mode = g_state.json_mode;

    g_state.history = synth;
    g_state.session.clear();
    g_state.brain = nullptr;
    g_state.initialized = false;
    g_state.sampling.temperature = (float)temp;
    g_state.sampling.repeat_penalty = 1.25f;
    g_state.max_tokens = (int)max_tokens;
    // JSON desta requisição (sem response_format, vale o padrão do
    // servidor); o restore abaixo devolve o padrão.
    if (format_given) g_state.json_mode = format_json;

    auto restore = [&]() {
        g_state.history = saved_history;
        g_state.session = saved_session;
        g_state.brain = saved_brain;
        g_state.active_from = saved_active_from;
        g_state.sys_tokens = saved_sys_tokens;
        g_state.max_tokens = saved_max_tokens;
        g_state.sampling = saved_sampling;
        g_state.last_recalls = saved_recalls;
        g_state.json_mode = saved_json_mode;
        // O contexto em cache era o sintético: a próxima requisição web
        // reprocessa a janela da sessão de verdade (o KV do backend não
        // é mais o dela).
        g_state.initialized = false;
        g_state.cached_pos = 0;
        g_state.tokens_seen.clear();
    };

    int generated = 0;
    int prompt_tokens = -1;  // medido no primeiro token (cached_pos - n)
    bool conn_alive = true;

    if (stream) {
        send_chunked_headers(fd, "text/event-stream; charset=utf-8");
        std::string first = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(model_id) +
            "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        conn_alive = send_chunk(fd, first);
    }

    std::string text = chat_reply(g_state, prompt, /*stream_stdout=*/false, /*live_stats=*/false,
        [&](const std::string& piece, int n_so_far, double /*dt_ms*/) {
            // No primeiro token, cached_pos é prompt + 1 (o token acabou
            // de entrar no KV): o tamanho exato do prompt, sem estimar.
            if (prompt_tokens < 0) prompt_tokens = (int)g_state.cached_pos - n_so_far;
            generated = n_so_far;
            if (!stream || !conn_alive || piece.empty()) return;
            std::string ev = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(piece) +
                "\"},\"finish_reason\":null}]}\n\n";
            conn_alive = send_chunk(fd, ev);
        });
    if (prompt_tokens < 0) prompt_tokens = prompt_tokens_after_reply(g_state, generated);
    if (prompt_tokens < 0) prompt_tokens = 0;

    // JSON (2.0.0, frente 3): o modo efetivo desta requisição (o
    // response_format vence o padrão do servidor) e se o objeto
    // fechou válido. Sem JSON válido, finish_reason é "length" quando
    // os tokens acabaram e "stop" quando o modelo parou sozinho antes
    // de fechar o objeto; nos dois casos um "warning" claro diz que o
    // conteúdo NÃO é JSON válido — o texto parcial fica em content
    // para depuração, marcado, nunca como se fosse JSON válido.
    const bool json_ok = g_state.json_ok;
    const bool want_json = format_given ? format_json : saved_json_mode;
    std::string finish_reason = "stop";
    std::string warning;
    if (want_json && !json_ok) {
        if (generated >= (int)max_tokens) finish_reason = "length";
        warning = "a resposta nao formou um JSON valido dentro do limite de tokens (max_tokens=" +
            std::to_string((int)max_tokens) + "); o conteudo e parcial e nao e JSON valido -- " +
            "aumente max_tokens ou reformule o pedido para pedir so JSON";
    }

    restore();  // restaura a sessão web (o lock ainda está segurado)

    if (stream) {
        if (conn_alive) {
            std::string last = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]" +
                (warning.empty() ? "" : ",\"warning\":\"" + json_escape(warning) + "\"") + "}\n\n";
            send_chunk(fd, last);
            send_chunk(fd, "data: [DONE]\n\n");
        }
        send_chunked_end(fd);
        return;
    }
    std::string body = "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" +
        std::to_string(created) + ",\"model\":\"" + json_escape(model_id) +
        "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(text) +
        "\"},\"finish_reason\":\"" + finish_reason + "\"}]" +
        (warning.empty() ? "" : ",\"warning\":\"" + json_escape(warning) + "\"") +
        ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(generated) +
        ",\"total_tokens\":" + std::to_string(prompt_tokens + generated) + "}}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

// Vetor em JSON: "%.9g" (9 dígitos significativos) para não perder
// precisão do float — com "%.6g" o cosseno entre dois embeddings
// iguais saía 0.999999 em vez de 1.
static std::string embedding_json(const Embedding& e) {
    std::string s = "[";
    for (int j = 0; j < e.dim; ++j) {
        if (j) s += ",";
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.9g", (double)e.vec[(size_t)j]);
        s += buf;
    }
    s += "]";
    return s;
}

// Embute cada texto (pooling last, no máximo 128 tokens por texto,
// como o `luna embed` do CLI) com o modelo carregado. Quem chama
// segura o g_mutex. Depois de embutir, o contexto da conversa em
// cache está inválido (embed_tokens dá reset() no backend): o próximo
// turno reprocessa a janela inteira — é o custo de embutir no servidor
// (ver MELHORIAS.md §22.2, que explica o mesmo efeito no recall).
static bool embed_inputs_locked(const std::vector<std::string>& inputs,
                                std::vector<Embedding>& out,
                                int& prompt_tokens, std::string& err) {
    if (!g_state.backend) { err = "nenhum modelo carregado no servidor"; return false; }
    for (auto& text : inputs)
        if (text.empty()) { err = "input vazio (sem texto para embutir)"; return false; }
    const Tokenizer& tok = g_state.backend->tokenizer();
    out.clear();
    prompt_tokens = 0;
    for (auto& text : inputs) {
        auto ids = tok.encode(text);
        prompt_tokens += (int)std::min(ids.size(), (size_t)128);  // embed_text corta em 128
        Embedding e;
        if (!embed_text(*g_state.backend, text, 128, "last", e, &err)) return false;
        out.push_back(e);
    }
    g_state.initialized = false;
    g_state.cached_pos = 0;
    g_state.tokens_seen.clear();
    return true;
}

static void handle_v1_embeddings(const HttpRequest& req, sock_t fd) {
    std::string model;
    json::get_string(req.body, "model", model);
    std::vector<std::string> inputs;
    if (!json::get_string_array(req.body, "input", inputs) || inputs.empty()) {
        send_openai_error(fd, 400, "Bad Request", "campo 'input' obrigatorio (string ou array de strings)",
                          "invalid_request_error", "invalid_request_error");
        return;
    }
    for (auto& t : inputs) {
        if (t.empty()) {
            send_openai_error(fd, 400, "Bad Request", "input vazio (sem texto para embutir)",
                              "invalid_request_error", "invalid_request_error");
            return;
        }
    }
    std::string err;
    int status = 0;
    if (!ensure_openai_model(model, err, status)) {
        send_openai_error_for_status(fd, status, err);
        return;
    }

    std::vector<Embedding> embs;
    int prompt_tokens = 0;
    std::string model_id;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!g_state.backend) {
            send_openai_error(fd, 503, "Service Unavailable", "nenhum modelo carregado no servidor",
                              "service_unavailable", "model_not_loaded");
            return;
        }
        model_id = model_id_of_path(g_state.model_path);
        if (!embed_inputs_locked(inputs, embs, prompt_tokens, err)) {
            send_openai_error(fd, 500, "Internal Server Error", err, "server_error", "embedding_failed");
            return;
        }
    }
    std::string body = "{\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < embs.size(); ++i) {
        if (i) body += ",";
        body += "{\"object\":\"embedding\",\"index\":" + std::to_string(i) +
                ",\"embedding\":" + embedding_json(embs[i]) + "}";
    }
    body += "],\"model\":\"" + json_escape(model_id) + "\",\"usage\":{\"prompt_tokens\":" +
            std::to_string(prompt_tokens) + ",\"total_tokens\":" + std::to_string(prompt_tokens) + "}}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

// POST /api/embed {"text":"...","model":"...?"} — o `luna embed` via
// HTTP, no formato simples do luna (em vez do formato OpenAI).
static void handle_api_embed(const HttpRequest& req, sock_t fd) {
    std::string text, model;
    if (!json::get_string(req.body, "text", text) || text.empty()) {
        send_response(fd, 400, "Bad Request", "application/json", "{\"ok\":false,\"error\":\"campo 'text' obrigatorio\"}");
        return;
    }
    json::get_string(req.body, "model", model);
    std::string err;
    int status = 0;
    if (!ensure_openai_model(model, err, status)) {
        send_response(fd, status, status == 404 ? "Not Found" : status == 503 ? "Service Unavailable" : "Bad Request",
                      "application/json", "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}");
        return;
    }
    std::vector<Embedding> embs;
    int prompt_tokens = 0;
    std::string model_id;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!g_state.backend) {
            send_response(fd, 503, "Service Unavailable", "application/json", "{\"ok\":false,\"error\":\"nenhum modelo carregado\"}");
            return;
        }
        model_id = model_id_of_path(g_state.model_path);
        std::vector<std::string> inputs{text};
        if (!embed_inputs_locked(inputs, embs, prompt_tokens, err)) {
            send_response(fd, 500, "Internal Server Error", "application/json", "{\"ok\":false,\"error\":\"" + json_escape(err) + "\"}");
            return;
        }
    }
    std::string body = "{\"ok\":true,\"dim\":" + std::to_string(embs[0].dim) + ",\"model\":\"" + json_escape(model_id) +
                       "\",\"embedding\":" + embedding_json(embs[0]) + "}";
    send_response(fd, 200, "OK", "application/json; charset=utf-8", body);
}

static void handle_connection(sock_t fd) {
    HttpRequest req;
    if (read_request(fd, req)) {
        std::string path = req.path, query;
        size_t qm = path.find('?');
        if (qm != std::string::npos) { query = path.substr(qm + 1); path = path.substr(0, qm); }

        if (req.method == "OPTIONS") {
            send_response(fd, 204, "No Content", "text/plain", "");
        } else if (!token_ok(req)) {
            // 401 em TODA rota (página, /api/*, /v1/*) sem o Bearer
            // certo — o corpo é fixo e nunca contém o token.
            send_response(fd, 401, "Unauthorized", "application/json",
                          "{\"error\":\"token invalido ou ausente\"}", "WWW-Authenticate: Bearer\r\n");
        } else if (req.method == "GET" && path == "/") {
            send_response(fd, 200, "OK", "text/html; charset=utf-8", render_page());
        } else if (req.method == "GET" && path == "/v1/models") {
            handle_v1_models(fd);
        } else if (req.method == "POST" && path == "/v1/chat/completions") {
            handle_v1_chat_completions(req, fd);
        } else if (req.method == "POST" && path == "/v1/embeddings") {
            handle_v1_embeddings(req, fd);
        } else if (req.method == "POST" && path == "/api/embed") {
            handle_api_embed(req, fd);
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
        } else if (req.method == "POST" && path == "/api/model") {
            handle_model(req, fd);
        } else if (req.method == "POST" && path == "/api/reset") {
            handle_reset(fd);
        } else if (req.method == "POST" && path == "/api/session") {
            handle_session(req, fd);
        } else if (req.method == "POST" && path == "/api/save") {
            handle_save(req, fd);
        } else {
            send_response(fd, 404, "Not Found", "application/json", "{\"error\":\"rota nao encontrada\"}");
        }
    }
    LUNA_CLOSESOCK(fd);
}

int run_http_server(int port, const std::string& initial_model, const std::string& models_dir,
                     const std::string& brain_dir, const std::string& session,
                     int ctx, bool use_brain, bool json_mode, const std::string& auth_token) {
    g_models_dir = models_dir;
    // Token de autenticação (2.0.0, frente 4): vazio = sem auth.
    // O valor nunca é impresso — nem aqui, nem em nenhum log.
    g_auth_token = auth_token;
    g_state.brain_dir = brain_dir;
    g_state.ctx_budget = ctx;
    // Modo JSON padrão do servidor (2.0.0, frente 3): --json no serve.
    // Cada requisição pode desligar (/api/generate "json":false,
    // response_format {"type":"text"}); os handlers salvam e restauram
    // este valor por requisição.
    g_state.json_mode = json_mode;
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
    if (json_mode)
        std::fprintf(stderr, "  modo JSON padrao ligado (--json): /api/generate e /v1/chat/completions respondem so com JSON valido, salvo pedido contrario na requisicao.\n\n");
    if (!auth_token.empty())
        std::fprintf(stderr,
            "  autenticacao por token ligada: toda requisicao precisa de 'Authorization: Bearer <token>'.\n"
            "  sem HTTPS, o token viaja em texto puro na rede local -- so use em rede confiavel.\n\n");
    else
        std::fprintf(stderr,
            "  [aviso] servidor sem autenticacao: qualquer pessoa na mesma rede pode usar.\n"
            "  proteja com --token <valor> ou LUNA_TOKEN=<valor>.\n\n");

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
