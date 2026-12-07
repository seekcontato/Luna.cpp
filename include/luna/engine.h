#pragma once
#include "luna/gguf.h"
#include "luna/backend.h"
#include "luna/sampler.h"
#include "luna/brain.h"
#include <memory>
#include <string>
#include <vector>
#include <functional>

namespace luna {

// Quem o modelo é, lido do próprio arquivo GGUF (nada digitado à mão).
struct ModelIdentity {
    std::string name;       // general.name, ou o nome do arquivo
    std::string file;
    std::string arch;
    std::string quant;      // tipo de quantização dominante
    std::string size_label; // general.size_label do GGUF (ex: "0.6B"), se existir
    double      params = 0; // nº de parâmetros (soma dos tensores)
    int         ctx_train = 0;   // contexto de treino declarado no GGUF (0 = não declarado)
    int         ctx_max = 0;     // limite do backend (tamanho do KV cache alocado)
    int         vocab = 0;
};

struct ChatState {
    GgufFile gguf;
    std::unique_ptr<IArchBackend> backend;
    SamplingParams sampling;
    int max_tokens = 200;

    std::vector<int32_t> tokens_seen; // tokens atualmente dentro da janela do modelo
    int cached_pos = 0;
    bool initialized = false;
    int sys_tokens = 0;

    std::string   model_path;
    ModelIdentity identity;

    // ---- cérebro e sessões ----
    Brain*            brain = nullptr;   // nullptr = sem memória de longo prazo
    std::string       brain_dir;
    std::string       session;           // vazio = não persiste a conversa
    std::vector<Turn> history;           // TODA a conversa da sessão
    size_t            active_from = 0;   // history[active_from..] está dentro da janela
    int               ctx_budget = 0;    // 0 = padrão (min(2048, limite do backend))
    bool              think = false;     // Qwen3: deixa o modelo "pensar" (lento); padrao: desligado
    int               recall_k = 3;
    float             recall_min_score = 0.6f;
    // ---- saída estruturada (JSON) — 2.0.0, frente 3 ----
    // json_mode: a geração para no primeiro objeto JSON completo e
    // devolve SÓ ele (o texto antes do primeiro '{' é descartado).
    // json_ok: só tem sentido quando json_mode está ligado — o
    // chat_reply o escreve a cada turno: true quando o objeto fechou
    // e passou no validador, false quando a geração acabou (max_tokens
    // ou parada do modelo) sem um JSON válido. Nesse caso o retorno do
    // chat_reply é o texto parcial, para depuração — nunca um JSON
    // quebrado apresentado como válido.
    bool              json_mode = false;
    bool              json_ok = false;
    // ---- recall semântico no chat (2.0.0) ----
    // Modo de recall do chat. Padrão: híbrido (0.5 BM25 + 0.5 cosseno);
    // sem embeddings no cérebro, cai para o léxico. A flag --recall (ou
    // LUNA_RECALL_MODO) muda isto — ver effective_recall_mode em engine.cpp.
    SearchMode        recall_mode = SearchMode::Hybrid;
    // true quando --recall foi passado: a flag vence LUNA_RECALL_MODO.
    bool              recall_mode_explicit = false;
    // Lembranças injetadas no último turno (para mostrar no terminal e
    // no /api/generate do serve). Vazio = nenhuma foi injetada.
    std::vector<Recall> last_recalls;
    // Modo que produziu last_recalls (Lexical quando caiu para o léxico).
    SearchMode        last_recall_mode = SearchMode::Lexical;
};

// Converte "lexico"|"semantico"|"hibrido" para SearchMode (false = inválido).
bool recall_mode_from_string(const std::string& s, SearchMode& out);

// Checagem de RAM + carrega o modelo + lê a identidade dele.
bool load_model_smart(ChatState& S, const std::string& path, bool verbose);

ModelIdentity make_identity(GgufFile& g, const IArchBackend& b, const std::string& path);
std::string   identity_report(const ChatState& S);   // texto multi-linha p/ exibir

// Janela de contexto efetiva, em tokens (nunca passa do KV cache do backend).
int context_budget(const ChatState& S);

// Prepara a janela: system prompt (com a identidade do modelo) + os turnos
// mais recentes da sessão que cabem.
void chat_init(ChatState& S, bool verbose);

// Callback chamado a cada token (texto + latência real daquele token).
using TokenCallback = std::function<void(const std::string& piece, int n_so_far, double dt_ms)>;

// Gera a resposta do turno. Antes: busca lembranças no cérebro e injeta no
// prompt; se a janela encheu, compacta (turnos antigos saem da janela mas já
// estão no cérebro/sessão). Depois: grava o turno na sessão e no cérebro.
std::string chat_reply(ChatState& S, const std::string& user_msg,
                        bool stream_stdout, bool live_stats,
                        const TokenCallback& on_token = nullptr);

// Esquece a conversa atual (janela + sessão). O cérebro NÃO é apagado.
void reset_conversation(ChatState& S);
// Troca/abre uma sessão pelo nome, carregando o histórico salvo dela.
void set_session(ChatState& S, const std::string& name);
// Grava uma lembrança explícita no cérebro. Retorna o id (0 = não gravou).
uint64_t remember(ChatState& S, const std::string& text, float importance = 2.0f);

bool save_text_to_file(const std::string& path, const std::string& text);

}
