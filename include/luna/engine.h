#pragma once
#include "luna/gguf.h"
#include "luna/backend.h"
#include "luna/sampler.h"
#include <memory>
#include <string>
#include <vector>
#include <functional>

namespace luna {

// Um turno da conversa (pergunta + resposta), guardado só em memória.
struct Turn { std::string user, assistant; };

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

    // ---- conversa (só em memória; nada persiste em disco) ----
    std::vector<Turn> history;           // turnos desta execução
    size_t            active_from = 0;   // history[active_from..] está dentro da janela
    int               ctx_budget = 0;    // 0 = padrão (min(2048, limite do backend))
    bool              think = false;     // Qwen3: deixa o modelo "pensar" (lento); padrao: desligado
};

// Checagem de RAM + carrega o modelo + lê a identidade dele.
bool load_model_smart(ChatState& S, const std::string& path, bool verbose);

ModelIdentity make_identity(GgufFile& g, const IArchBackend& b, const std::string& path);
std::string   identity_report(const ChatState& S);   // texto multi-linha p/ exibir

// Janela de contexto efetiva, em tokens (nunca passa do KV cache do backend).
int context_budget(const ChatState& S);

// Prepara a janela: system prompt (com a identidade do modelo) + os turnos
// mais recentes da conversa que cabem.
void chat_init(ChatState& S, bool verbose);

// Callback chamado a cada token (texto + latência real daquele token).
using TokenCallback = std::function<void(const std::string& piece, int n_so_far, double dt_ms)>;

// Gera a resposta do turno a partir da pergunta e do histórico da conversa
// (só em memória; nada é gravado em disco). Se a janela encheu, compacta
// (turnos antigos saem da janela). Depois: grava o turno no histórico.
std::string chat_reply(ChatState& S, const std::string& user_msg,
                        bool stream_stdout, bool live_stats,
                        const TokenCallback& on_token = nullptr);

// Esquece a conversa atual (janela + histórico em memória).
void reset_conversation(ChatState& S);

bool save_text_to_file(const std::string& path, const std::string& text);

}
