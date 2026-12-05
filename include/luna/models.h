#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace luna {

struct ModelEntry {
    std::string path;      // caminho completo
    std::string filename;  // só o nome do arquivo (sem diretório)
    uint64_t    size_mb = 0;
    std::string arch;      // lido do header GGUF (leitura rápida, só metadata)
    bool        load_ok = true;  // false = arquivo .gguf inválido/corrompido
};

// Varre um diretório (não recursivo) atrás de arquivos .gguf e lê a
// arquitetura de cada um (leitura rápida: GgufFile::load usa mmap, então
// isso não lê o arquivo inteiro pra disco, só os metadados do início).
std::vector<ModelEntry> discover_models(const std::string& dir);

// Tenta resolver uma "query" do usuário pra um caminho de arquivo real:
//   1. Se já for um caminho existente, devolve ele direto.
//   2. Senão, procura em `search_dirs` por um .gguf cujo nome contenha a
//      query (comparação sem diferenciar maiúsculas/minúsculas).
// Se achar exatamente 1, devolve o caminho em `out_path` e retorna true.
// Se achar 0 ou mais de 1, retorna false e preenche `candidates` com o
// que encontrou (vazio = achou nada; >1 = ambíguo, mostra as opções).
bool resolve_model_path(const std::string& query,
                         const std::vector<std::string>& search_dirs,
                         std::string& out_path,
                         std::vector<ModelEntry>& candidates);

// ---- busca de modelos (scan) ----
// Pastas onde o luna procura .gguf por padrão, na ordem:
//   $LUNA_MODELS_DIR (se definida), ./models, ./Modelos, pasta atual,
//   ~/models, ~/Modelos, ~/.luna/models, ~/Download,
//   ~/storage/downloads (Termux), ~/storage/shared/Modelos (Termux),
//   /sdcard/Download, /storage/emulated/0/Download e
//   /storage/emulated/0/Modelos (pasta "Modelos" do Android).
// Pastas que não existem são ignoradas na busca (mas aparecem na
// mensagem de "onde colocar os modelos" do CLI).
std::vector<std::string> default_model_dirs();

// Varre `roots` recursivamente (até `max_depth` níveis abaixo de cada
// raiz; 0 = só a raiz) atrás de .gguf, sem seguir links simbólicos e
// sem entrar em pastas que claramente não guardam modelos (.git,
// node_modules, .cache, Android, DCIM, Pictures, Music...). No máximo
// 1000 arquivos: passado disso, para de varrer e devolve o que achou.
// Arquivos .gguf inválidos/corrompidos entram na lista com load_ok=false
// e arch="?" — aparecem marcados, nunca derrubam a busca.
std::vector<ModelEntry> scan_models(const std::vector<std::string>& roots,
                                    int max_depth = 3);

// Igual a scan_models(default_model_dirs()).
std::vector<ModelEntry> scan_models_default();

// Escolhe um modelo da lista a partir do que o usuário digitou:
//   - número ("1", "2"...) = posição na lista (1 = primeiro);
//   - senão, nome parcial (sem diferenciar maiúsculas/minúsculas):
//     exatamente 1 bateu -> devolve o caminho; mais de 1 -> preenche
//     `candidates` e retorna false; nenhum -> retorna false.
// Retorna true quando resolveu para um único modelo.
bool select_model_by_input(const std::vector<ModelEntry>& models,
                           const std::string& input,
                           std::string& out_path,
                           std::vector<ModelEntry>& candidates);

}
