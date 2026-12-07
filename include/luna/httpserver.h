#pragma once
#include <string>

namespace luna {

// Sobe um servidor HTTP minimalista (sockets puros, sem dependência
// externa) servindo uma página de chat em HTML/JS puro e uma API JSON.
// Bloqueia até Ctrl+C. models_dir é usado pra listar modelos disponíveis
// na página (botão de trocar de modelo) e pro endpoint /api/models.
// initial_model é o caminho do modelo já carregado ao subir o servidor.
// json_mode (2.0.0, frente 3): modo JSON padrão do servidor —
// /api/generate e /v1/chat/completions passam a responder só com um
// objeto JSON válido quando a requisição não diz o contrário
// ("json":false no /api/generate, response_format {"type":"text"} no
// /v1/chat/completions). O padrão é desligado.
// auth_token (2.0.0, frente 4): quando não vazio, TODA requisição
// (página, /api/*, /v1/*) precisa de 'Authorization: Bearer <token>'
// — sem ele ou com o errado, 401 com corpo JSON fixo. OPTIONS não
// exige token. Vazio = sem autenticação, como antes. O token nunca é
// impresso em log.
int run_http_server(int port, const std::string& initial_model,
                     const std::string& models_dir,
                     const std::string& brain_dir, const std::string& session,
                     int ctx, bool use_brain, bool json_mode = false,
                     const std::string& auth_token = "");

}
