#pragma once
#include "luna/cerebro_memoria.h"
#include "luna/cerebro_emocao.h"
#include "luna/cerebro_gate.h"
#include <string>

namespace luna::cerebro {

// Adaptador do cérebro (1.9.0-beta): única fronteira entre engine/main
// e as peças (Memoria, Emocao, gate/vocabulário).
struct Integracao {
    Memoria memoria;
    Emocao emocao;
    VocabularioReconstruido vocabulario;
    std::string dir;
    bool vocab_ok = false;
    std::string ultimo_gate;
    std::string emocao_injetada;
};

// --cerebro-dir > $LUNA_CEREBRO_DIR > ~/.luna/cerebro
std::string dir_padrao(const std::string& opt_dir);
bool abrir(Integracao& ig, const std::string& dir, bool verbose);
// Bloco estável pro prompt de sistema (identidade + fatos, teto 600).
std::string sinal_sistema(const Integracao& ig);
// Bloco efêmero do turno (recall relevante + emoção); "" se nada.
// Preenche contexto_conhecido (âncora do gate).
std::string sinal_turno(Integracao& ig, const std::string& fala,
                        std::string& contexto_conhecido);
// Pós-turno: gate + aprendizado. Devolve nota honesta ("" se aceita).
std::string pos_turno(Integracao& ig, const std::string& fala,
                      const std::string& resposta,
                      const std::string& contexto_conhecido,
                      const std::string& origem,
                      std::string& resposta_honesta,
                      bool& fatos_mudaram);
std::string relatorio(const Integracao& ig);
std::string palavras(const Integracao& ig);

} // namespace luna::cerebro
