#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace luna::cerebro {

// Ramificações de contexto do cérebro (galhos): cada conversa/tema é um
// galho persistente, retomável entre execuções. Um galho guarda o resumo
// do que já saiu da janela + os últimos turnos inteiros (usuário/resposta
// honesta), para a conversa continuar com o contexto do que já foi dito
// e do que está sendo dito — sem misturar com os outros galhos.
//
// O que é do CÉREBRO (identidade, fatos, emoção, opinião, palavras) é
// compartilhado entre galhos; o que é do GALHO é o contexto da conversa:
// histórico, resumo e as lembranças episódicas injetadas no turno (os
// episódios são marcados com a origem "chat:galho:<id>").
//
// Persistência: ramificacoes.tsv no diretório do cérebro, cabeçalho de
// versão, escrita atômica (temporário + rename). Teto de turnos por galho:
// os mais antigos viram resumo extrativo curto, nunca crescem sem limite.
struct Galho {
    std::string id;      // slug estável (ex.: "principal", "jogo-python")
    std::string nome;    // nome/tema como o usuário escreveu
    std::string resumo;  // resumo herdado (modelo ou extrativo)
    long long criada = 0;
    long long atualizada = 0;
    std::vector<std::pair<std::string, std::string>> turnos;  // (usuário, resposta)
};

class Ramificacoes {
public:
    // Abre (criando se preciso) o diretório e carrega os galhos salvos.
    // Arquivo ausente = nenhum galho ainda (não é erro). Devolve false só
    // se o diretório não puder ser criado.
    bool abrir(const std::string& dir);

    std::vector<Galho> lista() const { return galhos_; }
    std::string ativo_id() const { return ativo_; }
    const Galho* obter(const std::string& id_ou_nome) const;

    // Cria o galho se não existir; se existir (mesmo nome, ignorando
    // acentos/caixa), devolve o guardado para retomar. `novo` diz qual foi.
    Galho criar_ou_retomar(const std::string& nome, bool& novo);

    // Grava o galho (substituindo pelo id) e, se pedido, marca como ativo.
    // Aplica o teto de turnos/resumo antes de gravar. Escrita atômica.
    bool salvar_galho(Galho galho, bool tornar_ativo);

    bool definir_ativo(const std::string& id);

    std::string relatorio(const std::string& ativo_id) const;
    std::size_t total() const { return galhos_.size(); }

    // Slug estável a partir do nome ("Jogo em Python!" -> "jogo-em-python").
    static std::string slug(const std::string& nome);

private:
    bool gravar() const;
    std::string dir_;
    std::vector<Galho> galhos_;
    std::string ativo_;
};

} // namespace luna::cerebro
