#pragma once
#include "luna/gguf.h"
#include <cstdint>
#include <string>
#include <vector>

namespace luna {

// -----------------------------------------------------------------------------
// Projetor de visão (mmproj) — base da versão 1.4.2.
//
// O que é um mmproj: um arquivo GGUF à parte, com
// `general.architecture = "clip"`, que guarda o ENCODER DE VISÃO
// (uma torre ViT, ex: SigLIP) + o PROJETOR (MLP) que mapeia os
// embeddings de imagem para o espaço do LLM. O modelo de linguagem
// (ex: LFM2.5-VL-1.6B) sozinho só gera texto; com o mmproj certo,
// o llama.cpp (llama-mtmd-cli) consegue também "ver" uma foto.
//
// O que este módulo FAZ (1.4.2):
//   - lê e valida o mmproj: metadados `clip.*`, tipo do projetor
//     (`clip.projector_type`), configuração da torre de visão e
//     inventário de tensores, com diagnóstico em pt-BR. As dims dos
//     tensores são lidas na ordem GGUF (reversa do PyTorch): ex,
//     v.patch_embd.weight é [patch, patch, 3, embedding_length]
//     (corrigido na 1.4.3 — antes lia na ordem PyTorch e marcava o
//     mmproj real do LFM2.5-VL-1.6B como inválido);
//   - diz qual família de LLM o projetor espera (ex: `lfm2` espera
//     um LLM `lfm2`) e se o par modelo+mmproj é compatível, inclusive
//     conferindo a dimensão de saída do projetor com o hidden do LLM;
//   - estima quantos tokens de imagem uma foto vira e quanta RAM o
//     par modelo+mmproj precisa, aproximadamente;
//   - lê só o CABEÇALHO de uma imagem (PNG/JPEG/BMP/PPM) para obter
//     largura/altura, sem decodificar pixels.
// O que este módulo NÃO FAZ (1.4.2) — e o `luna describe` diz isso
// em vez de fingir que funciona:
//   - NÃO roda o encoder de visão (ViT SigLIP2 NaFlex 400M: 27
//     camadas, hidden 1152, patch 16 — corrigido na 1.4.3; o valor
//     antigo, 12 camadas / hidden 768, era o SigLIP2-B, outro
//     encoder —, posição bicúbica por imagem, resolução variável +
//     tiling, pixel-unshuffle, MLP GELU). Não há nenhum mmproj real
//     nesta máquina para validar o mapeamento exato de tensores
//     contra o clip.cpp do llama.cpp, e um encoder errado geraria
//     embeddings errados em silêncio;
//   - NÃO decodifica pixels de foto (PNG/JPEG precisariam de um
//     decodificador de zlib/JPEG, centenas de linhas, sem dependência
//     externa — não coube com segurança nesta entrega);
//   - NÃO injeta embeddings de imagem no LLM: os backends só têm
//     `forward(token, pos)` — não existe `forward_embd()` — e os
//     modelos VL usam tokens especiais `<image>` próprios de cada
//     família. Ver MELHORIAS.md §11 para o que falta.
// -----------------------------------------------------------------------------

struct MmprojVision {
    int   block_count = 0;          // clip.vision.block_count
    int   embedding_length = 0;     // clip.vision.embedding_length
    int   feed_forward_length = 0;  // clip.vision.feed_forward_length
    int   head_count = 0;           // clip.vision.attention.head_count
    int   patch_size = 0;           // clip.vision.patch_size
    int   image_size = 0;           // clip.vision.image_size (0 = variável)
    int   projection_dim = 0;       // clip.vision.projection_dim
    int   scale_factor = 1;         // clip.vision.projector.scale_factor (pixel-unshuffle)
    int   feature_layer = -1;       // clip.vision.feature_layer (-1 = última)
    int   spatial_merge_size = 0;   // clip.vision.spatial_merge_size (0 = sem merge)
    bool  use_gelu = false;         // clip.use_gelu
    bool  use_silu = false;         // clip.use_silu
    float eps = 0.f;                // clip.vision.attention.layer_norm_epsilon
    std::vector<float> image_mean;  // clip.vision.image_mean (3 valores)
    std::vector<float> image_std;   // clip.vision.image_std (3 valores)
};

struct MmprojInfo {
    std::string path;
    std::string projector_type;  // clip.projector_type ("lfm2", "gemma3", ...)
    std::string encoder;         // rótulo do encoder esperado por esse tipo
    std::string llm_family;      // família de LLM esperada ("" = não dá pra saber)
    bool has_vision_encoder = false;
    bool has_text_encoder = false;
    bool has_llava_projector = false;
    MmprojVision vision;
    int      n_tensors = 0;
    uint64_t file_bytes = 0;

    bool valid = false;  // true = passou em todas as checagens
    std::vector<std::string> problems;  // em pt-BR; vazio quando válido
    std::vector<std::string> warnings;  // em pt-BR; não invalidam

    // Quantos tokens de imagem uma foto W x H vira (patches depois do
    // pixel-unshuffle). -1 quando não dá pra calcular (patch_size <= 0).
    int image_tokens(int w, int h) const;
    // Mesmo cálculo para a image_size declarada no arquivo (0 = variável:
    // usa 256, o tamanho do encoder do LFM2.5-VL-450M, como referência).
    int image_tokens_default() const;
    // Estimativa de RAM do mmproj sozinho (arquivo + ativações da torre).
    uint64_t ram_mb_estimate() const;
};

// Carrega e valida um mmproj a partir do caminho. Devolve false (e
// `err` em pt-BR) quando o arquivo nem é um GGUF válido ou nem é um
// mmproj (arch != "clip"). Quando o arquivo É um mmproj mas tem
// problemas, devolve true e os problemas estão em `out.problems`
// (com `out.valid == false`).
bool load_mmproj(const std::string& path, MmprojInfo& out, std::string& err);
// Mesma validação, com o GGUF já carregado.
bool load_mmproj(GgufFile& g, const std::string& path, MmprojInfo& out, std::string& err);

// true quando o GGUF carregado é um mmproj (arch "clip").
bool is_mmproj_file(const GgufFile& g);

// Compatibilidade do par modelo+mmproj, em pt-BR. `llm_hidden` é o
// hidden do LLM (0 = não conferido). Vazio quando o par é compatível;
// senão, o motivo (ou os motivos) da incompatibilidade.
std::string mmproj_compat(const MmprojInfo& m, const std::string& llm_arch, int llm_hidden);

// Relatório completo em pt-BR (para `luna mmproj <arquivo>`).
std::string mmproj_report(const MmprojInfo& m);

// Lê só o cabeçalho de uma imagem para obter largura/altura.
// Formatos: PNG, JPEG, BMP e PPM (P6). NÃO decodifica pixels.
// Devolve false (e `err` em pt-BR) quando o arquivo não existe, não
// é um desses formatos ou o cabeçalho está corrompido. `fmt` recebe
// "PNG", "JPEG", "BMP" ou "PPM".
bool read_image_size(const std::string& path, int& w, int& h, std::string& fmt, std::string& err);

}
