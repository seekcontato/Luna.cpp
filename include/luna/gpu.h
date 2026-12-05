#pragma once
#include "luna/gguf.h"
#include <string>

namespace luna {

// ---------------------------------------------------------------------------
// GPU (Vulkan compute) — luna-lite 1.6.0.
//
// Ideia: o matmul é o gargalo da inferência. Na CPU ele já tem caminho
// rápido (dotprod/AVX2, ver fastmm.cpp); na GPU o mesmo matmul roda num
// compute shader Vulkan (shaders/gemm.comp), com os pesos quantizados
// (Q4_K) ou F32, sem dequantizar a matriz inteira na CPU a cada token.
//
// Regras de segurança (não negociáveis):
// - A GPU é OPCIONAL. Sem Vulkan no build, sem driver, sem dispositivo,
//   ou com qualquer erro, tudo cai para a CPU em silêncio e o luna
//   continua funcionando exatamente como antes. Nada aqui pode quebrar
//   o uso atual.
// - LUNA_GPU=0 desliga a GPU; LUNA_GPU=1 exige a GPU (avisa uma vez em
//   stderr se ela não existir, mas ainda cai para a CPU — nunca trava
//   a geração); sem a variável (ou qualquer outro valor) é "auto".
// - O build sem Vulkan (padrão) continua compilando em qualquer lugar,
//   sem headers de Vulkan: o loader (libvulkan.so) é aberto com dlopen
//   em tempo de execução, nunca linkado. Ver CMakeLists.txt (LUNA_VULKAN).
// ---------------------------------------------------------------------------

// O que o `luna gpu` mostra.
struct GpuDeviceInfo {
    bool built_with_vulkan = false;  // este binário foi compilado com -DLUNA_VULKAN=ON?
    bool loader_found = false;       // achou libvulkan.so (dlopen)?
    bool available = false;          // há dispositivo Vulkan com fila de compute?
    int device_count = 0;
    std::string name;                // ex: "Mali-G52 MC2"
    std::string driver;              // versão do driver
    std::string api;                 // versão da API Vulkan do dispositivo
    std::string reason;              // por que NÃO está disponível (pt-BR)
};

// Sonda a GPU (com cache: a sonda real roda uma vez só por processo).
// Não derruba nada: sem GPU, devolve available=false com o motivo.
GpuDeviceInfo gpu_probe();

// true quando este binário foi compilado com suporte a Vulkan.
bool gpu_built_with_vulkan();

// Modo pedido por LUNA_GPU (lido uma vez por processo).
//   "0", "off", "nao" -> desligado
//   "1", "on", "sim"  -> exigido (avisa se não houver GPU, mas não trava)
//   resto / ausente   -> auto (usa se houver, CPU se não houver)
enum class GpuMode { Auto, Off, Required };
GpuMode gpu_mode();

// true quando a GPU pode ser tentada neste processo
// (modo != Off e build com Vulkan). Não garante dispositivo.
bool gpu_maybe_available();

// Tenta o matmul na GPU: o[b*n_out + i] = linha_i(W) . x[b]
// (W vem do TensorInfo; x e o são float, layout por lote como o
// matmul_batch do Qwen2/Qwen3). Devolve true quando a GPU fez o
// trabalho; false em QUALQUER outro caso (sem GPU, tipo sem suporte,
// matmul pequeno demais, erro de Vulkan...) — o chamador SEMPRE cai
// para o caminho de CPU quando recebe false. Nunca escreve lixo em o
// quando devolve false (só escreve quando devolve true).
// Tipos com offload na 1.6.1: F32 e Q4_K. O resto volta para a CPU.
// Política de offload (1.6.1 — ver gpu_would_offload): só GEMM com
// lote >= 2 e >= 8M MACs (ajustável por LUNA_GPU_MIN_MACS). GEMV
// (lote 1, o decode) fica na CPU, salvo LUNA_GPU_GEMV=1 — no Mali-G52
// o shader de GEMV perdeu feio para a CPU com NEON (bench 1.6.0:
// decode 1,78 tok/s na GPU contra 8,04 tok/s na CPU).
bool gpu_matmul(float* o, const float* x, const TensorInfo& t,
                int n_in, int n_out, int batch);

// Decisão pura de offload (sem tocar na GPU): true quando este matmul
// vale a pena mandar para a GPU. Testável sem dispositivo.
bool gpu_would_offload(GgmlType type, int n_in, int n_out, int batch);

// Limiar atual de offload em MACs (padrão 8M; LUNA_GPU_MIN_MACS muda).
int64_t gpu_min_macs();

// Referência em CPU da MESMA matemática do shader (F32 e Q4_K,
// escrita direto do layout do bloco, sem chamar dequant_q4_K).
// Serve para os testes unitários e para o `luna gpu bench` comparar
// GPU vs CPU. Devolve false para tipo sem suporte.
bool gpu_reference_gemm(float* o, const float* x, const void* wdata,
                        GgmlType type, int n_in, int n_out, int batch);

// Mesma matemática, com o MESMO tiling do shader (bloco 32 linhas x
// 8 lote, fatia K de 32, acumulação em float na mesma ordem). Serve
// para validar a matemática do tiling sem precisar de GPU: tem que
// bater com gpu_reference_gemm (que soma em double) dentro da
// tolerância de arredondamento float.
bool gpu_reference_gemm_tiled(float* o, const float* x, const void* wdata,
                              GgmlType type, int n_in, int n_out, int batch);

// Limpa o cache de pesos da GPU (chamado ao carregar outro modelo).
void gpu_cache_clear();

// Estatísticas do cache (para o `luna gpu`): entradas e bytes.
size_t gpu_cache_entries();
size_t gpu_cache_bytes();

// Relatório em pt-BR para o comando `luna gpu`.
std::string gpu_report();

} // namespace luna
