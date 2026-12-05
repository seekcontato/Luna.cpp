// GPU (Vulkan compute) — luna-lite 1.6.0.
//
// Arquitetura em duas camadas:
//  - Esta parte (sempre compilada): decisão (LUNA_GPU), sonda com cache,
//    referência em CPU da matemática do shader, cache de pesos e o
//    despachante gpu_matmul(). Sem GPU, tudo aqui devolve false e o
//    chamador usa a CPU — o comportamento antigo não muda.
//  - A parte Vulkan (#ifdef LUNA_VULKAN, no fim do arquivo): abre o
//    libvulkan.so com dlopen em tempo de execução (nunca linkado, para
//    o binário continuar subindo sem Vulkan instalado), cria instância
//    + dispositivo + pipeline de compute e roda o shader
//    shaders/gemm.comp (SPIR-V embutido, gerado no build).
//
// Sem LUNA_VULKAN, o arquivo inteiro vira stub: gpu_probe() diz que o
// build não tem Vulkan e gpu_matmul() sempre devolve false.
#include "luna/gpu.h"
#include "luna/quant.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef LUNA_VULKAN
#include "gpu_spirv.h"  // gerado no build: kGemmSpv[] (shaders/gemm.comp)
#endif

#ifndef _WIN32
#include <dlfcn.h>
#else
#include <windows.h>
#endif

namespace luna {

namespace {

// Matmul mínimo para valer o despacho para a GPU (em MACs = n_in*n_out*lote).
// Padrão da 1.6.1: 8M (na 1.6.0 era 1M — baixo demais: o Mali-G52
// perdia para a CPU até em GEMM de lote 14 no bench do Qwen2.5-0.5B).
// Ajustável em tempo de execução por LUNA_GPU_MIN_MACS (em MACs).
constexpr int64_t kMinGpuMacsDefault = 8 * 1024 * 1024;

// LUNA_GPU_GEMV=1 reativa o offload de GEMV (lote 1). Padrão: desligado.
bool gemv_offload_ligado() {
    const char* e = std::getenv("LUNA_GPU_GEMV");
    if (!e || !*e) return false;
    std::string v(e);
    for (char& c : v) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return v == "1" || v == "on" || v == "sim" || v == "true";
}

// ---------------------------------------------------------------------------
// LUNA_GPU
// ---------------------------------------------------------------------------
GpuMode ler_modo() {
    const char* e = std::getenv("LUNA_GPU");
    if (!e || !*e) return GpuMode::Auto;
    std::string v(e);
    for (char& c : v) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (v == "0" || v == "off" || v == "nao" || v == "não" || v == "false") return GpuMode::Off;
    if (v == "1" || v == "on" || v == "sim" || v == "true") return GpuMode::Required;
    return GpuMode::Auto;
}

bool cache_ligado() {
    const char* e = std::getenv("LUNA_GPU_CACHE");
    return !(e && std::string(e) == "0");
}

// ---------------------------------------------------------------------------
// fp16 -> fp32 (para a referência Q4_K; igual ao h2f do fastmm.cpp)
// ---------------------------------------------------------------------------
float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            man &= 0x3FF;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 112) << 23) | (man << 13);
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

// gsm do Q4_K (igual ao gsm_k4 de src/quant.cpp).
void gsm_ref(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Impressão digital barata de um tensor (para a chave do cache):
// FNV-1a dos primeiros/últimos 256 bytes + tamanho.
uint64_t fingerprint(const void* data, size_t bytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const uint8_t* q, size_t n) {
        for (size_t i = 0; i < n; ++i) { h ^= q[i]; h *= 1099511628211ULL; }
    };
    size_t head = std::min<size_t>(bytes, 256);
    mix(p, head);
    if (bytes > 256) mix(p + bytes - 256, 256);
    mix((const uint8_t*)&bytes, sizeof(bytes));
    return h;
}

} // namespace

// ---------------------------------------------------------------------------
// Referência em CPU da matemática do shader (F32 e Q4_K)
// ---------------------------------------------------------------------------
bool gpu_reference_gemm(float* o, const float* x, const void* wdata,
                        GgmlType type, int n_in, int n_out, int batch) {
    if (!o || !x || !wdata || n_in <= 0 || n_out <= 0 || batch <= 0) return false;
    if (type == GgmlType::F32) {
        const float* w = (const float*)wdata;
        for (int b = 0; b < batch; ++b) {
            const float* xb = x + (size_t)b * n_in;
            for (int i = 0; i < n_out; ++i) {
                const float* row = w + (size_t)i * n_in;
                double acc = 0.0;
                for (int j = 0; j < n_in; ++j) acc += (double)row[j] * xb[j];
                o[(size_t)b * n_out + i] = (float)acc;
            }
        }
        return true;
    }
    if (type == GgmlType::Q4_K) {
        // Bloco: d(fp16) + dmin(fp16) + scales[12] + qs[128] = 144 bytes.
        const size_t bpr = ggml_row_bytes(type, n_in);
        const uint8_t* base = (const uint8_t*)wdata;
        for (int b = 0; b < batch; ++b) {
            const float* xb = x + (size_t)b * n_in;
            for (int i = 0; i < n_out; ++i) {
                const uint8_t* row = base + (size_t)i * bpr;
                double acc = 0.0;
                int nblocos = (n_in + 255) / 256;
                for (int k = 0; k < nblocos; ++k) {
                    const uint8_t* blk = row + (size_t)k * 144;
                    uint16_t dh, dmh;
                    std::memcpy(&dh, blk, 2);
                    std::memcpy(&dmh, blk + 2, 2);
                    float d = h2f(dh), dmin = h2f(dmh);
                    const uint8_t* sc = blk + 4;
                    const uint8_t* qs = blk + 16;
                    for (int g = 0; g < 4; ++g) {
                        uint8_t s0, m0, s1, m1;
                        gsm_ref(2 * g, sc, &s0, &m0);
                        gsm_ref(2 * g + 1, sc, &s1, &m1);
                        float d1 = d * s0, mm1 = dmin * m0;
                        float d2 = d * s1, mm2 = dmin * m1;
                        for (int l = 0; l < 32; ++l) {
                            int j0 = k * 256 + g * 64 + l;
                            int j1 = j0 + 32;
                            uint8_t qb = qs[g * 32 + l];
                            if (j0 < n_in) acc += (double)xb[j0] * (d1 * (qb & 0xF) - mm1);
                            if (j1 < n_in) acc += (double)xb[j1] * (d2 * (qb >> 4) - mm2);
                        }
                    }
                }
                o[(size_t)b * n_out + i] = (float)acc;
            }
        }
        return true;
    }
    return false;
}

// Limiar atual de offload em MACs (padrão 8M; LUNA_GPU_MIN_MACS muda
// em tempo de execução — lido a cada chamada para poder testar no
// Termux sem rebuildar).
int64_t gpu_min_macs() {
    const char* e = std::getenv("LUNA_GPU_MIN_MACS");
    if (e && *e) {
        char* fim = nullptr;
        long long v = std::strtoll(e, &fim, 10);
        if (fim != e && v > 0) return (int64_t)v;
    }
    return kMinGpuMacsDefault;
}

bool gpu_would_offload(GgmlType type, int n_in, int n_out, int batch) {
    if (type != GgmlType::F32 && type != GgmlType::Q4_K) return false;
    if (n_in <= 0 || n_out <= 0 || batch <= 0) return false;
    // GEMV (lote 1 = decode, um token por vez) fica na CPU: no Mali-G52
    // o shader perdeu de 8,04 tok/s (CPU) para 1,78 tok/s (GPU) no bench
    // da 1.6.0. Salvo LUNA_GPU_GEMV=1, para experimentar.
    if (batch < 2 && !gemv_offload_ligado()) return false;
    int64_t macs = (int64_t)n_in * n_out * batch;
    return macs >= gpu_min_macs();
}

// Referência em CPU com o MESMO tiling do shader (bloco 32 linhas x 8
// lote, fatia K de 32). Espelha shaders/gemm.comp passo a passo para
// validar a matemática do tiling sem precisar de GPU.
bool gpu_reference_gemm_tiled(float* o, const float* x, const void* wdata,
                              GgmlType type, int n_in, int n_out, int batch) {
    if (!o || !x || !wdata || n_in <= 0 || n_out <= 0 || batch <= 0) return false;
    if (type != GgmlType::F32 && type != GgmlType::Q4_K) return false;
    constexpr int TI = 32, TB = 8, KC = 32;
    auto peso = [&](int gr, int gk) -> float {
        if (type == GgmlType::F32) {
            const float* w = (const float*)wdata;
            return w[(size_t)gr * n_in + gk];
        }
        const size_t bpr = ggml_row_bytes(type, n_in);
        const uint8_t* base = (const uint8_t*)wdata;
        int kb = gk >> 8, oo = gk & 255;
        int g = oo >> 6, half = (oo >> 5) & 1, l = oo & 31;
        const uint8_t* blk = base + (size_t)gr * bpr + (size_t)kb * 144;
        uint16_t dh, dmh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        float d = h2f(dh), dmin = h2f(dmh);
        uint8_t s = 0, m = 0;
        gsm_ref(2 * g + half, blk + 4, &s, &m);
        uint8_t qb = blk[16 + g * 32 + l];
        uint8_t q = half ? (uint8_t)(qb >> 4) : (uint8_t)(qb & 0xF);
        return d * (float)s * (float)q - dmin * (float)m;
    };
    int ntiles_i = (n_out + TI - 1) / TI;
    int ntiles_b = (batch + TB - 1) / TB;
    int nchunks = (n_in + KC - 1) / KC;
    for (int bt = 0; bt < ntiles_b; ++bt) {
        for (int it = 0; it < ntiles_i; ++it) {
            float wsh[TI][KC];
            float xsh[TB][KC];
            for (int bi = 0; bi < TB; ++bi) {
                for (int ii = 0; ii < TI; ++ii) {
                    float acc = 0.0f;
                    for (int c = 0; c < nchunks; ++c) {
                        int k0 = c * KC;
                        for (int r = 0; r < TI; ++r)
                            for (int k = 0; k < KC; ++k) {
                                int gr = it * TI + r, gk = k0 + k;
                                wsh[r][k] = (gr < n_out && gk < n_in) ? peso(gr, gk) : 0.0f;
                            }
                        for (int k = 0; k < KC; ++k) {
                            int gb = bt * TB + bi, gk = k0 + k;
                            xsh[bi][k] = (gb < batch && gk < n_in)
                                             ? x[(size_t)gb * n_in + gk]
                                             : 0.0f;
                        }
                        for (int k = 0; k < KC; ++k) acc += wsh[ii][k] * xsh[bi][k];
                    }
                    int gb = bt * TB + bi, gi = it * TI + ii;
                    if (gb < batch && gi < n_out) o[(size_t)gb * n_out + gi] = acc;
                }
            }
        }
    }
    return true;
}
bool gpu_built_with_vulkan() {
#ifdef LUNA_VULKAN
    return true;
#else
    return false;
#endif
}

GpuMode gpu_mode() {
    static const GpuMode m = ler_modo();
    return m;
}

bool gpu_maybe_available() {
    return gpu_mode() != GpuMode::Off && gpu_built_with_vulkan();
}

} // namespace luna

namespace luna {

// ===========================================================================
// Camada Vulkan (só quando LUNA_VULKAN=ON; o resto do arquivo não sabe que
// ela existe). O libvulkan.so é aberto com dlopen — nunca linkado — para
// o binário subir normalmente num aparelho sem Vulkan instalado.
// ===========================================================================
#ifdef LUNA_VULKAN
#include <vulkan/vulkan.h>

namespace {

// Lista de funções Vulkan carregadas em tempo de execução.
// Instância: via vkGetInstanceProcAddr; dispositivo: via vkGetDeviceProcAddr.
#define LUNA_VK_INST_FUNCS \
    X(vkDestroyInstance); \
    X(vkEnumeratePhysicalDevices); \
    X(vkGetPhysicalDeviceProperties); \
    X(vkGetPhysicalDeviceQueueFamilyProperties); \
    X(vkGetPhysicalDeviceMemoryProperties); \
    X(vkCreateDevice); \
    X(vkGetDeviceProcAddr);

#define LUNA_VK_DEV_FUNCS \
    X(vkDestroyDevice); \
    X(vkGetDeviceQueue); \
    X(vkCreateBuffer); \
    X(vkDestroyBuffer); \
    X(vkGetBufferMemoryRequirements); \
    X(vkAllocateMemory); \
    X(vkFreeMemory); \
    X(vkBindBufferMemory); \
    X(vkMapMemory); \
    X(vkUnmapMemory); \
    X(vkFlushMappedMemoryRanges); \
    X(vkInvalidateMappedMemoryRanges); \
    X(vkCreateDescriptorSetLayout); \
    X(vkDestroyDescriptorSetLayout); \
    X(vkCreatePipelineLayout); \
    X(vkDestroyPipelineLayout); \
    X(vkCreateShaderModule); \
    X(vkDestroyShaderModule); \
    X(vkCreateComputePipelines); \
    X(vkDestroyPipeline); \
    X(vkCreateDescriptorPool); \
    X(vkDestroyDescriptorPool); \
    X(vkAllocateDescriptorSets); \
    X(vkUpdateDescriptorSets); \
    X(vkCreateCommandPool); \
    X(vkDestroyCommandPool); \
    X(vkAllocateCommandBuffers); \
    X(vkBeginCommandBuffer); \
    X(vkEndCommandBuffer); \
    X(vkCmdBindPipeline); \
    X(vkCmdBindDescriptorSets); \
    X(vkCmdPushConstants); \
    X(vkCmdDispatch); \
    X(vkQueueSubmit); \
    X(vkCreateFence); \
    X(vkDestroyFence); \
    X(vkWaitForFences); \
    X(vkResetFences); \
    X(vkResetCommandPool);

struct VkCtx {
#define X(fn) PFN_##fn fn = nullptr;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;  // global: carrega antes da instância
    LUNA_VK_INST_FUNCS
    LUNA_VK_DEV_FUNCS
#undef X

    void* lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;

    // Scratch de entrada/saída (cresce conforme a necessidade).
    VkBuffer x_buf = VK_NULL_HANDLE;
    VkDeviceMemory x_mem = VK_NULL_HANDLE;
    void* x_map = nullptr;
    size_t x_cap = 0;
    bool x_coh = false;
    VkBuffer o_buf = VK_NULL_HANDLE;
    VkDeviceMemory o_mem = VK_NULL_HANDLE;
    void* o_map = nullptr;
    size_t o_cap = 0;
    bool o_coh = false;

    // Cache de pesos: um VkBuffer por tensor (a chave é o ponteiro dos
    // dados + tamanho + impressão digital do conteúdo, para o caso de
    // um mmap novo reutilizar o mesmo endereço com outro conteúdo).
    struct Entry { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void* mapped = nullptr; size_t bytes = 0; };
    struct Key {
        const void* ptr = nullptr;
        size_t bytes = 0;
        uint64_t fp = 0;
        bool operator==(const Key& o) const { return ptr == o.ptr && bytes == o.bytes && fp == o.fp; }
    };
    struct KeyHash {
        size_t operator()(Key const& k) const noexcept {
            size_t h = std::hash<const void*>{}(k.ptr);
            h ^= std::hash<size_t>{}(k.bytes + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
            h ^= std::hash<uint64_t>{}(k.fp + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
            return h;
        }
    };
    std::unordered_map<Key, Entry, KeyHash> cache;
    size_t cache_bytes = 0;

    // Estado da sonda (para o `luna gpu`).
    int state = 0;  // 0 = não tentado, 1 = ok, -1 = falhou
    bool loader_found = false;
    int device_count = 0;
    std::string dev_name, dev_driver, dev_api, fail_reason;
    std::string last_err;

    bool fail(const std::string& msg) {
        last_err = msg;
        fail_reason = msg;
        return false;
    }

    bool open_loader() {
#ifndef _WIN32
        static const char* nomes[] = {"libvulkan.so.1", "libvulkan.so",
                                      "/system/lib64/libvulkan.so",
                                      "/system/lib/libvulkan.so", nullptr};
        for (int i = 0; nomes[i]; ++i) {
            lib = dlopen(nomes[i], RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) return fail("nao achei libvulkan.so (nem no sistema nem no Termux — instale o pacote vulkan-loader)");
        vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
#else
        lib = (void*)LoadLibraryA("vulkan-1.dll");
        if (!lib) return fail("nao achei vulkan-1.dll");
        vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress((HMODULE)lib, "vkGetInstanceProcAddr");
#endif
        if (!vkGetInstanceProcAddr) return fail("libvulkan.so sem vkGetInstanceProcAddr");
        loader_found = true;
        return true;
    }

    bool load_inst_funcs() {
#define X(fn) do { fn = (PFN_##fn)vkGetInstanceProcAddr(inst, #fn); if (!fn) return fail("sem " #fn " no loader Vulkan"); } while (0)
        LUNA_VK_INST_FUNCS
#undef X
        return true;
    }

    bool load_dev_funcs() {
#define X(fn) do { fn = (PFN_##fn)vkGetDeviceProcAddr(dev, #fn); if (!fn) return fail("sem " #fn " no dispositivo Vulkan"); } while (0)
        LUNA_VK_DEV_FUNCS
#undef X
        return true;
    }

    bool find_mem_type(uint32_t bits, VkMemoryPropertyFlags want, uint32_t& out) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & want) == want) {
                out = i;
                return true;
            }
        }
        return false;
    }

    // Cria um buffer mapeável na CPU e devolve o ponteiro mapeado.
    // prefer_device_local (pesos): tenta primeiro um tipo de memória
    // DEVICE_LOCAL (na memória unificada do Mali é a mesma RAM, mas o
    // tipo device-local é o caminho rápido da GPU; o tipo só
    // HOST_VISIBLE|HOST_COHERENT da 1.6.0 pode ser lido sem cache pela
    // GPU). O scratch de entrada/saída continua host-coerente.
    bool make_buffer(size_t bytes, VkBuffer& buf, VkDeviceMemory& mem, void*& mapped, bool& coh,
                     bool prefer_device_local = false) {
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        mapped = nullptr;
        coh = false;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) return fail("vkCreateBuffer falhou");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        uint32_t type = 0;
        static const VkMemoryPropertyFlags kPrefsPeso[] = {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        };
        static const VkMemoryPropertyFlags kPrefsScratch[] = {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        };
        const VkMemoryPropertyFlags* prefs = prefer_device_local ? kPrefsPeso : kPrefsScratch;
        const size_t nprefs = prefer_device_local ? 4 : 2;
        bool ok = false;
        for (size_t i = 0; i < nprefs && !ok; ++i) {
            if (find_mem_type(req.memoryTypeBits, prefs[i], type)) {
                coh = (prefs[i] & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                ok = true;
            }
        }
        if (!ok) {
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            return fail("dispositivo Vulkan sem memoria mapeavel na CPU");
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        if (vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            return fail("vkAllocateMemory falhou (RAM da GPU cheia?)");
        }
        if (vkBindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            return fail("vkBindBufferMemory falhou");
        }
        if (vkMapMemory(dev, mem, 0, bytes, 0, &mapped) != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyBuffer(dev, buf, nullptr);
            buf = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            return fail("vkMapMemory falhou");
        }
        return true;
    }

    void free_buffer(VkBuffer buf, VkDeviceMemory mem) {
        if (buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, buf, nullptr);
        if (mem != VK_NULL_HANDLE) vkFreeMemory(dev, mem, nullptr);
    }

    void flush(VkDeviceMemory mem, size_t bytes) {
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = mem;
        r.offset = 0;
        r.size = bytes;
        vkFlushMappedMemoryRanges(dev, 1, &r);
    }

    void invalidate(VkDeviceMemory mem, size_t bytes) {
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = mem;
        r.offset = 0;
        r.size = bytes;
        vkInvalidateMappedMemoryRanges(dev, 1, &r);
    }

    bool ensure_scratch(size_t xb, size_t ob) {
        if (xb > x_cap) {
            free_buffer(x_buf, x_mem);
            x_buf = VK_NULL_HANDLE; x_mem = VK_NULL_HANDLE; x_map = nullptr; x_cap = 0;
            if (!make_buffer(xb, x_buf, x_mem, x_map, x_coh)) return false;
            x_cap = xb;
        }
        if (ob > o_cap) {
            free_buffer(o_buf, o_mem);
            o_buf = VK_NULL_HANDLE; o_mem = VK_NULL_HANDLE; o_map = nullptr; o_cap = 0;
            if (!make_buffer(ob, o_buf, o_mem, o_map, o_coh)) return false;
            o_cap = ob;
        }
        return true;
    }

    bool init() {
        if (state == 1) return true;
        if (state == -1) return false;
        if (!open_loader()) { state = -1; return false; }
        // vkCreateInstance é global: carrega antes de existir instância.
        vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(nullptr, "vkCreateInstance");
        if (!vkCreateInstance) {
            state = -1;
            return fail("sem vkCreateInstance no loader Vulkan");
        }

        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "luna-lite";
        ai.applicationVersion = VK_MAKE_VERSION(1, 6, 1);
        ai.pEngineName = "luna-lite";
        ai.engineVersion = VK_MAKE_VERSION(1, 6, 1);
        ai.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateInstance falhou (sem driver Vulkan neste aparelho)");
        }
        // O resto das funções de instância só existe depois dela criada.
        if (!load_inst_funcs()) { state = -1; return false; }

        uint32_t ndev = 0;
        if (vkEnumeratePhysicalDevices(inst, &ndev, nullptr) != VK_SUCCESS || ndev == 0) {
            state = -1;
            return fail("nenhum dispositivo Vulkan encontrado (vkEnumeratePhysicalDevices vazio)");
        }
        device_count = (int)ndev;
        std::vector<VkPhysicalDevice> devs(ndev);
        if (vkEnumeratePhysicalDevices(inst, &ndev, devs.data()) != VK_SUCCESS) {
            state = -1;
            return fail("vkEnumeratePhysicalDevices falhou");
        }
        auto score = [](VkPhysicalDeviceType t) {
            switch (t) {
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 100;
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 80;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 40;
                case VK_PHYSICAL_DEVICE_TYPE_CPU: return 20;
                default: return 10;
            }
        };
        int best = -1, best_score = -1;
        uint32_t best_qfam = 0;
        for (uint32_t d = 0; d < ndev; ++d) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(devs[d], &props);
            uint32_t nfam = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nfam, nullptr);
            std::vector<VkQueueFamilyProperties> fams(nfam);
            vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nfam, fams.data());
            for (uint32_t f = 0; f < nfam; ++f) {
                if ((fams[f].queueFlags & VK_QUEUE_COMPUTE_BIT) && fams[f].queueCount > 0) {
                    int s = score(props.deviceType);
                    if (s > best_score) { best_score = s; best = (int)d; best_qfam = f; }
                    break;
                }
            }
        }
        if (best < 0) {
            state = -1;
            return fail("dispositivo(s) Vulkan sem fila de compute");
        }
        phys = devs[best];
        qfam = best_qfam;
        {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys, &props);
            dev_name = props.deviceName;
            char b1[32], b2[32];
            std::snprintf(b1, sizeof(b1), "%u.%u.%u",
                          VK_VERSION_MAJOR(props.apiVersion),
                          VK_VERSION_MINOR(props.apiVersion),
                          VK_VERSION_PATCH(props.apiVersion));
            dev_api = b1;
            std::snprintf(b2, sizeof(b2), "%u.%u.%u",
                          VK_VERSION_MAJOR(props.driverVersion),
                          VK_VERSION_MINOR(props.driverVersion),
                          VK_VERSION_PATCH(props.driverVersion));
            dev_driver = b2;
        }
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateDevice falhou");
        }
        vkGetDeviceProcAddr = (PFN_vkGetDeviceProcAddr)vkGetInstanceProcAddr(inst, "vkGetDeviceProcAddr");
        if (!vkGetDeviceProcAddr) {
            state = -1;
            return fail("sem vkGetDeviceProcAddr no loader Vulkan");
        }
        if (!load_dev_funcs()) { state = -1; return false; }
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = qfam;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(dev, &pci, nullptr, &pool) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateCommandPool falhou");
        }
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(dev, &cai, &cmd) != VK_SUCCESS) {
            state = -1;
            return fail("vkAllocateCommandBuffers falhou");
        }
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateFence falhou");
        }

        VkDescriptorSetLayoutBinding bindings[3]{};
        for (int i = 0; i < 3; ++i) {
            bindings[i].binding = (uint32_t)i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsci{};
        dsci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsci.bindingCount = 3;
        dsci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(dev, &dsci, nullptr, &set_layout) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateDescriptorSetLayout falhou");
        }
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 20;  // modo, n_in, n_out, lote, row_bytes
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &set_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreatePipelineLayout falhou");
        }
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = kGemmSpvSize * sizeof(uint32_t);
        smci.pCode = kGemmSpv;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateShaderModule falhou (SPIR-V do shader invalido?)");
        }
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = mod;
        stage.pName = "main";
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = stage;
        cpci.layout = pipe_layout;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) != VK_SUCCESS) {
            vkDestroyShaderModule(dev, mod, nullptr);
            state = -1;
            return fail("vkCreateComputePipelines falhou");
        }
        vkDestroyShaderModule(dev, mod, nullptr);

        VkDescriptorPoolSize dps{};
        dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dps.descriptorCount = 3;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool) != VK_SUCCESS) {
            state = -1;
            return fail("vkCreateDescriptorPool falhou");
        }
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &set_layout;
        if (vkAllocateDescriptorSets(dev, &dsai, &set) != VK_SUCCESS) {
            state = -1;
            return fail("vkAllocateDescriptorSets falhou");
        }

        state = 1;
        return true;
    }

    bool gemm(uint32_t modo, uint32_t n_in, uint32_t n_out, uint32_t lote,
              uint32_t row_bytes, const void* wdata, size_t wbytes,
              const float* x, float* o, bool use_cache, uint64_t fp) {
        if (state != 1 && !init()) return false;
        VkBuffer wbuf = VK_NULL_HANDLE;
        VkDeviceMemory wmem = VK_NULL_HANDLE;
        void* wmap = nullptr;
        bool wcoh = false;
        bool cached = false;
        Key key{wdata, wbytes, fp};
        auto it = cache.find(key);
        if (use_cache && it != cache.end()) {
            wbuf = it->second.buf;
            wmem = it->second.mem;
            wmap = it->second.mapped;
            cached = true;
        } else {
            // Pesos: memória device-local quando o aparelho oferece
            // (caminho rápido da GPU; na memória unificada é a mesma RAM).
            if (!make_buffer(wbytes, wbuf, wmem, wmap, wcoh, true)) return false;
            std::memcpy(wmap, wdata, wbytes);
            if (!wcoh) flush(wmem, wbytes);
            if (use_cache) {
                cache[key] = Entry{wbuf, wmem, wmap, wbytes};
                cache_bytes += wbytes;
                cached = true;
            }
        }
        size_t xb = (size_t)lote * n_in * sizeof(float);
        size_t ob = (size_t)lote * n_out * sizeof(float);
        if (!ensure_scratch(xb, ob)) {
            if (!cached) free_buffer(wbuf, wmem);
            return false;
        }
        std::memcpy(x_map, x, xb);
        if (!x_coh) flush(x_mem, xb);

        VkDescriptorBufferInfo bi[3]{};
        bi[0].buffer = wbuf; bi[0].offset = 0; bi[0].range = VK_WHOLE_SIZE;
        bi[1].buffer = x_buf; bi[1].offset = 0; bi[1].range = VK_WHOLE_SIZE;
        bi[2].buffer = o_buf; bi[2].offset = 0; bi[2].range = VK_WHOLE_SIZE;
        VkWriteDescriptorSet wr[3]{};
        for (int i = 0; i < 3; ++i) {
            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[i].dstSet = set;
            wr[i].dstBinding = (uint32_t)i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(dev, 3, wr, 0, nullptr);

        vkResetCommandPool(dev, pool, 0);
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS) {
            if (!cached) free_buffer(wbuf, wmem);
            return fail("vkBeginCommandBuffer falhou");
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &set, 0, nullptr);
        uint32_t pc[5] = {modo, n_in, n_out, lote, row_bytes};
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        // Shader com tiling (1.6.1): um workgroup por bloco 32 linhas x 8 lote.
        uint32_t groups = ((n_out + 31) / 32) * ((lote + 7) / 8);
        vkCmdDispatch(cmd, groups, 1, 1);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
            if (!cached) free_buffer(wbuf, wmem);
            return fail("vkEndCommandBuffer falhou");
        }
        vkResetFences(dev, 1, &fence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) {
            if (!cached) free_buffer(wbuf, wmem);
            return fail("vkQueueSubmit falhou");
        }
        if (vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
            if (!cached) free_buffer(wbuf, wmem);
            return fail("GPU nao respondeu em 5 s (timeout do fence)");
        }
        if (!o_coh) invalidate(o_mem, ob);
        std::memcpy(o, o_map, ob);
        if (!cached) free_buffer(wbuf, wmem);
        return true;
    }

    void cache_clear() {
        for (auto& kv : cache) free_buffer(kv.second.buf, kv.second.mem);
        cache.clear();
        cache_bytes = 0;
    }
};

static VkCtx& vk_ctx() {
    static VkCtx c;
    return c;
}

// Garante o contexto pronto (ou devolve false com o motivo em err).
bool vk_ensure(std::string& err) {
    VkCtx& c = vk_ctx();
    if (c.init()) return true;
    err = c.fail_reason;
    return false;
}

GpuDeviceInfo vk_probe_info() {
    VkCtx& c = vk_ctx();
    GpuDeviceInfo info;
    info.built_with_vulkan = true;
    std::string err;
    if (!vk_ensure(err)) {
        info.available = false;
        info.loader_found = c.loader_found;
        info.device_count = c.device_count;
        info.reason = err.empty() ? "GPU indisponivel (motivo desconhecido)" : err;
        return info;
    }
    info.available = true;
    info.loader_found = true;
    info.device_count = c.device_count;
    info.name = c.dev_name;
    info.driver = c.dev_driver;
    info.api = c.dev_api;
    return info;
}

bool vk_gemm(uint32_t modo, uint32_t n_in, uint32_t n_out, uint32_t lote,
             uint32_t row_bytes, const void* wdata, size_t wbytes,
             const float* x, float* o, bool use_cache, uint64_t fp) {
    VkCtx& c = vk_ctx();
    return c.gemm(modo, n_in, n_out, lote, row_bytes, wdata, wbytes, x, o, use_cache, fp);
}

void vk_cache_clear() { vk_ctx().cache_clear(); }
size_t vk_cache_entries() { return vk_ctx().cache.size(); }
size_t vk_cache_bytes() { return vk_ctx().cache_bytes; }

} // namespace

#else // sem LUNA_VULKAN: stubs — tudo devolve "não tem GPU"

namespace {

bool vk_ensure(std::string& err) {
    err = "este binario foi compilado sem Vulkan (compile com -DLUNA_VULKAN=ON; no Termux: pkg install vulkan-headers vulkan-loader-android shaderc)";
    return false;
}

GpuDeviceInfo vk_probe_info() {
    GpuDeviceInfo info;
    info.built_with_vulkan = false;
    info.available = false;
    info.reason = "este binario foi compilado sem Vulkan (compile com -DLUNA_VULKAN=ON; no Termux: pkg install vulkan-headers vulkan-loader-android shaderc)";
    return info;
}

bool vk_gemm(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const void*, size_t,
             const float*, float*, bool, uint64_t) {
    return false;
}

void vk_cache_clear() {}
size_t vk_cache_entries() { return 0; }
size_t vk_cache_bytes() { return 0; }

} // namespace

#endif // LUNA_VULKAN

// ---------------------------------------------------------------------------
// API pública
// ---------------------------------------------------------------------------
namespace {

// Trava única da GPU: o contexto Vulkan é usado por uma chamada por vez
// (os backends já chamam o matmul de uma thread só por vez).
std::mutex gpu_mu;
bool warned_required = false;

void avisar_exigida_uma_vez(const std::string& motivo) {
    if (warned_required) return;
    warned_required = true;
    std::fprintf(stderr,
                 "[gpu] GPU exigida por LUNA_GPU=1, mas indisponivel (%s) — caindo para CPU.\n",
                 motivo.c_str());
}

} // namespace

GpuDeviceInfo gpu_probe() {
    static GpuDeviceInfo info;
    static std::once_flag once;
    std::call_once(once, [] { info = vk_probe_info(); });
    return info;
}

bool gpu_matmul(float* o, const float* x, const TensorInfo& t,
                int n_in, int n_out, int batch) {
    if (!o || !x || !t.data || n_in <= 0 || n_out <= 0 || batch <= 0) return false;
    if (gpu_mode() == GpuMode::Off) return false;
    if (!gpu_built_with_vulkan()) return false;
    // Política de offload da 1.6.1 (gpu_would_offload): GEMV e matmul
    // pequeno ficam na CPU antes mesmo de inicializar a GPU.
    if (!gpu_would_offload(t.type, n_in, n_out, batch)) return false;
    uint32_t modo;
    size_t row_bytes;
    if (t.type == GgmlType::F32) {
        modo = 0;
        row_bytes = (size_t)n_in * sizeof(float);
    } else if (t.type == GgmlType::Q4_K) {
        modo = 1;
        row_bytes = ggml_row_bytes(t.type, n_in);
    } else {
        return false;  // outros tipos: CPU (fastmm ou genérico)
    }
    size_t wbytes = row_bytes * (size_t)n_out;

    std::lock_guard<std::mutex> lk(gpu_mu);
    std::string err;
    if (!vk_ensure(err)) {
        if (gpu_mode() == GpuMode::Required) avisar_exigida_uma_vez(err);
        return false;
    }
    uint64_t fp = fingerprint(t.data, wbytes);
    return vk_gemm(modo, (uint32_t)n_in, (uint32_t)n_out, (uint32_t)batch,
                   (uint32_t)row_bytes, t.data, wbytes, x, o,
                   cache_ligado(), fp);
}

void gpu_cache_clear() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    vk_cache_clear();
}

size_t gpu_cache_entries() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    return vk_cache_entries();
}

size_t gpu_cache_bytes() {
    std::lock_guard<std::mutex> lk(gpu_mu);
    return vk_cache_bytes();
}

std::string gpu_report() {
    GpuDeviceInfo d = gpu_probe();
    std::string o;
    o += "=== GPU (Vulkan compute) ===\n";
    o += std::string("build com Vulkan : ") + (d.built_with_vulkan ? "sim (-DLUNA_VULKAN=ON)" : "nao (compile com -DLUNA_VULKAN=ON)") + "\n";
    const char* modo = "?";
    switch (gpu_mode()) {
        case GpuMode::Auto: modo = "auto (usa se houver, CPU se nao houver)"; break;
        case GpuMode::Off: modo = "desligado (LUNA_GPU=0)"; break;
        case GpuMode::Required: modo = "exigido (LUNA_GPU=1)"; break;
    }
    o += std::string("modo (LUNA_GPU)  : ") + modo + "\n";
    o += std::string("loader Vulkan    : ") + (d.loader_found ? "achado (libvulkan.so)" : "nao achado") + "\n";
    o += "dispositivos     : " + std::to_string(d.device_count) + "\n";
    if (d.available) {
        o += "dispositivo      : " + d.name + "\n";
        o += "driver           : " + d.driver + " | API Vulkan " + d.api + "\n";
        o += "disponivel       : sim\n";
    } else {
        o += "disponivel       : nao\n";
        o += "motivo           : " + d.reason + "\n";
    }
    o += "offload          : matmul F32 e Q4_K (lote>=2, >= " +
         std::to_string(gpu_min_macs() / (1024 * 1024)) +
         "M MACs; GEMV/lote 1 na CPU, salvo LUNA_GPU_GEMV=1; pesos em cache na GPU)\n";
    o += "cache de pesos   : " + std::to_string(gpu_cache_entries()) + " tensor(es), " +
         std::to_string(gpu_cache_bytes() / (1024 * 1024)) + " MB\n";
    o += "fallback         : automatico para CPU quando a GPU nao esta disponivel\n";
    return o;
}

} // namespace luna
