#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace luna::qwen_detail {

inline constexpr int kDefaultContext = 2048;
inline constexpr int kMaxContext = 32768;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kMinRamReserve = 512ull * kMiB;
inline constexpr uint64_t kOverflow = std::numeric_limits<uint64_t>::max();

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return b > kOverflow - a ? kOverflow : a + b;
}

inline uint64_t sat_mul(uint64_t a, uint64_t b) {
    return a != 0 && b > kOverflow / a ? kOverflow : a * b;
}

// Limite treinado pelo GGUF, com fallback para o comportamento histórico e
// teto de implementação compatível com `--ctx`.
inline int context_limit(int64_t metadata_tokens) {
    if (metadata_tokens <= 0) metadata_tokens = kDefaultContext;
    return (int)std::max<int64_t>(1, std::min<int64_t>(kMaxContext, metadata_tokens));
}

// Intervalo [start, start + count), calculado por subtração para evitar
// overflow em start + count. Usado antes de qualquer cálculo de posição.
inline bool position_range_fits(int start, int count, int capacity) {
    return capacity > 0 && start >= 0 && count > 0 && start < capacity &&
           count <= capacity - start;
}

inline uint64_t qwen2_kv_bytes(int tokens, int layers, int kv_width) {
    if (tokens < 0 || layers <= 0 || kv_width <= 0) return kOverflow;
    return sat_mul(sat_mul(sat_mul(sat_mul((uint64_t)tokens, (uint64_t)layers),
                                   2), (uint64_t)kv_width), 4);
}

// RAM persistente/temporária associada ao caminho Qwen2: KV FP32, buffer de
// scores principal e um buffer de scores por worker da thread pool.
inline uint64_t qwen2_context_bytes(int tokens, int layers, int kv_width,
                                    int query_heads, int workers) {
    if (tokens < 0 || layers <= 0 || kv_width <= 0 || query_heads <= 0 || workers < 0)
        return kOverflow;
    // parallel_for executa em cada worker e também na thread chamadora.
    const uint64_t score_vectors = sat_add(
        (uint64_t)query_heads, (uint64_t)std::max(1, workers) + 1);
    const uint64_t scores = sat_mul(sat_mul((uint64_t)tokens, score_vectors), 4);
    return sat_add(qwen2_kv_bytes(tokens, layers, kv_width), scores);
}

inline uint64_t qwen3_cache_positions(uint64_t tokens, uint64_t chunk_tokens) {
    if (tokens == 0 || chunk_tokens == 0) return 0;
    const uint64_t chunks = 1 + (tokens - 1) / chunk_tokens;
    return sat_mul(chunks, chunk_tokens);
}

inline uint64_t qwen3_kv_bytes(int tokens, int layers, int kv_width,
                               int bytes_per_value, int chunk_tokens) {
    if (tokens < 0 || layers <= 0 || kv_width <= 0 || bytes_per_value <= 0 ||
        chunk_tokens <= 0)
        return kOverflow;
    const uint64_t rounded = qwen3_cache_positions((uint64_t)tokens,
                                                    (uint64_t)chunk_tokens);
    return sat_mul(
        sat_mul(sat_mul(sat_mul((uint64_t)layers, 2), (uint64_t)kv_width), rounded),
        (uint64_t)bytes_per_value);
}

// RAM para Qwen3 no limite informado: KV em FP16/FP32 com arredondamento
// real por bloco, tabelas cos/sin de RoPE e scores por worker.
inline uint64_t qwen3_context_bytes(int tokens, int layers, int kv_width,
                                    int bytes_per_value, int chunk_tokens,
                                    int head_dim, int kv_per, int workers) {
    if (tokens < 0 || layers <= 0 || kv_width <= 0 || bytes_per_value <= 0 ||
        chunk_tokens <= 0 || head_dim <= 0 || kv_per <= 0 || workers < 0)
        return kOverflow;
    const uint64_t kv_bytes = qwen3_kv_bytes(tokens, layers, kv_width,
                                              bytes_per_value, chunk_tokens);
    // cos e sin: 2 * (head_dim / 2) floats por posição.
    const uint64_t rope_bytes = sat_mul(sat_mul((uint64_t)tokens,
                                                 (uint64_t)head_dim), 4);
    // A tarefa de atenção pode rodar em n workers mais a thread chamadora.
    const uint64_t score_bytes = sat_mul(
        sat_mul(sat_mul((uint64_t)std::max(1, workers) + 1, (uint64_t)kv_per),
                (uint64_t)tokens), 4);
    return sat_add(sat_add(kv_bytes, rope_bytes), score_bytes);
}

inline uint64_t ram_reserve(uint64_t available_bytes) {
    return std::max(kMinRamReserve, available_bytes / 3);
}

template <class EstimateBytes>
inline int context_that_fits(int max_tokens, uint64_t available_bytes,
                             EstimateBytes estimate_bytes) {
    if (max_tokens <= 0) return 0;
    const uint64_t reserve = ram_reserve(available_bytes);
    const uint64_t usable = available_bytes > reserve ? available_bytes - reserve : 0;
    int lo = 0, hi = max_tokens;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (estimate_bytes(mid) <= usable) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

} // namespace luna::qwen_detail
