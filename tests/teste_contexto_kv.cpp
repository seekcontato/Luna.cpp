#include "qwen_context.h"

#include <cstdint>
#include <cstdio>
#include <limits>

using namespace luna::qwen_detail;

namespace {
int failures = 0;

void check(bool condition, const char* expression, int line) {
    if (condition) {
        std::printf("ok:%d: %s\n", line, expression);
    } else {
        ++failures;
        std::printf("FAIL:%d: %s\n", line, expression);
    }
}

#define CHECK(expression) check((expression), #expression, __LINE__)
}

int main() {
    // Metadata treinado: fallback, limites inferiores e teto de implementação.
    CHECK(context_limit(0) == kDefaultContext);
    CHECK(context_limit(-1) == kDefaultContext);
    CHECK(context_limit(1) == 1);
    CHECK(context_limit(2048) == 2048);
    CHECK(context_limit(16384) == 16384);
    CHECK(context_limit(kMaxContext) == kMaxContext);
    CHECK(context_limit((int64_t)kMaxContext + 1) == kMaxContext);
    CHECK(context_limit(std::numeric_limits<int64_t>::max()) == kMaxContext);

    // Aritmética saturante para estimativas provenientes de metadados.
    CHECK(sat_add(7, 9) == 16);
    CHECK(sat_add(kOverflow, 1) == kOverflow);
    CHECK(sat_mul(7, 9) == 63);
    CHECK(sat_mul(kOverflow, 2) == kOverflow);

    // Qwen2 guarda FP32 para K e V: bytes/token = camadas * 2 * largura KV * 4.
    CHECK(qwen2_kv_bytes(1, 2, 4) == 64);
    CHECK(qwen2_kv_bytes(2048, 2, 4) == 131072);
    CHECK(qwen2_kv_bytes(8192, 2, 4) == 524288);
    CHECK(qwen2_kv_bytes(16384, 2, 4) == 1048576);
    CHECK(qwen2_kv_bytes(32768, 2, 4) == 2097152);
    CHECK(qwen2_kv_bytes(0, 2, 4) == 0);
    CHECK(qwen2_kv_bytes(-1, 2, 4) == kOverflow);
    CHECK(qwen2_context_bytes(10, 2, 4, 3, 2) == 880);
    CHECK(qwen2_context_bytes(1, 1, 1, 1, 0) == 20);
    CHECK(qwen2_context_bytes(1, 1, 1, 1, -1) == kOverflow);

    // Qwen3 aloca blocos completos, inclusive quando só um token ultrapassa a borda.
    CHECK(qwen3_cache_positions(0, 128) == 0);
    CHECK(qwen3_cache_positions(1, 128) == 128);
    CHECK(qwen3_cache_positions(128, 128) == 128);
    CHECK(qwen3_cache_positions(129, 128) == 256);
    CHECK(qwen3_cache_positions(2048, 128) == 2048);
    CHECK(qwen3_cache_positions(8192, 128) == 8192);
    CHECK(qwen3_cache_positions(8193, 128) == 8320);
    CHECK(qwen3_cache_positions(16384, 128) == 16384);
    CHECK(qwen3_cache_positions(32768, 128) == 32768);
    CHECK(qwen3_cache_positions(1, 0) == 0);
    CHECK(qwen3_kv_bytes(2048, 2, 4, 2, 128) == 65536);
    CHECK(qwen3_kv_bytes(8192, 2, 4, 2, 128) == 262144);
    CHECK(qwen3_kv_bytes(16384, 2, 4, 2, 128) == 524288);
    CHECK(qwen3_kv_bytes(32768, 2, 4, 2, 128) == 1048576);
    CHECK(qwen3_kv_bytes(129, 2, 4, 2, 128) == 8192);
    CHECK(qwen3_kv_bytes(129, 2, 4, 4, 128) == 16384);
    CHECK(qwen3_kv_bytes(128, 2, 4, 2, 128) == 4096);
    CHECK(qwen3_kv_bytes(-1, 2, 4, 2, 128) == kOverflow);
    CHECK(qwen3_context_bytes(129, 2, 4, 2, 128, 8, 2, 3) == 16448);
    CHECK(qwen3_context_bytes(1, 1, 1, 2, 128, 8, 1, -1) == kOverflow);

    // Intervalos [start, start+count) são validados por subtração, sem overflow.
    CHECK(position_range_fits(0, 1, 1));
    CHECK(position_range_fits(0, 2048, 2048));
    CHECK(position_range_fits(2047, 1, 2048));
    CHECK(position_range_fits(2048, 256, 8192));
    CHECK(position_range_fits(2047, 2, 8192));
    CHECK(position_range_fits(8191, 1, 8192));
    CHECK(position_range_fits(16383, 2, 32768));
    CHECK(position_range_fits(32767, 1, 32768));
    CHECK(!position_range_fits(2048, 1, 2048));
    CHECK(!position_range_fits(2047, 2, 2048));
    CHECK(!position_range_fits(8192, 1, 8192));
    CHECK(!position_range_fits(32767, 2, 32768));
    CHECK(!position_range_fits(0, 0, 2048));
    CHECK(!position_range_fits(-1, 1, 2048));
    CHECK(!position_range_fits(0, 1, 0));
    CHECK(position_range_fits(std::numeric_limits<int>::max() - 1, 1,
                              std::numeric_limits<int>::max()));
    CHECK(!position_range_fits(std::numeric_limits<int>::max() - 1, 2,
                               std::numeric_limits<int>::max()));

    // O orçamento retém RAM para o restante do modelo e escolhe o maior contexto cabível.
    CHECK(ram_reserve(3 * 1024ull * kMiB) == 1024ull * kMiB);
    CHECK(ram_reserve(1024ull * kMiB) == kMinRamReserve);
    CHECK(context_that_fits(1000, 1024ull * kMiB, [](int n) {
        return sat_mul((uint64_t)n, kMiB);
    }) == 512);
    CHECK(context_that_fits(1000, 1024ull * kMiB, [](int n) {
        return sat_mul((uint64_t)n, 2 * kMiB);
    }) == 256);
    CHECK(context_that_fits(1000, kMinRamReserve, [](int n) {
        return (uint64_t)n;
    }) == 0);

    std::printf("\n%d falha(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
