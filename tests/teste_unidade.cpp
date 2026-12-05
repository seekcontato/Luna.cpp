// Testes unitários do luna-lite (sem modelo, sem rede).
//
// Compilar e rodar:
//   cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
//   cmake --build build -j
//   ./build/luna_testes
//
// Cada teste devolve 0 se passou; no primeiro erro o programa imprime
// o que falhou e sai com código 1. Nada aqui depende de um .gguf real:
// o teste de GGUF corrompido escreve arquivos temporários em /tmp.
#include "luna/gguf.h"
#include "luna/mmproj.h"
#include "luna/backend.h"
#include "luna/models.h"
#include "luna/quant.h"
#include "luna/tokenizer.h"
#include "luna/sampler.h"
#include "luna/brain.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace luna;

static int falhas = 0;
#define CHECA(cond) do { \
    if (!(cond)) { ++falhas; std::printf("FALHOU %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    else { std::printf("ok: %s\n", #cond); } \
} while (0)

static void teste_row_bytes() {
    // O bug: (n/blck)*block truncava — Q4_K com n=384 devolvia 144
    // bytes em vez de 288 (2 blocos de 256).
    CHECA(ggml_row_bytes(GgmlType::Q4_K, 384) == 288);
    CHECA(ggml_row_bytes(GgmlType::Q4_K, 256) == 144);
    CHECA(ggml_row_bytes(GgmlType::Q4_K, 257) == 288);
    CHECA(ggml_row_bytes(GgmlType::Q4_0, 100) == 72);   // ceil(100/32)=4 blocos
    CHECA(ggml_row_bytes(GgmlType::Q4_0, 32) == 18);
    CHECA(ggml_row_bytes(GgmlType::F32, 384) == 1536);
    CHECA(ggml_row_bytes(GgmlType::F16, 0) == 0);
    CHECA(ggml_row_bytes((GgmlType)99, 10) == 0);
}

static void teste_dequant_cauda() {
    // n não múltiplo do bloco: a dequantização não pode escrever além
    // de n nem deixar a cauda sem escrever.
    std::vector<uint8_t> src(18 * 4, 0);  // 4 blocos Q4_0
    for (auto& b : src) b = 0x88;         // nibbles 8 -> valor 0 * d
    // d = 1.0f em fp16 = 0x3C00, no início de cada bloco
    for (int k = 0; k < 4; ++k) { src[k * 18] = 0x00; src[k * 18 + 1] = 0x3C; }
    std::vector<float> y(40, -123.f);
    dequant_q4_0(src.data(), y.data(), 40);
    bool ok = true;
    for (int i = 0; i < 40; ++i) if (y[i] != 0.f) ok = false;
    CHECA(ok);
    // Q8_0 com cauda
    std::vector<uint8_t> src8(34 * 2, 0);
    for (int k = 0; k < 2; ++k) { src8[k * 34] = 0x00; src8[k * 34 + 1] = 0x3C; }
    std::vector<float> y8(40, -123.f);
    dequant_q8_0(src8.data(), y8.data(), 40);
    ok = true;
    for (int i = 0; i < 40; ++i) if (y8[i] != 0.f) ok = false;
    CHECA(ok);
}

static void teste_fp16() {
    CHECA(fp32_to_fp16(1.5f) == 0x3E00);
    CHECA(fp32_to_fp16(0.0f) == 0x0000);
    CHECA(std::fabs(fp16_to_fp32(fp32_to_fp16(3.14159f)) - 3.14159f) < 0.002f);
    CHECA(fp32_to_fp16(70000.f) == 0x7C00);  // inf
}

static void teste_tokenizer_char() {
    // Modo por caractere (MiniGPT): acentos não podem sumir.
    Tokenizer tok;
    std::vector<std::string> tokens = {"E", "r", "a", " ", "c", "ç", "ã", "o", "\n", "v", "e", "z"};
    CHECA(tok.load(tokens, {}, -1, -1));
    CHECA(tok.char_mode());
    std::string texto = "Era ção\nvez";
    auto ids = tok.encode(texto);
    CHECA(tok.dropped_tokens() == 0);
    CHECA(tok.decode(ids, false) == texto);
    CHECA((int)ids.size() == 11);
}

static void teste_tokenizer_bpe_fallback() {
    // Merge que produz token fora do vocab (o caso 'Â' do Colab):
    // o BPE desfaz o merge em vez de descartar o texto.
    Tokenizer tok;
    std::vector<std::string> tokens = {"A", "B", "C"};
    std::vector<std::string> merges = {"A B"};  // "AB" não existe no vocab
    CHECA(tok.load(tokens, merges, -1, -1));
    CHECA(!tok.char_mode());
    auto ids = tok.encode("AB");
    CHECA(ids.size() == 2);
    CHECA(tok.dropped_tokens() == 0);
    CHECA(tok.decode(ids, false) == "AB");
}

static void teste_sampler() {
    SamplingParams p;
    p.temperature = 0.f;  // guloso
    Sampler s(p);
    std::vector<float> logits = {0.f, 5.f, 1.f, -2.f};
    CHECA(s.sample(logits, 4, {}) == 1);

    // Vocab pequeno: id 0 é caractere comum e DEVE ser penalizado por
    // repetição (antes era isento como se fosse especial de SmolLM2).
    SamplingParams p2;
    p2.temperature = 0.f;
    p2.repeat_penalty = 2.0f;
    p2.repeat_last_n = 64;
    Sampler s2(p2);
    s2.set_special_ids(-1, -1);
    std::vector<float> lg = {10.f, 9.f, 0.f};
    std::vector<int32_t> hist = {0};
    int r = s2.sample(lg, 3, hist);
    CHECA(r == 1);  // 10/2=5 < 9, então o argmax muda para o id 1

    // Logits inválidos não derrubam o sampler.
    Sampler s3(p);
    std::vector<float> vazio;
    CHECA(s3.sample(vazio, 0, {}) == 0);
}

static void teste_brain() {
    CHECA(brain_fold("Ação do Coração") == "acao do coracao");
    CHECA(brain_fold("NÃO, VOCÊ!") == "nao voce");
    Brain b;
    std::string dir = "/tmp/luna_testes_brain";
    if (std::system("rm -rf /tmp/luna_testes_brain") != 0) { /* diretorio pode nao existir */ }
    CHECA(b.open(dir));
    uint64_t id = b.add("fato", "meu nome é Sergio", 2.0f);
    CHECA(id != 0);
    CHECA(b.add("fato", "meu nome é Sergio", 2.0f) == 0);  // duplicado
    auto rs = b.search("nome sergio", 5, 0.f);
    CHECA(!rs.empty() && rs[0].id == id);
    CHECA(b.forget(id));
    CHECA(b.search("nome sergio", 5, 0.f).empty());
    CHECA(session_sanitize("../../etc/passwd") == "etcpasswd");
}

static void teste_familias() {
    force_link_backends();

    // Suportadas: sub-versão com separador + só dígitos cai na família.
    CHECA(arch_family("qwen2") == "qwen2");
    CHECA(arch_family("qwen2.5") == "qwen2");
    CHECA(arch_family("QWEN2.5") == "qwen2");
    CHECA(arch_family("qwen2_5") == "qwen2");
    CHECA(arch_family("qwen2-5") == "qwen2");
    CHECA(arch_family("qwen2.5.1") == "qwen2");
    CHECA(arch_family("qwen3") == "qwen3");
    CHECA(arch_family("qwen3.1") == "qwen3");
    CHECA(arch_family("qwen3.2") == "qwen3");
    CHECA(arch_family("lfm2") == "lfm2");
    CHECA(arch_family("lfm2.1") == "lfm2");
    CHECA(arch_family("lfm2.5") == "lfm2");
    CHECA(arch_family("lfm2_5") == "lfm2");
    CHECA(arch_family("lfm3") == "lfm3");
    CHECA(arch_family("lfm3.1") == "lfm3");
    CHECA(arch_family("gpt2") == "gpt2");
    CHECA(arch_family("gpt2.0") == "gpt2");

    // Reconhecidas, SEM backend — o pedido do Sergio (lfm1 1.x em diante).
    // Família resolvida, mas nada é mapeado para outro backend.
    CHECA(arch_family("lfm1") == "lfm1");
    CHECA(arch_family("lfm1.0") == "lfm1");
    CHECA(arch_family("lfm1.2") == "lfm1");
    CHECA(arch_family("lfm1_0") == "lfm1");
    CHECA(arch_family("lfm1-2") == "lfm1");
    CHECA(arch_family("qwen") == "qwen");
    CHECA(arch_family("qwen1") == "qwen");
    CHECA(arch_family("qwen1.5") == "qwen");
    CHECA(arch_family("qwen35") == "qwen35");
    CHECA(arch_family("qwen2moe") == "qwen2moe");
    CHECA(arch_family("qwen2vl") == "qwen2vl");
    CHECA(arch_family("qwen3moe") == "qwen3moe");
    CHECA(arch_family("lfm2moe") == "lfm2moe");
    CHECA(arch_family("lfm2-bidir") == "lfm2-bidir");
    CHECA(arch_family("llama") == "llama");
    CHECA(arch_family("llama3") == "llama");
    CHECA(arch_family("llama3.2") == "llama");
    CHECA(arch_family("gemma3") == "gemma3");
    CHECA(arch_family("gemma3n") == "gemma3n");
    CHECA(arch_family("phi3") == "phi3");

    // Negativos: dígitos colados e sufixo com letras NÃO casam com a
    // família "errada" — qwen35 não é qwen3, qwen2moe não é qwen2.
    CHECA(arch_family("qwen35") != "qwen3");
    CHECA(arch_family("qwen2moe") != "qwen2");
    CHECA(arch_family("qwen2vl") != "qwen2");
    CHECA(arch_family("lfm2moe") != "lfm2");
    CHECA(arch_family("lfm2-bidir") != "lfm2");

    // Status: suportada / reconhecida-sem-backend / desconhecida.
    CHECA(arch_support("qwen2.5") == ArchSupport::Supported);
    CHECA(arch_support("lfm2.5") == ArchSupport::Supported);
    CHECA(arch_support("lfm3.1") == ArchSupport::Supported);
    CHECA(arch_support("gpt2") == ArchSupport::Supported);
    CHECA(arch_support("lfm1") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("lfm1.2") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("qwen") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("qwen1.5") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("qwen35") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("llama") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("gemma3") == ArchSupport::RecognizedNoBackend);
    CHECA(arch_support("modelo-inexistente") == ArchSupport::Unknown);
    CHECA(arch_support("") == ArchSupport::Unknown);

    // Suporte real: lfm1/qwen NÃO devolvem backend de outra família.
    CHECA(is_arch_supported("qwen2.5"));
    CHECA(is_arch_supported("lfm2.5"));
    CHECA(is_arch_supported("lfm3.1"));
    CHECA(is_arch_supported("gpt2"));
    CHECA(!is_arch_supported("lfm1"));
    CHECA(!is_arch_supported("lfm1.2"));
    CHECA(!is_arch_supported("qwen"));
    CHECA(!is_arch_supported("qwen1.5"));
    CHECA(!is_arch_supported("qwen35"));
    CHECA(!is_arch_supported("llama"));
    CHECA(!is_arch_supported("modelo-inexistente"));
    CHECA(create_backend("qwen2.5") != nullptr);
    CHECA(create_backend("lfm2.5") != nullptr);
    CHECA(create_backend("lfm1") == nullptr);
    CHECA(create_backend("lfm1.2") == nullptr);
    CHECA(create_backend("qwen") == nullptr);
    CHECA(create_backend("qwen35") == nullptr);

    // Mensagem em pt-BR: vazia quando suporta, clara quando não suporta.
    CHECA(arch_support_message("qwen2.5").empty());
    std::string msg_lfm1 = arch_support_message("lfm1");
    CHECA(!msg_lfm1.empty());
    CHECA(msg_lfm1.find("lfm1") != std::string::npos);
    CHECA(msg_lfm1.find("sem backend") != std::string::npos);
    CHECA(!family_note("lfm1").empty());
    CHECA(family_note("qwen2.5").empty());
    CHECA(arch_support_message("modelo-inexistente").find("desconhecida") != std::string::npos);

    // Listas para o comando `luna families`.
    auto sup = supported_family_names();
    CHECA(sup.size() == 5);
    auto rec = recognized_family_names();
    bool tem_lfm1 = false, tem_qwen = false;
    for (auto& f : rec) { if (f == "lfm1") tem_lfm1 = true; if (f == "qwen") tem_qwen = true; }
    CHECA(tem_lfm1);
    CHECA(tem_qwen);
}

static void teste_quantizacoes() {
    // Cada tipo novo: tamanho do bloco, valores por bloco, row_bytes e
    // um vetor de dequantização com valores calculados à mão a partir
    // do ggml (ggml-quants.c / ggml-common.h, llama.cpp master).
    // fp16(1.0) = 0x3C00, fp16(0.5) = 0x3800, fp16(0.25) = 0x3400.
    auto fp16_1 = [](std::vector<uint8_t>& b, size_t off) {
        b[off] = 0x00; b[off + 1] = 0x3C;
    };

    // ---- tamanhos e blocos ----
    CHECA(ggml_type_size(GgmlType::Q4_1) == 20 && ggml_blck_size(GgmlType::Q4_1) == 32);
    CHECA(ggml_type_size(GgmlType::Q5_1) == 24 && ggml_blck_size(GgmlType::Q5_1) == 32);
    CHECA(ggml_type_size(GgmlType::Q8_1) == 36 && ggml_blck_size(GgmlType::Q8_1) == 32);
    CHECA(ggml_type_size(GgmlType::Q2_K) == 84 && ggml_blck_size(GgmlType::Q2_K) == 256);
    CHECA(ggml_type_size(GgmlType::Q3_K) == 110 && ggml_blck_size(GgmlType::Q3_K) == 256);
    CHECA(ggml_type_size(GgmlType::Q8_K) == 292 && ggml_blck_size(GgmlType::Q8_K) == 256);
    CHECA(ggml_type_size(GgmlType::BF16) == 2 && ggml_blck_size(GgmlType::BF16) == 1);
    CHECA(ggml_type_size(GgmlType::I8) == 1 && ggml_blck_size(GgmlType::I8) == 1);
    CHECA(ggml_type_size(GgmlType::I16) == 2 && ggml_blck_size(GgmlType::I16) == 1);
    CHECA(ggml_type_size(GgmlType::I32) == 4 && ggml_blck_size(GgmlType::I32) == 1);
    CHECA(ggml_type_size(GgmlType::I64) == 8 && ggml_blck_size(GgmlType::I64) == 1);
    CHECA(ggml_type_size(GgmlType::F64) == 8 && ggml_blck_size(GgmlType::F64) == 1);
    CHECA(ggml_type_size(GgmlType::Q1_0) == 18 && ggml_blck_size(GgmlType::Q1_0) == 128);
    CHECA(ggml_type_size(GgmlType::Q2_0) == 18 && ggml_blck_size(GgmlType::Q2_0) == 64);
    CHECA(ggml_type_size(GgmlType::IQ4_NL) == 18 && ggml_blck_size(GgmlType::IQ4_NL) == 32);
    CHECA(ggml_type_size(GgmlType::IQ4_XS) == 136 && ggml_blck_size(GgmlType::IQ4_XS) == 256);
    CHECA(ggml_type_size(GgmlType::TQ1_0) == 54 && ggml_blck_size(GgmlType::TQ1_0) == 256);
    CHECA(ggml_type_size(GgmlType::TQ2_0) == 66 && ggml_blck_size(GgmlType::TQ2_0) == 256);
    CHECA(ggml_type_size(GgmlType::MXFP4) == 17 && ggml_blck_size(GgmlType::MXFP4) == 32);
    CHECA(ggml_type_size(GgmlType::NVFP4) == 36 && ggml_blck_size(GgmlType::NVFP4) == 64);
    CHECA(ggml_type_size(GgmlType::F8_E4M3) == 1 && ggml_blck_size(GgmlType::F8_E4M3) == 1);
    CHECA(ggml_type_size(GgmlType::IQ2_XXS) == 66 && ggml_blck_size(GgmlType::IQ2_XXS) == 256);
    CHECA(ggml_type_size(GgmlType::IQ2_XS) == 74 && ggml_blck_size(GgmlType::IQ2_XS) == 256);
    CHECA(ggml_type_size(GgmlType::IQ2_S) == 82 && ggml_blck_size(GgmlType::IQ2_S) == 256);
    CHECA(ggml_type_size(GgmlType::IQ3_XXS) == 98 && ggml_blck_size(GgmlType::IQ3_XXS) == 256);
    CHECA(ggml_type_size(GgmlType::IQ3_S) == 110 && ggml_blck_size(GgmlType::IQ3_S) == 256);
    CHECA(ggml_type_size(GgmlType::IQ1_S) == 50 && ggml_blck_size(GgmlType::IQ1_S) == 256);
    CHECA(ggml_type_size(GgmlType::IQ1_M) == 56 && ggml_blck_size(GgmlType::IQ1_M) == 256);
    CHECA(ggml_type_size(GgmlType::Q4_0_4_4) == 18 && ggml_blck_size(GgmlType::Q4_0_4_4) == 32);
    CHECA(ggml_type_size(GgmlType::Q4_0_4_8) == 18 && ggml_blck_size(GgmlType::Q4_0_4_8) == 32);
    CHECA(ggml_type_size(GgmlType::Q4_0_8_8) == 18 && ggml_blck_size(GgmlType::Q4_0_8_8) == 32);
    CHECA(ggml_type_size(GgmlType::Q4_2) == 0 && ggml_type_size(GgmlType::Q4_3) == 0);
    CHECA(ggml_type_size((GgmlType)99) == 0 && std::string(ggml_type_name((GgmlType)99)) == "?");
    CHECA(std::string(ggml_type_name(GgmlType::Q8_K)) == "Q8_K");
    CHECA(std::string(ggml_type_name(GgmlType::IQ4_XS)) == "IQ4_XS");
    CHECA(std::string(ggml_type_name(GgmlType::NVFP4)) == "NVFP4");
    CHECA(ggml_row_bytes(GgmlType::Q2_K, 256) == 84);
    CHECA(ggml_row_bytes(GgmlType::Q2_K, 384) == 168);
    CHECA(ggml_row_bytes(GgmlType::IQ4_XS, 256) == 136);
    CHECA(ggml_row_bytes(GgmlType::TQ1_0, 256) == 54);
    CHECA(ggml_row_bytes(GgmlType::MXFP4, 32) == 17);
    CHECA(ggml_row_bytes(GgmlType::F8_E4M3, 100) == 100);
    CHECA(ggml_row_bytes(GgmlType::Q1_0, 128) == 18);
    CHECA(ggml_row_bytes(GgmlType::Q1_0, 129) == 36);

    // ---- dequantização: valores calculados à mão ----
    {   // Q4_1: d=1.0, m=0.5; qs[0]=0x10 -> y[0]=0.5, y[16]=1.5
        std::vector<uint8_t> b(20, 0);
        fp16_1(b, 0); b[2] = 0x00; b[3] = 0x38; b[4] = 0x10; b[5] = 0x21;
        std::vector<float> y(32, -9.f);
        dequant_q4_1(b.data(), y.data(), 32);
        CHECA(y[0] == 0.5f && y[16] == 1.5f && y[1] == 1.5f && y[17] == 2.5f);
        // cauda: n=40 não escreve além de 40
        std::vector<uint8_t> b2(40, 0);
        fp16_1(b2, 0); b2[2] = 0x00; b2[3] = 0x38; fp16_1(b2, 20); b2[22] = 0x00; b2[23] = 0x38;
        std::vector<float> y2(40, -123.f);
        dequant_q4_1(b2.data(), y2.data(), 40);
        bool ok = true;
        for (int i = 0; i < 40; ++i) if (y2[i] != 0.5f) ok = false;
        CHECA(ok);
    }
    {   // Q5_1: d=1.0, m=0.0, qh[0]=0x01 -> bit alto do valor 0: y[0]=16
        std::vector<uint8_t> b(24, 0);
        fp16_1(b, 0); b[4] = 0x01;
        std::vector<float> y(32, -9.f);
        dequant_q5_1(b.data(), y.data(), 32);
        CHECA(y[0] == 16.f && y[16] == 0.f && y[1] == 0.f);
    }
    {   // Q8_1: d=0.5, s=123 (ignorado); qs = 2 -> 1.0, -4 -> -2.0
        std::vector<uint8_t> b(36, 0);
        b[0] = 0x00; b[1] = 0x38; b[2] = 0x00; b[3] = 0x42;
        b[4] = 0x02; b[5] = 0xFC;
        std::vector<float> y(32, -9.f);
        dequant_q8_1(b.data(), y.data(), 32);
        CHECA(y[0] == 1.0f && y[1] == -2.0f);
    }
    {   // Q2_K: d=1.0, dmin=0.25, escalas 0x11 -> dl=1, ml=0.25
        std::vector<uint8_t> b(84, 0);
        for (int i = 0; i < 16; ++i) b[i] = 0x11;
        b[16] = 0xE4; b[17] = 0xFF; b[32] = 0x00;
        fp16_1(b, 80); b[82] = 0x00; b[83] = 0x34;
        std::vector<float> y(256, -9.f);
        dequant_q2_K(b.data(), y.data(), 256);
        bool ok = y[0] == -0.25f && y[1] == 2.75f && y[16] == -0.25f;
        for (int i = 0; i < 256; ++i) if (!std::isfinite(y[i])) ok = false;
        CHECA(ok);
    }
    {   // Q3_K: d=1.0, 16 escalas de 6 bits = 33 -> dl = 1*(33-32) = 1.
        // Empacotamento do quantizador: bytes 0..7 = 0x11, bytes 8..11 = 0xAA.
        std::vector<uint8_t> b(110, 0);
        for (int i = 0; i < 32; ++i) b[i] = 0xFF;               // hmask: bit alto ligado
        b[32] = 0xE4; b[33] = 0x01; b[48] = 0x02;               // qs
        for (int i = 0; i < 8; ++i) b[96 + i] = 0x11;
        for (int i = 0; i < 4; ++i) b[104 + i] = 0xAA;
        fp16_1(b, 108);
        std::vector<float> y(256, -9.f);
        dequant_q3_K(b.data(), y.data(), 256);
        bool ok = y[0] == 0.f && y[1] == 1.f && y[16] == 2.f;
        for (int i = 0; i < 256; ++i) if (!std::isfinite(y[i])) ok = false;
        CHECA(ok);
        // hmask zerado: o bit alto some -> valor - 4
        std::vector<uint8_t> b2 = b;
        for (int i = 0; i < 32; ++i) b2[i] = 0x00;
        std::vector<float> y2(256, -9.f);
        dequant_q3_K(b2.data(), y2.data(), 256);
        CHECA(y2[0] == -4.f && y2[1] == -3.f);
    }
    {   // Q8_K: d=2.0f (float32), qs 3 -> 6.0, -2 -> -4.0
        std::vector<uint8_t> b(292, 0);
        b[0] = 0x00; b[1] = 0x00; b[2] = 0x00; b[3] = 0x40;
        b[4] = 0x03; b[5] = 0xFE;
        std::vector<float> y(300, -9.f);
        dequant_q8_K(b.data(), y.data(), 300);
        bool ok = y[0] == 6.0f && y[1] == -4.0f;
        for (int i = 0; i < 300; ++i) if (!std::isfinite(y[i])) ok = false;
        CHECA(ok);
    }
    {   // BF16 / inteiros / F64
        std::vector<uint8_t> b = {0x80, 0x3F, 0x00, 0x40, 0x00, 0xC0};
        std::vector<float> y(3, -9.f);
        dequant_bf16(b.data(), y.data(), 3);
        CHECA(y[0] == 1.0f && y[1] == 2.0f && y[2] == -2.0f);
        int8_t v8[1] = {-5};
        float y8[1]; dequant_i8(v8, y8, 1); CHECA(y8[0] == -5.f);
        int16_t v16[1] = {1000};
        float y16[1]; dequant_i16(v16, y16, 1); CHECA(y16[0] == 1000.f);
        int32_t v32[1] = {-123456};
        float y32[1]; dequant_i32(v32, y32, 1); CHECA(y32[0] == -123456.f);
        int64_t v64[1] = {1000000000000LL};
        float y64[1]; dequant_i64(v64, y64, 1); CHECA(y64[0] == 1e12f);
        double v64f[1] = {0.25};
        float yf[1]; dequant_f64(v64f, yf, 1); CHECA(yf[0] == 0.25f);
    }
    {   // Q1_0: d=1.0, qs[0]=0x01 -> y[0]=+1, resto -1
        std::vector<uint8_t> b(18, 0);
        fp16_1(b, 0); b[2] = 0x01;
        std::vector<float> y(128, -9.f);
        dequant_q1_0(b.data(), y.data(), 128);
        CHECA(y[0] == 1.f && y[1] == -1.f && y[127] == -1.f);
    }
    {   // Q2_0: d=0.5, qs[0]=0xE4 -> -0.5, 0, 0.5, 1.0
        std::vector<uint8_t> b(18, 0);
        b[0] = 0x00; b[1] = 0x38; b[2] = 0xE4;
        std::vector<float> y(64, -9.f);
        dequant_q2_0(b.data(), y.data(), 64);
        CHECA(y[0] == -0.5f && y[1] == 0.f && y[2] == 0.5f && y[3] == 1.0f);
    }
    {   // IQ4_NL: d=1.0, qs[0]=0x10 -> y[0]=-127, y[16]=-104 (tabela kvalues)
        std::vector<uint8_t> b(18, 0);
        fp16_1(b, 0); b[2] = 0x10;
        std::vector<float> y(32, -9.f);
        dequant_iq4_nl(b.data(), y.data(), 32);
        CHECA(y[0] == -127.f && y[16] == -104.f);
    }
    {   // IQ4_XS: d=1.0, ls=33 -> dl=1; qs[0]=0x10 -> y[0]=-127, y[16]=-104
        std::vector<uint8_t> b(136, 0);
        fp16_1(b, 0); b[2] = 0x02; b[3] = 0x00; b[4] = 0x01; b[8] = 0x10;
        std::vector<float> y(256, -9.f);
        dequant_iq4_xs(b.data(), y.data(), 256);
        bool ok = y[0] == -127.f && y[16] == -104.f;
        for (int i = 0; i < 256; ++i) if (!std::isfinite(y[i])) ok = false;
        CHECA(ok);
    }
    {   // MXFP4: e=128 -> d = 0.5*2^1 = 1.0; qs[0]=0x21 -> y[0]=1, y[16]=2
        std::vector<uint8_t> b(17, 0);
        b[0] = 128; b[1] = 0x21;
        std::vector<float> y(32, -9.f);
        dequant_mxfp4(b.data(), y.data(), 32);
        CHECA(y[0] == 1.f && y[16] == 2.f);
    }
    {   // NVFP4: escala UE4M3 0x40 -> 2.0 * 0.5 = 1.0; qs[0]=0x21 -> y[0]=1, y[8]=2
        std::vector<uint8_t> b(36, 0);
        for (int i = 0; i < 4; ++i) b[i] = 0x40;
        b[4] = 0x21;
        std::vector<float> y(64, -9.f);
        dequant_nvfp4(b.data(), y.data(), 64);
        CHECA(y[0] == 1.f && y[8] == 2.f);
    }
    {   // F8_E4M3: 0x38=1.0, 0x40=2.0, 0xC0=-2.0, 0x00=0, 0x01=2^-9
        uint8_t b[5] = {0x38, 0x40, 0xC0, 0x00, 0x01};
        float y[5];
        dequant_f8_e4m3(b, y, 5);
        CHECA(y[0] == 1.0f && y[1] == 2.0f && y[2] == -2.0f && y[3] == 0.f &&
              std::fabs(y[4] - 0.001953125f) < 1e-9f);
    }
    {   // TQ1_0: d=1.0, tudo zero -> todos -1; qs[0]=255 -> y[0]=+1
        std::vector<uint8_t> b(54, 0);
        fp16_1(b, 52);
        std::vector<float> y(256, -9.f);
        dequant_tq1_0(b.data(), y.data(), 256);
        bool ok = true;
        for (int i = 0; i < 256; ++i) if (y[i] != -1.f) ok = false;
        CHECA(ok);
        std::vector<uint8_t> b2 = b;
        b2[0] = 0xFF;
        std::vector<float> y2(256, -9.f);
        dequant_tq1_0(b2.data(), y2.data(), 256);
        CHECA(y2[0] == 1.f && y2[1] == -1.f && y2[32] == 1.f);
    }
    {   // TQ2_0: d=1.0, qs[0]=0xE4 -> y[0]=-1, y[32]=0, y[64]=+1, y[96]=+2
        std::vector<uint8_t> b(66, 0);
        fp16_1(b, 64); b[0] = 0xE4;
        std::vector<float> y(256, -9.f);
        dequant_tq2_0(b.data(), y.data(), 256);
        CHECA(y[0] == -1.f && y[32] == 0.f && y[64] == 1.f && y[96] == 2.f);
    }

    // ---- reconhecidos, mas SEM suporte: tamanho certo, sem dequant ----
    CHECA(get_dequant(GgmlType::IQ2_XXS) == nullptr);
    CHECA(get_dequant(GgmlType::IQ2_XS) == nullptr);
    CHECA(get_dequant(GgmlType::IQ2_S) == nullptr);
    CHECA(get_dequant(GgmlType::IQ3_XXS) == nullptr);
    CHECA(get_dequant(GgmlType::IQ3_S) == nullptr);
    CHECA(get_dequant(GgmlType::IQ1_S) == nullptr);
    CHECA(get_dequant(GgmlType::IQ1_M) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_0_4_4) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_0_4_8) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_0_8_8) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_2) == nullptr);
    CHECA(get_dequant(GgmlType::Q4_3) == nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::IQ2_XXS) != nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::IQ1_M) != nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::Q4_0_4_4) != nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::Q4_2) != nullptr);
    std::string motivo = ggml_type_unsupported_reason(GgmlType::IQ2_XXS);
    CHECA(motivo.find("grade") != std::string::npos);
    // Suportados não têm motivo; desconhecido também não.
    CHECA(ggml_type_unsupported_reason(GgmlType::Q4_K) == nullptr);
    CHECA(ggml_type_unsupported_reason(GgmlType::Q8_K) == nullptr);
    CHECA(ggml_type_unsupported_reason((GgmlType)99) == nullptr);
    // E todos os suportados têm dequantizador.
    CHECA(get_dequant(GgmlType::Q4_1) != nullptr);
    CHECA(get_dequant(GgmlType::Q5_1) != nullptr);
    CHECA(get_dequant(GgmlType::Q8_1) != nullptr);
    CHECA(get_dequant(GgmlType::Q2_K) != nullptr);
    CHECA(get_dequant(GgmlType::Q3_K) != nullptr);
    CHECA(get_dequant(GgmlType::Q8_K) != nullptr);
    CHECA(get_dequant(GgmlType::BF16) != nullptr);
    CHECA(get_dequant(GgmlType::Q1_0) != nullptr);
    CHECA(get_dequant(GgmlType::Q2_0) != nullptr);
    CHECA(get_dequant(GgmlType::IQ4_NL) != nullptr);
    CHECA(get_dequant(GgmlType::IQ4_XS) != nullptr);
    CHECA(get_dequant(GgmlType::TQ1_0) != nullptr);
    CHECA(get_dequant(GgmlType::TQ2_0) != nullptr);
    CHECA(get_dequant(GgmlType::MXFP4) != nullptr);
    CHECA(get_dequant(GgmlType::NVFP4) != nullptr);
    CHECA(get_dequant(GgmlType::F8_E4M3) != nullptr);
    CHECA(get_dequant(GgmlType::I8) != nullptr);
    CHECA(get_dequant(GgmlType::F64) != nullptr);
}

// ---- scan / seleção de modelos ----
// GGUF mínimo válido: cabeçalho v3, 0 tensores, 1 metadado
// (general.architecture = arch). O parser só precisa do cabeçalho.
static void escreve_gguf_minimo(const std::string& caminho, const std::string& arch) {
    std::ofstream f(caminho, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    auto u64 = [&](uint64_t v) { f.write((const char*)&v, 8); };
    auto str = [&](const std::string& s) { u64(s.size()); f.write(s.data(), (std::streamsize)s.size()); };
    f.write("GGUF", 4);
    u32(3);       // versão
    u64(0);       // tensor_count
    u64(1);       // metadata_count
    str("general.architecture");
    u32(8);       // String
    str(arch);
}

static void teste_scan_selecao() {
    const std::string base = "/tmp/luna_testes_scan";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base + "/sub");
    fs::create_directories(base + "/nivel1/nivel2/nivel3/nivel4");

    escreve_gguf_minimo(base + "/alpha-qwen.gguf", "qwen2");
    escreve_gguf_minimo(base + "/beta-gpt.gguf", "gpt2");
    escreve_gguf_minimo(base + "/sub/gama-llama.gguf", "llama");
    { std::ofstream f(base + "/quebrado.gguf", std::ios::binary); f.write("isto nao e um gguf", 17); }
    { std::ofstream f(base + "/nota.txt"); f << "nao e modelo, o scan ignora"; }
    escreve_gguf_minimo(base + "/nivel1/nivel2/nivel3/nivel4/fundo.gguf", "gpt2");

    // Scan: acha os 4 .gguf até 3 níveis (o fundo, no 4º nível, fica fora;
    // o .txt é ignorado). Ordem: por nome de arquivo.
    auto achados = scan_models({base}, 3);
    CHECA(achados.size() == 4);
    CHECA(achados[0].filename == "alpha-qwen.gguf");
    CHECA(achados[0].arch == "qwen2" && achados[0].load_ok);
    CHECA(achados[1].filename == "beta-gpt.gguf");
    CHECA(achados[1].arch == "gpt2" && achados[1].load_ok);
    CHECA(achados[2].filename == "gama-llama.gguf");
    CHECA(achados[2].arch == "llama" && achados[2].load_ok);
    CHECA(achados[3].filename == "quebrado.gguf");
    CHECA(!achados[3].load_ok && achados[3].arch == "?");

    // Pasta vazia / inexistente / sem permissão: lista vazia, sem travar.
    fs::create_directories(base + "/vazia");
    CHECA(scan_models({base + "/vazia"}, 3).empty());
    CHECA(scan_models({base + "/nao-existe"}, 3).empty());
    CHECA(scan_models({}, 3).empty());

    // Pasta "Modelos" (Android, /storage/emulated/0/Modelos): o scan
    // a encontra como qualquer outra pasta de modelos.
    fs::create_directories(base + "/Modelos");
    escreve_gguf_minimo(base + "/Modelos/delta-qwen.gguf", "qwen2");
    auto em_modelos = scan_models({base + "/Modelos"}, 3);
    CHECA(em_modelos.size() == 1);
    CHECA(em_modelos[0].filename == "delta-qwen.gguf");
    CHECA(em_modelos[0].arch == "qwen2" && em_modelos[0].load_ok);

    // Pastas padrão: incluem ./models e a pasta atual, e as variantes
    // da pasta "Modelos" do Android.
    auto padrao = default_model_dirs();
    bool tem_models = false, tem_atual = false;
    bool tem_modelos_rel = false, tem_modelos_abs = false;
    bool tem_modelos_home = false, tem_modelos_shared = false;
    const char* home_env = std::getenv("HOME");
    std::string home = home_env ? home_env : "";
    for (auto& d : padrao) {
        if (d == "models") tem_models = true;
        if (d == ".") tem_atual = true;
        if (d == "Modelos") tem_modelos_rel = true;
        if (d == "/storage/emulated/0/Modelos") tem_modelos_abs = true;
        if (!home.empty() && d == home + "/Modelos") tem_modelos_home = true;
        if (!home.empty() && d == home + "/storage/shared/Modelos") tem_modelos_shared = true;
    }
    CHECA(tem_models && tem_atual);
    CHECA(tem_modelos_rel && tem_modelos_abs);
    if (!home.empty()) CHECA(tem_modelos_home && tem_modelos_shared);
    // scan_models_default não pode derrubar nada (mesmo sem modelos).
    (void)scan_models_default();

    // Seleção por número (1 = primeiro da lista).
    std::string caminho;
    std::vector<ModelEntry> cands;
    CHECA(select_model_by_input(achados, "1", caminho, cands));
    CHECA(caminho == achados[0].path);
    CHECA(select_model_by_input(achados, "2", caminho, cands));
    CHECA(caminho == achados[1].path);
    CHECA(select_model_by_input(achados, " 3 ", caminho, cands));  // espaços ok
    CHECA(caminho == achados[2].path);
    CHECA(!select_model_by_input(achados, "0", caminho, cands));
    CHECA(!select_model_by_input(achados, "9", caminho, cands));
    CHECA(!select_model_by_input(achados, "99", caminho, cands));

    // Seleção por nome parcial (sem diferenciar maiúsculas/minúsculas).
    CHECA(select_model_by_input(achados, "qwen", caminho, cands));
    CHECA(caminho == achados[0].path);
    CHECA(select_model_by_input(achados, "BETA", caminho, cands));
    CHECA(caminho == achados[1].path);
    CHECA(select_model_by_input(achados, "llama", caminho, cands));
    CHECA(caminho == achados[2].path);
    // Ambíguo: ".gguf" bate em todos -> não resolve, lista os candidatos.
    CHECA(!select_model_by_input(achados, ".gguf", caminho, cands));
    CHECA(cands.size() == 4);
    // Nenhum: não resolve, candidatos vazios. Vazio também não resolve.
    CHECA(!select_model_by_input(achados, "xyz", caminho, cands));
    CHECA(cands.empty());
    CHECA(!select_model_by_input(achados, "", caminho, cands));
    CHECA(!select_model_by_input(achados, "   ", caminho, cands));
    CHECA(!select_model_by_input({}, "1", caminho, cands));

    // resolve_model_path continua funcionando na pasta de teste.
    std::string resolvido;
    CHECA(resolve_model_path("alpha", {base}, resolvido, cands));
    CHECA(resolvido == achados[0].path);
    CHECA(!resolve_model_path("nao-existe", {base}, resolvido, cands));
    CHECA(cands.empty());

    fs::remove_all(base, ec);
}

// ---- mmproj (base 1.4.2): validador + compatibilidade + imagem ----
// Escreve um mmproj GGUF mínimo (torre ViT 2 camadas, hidden 64,
// patch 4, imagem 16, projetor LFM2), com pesos F32 zerados.
// `ruim` = tipo de projetor desconhecido + camada 1 do encoder faltando.
static void escreve_mmproj_minimo(const std::string& caminho, const std::string& projetor, bool ruim,
                                  std::vector<uint64_t> patch_dims = {4, 4, 3, 64},
                                  std::vector<uint64_t> mm2_dims = {128, 64},
                                  int emb = 64, int patch = 4, int img = 16, int proj = 64,
                                  int ff = 128, int heads = 2) {
    // Fixture mínimo: os tensores de bloco (attn/ffn) são só de
    // existência (o validador não checa as dims deles) e por isso
    // ficam pequenos mesmo quando `emb` é grande — o que este
    // helper testa de verdade são as dims de patch_embd/mm.2 e os
    // metadados. Não confunda com um mmproj real completo.
    std::ofstream f(caminho, std::ios::binary);
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    auto u64 = [&](uint64_t v) { f.write((const char*)&v, 8); };
    auto f32 = [&](float v) { f.write((const char*)&v, 4); };
    auto str = [&](const std::string& s) { u64(s.size()); f.write(s.data(), (std::streamsize)s.size()); };
    auto meta_str = [&](const std::string& k, const std::string& v) { str(k); u32(8); str(v); };
    auto meta_u32 = [&](const std::string& k, uint32_t v) { str(k); u32(4); u32(v); };
    auto meta_f32 = [&](const std::string& k, float v) { str(k); u32(6); f32(v); };
    auto meta_bool = [&](const std::string& k, bool v) { str(k); u32(7); uint8_t b = v ? 1 : 0; f.write((const char*)&b, 1); };
    auto meta_arr_f32 = [&](const std::string& k, std::vector<float> vs) {
        str(k); u32(9); u32(6); u64(vs.size());
        for (float v : vs) f32(v);
    };

    struct MT { std::string nome; std::vector<uint64_t> dims; };
    std::vector<MT> tens;
    // Dims na ordem GGUF (reversa do PyTorch — 1.4.3): patch_embd
    // PyTorch [64, 3, 4, 4] vira GGUF [4, 4, 3, 64]; um linear
    // PyTorch [saida, entrada] vira GGUF [entrada, saida]
    // (ffn_up, ffn_down, mm.1, mm.2) e position_embd vira
    // [embedding, n_patches].
    tens.push_back({"v.patch_embd.weight", patch_dims});
    tens.push_back({"v.patch_embd.bias", {(uint64_t)emb}});
    tens.push_back({"v.position_embd.weight", {(uint64_t)emb, (uint64_t)((img / patch) * (img / patch))}});
    int camadas = ruim ? 1 : 2;
    for (int i = 0; i < camadas; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        tens.push_back({p + "attn_q.weight", {64, 64}});
        tens.push_back({p + "attn_k.weight", {64, 64}});
        tens.push_back({p + "attn_v.weight", {64, 64}});
        tens.push_back({p + "attn_out.weight", {64, 64}});
        tens.push_back({p + "ln1.weight", {64}});
        tens.push_back({p + "ln2.weight", {64}});
        tens.push_back({p + "ffn_up.weight", {64, 128}});
        tens.push_back({p + "ffn_down.weight", {128, 64}});
    }
    tens.push_back({"v.post_ln.weight", {(uint64_t)emb}});
    tens.push_back({"mm.input_norm.weight", {256}});
    tens.push_back({"mm.1.weight", {256, 128}});
    tens.push_back({"mm.1.bias", {128}});
    tens.push_back({"mm.2.weight", mm2_dims});
    tens.push_back({"mm.2.bias", {(uint64_t)proj}});

    // Metadados (17 chaves).
    std::vector<std::pair<std::string, std::string>> dummy;  // (só para contar)
    (void)dummy;
    f.write("GGUF", 4);
    u32(3);
    u64(tens.size());
    u64(17);
    meta_str("general.architecture", "clip");
    meta_str("general.name", "mmproj-teste");
    meta_str("clip.projector_type", ruim ? "tipo-xyz" : projetor);
    meta_bool("clip.has_vision_encoder", true);
    meta_bool("clip.has_text_encoder", false);
    meta_bool("clip.use_gelu", true);
    meta_u32("clip.vision.block_count", 2);
    meta_u32("clip.vision.embedding_length", (uint32_t)emb);
    meta_u32("clip.vision.feed_forward_length", (uint32_t)ff);
    meta_u32("clip.vision.attention.head_count", (uint32_t)heads);
    meta_u32("clip.vision.patch_size", (uint32_t)patch);
    meta_u32("clip.vision.image_size", (uint32_t)img);
    meta_u32("clip.vision.projection_dim", (uint32_t)proj);
    meta_u32("clip.vision.projector.scale_factor", 2);
    meta_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    meta_arr_f32("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    meta_arr_f32("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    // Infos dos tensores, com offsets alinhados em 32.
    std::vector<uint64_t> offs;
    uint64_t off = 0;
    std::vector<uint64_t> tamanhos;
    for (auto& t : tens) {
        uint64_t n = 1;
        for (auto d : t.dims) n *= d;
        tamanhos.push_back(4 * n);
        if (off % 32) off += 32 - (off % 32);
        offs.push_back(off);
        off += 4 * n;
    }
    for (size_t i = 0; i < tens.size(); ++i) {
        str(tens[i].nome);
        u32((uint32_t)tens[i].dims.size());
        for (auto d : tens[i].dims) u64(d);
        u32(0);  // F32
        u64(offs[i]);
    }
    // Alinha a seção de dados em 32 e escreve os pesos zerados.
    std::streampos pos = f.tellp();
    size_t corpo = (size_t)pos;
    if (corpo % 32) {
        std::vector<char> pad(32 - (corpo % 32), 0);
        f.write(pad.data(), (std::streamsize)pad.size());
        corpo += pad.size();
    }
    for (size_t i = 0; i < tens.size(); ++i) {
        size_t alvo = corpo + (size_t)offs[i];
        size_t agora = (size_t)f.tellp();
        if (alvo > agora) {
            std::vector<char> pad(alvo - agora, 0);
            f.write(pad.data(), (std::streamsize)pad.size());
        }
        std::vector<char> zeros(tamanhos[i], 0);
        f.write(zeros.data(), (std::streamsize)zeros.size());
    }
}

static void teste_mmproj() {
    const std::string base = "/tmp/luna_testes_mmproj";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);

    // mmproj válido (lfm2): o validador aceita.
    escreve_mmproj_minimo(base + "/bom.gguf", "lfm2", false);
    GgufFile g;
    CHECA(g.load(base + "/bom.gguf"));
    CHECA(is_mmproj_file(g));
    MmprojInfo info;
    std::string err;
    CHECA(load_mmproj(g, base + "/bom.gguf", info, err));
    CHECA(info.valid);
    CHECA(info.problems.empty());
    CHECA(info.projector_type == "lfm2");
    CHECA(info.llm_family == "lfm2");
    CHECA(info.encoder.find("SigLIP") != std::string::npos);
    CHECA(info.has_vision_encoder && !info.has_text_encoder);
    CHECA(info.vision.block_count == 2 && info.vision.embedding_length == 64);
    CHECA(info.vision.patch_size == 4 && info.vision.image_size == 16);
    CHECA(info.vision.projection_dim == 64 && info.vision.scale_factor == 2);
    CHECA(info.vision.image_mean.size() == 3 && info.vision.image_std.size() == 3);
    // Tokens: imagem 16x16, patch 4 -> 16 patches, unshuffle x2 -> 4.
    CHECA(info.image_tokens_default() == 4);
    CHECA(info.image_tokens(32, 16) == 8);
    CHECA(info.image_tokens(3, 3) == -1);  // menor que um patch
    CHECA(info.file_bytes > 0);

    // Compatibilidade do par: lfm2 + hidden 64 ok; hidden errado e
    // família errada são recusados com o motivo em pt-BR.
    CHECA(mmproj_compat(info, "lfm2", 64).empty());
    CHECA(mmproj_compat(info, "lfm2.5", 64).empty());
    std::string c1 = mmproj_compat(info, "lfm2", 1024);
    CHECA(!c1.empty() && c1.find("nao bate") != std::string::npos);
    std::string c2 = mmproj_compat(info, "qwen2", 64);
    CHECA(!c2.empty() && c2.find("incompativel") != std::string::npos);
    // Sem hidden para conferir: só a família é checada.
    CHECA(mmproj_compat(info, "lfm2", 0).empty());

    // Outro tipo conhecido: qwen2vl_merger espera qwen2.
    escreve_mmproj_minimo(base + "/qwen.gguf", "qwen2vl_merger", false);
    MmprojInfo iq;
    CHECA(load_mmproj(base + "/qwen.gguf", iq, err));
    CHECA(iq.valid && iq.llm_family == "qwen2");
    CHECA(mmproj_compat(iq, "qwen2", 64).empty());
    CHECA(!mmproj_compat(iq, "lfm2", 64).empty());

    // mmproj inválido: tipo desconhecido + camada faltando -> recusado.
    escreve_mmproj_minimo(base + "/ruim.gguf", "lfm2", true);
    MmprojInfo ir;
    CHECA(load_mmproj(base + "/ruim.gguf", ir, err));
    CHECA(!ir.valid);
    CHECA(!ir.problems.empty());
    bool achou = false;
    for (auto& p : ir.problems) if (p.find("desconhecido") != std::string::npos || p.find("incompleta") != std::string::npos) achou = true;
    CHECA(achou);
    CHECA(!mmproj_compat(ir, "lfm2", 64).empty());

    // 1.4.3 — formato REAL do mmproj do LFM2.5-VL-1.6B (o que o
    // usuário viu no Termux): v.patch_embd.weight GGUF
    // [16, 16, 3, 1152] (patch 16, 3 canais, hidden 1152),
    // projection_dim 2048, metadados embedding_length 1152,
    // patch 16, imagem 256, FF 4304, 16 heads, scale x2. O
    // validador antigo marcava esse arquivo como INVÁLIDO com
    // 3 problemas falsos; agora tem que validar OK. O rótulo do
    // encoder também tem que ser o certo (SigLIP2 NaFlex, 27
    // camadas, hidden 1152 — não 12/768, que era o SigLIP2-B).
    // (block_count=2 aqui é do fixture mínimo, não do modelo
    // real, que tem 27 camadas; o que se testa são as dims do
    // patch_embd, a saída do projetor e os metadados.)
    escreve_mmproj_minimo(base + "/lfm25-real.gguf", "lfm2", false,
                          {16, 16, 3, 1152}, {128, 2048},
                          1152, 16, 256, 2048, 4304, 16);
    MmprojInfo il;
    CHECA(load_mmproj(base + "/lfm25-real.gguf", il, err));
    CHECA(il.valid);
    CHECA(il.problems.empty());
    CHECA(il.vision.embedding_length == 1152 && il.vision.patch_size == 16);
    CHECA(il.vision.projection_dim == 2048);
    CHECA(il.encoder.find("1152") != std::string::npos);
    CHECA(il.encoder.find("27") != std::string::npos);
    CHECA(mmproj_compat(il, "lfm2", 2048).empty());
    // Tokens do LFM2.5-VL real: imagem 256, patch 16 -> 256
    // patches, unshuffle x2 -> 64 tokens.
    CHECA(il.image_tokens_default() == 64);

    // 1.4.3 — a ordem ANTIGA (PyTorch) tem que continuar sendo
    // recusada: patch_embd [64, 3, 4, 4] não é formato GGUF.
    escreve_mmproj_minimo(base + "/patch-ordem-antiga.gguf", "lfm2", false,
                          {64, 3, 4, 4}, {128, 64});
    MmprojInfo io;
    CHECA(load_mmproj(base + "/patch-ordem-antiga.gguf", io, err));
    CHECA(!io.valid);
    bool achou_patch = false;
    for (auto& p : io.problems) if (p.find("patch_embd") != std::string::npos) achou_patch = true;
    CHECA(achou_patch);
    // Saída do projetor na ordem antiga também é recusada:
    // mm.2 GGUF [64, 128] tem saída dims[1] = 128, não 64.
    escreve_mmproj_minimo(base + "/mm2-ordem-antiga.gguf", "lfm2", false,
                          {4, 4, 3, 64}, {64, 128});
    MmprojInfo im;
    CHECA(load_mmproj(base + "/mm2-ordem-antiga.gguf", im, err));
    CHECA(!im.valid);
    bool achou_mm = false;
    for (auto& p : im.problems) if (p.find("projetor") != std::string::npos) achou_mm = true;
    CHECA(achou_mm);

    // Arquivo que não é mmproj: arch gpt2 -> load_mmproj devolve false.
    escreve_gguf_minimo(base + "/nao-mmproj.gguf", "gpt2");
    MmprojInfo in;
    CHECA(!load_mmproj(base + "/nao-mmproj.gguf", in, err));
    CHECA(!err.empty());
    // Arquivo inexistente.
    MmprojInfo ix;
    CHECA(!load_mmproj(base + "/nao-existe.gguf", ix, err));

    // Cabeçalho de imagem: PPM e PNG (só dimensões, sem pixels).
    {
        std::ofstream f(base + "/foto.ppm", std::ios::binary);
        f << "P6\n4 3\n255\n";
        std::vector<char> px(4 * 3 * 3, 0);
        f.write(px.data(), (std::streamsize)px.size());
    }
    int w = 0, h = 0;
    std::string fmt;
    CHECA(read_image_size(base + "/foto.ppm", w, h, fmt, err));
    CHECA(w == 4 && h == 3 && fmt == "PPM");
    {
        std::ofstream f(base + "/foto.png", std::ios::binary);
        unsigned char png[29] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                                 0, 0, 0, 13, 'I', 'H', 'D', 'R',
                                 0, 0, 0, 10,  // largura 10
                                 0, 0, 0, 20,  // altura 20
                                 8, 2, 0, 0, 0};
        f.write((const char*)png, 29);
    }
    CHECA(read_image_size(base + "/foto.png", w, h, fmt, err));
    CHECA(w == 10 && h == 20 && fmt == "PNG");
    CHECA(!read_image_size(base + "/nao-existe.png", w, h, fmt, err));
    { std::ofstream f(base + "/lixo.bin", std::ios::binary); f << "nada aqui"; }
    CHECA(!read_image_size(base + "/lixo.bin", w, h, fmt, err));

    fs::remove_all(base, ec);
}

static void teste_gguf_corrompido() {
    // Arquivo truncado / lixo: load() devolve false, não derruba nada.
    {
        FILE* f = std::fopen("/tmp/luna_testes_lixo.gguf", "wb");
        std::fwrite("isto nao e um gguf nem de longe", 1, 30, f);
        std::fclose(f);
    }
    GgufFile g;
    CHECA(!g.load("/tmp/luna_testes_lixo.gguf"));
    CHECA(!g.load("/tmp/luna_testes_inexistente.gguf"));
    // Arquivo vazio
    {
        FILE* f = std::fopen("/tmp/luna_testes_vazio.gguf", "wb");
        std::fclose(f);
    }
    CHECA(!g.load("/tmp/luna_testes_vazio.gguf"));
    // Magic certo, mas diz que tem 1 metadado e o arquivo acaba ali
    {
        FILE* f = std::fopen("/tmp/luna_testes_cortado.gguf", "wb");
        unsigned char h[24] = {'G', 'G', 'U', 'F', 3, 0, 0, 0,
                               0, 0, 0, 0, 0, 0, 0, 0,  // tensor_count = 0
                               1, 0, 0, 0, 0, 0, 0, 0}; // metadata_count = 1 (não existe)
        std::fwrite(h, 1, 24, f);
        std::fclose(f);
    }
    CHECA(!g.load("/tmp/luna_testes_cortado.gguf"));
}

int main() {
    teste_row_bytes();
    teste_dequant_cauda();
    teste_quantizacoes();
    teste_fp16();
    teste_tokenizer_char();
    teste_tokenizer_bpe_fallback();
    teste_sampler();
    teste_brain();
    teste_familias();
    teste_scan_selecao();
    teste_mmproj();
    teste_gguf_corrompido();
    if (falhas) {
        std::printf("\n%d teste(s) FALHARAM\n", falhas);
        return 1;
    }
    std::printf("\ntodos os testes passaram\n");
    return 0;
}
