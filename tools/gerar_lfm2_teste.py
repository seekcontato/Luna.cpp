#!/usr/bin/env python3
"""Gera um LFM2 GGUF mínimo de teste (2 camadas, hidden 64, vocab por
caractere), no formato que o backend lfm2 do luna carrega.

Camada 0 é de ATENÇÃO (para o backend inferir head_dim=32 de
blk.0.attn_q.weight) e a camada 1 é de ShortConv — assim o arquivo
exercita os dois tipos de camada do LFM2. Tokenizer por caractere
(sem merges), com os especiais do template ChatML do LFM2.5-VL
(<|startoftext|>, <|im_start|>, <|im_end|>, <image>).

Os pesos são aleatórios (semente fixa) e o modelo NÃO foi treinado:
a geração sai sem sentido. O objetivo é testar o caminho completo
da visão — `luna describe` com este LLM + o mmproj sintético de
tools/gerar_mmproj_teste.py (com --llm-hidden 64) — sem precisar
de um modelo real nem de torch.

Uso:
  python3 tools/gerar_lfm2_teste.py [--saida /tmp/lfm2-teste.gguf]
"""
import argparse
import random
import struct
import sys

HIDDEN = 64
FF = 128
HEADS = 2
HD = 32
LAYERS = 2

ESPECIAIS = ["<|startoftext|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>",
             "<image>", "<|image_start|>", "<|image_end|>", "<|img_thumbnail|>",
             "<think>", "</think>"]
# Marcadores de tiling do LFM2.5-VL (1.5.1): <|img_row_R_col_C|> p/ R,C 1..10.
ESPECIAIS += [f"<|img_row_{r}_col_{c}|>" for r in range(1, 11) for c in range(1, 11)]
assert len(set(ESPECIAIS)) == len(ESPECIAIS), "marcador duplicado no vocab de teste"
CARACTERES = list(" \n"
                  "abcdefghijklmnopqrstuvwxyz"
                  "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                  "0123456789"
                  ".,!?;:'\"-()[]%/@#&*+=_<>\\|~`^$"
                  "áéíóúâêôãõçàüÁÉÍÓÚÂÊÔÃÕÇÀÜ")
TOKENS = ESPECIAIS + CARACTERES


def _str(buf, s):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b)) + b


def _meta_str(buf, key, value):
    _str(buf, key)
    buf += struct.pack("<I", 8)
    _str(buf, value)


def _meta_u32(buf, key, value):
    _str(buf, key)
    buf += struct.pack("<I", 4) + struct.pack("<I", value)


def _meta_f32(buf, key, value):
    _str(buf, key)
    buf += struct.pack("<I", 6) + struct.pack("<f", value)


def _meta_array_str(buf, key, values):
    _str(buf, key)
    buf += struct.pack("<I", 9)  # Array
    buf += struct.pack("<I", 8)  # elemento: String
    buf += struct.pack("<Q", len(values))
    for v in values:
        _str(buf, v)


def gerar(saida, semente=42):
    rng = random.Random(semente)
    vocab = len(TOKENS)

    def randn(n, escala=0.02):
        return [rng.gauss(0.0, escala) for _ in range(n)]

    def uns(n):
        return [1.0 + rng.gauss(0.0, 0.01) for _ in range(n)]

    def zeros(n):
        return [0.0] * n

    tensores = []  # (nome, dims GGUF, dados float em ordem de linha)
    tensores.append(("token_embd.weight", [HIDDEN, vocab], randn(HIDDEN * vocab, 0.05)))
    tensores.append(("token_embd_norm.weight", [HIDDEN], uns(HIDDEN)))
    # Camada 0: atenção (Q=64, KV=32: 1 head KV, head_dim 32).
    p = "blk.0."
    tensores.append((p + "attn_norm.weight", [HIDDEN], uns(HIDDEN)))
    tensores.append((p + "attn_q.weight", [HIDDEN, 64], randn(HIDDEN * 64)))
    tensores.append((p + "attn_k.weight", [HIDDEN, 32], randn(HIDDEN * 32)))
    tensores.append((p + "attn_v.weight", [HIDDEN, 32], randn(HIDDEN * 32)))
    tensores.append((p + "attn_output.weight", [64, HIDDEN], randn(64 * HIDDEN)))
    tensores.append((p + "attn_q_norm.weight", [HD], uns(HD)))
    tensores.append((p + "attn_k_norm.weight", [HD], uns(HD)))
    tensores.append((p + "ffn_norm.weight", [HIDDEN], uns(HIDDEN)))
    tensores.append((p + "ffn_gate.weight", [HIDDEN, FF], randn(HIDDEN * FF)))
    tensores.append((p + "ffn_up.weight", [HIDDEN, FF], randn(HIDDEN * FF)))
    tensores.append((p + "ffn_down.weight", [FF, HIDDEN], randn(FF * HIDDEN)))
    # Camada 1: ShortConv (in_proj H->3H, conv H*3, out_proj H->H).
    p = "blk.1."
    tensores.append((p + "attn_norm.weight", [HIDDEN], uns(HIDDEN)))
    tensores.append((p + "shortconv.in_proj.weight", [HIDDEN, 3 * HIDDEN], randn(HIDDEN * 3 * HIDDEN)))
    tensores.append((p + "shortconv.conv.weight", [HIDDEN * 3], randn(HIDDEN * 3)))
    tensores.append((p + "shortconv.out_proj.weight", [HIDDEN, HIDDEN], randn(HIDDEN * HIDDEN)))
    tensores.append((p + "ffn_norm.weight", [HIDDEN], uns(HIDDEN)))
    tensores.append((p + "ffn_gate.weight", [HIDDEN, FF], randn(HIDDEN * FF)))
    tensores.append((p + "ffn_up.weight", [HIDDEN, FF], randn(HIDDEN * FF)))
    tensores.append((p + "ffn_down.weight", [FF, HIDDEN], randn(FF * HIDDEN)))

    meta = bytearray()
    _meta_str(meta, "general.architecture", "lfm2")
    _meta_str(meta, "general.name", "lfm2-teste")
    _meta_u32(meta, "lfm2.block_count", LAYERS)
    _meta_u32(meta, "lfm2.context_length", 512)
    _meta_u32(meta, "lfm2.embedding_length", HIDDEN)
    _meta_u32(meta, "lfm2.feed_forward_length", FF)
    _meta_u32(meta, "lfm2.attention.head_count", HEADS)
    _meta_u32(meta, "lfm2.shortconv.l_cache", 3)
    _meta_f32(meta, "lfm2.attention.layer_norm_rms_epsilon", 1e-5)
    _meta_f32(meta, "lfm2.rope.freq_base", 1000000.0)
    _meta_str(meta, "tokenizer.ggml.model", "llama")
    _meta_array_str(meta, "tokenizer.ggml.tokens", TOKENS)
    _meta_array_str(meta, "tokenizer.ggml.merges", [])
    _meta_u32(meta, "tokenizer.ggml.bos_token_id", 0)
    _meta_u32(meta, "tokenizer.ggml.eos_token_id", 1)
    n_meta = 15

    infos = bytearray()
    offset = 0
    offsets = []
    for nome, dims, dados in tensores:
        n = 1
        for d in dims:
            n *= d
        raw_len = 4 * n
        if offset % 32:
            offset += 32 - (offset % 32)
        offsets.append(offset)
        offset += raw_len
        _str(infos, nome)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", 0)  # F32
        infos += struct.pack("<Q", offsets[-1])

    cabecalho = struct.pack("<IIQQ", 0x46554747, 3, len(tensores), n_meta)
    corpo = cabecalho + bytes(meta) + bytes(infos)
    if len(corpo) % 32:
        corpo += b"\x00" * (32 - (len(corpo) % 32))
    dados = bytearray(corpo)
    for (nome, dims, vals), off in zip(tensores, offsets):
        pos = len(corpo) + off
        if len(dados) < pos:
            dados += b"\x00" * (pos - len(dados))
        dados += struct.pack("<%df" % len(vals), *vals)

    with open(saida, "wb") as f:
        f.write(bytes(dados))
    return len(dados), len(tensores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saida", default="/tmp/lfm2-teste.gguf")
    args = ap.parse_args()
    if len(set(TOKENS)) != len(TOKENS):
        print("erro: vocab com tokens duplicados", file=sys.stderr)
        return 1
    tamanho, n_tensores = gerar(args.saida)
    print(f"LFM2 de teste gerado: {args.saida}")
    print(f"  tamanho: {tamanho} bytes | tensores: {n_tensores} | "
          f"vocab: {len(TOKENS)} tokens | camadas: {LAYERS} (1 attn + 1 conv), hidden {HIDDEN}")
    print("  pesos aleatorios (semente 42): serve para testar o caminho, nao para gerar texto bom.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
