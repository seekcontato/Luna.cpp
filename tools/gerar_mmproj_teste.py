#!/usr/bin/env python3
"""Gera um mmproj GGUF sintético pequeno, no formato que o luna valida.

É um projetor de visão "de brinquedo": torre ViT com 2 camadas,
hidden 64, patch 4, imagem 16x16, FF 128, 2 heads, projetor MLP
de 2 camadas (mm.input_norm + mm.1 + mm.2, tipo LFM2, com
pixel-unshuffle x2). Os pesos são zeros (F32) — o arquivo serve
para testar o VALIDADOR do luna (luna mmproj / luna describe),
não para ver imagem de verdade: nenhum encoder roda sobre ele.

Uso:
  python3 tools/gerar_mmproj_teste.py [--saida /tmp/mmproj-teste.gguf]
                                      [--projetor lfm2|qwen2vl_merger|gemma3|desconhecido]
                                      [--ruim]

  --ruim gera um arquivo inválido de propósito (tipo de projetor
  desconhecido e camadas do encoder faltando): o `luna mmproj`
  deve RECUSAR com o motivo em pt-BR.
  --fill F preenche os pesos com um padrão determinístico
  (F * ((i % 7) + 1)) em vez de zeros: com pesos zerados, qualquer
  imagem gera os mesmos embeddings; com --fill, imagens diferentes
  geram embeddings diferentes (é o que o teste de visão verifica).
  --sem-norm gera o mmproj SEM mm.input_norm.weight, como o mmproj
  oficial do LFM2.5-VL-450M (a norma de entrada do projetor é
  opcional — o encoder pula a normalização nesse caso).
"""
import argparse
import struct
import sys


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


def _meta_bool(buf, key, value):
    _str(buf, key)
    buf += struct.pack("<I", 7) + struct.pack("<B", 1 if value else 0)


def _meta_array_f32(buf, key, values):
    _str(buf, key)
    buf += struct.pack("<I", 9)  # Array
    buf += struct.pack("<I", 6)  # elemento: F32
    buf += struct.pack("<Q", len(values))
    for v in values:
        buf += struct.pack("<f", v)


EMB = 64
PATCH = 4
IMG = 16
FF = 128
HEADS = 2
LAYERS = 2
PROJ_HIDDEN = 128
LLM_HIDDEN = 64  # saida do projetor (mm.2) = hidden do LLM de teste


def gerar(saida, projetor="lfm2", ruim=False, llm_hidden=LLM_HIDDEN, fill=0.0, sem_norm=False):
    # --sem-norm (1.5.3): gera o mmproj SEM mm.input_norm.weight,
    # como o mmproj OFICIAL do LFM2.5-VL-450M (201 tensores: só
    # mm.1/mm.2 no projetor). A norma de entrada do projetor é
    # opcional no llama.cpp — o encoder pula a normalização.
    # ATENÇÃO (1.4.3): as dims aqui são as dims GGUF, ou seja, o
    # REVERSO da ordem PyTorch. Um linear PyTorch [saida, entrada]
    # vira GGUF [entrada, saida]; uma conv PyTorch
    # [saida, canais, altura, largura] vira GGUF
    # [largura, altura, canais, saida]. O gerador antigo escrevia na
    # ordem PyTorch e o validador antigo lia nessa ordem — os dois
    # erravam juntos e o mmproj real do LFM2.5-VL-1.6B
    # (v.patch_embd.weight GGUF [16, 16, 3, 1152]) era marcado
    # como INVÁLIDO. Aqui as dims já saem na ordem GGUF correta.
    tensores = []  # (nome, dims GGUF)
    tensores.append(("v.patch_embd.weight", [PATCH, PATCH, 3, EMB]))
    tensores.append(("v.patch_embd.bias", [EMB]))
    tensores.append(("v.position_embd.weight", [EMB, (IMG // PATCH) ** 2]))
    camadas = LAYERS if not ruim else 1  # --ruim: falta a camada 1
    for i in range(camadas):
        p = f"v.blk.{i}."
        tensores.append((p + "attn_q.weight", [EMB, EMB]))
        tensores.append((p + "attn_k.weight", [EMB, EMB]))
        tensores.append((p + "attn_v.weight", [EMB, EMB]))
        tensores.append((p + "attn_out.weight", [EMB, EMB]))
        tensores.append((p + "ln1.weight", [EMB]))
        tensores.append((p + "ln2.weight", [EMB]))
        tensores.append((p + "ffn_up.weight", [EMB, FF]))
        tensores.append((p + "ffn_down.weight", [FF, EMB]))
    tensores.append(("v.post_ln.weight", [EMB]))
    # Projetor LFM2: pixel-unshuffle x2 -> 64*4 = 256 entradas.
    # A norma de entrada é opcional (1.5.3): o mmproj oficial do
    # LFM2.5-VL-450M não tem mm.input_norm.weight.
    if not sem_norm:
        tensores.append(("mm.input_norm.weight", [EMB * 4]))
    tensores.append(("mm.1.weight", [EMB * 4, PROJ_HIDDEN]))
    tensores.append(("mm.1.bias", [PROJ_HIDDEN]))
    tensores.append(("mm.2.weight", [PROJ_HIDDEN, llm_hidden]))
    tensores.append(("mm.2.bias", [llm_hidden]))

    meta = bytearray()
    _meta_str(meta, "general.architecture", "clip")
    _meta_str(meta, "general.name", "mmproj-teste")
    _meta_str(meta, "clip.projector_type", "coisa-inexistente" if ruim else projetor)
    _meta_bool(meta, "clip.has_vision_encoder", True)
    _meta_bool(meta, "clip.has_text_encoder", False)
    _meta_bool(meta, "clip.use_gelu", True)
    _meta_u32(meta, "clip.vision.block_count", LAYERS)
    _meta_u32(meta, "clip.vision.embedding_length", EMB)
    _meta_u32(meta, "clip.vision.feed_forward_length", FF)
    _meta_u32(meta, "clip.vision.attention.head_count", HEADS)
    _meta_u32(meta, "clip.vision.patch_size", PATCH)
    _meta_u32(meta, "clip.vision.image_size", IMG)
    _meta_u32(meta, "clip.vision.projection_dim", llm_hidden)
    _meta_u32(meta, "clip.vision.projector.scale_factor", 2)
    _meta_f32(meta, "clip.vision.attention.layer_norm_epsilon", 1e-5)
    _meta_array_f32(meta, "clip.vision.image_mean", [0.5, 0.5, 0.5])
    _meta_array_f32(meta, "clip.vision.image_std", [0.5, 0.5, 0.5])
    # Tiling do LFM2.5-VL (1.5.1): total_factor do sintético é 8
    # (patch 4 x scale 2), então 64 tokens = 4096 px e 256 = 16384 px.
    _meta_u32(meta, "clip.vision.preproc_min_tiles", 2)
    _meta_u32(meta, "clip.vision.preproc_max_tiles", 10)
    _meta_u32(meta, "clip.vision.preproc_tile_size", 512)
    _meta_f32(meta, "clip.vision.preproc_max_pixels_tolerance", 2.0)
    _meta_u32(meta, "clip.vision.image_min_pixels", 4096)
    _meta_u32(meta, "clip.vision.image_max_pixels", 16384)
    n_meta = 23

    infos = bytearray()
    offset = 0
    offsets = []
    for nome, dims in tensores:
        n = 1
        for d in dims:
            n *= d
        raw_len = 4 * n  # F32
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
    for (nome, dims), off in zip(tensores, offsets):
        n = 1
        for d in dims:
            n *= d
        pos = len(corpo) + off
        if len(dados) < pos:
            dados += b"\x00" * (pos - len(dados))
        if fill > 0:
            dados += struct.pack("<%df" % n, *[fill * ((i % 7) + 1) for i in range(n)])
        else:
            dados += b"\x00" * (4 * n)

    with open(saida, "wb") as f:
        f.write(bytes(dados))
    return len(dados), len(tensores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saida", default="/tmp/mmproj-teste.gguf")
    ap.add_argument("--projetor", default="lfm2",
                    choices=["lfm2", "qwen2vl_merger", "gemma3", "desconhecido"])
    ap.add_argument("--ruim", action="store_true",
                    help="gera um mmproj invalido de proposito")
    ap.add_argument("--llm-hidden", type=int, default=LLM_HIDDEN,
                    help="hidden do LLM com o qual o projetor e compativel (padrao: 64)")
    ap.add_argument("--fill", type=float, default=0.0,
                    help="preenche os pesos com fill*((i%%7)+1) em vez de zeros (padrao: 0 = zeros)")
    ap.add_argument("--sem-norm", action="store_true",
                    help="gera sem mm.input_norm.weight, como o mmproj oficial do LFM2.5-VL-450M")
    args = ap.parse_args()
    projetor = "tipo-xyz" if args.projetor == "desconhecido" else args.projetor
    tamanho, n_tensores = gerar(args.saida, projetor, args.ruim, args.llm_hidden, args.fill, args.sem_norm)
    print(f"mmproj de teste gerado: {args.saida}")
    print(f"  projetor: {projetor} | ruim: {args.ruim} | fill: {args.fill}")
    print(f"  tamanho: {tamanho} bytes | tensores: {n_tensores} | "
          f"encoder: {LAYERS} camadas, hidden {EMB}, patch {PATCH}, imagem {IMG}")
    if args.fill > 0:
        print(f"  pesos com fill {args.fill} (padrao deterministico): imagens diferentes geram embeddings diferentes.")
    else:
        print("  pesos zerados (F32): serve para validar, nao para ver imagem.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
