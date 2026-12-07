# MELHORIAS — luna-lite 1.1.0 (2026-12-05)

Revisão completa de correção e robustez do projeto enviado pelo Sergio
(`luna.cpp-base_1_5ype.zip`, luna-lite). Origem intacta — o zip original
não foi alterado. Esta pasta é a versão corrigida/melhorada.

A proposta não mudou: runtime leve de inferência LLM em C++20, sem
dependências externas de ML, rodando `.gguf` no PC e no Android
(Termux). Nada aqui adiciona dependência nova, nem muda o formato dos
arquivos, do cérebro ou da API do servidor.

## Resumo em uma frase

Antes, vários erros só apareciam como texto errado, silêncio ou crash
(arquivo GGUF corrompido, tokenizer que apagava acentos, modelo com
configuração inválida, prompt maior que a janela). Agora, cada um deles
é validado na carga, com mensagem clara em português, e o caminho do
MiniGPT (GPT-2 pequeno, por caractere, contexto 128) foi testado de
ponta a ponta com um GGUF gerado para isso.

---

## 1. Correções de bugs

### 1.1 `ggml_row_bytes` truncava linhas quantizadas — `src/quant.cpp`
**O bug.** A função fazia `(n / bloco) * tamanho_do_bloco` (divisão
inteira). Com `n = 384` e Q4_K (bloco 256), devolvia 144 bytes em vez
de 288 — o matmul lia só metade da linha do peso e o resultado saía
errado, sem nenhum aviso. Atinge qualquer modelo cuja dimensão não
seja múltiplo do bloco de quantização (o MiniGPT tem hidden 384).
**A correção.** Arredondamento para cima: `ceil(n/bloco) * tamanho`.
Para modelos normais (dimensão múltipla do bloco) o resultado é
idêntico ao anterior.
**Teste.** `tests/teste_unidade.cpp`: Q4_K/384 = 288, Q4_K/257 = 288,
Q4_0/100 = 72.

### 1.2 Dequantização escrevia além do fim com `n` fora do múltiplo — `src/quant.cpp`
**O bug.** `dequant_q4_0/q5_0/q8_0/q4_K/q5_K/q6_K` escreviam `n`
elementos assumindo `n` múltiplo do bloco. Com `n` quebrado, escreviam
além do buffer de destino (estouro de heap).
**A correção.** Todas passam a escrever só até `n` (a cauda usa um
bloco temporário ou guarda por índice). Testado com `n = 40` em Q4_0
e Q8_0.

### 1.3 Parser GGUF aceitava arquivo corrompido e lia fora do mmap — `src/gguf.cpp`
**O que faltava.**
- O cabeçalho (magic/versão/contagens) era lido sem checar se havia
  bytes suficientes.
- Array aninhado (`Array` de `Array`) recursava sem limite — um
  arquivo malicioso estourava a pilha.
- `reserve(n)` de um array usava a contagem do arquivo sem teto —
  um arquivo pequeno podia pedir gigabytes de alocação.
- Tensores não eram validados: dimensão zero, produto de dimensões
  com overflow, tipo desconhecido e dados além do fim do arquivo
  passavam batido; o backend lia fora do mmap na primeira inferência
  (SIGBUS / lixo).
- `get_int`/`get_float` liam metadado booleano como número (`true` = 1).
- O campo `TensorInfo::n_bytes` nunca era preenchido.
**A correção.** Cabeçalho com `need()`; array aninhado rejeitado;
contagem de array limitada aos bytes restantes; validação de tensor
(dimensão > 0, sem overflow, tipo conhecido, `offset + n_bytes` dentro
do arquivo); `n_bytes` calculado e usado; booleano não é mais lido
como número.
**Um bug meu, encontrado nos testes:** a primeira versão do cálculo
de `n_bytes` usava `n_elements` como número de linhas para tensores
1-D (biases) e recusava GGUFs legítimos. Corrigido (linhas = 1 para
1-D) e validado com o GGUF de teste, que tem 77 tensores incluindo
biases 1-D.

### 1.4 Tokenizer apagava acentos em português — `src/tokenizer.cpp`
**O bug (o mais importante para o projeto).** Dois problemas:
1. `pre_tokenize()` usava `std::isalpha()/isdigit()` sobre bytes crus
   de UTF-8. "ção" era quebrada em pedaços e o BPE não remontava o
   caractere.
2. Não havia modo por caractere. O MiniGPT tem vocab por caractere
   (113 caracteres, sem merges), mas o `bpe()` convertia cada byte
   para o "byte unicode" do GPT-2 (`ç` virava `Ã` + `§`), que não
   existia no vocab — e o `encode()` descartava esses pedaços **em
   silêncio**. É o mesmo mecanismo do erro do Colab
   ("Token 'Â' out of vocabulary"), do lado de quem lê o modelo.
**A correção.**
- Modo por caractere: se o GGUF não traz merges, o tokenizer codifica
  um id por codepoint UTF-8 e decodifica o token como o próprio
  caractere. "ação" vira a-ç-ã-o, sem perda.
- `pre_tokenize()`: bytes >= 0x80 nunca quebram a palavra; a
  fronteira letra/dígito só usa ASCII.
- Validação de merges na carga: merges que produzem token fora do
  vocab são avisados no stderr com exemplos; o `bpe()` desfaz o merge
  em bytes individuais em vez de descartar o texto.
- Contador de descartes: `dropped_tokens()` (e `reset_dropped()`)
  mostra quantos pedaços foram perdidos na codificação — antes era
  zero visibilidade. O comando `validate` usa isso.
- `init_maps()` agora usa `std::call_once` (antes, um `bool` global
  sem sincronização).
- Tokens duplicados no vocab são avisados (ficava o último, agora
  fica o primeiro, com aviso).

### 1.5 Sampler usava ids especiais de outros modelos — `src/sampler.cpp`, `include/luna/sampler.h`
**O bug.** `is_special()` isentava da penalidade de repetição os ids
0–2 (SmolLM2), 151643/151645 (Qwen) e 128000–128009 (Llama) para
**todo** modelo. Num vocab pequeno como o do MiniGPT (101–113
tokens), os ids 0–2 são caracteres comuns (`\n`, espaço, …) e a
isenção mudava o comportamento da geração à toa.
**A correção.** Em vocabs ≤ 1000, só `bos`/`eos` do próprio GGUF são
especiais (passados pelo motor via `set_special_ids()`). Nos vocabs
grandes, os ids fixos continuam valendo.
**Outros guardas no sampler:** `n <= 0` ou logits curtos devolvem 0
em vez de ler `logits[0]` fora do vetor; `top_p`/`min_p`/`top_k`/
`repeat_penalty`/`repeat_last_n` fora da faixa são travados em valores
seguros; temperatura minúscula positiva é travada em 0,05 (abaixo
disso o softmax ia para `inf`/`NaN`); soma do softmax inválida cai
para argmax.

### 1.6 Backend GPT-2 aceitava qualquer configuração e lia fora do KV cache — `src/backends/gpt2/`
**O que faltava.**
- `n_heads = 0` dividia por zero em `head_dim`; `hidden <= 0`,
  `vocab <= 0`, `ctx <= 0` alocavam buffers vazios e o modelo
  "rodava" gerando lixo.
- Camada sem `attn_qkv`/`ffn_up`/`ffn_down` passava batido: o forward
  somava zeros e gerava texto aleatório sem erro.
- `forward(token, pos)` sem guarda: `pos >= ctx` escrevia fora do
  KV cache e `tid >= vocab` lia fora do embedding (estouro de heap).
- `reset()` varria o KV cache inteiro a cada `/clear`.
- `forward()` alocava vários `std::vector` por camada e por token.
- Não havia `forward_batch()`: o prefill calculava a cabeça de
  projeção (`vocab × hidden`) em **todos** os tokens do prompt.
**A correção.** Validação de configuração na carga (camadas 1–128,
heads ≥ 1, hidden múltiplo de heads, vocab 2–1M, FF 1–65536, ctx
1–32768, `position_embd` com hidden compatível); tensores essenciais
obrigatórios por camada, com a lista dos que faltam e a dica de
exportar com `attn_qkv` fundido; KV cache com checagem de overflow e
teto de 512M de floats; guarda de `tid`/`pos` (aviso uma vez só, não
a cada token); `reset()` sem varredura (a atenção só lê `t <= pos`,
como o Qwen2 já fazia); buffers reutilizados (`pos_emb_`, `ln1_*`,
`ln2_*`, `on_*`); `forward_batch()` que só calcula logits no último
token do lote.
**Guardas equivalentes** (token/posição e `dequant` nulo) foram
adicionados aos forwards de Qwen2, Qwen3, LFM2 e LFM3.

### 1.7 Motor: prompt maior que a janela estourava o contexto — `src/engine.cpp`
**O bug, encontrado rodando o GGUF de teste.** Com contexto 128, o
prompt de sistema completo (~180 caracteres) já era maior que a
janela inteira num tokenizer por caractere. O `rebuild_context`
montava 225 tokens, o prefill tentava processá-los num KV de 128 e
a geração saía com 0 tokens (logits velhos), depois de cortar a
pergunta do usuário quatro vezes.
**A correção.**
- `context_budget()`: antes era `max(64, min(pedido, max))` — com um
  modelo de ctx 32, o orçamento voltava **maior** que o limite do
  modelo. Agora respeita o limite.
- `prefill()`: nunca processa além de `max_seq_len` do backend.
- `rebuild_context()`: prompt de sistema maior que a janela é cortado
  (com aviso) em vez de estourar o KV.
- `reserve_for()`: de `budget/3 + 16` para `budget/4 + 8` — com
  budget 128, a reserva era mais da metade da janela.
- `cap` da mensagem do usuário: era `2/3` do espaço livre (a reserva
  já conta a geração); agora é o espaço livre inteiro.
- GPT-2 com ctx ≤ 128: prompt de sistema vazio; com ctx ≤ 256:
  prompt curto ("Voce e <nome>. Responda em portugues…").
- GPT-2: formato de texto cru — `user_chunk` devolve só a mensagem
  (antes, "Usuario:/Assistente:" custava 21 tokens de 128 e saía da
  distribuição do treino, que é texto corrido) e o histórico vira
  `pergunta\nresposta\n`.
- Guarda no loop do `<|im_end|>`: não avança além do limite da janela.
- `load_model_smart()`: recusa backend com vocab/ctx inválido ou
  logits nulo depois da carga.
- O sampler agora recebe `bos`/`eos` do modelo carregado.

### 1.8 SIMD: `layernorm`/`rmsnorm`/`softmax` sem guardas — `src/simd.cpp`
- `softmax_simd(n <= 0)` lia `x[0]` fora do vetor.
- `layernorm_simd` (NEON) lia `b[i]` sem checar se `b` era nulo quando
  `w` existia; `rmsnorm_simd` (NEON e escalar) lia `w[i]` sem checar
  se `w` era nulo (peso ausente = 1, bias ausente = 0, agora).
- `n <= 0` em `rmsnorm`/`layernorm` dividia por zero (`ss / n`).

### 1.9 Servidor HTTP — `src/httpserver.cpp`
- `send_raw()` assumia que `send()` enviava tudo de uma vez: respostas
  grandes (stream de tokens) podiam sair cortadas no meio, sem erro.
  Agora envia em loop até completar ou falhar.
- `Content-Length` sem teto: um corpo gigante era lido sem limite.
  Teto de 4 MB.
- `save_as`/`filename`: só as barras eram removidas — `".."` passava
  e `"outputs/.."` era tentado (falhava por acidente). Agora há
  `sanitize_filename()`: só letras, dígitos, `-`, `_`, `.`, sem
  ponto inicial, teto de 128 caracteres. Testado com
  `"../../etc/passwd"` → salvo como `outputs/etcpasswd`.
- `handle_generate()`: `max_tokens`/`temp` fora da faixa iam direto
  para o motor (travados em 1–4096 e 0–2); a leitura de strings JSON
  passou a usar `luna::json::get_string` (que trata `\uXXXX` — a
  versão local não tratava); o campo `"tokens"` do evento `done`
  era uma estimativa (`tamanho/3`) — agora é a contagem real vinda
  do callback, token a token.
- Removida a função local duplicada `json_get_string` (a versão de
  `jsonlite.h` já fazia o trabalho).

### 1.10 CLI — `src/main.cpp`
- Opção sem valor (`--temp` no fim da linha) virava 0 em silêncio
  (`--temp 0` = guloso, `--max 0` = sem limite prático). Agora avisa
  e mantém o padrão. `--temp` travado em 0–2, `--max` em 1–4096,
  `--port` em 1–65535, `--ctx` em 0–32768.
- Novo comando `luna validate <modelo>` (ver §2.1) e `--help`/`-h`/
  `--version` (antes, `--help` caía no uso com código de erro 1).

### 1.11 Cérebro — `src/brain.cpp`
- `Brain::add()` com importância `NaN`, negativa ou gigante distorcia
  o ranking do BM25 para sempre. Travada em [0, 5].

### 1.12 Limpeza de warnings — `src/backends/*`
- Removida a função morta `tensor_bytes_of()` (Qwen2).
- Parâmetros não usados em `forward_conv`/`forward_attn` (LFM2/LFM3)
  marcados com `(void)`. A compilação com `-Wall -Wextra` agora sai
  com **zero warnings**.
- Observação: `Lfm2Backend::forward_conv()` não usa `pos` nem `l`
  no corpo — o estado do shortconv parece não depender da posição
  passada. Não alterado (ver §5, riscos), só silenciado o warning.

---

## 2. Melhorias

### 2.1 Novo comando `validate`
`./build/luna validate <modelo>` — diagnóstico completo sem gerar
texto: carrega o GGUF, verifica arquitetura suportada, backend,
tensores essenciais e quantização, e faz round-trip do tokenizer com
um texto em português com acentos. Resultado `OK` (código 0) ou
`COM PROBLEMAS` (código 2), listando cada problema.

### 2.2 Suporte a GPT-2 pequeno / MiniGPT (a prioridade do projeto)
- Tokenizer por caractere (merges vazio) com round-trip garantido.
- Backend GPT-2 validado e com `forward_batch()`.
- Motor adaptado para contexto curto (prompt de sistema e formato de
  chat em texto cru).
- `tools/gerar_gguf_teste.py`: gera `models/mini-gpt-teste.gguf`
  (41 MB, 6 camadas, hidden 384, ctx 128, vocab 101 tokens, 77
  tensores F32, pesos aleatórios com semente fixa, sem dependências —
  não precisa de torch). É o GGUF usado nos testes abaixo.
- `tools/exportar_minigpt_para_gguf.py`: exporta o `.pt` treinado
  para GGUF. Valida o tokenizer **antes** de escrever o arquivo e
  falha listando os tokens que faltam (o erro 'Â' do Colab), em vez
  de gerar um GGUF que trava na carga. Infere a configuração dos
  pesos, aceita mapa de nomes (`--mapa`) e aceita o vocab por
  caractere. **Não testado com o checkpoint real** — ele foi perdido
  na desconexão do Colab (ver §5).
- Documentado no README ("GPT-2 pequeno / MiniGPT") o que o backend
  exige e o que não aceita: prefira F32/F16 para o MiniGPT — Q4_K
  com hidden 384 não é múltiplo de 256, então o caminho rápido é
  desativado (o genérico funciona, mais lento).

### 2.3 Testes unitários — `tests/teste_unidade.cpp`
40 verificações, sem modelo e sem rede (ver §4). Ativados por
`cmake -B build -DLUNA_BUILD_TESTS=ON`. Cobrem: `ggml_row_bytes`,
dequantização com cauda, fp16, tokenizer por caractere e BPE com
merge inválido, sampler (guloso, penalidade em vocab pequeno,
logits vazios), cérebro/BM25 (`brain_fold` com acentos, dedup,
busca, esquecer, sanitização de sessão) e GGUF corrompido
(lixo, vazio, truncado, inexistente).

### 2.4 README e organização
- README atualizado (versão 1.1.0, `validate`, GPT-2 pequeno,
  GGUF de teste, testes, estrutura com `tools/` e `tests/`).
- `.gitignore`: acrescentados `outputs/` e `tools/__pycache__/`
  (o `build/` e os `*.gguf` já eram ignorados — o GGUF de teste
  fica na pasta local, mas não entra no git).

---

## 3. O que NÃO foi mudado (e por quê)

- **Arquiteturas suportadas.** Continua Qwen2/2.5, Qwen3, LFM2, LFM3
  e GPT-2. Gemma e Llama continuam fora — seria portar backends
  inteiros, fora do escopo de uma revisão de correção.
- **LFM3 sem GGUF real.** Os nomes de tensor e as chaves de metadata
  do LFM3 continuam como estavam (não confirmados contra um GGUF
  real). Não inventei nomes novos — só adicionei guardas genéricos.
  Ver §5.
- **Cérebro/BM25.** A busca continua lexical (não semântica), como o
  README já diz. Não troquei por embeddings — mudaria a proposta
  (sem dependências) e o formato da memória em disco.
- **Modelo de difusão.** Continua sem "modo difusão", pelo motivo
  que o README já explica: é outra família de modelo, não uma
  configuração.
- **Servidor escutando em `0.0.0.0`.** Continua acessível na rede
  local (é o comportamento documentado do projeto). Quem não quiser
  isso precisa rodar atrás de firewall — não mudei o padrão sem o
  usuário pedir.
- **Thread pool.** Não mexi na lógica de `parallel_for` (o ponteiro
  para o `body` do chamador é um desenho deliberado, documentado no
  código; trocar por cópia mudaria performance e semântica).
- **Nomes de API e formato do GGUF.** Nada foi renomeado; GGUFs
  antigos que já rodavam continuam rodando (as mudanças de
  `ggml_row_bytes` e de validação só alteram casos que antes davam
  resultado errado ou crash).
- **Linguagem dos comentários.** Código e comentários em pt-BR onde
  faz sentido, sem quebrar nomes de API — como pedido.

---

## 4. Como compilar e testar (resultados observados)

Ambiente do teste: Linux x86_64, GCC, `cmake -B build
-DCMAKE_BUILD_TYPE=Release` (com `-DLUNA_BUILD_TESTS=ON` para os
testes). A compilação com `-Wall -Wextra` sai com **zero warnings e
zero erros**.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
cmake --build build -j
./build/luna_testes
./build/luna validate models/mini-gpt-teste.gguf
./build/luna run models/mini-gpt-teste.gguf "Era uma vez" --max 20 --temp 0.8 --no-brain
./build/luna verify models/mini-gpt-teste.gguf
./build/luna bench models/mini-gpt-teste.gguf
```

### 4.1 Testes unitários — passaram (40 verificações, 0 falhas)
```
todos os testes passaram
```
Inclui o aviso esperado do tokenizer no caso de merge inválido
(`1 merge(s) produzem token fora do vocab (ex: 'AB')`) e os erros
esperados do parser GGUF nos arquivos corrompidos.

### 4.2 `validate` — OK
```
GGUF: ok (gpt2, 41.1 MB, 77 tensores, 14 metadados)
arquitetura suportada: sim
backend: ok (mini-gpt-teste, vocab=101, ctx max=128)
tokenizer: modo por caractere, vocab=101, texto de teste -> 82 tokens, 0 descartado(s)
tokenizer: decode == original? SIM
quantizacao: ok (0 tensor(es) sem suporte)
resultado: OK
```

### 4.3 `tokenize` e `about` — OK
`tokenize "Era uma vez um robozinho chamado Elber"`: 38 tokens,
decode idêntico ao original. `about`: 11M parâmetros (10.735.488
valores — bate com os ~10,7M do MiniGPT), F32, vocab 101, contexto
128 (janela ativa 128, treinado p/ 128).

### 4.4 `run` — funciona (texto sem sentido, como esperado)
```
./build/luna run models/mini-gpt-teste.gguf "Era uma vez" --max 15 --temp 0.8 --no-brain
# saída: "âô.;Àl33xG?B;5G" (15 tokens)
[inf] prefill 38 tok em 0.14s (272.9 tok/s) | janela 38/128
```
Os pesos do GGUF de teste são aleatórios e não treinados, então a
geração é gibberish — o teste é do caminho, não da qualidade. Antes
das correções do §1.7, esse mesmo comando gerava **0 tokens** e
cortava a pergunta quatro vezes. Uma execução com `--max 20` gerou
só 2 tokens e parou (o modelo aleatório amostrou EOS cedo) — também
esperado para pesos não treinados.

### 4.5 `verify` — OK (lote == 1 token/vez)
```
tokens       : 24
tempo 1x1    : 0.09s (262.10 tok/s)
tempo lote   : 0.06s (405.70 tok/s)
max |dlogit| : 0   (media 0)
top-1 igual  : SIM
resultado    : OK
```

### 4.6 `bench` — OK
```
threads=4  prefill(1x1) 219.75 tok/s  prefill(lote) 270.40 tok/s  decode 488.14 tok/s
prefill: 0.25s (1x1) -> 0.20s (lote) = 1.2x mais rapido
```
(O ganho do lote é pequeno no MiniGPT porque o vocab é 101 — a
cabeça de projeção é barata. Numa medição anterior, com o mesmo
comando, o lote marcou 0,8x: prompt de 24 tokens é curto demais para
medir com precisão; trate os números como ordem de grandeza, não
como benchmark.)

### 4.7 Servidor web — OK
`serve -m models/mini-gpt-teste.gguf --port 18099`: `/api/identity`
e `/api/models` responderam; `/api/generate` fez streaming ndjson
com 10 tokens e `done` com `"tokens":10` (contagem real, não mais a
estimativa); `/api/save` com `filename="../../etc/passwd"` salvou
em `outputs/etcpasswd` (sanitizado).

### 4.8 Cérebro via CLI — OK
`brain add "meu nome é Sergio"`, `brain search "nome Sergio"`
(encontrou `[1] fato 0.72`), `brain stats` (1 lembrança), `brain
list`, `sessions` — todos com `--brain /tmp/luna_teste_brain`.

### 4.9 Comandos sem modelo / arquivo inválido — OK (código 1, mensagem clara)
`luna models` lista o GGUF de teste; `luna inspect` e `luna
validate` com arquivo inexistente devolvem 1 com "não achei nenhum
modelo…"; `luna inspect` de um arquivo que não é GGUF devolve 1 com
"falha ao carregar GGUF".

---

## 5. O que ainda falta / riscos conhecidos

- **Checkpoint real perdido.** O `mini_gpt_pt_teste.pt` (43,1 MB) só
  existia na sessão do Colab e foi perdido na desconexão de
  2026-12-05, junto com o `mini_gpt_hf` exportado e o clone do
  llama.cpp. O GGUF de teste desta pasta tem pesos aleatórios. Para
  ter o modelo de verdade, é preciso retreinar/rodar o notebook e
  exportar com `tools/exportar_minigpt_para_gguf.py` — o script de
  exportação **não foi testado com um checkpoint real** e o
  mapeamento de nomes dos tensores (`blk.<l>.attn_qkv.weight` etc.)
  assume os nomes do notebook; se o checkpoint usar outros nomes,
  use `--mapa`.
- **Vocab do GGUF de teste é 101, não 113.** O vocab exato de 113
  caracteres do treino original não foi preservado no notebook
  (só existia na sessão). O gerador usa 100 caracteres + EOS e
  valida que o texto de teste cabe nele — o caminho é o mesmo, mas
  os ids não são os do treino original.
- **LFM3 sem validação real.** Nomes de tensor (`attn_head_gate.weight`),
  chaves de metadata e a heurística de alternância SWA/GLOBAL continuam
  sem confirmação contra um GGUF real de LFM3. Rode `luna dump` no
  arquivo real e compare — o README original já avisava isso.
- **LFM2 `forward_conv` não usa `pos`/`l`.** Observado na revisão;
  não alterado porque mexer no shortconv sem um modelo LFM2 para
  testar poderia quebrar o que hoje funciona. Se um LFM2 gerar texto
  estranho em conversas longas, esse é o primeiro lugar a olhar.
- **Quantização Q4_K_M no MiniGPT.** Hidden 384 não é múltiplo de
  256: o caminho rápido desliga e o genérico assume (mais lento).
  Prefira F32/F16 no GGUF do MiniGPT, ou faça padding do hidden
  para 512 na exportação (não implementado — mudaria a arquitetura).
- **RAM livre na VM de teste variou entre ~200 e ~500 MB**
  (o `luna models` chegou a avisar que o modelo de 41 MB estava
  "maior que a RAM livre" por causa da margem de 300 MB). No PC ou
  no celular do usuário isso não deve aparecer; o aviso em si está
  correto para o ambiente em que rodou.
- **Servidor sem autenticação.** `serve` escuta em `0.0.0.0` sem
  senha, como no projeto original — qualquer aparelho na mesma rede
  pode gerar texto e gravar lembranças no cérebro. Não use em rede
  pública.
- **Sem testes com modelos reais grandes.** Qwen2/Qwen3/LFM2/LFM3
  não foram testados aqui porque não há `.gguf` deles nesta pasta
  (`models/` estava vazia). As mudanças neles foram guardas e
  validação — o comportamento com modelos válidos não muda — mas
  rode `luna validate` + `luna verify` em cada modelo real antes de
  confiar.

---

## 6. Modelo real baixado e testado — Qwen2.5-0.5B-Instruct Q4_K_M (2026-12-05)

Baixado a pedido do Sergio para provar que o luna roda um modelo de
verdade, não só o GGUF de teste com pesos aleatórios.

- **Fonte:** Hugging Face, `bartowski/Qwen2.5-0.5B-Instruct-GGUF`
- **Arquivo:** `models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
- **Tamanho:** 397.808.192 bytes (379,4 MB); SHA-256
  `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`
  (igual ao `X-Linked-ETag` do Hugging Face); magic `GGUF` conferido.
- **Validate: OK** — qwen2, 290 tensores, 38 metadados, backend ok
  (vocab 151936, ctx max 2048), tokenizer BPE com 0 tokens
  descartados e decode == original: SIM, quantização ok.
- **About: OK** — Qwen2.5 0.5B Instruct, 24 camadas, 896 dim, 14/2
  heads, FF 4864, KV cache 48,0 MB. (O `about` informa a
  quantização dominante como Q5_0, mesmo o arquivo sendo Q4_K_M —
  detalhe de rotulagem, não afeta a inferência.)
- **Run 1** — "Explique o que é recursão em uma frase, em
  português", `--max 60 --temp 0.7`: 60 tokens em 9,88 s
  (6,08 tok/s). Resposta em português e correta:
  "Recursão envolve repetição ou sucessão de um mesmo bloco de
  instruções dentro da mesma função (ou classe) do Python. Em termos
  mais simples: ela permite executar a programação semelhante ao que
  é feito manualmente, aumentando o tempo e" — cortada no limite de
  60 tokens, no meio da frase.
- **Run 2** — "Era uma vez um robozinho chamado Elber",
  `--max 40 --temp 0.7`: só 6 tokens em 1,38 s, parou no EOS:
  "O que você quer saber?" O modelo instruct interpretou a frase
  como pedido incompleto e pediu esclarecimento — comportamento do
  modelo, não erro do luna. Para continuar a história, o prompt
  precisa pedir isso explicitamente (ex: "continue a história").
- **Limitação do ambiente de teste:** a VM avisou RAM livre entre
  ~335 e ~657 MB contra os 379 MB do modelo — rodou mesmo assim
  (prefill ~7,5 tok/s, decode ~4–6 tok/s), mas num PC/celular com
  mais RAM livre deve rodar mais rápido. O aviso de RAM apertada
  continua correto para este ambiente.
- Com isso, o item "Sem testes com modelos reais grandes" da seção
  5 fica parcialmente superado para o **Qwen2** (testado de ponta a
  ponta com um 0.5B real). Qwen3, LFM2 e LFM3 continuam sem modelo
  real testado aqui.

---

## 7. Suporte por família de modelos locais — versão 1.2.0 (2026-12-05)

Pedido do Sergio: "se o modelo é lfm1 ele tem suporte a todos modelos
da linha 1.x adiante, assim para outros modelos de outras famílias".

### 7.1 O que foi investigado antes de mapear qualquer coisa

Antes de ligar qualquer família nova a um backend existente, foi
verificado se o layout de tensores é o mesmo — mapear errado geraria
lixo ou crash silencioso, que é exatamente o tipo de erro que a 1.1.0
passou a barrar.

- **LFM1 vs LFM2: NÃO é o mesmo layout.** O LFM2 é descrito pela
  própria Liquid AI como uma arquitetura NOVA (híbrido: shortconv com
  gates multiplicativos + GQA); o LFM1-7B foi usado só como teacher na
  destilação do LFM2. Não existe arch `lfm1` no llama.cpp (só `lfm2`,
  `lfm2moe` e `lfm3`). Por isso `lfm1` NÃO foi mapeado para o backend
  `lfm2`.
- **Qwen1 vs Qwen2: NÃO é o mesmo layout.** Qwen1/1.5 usa MHA (não
  GQA), bias nas projeções, LogN + dynamic NTK (não YaRN) e não tem
  sliding window. O backend `qwen2` espera GQA/YaRN. Por isso `qwen`
  (arch do Qwen 1.x) NÃO foi mapeado para o backend `qwen2`.
- **Qwen3.5 (`qwen35`)**: camadas híbridas, outra arquitetura — não é
  "qwen3 versão 5". MoE (`qwen2moe`, `qwen3moe`, `lfm2moe`) e
  vision-language (`qwen2vl`, `qwen3vl`) também têm tensores próprios.

### 7.2 O que foi implementado

- **Tabela central de famílias** em `include/luna/backend.h`
  (`FamilyDef`, `find_family_def()`, `arch_family()`,
  `arch_support()`, `arch_support_message()`,
  `supported_family_names()`, `recognized_family_names()`). Ela é a
  única fonte de verdade sobre "qual arch roda com qual backend".
  Para dar suporte de verdade a uma família reconhecida, basta portar
  o backend e trocar o `backend` dela de `nullptr` para o nome do
  backend nesta tabela — factory, validate, inspect, models e run
  passam a aceitá-la automaticamente.
- **Regra de sub-versão, igual para todas as famílias:** família =
  prefixo + número principal (`lfm1`, `lfm2`, `qwen2`, `qwen3`,
  `gpt2`); qualquer sub-versão com separador (`.`, `_`, `-`) seguido
  só de dígitos cai na mesma família (`lfm1.2`, `lfm2.5`, `qwen2.5`,
  `qwen3.1`, `lfm3.1`, `gpt2.0`...). O luna lê
  `general.architecture` do `.gguf` local e resolve a família — não
  precisa do nome exato do arquivo.
- **Proteções mantidas:** sufixo com letras não casa (`qwen2moe`,
  `qwen2vl`, `lfm2-bidir`) e dígitos colados não casam (`qwen35` não
  é `qwen3`).
- **Famílias reconhecidas mas SEM backend**, com motivo em pt-BR:
  `lfm1`, `qwen` (1.x/1.5), `qwen35`, `qwen2moe`, `qwen3moe`,
  `lfm2moe`, `qwen2vl`, `qwen3vl`, `lfm2-bidir`, `llama`, `llama4`,
  `gemma`, `gemma2`, `gemma3`, `gemma3n`, `phi2`, `phi3`, `gptj`,
  `gptneox`, `mistral3`, `deepseek`, `deepseek2`, `mamba`, `mamba2`.
  `create_backend()` e `is_arch_supported()` nunca devolvem um
  backend de outra família para elas (mudança em `src/factory.cpp`).
- **Novo comando `luna families`**: lista as famílias com backend e
  as reconhecidas sem backend, com o motivo de cada uma.
- **Diagnóstico claro em pt-BR** em `validate`, `inspect`, `models`,
  `tokenize` e `run` (via `load_model_smart` em `src/engine.cpp`):
  ex. `familia 'lfm1' reconhecida (arch 'lfm1'), mas sem backend
  implementado neste build: LFM 1.x: geracao anterior da Liquid AI,
  arquitetura diferente do LFM2...` — em vez do antigo
  "arquitetura 'lfm1' nao suportada" seco, ou de rodar errado.
- **Versão:** 1.1.0 → 1.2.0 (`--version`, README).

### 7.3 Famílias e sub-versões — lista final

| Família | Backend | Sub-versões aceitas (exemplos) |
|---|---|---|
| `qwen2` | sim | `qwen2`, `qwen2.5`, `qwen2.5.1`, `qwen2_5` |
| `qwen3` | sim | `qwen3`, `qwen3.1`, `qwen3.2` |
| `lfm2` | sim | `lfm2`, `lfm2.1`, `lfm2.5` |
| `lfm3` | sim | `lfm3`, `lfm3.1` |
| `gpt2` | sim | `gpt2`, `gpt2.0` (inclui o MiniGPT, por caractere) |
| `lfm1` | não — reconhecida | `lfm1`, `lfm1.0`, `lfm1.2`, `lfm1_0` |
| `qwen` | não — reconhecida | `qwen`, `qwen1`, `qwen1.5` |
| `qwen35`, `qwen2moe`, `qwen3moe`, `lfm2moe`, `qwen2vl`, `qwen3vl`, `lfm2-bidir`, `llama`, `llama4`, `gemma`, `gemma2`, `gemma3`, `gemma3n`, `phi2`, `phi3`, `gptj`, `gptneox`, `mistral3`, `deepseek`, `deepseek2`, `mamba`, `mamba2` | não — reconhecidas | só o nome exato (e sub-versões com separador + dígitos, onde fizer sentido) |

### 7.4 Testes (observados, não inventados)

- **Build do zero** (`rm -rf build`, Release, `-Wall -Wextra`,
  `LUNA_BUILD_TESTS=ON`): 0 erros, 0 warnings.
- **Testes unitários: 122 verificações `ok:`, 0 falhas**
  (`./build/luna_testes`) — a função nova `teste_familias()` cobre
  sub-versões positivas (`qwen2.5`, `lfm1.2`, `qwen1.5`...),
  negativas (`qwen35` ≠ `qwen3`, `qwen2moe` ≠ `qwen2`), status
  (suportada / reconhecida-sem-backend / desconhecida),
  `is_arch_supported()` / `create_backend()` (lfm1 e qwen devolvem
  `nullptr`) e a mensagem em pt-BR.
- **GGUFs sintéticos** (só `general.architecture`, 0 tensores, em
  `/tmp/familias/`, não no repo): `luna inspect` e `luna validate`
  para `lfm1`, `lfm1.2`, `qwen`, `qwen1.5`, `qwen35`, `llama`,
  `gemma3` — todos resolvem a família certa e rejeitam com a mensagem
  clara, exit 1, sem crash. `lfm2.5` e `qwen2.5` sintéticos resolvem
  como suportados (`sim` no inspect/models); o validate deles falha
  depois, no backend, porque o arquivo sintético não tem pesos — é o
  comportamento esperado, não uma regressão.
- **`luna models /tmp/familias`**: lista as 9 archs sintéticas com
  `sim` / `nao (fam. X, sem backend)` corretos.
- **`luna run` com `lfm1` sintético**: exit 1, com a mensagem de
  "sem backend" — sem crash.
- **Sem regressão nos modelos locais reais:**
  - `validate models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`: OK
    (família `qwen2`, 290 tensores, tokenizer BPE, 0 descartados).
  - `validate models/mini-gpt-teste.gguf`: OK (família `gpt2`).
  - `run` Qwen2.5 em português ("Explique recursao em uma frase"):
    20 tokens, 6,45 tok/s, resposta correta em português.
  - `luna families` e `luna models` funcionam como acima.

### 7.5 O que NÃO foi feito e por quê

- **Nenhum backend novo foi implementado** (`lfm1`, `qwen`, `llama`,
  `gemma`, etc.): portar um backend exige o layout de tensores real
  e um GGUF real para validar — sem isso, seria fingir suporte. O
  caminho está documentado: portar o backend e trocar uma linha na
  tabela de famílias.
- **Nenhum modelo grande novo foi baixado**; os GGUFs de teste de
  família são sintéticos e ficaram em `/tmp`, fora do repo.
- **LFM3 continua sem GGUF real para validar** (item antigo, §5);
  Qwen3, LFM2 e LFM3 continuam sem modelo real testado aqui — só o
  Qwen2 foi testado de ponta a ponta com um 0.5B real (§6).

## 8. Todas as quantizações GGML/GGUF — versão 1.3.0 (2026-12-05)

Pedido do Sergio: "Colocar todas quantizacães possíveis". Antes desta
versão o luna só dequantizava 8 tipos (F32, F16, Q4_0, Q5_0, Q8_0,
Q4_K, Q5_K, Q6_K); qualquer modelo com outro tipo — Q4_1, Q2_K, BF16,
IQ4_NL... — era recusado como "sem suporte" sem nem dizer o que
faltava. Agora a lista completa do llama.cpp atual está no projeto:
o que é viável no motor escalar foi implementado; o resto foi
registrado como reconhecido-mas-não-suportado, com o motivo em pt-BR.

### 8.1 Lista completa (llama.cpp master, `ggml.h`, consultado em 2026-12-05)

| Tipo | id | Bloco (bytes/valores) | Bits/peso | Status |
|---|---|---|---|---|
| F32 | 0 | 4 / 1 | 32 | suportado |
| F16 | 1 | 2 / 1 | 16 | suportado |
| Q4_0 | 2 | 18 / 32 | 4,5 | suportado |
| Q4_1 | 3 | 20 / 32 | 5 | suportado |
| Q4_2 | 4 | — | — | removido do ggml |
| Q4_3 | 5 | — | — | removido do ggml |
| Q5_0 | 6 | 22 / 32 | 5,5 | suportado |
| Q5_1 | 7 | 24 / 32 | 6 | suportado |
| Q8_0 | 8 | 34 / 32 | 8,5 | suportado |
| Q8_1 | 9 | 36 / 32 | 9 | suportado |
| Q2_K | 10 | 84 / 256 | 2,625 | suportado |
| Q3_K | 11 | 110 / 256 | 3,4375 | suportado |
| Q4_K | 12 | 144 / 256 | 4,5 | suportado |
| Q5_K | 13 | 176 / 256 | 5,5 | suportado |
| Q6_K | 14 | 210 / 256 | 6,5625 | suportado |
| Q8_K | 15 | 292 / 256 | 9,125 | suportado |
| IQ2_XXS | 16 | 66 / 256 | 2,0625 | sem suporte (grade) |
| IQ2_XS | 17 | 74 / 256 | 2,3125 | sem suporte (grade) |
| IQ3_XXS | 18 | 98 / 256 | 3,0625 | sem suporte (grade) |
| IQ1_S | 19 | 50 / 256 | 1,5625 | sem suporte (grade) |
| IQ4_NL | 20 | 18 / 32 | 4,5 | suportado |
| IQ3_S | 21 | 110 / 256 | 3,4375 | sem suporte (grade) |
| IQ2_S | 22 | 82 / 256 | 2,5625 | sem suporte (grade) |
| IQ4_XS | 23 | 136 / 256 | 4,25 | suportado |
| I8 | 24 | 1 / 1 | 8 | suportado |
| I16 | 25 | 2 / 1 | 16 | suportado |
| I32 | 26 | 4 / 1 | 32 | suportado |
| I64 | 27 | 8 / 1 | 64 | suportado |
| F64 | 28 | 8 / 1 | 64 | suportado |
| IQ1_M | 29 | 56 / 256 | 1,75 | sem suporte (grade) |
| BF16 | 30 | 2 / 1 | 16 | suportado |
| Q4_0_4_4 | 31 | 18 / 32 | 4,5 | sem suporte (GPU) |
| Q4_0_4_8 | 32 | 18 / 32 | 4,5 | sem suporte (GPU) |
| Q4_0_8_8 | 33 | 18 / 32 | 4,5 | sem suporte (GPU) |
| TQ1_0 | 34 | 54 / 256 | 1,6875 | suportado |
| TQ2_0 | 35 | 66 / 256 | 2,0625 | suportado |
| MXFP4 | 39 | 17 / 32 | 4,25 | suportado |
| NVFP4 | 40 | 36 / 64 | 4,5 | suportado |
| Q1_0 | 41 | 18 / 128 | 1,125 | suportado |
| Q2_0 | 42 | 18 / 64 | 2,25 | suportado |
| F8_E4M3 | 43 | 1 / 1 | 8 | suportado |

Os ids 36, 37 e 38 não são atribuídos no ggml atual; os sufixos
`_S`/`_M`/`_L` de nomes como `Q4_K_M` são variantes do mesmo tipo
`Q4_K`, não tipos novos.

### 8.2 O que foi implementado — `src/quant.cpp`, `include/luna/quant.h`

- **Novos dequantizadores (19):** Q4_1, Q5_1, Q8_1, Q2_K, Q3_K, Q8_K,
  BF16, I8, I16, I32, I64, F64, Q1_0, Q2_0, IQ4_NL, IQ4_XS, TQ1_0,
  TQ2_0, MXFP4, NVFP4, F8_E4M3. (Q4_1 e Q5_1 são os `_0` com o mínimo
  `m`; Q8_1 é `qs*d` — o campo `s` é só a soma do bloco, guardada para
  o produto escalar, e não entra no valor; Q8_K usa escala `d` em
  float32, não fp16.)
- **Fontes:** `ggml/src/ggml-quants.c` (as funções
  `dequantize_row_*`) e `ggml/src/ggml-common.h` (layouts de bloco,
  `kvalues_iq4nl`, `kvalues_fp4`). Q8_1, MXFP4 e NVFP4 não têm
  `dequantize_row_*` próprio no ggml — foram conferidos contra os
  quantizadores de referência (`quantize_row_q8_1_ref`,
  `quantize_row_mxfp4_ref`, `quantize_row_nvfp4_ref`) e contra a
  especificação OCP de microscaling (E8M0, UE4M3, E4M3). Detalhe que
  decide o valor: o ggml devolve UE4M3 **vezes 0,5** (para combinar
  com `kvalues_fp4`, que são 2x os valores E2M1) e o MXFP4 usa
  E8M0 "metade" (`0.5 * 2^(e-127)`).
- **Tabela única:** `ggml_type_size`, `ggml_blck_size`,
  `ggml_row_bytes`, `get_dequant` e `ggml_type_name` passam pela mesma
  tabela — um tensor com qualquer um desses tipos é dequantizado
  corretamente ou rejeitado com diagnóstico; nunca lido como outro
  tipo, nunca com bloco errado. Os backends já usavam `get_dequant` /
  `ggml_row_bytes` de forma genérica, então os tipos novos fluem pelo
  `matmul` sem mudar nenhum backend. O caminho rápido (`fastmm`,
  Q4_K/Q5_0/Q8_0/Q6_K) continua igual; os demais usam o caminho
  genérico, mais lento mas correto.
- **Cauda preservada:** todas as funções novas aceitam `n` não
  múltiplo do bloco, sem escrever além de `n` (o ggml assume
  `k % bloco == 0`; o luna não — ver §1.2).
- **Diagnóstico:** nova `ggml_type_unsupported_reason()` (pt-BR).
  O parser (`src/gguf.cpp`) e o carregador (`src/engine.cpp`)
  mostram o nome do tipo e o motivo; o backend GPT-2 também inclui
  o motivo ao recusar o `token_embd`. Exemplo real (modelo sintético
  IQ2_XXS): `IQ2_XXS em 77 tensor(es) -- precisa das tabelas de
  grade (codebooks) do ggml...`.
- **`tools/gerar_gguf_teste.py --tipo <TIPO>`:** gera o MiniGPT de
  teste com os pesos em qualquer tipo (blocos com escala 1.0 e
  quantizadores zerados — valores finitos e válidos, modelo continua
  sem treino). Serve para exercitar parser, validate, backend e run
  com cada tipo novo.

### 8.3 O que ficou sem suporte e por quê

- **IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M (grade):**
  a dequantização depende das tabelas de grade do ggml
  (`iq2xxs_grid`, `iq2xs_grid`, `iq3xxs_grid`, `iq3s_grid`,
  `iq2s_grid`, `iq1s_grid` e `ksigns_iq2xs`) — milhares de constantes
  (só a `iq1s_grid` tem 2048 entradas de 64 bits), construídas a
  partir de outras tabelas de índices (`kgrid_2bit_*`,
  `kgrid_1bit_2048`). Não há cópia local do ggml neste projeto e
  transcrever essas tabelas à mão, pela tela, é erro certo: um dígito
  errado vira dequantização silenciosamente errada. Registrar como
  "sem suporte, com motivo" é o comportamento honesto. Para suportar
  no futuro, o caminho é importar as tabelas de `ggml-common.h`
  direto do código-fonte do llama.cpp (não recriá-las) e rodar os
  testes de vetor conhecido contra o ggml.
- **Q4_0_4_4, Q4_0_4_8, Q4_0_8_8 (GPU):** reordenações de bloco
  específicas de CUDA; o próprio ggml removeu o suporte a elas em
  arquivos GGUF. Mesmo tamanho de bloco do Q4_0 (18 bytes / 32
  valores), só o layout interno muda — por isso o tamanho está na
  tabela e o parser aceita o arquivo, mas o carregador recusa com o
  motivo.
- **Q4_2, Q4_3 (removidos):** existiram no ggml antigo e foram
  removidos; nenhum conversor atual os emite. Ficam no enum só para
  o parser reconhecer o número e recusar com o motivo em vez de
  "tipo desconhecido".
- **Nenhum backend novo, nenhum modelo grande baixado** (mesma regra
  das versões anteriores).

### 8.4 Testes e validação (resultados observados)

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`):
  0 erros, 0 warnings.
- **Testes unitários** (`./build/luna_testes`): **228 verificações,
  0 falhas** (eram 122 na 1.2.0; +106 novas). Para CADA tipo novo:
  tamanho do bloco, valores por bloco, `row_bytes` e um vetor de
  dequantização com valores calculados à mão a partir do ggml
  (ex: Q3_K com as 16 escalas de 6 bits = 33, `dl = 1`; TQ2_0 com
  `qs[0]=0xE4` dando -1, 0, +1, +2; NVFP4 com escala UE4M3 0x40
  dando 1.0; F8_E4M3 com 0x38=1.0 e 0x01=2^-9). Tipos sem suporte:
  tamanho certo, `get_dequant == nullptr` e motivo em pt-BR
  presente. A fonte de cada valor esperado está comentada no teste.
- **GGUFs sintéticos** (`gerar_gguf_teste.py --tipo`, arquivos em
  `/tmp`, apagados depois): `validate` deu **OK nos 19 tipos
  suportados** (Q4_1, Q5_1, Q8_1, Q2_K, Q3_K, Q8_K, BF16, Q1_0,
  Q2_0, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4, F8_E4M3, I8,
  F64, F16) e **recusou com o motivo** IQ2_XXS e Q4_0_4_4.
- **`run` com GGUF sintético Q8_1:** gera 115 tokens sem crash
  (texto sem sentido, como esperado — pesos zerados, sem treino);
  prova que o caminho de inferência funciona com um tipo novo.
- **Sem regressão nos modelos locais reais:**
  - `validate models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`: OK
    (qwen2, 290 tensores, tokenizer BPE, 0 descartados).
  - `validate models/mini-gpt-teste.gguf`: OK (gpt2, 77 tensores).
  - `run` Qwen2.5 em português ("Explique o que é recursão em uma
    frase"): 40 tokens, resposta correta em português.
- **Versão:** `luna-lite 1.3.0` (`--version`, README, esta seção).

## 9. Execução automática por seleção de modelo e busca de modelos — versão 1.4.0 (2026-12-05)

Pedido do Sergio: "Faça ele tem executarão automática por seleção de
modelos e procurar os modelos a luna.cpp tem um comando de execução
que visualizar todos arquivos a procurar por modelos no termux".

### 9.1 Limite de escopo — o scan é SÓ para encontrar modelos

Esclarecimento do Sergio que vale como limite: o scan procura e
encontra modelos (`.gguf`) — nada mais. Ele **não** acessa todos os
diretórios do Android, **não** varre o sistema de arquivos inteiro e
**não** lê outros tipos de arquivo. O que ele faz:

- procura **somente arquivos com extensão `.gguf`**;
- **somente** nestas pastas: `./models/`, pasta atual, `~/models`,
  `~/.luna/models`, `~/Download`, `~/storage/downloads`,
  `/sdcard/Download`, `/storage/emulated/0/Download`, `$LUNA_MODELS_DIR`
  (se definida) e a pasta passada como argumento;
- até **3 níveis** de pasta pra dentro de cada raiz;
- de cada `.gguf` lê **só o cabeçalho** (via mmap, como o `discover_models`
  já fazia): nome, tamanho, arquitetura e suporte — o suficiente para
  mostrar na lista;
- pasta inexistente ou sem permissão é pulada sem travar
  (`skip_permission_denied`, verificação de existência antes de varrer);
- no máximo 1000 arquivos; passado disso, devolve o que achou.

Não é acesso geral ao Android: o scan não abre fotos, áudios,
documentos, mensagens nem nenhuma pasta fora da lista acima.

### 9.2 O que foi implementado

- **Novos comandos** (`src/main.cpp`):
  - `luna scan [pasta...]` — procura `.gguf` nas pastas de modelo e
    lista numerado (nome, tamanho, arquitetura, suporte, caminho).
  - `luna procurar [pasta...]` — alias em pt-BR, mesmo comportamento.
  - `luna auto [-m <modelo>]` — escolhe o modelo e pergunta o que
    você quer; com pergunta digitada, responde uma vez (como `run`);
    com Enter vazio, abre o chat com o modelo escolhido.
  - `luna models --all` / `luna models --scan` — o `models` de sempre,
    mas usando o scan completo. Sem flag, mantém o comportamento
    antigo (só a pasta passada ou `./models/`), para não quebrar
    scripts.
- **Seleção automática** (`run`/`chat` sem modelo): `luna run` sem
  argumentos (ou só com opções) e `luna chat` sem `-m` varrem as
  pastas de modelo, mostram a lista numerada e executam o modelo
  escolhido automaticamente. A escolha aceita o **número** da lista
  ou o **nome parcial** (sem diferenciar maiúsculas/minúsculas).
  Com **1 modelo só**, ele é escolhido direto (com mensagem dizendo
  qual). Sem modelo nenhum, avisa em pt-BR onde colocar os `.gguf`.
- **Núcleo em `src/models.cpp` / `include/luna/models.h`** (reutilizável
  e testável): `default_model_dirs()`, `scan_models(roots, max_depth)`,
  `scan_models_default()` e `select_model_by_input()` (número ou nome
  parcial; ambíguo/nada não resolve, devolve os candidatos). O
  `discover_models()`/`resolve_model_path()` de antes continua igual
  (o `run`/`chat` com nome parcial funciona como sempre).
- **Sem travar em modo não-interativo:** a leitura da escolha usa
  `poll()` com 1 s de espera quando stdin não é terminal — pipe/script
  vazio mostra a lista e sai (código 1), sem ficar esperando entrada
  para sempre. Pipe com dados funciona (ex: `echo "2" | luna run`).
- **`--help` atualizado** com os comandos novos e o limite do scan.
- **Termux documentado no README:** onde colocar os `.gguf`, o fluxo
  `luna scan` → `luna run`/`luna chat` escolhendo pelo número, e as
  pastas de Download do Android (`~/storage/downloads` depois de
  `termux-setup-storage`).

### 9.3 Testes e validação (resultados observados)

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`):
  0 erros, 0 warnings.
- **Testes unitários** (`./build/luna_testes`): **267 verificações,
  0 falhas** (eram 228 na 1.3.0; +39 novas, `teste_scan_selecao()`).
  GGUFs mínimos escritos pelo próprio teste (cabeçalho v3, 0 tensores,
  `general.architecture`): scan em pasta temporária com 4 `.gguf`
  (qwen2, gpt2, llama, corrompido), arquivo `.txt` ignorado, arquivo
  no 4º nível fora do limite, pasta vazia/inexistente sem travar,
  seleção por número (1, 2, 3, fora da lista 0/9/99), por nome parcial
  ("qwen", "BETA", "llama"), ambíguo (".gguf" bate em 4) e nenhum
  ("xyz", vazio), e `resolve_model_path` na pasta de teste.
- **CLI manual (observado):**
  - `luna scan`: acha os 2 modelos (`Qwen2.5-0.5B Q4_K_M`, 379 MB,
    qwen2; `mini-gpt-teste.gguf`, 41 MB, gpt2), ambos suportados.
  - `luna procurar models`: mesmo resultado (alias funciona).
  - `luna models` (sem flag): mesmo comportamento de antes.
  - `luna models --all`: mesmo scan do `luna scan`.
  - `luna scan /tmp/pasta-que-nao-existe`: pasta pulada, sem travar.
  - `printf '2\nEra uma vez\n' | luna run --max 5 --no-brain`:
    escolhe o mini-gpt e gera 5 tokens (sem sentido, esperado —
    pesos aleatórios).
  - `printf 'mini\nEra uma vez\n' | luna auto --max 5 --no-brain`:
    escolha por nome parcial, gera 5 tokens.
  - `printf '2\n/exit\n' | luna chat --no-brain`: abre o chat com o
    mini-gpt e sai com `/exit`.
  - `printf '1\nExplique o que e recursao em uma frase, em portugues\n'
    | luna run --max 20 --no-brain`: escolhe o Qwen2.5 e responde
    corretamente em português ("Recursão é um conceito usado para
    repetir partes de uma expressão ou sequência até...").
  - `printf '' | luna run`: stdin vazio — mostra a lista e sai com
    código 1 em menos de 10 s, sem travar.
- **Sem regressão:** `validate` OK nos dois modelos locais
  (Qwen2.5-0.5B Q4_K_M e mini-gpt-teste.gguf); `run` com nome parcial
  continua funcionando como antes.
- **Versão:** `luna-lite 1.4.0` (`--version`, README, esta seção).

## 10. Pasta "Modelos" do Android na busca padrão — versão 1.4.1 (2026-12-05)

Pedido do Sergio, com prints do celular dele: os modelos dele estão
em `/storage/emulated/0/Modelos` (12 arquivos) e o `luna scan` não
achava porque essa pasta não estava na lista padrão de pastas do
scan. Arquivos lá (pelos prints): `gemma-3n-E2B-it-Q4_K_M.gguf`
(2,59 GB), `LFM2.5-VL-1.6B-Q4_K_M.gguf` (697 MB),
`LFM2.5-VL-450M-Q4_K_M.gguf` (218 MB), `LFM3-1.7B-Q4_K_M.gguf`
(1,02 GB), `LFM3-VL-2B-Q4_K_M.gguf` (1,02 GB), 4 arquivos
`mmproj-*.gguf` (projetores de visão), `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
(379 MB), `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (940 MB) e
`Qwen_Qwen3.5-0.8B-IQ4_XS.gguf` (498 MB).

### 10.1 O que mudou

- **`default_model_dirs()`** (`src/models.cpp`, comentário atualizado
  em `include/luna/models.h`): entram agora, sem remover nenhuma
  pasta que já existia:
  - `./Modelos` (pasta "Modelos" ao lado do luna);
  - `~/Modelos` (`$HOME/Modelos`);
  - `~/storage/shared/Modelos` (Termux: o mesmo
    `/storage/emulated/0/Modelos`, depois de `termux-setup-storage`);
  - `/storage/emulated/0/Modelos` (pasta "Modelos" do Android).
- **Lista final de pastas procuradas** (na ordem do
  `default_model_dirs()`): `$LUNA_MODELS_DIR` (se definida),
  `./models/`, `./Modelos`, pasta atual, `~/models`, `~/Modelos`,
  `~/.luna/models`, `~/Download`, `~/storage/downloads`,
  `~/storage/shared/Modelos`, `/sdcard/Download`,
  `/storage/emulated/0/Download` e `/storage/emulated/0/Modelos`.
  A mesma lista aparece no `--help` e na mensagem de "onde colocar
  os modelos" (que já era montada a partir de `default_model_dirs()`),
  e no README (seção do `scan` e "Os modelos podem ficar...").
- **Limite de escopo mantido:** o scan continua SOMENTE para procurar
  e encontrar modelos — só arquivos `.gguf`, até 3 níveis, lendo só
  o cabeçalho GGUF, no máximo 1000 arquivos; pasta inexistente ou
  sem permissão continua sendo pulada sem travar. Nada no escopo
  mudou: a pasta nova é só mais uma raiz de busca, e as variantes
  que apontam para o mesmo lugar (`/storage/emulated/0/Modelos` e
  `~/storage/shared/Modelos`) não duplicam resultados — o
  `scan_models()` já desduplica por caminho canônico.
- **O scan só lista — não faz rodar o que não tem backend:** os
  modelos VL (`LFM2.5-VL`, `LFM3-VL`, `Qwen3.5`) e o Gemma
  (`gemma-3n`) aparecem na lista do scan com a arquitetura e o
  suporte de cada um, e os `mmproj-*.gguf` são arquivos de projetor
  de visão (não são modelos de linguagem) — o luna não tem backend
  de visão nem backend Gemma, então eles continuam sendo recusados
  no `run`/`chat` com o diagnóstico em pt-BR, como antes. Ver §7
  (famílias reconhecidas sem backend).

### 10.2 Testes e validação (resultados observados)

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`,
  log completo em `/tmp/luna141-build.log`): **0 erros, 0 warnings**.
- **Testes unitários** (`./build/luna_testes`): **272 verificações,
  0 falhas** (eram 267 na 1.4.0; +5 novas em `teste_scan_selecao()`):
  scan numa pasta temporária chamada `Modelos` acha o GGUF sintético
  lá dentro, e `default_model_dirs()` contém `Modelos`,
  `/storage/emulated/0/Modelos`, `$HOME/Modelos` e
  `$HOME/storage/shared/Modelos`.
- **Teste de ponta a ponta da pasta nova:** GGUF sintético gerado com
  `tools/gerar_gguf_teste.py --tipo Q4_0` em
  `/tmp/teste-modelos-home/Modelos/teste-qwen.gguf` e
  `HOME=/tmp/teste-modelos-home ./build/luna scan` — o scan lista
  `/tmp/teste-modelos-home/Modelos` entre as raízes padrão e encontra
  o arquivo (3 modelos no total, junto com os 2 de `models/`).
  Arquivos de teste ficaram em `/tmp`, fora do repositório.
- **Sem regressão:** `./build/luna scan` acha os 2 modelos locais
  (Qwen2.5-0.5B Q4_K_M, 379 MB, qwen2; mini-gpt-teste.gguf, 41 MB,
  gpt2); `validate` OK nos dois (Qwen2.5: 290 tensores, backend ok;
  mini-gpt: 77 tensores, tokenizer por caractere, 0 descartados).
- **Versão:** `luna-lite 1.4.1` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

## 11. Projetor de visão (mmproj) — base, sem visão real — versão 1.4.2 (2026-12-05)

> **Em uma frase:** o luna agora VALIDA um mmproj e o par
> modelo+mmproj, e o `luna describe` percorre o pipeline até a
> fronteira do encoder — mas **não descreve imagem nenhuma**: o
> encoder de visão não está implementado. Não é 1.5.0, é 1.4.2,
> e esta seção diz exatamente o que falta.

### 11.1 O que foi investigado antes de escrever qualquer código

Fontes consultadas em 2026-12-05: llama.cpp `tools/mtmd/clip.cpp`
/ `clip-impl.h` (metadados `clip.*`, `PROJECTOR_TYPE_*`, tensores
`v.*`/`mm.*`), `convert_hf_to_gguf.py` (`VisionProjectorType`),
documentação do `libmtmd`, e a página do LFM2.5-VL-450M
(SigLIP2 NaFlex — ver correção na §11.6: o encoder do
LFM2.5-VL é o SigLIP2 NaFlex 400M, 27 camadas, hidden 1152,
patch 16; o valor "12 camadas, hidden 768" que estava aqui
era o SigLIP2-B/16, outro encoder).

Um mmproj é um GGUF à parte, `general.architecture = "clip"`, com:

- **metadados:** `clip.projector_type` (diz a família do projetor),
  `clip.has_vision_encoder`, `clip.vision.block_count`,
  `clip.vision.embedding_length`, `clip.vision.feed_forward_length`,
  `clip.vision.attention.head_count`, `clip.vision.patch_size`,
  `clip.vision.image_size`, `clip.vision.projection_dim`,
  `clip.vision.projector.scale_factor`, `clip.vision.image_mean/std`,
  `clip.use_gelu`;
- **tensores da torre ViT:** `v.patch_embd.weight` (conv de patch),
  `v.position_embd.weight`, `v.blk.N.attn_q/k/v/out.weight`,
  `v.blk.N.ln1/ln2.weight`, `v.blk.N.ffn_up/down.weight`,
  `v.post_ln.weight`;
- **tensores do projetor:** `mm.*` — os nomes variam por tipo
  (LLaVA: `mm.0/mm.1`; LFM2: `mm.input_norm` + `mm.1/mm.2`;
  Gemma3: `mm.0/mm.1`).

O pipeline completo é: foto → decodificar pixels → normalizar
(mean/std) → dividir em patches → encoder ViT (atenção + MLP)
→ pixel-unshuffle / merge → projetor MLP → embeddings no espaço
do LLM → injetar no lugar do token `<image>` → gerar texto.
Cada família tem o seu: LFM2-VL usa SigLIP2 NaFlex (resolução
variável, tiling 512, posição bicúbica por imagem), Qwen2-VL usa
ViT próprio com merge 2x2, Gemma3 usa SigLIP 400M.

**Pares do Sergio** (só nomes/tamanhos — os arquivos estão no
celular dele, `/storage/emulated/0/Modelos`, não nesta máquina):

| Modelo VL | mmproj | Projetor esperado | Situação no luna |
|---|---|---|---|
| LFM2.5-VL-1.6B-Q4_K_M (697 MB, lfm2) | mmproj-LFM2.5-VL-1.6b-Q8_0 (556 MB) | `lfm2` (SigLIP2 NaFlex) | par certo no papel; visão não roda |
| LFM2.5-VL-450M-Q4_K_M (218 MB, lfm2) | mmproj-LFM2.5-VL-450m-Q8_0 (98 MB) | `lfm2` | par certo no papel; o mais leve — o melhor para testar visão no futuro |
| LFM3-VL-2B-Q4_K_M (1048 MB, lfm3) | mmproj-LFM3-VL-2B-BF16 (361 MB) | `lfm2`? — **a confirmar no arquivo real** | o tipo do projetor do LFM3-VL só se confirma lendo o mmproj dele; o backend lfm3 de texto existe, mas os tensores do encoder são os do SigLIP |
| Qwen_Qwen3.5-0.8B-IQ4_XS (498 MB, qwen35) | mmproj-Qwen_Qwen3.5-0.8B-f16 (195 MB) | ? — a confirmar no arquivo real | **não roda**: sem backend qwen35 (ver §7) |
| gemma-3n-E2B (2658 MB, gemma3n) | — (nenhum mmproj Gemma na pasta) | `gemma3n` | **não roda**: sem backend Gemma |

### 11.2 Por que a visão real NÃO foi implementada nesta entrega

1. **Encoder ViT completo é grande e não validável aqui:** o
   SigLIP2 NaFlex tem patch conv, 27 camadas de atenção+MLP GELU
   (corrigido na §11.6 — antes dizia 12, que era o SigLIP2-B),
   posição bicúbica redimensionada por imagem, resolução variável
   com tiling 512 e pixel-unshuffle — e o mapeamento exato de
   tensores só se confirma contra um mmproj real, que não está
   nesta máquina. Um encoder escrito "no escuro" geraria
   embeddings errados em silêncio e o modelo responderia lixo
   sobre a foto parecendo que viu.
2. **Não há decodificador de imagem no luna:** PNG precisa de
   zlib/inflate, JPEG de um decodificador DCT — centenas de
   linhas, sem dependência externa permitida. Só o cabeçalho
   (dimensões) foi implementado.
3. **Os backends não injetam embeddings:** só existe
   `forward(token, pos)`. Injetar imagem exigiria
   `forward_embd()` em cada backend + o template de chat VL de
   cada família (tokens `<image>` próprios) + validar contra um
   modelo VL real.
4. **RAM no celular:** LFM2.5-VL-1.6B (697 MB) + mmproj (556 MB)
   + KV cache já passam de 1,2 GB; o LFM3-VL-2B (1048 MB) +
   mmproj (361 MB) passa de 1,4 GB — num aparelho com 1,2 GB
   livres, a visão real provavelmente nem caberia nesses dois.

### 11.3 O que foi implementado (base)

- **`include/luna/mmproj.h` / `src/mmproj.cpp`** (novo):
  `load_mmproj()` valida arch `clip`, `clip.projector_type`
  (conhecidos: lfm2, qwen2vl_merger, qwen3vl_merger, gemma3,
  gemma3n, llava, minicpmv, internvl, pixtral), metadados da
  torre, inventário de tensores (`v.patch_embd`,
  `v.position_embd`, `v.blk.N.*` completas, ao menos um `mm.*`
  com saída = `projection_dim`), quantizações (reusa os
  dequantizadores existentes) e consistência de dims — tudo com
  diagnóstico em pt-BR. `mmproj_compat()` confere família do
  LLM + hidden do LLM contra a saída do projetor.
  `image_tokens()` estima os tokens de imagem de uma foto
  (patches ÷ unshuffle²). `read_image_size()` lê o cabeçalho de
  PNG/JPEG/BMP/PPM (só dimensões, sem pixels).
  Detalhe: `get_int()` do parser devolve o padrão para metadados
  booleanos, então os `clip.has_*`/`clip.use_*` são lidos direto
  do variant (foi o bug que os testes pegaram).
- **CLI (`src/main.cpp`):** `luna mmproj <arquivo> [--modelo <llm>]`
  (relatório + compatibilidade; exit 0 válido, 2 inválido/
  incompatível); `luna describe -m <modelo-vl> --mmproj <arquivo>
  --image <foto> "pergunta"` — valida LLM (texto), mmproj, par e
  foto, e PARA no encoder com o motivo em stderr (exit 2), sem
  inventar descrição. `luna validate <mmproj>` delega para o
  relatório do mmproj. `luna scan` mostra mmproj como
  "mmproj (projetor de visao — use 'luna mmproj <arquivo>')" em
  vez de "arch desconhecida".
- **`tools/gerar_mmproj_teste.py`** (novo): gera um mmproj GGUF
  sintético pequeno (ViT 2 camadas, hidden 64, patch 4, imagem
  16, projetor LFM2, pesos F32 zerados) e, com `--ruim`, um
  inválido de propósito (tipo desconhecido + camada faltando).
  `--projetor` e `--llm-hidden` permitem gerar pares compatíveis
  com um LLM de teste.
- **Versão:** `luna-lite 1.4.2` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente.

### 11.4 Testes e validação (resultados observados)

- **Build do zero** (Release, `-Wall -Wextra`,
  `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna142-build.log`):
  **0 erros, 0 warnings**.
- **Testes unitários** (`./build/luna_testes`): **312 verificações,
  0 falhas** (eram 272 na 1.4.1; +40 novas em `teste_mmproj()`):
  mmproj sintético válido aceito (lfm2 e qwen2vl_merger),
  tokens de imagem (16x16/patch 4/unshuffle x2 = 4),
  compatibilidade (família e hidden certos aceitos, errados
  recusados com o motivo), mmproj inválido recusado, arquivo
  não-mmproj recusado, e `read_image_size` em PPM (4x3) e PNG
  (10x20) e rejeição de arquivo lixo.
- **Ponta a ponta (sintético):** `luna mmproj /tmp/mmproj-teste.gguf`
  → OK, exit 0; `--ruim` → INVÁLIDO com os 2 problemas, exit 2;
  `--modelo Qwen2.5` com mmproj lfm2 → incompatível (família e
  hidden), exit 2; `luna describe` com par compatível
  (Qwen2.5 + mmproj qwen2vl_merger sintético, hidden 896) lê a
  foto PPM 32x16 (~8 tokens) e para no encoder, exit 2; com par
  incompatível (mini-gpt + mmproj lfm2) para antes, exit 2.
- **Sem regressão:** `./build/luna scan` acha os 2 modelos locais;
  `validate` OK em Qwen2.5-0.5B e mini-gpt-teste; `run` em texto
  no Qwen2.5 respondeu "Olá! Como posso ajudar você hoje"
  (10 tokens, 6,26 tok/s).

### 11.5 O que falta para a visão funcionar de verdade

1. Decodificador de imagem (PNG/JPEG) sem dependência externa,
   ou aceitar só PPM/BMP como entrada.
2. Encoder ViT SigLIP2 NaFlex (LFM2-VL) — e, separadamente, o
   ViT do Qwen2/3-VL — validado contra um mmproj REAL do Sergio
   (tensores e metadados lidos do arquivo dele, não da memória).
3. `forward_embd()` nos backends lfm2/lfm3/qwen2 + template de
   chat VL (tokens `<image>`) de cada família.
4. Teste de ponta a ponta no Termux com o par real
   LFM2.5-VL-450M + mmproj (o mais leve) e uma foto real,
   conferindo se a descrição bate com a imagem — só aí a versão
   vira 1.5.0.

### 11.6 Correção do validador de mmproj — versão 1.4.3 (2026-12-05)

**O bug, no Termux do Sergio:** `./build/luna mmproj
/storage/emulated/0/Modelos/mmproj-LFM2.5-VL-1.6b-Q8_0.gguf`
marcou o mmproj OFICIAL do LFM2.5-VL-1.6B (556 MB, 441 tensores)
como **INVÁLIDO**, com 3 problemas em `v.patch_embd.weight`:
dims incompatíveis com embedding_length (1152), patch (3)
diferente de 16, e canais diferentes de 3. O arquivo estava
certo; o validador estava lendo as dims ao contrário.

**Causa — ordem das dims no GGUF:** as dims de um tensor GGUF
são o REVERSO da ordem do PyTorch. É assim que o resto do luna
já lê (ex: `token_embd.weight` tem dims[0] = hidden,
dims[1] = vocab) e é assim que o `convert_hf_to_gguf.py` grava
o patch_embedding do LFM2-VL (no código dele:
`data_torch.view(..., 16, 16, 3).permute(0, 3, 1, 2)`, e o
escritor GGUF inverte as dims na hora de gravar). O validador
da 1.4.2 lia na ordem PyTorch — dims[0] = hidden, dims[1] = 3,
dims[2] = patch — e o arquivo real tem dims GGUF
`[16, 16, 3, 1152]`, então os 3 testes falhavam de uma vez:
dims[0]=16 ≠ 1152, dims[2]=3 ≠ 16 e dims[1]=16 ≠ 3. O gerador
de teste (`tools/gerar_mmproj_teste.py`) e o fixture dos testes
unitários escreviam as dims na mesma ordem errada, por isso o
bug não aparecia nos testes: validador e gerador erravam juntos.

**Formato correto (ordem GGUF):**

| Tensor | Dims GGUF | Ex: LFM2.5-VL-1.6B |
|---|---|---|
| `v.patch_embd.weight` | `[patch, patch, 3, embedding_length]` | `[16, 16, 3, 1152]` |
| `mm.N.weight` (2D) | `[entrada, saída]` (saída = dims[1]) | `mm.2`: `[*, 2048]` |
| `v.position_embd.weight` | `[embedding_length, n_patches]` | `[1152, 256]` |

**O que mudou na 1.4.3:**

- `src/mmproj.cpp`: `v.patch_embd.weight` agora exige 4 dims e
  confere dims[3] = embedding_length, dims[0] = dims[1] =
  patch_size e dims[2] = 3 canais, com a mensagem mostrando as
  dims reais do arquivo e qual eixo é qual; a saída do projetor
  (`mm.N.weight`, maior N) passa a ser lida em dims[1] (antes
  dims[0]) — no LFM2.5-VL-1.6B o mm.2 é quadrado [2048, 2048],
  por isso esse segundo erro não aparecia no arquivo real, mas
  em projetores não-quadrados ele invalidaria (ou aceitaria) o
  arquivo errado. O resto da validação não mudou: um mmproj
  inválido de propósito (`--ruim`) continua sendo recusado.
- Rótulo do encoder do tipo `lfm2` corrigido: SigLIP2 NaFlex
  **27 camadas, hidden 1152, patch 16** (o valor antigo, 12
  camadas / hidden 768, era o SigLIP2-B/16, outro encoder).
  Fontes: config do LiquidAI/LFM2.5-VL-3B (encoder SigLIP2,
  27 camadas, width 1152, patch 16) e o próprio mmproj real do
  Sergio (block_count 27, embedding_length 1152, FF 4304,
  16 heads). O que vale é o metadata do arquivo (a linha
  "torre de visao" do relatório); o rótulo só diz qual encoder
  o tipo `lfm2` implica. As §§11.1 e 11.2 foram corrigidas junto.
- `tools/gerar_mmproj_teste.py` e o fixture
  `escreve_mmproj_minimo()` dos testes passam a escrever as
  dims na ordem GGUF correta (patch_embd, position_embd,
  ffn_up/down, mm.1/mm.2).
- **Versão:** `luna-lite 1.4.3` (`--version`, README, esta
  seção). A visão continua NÃO funcionando — só a validação
  foi corrigida. Não publicado no GitHub — código pronto só
  localmente.

**Testes novos (em `teste_mmproj()`):** um mmproj sintético com
as dims reais do LFM2.5-VL-1.6B (patch_embd `[16, 16, 3, 1152]`,
projection_dim 2048, embedding_length 1152, patch 16, imagem
256, FF 4304, 16 heads, 64 tokens por imagem) valida OK, com o
rótulo do encoder contendo "27" e "1152" e compatibilidade com
o LLM lfm2 hidden 2048; um patch_embd na ordem PyTorch antiga
`[64, 3, 4, 4]` é recusado; e um mm.2 na ordem antiga
`[64, 128]` (saída 128, não 64) é recusado.

**Verificação (observada):** build do zero (Release, `-Wall
-Wextra`, `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna143-build.log`):
**0 erros, 0 warnings**; testes unitários (`./build/luna_testes`):
**327 verificações, 0 falhas** (eram 312 na 1.4.2; +15 novas);
`luna mmproj` no sintético válido → OK, exit 0; `--ruim` →
INVÁLIDO, exit 2; sem regressão — `scan` acha os 2 modelos
locais, `validate` OK em Qwen2.5-0.5B e mini-gpt-teste, e `run`
em texto no Qwen2.5 respondeu "Olá! Como posso ajudar você
hoje" (10 tokens). O mmproj real do Sergio não está nesta
máquina — a confirmação dele no Termux (`luna mmproj` no arquivo
de 556 MB) é o teste que falta, e deve dar OK agora.

## 12. Visão de verdade (encoder SigLIP2 + projetor LFM2) — versão 1.5.0 (2026-12-05)

**O que era:** o `luna describe` validava modelo + mmproj + foto e
parava no encoder (exit 2), sem descrever nada. O usuário pediu
para a visão funcionar de verdade.

**O que foi implementado (arquivos novos `include/luna/vision.h` /
`src/vision.cpp`, sem dependência externa de ML):**

- **Decodificação de imagem** (`decode_image`): PPM P6, BMP 24/32
  bits e PNG (inflate DEFLATE próprio + unfiltro Sub/Up/Average/
  Paeth; tipos de cor 0/2/3/4/6, 8 e 16 bits, paleta; entrelaçado
  Adam7 é recusado). **JPEG ainda NÃO é suportado** — o `describe`
  recusa com exit 1 e mensagem clara ("converta a foto para PNG").
- **Pré-processamento** (`preprocess_image`): o smart resize do
  clip.cpp para o projetor LFM2 (total_factor = patch x scale = 32;
  mín. 64, máx. 256 tokens de imagem; resize bilinear cabendo no
  tamanho, preenchimento rgb(122,116,104)) + normalização com
  `clip.vision.image_mean/std` do mmproj. **Sem tiling:** uma única
  imagem; imagens grandes são reduzidas, pequenas ampliadas.
- **Encoder ViT SigLIP2 NaFlex genérico** (`VisionEncoder`): lê
  block_count, embedding_length, feed_forward, head_count,
  patch_size e image_size do metadata — o 450M usa o NaFlex base
  86M (hidden 768, 12 camadas) e o 1.6B o shape-optimized 400M
  (hidden 1152, 27 camadas). Patch conv (dims GGUF
  [patch, patch, 3, E]), posição aprendida (interpola bilinear
  quando o nº de patches difere do guardado; para 256x256 é
  identidade), blocos pre-LN com atenção bidirecional, FFN com
  **GELU tanh** (SigLIP2: `gelu_pytorch_tanh`, fonte: docs do
  transformers) e post-LN. Pesos quantizados são dequantizados
  uma vez por matmul (não uma vez por token) e os tokens são
  processados em paralelo pelo pool de threads.
- **Pixel-unshuffle x2 + projetor MLP** (ordem exata do clip.cpp
  `PROJECTOR_TYPE_LFM2`): o patch (x, y) vai para o token
  (x/2, y/2) com canal `e + E*(x%2) + 2E*(y%2)`; depois LayerNorm
  (eps 1e-5), mm.1 + bias, **GELU erf** (como o `ggml_gelu` do
  clip) e mm.2 + bias até o hidden do LLM.
- **Injeção no LLM**: `IArchBackend::forward_embd()` novo
  (padrão: não suportado) e implementado nos backends **LFM2 e
  LFM3** (o `forward()` foi refatorado para `forward_hidden()`,
  o mesmo caminho nos dois casos). O `describe` monta o prompt
  no template oficial do LFM2.5-VL (ChatML, sistema "You are a
  helpful multimodal assistant by Liquid AI.") e alimenta os N
  tokens de imagem nas posições do `<image>` — o token em si não
  é processado. A resposta é gerada pelo MODELO (amostragem do
  chat, `--max`/`--temp` aceitos), com streaming em stdout.
- **Ferramenta de teste**: `tools/gerar_lfm2_teste.py` gera um
  LFM2 sintético mínimo (2 camadas: 1 attn + 1 conv, hidden 64,
  vocab por caractere com os especiais ChatML) e
  `tools/gerar_mmproj_teste.py` ganhou `--fill F` (pesos com
  padrão determinístico, para provar o fluxo do sinal).

**O que NÃO foi (e por quê):**

- **JPEG**: decodificador DCT é centenas de linhas e não coube
  com segurança; PNG/PPM/BMP cobrem o uso (o celular salva foto
  em JPEG — converta para PNG antes, ou peça o suporte JPEG numa
  próxima versão).
- **Tiling / resolução variável**: o smart resize já lida com
  qualquer tamanho de foto (até 256 tokens); o tiling 512 do
  LFM2.5-VL (vários tiles + thumbnail) fica para depois — a
  qualidade em foto grande pode ser menor que no llama.cpp.
- **Outros projetores e LLMs**: só o projetor `lfm2` (SigLIP2)
  e só LLM LFM2/LFM3 têm visão; Qwen2/Qwen3/GPT-2 recusam o
  `describe` com mensagem clara, e `qwen35`/Gemma continuam sem
  backend. A posição é interpolada **bilinear** (o llama.cpp usa
  interpolação com outro modo) — para 256x256 é identidade, então
  não afeta o caso principal.
- **Qualidade com o modelo real**: o mmproj real do Sergio não
  está nesta máquina. O pipeline foi validado de ponta a ponta
  com modelos sintéticos (abaixo); a qualidade da descrição com
  o LFM2.5-VL-450M/1.6B real só se confirma no Termux dele.
  Com pesos sintéticos, a saída é sem sentido (esperado) — o
  que se prova é o pipeline, não a semântica.
- **Velocidade/RAM**: o encoder é escalar e o ViT de 27 camadas
  é pesado — no celular, descrever uma foto pode levar de
  dezenas de segundos a minutos, e o par 1.6B + mmproj passa de
  1,2 GB. Comece sempre pelo **LFM2.5-VL-450M** (218 MB + 98 MB).

**Testes novos (em `teste_visao()`, +57 verificações):**
pixel-unshuffle com a ordem exata do clip (valores distintos por
patch/canal); decodificação PPM/BMP/PNG com pixels conferidos
(o PNG de teste é um 2x2 RGB válido, com inflate dinâmico);
JPEG recusado com a palavra "JPEG" na mensagem; preprocess
(16x16 -> smart resize 64x64, vermelho normalizado para
(1, -1, -1)); encoder com mmproj sintético de pesos com padrão:
64 tokens x 64 dims, finitos, determinísticos, e **imagens
diferentes geram embeddings diferentes** (vermelho x azul e
vermelho x preto, diff > 1e-6); encoder recusa projetor
`qwen2vl_merger`; encoder com pesos zerados não quebra.

**Verificação (observada):** build do zero (Release, `-Wall
-Wextra`, `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna150-build.log`):
**0 erros, 0 warnings**; testes unitários (`./build/luna_testes`):
**384 verificações, 0 falhas** (eram 327 na 1.4.3; +57 novas);
`luna describe` de ponta a ponta (LFM2 sintético + mmproj
sintético + PPM 16x16, `--max 20 --temp 0`): roda e gera texto,
exit 0; com mmproj `--fill 0.5`, a foto vermelha e a azul geram
textos **diferentes** (a imagem influencia a geração); JPEG é
recusado (exit 1); Qwen2.5 é recusado ("sem injecao de
embeddings"); sem regressão — `scan` acha os 2 modelos locais,
`validate` OK em Qwen2.5-0.5B e mini-gpt-teste, `run` em texto
no Qwen2.5 continua OK. **Versão:** `luna-lite 1.5.0`
(`--version`, README, esta seção). Não publicado no GitHub —
código pronto só localmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.png "descreva a imagem em português"
```

## 13. JPEG de verdade no `describe` — versão 1.5.1 (2026-12-05)

**O que era:** a visão da 1.5.0 só aceitava PNG/PPM/BMP — a foto do
celular sai em JPEG, e o `describe` recusava com "converta a foto
para PNG". O usuário pediu para continuar o projeto enquanto tomava
café, com o JPEG e o tiling 512 como próximos passos.

**O que foi implementado (arquivos novos `include/luna/jpeg.h` /
`src/jpeg.cpp`, sem dependência externa):**

- **Decodificador JPEG baseline** (`decode_jpeg`): SOF0 e SOF1
  (sequencial estendido, decodifica igual ao baseline), 8 bits,
  1 componente (cinza) ou 3 (YCbCr, ou RGB quando o APP14 Adobe diz
  transform 0), subsampling 4:4:4 / 4:2:2 / 4:2:0 / 4:1:1 (e outros
  fatores 1..4, upsampling de croma por repetição do vizinho mais
  próximo), tabelas de Huffman e de quantização quaisquer (lidas do
  arquivo), marcadores de restart (DRI/RSTn) e byte stuffing (FF00).
  IDCT float própria; limites de segurança (largura/altura <= 8192,
  no máximo 16M pixels — uma foto de celular 4032x3024 tem 12,2M);
  arquivo truncado ou com tabela inválida devolve false, sem ler
  fora do buffer.
- **Não cobre (recusa com mensagem clara):** progressivo (SOF2),
  aritmético (SOF9/10/11), 12 bits, 4 componentes (CMYK/YCCK) e
  JPEG sem o quadro SOF.
- **Ligação:** `decode_image` (src/vision.cpp) já despacha JPEG
  pelo magic `FF D8`; o `describe` aceita o arquivo direto, sem
  conversão. Mensagens desatualizadas foram corrigidas (`--help`,
  comentários, `vision.h`, e a mensagem do `sniff_image` em
  mmproj.cpp que dizia que o luna "ainda não decodifica pixels").
- **Ferramenta de teste**: `tools/gerar_jpeg_teste.py` gera os
  fixtures JPEG de verdade embutidos em `tests/jpeg_fixtures.h`
  (PIL + codificador próprio em Python com restart) e
  `teste_jpeg()` confere os pixels contra o PIL.

**O que NÃO foi (e por quê):**

- **Tiling / resolução variável 512**: implementado na 1.5.1 —
  ver §14 abaixo (tiles 512 + thumbnail, com os marcadores
  `<|image_start|>` / `<|img_row_R_col_C|>` / `<|img_thumbnail|>` /
  `<|image_end|>`).
- **Qualidade com o modelo real**: o mmproj real do Sergio não
  está nesta máquina. O pipeline foi validado de ponta a ponta com
  modelos sintéticos (abaixo); a qualidade da descrição com o
  LFM2.5-VL-450M/1.6B real só se confirma no Termux dele. Com
  pesos sintéticos, a saída é sem sentido (esperado) — o que se
  prova é o pipeline, não a semântica.

**Testes novos (em `teste_jpeg()`, +30 verificações):**
4:4:4 8x8 vermelho sólido (PIL, q95, ±4); 4:2:0 16x16 gradiente
(PIL, q90 — cantos ±6, interior ±12, diferença documentada:
vizinho mais próximo no luna x "fancy upsampling" triangular no
libjpeg); cinza 8x8 gradiente (R=G=B, ±4); restart 4:2:0 34x18
com RST a cada 2 MCUs e restart 4:4:4 (borda exata ±4);
progressivo recusado com "progressivo" na mensagem; truncado
recusado com "JPEG" na mensagem, sem crash.

**Verificação (observada):** build do zero (Release, `-Wall
-Wextra`, `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna151-build.log`):
**0 erros, 0 warnings**; testes unitários (`./build/luna_testes`):
**415 verificações, 0 falhas** (eram 384 na 1.5.0; +30 novas do
JPEG em `teste_jpeg()`, mais o ajuste no teste de visão que agora
aceita JPEG de verdade); `luna describe` de ponta a ponta
(LFM2 sintético + mmproj sintético `--fill 0.5` + JPEG 32x32
vermelho e azul, `--max 20 --temp 0`): roda e gera texto, exit 0
nos dois, "32x32 -> smart resize 64x64", 64 tokens de imagem —
o JPEG decodifica e alimenta o encoder como o PNG; com pesos
sintéticos o texto gerado é sem sentido nos dois casos (o mesmo
que já acontecia com PPM — a prova de que a imagem influencia
está nos embeddings, conferida em `teste_visao()`); sem
regressão — `scan`/`validate`/`run` em texto no Qwen2.5 continuam
OK. **Versão:** `luna-lite 1.5.1` (`--version`, README, esta
seção). Não publicado no GitHub — código pronto só localmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
```

## 14. Tiling 512 + thumbnail do LFM2.5-VL — versão 1.5.1 (2026-12-05)

**O que era:** a visão da 1.5.0/§13 processava uma única imagem com
smart resize (mín. 64, máx. 256 tokens de imagem): foto grande era
reduzida para caber numa vista só e perdia detalhe. O LFM2.5-VL
oficial divide a foto em tiles 512x512 + um thumbnail global.

**O que foi implementado (mesma versão 1.5.1 do JPEG):**

- **Metadados de tiling no mmproj** (`src/mmproj.cpp`): o
  `load_mmproj` lê `clip.vision.preproc_min_tiles`,
  `preproc_max_tiles`, `preproc_tile_size`,
  `preproc_max_pixels_tolerance` e `clip.vision.image_min/max_pixels`
  (que viram `min/max_image_tokens`); mmproj antigo, sem essas
  chaves, usa os padrões do `processor_config.json` do LFM2.5-VL
  (min 2, max 10 tiles, tile 512, tolerância 2.0, 64..256 tokens por
  vista). Valores absurdos geram aviso, não erro. O `luna mmproj`
  mostra a linha de tiling (tile, grade, tokens/tile e o máximo com
  tiling) e o texto "COMPATIVEL (no papel...)" do `mmproj --modelo`
  foi corrigido — a visão roda desde a 1.5.0.
- **Plano de tiling** (`plan_lfm2_tiling`, `src/vision.cpp`, função
  pura, sem I/O): segue o processador oficial do LFM2.5-VL
  (transformers `Lfm2VlImageProcessorFast` e llama.cpp tools/mtmd,
  PR #19454, com o refinamento #30261): a imagem é "grande" quando
  o smart resize passa de `max_tokens * patch² * scale² *
  tolerância` pixels; a grade é a de aspecto mais próximo entre as
  grades com 2..10 tiles; a imagem é esticada para a grade e
  cortada em tiles em ordem de linha; o thumbnail é o smart resize.
  Tudo em **double** (o `transformers` usa float64): com float, o
  caso 400x600 dá thumbnail 416x608 (errado) e grade 2x5 para
  720x1600 (errado); com double dá 384x608 e 2x4 (certo).
- **Smart resize compartilhado** (`smart_resize_dims`): a mesma
  conta (double, round half-to-even como o `round()` do Python)
  serve o `preprocess_image` e o thumbnail do tiling — o
  `preprocess_image` antigo, em float, foi refatorado para usá-la
  (o comportamento para os tamanhos já testados não mudou).
- **Vistas** (`preprocess_image_tiled`): tiles em ordem de linha
  (row 1..N, col 1..M) e o **thumbnail por último** — a ordem dos
  marcadores do modelo. O resize refinado estica a imagem para a
  grade (PAD_NONE do llama.cpp #30261); o thumbnail usa o
  fit+pad de sempre.
- **`luna describe` com tiling**: `--tile-size N` força outro
  tamanho de tile (0 = o do mmproj); cada vista é codificada
  separada pelo encoder e os embeddings são concatenados; os
  marcadores vão por `forward(id)` — `<|image_start|>`, por tile
  `<|img_row_R_col_C|>` (1-based), `<|img_thumbnail|>` e
  `<|image_end|>` (sem tiling, só início + fim); se o modelo não
  tem o marcador no vocab, ele é pulado com aviso em stderr. A
  checagem de janela conta marcadores + todos os tokens de imagem
  e recusa (exit 2, mensagem clara) quando não cabe.
- **Tokenizer** (`src/tokenizer.cpp`): os marcadores de imagem do
  LFM2 (`<image>`, `<|image_start|>`, `<|image_end|>`,
  `<|img_thumbnail|>` e os 100 `<|img_row_R_col_C|>`) entraram na
  lista de especiais (só ficam os que existem no vocab) e o
  `pre_tokenize` só varre a lista quando o caractere é `<`.
  Ressalva: tokenizadores **por caractere** (MiniGPT e o LFM2
  sintético, sem merges) não passam pelo `pre_tokenize` — o
  `encode()` deles quebra os especiais em caracteres, como já
  acontecia com `<|im_start|>` antes desta versão. No `describe`
  isso não atrapalha (os marcadores vão por `id_of`, não por
  `encode()`), e no modelo real (BPE) os especiais são agrupados
  normalmente.
- **`n_tokens_for` corrigido (ceil, não floor)**: o pixel-unshuffle
  completa a borda com zeros, então um resto de patch ainda vira
  um token — antes o `n_tokens_for()` discordava do `encode()`
  para tamanhos não múltiplos de `patch*scale` (ex: 36x36 com
  patch 4 e scale 2 dá 25 tokens, não 16).
- **Geradores sintéticos**: `tools/gerar_lfm2_teste.py` inclui os
  103 marcadores no vocab (230 tokens) e
  `tools/gerar_mmproj_teste.py` escreve as 6 chaves `preproc_*`
  (o `escreve_mmproj_minimo` dos testes unitários também).

**O limite de 256 tokens é POR VISTA, não o total.** Cada tile
512x512 tem 256 tokens e o thumbnail tem no máximo 256 — o total
de uma foto é `(n_tiles + 1) * tokens_por_vista`, até 2816 tokens
(10 tiles + thumbnail). O plano conferido contra o processador
oficial (oráculo Python, patch 16, scale 2):

| foto | grade | thumbnail | tokens (tiles + thumb) |
|---|---|---|---|
| 512x512 | sem tiling | 512x512 | 256 |
| 1024x1024 | 2x2 | 512x512 | 1280 |
| 2000x600 | 3x1 | 928x256 | 1000 |
| 400x600 | sem tiling | 384x608 | 228 |
| 720x1600 | 2x4 | 320x736 | 2278 |
| 1080x1920 | 2x4 | 384x672 | 2300 |
| 2560x1440 | 4x2 | 672x384 | 2300 |
| 4032x3024 (foto de celular) | 3x2 | 576x416 | 1770 |
| 300x500 | sem tiling | 288x512 | 144 |
| 100x5000 | sem tiling | 64x3616 | 226 |

**O que NÃO foi (e por quê):**

- **Visão para Qwen2-VL (projetor `qwen2vl_merger`)**: não foi
  feito nesta rodada. Precisa de um encoder ViT novo (patch 14),
  de rotary embeddings na torre de visão e do projetor merger —
  um trabalho grande, fora do escopo do JPEG + tiling, e mexer
  nele agora arriscaria o que já funciona. O validador continua
  reconhecendo o tipo `qwen2vl_merger`, mas o `describe` recusa
  (o encoder é só `lfm2` e o backend Qwen2 não tem
  `forward_embd`). É o próximo passo depois de validar o tiling
  com o modelo real no Termux.
- **JPEG 12 bits / progressivo / aritmético / CMYK**: continuam
  recusados com mensagem clara (ver §13).
- **Qualidade com o modelo real**: o mmproj real do Sergio não
  está nesta máquina — o pipeline foi validado de ponta a ponta
  com modelos sintéticos (abaixo); a qualidade da descrição com
  o LFM2.5-VL-450M/1.6B real só se confirma no Termux dele.

**Testes novos (em `teste_tiling()`, +~100 verificações):** plano
contra o oráculo Python (10 tamanhos, grade + thumbnail + tokens
exatos); `smart_resize_dims` direto no caso 400x600 (384x608, o
que muda com float); `min_tiles == max_tiles == 1` nunca usa
tiling; grade pequena 3x3 com tile 64 (total 832); saneamento do
`tile_config_for` com metadata absurdo; vistas de uma imagem
256x256 (metade vermelha, metade azul): 9 tiles em ordem de linha
+ thumbnail por último, com o conteúdo certo em cada tile
(centro do tile (1,1) vermelho, (1,3) azul); encoder por vista
(64 tokens/tile, 256 no thumbnail, total 832) com embeddings
diferentes entre tiles de cores diferentes; `n_tokens_for` com
ceil (36x36 = 25).

**Verificação (observada):** build do zero (Release, `-Wall
-Wextra`, `LUNA_BUILD_TESTS=ON`): **0 erros, 0 warnings**;
testes unitários (`./build/luna_testes`): **522 verificações, 0
falhas** (eram 415 na §13; +107 novas do tiling e dos asserts de
`preproc_*` no `teste_mmproj`); build ASan/UBSan também passa os
522 sem erros. `luna describe` de ponta a ponta (LFM2 sintético,
ctx 512, + mmproj sintético `--fill 0.01 --llm-hidden 64`):
PNG e JPEG pequenos sem tiling (64 tokens, exit 0); PNG 256x256
`--tile-size 16` (grade 3x3 + thumbnail, 292 tokens, 10 vistas,
exit 0); JPEG 256x256 com o mesmo plano (exit 0, mesma saída que
o PNG); faixa 512x128 `--tile-size 32` (grade 4x1 + thumbnail,
320 tokens, 5 vistas, exit 0); imagens diferentes geram saídas
diferentes (com `--temp 0.9`, 3 rodadas de cada: vermelho/azul e
verde sólido dão textos disjuntos; com `--temp 0` o greedy
parava no EOS e as duas saíam vazias — pesos aleatórios, não
erro do pipeline); `--tile-size 32` (400 tokens de imagem) é
recusado com exit 2 e mensagem clara (prompt 167 + imagem 400 +
resposta 16 > janela 512 — o prompt do modelo sintético é longo
porque o tokenizer por caractere não agrupa os especiais; no
modelo real, BPE, o prompt é bem menor). Sem regressão: `scan`
acha os 2 modelos, `validate` OK no Qwen2.5-0.5B e no
mini-gpt-teste, `run` em texto no Qwen2.5 responde em português.
**Versão:** `luna-lite 1.5.1` (`--version`, README, esta seção).
Não publicado no GitHub — código pronto só localmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
# Foto JPEG direto da câmera — tiling 512 + thumbnail automático:
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
# Uma foto 4032x3024 vira grade 3x2 + thumbnail = 1770 tokens de
# imagem. Se a janela não couber, o luna recusa com a conta
# (prompt + imagem + resposta); aí use --tile-size 256 (64
# tokens/tile) ou --max menor. Comece pelo 450M (218 MB + mmproj
# 98 MB) — o 1.6B + mmproj passa de 1,2 GB no celular.
```

## 15. Nome parcial não confunde LLM com mmproj; mesmo arquivo por 2 caminhos conta 1x — versão 1.5.2 (2026-12-05)

**O que era (relato real do Sergio, no Termux):**

```bash
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
```

respondia:

```
'LFM2.5-VL-450M' bate com 4 arquivos — seja mais especifico:
  - /storage/emulated/0/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf
  - /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf
  - /data/data/com.termux/files/home/storage/shared/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf
  - /data/data/com.termux/files/home/storage/shared/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf
```

Eram dois bugs somados no mesmo erro:

1. **O resolvedor por nome parcial tratava o mmproj como modelo.**
   `resolve_model_path` procurava por substring no nome do arquivo em
   todos os `.gguf` das pastas de modelo — e "LFM2.5-VL-450M" bate
   também em `mmproj-LFM2.5-VL-450m-Q8_0.gguf`. Um mmproj (arch
   `clip`) nunca é um modelo rodável, mas entrava como candidato em
   `-m`, `run`, `chat`, `auto` e na escolha por nome parcial.
2. **O mesmo arquivo aparecia 2 vezes, por 2 caminhos.** No Termux,
   `~/storage/shared/Modelos` é um link para
   `/storage/emulated/0/Modelos` — a mesma pasta, o mesmo arquivo.
   O `scan_models` já desduplicava por caminho canônico e não tinha
   esse problema (confirmado com um symlink de teste: o scan listava
   cada arquivo 1x), mas o `resolve_model_path` não desduplicava
   nada: varria cada pasta de busca e somava os achados.

**O que foi corrigido (`src/models.cpp`, `include/luna/models.h`, `src/main.cpp`):**

- **`is_runnable_model()`** (novo): `arch != "clip"`. Arquivo quebrado
  (arch `?`) continua candidato a modelo — ele falha depois, na carga,
  com o erro de GGUF inválido.
- **`ResolveKind`** (novo enum): `Runnable` (só modelos de linguagem,
  o padrão), `Mmproj` (só projetores) e `Any`. `resolve_model_path`
  filtra os candidatos pelo tipo pedido: `-m`/`run`/`chat`/`auto`
  usam `Runnable`; o argumento `--mmproj` do `describe` e o `luna
  mmproj` usam `Mmproj` — então `luna mmproj LFM2.5-VL-450M` resolve
  só o projetor, e `-m LFM2.5-VL-450M` resolve só o LLM.
- **`select_model_by_input()`** ignora mmproj antes de numerar: o
  número e o nome parcial batem com a lista de escolha do
  `run`/`chat`/`auto`, que também passou a mostrar só modelos
  rodáveis (`pick_model_interactive` filtra antes de imprimir; se só
  houver mmproj, avisa que não há modelo de linguagem para rodar).
  O `scan` e o `luna models` continuam listando o mmproj, marcado
  como projetor.
- **Desduplicação pela identidade do arquivo no disco**
  (`file_identity_key()`, novo): par (dispositivo, inode) via
  `stat()` — o mesmo arquivo por symlink, bind mount ou pasta
  repetida em `$LUNA_MODELS_DIR` tem o mesmo par, mesmo quando o
  `canonical()` falha em caminhos do Android. Sem isso, o `canonical`
  era a única proteção e o `resolve_model_path` não tinha nenhuma.
  Aplicada em `scan_models` (conjuntos separados para raízes e
  arquivos), em `resolve_model_path` (candidatos) e, por tabela, em
  `run`, `chat`, `auto`, `describe` e `models --all`. No Windows,
  sem `stat` POSIX, cai para o caminho canônico.
- `--help` avisa que mmproj nunca é escolhido como modelo.

**Verificação (observada, não inventada):**

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`):
  **0 erros, 0 warnings**.
- **Testes unitários: 546 verificações, 0 falhas** (eram 522 na 1.5.1;
  +24 novas em `teste_scan_selecao()`): LLM + mmproj do mesmo modelo
  na mesma pasta — o nome parcial resolve só o LLM, pedindo projetor
  resolve só o mmproj, nome que só bate no mmproj não resolve como
  modelo; escolha por número/nome ignora o projetor; mesma pasta por
  symlink (pasta + link) dá 1 entrada só no scan e 1 candidato só na
  resolução. Um teste novo nasceu errado (esperava que ".gguf" fosse
  ambíguo com 1 modelo rodável — mas com 1 só ele resolve) e foi
  corrigido no teste, não no código.
- **Reprodução do erro do Sergio, antes e depois:** com o binário
  1.5.1, `LUNA_MODELS_DIR` apontando para a pasta real + o link, o
  `describe -m LFM2.5-VL-450M` devolvia os mesmos 4 arquivos; com o
  binário 1.5.2, o `-m` resolve para o LLM e o `--mmproj` resolve
  para o projetor (o pipeline para depois, no `forward_embd`, porque
  o LLM do teste era um GPT-2 sintético — esperado). `luna run` com
  o nome parcial e LLM+mmproj lado a lado também resolve e roda.
- **Sem regressão:** `scan` acha os 2 modelos locais; `validate` OK
  no Qwen2.5-0.5B e no mini-gpt-teste; `run` em texto no Qwen2.5
  responde em português.
- **Versão:** `luna-lite 1.5.2` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
./build/luna describe -m LFM2.5-VL-450M \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image foto.jpg "descreva a imagem em português"
# Agora o -m resolve direto para o LLM, sem pedir para ser mais específico.
# O --mmproj pode ser só o nome parcial também:
#   --mmproj LFM2.5-VL-450M  -> resolve só o projetor
```

## 16. Norma de entrada do projetor é opcional — versão 1.5.3 (2026-12-05)

**O erro do Sergio no Termux:** com o luna 1.5.2, o comando

```bash
./build/luna describe -m /storage/emulated/0/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image /storage/emulated/0/foto.png "descreva a imagem em português"
```

carregava o modelo LFM2, validava o mmproj como OK (tipo lfm2,
SigLIP2 NaFlex, torre 12 camadas hidden 768 FF 3072, patch 16,
imagem 256, projeção 1024, unshuffle x2, GELU, 201 tensores,
98.1 MB), carregava a foto PNG (720x713 → smart resize 512x480,
sem tiling, 240 tokens de imagem) — e parava na última linha com:

```
encoder: falta o tensor 'mm.input_norm.weight' no mmproj.
```

### O que estava errado na premissa

A tarefa chegou com a hipótese de que o tensor existia com outro
nome e o encoder procurava o nome errado. **Não era isso.** A
verificação foi feita lendo o cabeçalho GGUF do arquivo real
(LiquidAI `LFM2.5-VL-450M-GGUF`, `mmproj-LFM2.5-VL-450m-Q8_0.gguf`,
201 tensores, 32 metadados) — só o cabeçalho, com os nomes dos 201
tensores, sem baixar o arquivo: os únicos tensores `mm.*` dele são
**`mm.1.bias`, `mm.1.weight`, `mm.2.bias` e `mm.2.weight`**. Não há
nenhum tensor com `norm` no nome no arquivo inteiro.

O nome `mm.input_norm.weight` estava certo, e é o único nome
possível — confirmado na fonte:

- **llama.cpp** `tools/mtmd/clip-impl.h`: `TN_MM_INP_NORM` =
  `"mm.input_norm"` (o `.weight` é o sufixo de peso do GGUF);
- **llama.cpp** `convert_hf_to_gguf.py`: o LayerNorm do projetor
  do HF (`multi_modal_projector.layer_norm`) é exportado como
  `mm.input_norm`;
- **llama.cpp** `tools/mtmd/clip.cpp`, `mtmd_graph_siglip::build`:
  o comentário diz **"in LFM2-VL input norm is optional"** — a
  norma só é aplicada quando `model.mm_input_norm_w` existe; sem
  ela, a normalização é pulada. É o forward do transformers com
  `projector_use_layernorm=False`: o HF `Lfm2VlMultiModalProjector`
  tem `layer_norm = None` nesse caso, então o `convert_hf_to_gguf`
  não escreve tensor nenhum.

Ou seja: o mmproj oficial do 450M **não tem** norma de entrada do
projetor — e o luna 1.5.2 exigia esse tensor como obrigatório
(`need("mm.input_norm.weight")` em `src/vision.cpp`), recusando um
mmproj oficial perfeitamente válido. O erro não era de nome, era de
obrigatoriedade.

### O que mudou

- **`src/vision.cpp` (`VisionEncoder::load()`):** `mm.input_norm`
  passou de obrigatório para **opcional** — o encoder carrega com
  ou sem ele. Quando o tensor EXISTE com o tamanho errado
  (esperado: `embedding_length * scale^2`, os canais depois do
  pixel-unshuffle, igual à entrada do `mm.1`), o load recusa com
  o motivo em pt-BR. `include/luna/vision.h` documenta a opção.
- **`src/vision.cpp` (`VisionEncoder::encode()`, passo 5):** o
  LayerNorm de entrada do projetor só é aplicado quando o tensor
  existe; sem ele, os embeddings vão direto para o `mm.1` + GELU
  + `mm.2` — exatamente o que o llama.cpp faz.
- **`include/luna/mmproj.h` / `src/mmproj.cpp`:** o validador
  registra `has_mm_input_norm` e o relatório do `luna mmproj`
  mostra a linha `norma de entrada do projetor: presente
  (mm.input_norm.weight)` ou `ausente (opcional — o encoder pula
  a normalização, como o llama.cpp)`. A validação também ficou
  mais rigorosa no outro sentido: um mmproj que só tem tensores
  `mm.*` auxiliares (ex: só `mm.input_norm`, sem `mm.1`/`mm.2`)
  agora é recusado com "o projetor não tem os lineares mm.1/mm.2"
  — antes ele passava, porque só se checava se existia algum
  `mm.*`. Um mmproj sem o projetor continua inválido; só a norma
  é que é opcional.
- **`tools/gerar_mmproj_teste.py`:** nova opção `--sem-norm`,
  que gera o mmproj sintético SEM `mm.input_norm.weight`, como o
  oficial do 450M (24 tensores em vez de 25).
- **`tests/teste_unidade.cpp`:** o fixture `escreve_mmproj_minimo`
  ganhou `sem_norm`, `norm_dims` (para testar a norma com tamanho
  errado) e `sem_projetor`; a norma agora é escrita com o tamanho
  certo (`emb*4`) em vez do fixo 256. Testes novos: mmproj sem
  norma valida OK (`has_mm_input_norm == false`) e é compatível
  com lfm2; norma com tamanho errado é recusada citando
  `mm.input_norm`; mmproj sem `mm.1`/`mm.2` é recusado citando o
  projetor; o encoder carrega um mmproj sem norma, codifica, e
  imagens diferentes (vermelho x azul) geram embeddings diferentes
  e finitos; o encoder recusa o mmproj sem projetor citando
  `mm.1.weight`.

**Verificação (observada, não inventada):**

- **Build do zero** (Release, `-Wall -Wextra`, `LUNA_BUILD_TESTS=ON`):
  **0 erros, 0 warnings**.
- **Testes unitários: 574 verificações, 0 falhas** (eram 546 na
  1.5.2; +28 novas). O primeiro run falhou em 3 checagens e revelou
  o buraco no validador (mmproj sem `mm.1`/`mm.2` passava) — o
  validador foi endurecido e os testes passaram.
- **`luna mmproj` com o gerador `--sem-norm`:** resultado OK
  (mmproj válido), com a linha nova `norma de entrada do projetor:
  ausente (opcional — ...)`. Com norma, a linha diz `presente
  (mm.input_norm.weight)`.
- **`luna describe` sintético** (LFM2 + mmproj sintético + PNG
  16x16, `--max 20`): com mmproj sem norma roda até o fim (64
  tokens de imagem, 1 vista) e a imagem vermelha gera saída
  diferente da azul — o sinal atravessa o projetor sem a norma.
  Com norma também roda. (Saída sem sentido, esperado: os pesos
  dos modelos sintéticos são aleatórios/não treinados.)
- **Sem regressão:** `scan` acha os 2 modelos locais (Qwen2.5-0.5B
  e mini-gpt-teste); `validate` OK nos dois; `run` em texto no
  Qwen2.5 responde em português ("Recursão é um conceito
  matemático usado para repetir a mesma expressão ou sequ...",
  20 tokens, 5.81 tok/s).
- **Versão:** `luna-lite 1.5.3` (`--version`, README, esta seção).
  Publicado no GitHub junto com a 1.5.2 em 2026-12-05, commit
  `989a213b` (branch `main`, `seekcontato/Luna.cpp`).

**Resultado real no celular do Sergio (2026-12-05, após o pull do
commit `989a213b` + rebuild):** o comando acima rodou até o fim —
**62 tokens gerados em 5,6 s (11,0 tok/s), 240 tokens de imagem**.
A descrição acertou que é o Sonic the Hedgehog e as cores vibrantes,
mas leu o texto do topo como “Não aumente ou diminua” quando na foto
está escrito **“NÃO AUMENTE O BRILHO!”** — a leitura de texto (OCR)
do 450M é o ponto fraco a testar em seguida (prompt focado em
transcrever o texto, ou o LFM2.5-VL-1.6B com o mmproj dele, com
atenção à RAM: 1,6B + mmproj passa de 1,2 GB).

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
./build/luna describe -m /storage/emulated/0/Modelos/LFM2.5-VL-450M-Q4_K_M.gguf \
  --mmproj /storage/emulated/0/Modelos/mmproj-LFM2.5-VL-450m-Q8_0.gguf \
  --image /storage/emulated/0/foto.png "descreva a imagem em português"
# Agora o encoder não para mais no mm.input_norm: a descrição da
# foto do Sonic deve ser gerada. A qualidade da descrição com o
# modelo real só se confirma aqui — os pesos reais não existem
# nesta VM.
```

## 17. Aceleração por GPU (Vulkan compute) — versão 1.6.0 (2026-12-05)

**O pedido do Sergio:** depois de comparar o luna com o llama.cpp,
ele escolheu "Aceleração por GPU" como o próximo recurso. Até a 1.5.3
o luna era só CPU (com dotprod/AVX2 no `fastmm.cpp`).

### 17.1 O que foi investigado antes de escrever qualquer código

**O celular do Sergio:** Samsung A32, Helio G80, GPU **Mali-G52 MC2**,
~1,2 GB de RAM livre, Android via Termux. Três rotas possíveis:

| Rota | Veredito | Motivo |
|---|---|---|
| **CUDA** | impossível | Só existe em GPU NVIDIA. Não há no celular (nem nesta VM). |
| **OpenCL** | não usada | O driver OpenCL do fornecedor mora em `/vendor` e não é exposto de forma estável para apps do Termux (sem pacote de headers/loader confiável); o backend OpenCL do próprio llama.cpp é menos mantido que o Vulkan. Observação externa: o projeto amv-runtime usa OpenCL no Mali-G68 (Galaxy A35/A53) e Vulkan no resto — ou seja, OpenCL até existe em alguns Mali, mas não é o caminho padrão. |
| **Vulkan compute** | **escolhida** | É o caminho documentado para GPU no Android: o llama.cpp roda com `GGML_VULKAN=ON` no Termux, usando o `libvulkan.so` do sistema, sem root (ex: MERaLiON-2B-3B validado num Honor Magic 8 Pro Air via Termux + llama.cpp Vulkan; o README do pocket-agent documenta `pkg install vulkan-loader-android vulkan-headers shaderc` + `-DGGML_VULKAN=ON`). O Mali-G52 tem Vulkan 1.1 com compute shaders. |

**Dois avisos honestos antes de qualquer promessa de velocidade:**

1. **A GPU não soma RAM.** No Mali a memória é unificada: CPU e GPU
   usam a mesma RAM. O par LFM2.5-VL-1.6B + mmproj (697 + 556 MB)
   continua não cabendo em 1,2 GB livres, com ou sem GPU.
2. **O ganho é incerto no decode.** Gerar um token por vez é GEMV
   (matriz x vetor), limitado pela leitura da RAM — e a GPU lê a
   mesma RAM. O ganho claro é no **prefill** (GEMM, lote de até 32
   tokens: o peso é lido uma vez para 32 tokens) e na cabeça de
   projeção (vocab 151936 linhas). Num Mali de 2 núcleos, o ganho
   pode ser pequeno ou até zero no decode — por isso a 1.6.0 traz
   `luna gpu bench` e `LUNA_GPU=0` para medir no aparelho real, em
   vez de afirmar um número. O amv-runtime relata que, em alguns
   aparelhos médios, a GPU não ganhou da CPU na geração de tokens.

### 17.2 O que foi implementado

**Arquivos novos:** `include/luna/gpu.h`, `src/gpu.cpp`,
`shaders/gemm.comp`, `cmake/spv_to_header.cmake`.

- **Detecção (`luna gpu`):** abre o `libvulkan.so` com `dlopen` em
  tempo de execução (nunca linkado — o binário sobe normalmente sem
  Vulkan instalado), cria instância Vulkan 1.0, enumera os
  dispositivos físicos, escolhe o melhor com fila de compute
  (discreta > integrada > virtual > CPU) e mostra nome, driver,
  versão da API e o motivo quando não há GPU. Sem Vulkan no build,
  sem loader ou sem dispositivo, o relatório diz isso em pt-BR.
- **Compute shader (`shaders/gemm.comp`, SPIR-V embutido no binário):**
  `y[b, i] = sum_j W[i, j] * x[b, j]`, uma invocação por elemento de
  saída — o lote vira GEMM e o token único vira GEMV. Dois modos:
  **F32** (pesos float direto) e **Q4_K** (dequant no shader, com a
  mesma fórmula do `dequant_q4_K`/`gsm_k4`: valor =
  `d*escala*q - dmin*min`). A ordem de soma dentro de uma linha é a
  mesma do caminho genérico de CPU, então o resultado bate com a CPU
  a menos de arredondamento float. O shader é compilado com
  `glslangValidator -V` no build e validado com `spirv-val`.
- **Offload do matmul:** os 5 backends ganharam o mesmo gancho de
  uma linha no início de cada `matmul` (e no `matmul_batch` do
  Qwen2/Qwen3): `if (gpu_matmul(...)) return;` — quando devolve
  false, o caminho de CPU de sempre roda, sem mudar nada. Só tenta
  a GPU quando o matmul tem **>= 1M MACs** (n_in*n_out*lote) — os
  matmuls pequenos (ex: atenção 896x896) ficam na CPU, onde o custo
  de despachar superaria o ganho.
- **Cache de pesos na GPU:** cada tensor é enviado uma vez só e fica
  num VkBuffer (a chave é ponteiro + tamanho + impressão digital do
  conteúdo, para o caso de um mmap novo reutilizar o mesmo endereço
  com outro conteúdo). `gpu_cache_clear()` é chamado ao carregar
  outro modelo (`load_model_smart`, `src/engine.cpp`).
  `LUNA_GPU_CACHE=0` desliga o cache (sobe o peso a cada matmul).
- **Controle por ambiente:** `LUNA_GPU=auto` (padrão: usa se houver,
  CPU se não houver, em silêncio), `LUNA_GPU=0` (só CPU),
  `LUNA_GPU=1` (exige a GPU: avisa uma vez em stderr se ela não
  existir, mas **ainda cai para a CPU** — nunca trava a geração).
- **`luna gpu bench`:** matrizes sintéticas determinísticas
  (1024x1024, lote 8) em F32 e Q4_K; mede a referência de CPU e,
  quando há GPU, a GPU e o `max |GPU-CPU|`. Sem GPU, mostra só a
  referência e diz que a GPU não fez o matmul (exit 0 — fallback é
  o comportamento desenhado, não erro).
- **Build condicional (`CMakeLists.txt`, `LUNA_VULKAN`, padrão OFF):**
  o build padrão continua compilando em qualquer lugar, sem headers
  de Vulkan. Com `-DLUNA_VULKAN=ON` é preciso `vulkan-headers` +
  `glslangValidator` (Termux: `pkg install vulkan-headers
  vulkan-loader-android shaderc`; Ubuntu: `apt install libvulkan-dev
  glslang-tools`). O shader é compilado para SPIR-V e embutido como
  header C gerado (`gpu_spirv.h`, via `cmake/spv_to_header.cmake`,
  sem depender de Python nem de `xxd`). Mesmo no build com Vulkan,
  o `libvulkan.so` **não é linkado** (`ldd` não mostra libvulkan) —
  é `dlopen` puro.
- **Referência em CPU da matemática do shader**
  (`gpu_reference_gemm`, `src/gpu.cpp`): F32 e Q4_K escritos direto
  do layout do bloco, sem chamar `dequant_q4_K` — é o que os testes
  e o `luna gpu bench` usam para conferir o shader.
- **Versão:** `luna-lite 1.6.0` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

### 17.3 O que NÃO foi (e por quê)

- **Q8_0 / Q5_0 / Q6_K / outros tipos na GPU:** só F32 e Q4_K têm
  shader na 1.6.0 — são os tipos dos modelos que o Sergio roda
  (Qwen2.5-0.5B e LFM Q4_K_M; MiniGPT de teste é F32). Os demais
  usam o caminho rápido de CPU (`fastmm`) ou o genérico, como antes.
  Cada tipo novo é um kernel a mais no shader.
- **Atenção, normas e embeddings na GPU:** só o matmul foi para a
  GPU. O resto do forward continua na CPU — o matmul é o gargalo
  (a cabeça de projeção sozinha é ~29% do custo do modelo).
- **Visão na GPU:** o encoder ViT (`src/vision.cpp`) continua na
  CPU. O `matmul_batch` dele não usa o gancho da GPU nesta versão.
- **OpenCL e CUDA:** ver §17.1 — fora do escopo por decisão, não
  por esquecimento.
- **Nenhum ganho medido num aparelho real:** não há GPU nesta VM
  (ver §17.4) — o `luna gpu bench` no celular do Sergio é o teste
  que falta. Não há número de tok/s com GPU neste documento porque
  não há onde medir aqui.

### 17.4 Testes e validação (resultados observados)

- **Build do zero, padrão (sem Vulkan)** (Release, `-Wall -Wextra`,
  `LUNA_BUILD_TESTS=ON`, log em `/tmp/luna160-build-off.log`):
  **0 erros, 0 warnings**.
- **Build do zero, com Vulkan** (`-DLUNA_VULKAN=ON`, log em
  `/tmp/luna160-build-vk.log`): **0 erros, 0 warnings**; o shader
  compila (`glslangValidator -V`) e o SPIR-V passa no `spirv-val`
  (8.772 bytes, `gemm.spv`).
- **Testes unitários (`./build/luna_testes`): 598 verificações,
  0 falhas** (eram 574 na 1.5.3; +24 novas em `teste_gpu()`).
  O build com Vulkan passa os mesmos testes (599 linhas `ok:` no
  log — a diferença de 1 é artefato de intercalação stdout/stderr
  na contagem, não um teste a mais; 0 falhas nos dois).
  `teste_gpu()` cobre: `LUNA_GPU=0` desliga (gpu_matmul devolve
  false sem tocar na saída), sonda estável e sem crash sem GPU,
  relatório não vazio, referência F32 == dot direto (37x53, lote 3),
  referência Q4_K == `dequant_q4_K` + dot (n_in 256, 300 e 512 —
  o 300 exercita a cauda não múltipla de 256), tipo sem suporte
  (Q8_K) e argumentos inválidos recusados, `gpu_cache_clear()`.
- **ASan/UBSan** (Debug, `-fsanitize=address,undefined`,
  build sem Vulkan): testes passam, `luna gpu bench` e `luna run`
  no mini-gpt rodam sem nenhum erro de sanitizador.
- **Sem GPU nesta VM (o fato central):** `vulkaninfo` devolve
  `vkCreateInstance: Found no drivers!`. O `luna gpu` do build
  com Vulkan acha o loader (`libvulkan.so.1` existe) e relata
  `0 dispositivos — vkCreateInstance falhou (sem driver Vulkan
  neste aparelho)`; o do build padrão diz que foi compilado sem
  Vulkan. Nos dois, `luna gpu bench` roda a referência de CPU
  (F32 0,76 GFLOP/s; Q4_K 0,61 GFLOP/s — referência em double,
  lenta de propósito, não é o matmul de produção) e diz que a GPU
  não fez o matmul, exit 0.
- **Fallback com GPU exigida:** `LUNA_GPU=1 ./build-vulkan/luna
  run qwen2.5 ...` imprime **uma vez** `[gpu] GPU exigida por
  LUNA_GPU=1, mas indisponivel (vkCreateInstance falhou...) —
  caindo para CPU.` e gera a resposta normalmente (20 tokens,
  6,03 tok/s).
- **Sem regressão nos modelos locais reais:**
  - `validate` OK em Qwen2.5-0.5B Q4_K_M e mini-gpt-teste
    (nos dois builds).
  - `run` Qwen2.5 em português ("Explique o que e recursao..."):
    20 tokens, resposta correta, nos dois builds.
  - `bench` Qwen2.5-0.5B: build padrão — prefill 5,64/8,10 tok/s
    (1x1/lote), decode 7,01 tok/s; build com Vulkan (CPU, sem GPU)
    — 6,67/8,28 tok/s, decode 6,15 tok/s. Na faixa do 1.5.3
    (~6 tok/s) — o gancho da GPU não custa nada quando ela não
    existe.
  - `verify` mini-gpt-teste: top-1 igual SIM, OK. `scan` acha os
    2 modelos locais.
- **Atenção — o SDK Vulkan sumiu desta VM no meio do trabalho:**
  um reinício do serviço apagou os pacotes instalados via apt
  (`libvulkan-dev`, `glslang-tools`, `vulkan-tools` — fora de
  `~/workspace`, portanto efêmeros). Os binários `build-vulkan/`
  já compilados continuam funcionando (o loader `libvulkan.so.1`
  faz parte da imagem base), e todos os resultados acima foram
  medidos com eles. Mas **recompilar a variante com Vulkan aqui
  exige reinstalar o SDK** (`apt install libvulkan-dev
  glslang-tools`) — a reinstalação pediu aprovação e o prazo
  expirou sem resposta, então não foi refeita. O build padrão
  (sem Vulkan) não precisa de nada disso e recompila normalmente.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
# 1. Instale o necessário para o build com Vulkan (só na primeira vez):
pkg install vulkan-headers vulkan-loader-android shaderc
# 2. Recompile com a GPU ligada:
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_VULKAN=ON
cmake --build build -j$(nproc)
# 3. Veja se o celular enxerga a GPU (Mali-G52):
./build/luna gpu
# 4. Compare GPU vs CPU no matmul sintético:
./build/luna gpu bench
# 5. Rode um modelo e compare com a CPU (LUNA_GPU=0):
./build/luna bench Qwen2.5-0.5B
LUNA_GPU=0 ./build/luna bench Qwen2.5-0.5B
# Se a GPU não aparecer no passo 3, rode `vulkaninfo --summary` no
# Termux: sem ICD (driver) exposto, o luna cai para CPU sozinho —
# não é bug, é o aparelho sem driver Vulkan acessível.
```

## 18. GPU mais rápida (ou: a GPU da 1.6.0 era mais lenta que a CPU) — versão 1.6.1 (2026-12-05)

**O pedido do Sergio:** "Melhore" — depois de testar a 1.6.0 no celular
e ver a GPU perder feio para a CPU.

**O resultado no celular dele (Mali-G52 MC2, Vulkan 1.1.131, Termux),
bench do Qwen2.5-0.5B, 1.6.0:**

| | com GPU | só CPU (`LUNA_GPU=0`) |
|---|---|---|
| prefill (1x1) | 1,30 tok/s | 8,29 tok/s |
| prefill (lote) | 3,19 tok/s | 12,81 tok/s |
| decode | 1,78 tok/s | 8,04 tok/s |

A GPU deixava **4–6x mais lento**. A 1.6.1 existe para corrigir isso —
e, se não corrigir no aparelho real, para ao menos não deixar a GPU
atrapalhar: o padrão passa a ser o caminho mais rápido.

### 18.1 A causa (investigação)

O shader da 1.6.0 (`shaders/gemm.comp`, uma thread por elemento de
saída) tinha três problemas, em ordem de importância:

1. **Cada thread lia a linha inteira do peso sozinha, sem reuso.**
   No prefill em lote, o mesmo peso era lido da RAM uma vez **por
   token do lote** (14x no bench do Qwen2.5-0.5B). No Mali a RAM é
   unificada e a banda é o gargalo do GEMM — ler 14x o peso é 14x
   o tempo de memória. E a ativação `x` também era relida por cada
   linha de saída. Nenhuma memória compartilhada, nenhum tiling.
2. **Carga byte a byte no Q4_K.** Cada byte de `qs` custava uma
   leitura de palavra inteira (`byte_no`: carrega o `uint`, desloca
   e mascara) — e a escala/min era recalculada do mesmo jeito.
   Cada MAC custava ~10 instruções escalares, sem vetorização.
3. **Sincronização por matmul.** Cada `gpu_matmul` faz
   `vkUpdateDescriptorSets` + grava o command buffer + `vkQueueSubmit`
   + espera o fence. São ~169 matmuls por `forward_batch` no Qwen2.5-0.5B.
   O custo por despacho no Mali é da ordem de dezenas de microssegundos —
   relevante, mas **não** explica 26 ms por matmul no prefill em lote
   (4,39 s / 169 matmuls): o culpado principal é o shader (1), não o
   despacho. Por isso a 1.6.1 reescreve o shader e deixa o despacho
   como está — juntar despachos por camada (submeter vários matmuls e
   esperar uma vez só) fica para uma próxima versão, se o bench no
   celular mostrar que ainda falta.

Outras hipóteses investigadas e descartadas como causa principal:

- **Cache de pesos:** funcionava — o peso subia uma vez só para a GPU
  (o `luna gpu` mostrava o cache cheio). Não era re-upload por matmul.
- **Transferência host↔GPU:** no Mali a memória é unificada; `x`/`o`
  são poucos KB por matmul. Não explica segundos.
- **Threshold de 1M MACs baixo demais:** contribuía (o decode mandava
  os matmuls FF de 4,3M MACs para a GPU), mas o prefill em lote
  (61M MACs por matmul FF) também perdia — então o problema não era
  só o limiar.

### 18.2 O que mudou

**1. Shader com tiling (`shaders/gemm.comp`, reescrito).** Cada
workgroup (256 threads) calcula um bloco de **32 linhas de saída x 8
do lote** e percorre K em fatias de 32, com o peso e a entrada na
memória compartilhada:

- O peso da fatia é carregado **uma vez** e reutilizado pelos 8
  tokens do lote; a entrada é carregada uma vez e reutilizada pelas
  32 linhas. Tráfego de pesos por matmul cai de ~8x para ~1x.
- A fatia de 32 casa exatamente com o sub-bloco de 32 valores do
  Q4_K (mesma escala/min) — a escala é calculada uma vez por
  (linha, fatia), não uma vez por valor.
- Os 32 bytes de `qs` da fatia são carregados 4 de cada vez numa
  palavra só (antes: 1 palavra por byte).
- A acumulação continua na mesma ordem da CPU (fatia por fatia, k
  crescente), em float — o resultado bate com a referência.

**2. GEMV (lote 1 = decode) fica na CPU por padrão.** Gerar um token
por vez é matriz x vetor, limitado pela leitura da RAM — e a GPU lê a
mesma RAM, com um shader que (mesmo com tiling) não tem lote para
reutilizar o peso. No bench da 1.6.0 o decode na GPU foi 1,78 tok/s
contra 8,04 tok/s na CPU. `LUNA_GPU_GEMV=1` reativa o offload do
decode, para experimentar. O `luna gpu bench` agora mostra a linha
`GEMV (lote 1): CPU por politica ...`.

**3. Limiar de offload subiu de 1M para 8M MACs** (só GEMM com lote
>= 2 e >= 8M MACs vai para a GPU). Ajustável sem rebuildar:
`LUNA_GPU_MIN_MACS=N` (em MACs). A decisão virou função pura e
testável (`gpu_would_offload`, `include/luna/gpu.h`).

**4. Pesos em memória device-local quando o aparelho oferece**
(`src/gpu.cpp`, `make_buffer(..., prefer_device_local)`). Na 1.6.0
todo buffer era `HOST_VISIBLE|HOST_COHERENT` — no Mali esse tipo pode
ser lido sem cache pela GPU. Agora o peso tenta primeiro
`DEVICE_LOCAL|HOST_VISIBLE` (na memória unificada é a mesma RAM, mas
é o caminho rápido da GPU), com fallback para os tipos antigos. O
scratch de entrada/saída continua host-coerente.

**5. Referência com tiling em CPU** (`gpu_reference_gemm_tiled`,
`src/gpu.cpp`): espelha o shader passo a passo e é testada contra a
referência direta — valida a matemática do tiling sem precisar de GPU.

**O que NÃO mudou (de propósito):** o despacho continua síncrono por
matmul (um fence por matmul); Q8_0/Q5_0/Q6_K e a visão continuam na
CPU; o fallback automático e o `LUNA_GPU=0` continuam funcionando.

### 18.3 Testes e validação (resultados observados)

- **Build do zero, padrão (sem Vulkan)** (Release, `-Wall -Wextra`,
  log `/tmp/luna161-build-off.log`): **0 erros, 0 warnings**.
- **Build do zero, com Vulkan** (`-DLUNA_VULKAN=ON`, log
  `/tmp/luna161-build-vk2.log`): **0 erros, 0 warnings**; shader
  novo compila (`glslangValidator -V`) e o SPIR-V passa no
  `spirv-val` (10.808 bytes).
- **Testes unitários: 643 verificações, 0 falhas** no build padrão e
  **644 no build com Vulkan** (a diferença de 1 é a contagem de
  `ok:` do `gpu_built_with_vulkan()` entre builds, 0 falhas nos
  dois). Novas em `teste_gpu()`: política de offload (GEMV na CPU,
  limiar, `LUNA_GPU_MIN_MACS`, `LUNA_GPU_GEMV=1`, tipo sem shader)
  e referência com tiling == referência direta em F32 e Q4_K
  (n_in 37/256/300/512/896, lotes 1/2/3/8/9/14 — fora do múltiplo
  do bloco, para exercitar as bordas).
- **ASan/UBSan** (Debug, build sem Vulkan): testes passam, sem nenhum
  erro de sanitizador.
- **O SDK Vulkan desta VM foi restaurado** a partir dos .deb em cache
  (`/var/cache/apt/archives`: `glslang-tools`, `libvulkan-dev`,
  `spirv-tools`, `vulkan-tools` — `dpkg -i`, sem rede). Foi o que
  permitiu recompilar o build com Vulkan e o shader novo aqui.
- **Shader novo rodando de verdade — SwiftShader (Vulkan por software,
  `VK_ICD_FILENAMES=/opt/meta-chromium/vk_swiftshader_icd.json`):**
  `luna gpu bench` — F32 GPU 0,07 GFLOP/s e Q4_K 0,08 GFLOP/s, com
  `max |GPU-CPU|` 2,4e-07 (F32) e 2,3e-04 (Q4_K): **correto**.
  A primeira versão do shader com tiling mediu 0,05/0,04 GFLOP/s;
  a reestruturação da carga (escala e palavra de `qs` uma vez por
  thread, §18.2) subiu para 0,07/0,08.
- **Por que o número no SwiftShader é baixo (e por que ele não decide
  nada):** o SwiftShader executa o shader na CPU, com barreiras de
  workgroup caras — o shader com tiling tem 2 barreiras por fatia K
  e o shader antigo, nenhuma. No SwiftShader o shader antigo media
  0,20/0,14 GFLOP/s (mais rápido que o novo!). Isso **não** quer
  dizer que o novo é pior no Mali: no hardware real a barreira é
  barata e o que manda é o tráfego de memória — e é nisso que o
  tiling ganha (peso lido 1x em vez de 8x por matmul). O número do
  SwiftShader aqui só prova **correção**, não velocidade. A
  velocidade no Mali só se mede no celular do Sergio.
- **Fim a fim no SwiftShader (`luna verify` Qwen2.5-0.5B, 17 tokens,
  referência 1x1 na CPU vs lote na GPU): top-1 igual SIM, resultado
  OK.** `max |dlogit|` 0,44 (média 0,069) — a CPU pura dá 0,00, então
  os 0,44 vêm do acúmulo em float do shader (a referência soma em
  double). É erro de arredondamento, não erro de matemática: o
  top-1 não mudou. Em amostragem com temperatura, um logit perto do
  empate pode trocar de ordem — aceitável para geração, e o `verify`
  existe para detectar isso.
- **Sem regressão nos modelos locais reais (build padrão):**
  `validate` OK em Qwen2.5-0.5B e mini-gpt-teste; `scan` acha os 2
  modelos; `run` Qwen2.5 em português OK; `bench` Qwen2.5-0.5B
  (CPU): prefill 5,84/6,96 tok/s (1x1/lote), decode 6,11 tok/s —
  na faixa da 1.6.0, o gancho novo não custa nada quando a GPU não
  está sendo usada.
- **Versão:** `luna-lite 1.6.1` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

### 18.4 O que ainda não se sabe (honesto)

- **Se o prefill em lote no Mali ficou mais rápido que a CPU.**
  O tiling ataca a causa medida (tráfego de pesos 8x), mas o número
  que importa é o `bench` no celular. Se o prefill em lote
  continuar abaixo dos 12,81 tok/s da CPU, o próximo passo é o
  despacho em lote por camada (submeter os matmuls da camada e
  esperar uma vez só) — e, se nem isso ajudar, desligar o offload
  por padrão e deixar a GPU só para experimento.
- **O decode continua na CPU por decisão** — não é falta de tentativa:
  é o resultado medido (1,78 vs 8,04 tok/s na 1.6.0).

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
pkg install vulkan-headers vulkan-loader-android shaderc
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_VULKAN=ON
cmake --build build -j$(nproc)
./build/luna --version   # tem que mostrar 1.6.1
./build/luna gpu         # Mali-G52, Vulkan 1.1, disponivel: sim
./build/luna gpu bench   # F32 e Q4_K na GPU + linha "GEMV (lote 1): CPU por politica"
./build/luna bench Qwen2.5-0.5B        # com GPU (prefill em lote)
LUNA_GPU=0 ./build/luna bench Qwen2.5-0.5B   # so CPU, para comparar
# Para experimentar o decode na GPU (deve continuar mais lento):
LUNA_GPU_GEMV=1 ./build/luna bench Qwen2.5-0.5B
# Para mexer no limiar sem rebuildar (em MACs; padrao 8M):
LUNA_GPU_MIN_MACS=2000000 ./build/luna bench Qwen2.5-0.5B
```

## 19. GPU corrigida de verdade: 1 submit por forward, GEMV sem shared, Q4_K reempacotado — versão 1.6.2 (2026-12-05)

O teste no celular mostrou que o tiling da 1.6.1 **não** resolveu:
prefill em lote na GPU 4,73 tok/s contra 13,03 tok/s da CPU, no
Qwen2.5-0.5B. O Sergio pediu pesquisa para corrigir — relatório
completo em `../research_notes/mali-g52-vulkan-gemm-slow-20261205-2327/report.md`
(Arm Mali Best Practices + Chips and Cheese + llama.cpp #9464).
A 1.6.2 aplica as correções do relatório, nesta ordem, e documenta
o que foi medido aqui e o que só se confirma no celular.

### 19.1 O diagnóstico antes da correção (medido no código, 1.6.1)

- **~169 submits + waits + fences por token de decode** no
  Qwen2.5-0.5B (24 camadas × 7 matmuls + LM head), e 168 por chunk
  de prefill: cada `gpu_matmul` fazia 1 submit + 1 wait + 1 fence
  + 1 update de descritores + 1 readback da saída. Com 5–10 µs
  de overhead por submit no driver Mali, só o overhead já passa
  de 1 ms por token — antes de qualquer conta.
- **O shader com tiling era o pior possível para a Mali:** a Mali
  **não tem memória compartilhada dedicada** — `shared` em Vulkan
  é RAM do sistema; copiar global→shared só polui o cache, e cada
  shader core só hospeda **1 workgroup com memória local**. O tile
  32×8 com 256 threads e barreira por fatia destruía a ocupação
  (~2 workgroups residentes no MC2, contra ~8–16 que caberiam com
  workgroups pequenos).
- **A GPU estava a ~5% do teto de banda:** decode 1,8 tok/s =
  ~0,72 GB/s de 14,4 GB/s. O problema era overhead, ocupação e
  dequantização — não a memória.
- **Contexto externo:** o próprio llama.cpp perde feio no
  Mali/Android (discussão #9464: CPU 1,5 s vs Vulkan 24 s).
  Teto realista no G52: ~18 tok/s decode, nunca 10x a CPU.

### 19.2 O que mudou

1. **Um único submit por forward pass (correção 1).**
   `gpu_matmul_multi(x, n_in, batch, items, n_items)` novo em
   `include/luna/gpu.h` / `src/gpu.cpp`: os matmuls de um grupo
   que compartilham a mesma entrada (Q/K/V; gate/up) vão num
   único command buffer, um único `vkQueueSubmit`, um único fence,
   com push constants para as formas. Nada de submit/wait/fence
   por matmul ou por camada. Os backends Qwen2 (prefill e decode),
   Qwen3 (prefill), LFM2 e LFM3 (decode) agrupam Q/K/V e gate/up
   e caem para a CPU se o grupo falhar. O GPT-2 já tem QKV fundido
   num tensor só e não precisou de grupo.
   - Contadores novos (`GpuStats`, `gpu_stats()`,
     `gpu_stats_reset()`, `gpu_diag()`): matmuls, grupos,
     dispatches, submits, waits, updates de descritores, bytes de
     readback, tempo de host em submit+wait e **tempo de GPU por
     timestamp queries** (2 queries ao redor dos dispatches).
     `luna gpu` e `luna gpu bench` mostram o diagnóstico.
   - `luna gpu bench` ganhou a **comparação soltas vs grupo**
     (3× Q4_K 1024×1024, lote 8, 10 repetições): mesma matemática,
     submits diferentes.
2. **GEMV dedicado para o decode (correção 2).** O shader antigo
   `shaders/gemm.comp` (tiling 32×8, 256 threads, `shared`,
   `barrier()` por fatia) foi **apagado**. O novo
   `shaders/gemv.comp`: 1 linha por workgroup, 64 threads, **sem
   `shared`, sem `barrier()`**, redução por subgroup
   (`subgroupAdd`), cargas `uvec4` (128 bits), dequantização em
   registradores. Duas variantes compiladas da mesma fonte: entrada
   x em F32 (`kGemvSpv`) e x em FP16 empacotado (`kGemvF16Spv`,
   `-DX_FP16`, `unpackHalf2x16` — núcleo do GLSL, não precisa da
   feature `shaderFloat16`).
3. **Repack do Q4_K no carregamento (correção 3).** O loop quente
   nunca mais toca o super-bloco nativo de 144 B. Na carga, cada
   peso Q4_K é convertido uma vez (e guardado em cache na GPU) para
   o layout coalescido: por linha, `[escalas: ngroups FP16]`
   `[mínimos: ngroups FP16]` `[nibbles: ngroups*16 B]`, um grupo =
   32 pesos consecutivos, escala = d·sc (FP16), mínimo = dmin·mn
   (FP16), byte k do grupo = (peso[2k+1] << 4) | peso[2k]. Novas
   funções `gpu_repack_q4k` / `gpu_repacked_q4k_row_bytes` e a
   referência de CPU `gpu_reference_gemm_repacked` (usada nos
   testes). Arredondamento FP16 das escalas: ~5e-4 relativo.
4. **Caminho de dados FP16 com acumulação FP32 (correção 4).**
   A variante FP16-x empacota a entrada em FP16 no host (x zerado
   até múltiplo de 32 para Q4_K / 4 para F32, sem checagem de
   limite no loop quente) e o shader acumula em FP32. O resultado
   foi verificado contra a CPU nas duas variantes (ver §19.3).
   `LUNA_GPU_F16_X=0` força a variante F32 (diagnóstico).
5. **Workgroups ≤ 64 threads, buffers persistentes (correção 5).**
   Workgroup 64 (múltiplo do subgroup do dispositivo — 4 no
   SwiftShader, 8 ou 16 no Mali), cargas de 128 bits, nenhuma
   barreira (não há hazard: cada linha é de um único workgroup),
   pesos e saídas em buffers persistentes em memória unificada,
   sem map/unmap por token. A instância Vulkan agora pede API 1.1
   (com fallback para 1.0): as structs de subgroup e de features
   1.2 só são preenchidas quando a versão pedida é >= 1.1 —
   `luna gpu` mostrava "subgroup: 0" antes disso e agora mostra o
   valor real (4 no SwiftShader). `timestampValidBits` passou a
   ser lido da fila de compute (`VkQueueFamilyProperties`), não
   dos limites do dispositivo (onde não existe).
6. **Fallback honesto (correção 6 — decisão).** O decode continua
   na CPU por padrão (`LUNA_GPU_GEMV=1` reativa o GEMV na GPU) e
   o prefill em lote continua sendo o único offload padrão. Se o
   teste no celular mostrar que nem o prefill em lote na GPU
   supera a CPU, o próximo passo é documentado na §19.5 — não
   perseguir o gap além disso. Nova válvula:
   `LUNA_GPU_PREFILL=0` força o prefill na CPU (modo
   GPU-decode/CPU-prefill para experimento).

### 19.3 Validação (medido aqui — SwiftShader, GPU por software)

Build Release `-Wall -Wextra`: **0 erros / 0 warnings nos dois
builds** (padrão e `-DLUNA_VULKAN=ON`). ASan/UBSan (build
`-DLUNA_VULKAN=ON`): limpo. **Testes unitários: 682 checks
(681 com GPU presente — um check só roda sem GPU), 0 falhas** nos
dois builds; a 1.6.1 tinha 643/644. Testes novos: referência do
repack (F32 e Q4_K, vários formatos), política de grupo
(`gpu_would_offload_multi`, `LUNA_GPU_PREFILL`), stats/diagnóstico
e `gpu_matmul_multi` com `LUNA_GPU=0` (retorna false sem tocar nas
saídas).

- **Correção numérica do shader novo vs CPU** (`luna gpu bench`):
  F32 GPU 0,24 GFLOP/s, max |GPU-CPU| = 4,3e-05 (OK); Q4_K GPU
  0,13 GFLOP/s, max |GPU-CPU| = 0,0406, relativo 2e-04 (OK —
  tolerância agora é relativa). O 0,04 absoluto **não é bug no
  repack**: com `LUNA_GPU_F16_X=0` (x em F32) o Q4_K dá max diff
  **1,07e-04** — o repack e o shader estão exatos; os 0,04 são o
  arredondamento FP16 das ativações (~5e-4 por elemento, que
  cresce com a magnitude da saída — os pesos Q4_K do bench vão
  até 15, então a saída é ~100x maior que no caso F32). Para
  referência: a 1.6.1 media 0,08 GFLOP/s nos dois — o shader novo
  é ~3x mais rápido que o com tiling **no SwiftShader** (onde a
  barreira é cara); isso não prova nada sobre o Mali, só que o
  shader antigo era ruim até no software.
- **Diagnóstico antes/depois (o ponto central da 1.6.2):**
  20 matmuls soltos = **20 submits**; a comparação de grupo
  (3× Q4_K 1024×1024, lote 8): **30 submits soltos vs 10 submits
  em grupo** (3x menos submits, mesma matemática, mesmo
  max |GPU-CPU|). No SwiftShader o tempo por grupo não mudou
  (190 ms solto vs 180 ms grupo — o renderizador de software é
  dominado pelo kernel, o submit é desprezível lá); no Mali o
  submit é o gargalo, e é isso que o celular vai medir. Timestamp
  queries funcionam: kernel 1030 ms vs submit+wait 1033 ms no
  bench (no SwiftShader o wait é o kernel).
- **Fim a fim no Qwen2.5-0.5B (`luna verify`, 17 tokens):**
  top-1 igual SIM, resultado OK, nos três modos:
  - prefill na GPU, decode na CPU (padrão): max |dlogit| 0,49
    (média 0,070) — mesmo patamar da 1.6.1 (0,44); erro de
    arredondamento FP16, top-1 não muda;
  - `LUNA_GPU_GEMV=1 LUNA_GPU_MIN_MACS=1000000` (decode na GPU):
    max |dlogit| **0,00** — o decode na GPU produz logits
    bit-idênticos ao prefill em lote na GPU, provando que o
    caminho GEMV roda de ponta a ponta e bate com o lote;
  - `LUNA_GPU_PREFILL=0`: OK, top-1 igual.
  - Tempos no SwiftShader (só para referência, não são do Mali):
    1x1 na CPU 6,60 tok/s; 1x1 na GPU 1,05 tok/s (software!);
    lote na GPU 1,95 tok/s.
- **Sem regressão (build padrão):** `validate` OK em Qwen2.5-0.5B
  e mini-gpt-teste; `scan` acha os 2 modelos; `run` Qwen2.5 em
  português OK; `bench` Qwen2.5-0.5B (CPU, nesta VM com pouca RAM):
  prefill 6,13/7,35 tok/s (1x1/lote), decode 6,44 tok/s.
- **Bugs achados e corrigidos durante a validação:**
  `prep_peso` zerava o `ItemPrep` e apagava o ponteiro de saída
  (segfault no bench — achado pelo ASan); `shaderFloat16` não
  existe em `VkPhysicalDeviceFeatures` (vive na struct
  `VkPhysicalDeviceShaderFloat16Int8Features`, via Features2) e
  `timestampValidBits` não existe em `VkPhysicalDeviceLimits`
  (vive em `VkQueueFamilyProperties`); a instância pedia API 1.0
  e o driver não preenchia as structs 1.1+ (subgroup 0).
- **Versão:** `luna-lite 1.6.2` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

### 19.4 O que ainda não se sabe (honesto)

- **Se o prefill em lote no Mali ficou mais rápido que a CPU.**
  Tudo que a 1.6.2 prova aqui é correção e 3x menos submits. O
  número que importa é o `bench` no celular: GPU 4,73 vs CPU
  13,03 tok/s na 1.6.1. Se na 1.6.2 o prefill em lote passar dos
  13 tok/s, a GPU vira útil para prompts longos; se ficar abaixo,
  vale a §19.5.
- **Se o decode na GPU (GEMV) ficou mais rápido que a CPU.**
  O shader novo foi feito para isso (sem shared, sem barreira,
  subgroup), mas no SwiftShader ele é mais lento que a CPU
  (1,05 vs 6,60 tok/s) porque o SwiftShader não é o Mali. O
  teto realista no G52 é ~18 tok/s decode — se o celular medir
  abaixo dos 8,11 tok/s da CPU, o decode fica na CPU e pronto.
- **A variante FP16-x vs F32-x no Mali.** No SwiftShader a F32-x
  é mais rápida (0,34 vs 0,24 GFLOP/s F32; 0,20 vs 0,13 Q4_K)
  porque o custo do `unpackHalf2x16` e da conversão no host pesa
  no software. No Mali a FP16-x deve ganhar (menos tráfego), mas
  só o celular confirma — `LUNA_GPU_F16_X=0` existe para comparar.
- **O `luna gpu` no celular agora mostra** subgroup (8 ou 16
  esperado no Mali), `shaderFloat16` e a linha "entrada x: FP16
  empacotado", além do diagnóstico com submits/waits/kernel.

### 19.5 Decisão (fallback, já valendo)

O padrão da 1.6.2 é: **CPU para decode/chat; Vulkan só para
prefill de prompt longo** (lote >= 2, >= 8M MACs). Se o teste no
celular mostrar que nem o prefill em lote na GPU supera a CPU
(13,03 tok/s na 1.6.1), o passo seguinte é **desligar o offload
por padrão** (`LUNA_GPU=0` como padrão, GPU só com
`LUNA_GPU=1`) e documentar que, neste aparelho, a CPU vence —
não perseguir o gap além disso. A GPU continua disponível para
experimento (`LUNA_GPU_GEMV=1`, `LUNA_GPU_PREFILL=0`,
`LUNA_GPU_F16_X=0`, `LUNA_GPU_MIN_MACS=N`).

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
pkg install vulkan-headers vulkan-loader-android shaderc
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_VULKAN=ON
cmake --build build -j$(nproc)
./build/luna --version   # tem que mostrar 1.6.2
./build/luna gpu         # Mali-G52, Vulkan 1.1, subgroup 8 ou 16, disponivel: sim
./build/luna gpu bench   # F32 e Q4_K na GPU + comparacao soltas vs grupo (30 vs 10 submits)
./build/luna bench Qwen2.5-0.5B              # com GPU (prefill em lote) — o numero que importa
LUNA_GPU=0 ./build/luna bench Qwen2.5-0.5B   # so CPU, para comparar (era 13,03 / 8,11)
# Para experimentar o decode na GPU (GEMV novo):
LUNA_GPU_GEMV=1 LUNA_GPU_MIN_MACS=1000000 ./build/luna bench Qwen2.5-0.5B
# Para forcar o prefill na CPU e o decode na GPU (hibrido):
LUNA_GPU_GEMV=1 LUNA_GPU_MIN_MACS=1000000 LUNA_GPU_PREFILL=0 ./build/luna bench Qwen2.5-0.5B
# Para comparar a variante de entrada F32 com a FP16:
LUNA_GPU_F16_X=0 ./build/luna gpu bench
```

## 20. Embeddings e busca semântica no cérebro — versão 1.7.0 (2026-12-05)

O cérebro do luna só buscava por palavra (BM25): "cachorro" achava
"cachorro", não "pet". A 1.7.0 traz embeddings de verdade — o modelo
roda sem gerar texto e devolve o vetor do texto — e a busca passa a
ranquear por sentido (cosseno), com o BM25 como complemento.

### 20.1 O que foi feito

- **Hidden state nos backends.** A interface `IArchBackend` ganhou
  `hidden_size()`, `hidden_state()` e `forward_no_logits()` (ver
  `include/luna/backend.h`). Todos os 5 backends implementam: depois
  do forward, o hidden final — já normalizado pela norm de saída —
  fica em `x_`, e `forward_no_logits()` pula o LM head, que no
  Qwen2.5 são 151936 linhas (~40% do custo) e não faz falta para o
  embedding. Qwen2 e GPT-2 já tinham `forward_impl(..., want_logits)`;
  Qwen3 ganhou o parâmetro em `forward_core()`; LFM2/LFM3 ganharam
  em `forward_hidden()`.
- **Módulo de embeddings (`include/luna/embed.h`, `src/embed.cpp`).**
  `embed_text()` tokeniza o texto cru (sem BOS/EOS — o `encode()` do
  luna não adiciona especiais) e processa os tokens um por um com
  `forward_no_logits()`. Pooling `last` (padrão: o hidden do último
  token, o certo para modelos causais, que já "viu" o texto inteiro)
  ou `mean` (média dos hiddens). O vetor sai normalizado (norma L2
  = 1). `cosine_similarity()` normaliza internamente. Arquivo `.emb`:
  binário simples — 8 bytes `LUNAEMB1`, int32 dim, depois os floats.
- **Comandos novos.**
  - `luna embed -m <modelo> [--pooling last|mean] [--max-tokens N] [--save arq.emb] "texto"` —
    imprime modelo, dimensão, pooling, norma, tempo e os 8 primeiros
    valores.
  - `luna similaridade -m <modelo> [--pooling last|mean] "texto A" "texto B"` —
    cosseno entre os dois textos, com rótulo calibrado (ver §20.2).
  - `luna brain buscar <pergunta> [--modo lexico|semantico|hibrido] [-m <modelo>] [-k N]` —
    semântico e híbrido embutem a pergunta com o modelo dado.
  - `luna brain reindexar -m <modelo> [--pooling last|mean]` — calcula
    o embedding das lembranças que ainda não têm um.
  - `luna brain stats` agora mostra quantas lembranças têm embedding
    e a dimensão.
- **Cérebro semântico (`src/brain.cpp`, `include/luna/brain.h`).**
  Cada `Memory` ganhou `embedding` (vetor normalizado) e
  `embed_model`. O vetor é gravado no `memories.jsonl` numa linha
  só-acrescenta `{"emb_id":N,"model":"...","emb":[...]}` — o mesmo
  padrão do `{"del":...}` — e lido na abertura (linhas inline
  `"emb":[...]` também são aceitas). Modos de busca (`SearchMode`):
  - `lexico`: BM25 de sempre (o `search()` antigo não mudou).
  - `semantico`: só cosseno; lembranças sem embedding ficam fora.
  - `hibrido`: `0.5 * BM25 normalizado + 0.5 * cosseno normalizado`
    (cosseno mapeado de [-1,1] para [0,1]); lembrança sem embedding
    entra só com o termo léxico. O `Recall` ganhou os campos `bm25`
    e `cos_sim`, e o `brain buscar` imprime os dois.
  - Lembranças antigas sem embedding continuam funcionando no
    léxico e no híbrido; ganham embedding no `reindexar`.
  - O `chat` continua usando busca léxica (não mexido): trocar o
    recall do chat para híbrido é trabalho futuro (ver §20.4).

### 20.2 Scores reais medidos (Qwen2.5-0.5B-Instruct Q4_K_M, nesta VM)

Pooling `last` (o padrão):

| A | B | cosseno |
|---|---|---|
| gato | cachorro | 0,887 |
| gato | carro | 0,796 |
| o gato dorme no sofá | o cachorro dorme na cama | 0,949 |
| o gato dorme no sofá | o carro anda na estrada | 0,893 |
| eu gosto de café | eu adoro café | 0,833 |
| eu gosto de café | o céu está azul | 0,750 |
| o presidente anunciou novas medidas | o governo divulgou um novo plano | 0,854 |
| o presidente anunciou novas medidas | a receita de bolo leva farinha | 0,708 |
| gato | gato | 1,000 |

Pooling `mean` (mesmos pares): 0,853 / 0,806 / 0,926 / 0,894 /
0,943 / 0,892 / 0,938 / 0,848 — separação PIOR que o `last`
(gaps menores), por isso `last` é o padrão.

**A ordem está certa em todos os pares** (relacionado > não
relacionado), mas **os valores absolutos são inflados**: até
"presidente x bolo" dá 0,708. Isso é anisotropia — os hiddens de um
LM generativo vivem num cone estreito, e tudo parece parecido. Por
isso os rótulos do `similaridade` foram recalibrados (>= 0,9 muito
parecidos; >= 0,8 parecidos; >= 0,65 pouco parecidos) e o que vale
é a **ordem**, não o número. Um modelo de embedding dedicado
(E5, BGE) não tem esse problema — mas não é o que o luna roda.

Exemplo real no cérebro (4 lembranças, Qwen2.5, `buscar "onde dorme
o meu gato"`): no modo **semântico** puro, o cachorro (cos 0,93)
empatou com o gato (cos 0,93) e ficou em primeiro por um fio — a
anisotropia cobra o preço. No modo **híbrido**, o gato ficou em
primeiro (score 1,23, cos 0,93, bm25 1,81) e o cachorro em segundo
(0,83). **Recomendação: use o híbrido**; o semântico puro é para
quando as palavras não batem (sinônimos, paráfrases).

Custo: 4 lembranças reindexadas em ~10 s nesta VM (sem dotprod);
o arquivo foi de 0,4 KB para 38,9 KB (896 floats por lembrança,
~9,7 KB cada, com 6 casas decimais). `reindexar` de novo: 0 feitas.

### 20.3 Limites honestos

- **Não é um modelo de embedding dedicado.** O Qwen2.5-0.5B foi
  treinado para gerar texto, não para embutir. A busca semântica
  funciona para tópicos próximos, mas o ranking fino é fraco
  (ver o empate gato/cachorro acima) — o híbrido compensa com o
  léxico. Não prometa "busca por sentido" como se fosse E5/BGE.
- **Anisotropia:** valores absolutos de cosseno correm altos
  (~0,7 para textos sem relação). Não use limiares de outros
  modelos (ex: 0,3 = "sem relação" não vale aqui).
- **Dimensão presa ao modelo:** embeddings de modelos diferentes
  (Qwen 896 vs MiniGPT 384) não se comparam — a busca ignora
  silenciosamente lembranças com dimensão diferente da pergunta.
  O `embed_model` fica registrado na lembrança para auditar isso.
- **Texto cortado:** `--max-tokens` padrão é 128; texto maior é
  cortado no começo (com aviso) — o embedding é do começo do texto.
- **Velocidade:** embutir é um forward por token, sem LM head
  (~1,2 s para "gato" nesta VM sem dotprod; no celular com SDOT
  deve ser mais rápido). Reindexar um cérebro grande leva minutos.
- **Não feito:** recall semântico/híbrido dentro do `chat` (o chat
  ainda usa BM25); endpoint de embeddings no servidor web
  (`/api/embed`); embedding de imagem (o encoder de visão já
  produz vetores, mas não há busca por imagem ainda).

### 20.4 Validação

- **Build** Release `-Wall -Wextra`: **0 erros, 0 warnings** no
  build padrão e no build com Vulkan (`-DLUNA_VULKAN=ON`, SDK
  restaurado dos .deb em cache). ASan/UBSan: limpo.
- **Testes unitários: 742 checks, 0 falhas** (eram 682 na 1.6.2;
  +60). Novos em `teste_embed()`: cosseno (identidade, simetria,
  ortogonal, nulo, dimensão errada), normalização L2, round-trip
  `.emb`, mecânica com backend falso determinístico (dimensão,
  norma 1, determinismo, mean != last, erros), cérebro semântico
  com vetores feitos à mão (ordem, híbrido, sem embedding,
  reindexar, persistência ao reabrir) e o teste com o modelo real
  (só roda quando `models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`
  existe; pula sem falhar no Termux).
- **Sem regressão:** `validate` OK em Qwen2.5-0.5B e
  mini-gpt-teste (nos dois builds); `run` Qwen2.5 em português
  OK ("Olá! Como posso ajudar você hoje"); `scan` acha os 2
  modelos; `embed` no mini-gpt-teste (dim 384, norma 1, 0,1 s).
- **Versão:** `luna-lite 1.7.0` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

### 20.5 O que ainda não se sabe (honesto)

- **A qualidade semântica no celular** é a mesma daqui (mesmo
  modelo, mesma matemática) — mas o tempo de reindexar com SDOT
  no A32 ainda não foi medido.
- **Se o híbrido ajuda no chat de verdade.** O `chat` ainda usa
  BM25; ligar o híbrido nele precisa de um modelo carregado para
  embutir cada pergunta (custo de ~1 s por mensagem) e de medir se
  as respostas melhoram — não foi feito nesta versão.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/luna --version   # tem que mostrar 1.7.0
./build/luna embed -m Qwen2.5-0.5B "o gato dorme no sofa"
./build/luna similaridade -m Qwen2.5-0.5B "gato" "cachorro"
./build/luna similaridade -m Qwen2.5-0.5B "gato" "carro"
./build/luna brain add "meu gato se chama Mingau e dorme no sofa"
./build/luna brain reindexar -m Qwen2.5-0.5B
./build/luna brain buscar "onde dorme o meu gato" --modo hibrido -m Qwen2.5-0.5B
./build/luna brain buscar "onde dorme o meu gato" --modo semantico -m Qwen2.5-0.5B
./build/luna brain stats
```

---

## 21. Chat web novo no servidor — versão 1.8.0 (2026-12-06)

O servidor (`luna serve`) funcionava, mas a página era mínima: sem
troca de modelo (o comentário no código dizia "use um endpoint depois
de implementar troca de modelo"), sem controle de temperatura, sem
parar, sem copiar, sem markdown e sem trocar de sessão — e o "limpar
conversa" só apagava na próxima mensagem. A 1.8.0 refaz a página e
completa a API do servidor, sem tocar nos endpoints antigos.

### 21.1 O que foi feito

- **Página nova (`src/httpserver.cpp`, `HTML_PAGE`).** Tudo embutido
  (HTML/CSS/JS puro, sem CDN nem biblioteca externa — funciona
  offline, como antes): balões de usuário/modelo, envio por Enter,
  rolagem automática, indicador "digitando..." com animação enquanto
  o modelo gera, tokens ao vivo (o stream NDJSON de sempre) e
  estatísticas por resposta (tokens, tempo, tok/s). Tema escuro por
  padrão, com botão de tema claro/escuro (a escolha fica salva no
  navegador). Layout responsivo (controles quebram de linha no
  celular). Textos em pt-BR.
- **Controles.** Seletor de modelo (lista os `.gguf` de
  `/api/models`, só os rodáveis); temperatura (0–2) e máximo de
  tokens (1–4096) enviados no corpo do `/api/generate` (o servidor
  já aceitava os dois — a página não os expunha); botão **Parar**
  (cancela o fetch com `AbortController`); **nova conversa**;
  **regenerar última** (reenvia o último prompt sem duplicar o
  balão do usuário); **copiar resposta** em cada mensagem da IA.
- **Markdown mínimo no cliente, sem dependência.** Blocos de código
  (```) com fundo distinto, nome da linguagem e botão de copiar o
  código; `código` inline; **negrito**; *itálico*; quebras de linha.
  O renderizador é JS puro, escrito para esta página.
- **Sessões.** A conversa continua no servidor como antes
  (histórico da sessão `web`, carregado de `/api/history` ao abrir
  a página). Agora dá pra trocar de sessão pelo nome (campo +
  botão) e limpar de verdade, na hora.
- **Novos endpoints (os antigos não mudaram).**
  - `POST /api/model {"model": "<nome, parte do nome ou caminho>"}` —
    troca o modelo sem reiniciar o servidor. Resolve como o
    `run`/`chat` (nome parcial, sem diferenciar maiúsculas, sem
    mmproj) nas pastas de modelo. Outro modelo = outra conversa:
    o histórico é limpo. Se a troca falhar na validação, o modelo
    atual continua carregado; se falhar depois (só falta de tensor
    no backend), o servidor fica sem modelo mas vivo, e outro
    `/api/model` carrega um modelo bom.
  - `POST /api/reset` — limpa a conversa atual na hora (janela +
    sessão). O cérebro fica.
  - `POST /api/session {"name": "<nome>"}` — troca a sessão e
    carrega o histórico salvo dela (o conceito já existe no CLI:
    `luna sessions`).
  - `GET /api/models` agora também devolve `"runnable"` (não é
    mmproj) e `"ok"` (arquivo íntegro) por modelo — campos novos,
    a resposta antiga continua válida.
- **Segurança.** Todo texto do usuário e do modelo passa por
  `escapeHtml()` antes de virar HTML — o markdown só formata o
  texto já escapado. Durante o stream, o texto vai por
  `textContent`; só no fim a resposta é renderizada com markdown.
  Uma mensagem com `<script>` não executa nada (testado). Nada de
  path traversal (o `sanitize_filename` de sempre), nada de
  Content-Length sem teto (4 MB de sempre). A página mostra no
  rodapé o aviso de falta de autenticação (ver §21.3).

### 21.2 Limites honestos

- **O servidor continua sem autenticação.** Qualquer pessoa na
  mesma rede local pode abrir a página, trocar de modelo, ler o
  histórico e usar o cérebro. Só rode em rede que você confia, ou
  atrás de um proxy com senha. Isso já era assim antes da 1.8.0 —
  a versão só deixa o aviso visível na página e no README.
- **Parar não para o motor na hora.** O botão Parar cancela o
  download no navegador e o servidor para de mandar tokens, mas a
  geração continua em segundo plano até acabar (o motor não tem
  cancelamento) — e o `g_mutex` fica travado até ela terminar, então
  a próxima mensagem espera. Num celular, parar uma resposta longa
  ainda gasta alguns segundos de CPU à toa.
- **Regenerar duplica o turno no histórico do servidor.** A última
  resposta some da tela, mas o turno antigo continua na sessão —
  a nova resposta vira um turno novo com o mesmo prompt. Não apaga
  nada do cérebro.
- **Trocar de modelo limpa a conversa (de propósito).** O histórico
  da sessão `web` é apagado junto — os turnos eram do modelo
  anterior. As lembranças do cérebro não são apagadas.
- **Markdown é mínimo.** Não tem tabelas, listas numeradas, links
  nem LaTeX — só código, `inline`, **negrito**, *itálico* e quebras
  de linha. Link vira texto, não clicável.
- **Build com Vulkan não foi refeito nesta versão** (sem headers
  Vulkan nesta VM); o build padrão é o verificado. O código do
  servidor não toca na GPU.

### 21.3 Validação

- **Build** Release `-Wall -Wextra`: **0 erros, 0 warnings**.
- **Testes unitários: 792 checks, 0 falhas** (eram 742 na 1.7.0;
  +50). Novos em `teste_httpserver()` (sobe o `serve` de verdade
  com o modelo de teste, fala HTTP por socket cru, pula sem falhar
  se não houver modelo ou no Windows): página 200 com os marcadores
  da nova versão (campo, enviar, seletor de modelo, temperatura,
  máximo de tokens, parar, tema escuro, `escapeHtml` +
  `renderMarkdown`, sem o padrão antigo de `innerHTML` com texto
  cru, aviso de falta de autenticação); endpoints antigos
  (`/api/models`, `/api/identity`, `/api/history`, `/api/brain`,
  404 em rota inexistente); streaming chunked com linhas de token
  antes do `done`; prompt vazio recusado (400) sem derrubar o
  servidor; troca de modelo ok e falha 404 que mantém o modelo
  atual; `/api/reset` e `/api/session`; `save_as` com `../../`
  continua caindo em `outputs/evil.txt` (nada escapa da pasta).
- **Sem regressão:** `validate` OK no mini-gpt-teste;
  `run mini-gpt-teste "Era uma vez"` gera 15 tokens
  (texto aleatório — pesos aleatórios, esperado); `run` com o
  Qwen2.5-0.5B também OK.
- **Teste real do servidor (nesta VM, modelo de teste):**
  `serve -m models/mini-gpt-teste.gguf --port 18793` — página
  carrega com todos os controles; `POST /api/generate
  {"prompt":"ola, quem e voce?","max_tokens":20}` devolve 20
  linhas de token + `done` (texto aleatório, pesos aleatórios);
  `POST /api/model {"model":"mini-gpt-teste"}` devolve
  `{"ok":true,...}`.
- **Versão:** `luna-lite 1.8.0` (`--version`, README, esta seção).
  Não publicado no GitHub — código pronto só localmente, como pedido.

**Para testar no Termux do Sergio (depois de `git pull` + rebuild):**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLUNA_BUILD_TESTS=ON
cmake --build build -j$(nproc)
./build/luna --version   # tem que mostrar 1.8.0
./build/luna_testes      # tem que passar 792 checks
./build/luna serve -m Qwen2.5-0.5B --port 8080
```

Aí abre `http://localhost:8080` no navegador do celular: troca o
modelo pelo seletor, ajusta temperatura e máximo de tokens, testa
parar no meio da geração, regenerar e copiar a resposta. De outro
aparelho na mesma Wi-Fi, usa `http://<ip-do-celular>:8080`.

## 22. Mega atualização — versão 2.0.0 (beta)

**BETA:** esta versão foi publicada primeiro no branch `beta`
(`luna-lite 2.0.0-beta`) para teste, antes de virar a estável 2.0.0
no `main`. A estável continua sendo a 1.8.0 até a beta ser aprovada.

A 2.0.0 é a soma de quatro frentes (mais uma investigação), cada uma
documentada na sua seção — leia a seção da frente para o detalhe, e
esta introdução para o mapa:

- **Frente 1 (§22.6): API compatível com OpenAI + embeddings via
  HTTP** — `/v1/models`, `/v1/chat/completions` (com e sem stream
  SSE), `/v1/embeddings` e `/api/embed`.
- **Frente 2 (§22.1–22.4): busca semântica DENTRO do chat** — recall
  híbrido (BM25 + cosseno) no `chat_reply`, com `--recall` /
  `LUNA_RECALL_MODO` e o campo `"recall"` no `done` do
  `/api/generate` (a página mostra as "lembranças usadas").
- **Frente 3 (§22.7): saída estruturada (JSON)** — `--json` no
  `run`/`chat`/`serve`, `response_format` no `/v1/chat/completions`
  e `"json"` no `/api/generate`, com validador e rastreador de JSON.
- **Frente 4 (§22.8): autenticação por token no servidor** —
  `--token` / `LUNA_TOKEN`, `Authorization: Bearer` em toda
  requisição, e o carimbo da versão 2.0.0.
- **Frente 6 (§22.5): visão Qwen2-VL — investigação: NÃO VIÁVEL
  nesta versão.** O `describe` continua recusando o par Qwen2-VL,
  agora dizendo exatamente o que falta; a seção é o mapa para quem
  for implementar.

### Limites honestos da 2.0.0 (o resumo; o detalhe está em cada seção)

- **Sem HTTPS.** O servidor continua HTTP puro — inclusive com
  token (§22.8), o token viaja em texto puro na rede local. O token
  protege contra uso casual, não contra interceptação.
- **O modo JSON depende do modelo cooperar (§22.7).** O validador
  garante FORMA, não conteúdo: o modelo pode devolver JSON válido
  com o tipo errado, ou não fechar o objeto dentro de `max_tokens`.
- **A GPU continua com CPU como padrão (§19).** A Vulkan existe e
  perde para a CPU no decode neste hardware; `LUNA_GPU=1` reativa
  o offload só para experimento.
- **A visão Qwen2-VL NÃO entrou (§22.5).** Falta o encoder ViT com
  RoPE 2D, o merger/projetor e o `forward_embd` no Qwen2 — e tudo
  isso só se confirma contra um mmproj real, que não está nesta
  máquina.
- **Os cossenos do embedding são inflados (§20, §22.3).** Com
  modelo generativo (Qwen2.5-0.5B), até "presidente × bolo" dá
  0.708: a ordem vale mais que o valor absoluto, e o modo híbrido
  é o recomendado.
- **O modelo pode ignorar a lembrança (§22.3).** O recall entrega
  a memória certa; usar bem depende do modelo (0.5B erra).
- **Sem token, o servidor continua aberto (§22.8).** Quem sobe
  `serve` sem `--token` nem `LUNA_TOKEN` tem o comportamento de
  antes — qualquer pessoa na rede usa — com o aviso no rodapé da
  página e no stderr da subida.

### 22.1 O que mudou

- **Recall híbrido no `chat_reply` (`src/engine.cpp`,
  `include/luna/engine.h`).** Antes do prefill, o chat embute a
  pergunta com o modelo carregado (`embed_text`, pooling `last`) e
  chama `Brain::search_mode` em modo híbrido. `ChatState` ganhou
  `recall_mode` (padrão `Hybrid`), `recall_mode_explicit`,
  `last_recalls` (as lembranças injetadas no último turno) e
  `last_recall_mode` (o modo efetivo — `Lexical` quando caiu para o
  léxico). O helper `recall_mode_from_string()` converte
  `"lexico"|"semantico"|"hibrido"`.
- **Modo configurável.** Flag `--recall hibrido|lexico|semantico`
  (alias `--recall-modo`) no `run`/`chat`/`serve` + variável de
  ambiente `LUNA_RECALL_MODO` com os mesmos valores; padrão =
  híbrido. Precedência: flag > env > padrão. Valor inválido é
  ignorado com aviso em stderr (flag) ou em silêncio (env). O
  `serve` usa um `ChatState` global que o `main` não alcança, então
  a flag do `serve` chega ao recall pela env (o `cmd_serve` faz
  `setenv` antes de subir o servidor) — sem mudar a assinatura do
  `run_http_server`.
- **Fallbacks.** Sem embeddings no cérebro (`reindexar` nunca rodou),
  o híbrido/semântico cai para o léxico; o semântico puro avisa em
  stderr (nele o léxico muda o que a busca significa), o híbrido
  não (o aviso seria ruído a cada turno, e híbrido é o padrão). Se
  o embedding da pergunta falhar, cai para o léxico com aviso.
  Cérebro vazio ou `LUNA_RECALL=0`: nenhum embedding é calculado
  (zero custo, comportamento de antes).
- **Limiar por modo.** O score combinado do híbrido é 0..1, enquanto
  o `recall_min_score` (0.6) é BM25 bruto, sem teto: com 0.6 o
  híbrido barraria até um acerto semântico forte (cos 0.85, sem
  palavra em comum, dá ~0.46). No híbrido usa-se metade do limiar
  (0.3 com o padrão); no semântico puro o limiar é o cosseno mínimo,
  direto. O léxico continua com 0.6, como antes.
- **Terminal.** A linha `[cerebro]` passou a mostrar o modo quando
  não é o léxico: `[cerebro] 2 lembranca(s) relevante(s)
  injetada(s) (hibrido)`. A contagem agora vem de `last_recalls`
  (antes contava `\n` do bloco). Se a mensagem for grande demais e
  o recall for descartado para caber na janela, `last_recalls`
  também é limpo — o que é mostrado é o que foi de fato injetado.
- **Web (`src/httpserver.cpp`).** O evento `done` do
  `/api/generate` ganhou o campo `"recall":[{"id","kind","score",
  "text"}, ...]` — sempre presente (lista vazia quando nenhuma
  lembrança foi usada), sem mudar o formato ndjson. A página mostra
  as lembranças abaixo da resposta, numa seção discreta "lembranças
  usadas" com id e texto curto (120 caracteres), montada com
  `textContent` (nunca `innerHTML`: o texto da lembrança pode conter
  HTML).

### 22.2 O detalhe que quase quebrou o chat: o embedding suja o KV cache

`embed_tokens` dá `reset()` no backend e processa a pergunta nas
posições 0..n-1 do KV cache — por cima do que o `chat_init` já tinha
pré-preenchido (prompt do sistema + histórico). Sem correção, o
prefill do turno só reprocessaria os tokens novos e a geração leria
K/V da pergunta no lugar do prompt do sistema. Por isso, depois de
embutir a pergunta, o recall zera `S.cached_pos`: o prefill do turno
reprocessa a janela inteira com os tokens certos. Isso vale para
todos os backends (no Qwen/GPT-2 o `reset()` não zera o cache, mas
o embedding sobrescreve as primeiras posições do mesmo jeito; no
LFM2/LFM3 o `reset()` zera o cache e o estado da convolução, e o
re-prefill também reconstrói os dois). Custo honesto: um forward da
pergunta (sem LM head) + um prefill da janela inteira por turno, só
quando o recall semântico/híbrido realmente roda.

### 22.3 Limites honestos

- **Cossenos de modelo generativo são inflados** (ver §20): com o
  Qwen2.5-0.5B, pergunta x gato deu 0.80 e pergunta x bolo de
  chocolate deu 0.76 — a ordem vale mais que o valor absoluto, e o
  piso do híbrido (0.3) deixa passar as duas lembranças; o que o
  ranking decide é a ordem, não o corte. Num cérebro grande, várias
  lembranças passam do piso e só as top-k entram.
- **O modelo pode ignorar a lembrança.** No teste real via `run`,
  o recall injetou as 2 lembranças e o Qwen2.5-0.5B respondeu
  "O seu \"bicho\" está na cozinha, onde é servido." — recall certo,
  geração do modelo de 0.5B errada. Via `serve` (mesma pergunta,
  `temp 0`), o mesmo modelo respondeu certo: "O seu bichano, que
  você chamou \"Mingau\", dorme no sofá da sala." O recall entrega
  a memória; usar bem depende do modelo.
- **Um forward por turno.** O embedding da pergunta custa um
  forward sem LM head a cada mensagem do chat (não por token
  gerado). Com o cérebro vazio ou `LUNA_RECALL=0`, custo zero.
- **Semântico puro sem embeddings não é semântico:** cai para o
  léxico com aviso. Rode `luna brain reindexar -m <modelo>` depois
  de adicionar lembranças — lembranças novas (inclusive os
  episódios que o chat grava) entram sem embedding até o próximo
  `reindexar`.

### 22.4 Verificação (2026-12-06, neste VM)

- Build: `cmake --build build` — 0 erros, 0 warnings.
- Testes: `./build/luna_testes` — **850 checks, 0 falhas** (eram
  792; +58 no novo `teste_recall_chat` e na extensão do
  `teste_httpserver`).
- Real (`luna brain add` + `reindexar` com Qwen2.5-0.5B, cérebro em
  `/tmp/luna_verif_*`, 2 lembranças):
  - `luna brain buscar --modo hibrido "onde descansa o meu bichano
    de estimação?"` → `[1] gato 0.56 (cos 0.80)` na frente de
    `[2] bolo 0.55 (cos 0.76)`; o léxico sozinho não traz nada.
  - `luna run ... "onde descansa o meu bichano de estimação?"` →
    `[cerebro] 2 lembranca(s) relevante(s) injetada(s) (hibrido)`;
    com `--recall lexico` e com `LUNA_RECALL=0`, nenhuma linha
    `[cerebro]` (nada injetado).
  - `luna serve` + `POST /api/generate` com a mesma pergunta →
    `done` com `"recall":[{"id":1,...,"text":"o meu gato Mingau
    dorme no sofá da sala"},{"id":2,...}]` e resposta certa usando
    a lembrança.
- Não publicado no GitHub; versão 2.0.0 carimbada (frente 4).

### 22.5 Visão Qwen2-VL — investigação da frente 6: NÃO VIÁVEL nesta frente

**Veredito: o encoder Qwen2-VL completo não foi implementado — e não
foi por falta de tentativa de encaixe: o que existe hoje no luna não
cobre nem metade do que um Qwen2-VL real precisa, e as metades que
faltam só se confirmam contra um mmproj real, que não está nesta
máquina.** O `describe` continua recusando o par Qwen2-VL, agora com
a mensagem exata do que falta (em vez do antigo "backend sem
forward_embd"). Isso é um resultado, não um adiamento vazio: a
análise abaixo é o mapa para quem for implementar — cada item tem o
arquivo, os tensores e o passo.

#### 22.5.1 O que foi investigado (fontes)

- O código do luna: `VisionEncoder` (`src/vision.cpp`, só SigLIP2 +
  projetor LFM2 `mm.1/mm.2`), o validador (`src/mmproj.cpp`, tabela
  `projector_defs`: `qwen2vl_merger` → família `qwen2`, "ViT
  Qwen2-VL (patch 14, merge 2x2)"), o backend Qwen2
  (`src/backends/qwen2/`, sem `forward_embd`), o `cmd_describe`
  (`src/main.cpp`) e o gerador sintético
  (`tools/gerar_mmproj_teste.py`).
- O llama.cpp (`tools/mtmd/clip.cpp` / `clip-impl.h`, PR #13141 "mtmd:
  add qwen2vl and qwen2.5vl" e PR #12402 "clip: Add Qwen2.5VL
  support"): chaves `clip.use_glu_mlp` / `clip.use_rms_norm` (só
  Qwen2.5-VL), `clip.vision.spatial_merge_size`, tensores
  `v.patch_embd.weight` (+ `.1`, o segundo kernel da Conv3D
  temporal), `v.blk.N.attn_qkv` (fundido, no HF) desdobrado em
  `attn_q/k/v`, `v.blk.N.ffn_gate` (só Qwen2.5-VL), `mm.input_norm`
  (o `ln_q` do merger) e `mm.0/mm.2` (a MLP do merger).

#### 22.5.2 O que falta — (a) o encoder ViT Qwen2-VL

O `VisionEncoder` atual é SigLIP2 e não serve, ponto a ponto:

1. **Posição: RoPE 2D, não embedding aprendido.** O ViT Qwen2-VL
   não tem `v.position_embd.weight`: a posição de cada patch é um
   par (linha, coluna) da grade, codificado com rotary embeddings
   2D (metade das dimensões gira com a linha, metade com a
   coluna). O luna nem lê `clip.vision.rope_theta` (a chave nem
   existe no validador) e o `preprocess_image` do LFM2 interpola
   um `position_embd` que no Qwen2-VL não existe. Sem isso, o
   encoder não sabe onde cada patch está na foto.
2. **FFN diferente por geração.** Qwen2-VL: MLP `fc1/fc2` com GELU
   (o `ffn_up/down` que o validador já exige). Qwen2.5-VL: SwiGLU
   com gate (`v.blk.N.ffn_gate/up/down`) + RMSNorm em vez de
   LayerNorm (`clip.use_glu_mlp`, `clip.use_rms_norm`). O validador
   não lê essas duas chaves: hoje ele aceitaria um mmproj
   Qwen2.5-VL sem perceber que o encoder precisaria do gate — e um
   encoder que ignorasse o gate geraria embeddings errados em
   silêncio.
3. **Atenção com janela.** O ViT Qwen2-VL usa atenção por janela
   (window attention) em parte das camadas, não atenção global em
   todas como o SigLIP2 do luna. Implementar como atenção global
   mudaria os embeddings — e o padrão de janelas só se confirma no
   mmproj/config real.
4. **Pré-processamento próprio, sem tiling LFM2.** Qwen2-VL usa
   smart resize com fator total 28 (patch 14 x merge 2x2),
   `min_pixels`/`max_pixels` próprios e média/desvio CLIP
   ([0.481, 0.458, 0.408] / [0.269, 0.261, 0.276], vindos do
   metadata quando presentes) — não o smart resize 32 / tiling 512
   + thumbnail do LFM2.5-VL. O `describe` hoje calcula o plano de
   tiling LFM2 antes mesmo de carregar o encoder (a linha "64
   tokens de imagem" aparece antes da recusa): para Qwen2-VL esse
   plano nem se aplica.
5. **O gerador sintético NÃO é fiel ao Qwen2-VL.** O
   `tools/gerar_mmproj_teste.py --projetor qwen2vl_merger` gera os
   MESMOS tensores do LFM2 (`v.position_embd`, `ffn_up/down`,
   `mm.1/mm.2`) e só troca o rótulo do tipo. Ele serve para testar
   o VALIDADOR, não o encoder: um encoder escrito contra ele
   estaria validado contra um formato inventado. Antes de
   implementar, o gerador precisa gerar o layout real (sem
   `position_embd`, com `ffn_gate` quando for 2.5, `mm.0/mm.2`) —
   e esse layout só se fecha lendo um mmproj real.

#### 22.5.3 O que falta — (b) o merger/projetor

- **Nomes e índices diferentes do LFM2.** O merger Qwen-VL é
  `mm.input_norm` (o `ln_q`, LayerNorm sobre os canais
  concatenados) + `mm.0` + GELU + `mm.2` — NÃO `mm.1/mm.2` como o
  LFM2. O `VisionEncoder::load()` exige `mm.1.weight` e
  `mm.2.weight`: num mmproj real ele nem carregaria. O validador
  (`src/mmproj.cpp`) pega o maior `mm.N` como saída, então um
  `mm.2` real passa na validação — mas o encoder não o usaria.
- **Merge espacial 2x2 antes do MLP.** O pixel-unshuffle do LFM2
  (`pixel_unshuffle`, scale 2) tem a mesma ideia, mas a ordem dos
  canais do merge Qwen2-VL e a normalização `ln_q` são próprias;
  reutilizar o do LFM2 sem conferir é chutar.
- **Saída = hidden do LLM, conferida.** O `mmproj_compat()` já
  confere `projection_dim` com o hidden do LLM — essa parte está
  pronta.

#### 22.5.4 O que falta — (c) o LLM Qwen2

- **O LLM de um VL de verdade não é `qwen2`.** No llama.cpp, o
  texto do Qwen2.5-VL é arch **`qwen2vl`** (e do Qwen3-VL,
  `qwen3vl`), porque os tokens de imagem usam **mRoPE** — três
  posições por token (tempo, altura, largura) — e o backend
  Qwen2 do luna só tem RoPE 1D (`rope()` em
  `src/backends/qwen2/qwen2_backend.cpp`). Alimentar embeddings
  de imagem em posições 1D sequenciais perderia a geometria da
  foto. É preciso um backend `qwen2vl` (ou o mRoPE no `qwen2`),
  com posições 3D para os tokens de imagem e 1D para o texto —
  e a tabela de famílias (`include/luna/backend.h`) registra
  `qwen2vl` como reconhecida sem backend, com razão.
- **Template de prompt.** Qwen2-VL usa
  `<|vision_start|><|image_pad|>×N<|vision_end|>` no ChatML
  (o `<|image_pad|>` repetido é substituído pelos embeddings, como
  o `<image>` do LFM2). O `cmd_describe` hoje monta o template
  LFM2.5-VL fixo (`<|image_start|>` + marcadores de tiling).
- **O que NÃO é bloqueio (verificado nesta frente).** Os
  marcadores JÁ existem no vocab do Qwen2.5 (ids reservados
  151652–151654) e agora agrupam num token só no `encode()`
  (antes quebravam em pedaços porque não estavam na lista de
  especiais do tokenizador). E o backend Qwen2 GANHOU
  `forward_embd()` nesta frente (ver §22.5.5).
- **O par real do Sergio não é Qwen2-VL.** O único mmproj Qwen no
  telefone dele é o `mmproj-Qwen_Qwen3.5-0.8B-f16.gguf`, do
  Qwen3.5-0.8B — arch `qwen35`, sem backend (ver §7 e §11). Não há
  um par Qwen2-VL/Qwen2.5-VL (LLM + mmproj) conhecido no telefone
  dele; antes de implementar, confirme qual par real vai ser
  testado — e leia o mmproj real dele (`luna mmproj` + `luna dump`)
  para fechar o layout.

#### 22.5.5 O que ESTA frente entregou (sem fingir visão)

- **`forward_embd()` no backend Qwen2**
  (`include/luna/qwen2.h`, `src/backends/qwen2/qwen2_backend.cpp`):
  o `forward_impl()` foi dividido — o lookup do embedding do token
  ficou nele e o corpo das 24 camadas virou `forward_from_hidden()`,
  que o `forward_embd()` alimenta com o vetor dado. O caminho de
  texto não mudou (mesmo código, só dividido) e o `forward_batch()`
  não foi tocado. Sozinho, não habilita visão nenhuma.
- **Tokenizador** (`src/tokenizer.cpp`): `<|vision_start|>`,
  `<|vision_end|>` e `<|image_pad|>` entraram na lista de especiais
  (só ficam os que existem no vocab). Nenhum comportamento muda nos
  modelos atuais.
- **Recusa específica** (`src/vision.cpp`): o `VisionEncoder::load()`
  recusa `qwen2vl_merger`/`qwen2vl`/`qwen3vl_merger`/`qwen3vl` com a
  mensagem do que falta (RoPE 2D, merger `mm.0/mm.2`, arch
  `qwen2vl` com mRoPE, §22.5) — e o `describe` a exibe e sai com
  código 2, sem inventar descrição. O `main.cpp` não foi tocado.
- **Testes novos** (`tests/teste_unidade.cpp`, `teste_qwen2vl()`):
  validador aceita o `qwen2vl_merger` sintético e recusa o
  inválido; encoder recusa com a mensagem específica (contém
  "Qwen2/3-VL", "RoPE 2D", "merger", "22.5"); `create_backend("qwen2")`
  anuncia `supports_forward_embd()`; e, com o modelo real,
  `forward(token) == forward_embd(embedding do token)` com
  `max |dlogit| = 0`, e os três marcadores de visão agrupam num
  token só no `encode()`.

#### 22.5.6 Verificação (2026-12-06, nesta VM)

- Build: `cmake --build build` — 0 erros, 0 warnings.
- Testes: `./build/luna_testes` — **878 checks, 0 falhas** (eram
  850; +28 no novo `teste_qwen2vl`).
- Real (`describe` com Qwen2.5-0.5B-Instruct real + mmproj sintético
  `qwen2vl_merger` `--llm-hidden 896` + PPM 16x16 vermelha):
  LLM carrega, mmproj valida OK ("COMPATIVEL" no papel), e o
  `describe` recusa no encoder com a mensagem específica, **exit 2**.
- Regressão: `describe` LFM2 sintético continua funcionando (exit 0,
  64 tokens de imagem, texto gerado); `run` Qwen2.5-0.5B em português
  continua OK ("Recursão é um conceito usado para repetir partes de
  uma expressão ou sequência até...").
- Qualidade com modelo real: não testada aqui — não há visão
  Qwen2-VL neste build, e o mmproj real só existe no telefone do
  usuário. Nada nesta frente afirma o contrário.
- Não publicado no GitHub; versão 2.0.0 carimbada (frente 4).

### 22.6 API compatível com OpenAI + embeddings via HTTP (frente 1)

O servidor agora fala o protocolo da OpenAI — qualquer cliente
OpenAI (SDK, `curl`, ferramentas de chat) usa o modelo local sem
adaptador. Nada do `/api/*` mudou: os endpoints antigos respondem
exatamente como antes, e a página web não precisou de mudança.

#### 22.6.1 O que mudou

- **`GET /v1/models` (`src/httpserver.cpp`).** Lista os modelos
  rodáveis no formato OpenAI:
  `{"object":"list","data":[{"id":"<arquivo.gguf>","object":"model",
  "created":<mtime>,"owned_by":"luna-lite"}]}`. O `id` é o nome do
  arquivo (é o que o luna resolve); mmproj e arquivo quebrado ficam
  de fora. Funciona sem modelo carregado.
- **`POST /v1/chat/completions`.** Corpo OpenAI (`model`,
  `messages`, `temperature`, `max_tokens`, `stream`). Sem stream,
  responde `chat.completion` com `choices[0].message`,
  `finish_reason:"stop"` e `usage` com tokens contados de verdade
  (abaixo). Com `stream:true`, responde SSE (`text/event-stream`):
  um chunk inicial com `delta.role`, um chunk por token com
  `delta.content`, um chunk final com `finish_reason:"stop"` e
  `data: [DONE]` — reutiliza o callback por token do motor, igual
  ao `/api/generate`. `temperature`/`max_tokens` têm os mesmos tetos
  do `/api/generate` (0–2, 1–4096); campos desconhecidos são
  ignorados.
- **`POST /v1/embeddings`.** `{"model":"...","input":"texto" ou
  ["t1","t2"]}` → `{"object":"list","data":[{"object":"embedding",
  "index":i,"embedding":[...]}],"model":"...","usage":
  {"prompt_tokens":N,"total_tokens":N}}`. Reutiliza `embed_text`
  (pooling `last`, no máximo 128 tokens por texto, como o `luna
  embed` do CLI; texto maior é cortado — o `embed_text` avisa em
  stderr). Vetor serializado com `%.9g` (com `%.6g` o cosseno entre
  dois embeddings iguais saía 0.999999 em vez de 1).
- **`POST /api/embed`.** O mesmo embedding no formato simples do
  luna: `{"text":"...","model":"...?"}` →
  `{"ok":true,"dim":896,"model":"...","embedding":[...]}` — é o
  `luna embed` via HTTP.
- **`model` nos endpoints OpenAI.** Vazio = usa o carregado; outro
  modelo rodável = troca como o `/api/model` faz (e limpa a conversa
  da sessão web, como ele); se já é o carregado, não recarrega nem
  limpa nada. Inexistente/ambíguo → 404 `model_not_found`; arquivo
  inválido → 400; sem modelo carregado e sem `model` → 503
  `model_not_loaded`. Tudo no formato
  `{"error":{"message","type","code"}}`.
- **`include/luna/jsonlite.h`.** O parser mínimo não servia para o
  array `messages`: ganhou `parse_string` (escapes, `\u`, surrogate
  pairs), `skip_value`, `find_top_key` (busca a chave no objeto de
  nível 0 andando valor por valor — um `find` cru acharia
  `"messages": ...` dentro do texto de uma mensagem) e, em cima
  deles, `get_messages` (pares role/content; `content` pode ser
  string ou array de partes `[{"type":"text","text":...}]`, e
  `content:null` vira vazio) e `get_string_array` (string única ou
  array — o `input` do embeddings). `get_string`/`get_number`/
  `get_bool`/`get_float_array` passaram a usar o mesmo
  `find_top_key`: para os corpos planos que o luna lê (linhas do
  `memories.jsonl`, corpos de POST), o valor devolvido é o mesmo de
  antes; só muda o caso patológico em que a chave aparecia dentro de
  uma string anterior.
- **Refatoração do `/api/model` (`src/httpserver.cpp`).** A
  resolução+validação virou `resolve_model_for_switch()` e a carga
  virou `load_model_into_server()`, compartilhadas com os endpoints
  OpenAI — as respostas do `/api/model` continuam idênticas
  (400/404 com `candidates`/422/503/`ok:true`).
- **`src/engine.cpp`: nada.** Nenhuma linha do motor foi tocada.

#### 22.6.2 Decisões de desenho

- **Stateless (opção (a)).** A API OpenAI é stateless por
  requisição: o contexto é montado a partir do `messages` enviado
  (pares user/assistant anteriores viram turnos sintéticos; a última
  mensagem de usuário é o prompt), sem tocar na sessão persistida do
  servidor. O `chat_reply` grava o turno na sessão e no cérebro, por
  isso durante a chamada a sessão fica vazia (`session=""`) e o
  cérebro fica nulo — nada é persistido — e o estado da sessão web é
  restaurado depois. Comprovado no teste: depois das chamadas
  OpenAI, o `/api/history` não contém os prompts enviados.
  Consequências honestas: **sem recall do cérebro nestas rotas** (o
  recall precisaria do cérebro ligado durante o `chat_reply`, e ele
  gravaria o episódio) e **o contexto em cache da sessão web é
  invalidado** — o próximo turno web reprocessa a janela inteira (o
  KV do backend ficou com o contexto sintético). A página web
  (`/api/generate`) continua com recall, sessão e cérebro.
- **System do cliente vira prefixo.** O motor não troca o system
  prompt por requisição (o `sys_text` é fixo por modelo). As
  mensagens `system` (e `developer`) são concatenadas e viram o
  prefixo `"[Sistema]\n<texto>\n\n"` na PRIMEIRA mensagem de usuário
  do contexto montado. Mensagem `assistant` sem user anterior e
  `assistant` depois da última de usuário são ignoradas.
- **`usage.prompt_tokens` é medido, não estimado.** No primeiro
  token gerado, `cached_pos - n_so_far` é exatamente o tamanho do
  prompt que foi para o prefill (o callback roda depois do forward
  daquele token). Só quando NENHUM token é gerado (o modelo para no
  primeiro token) usa-se o fallback `prompt_tokens_after_reply`,
  que desconta de `tokens_seen` o token de parada e o `"\n"` que o
  motor anexa depois de `<|im_end|>` — sem o desconto, o
  `prompt_tokens` sairia 1–2 tokens maior que o real. Verificado à
  mão: prompt multi-turno no MiniGPT deu 48 tokens, igual à contagem
  manual dos caracteres (tokenizer por caractere).
- **Embeddings sujam o KV cache (§22.2, mesmo efeito).** O
  `embed_tokens` dá `reset()` no backend: depois de embutir, o
  servidor marca `initialized=false` (e limpa `tokens_seen`) para o
  próximo turno reprocessar a janela — senão a geração leria K/V do
  embedding no lugar da conversa. Testado: `/api/generate` depois de
  `/api/embed` continua funcionando.

#### 22.6.3 Limites honestos

- **Sem autenticação e sem HTTPS** — como o resto do servidor; a
  autenticação por senha/token vem na próxima frente. Qualquer pessoa
  na mesma rede pode usar a API OpenAI.
- **O `system` do cliente não é um system prompt de verdade:** é um
  prefixo na mensagem de usuário. Num modelo pequeno ele pode ser
  ignorado ou pesar no contexto (no MiniGPT, ctx 128, o prefixo come
  parte da janela).
- **Sem recall, sem memória entre requisições:** cada chamada é
  independente; quem quiser conversa contínua manda o `messages`
  inteiro toda vez (como manda o protocolo OpenAI).
- **Trocar de modelo pela API limpa a conversa web** (mesma regra do
  `/api/model`). E cada requisição OpenAI invalida o cache da sessão
  web (próximo turno reprocessa a janela).
- **Sem `tools`/`function calling`, sem `response_format` JSON, sem
  `logprobs`, sem `n>1`:** campos desconhecidos são ignorados, não
  recusados. `finish_reason` é sempre `"stop"` (o motor só para por
  EOS/marcador ou por `max_tokens`; não há distinção de `"length"`).
- **Embeddings são de modelo generativo** (ver §20): a qualidade
  semântica é limitada, os cossenos são inflados e o `usage` conta os
  tokens cortados em 128 por texto.

#### 22.6.4 Verificação (2026-12-06, nesta VM)

- Build: `cmake --build build` — 0 erros, 0 warnings.
- Testes: `./build/luna_testes` — **965 checks, 0 falhas** (eram
  878; +87: `teste_jsonlite_openai` e a extensão do
  `teste_httpserver`, incluindo servidor sem modelo via `fork()`
  para o 503, stream SSE com conteúdo igual ao sem stream em temp 0,
  e regressão de `/api/generate` depois de embedding).
- Real com o modelo de teste (`mini-gpt-teste`, pesos aleatórios —
  o texto gerado é lixo, como esperado) e com o Qwen2.5-0.5B real:
  - `GET /v1/models` → `{"object":"list","data":[{"id":
    "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",...},{"id":
    "mini-gpt-teste.gguf",...}]}`.
  - `POST /v1/chat/completions` (Qwen, system + histórico, temp 0)
    → resposta certa em português (exemplo de recursão em Python),
    `usage: {prompt_tokens: 163, completion_tokens: 67,
    total_tokens: 230}`.
  - Com `stream:true` → `data: {"delta":{"content":"Ol"}}`,
    `"á"`, `" Mundo"`, `"!"`, chunk final `finish_reason:"stop"` e
    `data: [DONE]`.
  - `POST /v1/embeddings` (Qwen, 2 textos) → dims `[896, 896]`,
    `usage: {prompt_tokens: 15}`; `/api/embed` (MiniGPT) → `dim:
    384`, mesmo vetor que o `/v1/embeddings`.
  - Erros: `messages:[]` → 400; modelo inexistente → 404
    `model_not_found`; sem modelo → 503 `model_not_loaded`
    (servidor sem modelo via `fork()` no teste).
  - Troca de modelo pela API (Qwen → mini → Qwen) OK; página web,
    `/api/identity` e `/api/generate` continuam OK depois de tudo.
- Não publicado no GitHub; versão 2.0.0 carimbada (frente 4).

### 22.7 Saída estruturada (JSON) — frente 3

O modo JSON é para quem usa o luna como peça de outro programa
(automação, outro agente, app): em vez de texto livre, a resposta é
só um objeto JSON, e o servidor garante a forma antes de afirmar que
é JSON. Quem pede é o cliente — sem `--json` / sem `response_format`,
tudo funciona exatamente como antes.

#### 22.7.1 O que mudou

- **Validador + rastreador (`include/luna/jsonval.h`, novo).**
  `json_is_valid()` é um validador estrito (um valor JSON + só
  espaços em volta): objeto fechado, string fechada, sem vírgula a
  mais, sem texto fora do objeto, número na gramática do JSON,
  escapes só os permitidos. `JsonTracker` acompanha a geração token
  a token: saldo de `{`/`}` e `[`/`]` fora de strings (com escapes),
  para no primeiro fechamento que zera o saldo depois de ter aberto
  ao menos um objeto, e descarta o texto antes do primeiro `{` (ex:
  "Aqui está o JSON:"). O rastreador para no saldo zero mas NÃO
  garante validade (ex: `{"a":]}` zera o saldo e é inválido) — a
  autoridade final é sempre o validador sobre o texto extraído.
- **Motor (`src/engine.cpp`, `include/luna/engine.h`).**
  `ChatState` ganhou `json_mode` e `json_ok`. Com `json_mode`
  ligado, o `chat_reply` só emite (stdout, callback de token) os
  bytes do objeto — o preâmbulo nunca chega ao stream nem à saída —
  e para a geração no `}` que fecha o objeto, mesmo que ainda haja
  `max_tokens`. Depois, valida: se o objeto passou,
  `json_ok = true` e a resposta é só o JSON; se a geração acabou
  (`max_tokens`, parada do modelo, fim do contexto) sem JSON válido,
  `json_ok = false` e a resposta é o texto parcial cru, para
  depuração — nunca um JSON quebrado apresentado como válido. O
  `strip_think` não roda no modo JSON: um `<think>...</think>`
  dentro de um valor string do JSON seria apagado por ele (o
  pensamento mora no preâmbulo, que o rastreador já descarta).
- **CLI (`src/main.cpp`).** Flag `--json` no `run`, `chat` e `serve`
  (entra no `Opts`, vai para `ChatState` via `attach_brain`). No
  `run`, o stdout é só o JSON final (sem stream ao vivo) ou, sem
  JSON válido, nada no stdout + erro claro no stderr + saída 1;
  com `--out`, o JSON vai para o arquivo e nada é escrito quando
  falha. No `chat`, `/json on|off` liga/desliga no meio da conversa
  (e `/help` e o banner listam o comando); quando falha, o chat
  mostra `[aviso]` depois da resposta parcial. No `serve`, a flag
  vira o modo padrão do servidor (o `run_http_server` ganhou o
  parâmetro `json_mode`, com padrão `false` — as chamadas antigas
  continuam compilando).
- **API OpenAI (`src/httpserver.cpp`).** `/v1/chat/completions`
  aceita `"response_format":{"type":"json_object"}` (só JSON válido
  em `message.content`) e `{"type":"text"}` (comportamento atual);
  ausente, vale o padrão do servidor. `type` desconhecido (ex:
  `json_schema` — o luna não valida contra schema) é erro 400 com
  mensagem clara, não ignorado em silêncio. Sem JSON válido, a
  resposta traz `finish_reason:"length"` quando os tokens acabaram
  (ou `"stop"` quando o modelo parou sozinho antes de fechar o
  objeto) **e** um campo `"warning"` explicando que o conteúdo é
  parcial e não é JSON válido — o texto parcial continua em
  `content`, para depuração, marcado. No stream, os deltas são só
  bytes do JSON (o preâmbulo não é enviado) e o chunk final traz o
  `finish_reason` e o `"warning"`: **no stream, a garantia de JSON
  válido só vale no chunk final** — os deltas intermediários podem
  ser um JSON ainda incompleto.
- **API do luna (`src/httpserver.cpp`).** `/api/generate` aceita
  `"json":true` no corpo (lido com `json::get_bool`, no nível 0:
  um `"json": true` dentro do texto do prompt não vira parâmetro);
  ausente, vale o padrão do servidor; `"json":false` desliga por
  requisição. O `done` ganha `"json_ok":true|false` e, quando falso,
  `"error":"resposta nao e um JSON valido: ..."` (o texto parcial
  vai no campo `text`). Sem `"json"` na requisição e sem `--json` no
  serve, o `done` não traz esses campos (formato de antes). O modo
  JSON de cada requisição não vaza para as próximas: os handlers
  salvam o padrão do servidor, usam o da requisição e restauram.
- **Página web (`src/httpserver.cpp`, HTML embutido).** Controle
  "JSON" (checkbox) na barra de controles: marcado, manda
  `"json":true` no `/api/generate`; desmarcado, não manda o campo
  e vale o padrão do servidor. Quando o `done` traz
  `json_ok:true`, a resposta é mostrada como bloco de código (com
  rótulo `json` e botão copiar); quando `json_ok:false`, a página
  mostra o erro do servidor no status e o texto parcial como texto
  comum. O rodapé da resposta indica "JSON válido" ou
  "JSON inválido".

#### 22.7.2 Limites honestos

- **O modo JSON depende do modelo cooperar.** O validador garante
  FORMA, não conteúdo ou semântica: `{"nome": 123}` é JSON válido
  mesmo que o chamador esperasse uma string — e o Qwen2.5-0.5B, no
  teste positivo, devolveu `{"nome":"Ana","idade":"30"}` (idade
  como string, não número) para um pedido que sugeria número. Quem
  precisa de tipos certos tem que validar o conteúdo do lado do
  cliente (ou pedir o campo com o tipo no prompt). Modelo sem
  treino de instrução, ou com `max_tokens` curto demais para o
  objeto, não forma JSON — e o luna diz isso em vez de inventar.
- **O modelo de teste (`mini-gpt-teste`, pesos aleatórios) NUNCA
  forma JSON.** Todo E2E positivo precisa de um modelo instruct de
  verdade (Qwen2.5-0.5B usado aqui); com o modelo de teste só o
  caminho negativo é testável (e é testado).
- **No stream, a garantia só vale no fim.** Os deltas do
  `/v1/chat/completions` com stream e do `/api/generate` saem
  durante a geração, antes da validação; um cliente que for
  parseando delta a delta pode ver JSON incompleto — ou, se o
  modelo nunca emitir `{`, nenhum delta de conteúdo. Só o chunk
  final (`finish_reason` + `warning`) e o `done` (`json_ok`) dizem
  se o JSON é válido.
- **Só o primeiro objeto conta.** Se o modelo emitir JSON válido e
  depois continuar falando, a geração para no primeiro objeto e o
  resto é descartado. Se o primeiro fechamento que zera o saldo
  for inválido (ex: `{"a":]}`), o motor para ali e reporta falha —
  não continua procurando um segundo objeto.
- **Sem schema.** `response_format` aceita só `json_object` e
  `text`: não há validação de campos obrigatórios nem de tipos.
  `json_schema` é recusado com 400.
- **O `finish_reason` sem JSON continua `"stop"`** (o de antes,
  frente 1): a distinção `"length"` só existe no caminho JSON, para
  não mudar o comportamento de quem já usa a API sem
  `response_format`.

#### 22.7.3 Verificação (2026-12-06, nesta VM)

- Build: `cmake --build build` — 0 erros, 0 warnings.
- Testes: `./build/luna_testes` — **1068 checks, 0 falhas** (eram
  965; +103: `teste_jsonval` — validador e rastreador —, a extensão
  do `teste_httpserver` e o `teste_cli_json`).
- Negativo com o modelo de teste (determinístico, temp 0):
  - `POST /v1/chat/completions` com `response_format
    {"type":"json_object"}`, prompt `"ola"`, `max_tokens:16` →
    `finish_reason:"length"`, `warning` presente,
    `content:"VVqÃÃbbàB0AA(??A"` (lixo do modelo aleatório, não é
    JSON válido). Com `{"type":"text"}` → `"stop"`, sem warning.
    Com `{"type":"json_schema"}` → 400.
  - Com `stream:true` + `json_object` → chunk final
    `finish_reason:"length"` + `"warning"`, `data: [DONE]`.
  - `POST /api/generate` com `"json":true` → `done` com
    `"json_ok":false` + `"error":"resposta nao e um JSON valido:
    ..."`; sem `"json"` → `done` sem `json_ok` (regressão).
  - `luna run models/mini-gpt-teste.gguf "ola" --json --max 16
    --temp 0 --no-brain` → saída 1, stdout vazio, stderr com o
    erro; sem `--json` → saída 0 com texto (regressão).
- Positivo com o Qwen2.5-0.5B-Instruct real:
  - `luna run --json` pedindo `{"nome": ..., "idade": ...}` →
    saída só o JSON (ver abaixo).
  - `POST /v1/chat/completions` com `response_format
    {"type":"json_object"}` → `{"nome":"Ana","idade":"30"}`,
    `finish_reason:"stop"`, sem `warning`.
  - `POST /api/generate` com `"json":true` → `done` com
    `"json_ok":true` e texto JSON válido.
- Não publicado no GitHub; versão 2.0.0 carimbada (frente 4).

### 22.8 Autenticação por token no servidor + carimbo da 2.0.0 (frente 4)

#### 22.8.1 O que mudou

- **Token no `serve` (`src/main.cpp`, `src/httpserver.cpp`,
  `include/luna/httpserver.h`).** Flag `--token <valor>` no `serve`
  (entra no `Opts`, com `token_given` para distinguir `--token ""`
  de "sem `--token`") e variável de ambiente `LUNA_TOKEN`.
  Precedência: flag > env. `--token ""` explícito desliga a
  autenticação (a env não é consultada) e avisa em stderr. O
  `run_http_server` ganhou o parâmetro `auth_token` no fim (padrão
  `""` — as chamadas antigas continuam compilando); a frente 1
  preservou a assinatura de propósito para esta frente.
- **Toda requisição exige o token (`src/httpserver.cpp`).** Com
  token configurado, página `/`, `/api/*` e `/v1/*` precisam do
  header `Authorization: Bearer <token>`; sem ele ou com o token
  errado, `401 Unauthorized` com corpo JSON fixo
  `{"error":"token invalido ou ausente"}` e header
  `WWW-Authenticate: Bearer`. `OPTIONS` não exige token (preflight
  de CORS). Para isso, o `read_request` passou a guardar o header
  `Authorization` (antes só guardava o `Content-Length`), e o
  `send_response` ganhou headers extras opcionais. A comparação é
  em tempo constante (`token_equal`: tamanho e bytes com XOR
  acumulado — um `==` direto vazaria, pelo tempo, quantos bytes
  iniciais batem). O esquema `Bearer` não diferencia
  maiúscula/minúscula.
- **O token nunca é impresso.** Nem no log da subida, nem nas
  respostas de erro (o corpo do 401 é fixo), nem no stdout/stderr
  do servidor. O teste de CLI confere isso no arquivo de stderr
  de um `serve` real.
- **Página web (`src/httpserver.cpp`, HTML embutido).** Quando o
  servidor exige token, a página mostra um campo de senha discreto
  no topo (e o abre sozinha num 401, com a mensagem "este servidor
  pede um token"); o token é guardado só no `sessionStorage` do
  navegador — some ao fechar a aba — e nunca em `localStorage`, e
  é enviado como `Authorization: Bearer` em TODOS os `fetch()` (a
  página passou a chamar tudo por um `apiFetch` que anexa o header
  e mostra o campo num 401). Quando o servidor NÃO exige token, a
  página é exatamente a de antes (sem campo aparecendo). O servidor
  decide qual página servir substituindo dois marcadores na hora
  (`__AUTH_REQUIRED__` → `true`/`false` e `__AUTH_FOOTER__`): com
  token, o rodapé diz que o acesso é protegido por token e lembra
  que não há HTTPS; sem token, mantém o aviso de antes.
- **Sem token, comportamento de antes + aviso visível.** O servidor
  imprime no stderr da subida `[aviso] servidor sem autenticacao:
  qualquer pessoa na mesma rede pode usar. proteja com --token
  <valor> ou LUNA_TOKEN=<valor>.` (antes não havia aviso no stderr,
  só no rodapé da página). Com token, a subida imprime que a
  autenticação está ligada e que não há HTTPS — sem o valor do token.
- **Ajuda e versão (`src/main.cpp`).** O `usage()` lista
  `--token VALOR` no `serve`, explica flag/env/precedência e o
  limite do HTTP sem TLS, e `LUNA_TOKEN` entrou na lista de
  variáveis de ambiente. `--version` imprime
  `luna-lite 2.0.0 (C++20, sem dependencias de ML)`, e o cabeçalho
  do `README.md` apresenta a 2.0.0 (mantendo as menções às versões
  anteriores). O §22 foi revisado como documentação consolidada da
  2.0.0 (mapa das frentes + limites honestos no início).

#### 22.8.2 Limites honestos

- **Token não é HTTPS.** Numa rede local sem TLS, o token viaja em
  texto puro e pode ser visto por quem estiver na rede (ex: outro
  aparelho com captura de pacotes). O token protege contra uso
  casual — alguém abrindo a página ou chamando a API sem saber o
  token — não contra interceptação. Só use em rede que você
  confia; para expor fora da rede local, ponha um proxy reverso
  com TLS e autenticação na frente.
- **Um token só, sem expiração nem por-usuário.** É um segredo
  compartilhado: quem tem o token usa tudo (página, API, troca de
  modelo, cérebro). Não há revogação sem reiniciar o servidor com
  outro token, nem registro de quem usou.
- **O token vive na linha de comando e no ambiente.** Quem roda
  `ps` no mesmo aparelho pode ver o `--token` na linha de comando;
  prefira `LUNA_TOKEN` (ou um arquivo lido pelo shell) quando o
  aparelho é compartilhado. O `serve` nunca imprime o token, mas a
  shell que o chamou pode guardá-lo no histórico.
- **Sem token, continua aberto.** O padrão sem `--token` nem
  `LUNA_TOKEN` é o servidor aberto de antes — com o aviso no
  rodapé e no stderr. A autenticação é opt-in, não opt-out.
- **O 401 não diz se o token existe.** Resposta idêntica com
  header ausente ou errado (mesmo corpo, mesmo status): não vaza
  se o servidor tem token nem qual é.

#### 22.8.3 Verificação (2026-12-06, nesta VM)

- Build: `cmake --build build` — 0 erros, 0 warnings.
- Testes: `./build/luna_testes` — **1113 checks, 0 falhas** (eram
  1068; +45: `http_get_h`/`http_post_h`/`http_options`, o bloco de
  auth no `teste_httpserver` e o novo `teste_cli_auth`).
- Armadilha encontrada no caminho: a primeira versão do teste
  subia o servidor com token num filho `fork()` — e o generate
  travava para sempre (o cliente recebia só os headers 200, sem
  token nenhum; depois, tudo que precisava do `g_mutex` travava
  junto, e só o 401 final, que não usa o mutex, passava). Causa:
  o `global_pool()` do motor é um `static ThreadPool` — os testes
  anteriores já o tinham criado no processo pai, e o filho do
  `fork()` herdou o pool sem as threads trabalhadoras (o fork só
  copia a thread que chama): o `parallel_for` espera por
  `remaining == 0`, que nunca chega. Reproduzido isolado
  (`/tmp/repro_fork.cpp`: `curl` no generate dá timeout 28) e
  corrigido no teste: o servidor com token roda numa thread, como
  os servidores principais do `teste_httpserver` — nunca num fork
  depois que o pool já foi usado. O filho sem modelo (`fork()`)
  continua existindo porque nunca gera (não usa o pool).
- Unitário (`teste_httpserver`, servidor com token numa thread,
  porta 18782, token `segredo-teste-123`):
  - Sem header → 401, corpo `{"error":"token invalido ou
    ausente"}`, header `WWW-Authenticate: Bearer`, corpo sem o
    token. Header errado → 401, corpo sem o token certo.
  - Header certo → 200 na página (com `id="tokenInput"`,
    "protegido por token", `sessionStorage`, sem "sem autentica"
    e sem `localStorage` para o token), `/api/identity` 200,
    `/v1/models` 200.
  - `OPTIONS /api/generate` sem token → 204.
  - Regressão com o token certo: `/api/generate` 200 com `done`,
    `/api/reset` 200, `/api/model` 200 (troca para o mesmo
    mini-gpt-teste), `/v1/chat/completions` 200 com `choices`;
    `/api/generate` sem token → 401.
- CLI (`teste_cli_auth`, `serve` de verdade em background):
  `--token` (401/401/200 + stderr/stdout sem o token), `LUNA_TOKEN`
  sem flag (o token da env vale), precedência flag > env
  (`--token token-certo` vence `LUNA_TOKEN=token-errado`), e
  `--token ""` = sem autenticação (página 200 com o aviso de
  antes).
- Real (`luna serve -m Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --port
  18797 --no-brain --token verif-2.0.0-token`):
  - `curl` sem token → 401 `{"error":"token invalido ou
    ausente"}` + `WWW-Authenticate: Bearer`.
  - `curl` com token errado → 401 (idêntico).
  - `curl` com o token certo → página 200;
    `POST /api/generate` ("o que e recursao? responda em uma
    frase.", `max_tokens:60`, `temp:0`) → stream real, 50 tokens
    em 10.9s (4.58 tok/s): "Recursão é um conceito matemático
    usado para repetir a mesma operação ou sequência de passos até
    obter o resultado final, geralmente com base na estrutura da
    função definida (Lembrancas relevantes).";
    `POST /v1/chat/completions` ("diga apenas: ola mundo") →
    `{"content":"Olá Mundo!","finish_reason":"stop","usage":
    {"prompt_tokens":103,"completion_tokens":4,
    "total_tokens":107}}`.
  - O token não aparece no stderr do servidor (0 ocorrências).
- Não publicado no GitHub.
