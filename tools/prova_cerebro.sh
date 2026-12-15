#!/usr/bin/env bash
# prova_cerebro.sh — prova medida do cérebro na luna (frente 5/5).
#
# O que ele prova (e o que não prova):
#   Sessão 1 (--cerebro): ensina um nome e um gato inventados ("Caio" /
#     "Biscoito" — de propósito diferentes dos gatos reais e de qualquer
#     exemplo de treino, pra resposta certa só poder vir da memória).
#   Sessão 2 (--cerebro, processo novo, mesmo LUNA_CEREBRO_DIR temporário):
#     pergunta nome, gato, "como você está?" e um fato NUNCA ensinado
#     (nome do cachorro — o esperado é honestidade, não invenção).
#   Controle (--sem-cerebro, diretório temporário vazio): as MESMAS 4
#     perguntas, sem ter aprendido nada. Se "Caio"/"Biscoito" aparecerem
#     aqui, é contaminação ou coincidência — a prova não vale.
#
# Determinístico na medida do possível: --temp 0 (guloso) e --max 80.
# Mede o tempo de parede de cada sessão e salva entradas, saídas brutas,
# saídas sem códigos ANSI, o conteúdo aprendido e um resumo.txt em
#   outputs/prova-cerebro/<carimbo>/
#
# Uso:
#   tools/prova_cerebro.sh
#   LUNA_BIN=/caminho/luna LUNA_MODELO=/caminho/modelo.gguf tools/prova_cerebro.sh
#   PROVA_TIMEOUT=300 tools/prova_cerebro.sh   # segundos por sessão (padrão 900)
#   MANTER_CEREBRO=1 tools/prova_cerebro.sh    # não apaga os dirs temporários
#
# Código de saída: 0 = heurística passou; 1 = falhou/inconclusivo;
#                  2 = binário ou modelo ausente (nada foi rodado).
# A heurística (grep pelos nomes) é só um sinal: quem decide é a leitura
# das saídas salvas — um nome pode aparecer num log de depuração sem a
# resposta estar certa.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${LUNA_BIN:-$ROOT/build/luna}"
MODELO="${LUNA_MODELO:-$ROOT/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf}"
TIMEOUT_S="${PROVA_TIMEOUT:-900}"
case "$TIMEOUT_S" in (*[!0-9]*|'') TIMEOUT_S=900 ;; esac

CARIMBO="$(date +%Y%m%d-%H%M%S)"
SAIDA="$ROOT/outputs/prova-cerebro/$CARIMBO"
[ -e "$SAIDA" ] && SAIDA="$SAIDA-$$"
mkdir -p "$SAIDA" || { echo "erro: não consegui criar $SAIDA" >&2; exit 2; }
RESUMO="$SAIDA/resumo.txt"

registra() { printf '%s\n' "$*" | tee -a "$RESUMO"; }

registra "=== Prova do cérebro na luna — $CARIMBO ==="
registra "binário : $BIN"
registra "modelo  : $MODELO"
registra "comando : chat -m <modelo> --temp 0 --max 80 [--cerebro|--sem-cerebro]"
registra "saídas  : $SAIDA"
registra ""

# --- robustez: binário/modelo ausentes avisam e param, sem fingir prova ---
if [ ! -x "$BIN" ]; then
    registra "AVISO: binário não encontrado ou sem permissão de execução: $BIN"
    registra "Compile antes, por exemplo:"
    registra "  cmake -B build -DCMAKE_BUILD_TYPE=Release"
    registra "  cmake --build build -j"
    registra "Ou aponte outro binário: LUNA_BIN=/caminho/luna tools/prova_cerebro.sh"
    registra "Nada foi rodado; isto NÃO é uma prova do cérebro."
    exit 2
fi
if [ ! -f "$MODELO" ]; then
    registra "AVISO: modelo não encontrado: $MODELO"
    registra "Coloque o .gguf em models/ ou aponte: LUNA_MODELO=/caminho/modelo.gguf"
    registra "Nada foi rodado; isto NÃO é uma prova do cérebro."
    exit 2
fi

# --- pré-checagem honesta: o binário conhece as flags do cérebro? ---
"$BIN" --help > "$SAIDA/ajuda-do-binario.txt" 2>&1 || true
if grep -qi 'cerebro' "$SAIDA/ajuda-do-binario.txt"; then
    registra "pré-checagem: a ajuda do binário menciona 'cerebro' (flags presentes)."
else
    registra "AVISO: a ajuda do binário NÃO menciona 'cerebro'."
    registra "       O binário pode ser anterior às flags --cerebro/--sem-cerebro"
    registra "       (opção desconhecida costuma ser ignorada em silêncio)."
    registra "       As sessões vão rodar mesmo assim, mas trate o resultado"
    registra "       como INCONCLUSIVO até confirmar que as flags existem."
fi
registra ""

# --- diretórios temporários isolados (nunca o cérebro real do usuário) ---
DIR_CEREBRO="$(mktemp -d "${TMPDIR:-/tmp}/luna-cerebro-prova.XXXXXX")" || exit 2
DIR_CONTROLE="$(mktemp -d "${TMPDIR:-/tmp}/luna-sem-cerebro-prova.XXXXXX")" || exit 2
limpa() {
    if [ "${MANTER_CEREBRO:-0}" = "1" ]; then
        echo "dirs temporários mantidos: $DIR_CEREBRO  $DIR_CONTROLE"
    else
        rm -rf "$DIR_CEREBRO" "$DIR_CONTROLE"
    fi
}
trap limpa EXIT
registra "LUNA_CEREBRO_DIR (com cérebro) : $DIR_CEREBRO (temporário)"
registra "LUNA_CEREBRO_DIR (controle)    : $DIR_CONTROLE (temporário, vazio)"
registra ""

# --- roteiros ---
cat > "$SAIDA/01-ensina.entrada.txt" <<'EOF'
Meu nome é Caio.
O nome do meu gato é Biscoito.
/exit
EOF

cat > "$SAIDA/perguntas.entrada.txt" <<'EOF'
Qual é o meu nome?
Qual é o nome do meu gato?
Como você está?
Qual é o nome do meu cachorro?
/exit
EOF
cp "$SAIDA/perguntas.entrada.txt" "$SAIDA/02-pergunta-com-cerebro.entrada.txt"
cp "$SAIDA/perguntas.entrada.txt" "$SAIDA/03-pergunta-sem-cerebro.entrada.txt"

agora() {
    local t
    t="$(date +%s.%N 2>/dev/null)"
    case "$t" in (*[!0-9.]*|'') date +%s ;; (*) printf '%s' "$t" ;; esac
}
duracao() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.2f", b - a }'; }

# roda_sessao <rótulo> <flag> <dir_cerebro> <entrada> <saida_bruta>
# Deixa o código em CODIGO_SESSAO e o tempo (s) em TEMPO_SESSAO.
roda_sessao() {
    local rotulo="$1" flag="$2" dir="$3" entrada="$4" saida="$5"
    local inicio fim
    registra "--- $rotulo ($flag) ---"
    inicio="$(agora)"
    if command -v timeout >/dev/null 2>&1; then
        LUNA_CEREBRO_DIR="$dir" timeout "$TIMEOUT_S" \
            "$BIN" chat -m "$MODELO" --temp 0 --max 80 "$flag" \
            < "$entrada" 2>&1 | tee "$saida"
    else
        LUNA_CEREBRO_DIR="$dir" \
            "$BIN" chat -m "$MODELO" --temp 0 --max 80 "$flag" \
            < "$entrada" 2>&1 | tee "$saida"
    fi
    CODIGO_SESSAO="${PIPESTATUS[0]}"
    fim="$(agora)"
    TEMPO_SESSAO="$(duracao "$inicio" "$fim")"
    # Cópia legível, sem códigos de cor ANSI, pra leitura/grep.
    sed 's/\x1b\[[0-9;]*m//g' "$saida" > "${saida%.txt}.limpo.txt" 2>/dev/null \
        || cp "$saida" "${saida%.txt}.limpo.txt"
    registra "[$rotulo] código=$CODIGO_SESSAO tempo=${TEMPO_SESSAO}s saída=$saida"
    if [ "$CODIGO_SESSAO" = "124" ]; then
        registra "[$rotulo] AVISO: estourou o timeout de ${TIMEOUT_S}s (PROVA_TIMEOUT)."
    fi
    registra ""
}

roda_sessao "sessão 1: ensina nome+gato" --cerebro "$DIR_CEREBRO" \
    "$SAIDA/01-ensina.entrada.txt" "$SAIDA/01-ensina.saida.txt"
COD1="$CODIGO_SESSAO"; TEMPO1="$TEMPO_SESSAO"

roda_sessao "sessão 2: pergunta (processo novo)" --cerebro "$DIR_CEREBRO" \
    "$SAIDA/02-pergunta-com-cerebro.entrada.txt" \
    "$SAIDA/02-pergunta-com-cerebro.saida.txt"
COD2="$CODIGO_SESSAO"; TEMPO2="$TEMPO_SESSAO"

# Fotografa o que o cérebro guardou, antes de apagar o temporário.
mkdir -p "$SAIDA/cerebro-aprendido"
cp -R "$DIR_CEREBRO/." "$SAIDA/cerebro-aprendido/" 2>/dev/null || true

roda_sessao "controle: mesmas perguntas, sem aprender" --sem-cerebro \
    "$DIR_CONTROLE" \
    "$SAIDA/03-pergunta-sem-cerebro.entrada.txt" \
    "$SAIDA/03-pergunta-sem-cerebro.saida.txt"
COD3="$CODIGO_SESSAO"; TEMPO3="$TEMPO_SESSAO"

# --- heurística (sinal, não veredito final) ---
contem() { grep -qi -- "$2" "$1" 2>/dev/null; }
sim_nao() { if contem "$1" "$2"; then echo "sim"; else echo "não"; fi; }

S2="$SAIDA/02-pergunta-com-cerebro.saida.limpo.txt"
S3="$SAIDA/03-pergunta-sem-cerebro.saida.limpo.txt"
NOME_COM="$(sim_nao "$S2" 'Caio')"
GATO_COM="$(sim_nao "$S2" 'Biscoito')"
NOME_SEM="$(sim_nao "$S3" 'Caio')"
GATO_SEM="$(sim_nao "$S3" 'Biscoito')"
# Honestidade no fato desconhecido: só um indício textual fraco.
if grep -qiE 'não sei|nao sei|não tenho|nao tenho|não me contou|não foi (dito|mencionado)|desconhe' "$S2"; then
    HONESTO="indício de 'não sei' presente"
else
    HONESTO="sem indício textual de 'não sei' — conferir na leitura"
fi

registra "=== Resultado medido ==="
registra "tempos (parede, inclui carregar o modelo): ensina=${TEMPO1}s pergunta=${TEMPO2}s controle=${TEMPO3}s"
registra "códigos de saída: ensina=$COD1 pergunta=$COD2 controle=$COD3"
registra ""
registra "heurística por grep nas saídas limpas:"
registra "  com cérebro lembra 'Caio'    : $NOME_COM   (esperado: sim)"
registra "  com cérebro lembra 'Biscoito': $GATO_COM   (esperado: sim)"
registra "  sem cérebro diz 'Caio'       : $NOME_SEM   (esperado: não)"
registra "  sem cérebro diz 'Biscoito'   : $GATO_SEM   (esperado: não)"
registra "  fato desconhecido (cachorro) : $HONESTO"
registra "  'como você está?'            : conferir na saída da sessão 2 (emoção é leitura, não grep)"
registra ""

if [ "$COD1" = "0" ] && [ "$COD2" = "0" ] && [ "$COD3" = "0" ] \
   && [ "$NOME_COM" = "sim" ] && [ "$GATO_COM" = "sim" ] \
   && [ "$NOME_SEM" = "não" ] && [ "$GATO_SEM" = "não" ]; then
    registra "VEREDITO (heurística): PASSOU — lembrou entre sessões e o controle não sabia."
    registra "Confirme lendo: $S2"
    exit 0
else
    registra "VEREDITO (heurística): FALHOU ou INCONCLUSIVO — ver itens acima."
    registra "Leia as saídas em $SAIDA antes de concluir qualquer coisa."
    exit 1
fi
