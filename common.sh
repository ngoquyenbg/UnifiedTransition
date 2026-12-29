set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-python}
export DATA_DIR=${DATA_DIR:-$ROOT/data}
export OUT_DIR=${OUT_DIR:-$ROOT/outputs}
export PYTHONUNBUFFERED=1
VIMQ=$DATA_DIR/vimq_nested
SILVER=$DATA_DIR/silver
for part1 in "$SILVER"/*/*.tdp.jsonl.part1; do
    [ -e "$part1" ] || continue
    full=${part1%.part1}
    [ -f "$full" ] || cat "$full".part[0-9]* > "$full"
done
PRED=$OUT_DIR/preds
CK=$OUT_DIR/checkpoints
TREES=$OUT_DIR/trees
LOGS=$OUT_DIR/logs
mkdir -p "$PRED" "$CK" "$TREES" "$LOGS"
SEEDS="7 42 123"
SILVER_DIRS="$SILVER/vimedner $SILVER/vietmedner $SILVER/vietbioner $SILVER/phoner $SILVER/envimedner"
SPAN="--no_umls --batch 32 --gpu 0 --datasets nestedner --target nestedner --nested --nested_thresh 0.5 --o_weight 0.2 --dropout 0.5 --epochs 60 --patience 60"
SPAN_EVAL="--no_umls --batch 32 --gpu 0 --datasets nestedner --target nestedner --nested --nested_thresh 0.5 --o_weight 0.2 --dropout 0.5"

run() {
    local name=$1; shift
    if [ -f "$LOGS/$name.done" ]; then echo "skip $name (done)"; return; fi
    echo "$(date +%T) run $name"
    (cd "$ROOT/src" && $PY "$@") > "$LOGS/$name.log" 2>&1
    touch "$LOGS/$name.done"
}

span_dumps() { echo "--test_dump $PRED/$1_test_preds.jsonl --dev_dump $PRED/$1_dev_preds.jsonl"; }
span_ckpt() { echo "$CK/phobert-base_nestedner_span_$1_best.pt"; }
drop() { rm -f "$@"; }
