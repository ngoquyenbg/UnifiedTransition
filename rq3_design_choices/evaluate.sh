#!/usr/bin/env bash
# Each representation of past actions against the base model (none).
source "$(dirname "$0")/../common.sh"
cd "$ROOT/src"
for sp in test dev; do
    for emb in ctx static comp comp_static; do
        $PY evaluate.py --split $sp --a unified_${emb}_s{seed} --b unified_none_s{seed}
    done
    $PY evaluate.py --split $sp --a lstm_unified_comp_s{seed} --b lstm_span_s{seed}
done
