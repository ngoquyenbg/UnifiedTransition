#!/usr/bin/env bash
# Table 1 and the RQ1 comparisons (test and development sets).
source "$(dirname "$0")/../common.sh"
cd "$ROOT/src"
for sp in test dev; do
    $PY evaluate.py --split $sp --a biaffine_s{seed}
    $PY evaluate.py --split $sp --a span_s{seed}
    $PY evaluate.py --split $sp --a span_biaftree_s{seed}
    $PY evaluate.py --split $sp --a unified_comp_s{seed}
    $PY evaluate.py --split $sp --a unified_none_s{seed} --b biaffine_s{seed}
    $PY evaluate.py --split $sp --a unified_none_s{seed} --b span_biaftree_s{seed}
    $PY evaluate.py --split $sp --a unified_none_s{seed} --b span_s{seed}
done
