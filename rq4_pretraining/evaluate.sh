#!/usr/bin/env bash
# Table 3 and the RQ4 comparisons. Pre-trained systems have nine cells (3 pre-training x 3 fine-tuning seeds).
source "$(dirname "$0")/../common.sh"
cd "$ROOT/src"
pre() { echo "${1}7_s{seed} ${1}42_s{seed} ${1}123_s{seed}"; }
for sp in test dev; do
    for f in "" _f10; do
        $PY evaluate.py --split $sp --a $(pre unified_comp${f}_pre) --b unified_comp${f}_s{seed}
        $PY evaluate.py --split $sp --a $(pre unified_comp${f}_pretrees) --b unified_comp${f}_s{seed}
        $PY evaluate.py --split $sp --a $(pre unified_comp${f}_pre) --b $(pre unified_comp${f}_pretrees)
    done
    $PY evaluate.py --split $sp --a $(pre unified_comp_pre) --b span_biaftree_s{seed}
    $PY evaluate.py --split $sp --a $(pre unified_comp_f10_pre) --b span_f10_biaftree_s{seed}
    $PY evaluate.py --split $sp --a span_f10_biaftree_s{seed} --b span_f10_s{seed}
    $PY evaluate.py --split $sp --a $(pre unified_comp_f10_preact) --b unified_comp_f10_s{seed}
    $PY evaluate.py --split $sp --a $(pre unified_comp_f10_pre) --b $(pre unified_comp_f10_preact)
    $PY evaluate.py --split $sp --a unified_comp_f10_trans_s{seed} --b unified_comp_f10_s{seed}
    $PY evaluate.py --split $sp --a unified_comp_f10_trand_s{seed} --b unified_comp_f10_s{seed}
done
