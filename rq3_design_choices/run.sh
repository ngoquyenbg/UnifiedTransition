#!/usr/bin/env bash
# RQ3: representations of past actions in the unified model (none and comp are trained in RQ1,
# the BiLSTM encoder in RQ2).
source "$(dirname "$0")/../common.sh"
for sd in $SEEDS; do
    for emb in ctx static comp_static; do
        run unified_${emb}_s$sd train_tdp.py --tag unified_${emb}_s$sd --seed $sd --act_emb $emb --epochs 40 --patience 40 --dump_dir $PRED
        drop $CK/unified_${emb}_s${sd}_best.pt
    done
done
