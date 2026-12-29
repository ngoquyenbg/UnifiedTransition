#!/usr/bin/env bash
# RQ1: unified model versus the pipeline (biaffine parser -> Span with predicted trees), full training set.
source "$(dirname "$0")/../common.sh"
for sd in $SEEDS; do
    run biaffine_s$sd train_biaffine.py --tag biaffine_s$sd --seed $sd --dump_dir $PRED
    run convert_biaffine_s$sd convert_preds.py biaffine biaffine $sd
    run unified_none_s$sd train_tdp.py --tag unified_none_s$sd --seed $sd --act_emb none --epochs 40 --patience 40 --dump_dir $PRED
    run unified_comp_s$sd train_tdp.py --tag unified_comp_s$sd --seed $sd --act_emb comp --epochs 40 --patience 40 --dump_dir $PRED
    run span_s$sd train_span.py $SPAN --seed $sd --tag span_s$sd $(span_dumps span_s$sd)
    run span_biaftree_s$sd train_span.py $SPAN --seed $sd --tag span_biaftree_s$sd \
        --syn_dir $TREES/biaffine_s$sd --syn_rel $(span_dumps span_biaftree_s$sd)
    # checkpoints kept for the cost measurement: biaffine_s7, unified_none_s42, span_s42
    [ $sd = 7 ] || drop $CK/biaffine_s${sd}_best.pt
    [ $sd = 42 ] || drop $CK/unified_none_s${sd}_best.pt $(span_ckpt span_s$sd)
    drop $CK/unified_comp_s${sd}_best.pt $(span_ckpt span_biaftree_s$sd)
done
