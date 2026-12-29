#!/usr/bin/env bash
# RQ4: pre-training the unified model (composed action embeddings) on the five datasets with silver trees,
# then fine-tuning on ViMQ-Nested with the full training set and with 10% of it (700 sentences per seed).
# Needs unified_comp_s* from rq1_unified_vs_pipeline/run.sh.
source "$(dirname "$0")/../common.sh"
for ps in $SEEDS; do
    run pretrain_s$ps train_tdp.py --tag pretrain_s$ps --seed $ps --act_emb comp --rels_union --epochs 5 --pretrain_dirs $SILVER_DIRS
    run pretrain_trees_s$ps train_tdp.py --tag pretrain_trees_s$ps --seed $ps --act_emb comp --rels_union --epochs 5 --pretrain_no_ents --pretrain_dirs $SILVER_DIRS
done
for sd in $SEEDS; do
    run unified_comp_f10_s$sd train_tdp.py --tag unified_comp_f10_s$sd --seed $sd --act_emb comp --train_frac 0.1 --dump_dir $PRED
    drop $CK/unified_comp_f10_s${sd}_best.pt
    for ps in $SEEDS; do
        for frac in 1 0.1; do
            f=$([ $frac = 1 ] && echo "" || echo "_f10")
            run unified_comp${f}_pre${ps}_s$sd train_tdp.py --tag unified_comp${f}_pre${ps}_s$sd --seed $sd --act_emb comp \
                --train_frac $frac --rels_union --init_ckpt $CK/pretrain_s${ps}_best.pt --dump_dir $PRED
            run unified_comp${f}_pretrees${ps}_s$sd train_tdp.py --tag unified_comp${f}_pretrees${ps}_s$sd --seed $sd --act_emb comp \
                --train_frac $frac --rels_union --init_ckpt $CK/pretrain_trees_s${ps}_best.pt --dump_dir $PRED
            drop $CK/unified_comp${f}_pre${ps}_s${sd}_best.pt $CK/unified_comp${f}_pretrees${ps}_s${sd}_best.pt
        done
        # only the action embeddings (comp_type, comp_e, comp_g) are copied from the pre-trained model
        run unified_comp_f10_preact${ps}_s$sd train_tdp.py --tag unified_comp_f10_preact${ps}_s$sd --seed $sd --act_emb comp \
            --train_frac 0.1 --rels_union --init_ckpt $CK/pretrain_s${ps}_best.pt --init_only comp_type. comp_e. comp_g. --dump_dir $PRED
        drop $CK/unified_comp_f10_preact${ps}_s${sd}_best.pt
    done
    # one fixed vector per action learnt by a relational graph network over the oracle sequences of the
    # six training sets (the 700 ViMQ-Nested sentences of this seed and the five silver datasets), and random vectors
    run trans_emb_f10_s$sd build_trans_emb.py --vimq_frac 0.1 --subset_seed $sd --name f10_s$sd
    run unified_comp_f10_trans_s$sd train_tdp.py --tag unified_comp_f10_trans_s$sd --seed $sd --act_emb comp --train_frac 0.1 \
        --trans_emb $OUT_DIR/trans_emb/f10_s$sd.npz --dump_dir $PRED
    run unified_comp_f10_trand_s$sd train_tdp.py --tag unified_comp_f10_trand_s$sd --seed $sd --act_emb comp --train_frac 0.1 \
        --trans_emb $OUT_DIR/trans_emb/f10_s${sd}_rand.npz --dump_dir $PRED
    drop $CK/unified_comp_f10_trans_s${sd}_best.pt $CK/unified_comp_f10_trand_s${sd}_best.pt
    # pipeline with 10% of the training set (same 700 sentences)
    run biaffine_f10_s$sd train_biaffine.py --tag biaffine_f10_s$sd --seed $sd --train_frac 0.1 --dump_dir $PRED
    run convert_biaffine_f10_s$sd convert_preds.py biaffine_f10 biaffine_f10 $sd
    run span_f10_s$sd train_span.py $SPAN --seed $sd --tag span_f10_s$sd --train_frac 0.1 $(span_dumps span_f10_s$sd)
    run span_f10_biaftree_s$sd train_span.py $SPAN --seed $sd --tag span_f10_biaftree_s$sd --train_frac 0.1 \
        --syn_dir $TREES/biaffine_f10_s$sd --syn_rel $(span_dumps span_f10_biaftree_s$sd)
    drop $CK/biaffine_f10_s${sd}_best.pt $(span_ckpt span_f10_s$sd) $(span_ckpt span_f10_biaftree_s$sd)
done
