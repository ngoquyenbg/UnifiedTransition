#!/usr/bin/env bash
# RQ2: Span with gold, biaffine and unified-model trees, and Span with joint syntax learning,
# with PhoBERT and with a BiLSTM encoder. Needs the outputs of rq1_unified_vs_pipeline/run.sh.
source "$(dirname "$0")/../common.sh"
for sd in $SEEDS; do
    run convert_unified_comp_s$sd convert_preds.py unified_comp comp $sd
    run span_goldtree_s$sd train_span.py $SPAN --seed $sd --tag span_goldtree_s$sd --syn_dir $VIMQ/ud --syn_rel $(span_dumps span_goldtree_s$sd)
    run span_unifiedtree_s$sd train_span.py $SPAN --seed $sd --tag span_unifiedtree_s$sd --syn_dir $TREES/comp_s$sd --syn_rel $(span_dumps span_unifiedtree_s$sd)
    run span_aux_s$sd train_span.py $SPAN --seed $sd --tag span_aux_s$sd --tdp_mode aux $(span_dumps span_aux_s$sd)
    run span_ctx_s$sd train_span.py $SPAN --seed $sd --tag span_ctx_s$sd --tdp_mode ctx $(span_dumps span_ctx_s$sd)
    drop $(span_ckpt span_goldtree_s$sd) $(span_ckpt span_unifiedtree_s$sd) $(span_ckpt span_aux_s$sd) $(span_ckpt span_ctx_s$sd)

    run lstm_span_s$sd train_span.py --encoder lstm $SPAN --seed $sd --tag lstm_span_s$sd $(span_dumps lstm_span_s$sd)
    run lstm_span_aux_s$sd train_span.py --encoder lstm $SPAN --seed $sd --tag lstm_span_aux_s$sd --tdp_mode aux $(span_dumps lstm_span_aux_s$sd)
    run lstm_span_ctx_s$sd train_span.py --encoder lstm $SPAN --seed $sd --tag lstm_span_ctx_s$sd --tdp_mode ctx $(span_dumps lstm_span_ctx_s$sd)
    run lstm_span_goldtree_s$sd train_span.py --encoder lstm $SPAN --seed $sd --tag lstm_span_goldtree_s$sd --syn_dir $VIMQ/ud --syn_rel $(span_dumps lstm_span_goldtree_s$sd)
    # the BiLSTM model trained with gold trees, evaluated with the trees of the biaffine parser
    D=$TREES/biaffine_s${sd}_devAsTest; mkdir -p $D
    ln -sfn $TREES/biaffine_s$sd/dev.ud.conllu $D/dev.ud.conllu
    ln -sfn $TREES/biaffine_s$sd/dev.ud.conllu $D/test.ud.conllu
    ln -sfn $VIMQ/ud/train.ud.conllu $D/train.ud.conllu
    run lstm_span_biaftree_s${sd}_test train_span.py --encoder lstm $SPAN_EVAL --seed $sd --syn_rel \
        --eval_ckpt $(span_ckpt lstm_span_goldtree_s$sd) --tag lstm_span_biaftree_s${sd}_test \
        --syn_dir $TREES/biaffine_s$sd --eval_dump $PRED/lstm_span_biaftree_s${sd}_test_preds.jsonl
    run lstm_span_biaftree_s${sd}_dev train_span.py --encoder lstm $SPAN_EVAL --seed $sd --syn_rel \
        --eval_ckpt $(span_ckpt lstm_span_goldtree_s$sd) --tag lstm_span_biaftree_s${sd}_dev \
        --syn_dir $D --eval_file $VIMQ/dev.jsonl --eval_dump $PRED/lstm_span_biaftree_s${sd}_dev_preds.jsonl
    drop $(span_ckpt lstm_span_s$sd) $(span_ckpt lstm_span_aux_s$sd) $(span_ckpt lstm_span_ctx_s$sd) $(span_ckpt lstm_span_goldtree_s$sd)

    run lstm_unified_comp_s$sd train_tdp.py --encoder lstm --tag lstm_unified_comp_s$sd --seed $sd --act_emb comp --epochs 60 --patience 60 --dump_dir $PRED
    drop $CK/lstm_unified_comp_s${sd}_best.pt
done
