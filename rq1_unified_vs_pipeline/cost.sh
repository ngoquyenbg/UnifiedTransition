#!/usr/bin/env bash
# Cost of the unified model and of the pipeline on one GPU (run alone on an idle GPU, after run.sh).
#  1. time of one training epoch (2 epochs per system; epoch time = interval between the two epoch lines)
#  2. inference time on the 1,000 test sentences, batch sizes 32 and 1
#  3. parameters and peak GPU memory at inference with all models loaded
source "$(dirname "$0")/../common.sh"
C=$OUT_DIR/cost; mkdir -p $C
stamp() { while IFS= read -r line; do echo "$(date +%s.%N) $line"; done; }
cd "$ROOT/src"
$PY -u train_biaffine.py --tag cost_biaffine --seed 42 --epochs 2 --patience 40 --dump_dir $C 2>&1 | stamp > $C/train_biaffine.tlog
$PY -u train_span.py --no_umls --batch 32 --gpu 0 --datasets nestedner --target nestedner --nested --nested_thresh 0.5 \
    --o_weight 0.2 --dropout 0.5 --epochs 2 --patience 60 --seed 42 --tag cost_span \
    --syn_dir $TREES/biaffine_s42 --syn_rel --test_dump $C/cost_span_test.jsonl --dev_dump $C/cost_span_dev.jsonl 2>&1 | stamp > $C/train_span.tlog
$PY -u train_tdp.py --tag cost_tdp --seed 42 --act_emb none --epochs 2 --patience 40 --dump_dir $C 2>&1 | stamp > $C/train_tdp.tlog
drop $CK/cost_biaffine_best.pt $CK/cost_tdp_best.pt $(span_ckpt cost_span)
rm -f $C/time_results.jsonl $C/mem_serving.jsonl
for bs in 32 1; do
    $PY time_infer.py A0 $bs
    $PY time_infer.py biaffine $bs
    TDP_FAST=1 TIME_NAME=tdp_gpu_fast $PY time_infer.py tdp $bs
done
for bs in 1 32; do for s in tdp pipeline; do $PY mem_serving.py $s $bs; done; done
$PY cost_summary.py
