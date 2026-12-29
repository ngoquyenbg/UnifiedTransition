#!/usr/bin/env bash
# Table 2: each system against Span with the same encoder.
source "$(dirname "$0")/../common.sh"
cd "$ROOT/src"
for sys in span_goldtree span_biaftree span_unifiedtree span_aux span_ctx unified_comp; do
    $PY evaluate.py --a ${sys}_s{seed} --b span_s{seed}
done
for sys in lstm_span_goldtree lstm_span_biaftree lstm_span_aux lstm_span_ctx lstm_unified_comp; do
    $PY evaluate.py --a ${sys}_s{seed} --b lstm_span_s{seed}
done
