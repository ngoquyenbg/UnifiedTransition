"""Summary of rq1_unified_vs_pipeline/cost.sh: training time (epoch time x number of epochs used in the
experiments: parser 40, Span 60, unified model 40), inference time and memory."""
import json
import re

from paths import OUT

C = OUT / 'cost'


def epoch_sec(path):
    ts = {}
    for line in open(path, encoding='utf-8').read().replace('\r', '\n').split('\n'):
        m = re.match(r'^(\d+\.\d+) +(\d+) +[\d.]+ ', line)
        if m:
            ts[int(m.group(2))] = float(m.group(1))
    return ts[2] - ts[1]


ep = {k: epoch_sec(C / f'train_{k}.tlog') for k in ('biaffine', 'span', 'tdp')}
pipe = (ep['biaffine'] * 40 + ep['span'] * 60) / 60
uni = ep['tdp'] * 40 / 60
print(f'training: pipeline {pipe:.0f} min (parser {ep["biaffine"]:.1f} s/epoch x 40, Span {ep["span"]:.1f} s/epoch x 60), '
      f'unified {uni:.0f} min ({ep["tdp"]:.1f} s/epoch x 40), ratio {pipe / uni:.1f}')
T = {(r['model'], r['bs']): r for r in map(json.loads, open(C / 'time_results.jsonl'))}
for bs in (32, 1):
    print(f'inference bs={bs}: pipeline {T[("A0", bs)]["sec"] + T[("biaffine", bs)]["sec"]:.2f} s, '
          f'unified {T[("tdp_gpu_fast", bs)]["sec"]:.2f} s')
M = {(r['system'], r['bs']): r for r in map(json.loads, open(C / 'mem_serving.jsonl'))}
for s in ('tdp', 'pipeline'):
    print(f'{s}: {M[(s, 32)]["params"] / 1e6:.1f}M parameters, peak memory {M[(s, 1)]["peak_mb"]:.0f} MB (bs=1), '
          f'{M[(s, 32)]["peak_mb"]:.0f} MB (bs=32)')
