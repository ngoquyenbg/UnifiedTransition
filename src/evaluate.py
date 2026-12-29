"""Scores and paired bootstrap tests on saved predictions.

Each system is given as one or more tag templates containing {seed}; the prediction files are
$OUT_DIR/preds/<tag>_<split>_preds.jsonl. A cell is one (template, seed) pair.

  python evaluate.py --a unified_comp_s{seed}
  python evaluate.py --a unified_comp_pre7_s{seed} unified_comp_pre42_s{seed} unified_comp_pre123_s{seed} \
                     --b unified_comp_s{seed}

With --b, every cell of A is compared with the cell of B that has the same seed (and the same template
index when A and B have the same number of templates). The statistic is the mean difference over cells;
the one-sided p-value is the share of 2,000 sentence-level bootstrap resamples (shared by all cells)
on which the difference has the opposite sign or is zero.

NER: micro P/R/F1, exact match of first syllable, last syllable and type.
Parsing: word segmentation F1, UAS and LAS at the word level against the gold trees (a word counts only
if its boundaries and those of its head are correct; LAS compares the universal part of the label).
"""
import argparse
import json
import random

import numpy as np

from paths import OUT, VIMQ
from pred_to_conllu import to_words
from syntax_feats import read_conllu
from tdp_system import load_split

ap = argparse.ArgumentParser()
ap.add_argument('--a', nargs='+', required=True)
ap.add_argument('--b', nargs='+', default=None)
ap.add_argument('--split', default='test', choices=('dev', 'test'))
ap.add_argument('--seeds', nargs='+', type=int, default=[7, 42, 123])
ap.add_argument('--json', default=None, help='also write the result to this file')
args = ap.parse_args()

E = lambda l: {(a, b, t) for _, a, b, t in l}  # noqa: E731
GSY = load_split(args.split)
GW = [t for _, t in read_conllu(VIMQ / 'ud' / f'{args.split}.ud.conllu')]
rng = random.Random(0)
BOOT = np.array([[rng.randrange(len(GSY)) for _ in range(len(GSY))] for _ in range(2000)])


def counts(tag):
    path = OUT / 'preds' / f'{tag}_{args.split}_preds.jsonl'
    rows = [json.loads(l) for l in open(path, encoding='utf-8')]
    assert len(rows) == len(GSY), path
    ner, par = [], []
    has_tree = 'head' in rows[0]
    for r, s, gt in zip(rows, GSY, GW):
        assert r['words'] == s['syll'] and E(r['gold']) == set(s['ents']), path
        g, p = E(r['gold']), E(r['pred'])
        ner.append((len(g & p), len(p), len(g)))
        if has_tree:
            pt = to_words(r['words'], r['head'], r['rel'])[0]
            gs = {(a, b): (gt[h - 1][:2] if h else None, d) for a, b, h, d in gt}
            tp = ua = la = 0
            for a, b, h, d in pt:
                ph = pt[h - 1][:2] if h else None
                if (a, b) in gs:
                    tp += 1
                    if gs[(a, b)][0] == ph:
                        ua += 1
                        la += gs[(a, b)][1].split(':')[0] == d.split(':')[0]
            par.append((len(gt), len(pt), tp, ua, la))
    ner = np.array(ner, float)
    return (ner if ner[:, 1].sum() else None), (np.array(par, float) if has_tree else None)


METRICS = {
    'ner_p': (0, lambda s: 100 * s[..., 0] / s[..., 1]),
    'ner_r': (0, lambda s: 100 * s[..., 0] / s[..., 2]),
    'ner_f1': (0, lambda s: 200 * s[..., 0] / (s[..., 1] + s[..., 2])),
    'seg_f1': (1, lambda s: 200 * s[..., 2] / (s[..., 0] + s[..., 1])),
    'uas': (1, lambda s: 100 * s[..., 3] / s[..., 0]),
    'las': (1, lambda s: 100 * s[..., 4] / s[..., 0]),
}


def cells(templates):
    return {(i, sd): counts(t.format(seed=sd)) for i, t in enumerate(templates) for sd in args.seeds}


def score(C):
    out = {}
    for m, (k, fn) in METRICS.items():
        v = [fn(c[k].sum(0)) for c in C.values() if c[k] is not None]
        if v:
            out[m] = float(np.mean(v))
    out['ner_f1_cells'] = [float(METRICS['ner_f1'][1](c[0].sum(0))) for c in C.values() if c[0] is not None]
    return out


def compare(A, B, nb):
    out = {}
    for m in ('ner_f1', 'uas', 'las'):
        k, fn = METRICS[m]
        if any(c[k] is None for c in list(A.values()) + list(B.values())):
            continue
        d, tot = [], 0
        for (i, sd), a in A.items():
            b = B[(i if nb > 1 else 0, sd)]
            d.append(float(fn(a[k].sum(0)) - fn(b[k].sum(0))))
            tot = tot + fn(a[k][BOOT].sum(1)) - fn(b[k][BOOT].sum(1))
        md = float(np.mean(d))
        p = float((tot <= 0).mean() if md >= 0 else (tot >= 0).mean())
        out[m] = {'diff': md, 'positive': int(sum(x > 0 for x in d)), 'cells': len(d), 'p_one_sided': p}
    return out


A = cells(args.a)
res = {'split': args.split, 'a': {'templates': args.a, **score(A)}}
fmt = lambda s: '  '.join(f'{m} {s[m]:.2f}' for m in METRICS if m in s)  # noqa: E731
print(f'[{args.split}] A = {" ".join(args.a)}\n    {fmt(res["a"])}')
if args.b:
    assert len(args.b) in (1, len(args.a)), '--b needs one template or as many as --a'
    B = cells(args.b)
    res['b'] = {'templates': args.b, **score(B)}
    res['a_minus_b'] = compare(A, B, len(args.b))
    print(f'    B = {" ".join(args.b)}\n    {fmt(res["b"])}')
    for m, r in res['a_minus_b'].items():
        print(f'    A - B {m}: {r["diff"]:+.2f}  ({r["positive"]}/{r["cells"]} cells positive, one-sided p = {r["p_one_sided"]:.3f})')
if args.json:
    json.dump(res, open(args.json, 'w'), indent=1)
