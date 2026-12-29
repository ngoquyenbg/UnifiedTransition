import json, sys
from syntax_feats import read_conllu

def to_words(words, head, rel):
    n = len(words)
    first = list(range(n))
    for i in range(n):
        if rel[i] == '@w':
            first[i] = first[head[i]] if head[i] < i else head[i]
    groups = {}
    for i in range(n):
        groups.setdefault(first[i], []).append(i)
    starts = sorted(groups)
    ok = all(groups[s] == list(range(s, s + len(groups[s]))) for s in starts)
    if not ok:
        groups = {i: [i] for i in range(n)}; starts = list(range(n)); first = list(range(n))
    s2w = {}
    for w, s in enumerate(starts):
        for i in groups[s]:
            s2w[i] = w
    toks = []
    for w, s in enumerate(starts):
        h = head[s]
        wh = 0 if h < 0 else s2w[h] + 1
        r = 'root' if h < 0 else (rel[s] if rel[s] != '@w' else 'compound')
        toks.append((s, groups[s][-1], wh, r))
    return toks, ok

def convert(pred_path, out_path):
    bad = 0
    with open(out_path, 'w', encoding='utf-8') as f:
        for k, line in enumerate(open(pred_path)):
            r = json.loads(line)
            toks, ok = to_words(r['words'], r['head'], r['rel'])
            bad += not ok
            f.write(f"# sent_id = pred-{k}\n# text = {' '.join(r['words'])}\n")
            for w, (s, e, h, d) in enumerate(toks, 1):
                form = ' '.join(r['words'][s:e + 1])
                f.write(f"{w}\t{form}\t{form}\t_\t_\t_\t{h}\t{d}\t_\tSyllStart={s}|SyllEnd={e}\n")
            f.write('\n')
    return bad

def word_uas(gold_path, pred_path):
    G, P = read_conllu(gold_path), read_conllu(pred_path)
    n = ua = la = 0
    for (_, gt), (_, pt) in zip(G, P):
        gs = {(s, e): (gt[h - 1][:2] if h else None, d) for s, e, h, d in gt}
        for s, e, h, d in pt:
            ph = pt[h - 1][:2] if h else None
            if (s, e) in gs and gs[(s, e)][0] == ph:
                ua += 1; la += gs[(s, e)][1] == d
        n += len(gt)
    return 100 * ua / n, 100 * la / n
