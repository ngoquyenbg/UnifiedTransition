import numpy as np

DEPRELS = sorted('''acl advcl advmod amod appos aux case cc ccomp clf compound conj cop csubj dep det
discourse dislocated expl fixed flat iobj list mark nmod nsubj nummod obj obl parataxis punct root
vocative reparandum xcomp acl:relcl acl:subj acl:tmod acl:tonp advcl:objective advmod:adj advmod:dir advmod:neg
appos:nmod aux:pass clf:det compound:adj compound:amod compound:apr compound:atov compound:dir
compound:pron compound:prt compound:redup compound:svc compound:verbnoun compound:vmod compound:z
csubj:asubj csubj:pass csubj:vsubj det:pmod flat:date flat:foreign flat:name flat:number flat:redup
flat:time mark:pcomp nmod:poss nsubj:nn nsubj:pass nsubj:xsubj nummod:det obl:about obl:adj obl:adv
obl:agent obl:comp obl:iobj obl:tmod obl:with xcomp:adj xcomp:dir xcomp:vcomp'''.split())
REL2ID = {r: i + 1 for i, r in enumerate(DEPRELS)}
N_STRUCT = 6
N_REL = len(DEPRELS) + 1


def read_conllu(path):
    sents, text, toks = [], None, []
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if not line:
            if toks:
                sents.append((text, toks))
            text, toks = None, []
        elif line.startswith('# text'):
            text = line.split('=', 1)[1].strip()
        elif not line.startswith('#'):
            c = line.split('\t')
            misc = dict(kv.split('=') for kv in c[9].split('|'))
            toks.append((int(misc['SyllStart']), int(misc['SyllEnd']), int(c[6]), c[7]))
    if toks:
        sents.append((text, toks))
    return sents


def span_grid(toks, n_syll, max_span_len):
    nw = len(toks)
    head = [h - 1 for _, _, h, _ in toks]
    syll2w = np.empty(n_syll, dtype=np.int64)
    wstart, wend = [], []
    for w, (s, e, _, _) in enumerate(toks):
        syll2w[s:e + 1] = w
        wstart.append(s); wend.append(e)
    assert wend[-1] == n_syll - 1 and all(wstart[k + 1] == wend[k] + 1 for k in range(nw - 1))
    lo, hi = list(range(nw)), list(range(nw))
    for w in range(nw):
        a = w
        while head[a] >= 0:
            a = head[a]
            lo[a] = min(lo[a], w); hi[a] = max(hi[a], w)
    struct = np.zeros((n_syll, max_span_len), dtype=np.int64)
    rel = np.zeros((n_syll, max_span_len), dtype=np.int64)
    for i in range(n_syll):
        for L in range(max_span_len):
            j = i + L
            if j >= n_syll:
                break
            wi, wj = syll2w[i], syll2w[j]
            if wstart[wi] != i or wend[wj] != j:
                struct[i, L] = 1
                continue
            roots = [w for w in range(wi, wj + 1) if not (wi <= head[w] <= wj)]
            if len(roots) == 1:
                r = roots[0]
                struct[i, L] = 2 if (lo[r] == wi and hi[r] == wj) else 3
                rel[i, L] = REL2ID.get(toks[r][3], 0)
            else:
                struct[i, L] = 4 if len(roots) == 2 else 5
    return struct, rel


def attach_syntax(recs, conllu_path, max_span_len):
    sents = read_conllu(conllu_path)
    assert len(sents) == len(recs), f'{conllu_path}: {len(sents)} câu != {len(recs)} bản ghi'
    for k, (rec, (text, toks)) in enumerate(zip(recs, sents)):
        assert text.lower().split() == rec['words'], f'lệch câu {k} ở {conllu_path}'
        rec['syn_struct'], rec['syn_rel'] = span_grid(toks, len(rec['words']), max_span_len)
