import json, random, sys, time, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train_gnn_emb import RGCN, DistMult
from tdp_system import State, Vocab, build_vocab, load_split, oracle

from paths import OUT, SILVER
ONLY = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None
NAME = sys.argv[sys.argv.index('--name') + 1] if '--name' in sys.argv else None
VFRAC = float(sys.argv[sys.argv.index('--vimq_frac') + 1]) if '--vimq_frac' in sys.argv else 1.0
SSEED = int(sys.argv[sys.argv.index('--subset_seed') + 1]) if '--subset_seed' in sys.argv else 42
SEED, DIM, HID, STEPS, BATCH, NEG = 42, 128, 256, 400, 65536, 4
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(8)
key = lambda w: 'W:' + unicodedata.normalize('NFC', w.lower().replace('_', ' '))


def act_name(vocab, a, ds):
    kd, lab = vocab.decode(a)
    if kd == 'SHIFT':
        return 'SHIFT'
    if kd in ('LA', 'RA'):
        return f'{kd}:{lab}'
    t, k = lab
    return f'EMIT:{ds}:{t}:{k}'


sources = {'vimq_nested': (load_split('train'), None)}
for d in sorted(SILVER.iterdir()):
    sp = {s: [json.loads(l) for l in open(d / f'{s}.tdp.jsonl', encoding='utf-8')] for s in ('train', 'dev', 'test')}
    for s in sp.values():
        for x in s:
            x['ents'] = [tuple(e) for e in x['ents']]
    rels = {r for s in sp.values() for x in s for r in x['rel'] if r != 'root'}
    sources[d.name] = (sp['train'], Vocab(rels, build_vocab(sp['train']).types))
sources['vimq_nested'] = (sources['vimq_nested'][0], build_vocab(sources['vimq_nested'][0]))
if VFRAC < 1.0:
    _tr = sources['vimq_nested'][0]
    _k = max(1, int(round(len(_tr) * VFRAC)))
    sources['vimq_nested'] = (random.Random(SSEED).sample(_tr, _k), sources['vimq_nested'][1])
if ONLY:
    sources = {ONLY: sources[ONLY]}

node2i, rel2i, triples = {}, {}, Counter()
nid = lambda k: node2i.setdefault(k, len(node2i))
for r in ('s0', 's1', 'b0', 'next'):
    rel2i[r] = len(rel2i)
n_steps, n_fail = 0, Counter()
for ds, (sents, vocab) in sources.items():
    for s in sents:
        try:
            acts, _, _ = oracle(s, vocab)
        except (RuntimeError, AssertionError):
            n_fail[ds] += 1
            continue
        w = [key(x) for x in s['syll']]
        st, prev = State(len(w)), None
        for a in acts:
            an = nid(act_name(vocab, a, ds))
            if st.stack:
                triples[(nid(w[st.stack[-1]]), rel2i['s0'], an)] += 1
            if len(st.stack) >= 2:
                triples[(nid(w[st.stack[-2]]), rel2i['s1'], an)] += 1
            if st.b < st.n:
                triples[(nid(w[st.b]), rel2i['b0'], an)] += 1
            if prev is not None:
                triples[(prev, rel2i['next'], an)] += 1
            prev = an
            st.apply(*vocab.decode(a))
            n_steps += 1
tri = np.array(sorted(triples), dtype=np.int64)
N, R = len(node2i), len(rel2i)
acts_all = sorted(k for k in node2i if not k.startswith('W:'))
print(f'{N} nút ({len(acts_all)} transition, {N - len(acts_all)} từ), {R} nhãn quan hệ, {len(tri)} bộ ba khác nhau '
      f'({sum(triples.values())} lần xuất hiện, {n_steps} bước oracle); oracle lỗi: {dict(n_fail)}')
print('theo nhãn:', {r: int((tri[:, 1] == i).sum()) for r, i in rel2i.items()})
print('số câu train theo nguồn:', {k: len(v[0]) for k, v in sources.items()})
if '--count' in sys.argv:
    sys.exit(0)

perm = np.random.permutation(len(tri))
n_ho = len(tri) // 50
ho, tr = tri[perm[:n_ho]], tri[perm[n_ho:]]
ei = torch.tensor(np.concatenate([tr[:, [0, 2]].T, tr[:, [2, 0]].T], 1))
et = torch.tensor(np.concatenate([tr[:, 1], tr[:, 1] + R]))
x = nn.Parameter(torch.randn(N, DIM) * 0.1)
enc, dec = RGCN(DIM, HID, DIM, 2 * R), DistMult(R, DIM)
opt = torch.optim.Adam([x] + list(enc.parameters()) + list(dec.parameters()), lr=1e-2)
trt = torch.tensor(tr)
t0 = time.time()
for step in range(1, STEPS + 1):
    enc.train()
    h = enc(x, ei, et)
    idx = torch.randint(0, len(tr), (BATCH,))
    s_, r_, o_ = trt[idx, 0], trt[idx, 1], trt[idx, 2]
    pos = dec(h[s_], r_, h[o_])
    neg = dec(h[s_].repeat(NEG, 1), r_.repeat(NEG), h[torch.randint(0, N, (BATCH * NEG,))])
    loss = F.softplus(-pos).mean() + F.softplus(neg).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        print(f'  bước {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)', flush=True)

enc.eval()
with torch.no_grad():
    H = enc(x, ei, et)
    Wr = dec.W.weight.detach()


def mrr(H, Wr, rows):
    rr = []
    for c in torch.tensor(rows).split(2048):
        sc = (H[c[:, 0]] * Wr[c[:, 1]]) @ H.t()
        gold = sc.gather(1, c[:, 2:3])
        rr.append(1.0 / (1 + (sc > gold).sum(1).float()))
    return torch.cat(rr).mean().item()


gen = torch.Generator().manual_seed(SEED)
Hr = torch.randn(H.shape, generator=gen) * H.norm(dim=1, keepdim=True) / H.size(1) ** 0.5
Wrr = torch.randn(Wr.shape, generator=gen) * Wr.norm(dim=1, keepdim=True) / Wr.size(1) ** 0.5
print(f'MRR 2% giữ lại: thật {mrr(H, Wr, ho):.4f} | ngẫu nhiên {mrr(Hr, Wrr, ho):.4f}')

out = OUT / 'trans_emb'
out.mkdir(parents=True, exist_ok=True)
nodes = [k for k, _ in sorted(node2i.items(), key=lambda kv: kv[1])]
np.savez(out / (f'{NAME}_raw.npz' if NAME else 'raw.npz'), nodes=np.array(nodes), node_emb=H.numpy(), rels=np.array(list(rel2i)), rel_emb=Wr.numpy())

A = H.numpy()[[node2i[k] for k in acts_all]]
def cn(m):
    m = m - m.mean(0, keepdims=True)
    return (m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-8)).astype('f4')
An = cn(A)
rng = np.random.default_rng(SEED)
Ar = rng.normal(size=An.shape); Ar = (Ar / np.linalg.norm(Ar, axis=1, keepdims=True)).astype('f4')
iu = np.triu_indices(len(A), 1)
cos = lambda M: float(((M / np.linalg.norm(M, axis=1, keepdims=True)) @ (M / np.linalg.norm(M, axis=1, keepdims=True)).T)[iu].mean())
print(f'cos TB mọi cặp transition: thô {cos(A):.4f} -> sau chuẩn hoá {cos(An):.4f} | đối chứng {cos(Ar):.4f}')
a2i = {k: i for i, k in enumerate(acts_all)}
for q in ['SHIFT', 'LA:nsubj', 'RA:obj', 'RA:@w', 'LA:@w', 'EMIT:vimq_nested:DISEASE:0', 'EMIT:phoner:LOCATION:0']:
    if q in a2i:
        s = An @ An[a2i[q]]
        print(f'{q:28s} ->', [acts_all[k] for k in np.argsort(-s)[1:7]])
np.savez(out / (f'{NAME}.npz' if NAME else 'real.npz'), acts=np.array(acts_all), act_emb=An)
np.savez(out / (f'{NAME}_rand.npz' if NAME else 'rand.npz'), acts=np.array(acts_all), act_emb=Ar)
print(f'đã ghi {out}/{NAME or "real"}.npz + rand ({len(acts_all)} transition, d={An.shape[1]})')
