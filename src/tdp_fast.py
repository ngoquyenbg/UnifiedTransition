import collections

import numpy as np
import torch


def _valid_done(st, K):
    n_k = min(len(st.stack), K + 1)
    done = []
    if n_k and st.ents:
        by_span = collections.defaultdict(list)
        for a, b, t in st.ents:
            by_span[(a, b)].append(t)
        hi0 = st.hi[st.stack[-1]]
        for k in range(n_k):
            for t in by_span.get((st.lo[st.stack[-1 - k]], hi0), ()):
                done.append((t, k))
    return st.b < st.n, len(st.stack) >= 2, n_k, done


def fast_run(self, batch, device, gold=False, X=None, yields=None):
    assert not gold and X is None and yields is None and not self.use_hist and not self.comp, 'chỉ cho giải mã act_emb=none'
    from tdp_system import State
    v = self.vocab
    K, T, R, E0, DONE, A = v.K, v.T, v.R, self.E0, self.DONE, self.A
    t2i = {t: i for i, t in enumerate(v.types)}
    wrel = self.wrel
    X = self.encode(batch, device)
    B, n_pad = X.size(0), X.size(1) - 1
    states = [State(len(s['syll'])) for s in batch]
    finished = [False] * B
    active = list(range(B))
    rel2i = v.rel2i
    max_steps = 4 * max(len(s['syll']) for s in batch) + 64
    nfeat = 9 + K + 1
    for _ in range(max_steps):
        active = [b for b in active if not finished[b]]
        if not active:
            break
        na = len(active)
        idx = np.empty((na, nfeat), dtype=np.int64)
        labs = np.empty((na, 4), dtype=np.int64)
        mask = np.zeros((na, A), dtype=bool)
        for r, b in enumerate(active):
            st = states[b]
            n = st.n
            s = st.stack
            ls = len(s)
            s0 = s[-1] if ls >= 1 else n
            s1 = s[-2] if ls >= 2 else n
            s2 = s[-3] if ls >= 3 else n
            b0 = st.b if st.b < n else n
            b1 = st.b + 1 if st.b + 1 < n else n
            row = [s0, s1, s2, b0, b1,
                   st.lo[s0] if s0 < n else n, st.hi[s0] if s0 < n else n,
                   st.lo[s1] if s1 < n else n, st.hi[s1] if s1 < n else n]
            row += [st.lo[s[-1 - k]] if k < ls else n for k in range(K + 1)]
            idx[r] = [k if k < n else n_pad for k in row]
            rid = lambda c: 0 if c is None else 1 + rel2i.get(st.rel[c], 0)
            labs[r] = (rid(st.lchild[s0]) if s0 < n else 0, rid(st.rchild[s0]) if s0 < n else 0,
                       rid(st.lchild[s1]) if s1 < n else 0, rid(st.rchild[s1]) if s1 < n else 0)
            shift_ok, arc_ok, n_k, done = _valid_done(st, K)
            m = mask[r]
            if shift_ok:
                m[0] = True
            if arc_ok:
                m[1:1 + 2 * R] = True
                if wrel is not None:
                    m[1 + wrel] = False
                    if not st.word_arc_ok():
                        m[1 + R + wrel] = False
            if n_k:
                m[E0:E0 + n_k * T] = True
                for t, k in done:
                    m[E0 + k * T + t2i[t]] = False
            if st.terminal():
                m[:1 + 2 * R] = False
                m[DONE] = True
        act_t = torch.as_tensor(active, device=device)
        idx_t = torch.from_numpy(idx).to(device)
        rows = act_t.unsqueeze(1)
        feats = torch.cat([X[rows, idx_t[:, :5]].reshape(na, -1),
                           X[rows, idx_t[:, 5:9]].reshape(na, -1),
                           self.lab(torch.from_numpy(labs).to(device)).reshape(na, -1)], dim=-1)
        ct = self.mlp(feats)
        base = self.out(ct)
        xl = X[rows, idx_t[:, 9:]]
        ze = torch.tanh(self.emit_h(torch.cat([ct.unsqueeze(1).expand(-1, xl.size(1), -1), xl], dim=-1)))
        em = self.emit_o(ze).reshape(na, -1)
        logits = torch.cat([base[:, :E0], em, base[:, E0:]], dim=-1)
        if self.emit_bias:
            logits[:, E0:DONE] += self.emit_bias
        logits = logits.masked_fill(~torch.from_numpy(mask).to(device), -1e4)
        for b, a in zip(active, logits.argmax(-1).tolist()):
            if a == DONE:
                finished[b] = True
            else:
                kind, lab = v.decode(a)
                states[b].apply(kind, lab)
    for st in states:
        if st.terminal():
            st.finish()
        else:
            for x in st.stack[1:]:
                st.head[x], st.rel[x] = st.stack[0], 'dep'
            st.head[st.stack[0]], st.rel[st.stack[0]] = -1, 'root'
    return states
