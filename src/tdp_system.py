import collections
import json

from syntax_feats import read_conllu

from paths import VIMQ
NESTED_DIR = str(VIMQ)
WORD_REL = '@w'
EMIT_K = 6


def load_split(split, ud_dir=f'{NESTED_DIR}/ud', ner_dir=NESTED_DIR):
    sents = read_conllu(f'{ud_dir}/{split}.ud.conllu')
    data = [json.loads(l) for l in open(f'{ner_dir}/{split}.jsonl', encoding='utf-8')]
    assert len(sents) == len(data)
    out = []
    for (text, toks), d in zip(sents, data):
        syll = d['vi_sentence_str'].lower().split()
        assert text.lower().split() == syll
        n = len(syll)
        head, rel = [None] * n, [None] * n
        first = [s for s, _, _, _ in toks]
        for s, e, h, r in toks:
            head[s] = first[h - 1] if h > 0 else -1
            rel[s] = r
            for k in range(s + 1, e + 1):
                head[k], rel[k] = k - 1, WORD_REL
        ents = [(e['vi_start_token_idx'], e['vi_end_token_idx'], e['label']) for e in d['entities']
                if 0 <= e['vi_start_token_idx'] <= e['vi_end_token_idx'] < n]
        out.append({'syll': syll, 'head': head, 'rel': rel, 'ents': ents})
    return out


class Vocab:
    def __init__(self, rels, types, K=EMIT_K):
        self.rels = sorted(rels)
        self.types = sorted(types)
        self.R, self.T, self.K = len(self.rels), len(self.types), K
        self.rel2i = {r: i for i, r in enumerate(self.rels)}
        self.type2i = {t: i for i, t in enumerate(self.types)}
        self.emit0 = 1 + 2 * self.R
        self.n_actions = self.emit0 + self.T * (K + 1)

    def shift(self):
        return 0

    def la(self, r):
        return 1 + self.rel2i[r]

    def ra(self, r):
        return 1 + self.R + self.rel2i[r]

    def emit(self, t, k=0):
        return self.emit0 + k * self.T + self.type2i[t]

    def decode(self, a):
        if a == 0:
            return ('SHIFT', None)
        a -= 1
        if a < self.R:
            return ('LA', self.rels[a])
        a -= self.R
        if a < self.R:
            return ('RA', self.rels[a])
        a -= self.R
        return ('EMIT', (self.types[a % self.T], a // self.T))


class State:

    def __init__(self, n):
        self.n = n
        self.stack = []
        self.b = 0
        self.head = [None] * n
        self.rel = [None] * n
        self.lo = list(range(n))
        self.hi = list(range(n))
        self.lchild = [None] * n
        self.rchild = [None] * n
        self.pure = [True] * n
        self.ents = set()

    def terminal(self):
        return self.b == self.n and len(self.stack) == 1

    def apply(self, kind, lab):
        if kind == 'SHIFT':
            self.stack.append(self.b)
            self.b += 1
        elif kind == 'LA':
            s0 = self.stack.pop()
            s1 = self.stack.pop()
            self.head[s1], self.rel[s1] = s0, lab
            self.lo[s0] = self.lo[s1]
            self.lchild[s0] = s1
            self.pure[s0] = False
            self.stack.append(s0)
        elif kind == 'RA':
            s0 = self.stack.pop()
            s1 = self.stack[-1]
            self.head[s0], self.rel[s0] = s1, lab
            self.hi[s1] = self.hi[s0]
            self.rchild[s1] = s0
            self.pure[s1] = self.pure[s1] and lab == WORD_REL and self.pure[s0]
        elif kind == 'EMIT':
            t, k = lab
            self.ents.add((self.lo[self.stack[-1 - k]], self.hi[self.stack[-1]], t))
        else:
            raise ValueError(kind)

    def emit_span(self, k):
        return self.lo[self.stack[-1 - k]], self.hi[self.stack[-1]]

    def valid(self, vocab):
        shift_ok = self.b < self.n
        arc_ok = len(self.stack) >= 2
        n_k = min(len(self.stack), vocab.K + 1)
        done = set()
        if n_k:
            by_span = collections.defaultdict(set)
            for a, b, t in self.ents:
                by_span[(a, b)].add(t)
            for k in range(n_k):
                for t in by_span.get(self.emit_span(k), ()):
                    done.add((t, k))
        return shift_ok, arc_ok, n_k, done

    def word_arc_ok(self):
        s0, s1 = self.stack[-1], self.stack[-2]
        return s0 == s1 + 1 and self.hi[s1] == s1 and self.pure[s0]

    def finish(self):
        assert self.terminal()
        r = self.stack[0]
        self.head[r], self.rel[r] = -1, 'root'


def _subtree_bounds(head):
    n = len(head)
    lo, hi = list(range(n)), list(range(n))
    for w in range(n):
        a = w
        while head[a] >= 0:
            a = head[a]
            lo[a] = min(lo[a], w)
            hi[a] = max(hi[a], w)
    return lo, hi


def _longest_chain(pts):
    pts = sorted(pts)
    if not pts:
        return []
    best = [1] * len(pts)
    prev = [-1] * len(pts)
    for i in range(len(pts)):
        for j in range(i):
            if pts[j][0] <= pts[i][0] and pts[j][1] <= pts[i][1] and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    i = max(range(len(pts)), key=lambda k: best[k])
    chain = []
    while i >= 0:
        chain.append(pts[i])
        i = prev[i]
    return chain[::-1]


def oracle(sent, vocab):
    head, rel, n = sent['head'], sent['rel'], len(sent['syll'])
    lo, hi = _subtree_bounds(head)
    left = [sorted([c for c in range(n) if head[c] == h and c < h], reverse=True) for h in range(n)]
    right = [sorted([c for c in range(n) if head[c] == h and c > h]) for h in range(n)]

    lost = collections.Counter()
    kind = {}
    pts = collections.defaultdict(list)
    point = {}
    gold = set(sent['ents'])
    for a, b, t in sorted(gold):
        roots = [w for w in range(a, b + 1) if not (a <= head[w] <= b)]
        if len(roots) != 1:
            kind[(a, b, t)] = 'multihead'
            continue
        r = roots[0]
        lb = [r] + [lo[c] for c in left[r]]
        rb = [r] + [hi[c] for c in right[r]]
        if a not in lb:
            kind[(a, b, t)] = 'cut_left'
            continue
        k = lb.index(a)
        if b in rb:
            pts[r].append((k, rb.index(b)))
            point[(a, b, t)] = (r, (k, rb.index(b)))
        else:
            d = next(c for c in right[r] if lo[c] <= b <= hi[c])
            pts[r].append((k, right[r].index(d) + 1))

    plan, on_chain = {}, collections.defaultdict(set)
    for h in range(n):
        chain = _longest_chain(pts.get(h, []))
        on_chain[h] = set(chain)
        moves, cur = [], (0, 0)
        for p in sorted(set(chain)) + [(len(left[h]), len(right[h]))]:
            moves += ['L'] * (p[0] - cur[0]) + ['R'] * (p[1] - cur[1])
            cur = p
        plan[h] = moves

    k0_only = {e for e, (r, p) in point.items() if p in on_chain[r]}
    st = State(n)
    ptr = [0] * n
    acts = []

    def complete(x):
        return ptr[x] == len(plan[x])

    def emit_all():
        for k in range(len(st.stack)):
            a, b = st.emit_span(k)
            for t in sorted(t for (x, y, t) in gold if (x, y) == (a, b) and (x, y, t) not in st.ents
                            and (k == 0 or (x, y, t) not in k0_only)):
                if k > vocab.K:
                    kind.setdefault((a, b, t), 'kmax')
                    continue
                acts.append(vocab.emit(t, k)); st.apply('EMIT', (t, k))

    while True:
        emit_all()
        if st.terminal() and complete(st.stack[0]):
            break
        if len(st.stack) >= 2:
            s0, s1 = st.stack[-1], st.stack[-2]
            nxt0 = plan[s0][ptr[s0]] if ptr[s0] < len(plan[s0]) else None
            nxt1 = plan[s1][ptr[s1]] if ptr[s1] < len(plan[s1]) else None
            if head[s1] == s0 and nxt0 == 'L' and complete(s1):
                acts.append(vocab.la(rel[s1])); st.apply('LA', rel[s1])
                ptr[s0] += 1
                continue
            if head[s0] == s1 and nxt1 == 'R' and complete(s0):
                acts.append(vocab.ra(rel[s0])); st.apply('RA', rel[s0])
                ptr[s1] += 1
                continue
        if st.b < n:
            acts.append(vocab.shift()); st.apply('SHIFT', None)
            continue
        raise RuntimeError('oracle kẹt: ' + ' '.join(sent['syll']))
    st.finish()
    assert st.head == head and st.rel == rel, 'oracle không dựng lại đúng cây'
    for e in gold - st.ents:
        lost[kind.get(e, 'other')] += 1
    return acts, st.ents, lost


def build_vocab(sents):
    rels = {r for s in sents for r in s['rel'] if r != 'root'}
    types = {t for s in sents for _, _, t in s['ents']}
    return Vocab(rels, types)


if __name__ == '__main__':
    tr = load_split('train')
    vocab = build_vocab(tr)
    print(f'vocab: {vocab.R} nhãn cung, {vocab.T} loại thực thể, K={vocab.K}, {vocab.n_actions} hành động')
    for split in ('train', 'dev', 'test'):
        sents = tr if split == 'train' else load_split(split)
        tot = got = 0
        lost = collections.Counter()
        steps = []
        kdist = collections.Counter()
        for s in sents:
            acts, ents, l = oracle(s, vocab)
            gold = set(s['ents'])
            assert ents <= gold
            tot += len(gold); got += len(ents); lost.update(l)
            steps.append(len(acts))
            for a in acts:
                kd, lab = vocab.decode(a)
                if kd == 'EMIT':
                    kdist[lab[1]] += 1
            st = State(len(s['syll']))
            for a in acts:
                kd, lab = vocab.decode(a)
                if kd == 'RA' and lab == WORD_REL:
                    assert st.word_arc_ok(), 'mặt nạ RA(@w) chặn hành động oracle'
                st.apply(kd, lab)
            st.finish()
            assert st.head == s['head'] and st.ents == ents
        print(f'{split}: phủ {got}/{tot} = {100 * got / tot:.2f}%  mất {dict(lost)}  '
              f'(trùng span-nhãn trong gold tính 1)  bước/câu TB {sum(steps) / len(steps):.1f} max {max(steps)}  '
              f'EMIT theo k {dict(sorted(kdist.items()))}')
