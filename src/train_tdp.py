import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import config as C
from tdp_system import WORD_REL, State, Vocab, build_vocab, load_split, oracle

from paths import OUT, SILVER
CKPT_DIR = OUT / 'checkpoints'
LOG_DIR = OUT / 'logs_tdp'
MULTI_DATA = str(SILVER)
NULL = -1


def encode(sents, tokenizer, vocab, max_bpe=256):
    out = []
    for s in sents:
        ids, first = [tokenizer.cls_token_id], []
        for w in s['syll']:
            p = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(w)) or [tokenizer.unk_token_id]
            first.append(len(ids))
            ids += p
        ids.append(tokenizer.sep_token_id)
        assert len(ids) <= max_bpe, f'câu quá dài ({len(ids)} BPE)'
        acts, _, _ = oracle(s, vocab)
        out.append({**s, 'ids': ids, 'first': first, 'acts': acts + [vocab.n_actions]})
    return out


def batches(data, bs, shuffle, rng):
    idx = list(range(len(data)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [data[k] for k in idx[i:i + bs]]


class TDP(nn.Module):
    def __init__(self, vocab, bert=C.BERT_MODEL, d_x=384, d_lab=32, d_c=512, d_act=128,
                 d_hist=256, dropout=0.33, act_emb='ctx', d_in=None, encoder='bert', graph=None, trans=None):
        super().__init__()
        self.vocab = vocab
        self.act_emb_mode = act_emb
        if d_in is not None:
            self.bert = None
        elif encoder == 'lstm':
            from lstm_encoder import LSTMEncoder
            self.bert = LSTMEncoder()
        else:
            self.bert = AutoModel.from_pretrained(bert)
        self.proj = nn.Linear(self.bert.config.hidden_size if d_in is None else d_in, d_x)
        self.null = nn.Parameter(torch.zeros(d_x))
        self.lab = nn.Embedding(vocab.R + 1, d_lab)
        self.drop = nn.Dropout(dropout)
        self.comp = act_emb.startswith('comp')
        self.use_hist = act_emb in ('ctx', 'static')
        d_hist_in = d_hist if self.use_hist else 0
        d_in = 9 * d_x + 4 * d_lab + d_hist_in
        self.mlp = nn.Sequential(nn.Linear(d_in, d_c), nn.GELU(), nn.Dropout(dropout))
        self.DONE = vocab.n_actions
        self.A = vocab.n_actions + 1
        self.pad_id = 1
        self.emit_bias = 0.0
        self.E0 = vocab.emit0
        self.out = nn.Linear(d_c, self.E0 + 1)
        self.emit_h = nn.Linear(d_c + d_x, d_c // 2)
        self.emit_o = nn.Linear(d_c // 2, vocab.T)
        if self.use_hist:
            self.act_type = nn.Embedding(self.A, d_act)
            self.act_ctx = nn.Linear(d_act + d_c, d_act) if act_emb == 'ctx' else None
            self.hist = nn.LSTMCell(d_act, d_hist)
            self.h0 = nn.Parameter(torch.zeros(d_hist))
        if self.comp:
            self.comp_type = nn.Embedding(self.A, d_x)
            self.comp_e = nn.Linear(3 * d_x, d_x) if act_emb == 'comp' else None
            self.comp_g = nn.Linear(3 * d_x, d_x)
        self.wrel = vocab.rel2i.get(WORD_REL)
        self.graph = graph is not None
        if self.graph:
            assert self.comp, '--graph_emb cần --act_emb comp|comp_static'
            G, Rg, a2r = graph
            self.register_buffer('G', G)
            self.register_buffer('Rg', Rg)
            self.register_buffer('a2r', a2r)
            dg = G.size(1)
            self.g_node_W = nn.Parameter(torch.zeros(d_x, dg)); self.g_node_b = nn.Parameter(torch.zeros(d_x))
            self.g_act_W = nn.Parameter(torch.zeros(d_x, dg)); self.g_act_b = nn.Parameter(torch.zeros(d_x))
        self.trans = trans is not None
        if self.trans:
            assert self.comp, '--trans_emb cần --act_emb comp|comp_static'
            self.register_buffer('Tg', trans)
            self.t_W = nn.Parameter(torch.zeros(d_x, trans.size(1))); self.t_b = nn.Parameter(torch.zeros(d_x))

    def act_vec(self, a):
        e = self.comp_type(a)
        if self.graph:
            e = e + F.linear(self.Rg[self.a2r[a]], self.g_act_W, self.g_act_b)
        if self.trans:
            e = e + F.linear(self.Tg[a], self.t_W, self.t_b)
        return e

    def encode(self, batch, device):
        L = max(len(s['ids']) for s in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for b, s in enumerate(batch):
            ids[b, :len(s['ids'])] = torch.tensor(s['ids'])
            att[b, :len(s['ids'])] = 1
        h = self.bert(ids.to(device), att.to(device)).last_hidden_state
        n = max(len(s['first']) for s in batch)
        first = torch.zeros((len(batch), n), dtype=torch.long)
        for b, s in enumerate(batch):
            first[b, :len(s['first'])] = torch.tensor(s['first'])
        x = h.gather(1, first.to(device).unsqueeze(-1).expand(-1, -1, h.size(-1)))
        x = self.proj(x)
        if self.graph:
            gid = torch.full((len(batch), n), self.G.size(0) - 1, dtype=torch.long)
            for b, s in enumerate(batch):
                gid[b, :len(s['gid'])] = torch.tensor(s['gid'])
            x = x + F.linear(self.G[gid.to(device)], self.g_node_W, self.g_node_b)
        x = self.drop(x)
        return torch.cat([x, self.null.view(1, 1, -1).expand(x.size(0), 1, -1)], dim=1)

    def _feat_idx(self, st, n):
        s = st.stack
        g = lambda k: s[-k] if len(s) >= k else n
        s0, s1, s2 = g(1), g(2), g(3)
        b0 = st.b if st.b < st.n else n
        b1 = st.b + 1 if st.b + 1 < st.n else n
        lo0 = st.lo[s0] if s0 < n else n
        hi0 = st.hi[s0] if s0 < n else n
        lo1 = st.lo[s1] if s1 < n else n
        hi1 = st.hi[s1] if s1 < n else n
        rel_id = lambda c: 0 if c is None else 1 + self.vocab.rel2i.get(st.rel[c], 0)
        labs = [rel_id(st.lchild[s0]) if s0 < n else 0, rel_id(st.rchild[s0]) if s0 < n else 0,
                rel_id(st.lchild[s1]) if s1 < n else 0, rel_id(st.rchild[s1]) if s1 < n else 0]
        K = self.vocab.K
        lok = [st.lo[s[-1 - k]] if k < len(s) else n for k in range(K + 1)]
        return [s0, s1, s2, b0, b1, lo0, hi0, lo1, hi1] + lok, labs

    def _mask(self, st):
        v = self.vocab
        m = torch.zeros(self.A, dtype=torch.bool)
        shift_ok, arc_ok, n_k, done = st.valid(v)
        if shift_ok:
            m[0] = True
        if arc_ok:
            m[1:1 + 2 * v.R] = True
            if self.wrel is not None:
                m[1 + self.wrel] = False
                if not st.word_arc_ok():
                    m[1 + v.R + self.wrel] = False
        if n_k:
            m[v.emit0:v.emit0 + n_k * v.T] = True
            for t, k in done:
                m[v.emit(t, k)] = False
        if st.terminal():
            m[:1 + 2 * v.R] = False
            m[self.DONE] = True
        return m

    def run(self, batch, device, gold=True, X=None, yields=None):
        if X is None:
            X = self.encode(batch, device)
        else:
            X = self.drop(self.proj(X))
            X = torch.cat([X, self.null.view(1, 1, -1).expand(X.size(0), 1, -1)], dim=1)
        B, n_pad = X.size(0), X.size(1) - 1
        states = [State(len(s['syll'])) for s in batch]
        ptr = [0] * B
        active = list(range(B))
        finished = [False] * B
        h = c = None
        Rn = X
        if self.use_hist:
            h = self.h0.unsqueeze(0).expand(B, -1).contiguous()
            c = torch.zeros_like(h)
        losses, n_steps = [], 0
        max_steps = 4 * max(len(s['syll']) for s in batch) + 64
        for _ in range(max_steps):
            if gold:
                active = [b for b in range(B) if ptr[b] < len(batch[b]['acts'])]
            else:
                active = [b for b in active if not finished[b]]
            if not active:
                break
            idx, labs, masks = [], [], []
            for b in active:
                i, l = self._feat_idx(states[b], len(states[b].head))
                idx.append([k if k < len(states[b].head) else n_pad for k in i])
                labs.append(l)
                masks.append(self._mask(states[b]))
            act_t = torch.tensor(active, device=device)
            idx_t = torch.tensor(idx, device=device)
            feats = torch.cat([Rn[act_t.unsqueeze(1), idx_t[:, :5]].reshape(len(active), -1),
                               X[act_t.unsqueeze(1), idx_t[:, 5:9]].reshape(len(active), -1)], dim=-1)
            parts = [feats, self.lab(torch.tensor(labs, device=device)).reshape(len(active), -1)]
            if h is not None:
                parts.append(h[act_t])
            ct = self.mlp(torch.cat(parts, dim=-1))
            base = self.out(ct)
            xl = X[act_t.unsqueeze(1), idx_t[:, 9:]]
            ze = torch.tanh(self.emit_h(torch.cat([ct.unsqueeze(1).expand(-1, xl.size(1), -1), xl], dim=-1)))
            em = self.emit_o(self.drop(ze)).reshape(len(active), -1)
            logits = torch.cat([base[:, :self.E0], em, base[:, self.E0:]], dim=-1)
            mask = torch.stack(masks).to(device)
            if not gold and self.emit_bias:
                logits = logits.clone()
                logits[:, self.E0:self.DONE] += self.emit_bias
            logits = logits.masked_fill(~mask, -1e4)
            if gold:
                tgt = torch.tensor([batch[b]['acts'][ptr[b]] for b in active], device=device)
                assert bool(mask[torch.arange(len(active)), tgt].all()), 'oracle chọn hành động bị che'
                losses.append(F.cross_entropy(logits, tgt, reduction='sum'))
                n_steps += len(active)
                chosen = tgt
            else:
                chosen = logits.argmax(-1)
            if h is not None:
                e = self.act_type(chosen)
                if self.act_ctx is not None:
                    e = torch.tanh(self.act_ctx(torch.cat([e, ct], dim=-1)))
                h_new, c_new = self.hist(e, (h[act_t], c[act_t]))
                h = h.index_copy(0, act_t, h_new)
                c = c.index_copy(0, act_t, c_new)
            comp_rows = []
            new_yields = []
            for k, b in enumerate(active):
                a = int(chosen[k])
                if a == self.DONE:
                    finished[b] = True
                else:
                    kind, lab = self.vocab.decode(a)
                    if yields is not None and kind != 'EMIT':
                        s = states[b].stack
                        new_yields.append((b, states[b].b if kind == 'SHIFT' else s[-1] if kind == 'LA' else s[-2]))
                    if self.comp and kind != 'SHIFT':
                        s = states[b].stack
                        if kind == 'LA':
                            hd, dp = s[-1], s[-2]
                        elif kind == 'RA':
                            hd, dp = s[-2], s[-1]
                        else:
                            hd, dp = s[-1], n_pad
                        comp_rows.append((k, b, hd, dp))
                    states[b].apply(kind, lab)
                ptr[b] += 1
            if comp_rows:
                ks, bs_, hs, ds = (torch.tensor(v, device=device) for v in zip(*comp_rows))
                ta = self.act_vec(chosen[ks])
                z = torch.cat([ta, Rn[bs_, hs], Rn[bs_, ds]], dim=-1)
                e = torch.tanh(self.comp_e(z)) if self.comp_e is not None else ta
                g = torch.sigmoid(self.comp_g(z))
                Rn = Rn.index_put((bs_, hs), g * e + (1 - g) * Rn[bs_, hs])
            if new_yields:
                yb, yh = zip(*new_yields)
                vec = Rn[torch.tensor(yb, device=device), torch.tensor(yh, device=device)]
                for (b, hd), v in zip(new_yields, vec):
                    yields.append((b, states[b].lo[hd], states[b].hi[hd], v))
        if gold:
            return torch.stack(losses).sum() / max(n_steps, 1)
        for st in states:
            if st.terminal():
                st.finish()
            else:
                for x in st.stack[1:]:
                    st.head[x], st.rel[x] = st.stack[0], 'dep'
                st.head[st.stack[0]], st.rel[st.stack[0]] = -1, 'root'
        return states


def words_of(head, rel):
    w = []
    for i in range(len(head)):
        j = i
        while rel[j] == WORD_REL:
            j = head[j]
        w.append(j)
    return w


def score(sents, states):
    tp = fp = fn = 0
    ua = la = tot = 0
    seg_tp = seg_p = seg_g = 0
    wua = wla = wtot = 0
    for s, st in zip(sents, states):
        g, p = set(s['ents']), st.ents
        tp += len(g & p); fp += len(p - g); fn += len(g - p)
        for i in range(len(s['head'])):
            tot += 1
            if st.head[i] == s['head'][i]:
                ua += 1
                la += st.rel[i] == s['rel'][i]
        gw, pw = words_of(s['head'], s['rel']), words_of(st.head, st.rel)
        span = lambda w: {(f, max(i for i in range(len(w)) if w[i] == f)) for f in set(w)}
        gs, ps = span(gw), span(pw)
        seg_tp += len(gs & ps); seg_p += len(ps); seg_g += len(gs)
        good = {f for f, _ in gs & ps}
        for f, _ in gs:
            wtot += 1
            if f in good:
                gh = gw[s['head'][f]] if s['head'][f] >= 0 else -1
                ph = pw[st.head[f]] if st.head[f] >= 0 else -1
                if gh == ph:
                    wua += 1
                    wla += st.rel[f] == s['rel'][f]
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * P * R / (P + R) if P + R else 0.0
    sp, sr = seg_tp / max(seg_p, 1), seg_tp / max(seg_g, 1)
    return {'ner_p': P, 'ner_r': R, 'ner_f1': f1, 'uas': ua / tot, 'las': la / tot,
            'seg_f1': 2 * sp * sr / (sp + sr) if sp + sr else 0.0,
            'w_uas': wua / wtot, 'w_las': wla / wtot}


@torch.no_grad()
def evaluate(model, data, device, bs=64):
    model.eval()
    states = []
    for batch in batches(data, bs, False, None):
        states += model.run(batch, device, gold=False)
    return score(data, states), states


def dump(path, data, states, vocab):
    with open(path, 'w', encoding='utf-8') as f:
        for s, st in zip(data, states):
            fmt = lambda E: sorted([[' '.join(s['syll'][a:b + 1]), a, b, t] for a, b, t in E], key=lambda x: (x[1], x[2], x[3]))
            f.write(json.dumps({'words': s['syll'], 'pred': fmt(st.ents), 'gold': fmt(set(s['ents'])),
                                'head': st.head, 'rel': st.rel}, ensure_ascii=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--act_emb', choices=['ctx', 'static', 'none', 'comp', 'comp_static'], default='ctx')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=40)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=C.LR_BERT)
    ap.add_argument('--lr_head', type=float, default=C.LR_HEAD)
    ap.add_argument('--weight_decay', type=float, default=C.WEIGHT_DECAY)
    ap.add_argument('--dropout', type=float, default=0.33)
    ap.add_argument('--train_limit', type=int, default=0)
    ap.add_argument('--encoder', choices=['bert', 'lstm'], default='bert')
    ap.add_argument('--dump_dir', default=None)
    ap.add_argument('--data_dir', default=None)
    ap.add_argument('--graph_emb', default=None)
    ap.add_argument('--train_frac', type=float, default=1.0)
    ap.add_argument('--pretrain_dirs', nargs='*', default=None)
    ap.add_argument('--rels_union', action='store_true')
    ap.add_argument('--init_ckpt', default=None)
    ap.add_argument('--pretrain_no_ents', action='store_true')
    ap.add_argument('--init_only', nargs='*', default=None)
    ap.add_argument('--trans_emb', default=None)
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True); CKPT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        handlers=[logging.FileHandler(LOG_DIR / f'{args.tag}.log'), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger()
    log.info(f'[config] {vars(args)}')

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    rng = random.Random(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL)
    rd = lambda d, sp, pre='': [{**x, 'ents': [(a, b, pre + t) for a, b, t in x['ents']]}
                                for x in map(json.loads, open(Path(d) / f'{sp}.tdp.jsonl', encoding='utf-8'))]
    if args.pretrain_dirs:
        raw = {'train': [x for d in args.pretrain_dirs for x in rd(d, 'train', Path(d).name + ':')]}
        devs = [x for d in args.pretrain_dirs for x in rd(d, 'dev', Path(d).name + ':')]
        raw['dev'] = random.Random(args.seed).sample(devs, min(2000, len(devs)))
        raw['test'] = raw['dev'][:200]
        log.info(f'[pretrain] {[Path(d).name for d in args.pretrain_dirs]}: train {len(raw["train"])} câu, dev {len(raw["dev"])}')
    elif args.data_dir:
        raw = {sp: rd(args.data_dir, sp) for sp in ('train', 'dev', 'test')}
    else:
        raw = {sp: load_split(sp) for sp in ('train', 'dev', 'test')}
    vocab = build_vocab(raw['train'])
    if args.pretrain_no_ents:
        assert args.pretrain_dirs, '--pretrain_no_ents chỉ dùng cùng --pretrain_dirs'
        n_e = sum(len(x['ents']) for v in raw.values() for x in v)
        raw = {sp: [{**x, 'ents': []} for x in v] for sp, v in raw.items()}
        log.info(f'[pretrain_no_ents] xoá {n_e} thực thể; chỉ còn hành động SHIFT/LA/RA')
    if args.train_frac < 1.0:
        k = max(1, int(round(len(raw['train']) * args.train_frac)))
        raw['train'] = random.Random(args.seed).sample(raw['train'], k)
        log.info(f'train_frac={args.train_frac}: giữ {k} câu train')
    if args.data_dir or args.pretrain_dirs:
        vocab = Vocab({r for v in raw.values() for s_ in v for r in s_['rel'] if r != 'root'}, vocab.types)
    if args.rels_union:
        U = {r for sp in ('train', 'dev', 'test') for s_ in load_split(sp) for r in s_['rel']}
        for d in sorted(Path(MULTI_DATA).iterdir()):
            for sp in ('train', 'dev', 'test'):
                U |= {r for x in map(json.loads, open(d / f'{sp}.tdp.jsonl', encoding='utf-8')) for r in x['rel']}
        vocab = Vocab(U - {'root'}, vocab.types)
        log.info(f'[rels_union] {vocab.R} nhãn cung')
    graph = None
    if args.graph_emb:
        import unicodedata
        z = np.load(args.graph_emb)
        node2i = {k: i for i, k in enumerate(z['nodes'].tolist())}
        grel2i = {k: i for i, k in enumerate(z['rels'].tolist())}
        G = torch.tensor(np.concatenate([z['node_emb'], np.zeros((1, z['node_emb'].shape[1]))]), dtype=torch.float32)
        Rg = torch.tensor(np.concatenate([z['rel_emb'], np.zeros((1, z['rel_emb'].shape[1]))]), dtype=torch.float32)
        ds = Path(args.data_dir).name if args.data_dir else 'vimq_nested'
        a2r = []
        for a in range(vocab.n_actions + 1):
            kind, lab = vocab.decode(a) if a < vocab.n_actions else ('DONE', None)
            key = lab if kind in ('LA', 'RA') else f'ENT:{ds}:{lab[0]}' if kind == 'EMIT' else None
            a2r.append(grel2i.get(key, len(grel2i)))
        n_map = sum(r < len(grel2i) for r in a2r)
        graph = (G, Rg, torch.tensor(a2r))
        for sp, v in raw.items():
            hit = tot = 0
            for s_ in v:
                s_['gid'] = [node2i.get(unicodedata.normalize('NFC', w.lower()), len(node2i)) for w in s_['syll']]
                hit += sum(g < len(node2i) for g in s_['gid']); tot += len(s_['gid'])
            log.info(f'[graph] {sp}: {hit / tot:.4f} âm tiết có nút trong đồ thị')
        log.info(f'[graph] {args.graph_emb}: {len(node2i)} nút, {len(grel2i)} quan hệ, d={G.size(1)}; '
                 f'{n_map}/{len(a2r)} hành động có vector quan hệ (bộ "{ds}")')
    trans = None
    if args.trans_emb:
        z = np.load(args.trans_emb)
        t2i = {k: i for i, k in enumerate(z['acts'].tolist())}
        ds = Path(args.data_dir).name if args.data_dir else 'vimq_nested'
        rows, n_map = [], 0
        for a in range(vocab.n_actions + 1):
            kind, lab = vocab.decode(a) if a < vocab.n_actions else ('DONE', None)
            name = ('SHIFT' if kind == 'SHIFT' else f'{kind}:{lab}' if kind in ('LA', 'RA')
                    else f'EMIT:{ds}:{lab[0]}:{lab[1]}' if kind == 'EMIT' else None)
            if name in t2i:
                rows.append(z['act_emb'][t2i[name]]); n_map += 1
            else:
                rows.append(np.zeros(z['act_emb'].shape[1], dtype='f4'))
        trans = torch.tensor(np.stack(rows), dtype=torch.float32)
        log.info(f'[trans] {args.trans_emb}: {len(t2i)} transition trong đồ thị, d={trans.size(1)}; '
                 f'{n_map}/{len(rows)} hành động của mô hình có vector (bộ "{ds}")')
    data = {sp: encode(v, tok, vocab) for sp, v in raw.items()}
    if args.train_limit:
        data['train'] = data['train'][:args.train_limit]
        data['dev'] = data['dev'][:max(args.train_limit // 4, 50)]
    log.info(f'train {len(data["train"])} / dev {len(data["dev"])} / test {len(data["test"])} câu; '
             f'{vocab.n_actions} hành động ({vocab.R} nhãn cung, {vocab.T} loại thực thể)')

    model = TDP(vocab, dropout=args.dropout, act_emb=args.act_emb, encoder=args.encoder, graph=graph, trans=trans).to(device)
    model.pad_id = tok.pad_token_id
    if args.init_ckpt:
        sd, own = torch.load(args.init_ckpt, map_location=device), model.state_dict()
        loaded, skipped = [], []
        for k, v in sd.items():
            if args.init_only is not None and not any(k.startswith(pf) for pf in args.init_only):
                continue
            if k in own and own[k].shape == v.shape:
                own[k] = v; loaded.append(k)
            elif k == 'comp_type.weight' and own[k].size(1) == v.size(1):
                own[k][:model.E0] = v[:model.E0]; loaded.append(k + '[:E0]')
            else:
                skipped.append(k)
        model.load_state_dict(own)
        log.info(f'[init] {args.init_ckpt}: nạp {len(loaded)} tensor; bỏ qua {skipped}')
    bert_p = list(model.bert.parameters())
    head_p = [p for n, p in model.named_parameters() if not n.startswith('bert.')]
    opt = torch.optim.AdamW([{'params': bert_p, 'lr': args.lr_head if args.encoder == 'lstm' else args.lr},
                             {'params': head_p, 'lr': args.lr_head}],
                            weight_decay=args.weight_decay)
    n_batches = (len(data['train']) + args.batch - 1) // args.batch
    sched = get_linear_schedule_with_warmup(opt, n_batches * args.epochs // 10, n_batches * args.epochs)

    best, bad = -1.0, 0
    ckpt = CKPT_DIR / f'{args.tag}_best.pt'
    log.info(f'{"Ep":>3} {"loss":>7} {"time":>5} | dev NER P/R/F1          | UAS    LAS    seg    wUAS   wLAS | sel')
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for batch in batches(data['train'], args.batch, True, rng):
            loss = model.run(batch, device, gold=True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        m, _ = evaluate(model, data['dev'], device)
        sel = (m['ner_f1'] + m['las']) / 2
        mark = ''
        if sel > best:
            best, bad, mark = sel, 0, ' ***'
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        log.info(f'{ep:>3} {tot / n_batches:>7.4f} {time.time() - t0:>5.0f} | '
                 f'{m["ner_p"]:.4f} {m["ner_r"]:.4f} {m["ner_f1"]:.4f} | '
                 f'{m["uas"]:.4f} {m["las"]:.4f} {m["seg_f1"]:.4f} {m["w_uas"]:.4f} {m["w_las"]:.4f} | {sel:.4f}{mark}')
        if bad >= args.patience:
            log.info(f'dừng sớm ở epoch {ep}')
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    res = {'tag': args.tag, 'args': vars(args), 'best_dev_sel': best}
    for sp in ('dev', 'test'):
        m, states = evaluate(model, data[sp], device)
        res[sp] = m
        log.info(f'[{args.tag}] {sp.upper()}  NER P={m["ner_p"]:.4f} R={m["ner_r"]:.4f} F1={m["ner_f1"]:.4f}  '
                 f'UAS={m["uas"]:.4f} LAS={m["las"]:.4f} seg={m["seg_f1"]:.4f} '
                 f'wUAS={m["w_uas"]:.4f} wLAS={m["w_las"]:.4f}')
        if args.dump_dir and not args.pretrain_dirs:
            dump(Path(args.dump_dir) / f'{args.tag}_{sp}_preds.jsonl', data[sp], states, vocab)
    json.dump(res, open(CKPT_DIR / f'{args.tag}_results.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
