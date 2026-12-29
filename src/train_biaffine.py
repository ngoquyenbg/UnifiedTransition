import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from supar.structs.fn import mst
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import config as C
from tdp_system import load_split
from train_tdp import batches, score

from paths import OUT
CKPT_DIR = OUT / 'checkpoints'
LOG_DIR = OUT / 'logs_tdp'


def encode(sents, tokenizer, max_bpe=256):
    out = []
    for s in sents:
        ids, first = [tokenizer.cls_token_id], []
        for w in s['syll']:
            p = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(w)) or [tokenizer.unk_token_id]
            first.append(len(ids))
            ids += p
        ids.append(tokenizer.sep_token_id)
        assert len(ids) <= max_bpe, f'câu quá dài ({len(ids)} BPE)'
        out.append({**s, 'ids': ids, 'first': first})
    return out


class MLP(nn.Module):
    def __init__(self, d_in, d_out, dropout):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out); self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(F.leaky_relu(self.lin(x), 0.1))


class Biaffine(nn.Module):
    def __init__(self, rels, bert=C.BERT_MODEL, d_arc=500, d_rel=100, dropout=0.33):
        super().__init__()
        self.rels = rels; self.R = len(rels)
        self.bert = AutoModel.from_pretrained(bert)
        H = self.bert.config.hidden_size
        self.root = nn.Parameter(torch.zeros(H))
        self.drop = nn.Dropout(dropout)
        self.arc_d, self.arc_h = MLP(H, d_arc, dropout), MLP(H, d_arc, dropout)
        self.rel_d, self.rel_h = MLP(H, d_rel, dropout), MLP(H, d_rel, dropout)
        self.W_arc = nn.Parameter(torch.zeros(d_arc + 1, d_arc))
        self.W_rel = nn.Parameter(torch.zeros(self.R, d_rel + 1, d_rel + 1))
        self.pad_id = 1

    def forward(self, batch, device):
        L = max(len(s['ids']) for s in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        n = max(len(s['first']) for s in batch)
        first = torch.zeros((len(batch), n), dtype=torch.long)
        mask = torch.zeros((len(batch), n + 1), dtype=torch.bool)
        for b, s in enumerate(batch):
            ids[b, :len(s['ids'])] = torch.tensor(s['ids']); att[b, :len(s['ids'])] = 1
            first[b, :len(s['first'])] = torch.tensor(s['first']); mask[b, 1:len(s['first']) + 1] = True
        h = self.bert(ids.to(device), att.to(device)).last_hidden_state
        x = h.gather(1, first.to(device).unsqueeze(-1).expand(-1, -1, h.size(-1)))
        x = torch.cat([self.root.view(1, 1, -1).expand(x.size(0), 1, -1), x], 1)
        x = self.drop(x)
        ad, ah = self.arc_d(x), self.arc_h(x)
        rd, rh = self.rel_d(x), self.rel_h(x)
        one = lambda t: torch.cat([t, torch.ones_like(t[..., :1])], -1)
        s_arc = torch.einsum('bxi,ij,byj->bxy', one(ad), self.W_arc, ah)
        s_rel = torch.einsum('bxi,rij,byj->bxyr', one(rd), self.W_rel, one(rh))
        mask = mask.to(device)
        hmask = mask.clone(); hmask[:, 0] = True
        s_arc = s_arc.masked_fill(~hmask.unsqueeze(1), -1e9)
        eye = torch.eye(s_arc.size(1), dtype=torch.bool, device=device)
        s_arc = s_arc.masked_fill(eye.unsqueeze(0), -1e9)
        return s_arc, s_rel, mask

    def gold(self, batch, device, n1):
        heads = torch.zeros((len(batch), n1), dtype=torch.long)
        rels = torch.zeros((len(batch), n1), dtype=torch.long)
        for b, s in enumerate(batch):
            for i, (hd, r) in enumerate(zip(s['head'], s['rel'])):
                heads[b, i + 1] = hd + 1
                rels[b, i + 1] = self.rel2i[r]
        return heads.to(device), rels.to(device)

    def loss(self, batch, device):
        s_arc, s_rel, mask = self(batch, device)
        heads, rels = self.gold(batch, device, mask.size(1))
        arc = F.cross_entropy(s_arc[mask], heads[mask])
        s_rel = s_rel[mask].gather(1, heads[mask].view(-1, 1, 1).expand(-1, 1, self.R)).squeeze(1)
        return arc + F.cross_entropy(s_rel, rels[mask])

    @torch.no_grad()
    def decode(self, batch, device):
        s_arc, s_rel, mask = self(batch, device)
        pred = mst(s_arc.float(), mask)
        s_rel = s_rel.gather(2, pred.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, self.R)).squeeze(2)
        s_rel, pred = s_rel.float().cpu(), pred.cpu()
        root_i, w_i = self.rel2i['root'], self.rel2i.get('@w')
        out = []
        for b, s in enumerate(batch):
            n = len(s['first'])
            head, rel = [], []
            for i in range(1, n + 1):
                hd = pred[b, i].item()
                sc = s_rel[b, i].clone()
                if hd == 0:
                    r = root_i
                else:
                    sc[root_i] = -1e9
                    j, h0 = i - 1, hd - 1
                    if w_i is not None and not (h0 == j - 1 or (j >= 1 and rel[j - 1] == '@w' and head[j - 1] == h0)):
                        sc[w_i] = -1e9
                    r = sc.argmax().item()
                head.append(hd - 1); rel.append(self.rels[r])
            out.append(SimpleNamespace(head=head, rel=rel, ents=set()))
        return out


def evaluate(model, data, device, bs=64):
    model.eval()
    states = []
    for batch in batches(data, bs, False, None):
        states += model.decode(batch, device)
    return score(data, states), states


def dump(path, data, states):
    with open(path, 'w', encoding='utf-8') as f:
        for s, st in zip(data, states):
            gold = sorted([[' '.join(s['syll'][a:b + 1]), a, b, t] for a, b, t in set(s['ents'])], key=lambda x: (x[1], x[2], x[3]))
            f.write(json.dumps({'words': s['syll'], 'pred': [], 'gold': gold,
                                'head': st.head, 'rel': st.rel}, ensure_ascii=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=40)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=C.LR_BERT)
    ap.add_argument('--lr_head', type=float, default=C.LR_HEAD)
    ap.add_argument('--weight_decay', type=float, default=C.WEIGHT_DECAY)
    ap.add_argument('--dropout', type=float, default=0.33)
    ap.add_argument('--train_limit', type=int, default=0)
    ap.add_argument('--train_frac', type=float, default=1.0)
    ap.add_argument('--dump_dir', default=None)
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
    data = {sp: encode(load_split(sp), tok) for sp in ('train', 'dev', 'test')}
    if args.train_limit:
        data['train'] = data['train'][:args.train_limit]
        data['dev'] = data['dev'][:max(args.train_limit // 4, 50)]
    rels = sorted({r for s in data['train'] for r in s['rel']})
    if args.train_frac < 1.0:
        k = max(1, int(round(len(data['train']) * args.train_frac)))
        data['train'] = random.Random(args.seed).sample(data['train'], k)
        log.info(f'train_frac={args.train_frac}: giữ {k} câu train')
    log.info(f'train {len(data["train"])} / dev {len(data["dev"])} / test {len(data["test"])} câu; {len(rels)} nhãn cung')

    model = Biaffine(rels, dropout=args.dropout).to(device)
    model.rel2i = {r: i for i, r in enumerate(rels)}
    model.pad_id = tok.pad_token_id
    bert_p = list(model.bert.parameters())
    head_p = [p for n, p in model.named_parameters() if not n.startswith('bert.')]
    opt = torch.optim.AdamW([{'params': bert_p, 'lr': args.lr}, {'params': head_p, 'lr': args.lr_head}],
                            weight_decay=args.weight_decay)
    n_batches = (len(data['train']) + args.batch - 1) // args.batch
    sched = get_linear_schedule_with_warmup(opt, n_batches * args.epochs // 10, n_batches * args.epochs)

    best, bad = -1.0, 0
    ckpt = CKPT_DIR / f'{args.tag}_best.pt'
    log.info(f'{"Ep":>3} {"loss":>7} {"time":>5} | UAS    LAS    seg    wUAS   wLAS')
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for batch in batches(data['train'], args.batch, True, rng):
            loss = model.loss(batch, device)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        m, _ = evaluate(model, data['dev'], device)
        mark = ''
        if m['las'] > best:
            best, bad, mark = m['las'], 0, ' ***'
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        log.info(f'{ep:>3} {tot / n_batches:>7.4f} {time.time() - t0:>5.0f} | '
                 f'{m["uas"]:.4f} {m["las"]:.4f} {m["seg_f1"]:.4f} {m["w_uas"]:.4f} {m["w_las"]:.4f}{mark}')
        if bad >= args.patience:
            log.info(f'dừng sớm ở epoch {ep}')
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    res = {'tag': args.tag, 'args': vars(args), 'best_dev_las': best}
    for sp in ('dev', 'test'):
        m, states = evaluate(model, data[sp], device)
        res[sp] = {k: v for k, v in m.items() if not k.startswith('ner_')}
        log.info(f'[{args.tag}] {sp.upper()}  UAS={m["uas"]:.4f} LAS={m["las"]:.4f} seg={m["seg_f1"]:.4f} '
                 f'wUAS={m["w_uas"]:.4f} wLAS={m["w_las"]:.4f}')
        if args.dump_dir:
            dump(Path(args.dump_dir) / f'{args.tag}_{sp}_preds.jsonl', data[sp], states)
    json.dump(res, open(CKPT_DIR / f'{args.tag}_results.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
