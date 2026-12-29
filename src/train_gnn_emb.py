import argparse
import csv
import re
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings('ignore')


class RGCNLayer(nn.Module):

    def __init__(self, in_dim, out_dim, num_rels, dropout=0.1):
        super().__init__()
        self.W_rel  = nn.Parameter(torch.empty(num_rels, in_dim, out_dim))
        self.W_self = nn.Linear(in_dim, out_dim, bias=True)
        self.drop   = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W_rel)

    def forward(self, x, edge_index, edge_type):
        N   = x.size(0)
        out = self.W_self(x)
        agg = torch.zeros(N, self.W_rel.size(2), device=x.device, dtype=x.dtype)

        src, dst = edge_index[0], edge_index[1]

        for r in range(self.W_rel.size(0)):
            mask  = (edge_type == r)
            if mask.sum() == 0:
                continue
            src_r = src[mask]
            dst_r = dst[mask]
            msg_r = x[src_r] @ self.W_rel[r]
            agg.scatter_add_(0, dst_r.unsqueeze(1).expand_as(msg_r), msg_r)

        deg = torch.zeros(N, device=x.device, dtype=x.dtype)
        deg.scatter_add_(0, dst, torch.ones(dst.size(0), device=x.device, dtype=x.dtype))
        out = out + agg / deg.clamp(min=1).unsqueeze(1)

        return self.drop(F.relu(out))


class RGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_rels, dropout=0.1):
        super().__init__()
        self.proj   = nn.Linear(in_dim, hidden_dim, bias=False)
        self.layer1 = RGCNLayer(hidden_dim, hidden_dim, num_rels, dropout)
        self.layer2 = RGCNLayer(hidden_dim, out_dim,    num_rels, dropout)

    def forward(self, x, edge_index, edge_type):
        x = F.relu(self.proj(x))
        x = self.layer1(x, edge_index, edge_type)
        x = self.layer2(x, edge_index, edge_type)
        return x


class RGATLayer(nn.Module):

    def __init__(self, in_dim, out_dim, num_rels, nhead=4, dropout=0.1):
        super().__init__()
        assert out_dim % nhead == 0, 'out_dim must be divisible by nhead'
        self.nhead   = nhead
        self.d_head  = out_dim // nhead
        self.num_rels = num_rels

        self.W_rel  = nn.Parameter(torch.empty(num_rels, in_dim, out_dim))
        self.a_src  = nn.Parameter(torch.empty(num_rels, nhead, self.d_head))
        self.a_dst  = nn.Parameter(torch.empty(num_rels, nhead, self.d_head))
        self.W_self = nn.Linear(in_dim, out_dim, bias=True)
        self.leaky  = nn.LeakyReLU(0.2)
        self.drop   = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.W_rel)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x, edge_index, edge_type):
        N = x.size(0)
        out = self.W_self(x)
        agg = torch.zeros(N, self.nhead, self.d_head, device=x.device)

        src, dst = edge_index[0], edge_index[1]

        for r in range(self.num_rels):
            mask = (edge_type == r)
            if mask.sum() == 0:
                continue
            src_r, dst_r = src[mask], dst[mask]

            h_src = (x[src_r] @ self.W_rel[r]).view(-1, self.nhead, self.d_head)
            h_dst = (x[dst_r] @ self.W_rel[r]).view(-1, self.nhead, self.d_head)

            e = self.leaky(
                (h_src * self.a_src[r]).sum(-1) + (h_dst * self.a_dst[r]).sum(-1)
            )

            e_max = torch.full((N, self.nhead), float('-inf'), device=x.device)
            e_max.scatter_reduce_(0, dst_r.unsqueeze(1).expand(-1, self.nhead),
                                   e, reduce='amax', include_self=True)
            e_max = e_max.clamp(min=-30.0)
            e_exp = torch.exp(e - e_max[dst_r])
            denom = torch.zeros(N, self.nhead, device=x.device)
            denom.scatter_add_(0, dst_r.unsqueeze(1).expand(-1, self.nhead), e_exp)
            denom = denom.clamp(min=1e-9)
            alpha = self.attn_drop(e_exp / denom[dst_r])

            weighted = h_src * alpha.unsqueeze(-1)
            agg.scatter_add_(0, dst_r.view(-1, 1, 1).expand_as(weighted), weighted)

        out = out + agg.reshape(N, -1)
        return self.drop(F.relu(out))


class RGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_rels, nhead=4, dropout=0.1):
        super().__init__()
        self.proj   = nn.Linear(in_dim, hidden_dim, bias=False)
        self.layer1 = RGATLayer(hidden_dim, hidden_dim, num_rels, nhead, dropout)
        self.layer2 = RGATLayer(hidden_dim, out_dim,    num_rels, nhead, dropout)

    def forward(self, x, edge_index, edge_type):
        import os
        debug = os.environ.get('GNN_MEM_DEBUG')
        x = F.relu(self.proj(x))
        if debug:
            torch.cuda.synchronize()
            print(f'    [mem] after proj: {torch.cuda.memory_allocated()/1e9:.2f} GB', flush=True)
        x = self.layer1(x, edge_index, edge_type)
        if debug:
            torch.cuda.synchronize()
            print(f'    [mem] after layer1: {torch.cuda.memory_allocated()/1e9:.2f} GB', flush=True)
        x = self.layer2(x, edge_index, edge_type)
        if debug:
            torch.cuda.synchronize()
            print(f'    [mem] after layer2: {torch.cuda.memory_allocated()/1e9:.2f} GB', flush=True)
        return x


class DistMult(nn.Module):
    def __init__(self, num_rels, dim):
        super().__init__()
        self.W = nn.Embedding(num_rels, dim)
        nn.init.xavier_uniform_(self.W.weight.unsqueeze(0))

    def forward(self, h, r, t):
        return (h * self.W(r) * t).sum(dim=-1)


VALID_RELATIONS = {
    'treated_by_drug', 'is_a', 'has_finding', 'part_of',
    'associated_with', 'caused_by', 'affects', 'alleviates',
    'diagnosed_by', 'treated_by_procedure',
}


BASE_UNIFIEDKG_DIR = Path('kg/graph')

MRREL_FILTERED_PATH = Path('kg/mrrel_filtered.jsonl')
RAW_MRREL_PATH = Path('kg/MRREL.RRF')

RELA_TO_BASE_REL = {
    'isa': 'is_a', 'inverse_isa': 'is_a',
    'part_of': 'part_of', 'has_part': 'part_of',
    'associated_with': 'associated_with',
    'cause_of': 'caused_by', 'due_to': 'caused_by',
    'may_diagnose': 'diagnosed_by', 'may_be_diagnosed_by': 'diagnosed_by',
    'has_contraindicated_drug': 'contraindicated_for',
    'contraindicated_with_disease': 'contraindicated_for',
    'disease_has_finding': 'has_finding',
}
TREATS_RELA = {'may_treat', 'may_be_treated_by'}
DRUG_STY = {
    'Pharmacologic Substance', 'Clinical Drug', 'Antibiotic', 'Organic Chemical',
    'Inorganic Chemical', 'Biologically Active Substance', 'Hormone', 'Vitamin',
    'Enzyme', 'Immunologic Factor', 'Chemical Viewed Functionally',
    'Chemical Viewed Structurally', 'Hazardous or Poisonous Substance',
    'Indicator, Reagent, or Diagnostic Aid',
}
PROC_STY = {
    'Therapeutic or Preventive Procedure', 'Diagnostic Procedure',
    'Laboratory Procedure', 'Health Care Activity', 'Medical Device',
}


def _classify_treats(treating_sty_list):
    stys = set(treating_sty_list or [])
    if stys & PROC_STY:
        return 'treated_by_procedure'
    return 'treated_by_drug'


def load_graph(graph_dir, index_path, base_graph_dir=BASE_UNIFIEDKG_DIR, node_feat='phobert',
                prune_umls_frac=0.0, prune_seed=42, rel_vocab_top=0, drop_isolated=False):
    graph_dir = Path(graph_dir)
    base_graph_dir = Path(base_graph_dir)
    is_unified = (graph_dir / 'nodes.jsonl').exists()
    is_expanded = is_unified and graph_dir.resolve() != base_graph_dir.resolve()

    data = np.load(index_path, allow_pickle=True)
    node_ids_arr = data['node_ids']
    if node_feat == 'cui2vec':
        node_vecs = data['cui2vec_mat'].astype(np.float32)
        nonzero = (node_vecs.sum(axis=1) != 0).sum()
        print(f'Nodes with PhoBERT features: {len(node_ids_arr):,} '
              f'(using CUI2Vec input instead -- {nonzero:,}/{len(node_ids_arr):,} have a nonzero vector)')
    elif node_feat == 'concat':
        node_vecs = np.concatenate(
            [data['node_vecs'].astype(np.float32), data['cui2vec_mat'].astype(np.float32)], axis=1)
        print(f'Nodes with PhoBERT features: {len(node_ids_arr):,} (PhoBERT+CUI2Vec concat, dim={node_vecs.shape[1]})')
    else:
        node_vecs = data['node_vecs'].astype(np.float32)
        print(f'Nodes with PhoBERT features: {len(node_ids_arr):,}')

    node2idx = {nid: i for i, nid in enumerate(node_ids_arr)}

    src_list, dst_list, rel_list = [], [], []

    if is_unified and not is_expanded:
        import json
        import random

        base_rel_names = set()
        with open(graph_dir / 'edges.jsonl', encoding='utf-8') as f:
            for line in f:
                r = json.loads(line).get('relation', '').strip()
                if r:
                    base_rel_names.add(r)
        rel2idx = {r: i for i, r in enumerate(sorted(base_rel_names))}

        rng = random.Random(prune_seed)
        n_total = n_kept = n_pruned = 0
        with open(graph_dir / 'edges.jsonl', encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                s = d.get('subject_id', '').strip()
                t = d.get('object_id', '').strip()
                r = d.get('relation', '').strip()
                n_total += 1
                if s not in node2idx or t not in node2idx:
                    continue
                if r not in rel2idx:
                    if '__other__' not in rel2idx:
                        continue
                    r = '__other__'
                if prune_umls_frac > 0 and d.get('source') == 'umls_expansion' \
                        and rng.random() < prune_umls_frac:
                    n_pruned += 1
                    continue
                n_kept += 1
                r_idx = rel2idx[r]
                src_list.append(node2idx[s]); dst_list.append(node2idx[t]); rel_list.append(r_idx)
                src_list.append(node2idx[t]); dst_list.append(node2idx[s]); rel_list.append(r_idx)
        prune_msg = f', {n_pruned:,} umls_expansion edges pruned ({prune_umls_frac:.0%})' if prune_umls_frac > 0 else ''
        print(f'  edges: {n_total:,} total -> {n_kept:,} kept, {len(rel2idx)} relation types{prune_msg}')

    elif is_unified and is_expanded:
        import json

        if rel_vocab_top and rel_vocab_top > 0:
            import collections as _c
            cnt = _c.Counter()
            with open(graph_dir / 'edges.jsonl', encoding='utf-8') as f:
                for line in f:
                    r = json.loads(line).get('relation', '').strip()
                    if r:
                        cnt[r] += 1
            top = [r for r, _ in cnt.most_common(rel_vocab_top)]
            rel2idx = {r: i for i, r in enumerate(sorted(top))}
            rel2idx['__other__'] = len(rel2idx)
            kept = sum(cnt[r] for r in top)
            print(f'  relation vocab: {len(rel2idx)} (top {rel_vocab_top} + gộp phần '
                  f'còn lại); phủ {100*kept/max(sum(cnt.values()),1):.1f}% cạnh '
                  f'trực tiếp, 100% qua nhóm gộp')
        else:
            base_rel_names = set()
            with open(base_graph_dir / 'edges.jsonl', encoding='utf-8') as f:
                for line in f:
                    r = json.loads(line).get('relation', '').strip()
                    if r:
                        base_rel_names.add(r)
            rel2idx = {r: i for i, r in enumerate(sorted(base_rel_names))}
            print(f'  relation vocab: {len(rel2idx)} (unchanged -- matching UMLS '
                  f'edges absorbed into these, not added as new types)')

        cui2sty = {}
        with open(graph_dir / 'nodes.jsonl', encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                cui = d.get('cui')
                if cui:
                    cui2sty[cui] = d.get('semantic_types') or []

        base_cuis = set()
        with open(base_graph_dir / 'nodes.jsonl', encoding='utf-8') as f:
            for line in f:
                n = json.loads(line)
                if n.get('cui'):
                    base_cuis.add(n['cui'])

        def _add_edge(cui1, cui2, base_rel):
            s, t = f'cui:{cui1}', f'cui:{cui2}'
            if s not in node2idx or t not in node2idx:
                return False
            if (s, t) in existing_pairs or (t, s) in existing_pairs:
                return False
            if base_rel not in rel2idx:
                if '__other__' not in rel2idx:
                    return False
                base_rel = '__other__'
            r_idx = rel2idx[base_rel]
            src_list.extend([node2idx[s], node2idx[t]]); dst_list.extend([node2idx[t], node2idx[s]])
            rel_list.extend([r_idx, r_idx])
            return True

        def _classify_row(cui1, rela, cui2):
            if rela in TREATS_RELA:
                treating_cui = cui1 if rela == 'may_treat' else cui2
                return _classify_treats(cui2sty.get(treating_cui))
            return RELA_TO_BASE_REL.get(rela)

        edge_src = graph_dir if rel_vocab_top else base_graph_dir
        n_base_edges = 0
        existing_pairs = set()
        with open(edge_src / 'edges.jsonl', encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                s = d.get('subject_id', '').strip()
                t = d.get('object_id', '').strip()
                r = d.get('relation', '').strip()
                if s and t:
                    existing_pairs.add((s, t))
                if s not in node2idx or t not in node2idx:
                    continue
                if r not in rel2idx:
                    if '__other__' not in rel2idx:
                        continue
                    r = '__other__'
                r_idx = rel2idx[r]
                src_list.extend([node2idx[s], node2idx[t]]); dst_list.extend([node2idx[t], node2idx[s]])
                rel_list.extend([r_idx, r_idx])
                n_base_edges += 1

        n_orig_edges = 0
        if MRREL_FILTERED_PATH.exists():
            seen = set()
            with open(MRREL_FILTERED_PATH, encoding='utf-8') as f:
                for line in f:
                    r = json.loads(line)
                    c1, c2, rela = r['cui1'], r['cui2'], r['rela']
                    if c1 == c2 or r.get('suppress') != 'N' or not rela:
                        continue
                    base_rel = _classify_row(c1, rela, c2)
                    if base_rel is None:
                        continue
                    key = (c1, rela, c2)
                    if key in seen:
                        continue
                    seen.add(key)
                    if _add_edge(c1, c2, base_rel):
                        n_orig_edges += 1
        else:
            print(f'  WARNING: {MRREL_FILTERED_PATH} not found, skipping orig-touching UMLS edges')

        new_cuis = {nid[4:] for nid in node2idx
                    if nid.startswith('cui:') and nid[4:] not in base_cuis}
        n_newnew_edges = 0
        if RAW_MRREL_PATH.exists():
            seen2 = set()
            with open(RAW_MRREL_PATH, encoding='utf-8') as f:
                for line in f:
                    parts = line.rstrip('\n').split('|')
                    c1, c2, rela, suppress = parts[0], parts[4], parts[7], parts[14]
                    if c1 == c2 or suppress != 'N' or not rela:
                        continue
                    if c1 not in new_cuis or c2 not in new_cuis:
                        continue
                    base_rel = _classify_row(c1, rela, c2)
                    if base_rel is None:
                        continue
                    key = (c1, rela, c2)
                    if key in seen2:
                        continue
                    seen2.add(key)
                    if _add_edge(c1, c2, base_rel):
                        n_newnew_edges += 1
        else:
            print(f'  WARNING: {RAW_MRREL_PATH} not found, skipping new<->new UMLS edges')

        print(f'  edges: {n_base_edges:,} base + {n_orig_edges:,} UMLS(orig-touching, absorbed) + '
              f'{n_newnew_edges:,} UMLS(new<->new, absorbed) = '
              f'{n_base_edges + n_orig_edges + n_newnew_edges:,} directed triples kept')

    else:
        rel2idx = {r: i for i, r in enumerate(sorted(VALID_RELATIONS))}
        with open(graph_dir / 'edges.csv', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                s = row.get('source','').strip()
                t = row.get('target','').strip()
                r = row.get('relation','').strip()
                if s not in node2idx or t not in node2idx or r not in rel2idx:
                    continue
                src_list.append(node2idx[s]); dst_list.append(node2idx[t]); rel_list.append(rel2idx[r])
                src_list.append(node2idx[t]); dst_list.append(node2idx[s]); rel_list.append(rel2idx[r])

    print(f'Edges (with reverse): {len(src_list):,}  Relations: {len(rel2idx)}')

    term2node = {}
    _deg = {}
    for _i in src_list:
        _deg[_i] = _deg.get(_i, 0) + 1
    _cand = {}
    if is_unified:
        with open(graph_dir / 'nodes.jsonl', encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                nid = d.get('id', '').strip()
                if nid not in node2idx:
                    continue
                idx = node2idx[nid]
                for t in (d.get('vi_terms') or []):
                    t = t.strip().lower()
                    if not t:
                        continue
                    prev = _cand.get(t)
                    if prev is None or _deg.get(idx, 0) > _deg.get(prev, 0):
                        _cand[t] = idx
        term2node.update(_cand)
    else:
        with open(graph_dir / 'nodes.csv', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                nid = row['id'].strip()
                if nid not in node2idx:
                    continue
                idx = node2idx[nid]
                for t in row.get('aliases_vi', '').split('|'):
                    t = t.strip().lower()
                    if t and t not in term2node:
                        term2node[t] = idx

    print(f'term2node: {len(term2node):,} Vietnamese terms')

    return (node_vecs, node2idx,
            src_list, dst_list, rel_list, rel2idx,
            term2node)


def train(node_vecs, edge_index, edge_type, n_nodes, n_rels, out_dim,
          hidden_dim=256, epochs=100, batch_size=2048, lr=1e-3, device='cpu',
          arch='rgat', nhead=4, train_node_feat=False, node_feat_lr=None,
          steps_per_epoch=1, neg_k=1, loss_type='distmult', tau=0.07):

    def _mem(tag):
        if device != 'cpu' and str(device) != 'cpu':
            torch.cuda.synchronize()
            print(f'  [mem] {tag}: {torch.cuda.memory_allocated(device)/1e9:.2f} GB allocated, '
                  f'{torch.cuda.max_memory_allocated(device)/1e9:.2f} GB peak', flush=True)

    ei = torch.tensor(edge_index, dtype=torch.long).to(device)
    et = torch.tensor(edge_type,  dtype=torch.long).to(device)

    if train_node_feat:
        x = nn.Parameter(torch.tensor(node_vecs, dtype=torch.float32).to(device))
    else:
        x = torch.tensor(node_vecs, dtype=torch.float32).to(device)
    _mem('after loading x/ei/et')

    if arch == 'rgat':
        model = RGAT(node_vecs.shape[1], hidden_dim, out_dim, n_rels, nhead=nhead).to(device)
    else:
        model = RGCN(node_vecs.shape[1], hidden_dim, out_dim, n_rels).to(device)
    decoder = DistMult(n_rels, out_dim).to(device)
    params  = list(model.parameters()) + list(decoder.parameters())
    if train_node_feat:
        opt = torch.optim.Adam([
            {'params': params, 'lr': lr},
            {'params': [x], 'lr': node_feat_lr or lr * 0.1},
        ])
    else:
        opt = torch.optim.Adam(params, lr=lr)
    _mem('after model+decoder init')

    n_edges = ei.size(1)
    print(f'Training {arch.upper()}: {n_nodes} nodes  {n_edges} edges  '
          f'hidden={hidden_dim}  out={out_dim}  epochs={epochs}')

    sample_size = min(batch_size * 8, n_edges)

    use_amp = device != 'cpu' and str(device) != 'cpu'
    def _loss(h):
        idx = torch.randperm(n_edges, device=device)[:sample_size]
        s_b, d_b, r_b = ei[0, idx], ei[1, idx], et[idx]
        if loss_type == 'edgence':
            q = F.normalize(h[s_b], dim=-1)
            k = F.normalize(h[d_b], dim=-1)
            return F.cross_entropy(q @ k.t() / tau,
                                   torch.arange(len(idx), device=device))
        if loss_type == 'infonce':
            q = F.normalize(h[s_b] * decoder.W(r_b), dim=-1)
            k = F.normalize(h[d_b], dim=-1)
            return F.cross_entropy(q @ k.t() / tau,
                                   torch.arange(len(idx), device=device))
        K = max(1, neg_k)
        pos = decoder(h[s_b], r_b, h[d_b])
        nt = torch.randint(0, n_nodes, (len(idx) * K,), device=device)
        neg = decoder(h[s_b].repeat(K, 1), r_b.repeat(K), h[nt])
        return F.softplus(-pos).mean() + F.softplus(neg).mean()

    for epoch in range(1, epochs + 1):
        model.train(); decoder.train()
        for _ in range(max(1, steps_per_epoch)):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                h = model(x, ei, et)
                loss = _loss(h)
            opt.zero_grad(); loss.backward(); opt.step()

        if epoch % 20 == 0 or epoch == epochs:
            print(f'  epoch {epoch:4d}  loss={loss.item():.4f}')

    model.eval()
    with torch.no_grad():
        h_final = model(x, ei, et).cpu().numpy()

    return h_final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph',   required=True)
    parser.add_argument('--index',   required=True)
    parser.add_argument('--arch',    choices=['rgcn', 'rgat'], default='rgat')
    parser.add_argument('--nhead',   type=int, default=4)
    parser.add_argument('--dim',     type=int, default=128)
    parser.add_argument('--hidden',  type=int, default=256)
    parser.add_argument('--epochs',  type=int, default=100)
    parser.add_argument('--steps_per_epoch', type=int, default=1)
    parser.add_argument('--restrict_hops', type=int, default=0)
    parser.add_argument('--restrict_datasets', default='vimq,vimedner,vietmedner')
    parser.add_argument('--rel_vocab_top', type=int, default=0)
    parser.add_argument('--drop_isolated', action='store_true')
    parser.add_argument('--feat_norm', default='none',
                        choices=['none', 'center', 'whiten'])
    parser.add_argument('--loss', default='distmult', choices=['distmult','infonce','edgence'])
    parser.add_argument('--tau', type=float, default=0.07)
    parser.add_argument('--neg_k', type=int, default=1)
    parser.add_argument('--batch',   type=int, default=4096)
    parser.add_argument('--lr',      type=float, default=1e-3)
    parser.add_argument('--gpu',     type=int, default=1)
    parser.add_argument('--out',     default=None)
    parser.add_argument('--base_graph', default=str(BASE_UNIFIEDKG_DIR))
    parser.add_argument('--node_feat', choices=['phobert', 'cui2vec', 'concat'], default='phobert')
    parser.add_argument('--train_node_feat', action='store_true')
    parser.add_argument('--node_feat_lr', type=float, default=None)
    parser.add_argument('--prune_umls_frac', type=float, default=0.0)
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    (node_vecs, node2idx,
     src_list, dst_list, rel_list, rel2idx,
     term2node) = load_graph(args.graph, args.index, base_graph_dir=Path(args.base_graph),
                              node_feat=args.node_feat, prune_umls_frac=args.prune_umls_frac,
                              rel_vocab_top=args.rel_vocab_top)

    if args.feat_norm != 'none':
        import numpy as _np
        X = _np.asarray(node_vecs, dtype=_np.float32)
        mu = X.mean(0)
        X = X - mu
        if args.feat_norm == 'whiten':
            r = _np.random.default_rng(0)
            sub = X[r.choice(len(X), min(20000, len(X)), replace=False)]
            _, S_, Vt = _np.linalg.svd(sub, full_matrices=False)
            X = X @ (Vt.T / _np.maximum(S_ / _np.sqrt(len(sub)), 1e-6))
        node_vecs = X
        print(f'  feat_norm={args.feat_norm}: đặc trưng node {X.shape}')

    if args.restrict_hops > 0:
        import collections, unicodedata
        import config as _C
        from data import load_v3 as _lv
        def _nrm(t): return unicodedata.normalize('NFC', t.lower().replace('_', ' ')).strip()
        seen = set()
        for ds in args.restrict_datasets.split(','):
            for sp in ('train', 'dev', 'test'):
                for r in _lv(_C.DATASETS[ds.strip()][sp]):
                    w = r['words']
                    for i in range(len(w)):
                        for L in range(1, min(7, len(w) - i + 1)):
                            seen.add(_nrm(' '.join(w[i:i + L])))
        keep = {term2node[t] for t in term2node if _nrm(t) in seen}
        adj = collections.defaultdict(set)
        for a, b in zip(src_list, dst_list):
            adj[a].add(b); adj[b].add(a)
        for _ in range(args.restrict_hops):
            keep = keep | {n for k in keep for n in adj[k]}
        m = [i for i, (a, b) in enumerate(zip(src_list, dst_list)) if a in keep and b in keep]
        print(f'  restrict_hops={args.restrict_hops}: giữ {len(keep):,}/{len(node2idx):,} node, '
              f'{len(m):,}/{len(src_list):,} cạnh')
        src_list = [src_list[i] for i in m]
        dst_list = [dst_list[i] for i in m]
        rel_list = [rel_list[i] for i in m]

    n_nodes = len(node2idx)
    n_rels  = len(rel2idx)
    edge_index = [src_list, dst_list]
    edge_type  = rel_list

    h_final = train(
        node_vecs, edge_index, edge_type, n_nodes, n_rels,
        out_dim=args.dim, hidden_dim=args.hidden,
        epochs=args.epochs, batch_size=args.batch,
        lr=args.lr, device=device, arch=args.arch, nhead=args.nhead,
        train_node_feat=args.train_node_feat, node_feat_lr=args.node_feat_lr,
        steps_per_epoch=args.steps_per_epoch, neg_k=args.neg_k,
    )
    print(f'Final embeddings: {h_final.shape}')

    if args.drop_isolated:
        import numpy as _np
        _deg = _np.bincount(_np.concatenate([_np.asarray(src_list), _np.asarray(dst_list)]),
                            minlength=len(node2idx))
        _keep = set(_np.where(_deg > 0)[0].tolist())
        _before = len(term2node)
        term2node = {t: n for t, n in term2node.items() if n in _keep}
        print(f'  drop_isolated: bỏ {int((_deg == 0).sum()):,}/{len(node2idx):,} node cô lập; '
              f'thuật ngữ {_before:,} -> {len(term2node):,}')

    terms  = list(term2node.keys())
    idxs   = [term2node[t] for t in terms]
    matrix = h_final[idxs].astype(np.float32)

    out_path = args.out or str(Path(args.graph) / f'kg_{args.arch}_d{args.dim}.npz')
    node_ids_list = list(node2idx.keys())
    np.savez_compressed(
        out_path,
        terms=np.array(terms),
        matrix=matrix,
        node_emb=h_final.astype(np.float32),
        node_ids=np.array(node_ids_list),
    )
    print(f'Saved → {out_path}  (terms={len(terms)}, dim={args.dim})')

    for t in ['sốt xuất huyết', 'paracetamol', 'viêm phổi', 'insulin']:
        if t in term2node:
            v = h_final[term2node[t]]
            print(f'  {t!r}: {v[:4]}...')


if __name__ == '__main__':
    main()
