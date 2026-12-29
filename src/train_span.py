import patch_env
import argparse
import json
import logging
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

import config as C
from data import (load_v3, load_umls_vi, attach_umls_features,
                  load_graph_gazetteer, attach_graph_features,
                  load_kg_embeddings, attach_kg_emb_features, load_nested,
                  build_cui2term, build_trigger_lexicon, attach_trigger_features,
                  attach_gaz_span_features,
                  NERDataset)
from train import compute_f1, extract_spans
from model_span import SpanNER

sys.stdout.reconfigure(line_buffering=True)

from paths import OUT
CKPT_DIR = OUT / 'checkpoints'
LOG_DIR  = OUT / 'logs_span'


def setup_logging(log_path):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger()


class SpanNERDataset(NERDataset):
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item['gold_spans'] = self.records[idx]['gold_spans']
        item['gaz_spans']  = self.records[idx].get('gaz_spans', [])
        rec = self.records[idx]
        if 'tdp_idx' in rec:
            item['tdp_idx'] = torch.tensor(rec['tdp_idx'], dtype=torch.long)
        if 'syn_struct' in rec:
            for key in ('syn_struct', 'syn_rel'):
                a = rec[key][:C.MAX_WORDS]
                t = torch.zeros((C.MAX_WORDS, a.shape[1]), dtype=torch.long)
                t[:a.shape[0]] = torch.from_numpy(a)
                item[key] = t
        return item


_NON_TENSOR_KEYS = ('gold_spans', 'gaz_spans')


def collate_fn_span(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k not in _NON_TENSOR_KEYS}
    for k in _NON_TENSOR_KEYS:
        out[k] = [b[k] for b in batch]
    return out


def _dump_test_preds(model, te_loader, test_recs, entity_types, device, args, path):
    idx2type = {i + 1: t for i, t in enumerate(entity_types)}
    model.eval()
    dump_rows = []
    ri = 0
    with torch.no_grad():
        for batch in te_loader:
            gold_spans_batch = batch['gold_spans']
            gaz_spans_batch = batch['gaz_spans']
            batch_t = {k: v.to(device) for k, v in batch.items() if k not in _NON_TENSOR_KEYS}
            if getattr(args, 'nested', False):
                pred_spans_batch = model.predict(batch_t, gaz_spans_batch=gaz_spans_batch,
                                                 decode='nested', thresh=args.nested_thresh)
            else:
                pred_spans_batch = model.predict(batch_t, gaz_spans_batch=gaz_spans_batch,
                                                 length_penalty=args.length_penalty)
            for b in range(len(pred_spans_batch)):
                words = test_recs[ri]['words']
                def _fmt(spans):
                    out = []
                    for (s, e, t) in spans:
                        lbl = idx2type.get(t, t) if isinstance(t, int) else t
                        out.append([' '.join(words[s:e + 1]), int(s), int(e), lbl])
                    return out
                dump_rows.append({'words': words, 'pred': _fmt(pred_spans_batch[b]),
                                  'gold': _fmt(gold_spans_batch[b])})
                ri += 1
    with open(path, 'w', encoding='utf-8') as f:
        for r in dump_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    logging.getLogger().info(f'Da luu du doan tung cau -> {path} ({len(dump_rows)} cau)')


def evaluate_nested(model, loader, device, thresh=0.5):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for batch in loader:
            gold_b = batch['gold_spans']
            bt = {k: v.to(device) for k, v in batch.items() if k not in _NON_TENSOR_KEYS}
            pred_b = model.predict(bt, gaz_spans_batch=batch['gaz_spans'],
                                   decode='nested', thresh=thresh)
            for pred, gold in zip(pred_b, gold_b):
                g = {(a, b, t) for (a, b, t) in gold}
                p = set(pred)
                tp += len(p & g); fp += len(p - g); fn += len(g - p)
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F


def evaluate(model, loader, device, entity_types, length_penalty=0.0,
            decode='greedy', seg_bonus=0.0):
    model.eval()
    all_preds, all_golds = [], []
    with torch.no_grad():
        for batch in loader:
            gold_spans_batch = batch['gold_spans']
            gaz_spans_batch  = batch['gaz_spans']
            batch_t = {k: v.to(device) for k, v in batch.items() if k not in _NON_TENSOR_KEYS}
            pred_spans_batch = model.predict(batch_t, gaz_spans_batch=gaz_spans_batch,
                                             length_penalty=length_penalty,
                                             decode=decode, seg_bonus=seg_bonus)
            word_lengths = batch_t['word_length'] if 'word_length' in batch_t else None
            for b in range(len(pred_spans_batch)):
                wlen = int(batch_t['attention_mask'][b].sum().item())
                wlen = int(batch_t['word_start'][b].sum().item())
                pred_bio = _spans_to_bio(pred_spans_batch[b], wlen)
                gold_bio = _spans_to_bio(gold_spans_batch[b], wlen)
                all_preds.append(pred_bio)
                all_golds.append(gold_bio)
    return compute_f1(all_preds, all_golds)


def _spans_to_bio(spans, wlen):
    bio = ['O'] * wlen
    for (s, e, t) in spans:
        if s >= wlen or e >= wlen or s > e:
            continue
        bio[s] = f'B-{t}'
        for k in range(s + 1, e + 1):
            bio[k] = f'I-{t}'
    return bio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bert',       default=C.BERT_MODEL)
    parser.add_argument('--encoder',    choices=['bert', 'lstm'], default='bert')
    parser.add_argument('--no_bert',    action='store_true')
    parser.add_argument('--datasets',   nargs='+', default=['vimq'])
    parser.add_argument('--target',     default=None)
    parser.add_argument('--extra_train', default=None)
    parser.add_argument('--no_umls',    action='store_true')
    parser.add_argument('--no_sim',     action='store_true')
    parser.add_argument('--sim_threshold', type=float, default=C.VI_SIM_THRESHOLD)
    parser.add_argument('--graph',      default=None)
    parser.add_argument('--kg_emb',     default=None)
    parser.add_argument('--kg_crossfit', type=int, default=0)
    parser.add_argument('--pre_ner_nodes',
                        default=None)
    parser.add_argument('--kg_pre_ner_only', action='store_true')
    parser.add_argument('--soft_kg_termvecs', default=None)
    parser.add_argument('--soft_kg_min_score', type=float, default=None)
    parser.add_argument('--span_kg_dir', default=None)
    parser.add_argument('--span_kg_emb', default=None)
    parser.add_argument('--distill_weight', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.33)
    parser.add_argument('--nested', action='store_true')
    parser.add_argument('--nested_thresh', type=float, default=0.5)
    parser.add_argument('--kg_match_pos', action='store_true')
    parser.add_argument('--pos_boundary', action='store_true')
    parser.add_argument('--no_kg_delta', action='store_true')
    parser.add_argument('--kg_text', default=None)
    parser.add_argument('--kg_maximal', action='store_true')
    parser.add_argument('--kg_gate', default='ctx_novelty',
                        choices=['none', 'ctx', 'ctx_novelty'])
    parser.add_argument('--freeze_kg_emb', action='store_true')
    parser.add_argument('--freeze_span_kg', action='store_true')
    parser.add_argument('--span_kg_noprior', action='store_true')
    parser.add_argument('--span_kg_dproj', type=int, default=64)
    parser.add_argument('--kg_rare_thresh', type=int, default=0)
    parser.add_argument('--train_frac', type=float, default=1.0)
    parser.add_argument('--kg_type_aux', type=float, default=0.0)
    parser.add_argument('--d_bert',      type=int, default=0)
    parser.add_argument('--d_kg',        type=int, default=32)
    parser.add_argument('--kg_aux_weight', type=float, default=0.0)
    parser.add_argument('--pos',        action='store_true')
    parser.add_argument('--d_pos',      type=int, default=16)
    parser.add_argument('--trigger',    action='store_true')
    parser.add_argument('--trigger_min_freq', type=int, default=5)
    parser.add_argument('--trigger_min_prob', type=float, default=0.5)
    parser.add_argument('--gaz_span',   action='store_true')
    parser.add_argument('--gaz_gate',   action='store_true')
    parser.add_argument('--length_penalty', type=float, default=0.0)
    parser.add_argument('--blend_self_kg', action='store_true')
    parser.add_argument('--decode', default='greedy', choices=['greedy', 'semicrf'])
    parser.add_argument('--seg_bonus', type=float, default=0.0)
    parser.add_argument('--max_span_len', type=int, default=12)
    parser.add_argument('--d_span',       type=int, default=256)
    parser.add_argument('--o_weight',     type=float, default=0.1)
    parser.add_argument('--tag',        default=None)
    parser.add_argument('--epochs',     type=int,   default=C.EPOCHS)
    parser.add_argument('--patience',   type=int,   default=C.PATIENCE)
    parser.add_argument('--lr',         type=float, default=C.LR_BERT)
    parser.add_argument('--uniform_lr', action='store_true')
    parser.add_argument('--no_warmup',  action='store_true')
    parser.add_argument('--weight_decay', type=float, default=C.WEIGHT_DECAY)
    parser.add_argument('--batch',      type=int,   default=C.BATCH_SIZE)
    parser.add_argument('--gpu',        type=int,   default=C.GPU_ID)
    parser.add_argument('--seed',       type=int,   default=C.SEED)
    parser.add_argument('--eval_ckpt', default=None)
    parser.add_argument('--eval_file', default=None)
    parser.add_argument('--test_dump', default=None)
    parser.add_argument('--dev_dump', default=None)
    parser.add_argument('--syn_dir', default=None)
    parser.add_argument('--syn_rel', action='store_true')
    parser.add_argument('--tdp_mode', default=None, choices=['aux', 'raw', 'static', 'ctx'])
    parser.add_argument('--tdp_weight', type=float, default=1.0)
    parser.add_argument('--neutral_spans', default=None)
    parser.add_argument('--eval_dump', default=None)
    args = parser.parse_args()

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    def _seed_worker(wid):
        s = args.seed + wid
        np.random.seed(s); random.seed(s)

    _gen = torch.Generator(); _gen.manual_seed(args.seed)

    target = args.target if args.target else args.datasets[0]
    entity_types = C.DATASET_LABELS[target]

    bert_short = args.bert.split('/')[-1]
    tag_parts  = [bert_short, target, 'span']
    if len(args.datasets) > 1:
        aux_names = [d for d in args.datasets if d != target]
        tag_parts.append('aux' + '+'.join(aux_names))
    if args.tag:
        tag_parts.append(args.tag)
    tag = '_'.join(tag_parts)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log = setup_logging(LOG_DIR / f'{tag}.log')
    log.info(f'[config] bert={args.bert}  no_bert={args.no_bert}  target={target}  '
             f'datasets={args.datasets}  labels={entity_types}  umls={not args.no_umls}  '
             f'graph={args.graph}  kg_emb={args.kg_emb}  freeze_kg_emb={args.freeze_kg_emb}  '
             f'max_span_len={args.max_span_len}  o_weight={args.o_weight}')

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    log.info(f'[config] device={device}')

    num_semtypes = 0
    num_cuis     = 0
    term2semtype = {}
    max_term_len = 1
    term2cui     = {}
    vi_sim_index = None

    if not args.no_umls:
        log.info('Loading UMLS Vietnamese synonyms...')
        term2semtype, max_term_len, term2cui, num_cuis, cui2idx = load_umls_vi()
        num_semtypes = C.NUM_SEM_TYPES
        log.info(f'  {len(term2semtype):,} terms  {num_cuis} CUIs  {num_semtypes} semtypes')

        if not args.no_sim:
            try:
                from vi_similarity import VISimilarityIndex
                log.info('Building FAISS VI similarity index...')
                vi_sim_index = VISimilarityIndex(str(C.VI_SYNONYM), threshold=args.sim_threshold)
                if cui2idx:
                    vi_sim_index.resolve_cui_idxs(cui2idx)
                log.info(f'  {len(vi_sim_index.terms):,} terms, threshold={vi_sim_index.threshold}')
            except Exception as e:
                log.warning(f'[vi_sim] {e} — disabling')
                vi_sim_index = None

    use_graph = args.graph is not None
    term2gtype, max_gterm_len = ({}, 1)
    if use_graph:
        log.info(f'Loading graph gazetteer from {args.graph}...')
        term2gtype, max_gterm_len = load_graph_gazetteer(args.graph)
        log.info(f'  {len(term2gtype):,} graph terms  max_len={max_gterm_len}')

    use_kg     = args.kg_emb is not None
    term2kgidx = {}
    kg_matrix  = None
    kg_dim     = 0
    max_kg_term_len = 1
    if use_kg:
        log.info(f'Loading KG embeddings from {args.kg_emb}...')
        term2kgidx, kg_matrix, kg_dim = load_kg_embeddings(args.kg_emb)
        max_kg_term_len = max((len(t.split()) for t in term2kgidx), default=1)
        log.info(f'  {len(term2kgidx):,} KG terms  dim={kg_dim}  max_len={max_kg_term_len}')

    log.info('Loading datasets...')
    train_recs = []
    target_splits = C.DATASETS[target]
    _load = (lambda p, **kw: load_nested(p)) if args.nested else load_v3
    tr = _load(target_splits['train'], use_pos=args.pos or args.pos_boundary)
    tr_full = tr
    if args.train_frac < 1.0:
        import random as _rnd
        _r = _rnd.Random(args.seed)
        k = max(1, int(round(len(tr) * args.train_frac)))
        tr = _r.sample(tr, k)
        log.info(f'train_frac={args.train_frac}: giữ {k}/{k/args.train_frac:.0f} câu')
    dev_recs  = _load(target_splits['dev'], use_pos=args.pos or args.pos_boundary)
    test_recs = (_load(args.eval_file, use_pos=args.pos or args.pos_boundary)
                if args.eval_ckpt and args.eval_file else
                _load(target_splits['test'], use_pos=args.pos or args.pos_boundary))
    train_recs.extend(tr)
    log.info(f'  {target} (target): {len(tr)} train / {len(dev_recs)} dev / {len(test_recs)} test')

    for ds in args.datasets:
        if ds == target:
            continue
        lmap = C.AUX_LABEL_MAP.get(target, {}).get(ds)
        if lmap is None:
            log.warning(f'  {ds}: no label mapping defined for target={target}, skipping')
            continue
        splits = C.DATASETS[ds]
        aux_tr = load_v3(splits['train'], label_map=lmap, use_pos=args.pos or args.pos_boundary)
        train_recs.extend(aux_tr)
        log.info(f'  {ds} (aux → {target}): {len(aux_tr)} train')

    if args.extra_train:
        extra_recs = []
        with open(args.extra_train, encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                extra_recs.append({
                    'words': d['words'], 'bio': d['bio'], 'transitions': d['transitions'],
                })
        train_recs.extend(extra_recs)
        log.info(f'  extra_train ({args.extra_train}): {len(extra_recs)} train')

    log.info(f'  total train: {len(train_recs)}  dev: {len(dev_recs)}  test: {len(test_recs)}')

    for recs in (train_recs, dev_recs, test_recs):
        for rec in recs:
            if 'gold_spans' not in rec:
                rec['gold_spans'] = extract_spans(rec['bio'])

    type2idx = {t: i + 1 for i, t in enumerate(entity_types)}
    if args.trigger:
        log.info('Mining begin-trigger lexicon from train+aux...')
        trigger_lexicon = build_trigger_lexicon(
            train_recs, min_freq=args.trigger_min_freq, min_prob=args.trigger_min_prob)
        log.info(f'  {len(trigger_lexicon):,} trigger words '
                 f'(min_freq={args.trigger_min_freq}, min_prob={args.trigger_min_prob})')
        attach_trigger_features(train_recs, trigger_lexicon, type2idx)
        attach_trigger_features(dev_recs,   trigger_lexicon, type2idx)
        attach_trigger_features(test_recs,  trigger_lexicon, type2idx)

    if not args.no_umls:
        log.info('Precomputing UMLS features...')
        attach_umls_features(train_recs, term2semtype, max_term_len, term2cui, vi_sim_index=None)
        attach_umls_features(dev_recs,   term2semtype, max_term_len, term2cui, vi_sim_index=vi_sim_index)
        attach_umls_features(test_recs,  term2semtype, max_term_len, term2cui, vi_sim_index=vi_sim_index)
        log.info('  done.')

    cui2term_graph = build_cui2term(args.graph) if use_graph and args.graph else {}
    kg_graph_dir   = str(Path(args.kg_emb).parent) if use_kg and args.kg_emb else None
    cui2term_kg    = (cui2term_graph if kg_graph_dir == args.graph
                      else build_cui2term(kg_graph_dir) if kg_graph_dir else {})

    if use_graph:
        log.info('Precomputing graph-gazetteer features...')
        attach_graph_features(train_recs, term2gtype, max_gterm_len)
        attach_graph_features(dev_recs,   term2gtype, max_gterm_len,
                              vi_sim_index=vi_sim_index, cui2term=cui2term_graph)
        attach_graph_features(test_recs,  term2gtype, max_gterm_len,
                              vi_sim_index=vi_sim_index, cui2term=cui2term_graph)
        log.info('  done.')

    if args.gaz_span:
        if not use_graph:
            log.warning('--gaz_span requires --graph; ignoring.')
        else:
            log.info('Precomputing span-level gazetteer bias features...')
            attach_gaz_span_features(train_recs, term2gtype, max_gterm_len, args.max_span_len)
            attach_gaz_span_features(dev_recs,   term2gtype, max_gterm_len, args.max_span_len)
            attach_gaz_span_features(test_recs,  term2gtype, max_gterm_len, args.max_span_len)
            log.info('  done.')

    if use_kg:
        log.info('Precomputing KG embedding features...')
        excl, tr_folds, dv_folds = None, None, None
        te_excl, te_folds = None, None
        if args.kg_pre_ner_only:
            assert not args.kg_crossfit, '--kg_pre_ner_only không dùng chung với --kg_crossfit'
            nrm = lambda s: ' '.join(str(s).replace('_', ' ').lower().split())
            occ = set()
            for sp in ('train', 'dev'):
                for l in open(C.DATASETS[args.target][sp], encoding='utf-8'):
                    for e in json.loads(l).get('entities', []):
                        occ.add(nrm(e.get('vi_term', '')))
            pre = set()
            for line in open(args.pre_ner_nodes, encoding='utf-8'):
                for t_ in json.loads(line).get('vi_terms') or []:
                    pre.add(nrm(t_))
            excl = {tid: -1 for t_, tid in term2kgidx.items() if nrm(t_) in occ and nrm(t_) not in pre}
            tr_folds, dv_folds = [-1] * len(train_recs), [-1] * len(dev_recs)
            te_excl, te_folds = excl, [-1] * len(test_recs)
            log.info(f'  kg_pre_ner_only: bỏ {len(excl):,} thuật ngữ lấy từ dữ liệu NER (train/dev/test)')
        if args.kg_crossfit:
            nrm = lambda s: ' '.join(str(s).replace('_', ' ').lower().split())
            raw = [json.loads(l) for sp in ('train', 'dev') for l in open(C.DATASETS[args.target][sp], encoding='utf-8')]
            assert len(raw) == len(train_recs) + len(dev_recs), \
                f'số câu thô {len(raw)} != số bản ghi {len(train_recs)}+{len(dev_recs)} -- không ghép được phần'
            rng_f = random.Random(2026)
            fold_all = [rng_f.randrange(args.kg_crossfit) for _ in raw]
            tr_folds, dv_folds = fold_all[:len(train_recs)], fold_all[len(train_recs):]
            occ = defaultdict(set)
            for r, f in zip(raw, fold_all):
                for e in r.get('entities', []):
                    occ[nrm(e.get('vi_term', ''))].add(f)
            pre = set()
            for line in open(args.pre_ner_nodes, encoding='utf-8'):
                for t_ in json.loads(line).get('vi_terms') or []:
                    pre.add(nrm(t_))
            excl = {tid: next(iter(occ[nrm(t_)])) for t_, tid in term2kgidx.items()
                    if nrm(t_) in occ and nrm(t_) not in pre and len(occ[nrm(t_)]) == 1}
            log.info(f'  kg_crossfit K={args.kg_crossfit}: {len(excl):,} thuật ngữ lấy từ dữ liệu chỉ thuộc 1 phần')
        attach_kg_emb_features(train_recs, term2kgidx, max_kg_term_len, excl=excl, folds=tr_folds)
        attach_kg_emb_features(dev_recs,   term2kgidx, max_kg_term_len,
                               vi_sim_index=vi_sim_index, cui2term=cui2term_kg, excl=excl, folds=dv_folds)
        attach_kg_emb_features(test_recs,  term2kgidx, max_kg_term_len,
                               vi_sim_index=vi_sim_index, cui2term=cui2term_kg, excl=te_excl, folds=te_folds)
        for nm, rr in (('train', train_recs), ('dev', dev_recs), ('test', test_recs)):
            tot = sum(len(r['words']) for r in rr)
            hit = sum(1 for r in rr for t_ in r['kg_term_id_feat'] if t_)
            log.info(f'  KG khớp chính xác {nm}: {hit / max(1, tot) * 100:.1f}% từ')
        log.info('  done.')

        if args.soft_kg_termvecs:
            log.info(f'Soft-match KG (dense retrieval) cho tu ID=0, dung {args.soft_kg_termvecs}...')
            from data import fill_kg_soft_match
            fill_kg_soft_match(train_recs, args.soft_kg_termvecs, gpu=args.gpu, excl=excl, folds=tr_folds, min_score=args.soft_kg_min_score)
            fill_kg_soft_match(dev_recs,   args.soft_kg_termvecs, gpu=args.gpu, excl=excl, folds=dv_folds, min_score=args.soft_kg_min_score)
            fill_kg_soft_match(test_recs,  args.soft_kg_termvecs, gpu=args.gpu, excl=te_excl, folds=te_folds, min_score=args.soft_kg_min_score)
            log.info('  done.')

        if args.kg_rare_thresh > 0:
            from collections import Counter
            train_cnt = Counter()
            for rec in train_recs:
                train_cnt.update(t for t in rec['kg_term_id_feat'] if t)
            n_zeroed, n_kept = 0, 0
            for rec in (train_recs, dev_recs, test_recs):
                for r in rec:
                    for j, tid in enumerate(r['kg_term_id_feat']):
                        if tid and train_cnt.get(tid, 0) > args.kg_rare_thresh:
                            r['kg_term_id_feat'][j] = 0
                            r['kg_pos_feat'][j] = 0
                            n_zeroed += 1
                        elif tid:
                            n_kept += 1
            log.info(f'  kg_rare_thresh={args.kg_rare_thresh}: giữ {n_kept:,} vị trí '
                     f'hiếm, xoá {n_zeroed:,} vị trí phổ biến '
                     f'({100*n_zeroed/max(n_zeroed+n_kept,1):.1f}%)')

    span_kg_matrix = None
    n_semtypes_kg = 126
    if args.kg_text:
        import json as _json
        from build_kg_text import attach_kg_text
        _snip = _json.loads(open(args.kg_text, encoding='utf-8').read())
        for _name, _recs in (('train', train_recs), ('dev', dev_recs),
                             ('test', test_recs)):
            _h = attach_kg_text(_recs, _snip)
            print(f'  kg_text {_name}: {_h}/{len(_recs)} câu có tri thức nối thêm')

    n_kg_types = 0
    if args.span_kg_dir:
        from data import load_span_kg_cache, attach_span_kg_features
        emb_path = args.span_kg_emb or args.kg_emb
        if emb_path is None:
            raise SystemExit('--span_kg_dir cần --span_kg_emb (hoặc --kg_emb)')
        _t2i, span_kg_matrix, _d = load_kg_embeddings(emb_path)
        log.info(f'Span-KG: ma trận {span_kg_matrix.shape}')
        for split, recs in (('train', train_recs), ('dev', dev_recs), ('test', test_recs)):
            path = Path(args.span_kg_dir) / f'span_kg_{target}_{split}.npz'
            cache = load_span_kg_cache(path)
            n_semtypes_kg = max(len(cache['semtype_vocab']), 1)
            n_kg_types = max(n_kg_types, n_semtypes_kg)
            attach_span_kg_features(recs, cache, args.max_span_len,
                                    maximal_only=args.kg_maximal)
            n_hit = sum(int((r['span_kg'][1] > 0).sum()) for r in recs)
            log.info(f'  {split}: {len(cache["form2idx"]):,} chuỗi, {n_hit:,} ô span có khớp')

    if args.syn_dir:
        from syntax_feats import attach_syntax
        assert args.nested and len(args.datasets) == 1, '--syn_dir chỉ hỗ trợ bộ lồng, một bộ dữ liệu'
        for split, recs in (('train', tr_full), ('dev', dev_recs), ('test', test_recs)):
            attach_syntax(recs, str(Path(args.syn_dir) / f'{split}.ud.conllu'), args.max_span_len)
        log.info(f'--syn_dir: gắn cú pháp mức span từ {args.syn_dir} (syn_rel={args.syn_rel})')

    tdp_vocab = tdp_bank = None
    if args.tdp_mode:
        from tdp_system import load_split as tdp_load, build_vocab as tdp_build_vocab, oracle as tdp_oracle
        assert args.nested and args.train_frac >= 1.0 and len(args.datasets) == 1 and not args.eval_ckpt, \
            '--tdp_mode chỉ hỗ trợ bộ lồng, một bộ dữ liệu, đủ train'
        tdp_raw = {sp: tdp_load(sp) for sp in ('train', 'dev', 'test')}
        tdp_vocab = tdp_build_vocab(tdp_raw['train'])
        tdp_bank = []
        for split, recs in (('train', train_recs), ('dev', dev_recs), ('test', test_recs)):
            assert len(recs) == len(tdp_raw[split]), f'{split}: {len(recs)} != {len(tdp_raw[split])}'
            for rec, ts in zip(recs, tdp_raw[split]):
                assert [w.lower() for w in rec['words']] == ts['syll'], f'lệch câu {split}'
                acts, _, _ = tdp_oracle(ts, tdp_vocab)
                rec['tdp_idx'] = len(tdp_bank)
                tdp_bank.append({**ts, 'acts': acts + [tdp_vocab.n_actions]})
        log.info(f'--tdp_mode {args.tdp_mode}: {len(tdp_bank)} câu, {tdp_vocab.n_actions} hành động, '
                 f'tdp_weight={args.tdp_weight}')

    if args.neutral_spans:
        from model_span import NEUTRAL_LABEL
        assert args.nested and args.train_frac >= 1.0 and len(args.datasets) == 1, \
            '--neutral_spans chỉ hỗ trợ bộ lồng, một bộ dữ liệu, đủ train'
        neu = [json.loads(l) for l in open(args.neutral_spans, encoding='utf-8')]
        assert len(neu) == len(tr), f'{len(neu)} dòng trung tính != {len(tr)} câu train'
        n_add = 0
        for rec, nd in zip(tr, neu):
            assert ' '.join(rec['words']) == nd['words'], f'lệch câu ở line_idx {nd["line_idx"]}'
            gold = {(a, b) for (a, b, _) in rec['gold_spans']}
            for a, b in nd['spans']:
                if (a, b) not in gold:
                    rec['gold_spans'].append((a, b, NEUTRAL_LABEL))
                    n_add += 1
        log.info(f'--neutral_spans: {n_add:,} ô span train bị loại khỏi mất mát ({args.neutral_spans})')

    tokenizer = AutoTokenizer.from_pretrained(args.bert)
    make_ds   = lambda recs: SpanNERDataset(recs, tokenizer, term2semtype, max_term_len,
                                            term2cui=term2cui, kg_dim=kg_dim,
                                            use_span_kg=args.span_kg_dir is not None)
    tr_loader = DataLoader(make_ds(train_recs), args.batch, shuffle=True,
                           collate_fn=collate_fn_span, num_workers=2, pin_memory=True,
                           worker_init_fn=_seed_worker, generator=_gen)
    dv_loader = DataLoader(make_ds(dev_recs),   args.batch, shuffle=False,
                           collate_fn=collate_fn_span, num_workers=2, pin_memory=True,
                           worker_init_fn=_seed_worker, generator=_gen)
    te_loader = DataLoader(make_ds(test_recs),  args.batch, shuffle=False,
                           collate_fn=collate_fn_span, num_workers=2, pin_memory=True,
                           worker_init_fn=_seed_worker, generator=_gen)

    model = SpanNER(
        bert_model=args.bert, entity_types=entity_types,
        num_semtypes=num_semtypes, num_cuis=num_cuis,
        use_graph=use_graph, max_span_len=args.max_span_len,
        kg_dim=kg_dim, kg_matrix=kg_matrix, freeze_kg_emb=args.freeze_kg_emb, d_kg=args.d_kg,
        use_trigger=args.trigger, use_gaz_span=args.gaz_span, use_gaz_gate=args.gaz_gate,
        use_pos=args.pos, d_pos=args.d_pos,
        pos_boundary=args.pos_boundary, dropout=args.dropout,
        kg_match_pos=args.kg_match_pos, d_bert=args.d_bert,
        kg_type_aux=args.kg_type_aux, n_kg_types=n_kg_types,
        d_span=args.d_span, o_weight=args.o_weight, no_bert=args.no_bert,
        span_kg_matrix=span_kg_matrix, span_kg_gate=args.kg_gate,
        n_semtypes_kg=n_semtypes_kg, freeze_span_kg=args.freeze_span_kg,
        d_span_kg_proj=args.span_kg_dproj, span_kg_no_prior=args.span_kg_noprior,
        distill_weight=args.distill_weight,
        span_kg_delta=not args.no_kg_delta,
        blend_self_kg=args.blend_self_kg,
        use_syn=bool(args.syn_dir), use_syn_rel=bool(args.syn_dir) and args.syn_rel,
        encoder=args.encoder,
    ).to(device)
    if args.tdp_mode:
        from train_tdp import TDP
        d_in = model.bert.config.hidden_size if model.bert_proj is None else model.bert_proj.out_features
        tdp = TDP(tdp_vocab, act_emb={'aux': 'none', 'raw': 'none', 'static': 'comp_static', 'ctx': 'comp'}[args.tdp_mode],
                  d_in=d_in)
        model.attach_tdp(tdp, tdp_bank, bias=args.tdp_mode != 'aux', weight=args.tdp_weight)
        model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f'  trainable params: {n_params:,}')

    if args.eval_ckpt:
        log.info(f'--eval_ckpt: nap {args.eval_ckpt}, bo qua train, eval tren {args.eval_file}')
        model.load_state_dict(torch.load(args.eval_ckpt, map_location=device))
        if args.eval_dump:
            _dump_test_preds(model, te_loader, test_recs, entity_types, device, args, args.eval_dump)
        if args.nested:
            p, r, f1 = evaluate_nested(model, te_loader, device, args.nested_thresh)
            macro_p = macro_r = macro_f1 = 0.0
        else:
            p, r, f1, macro_p, macro_r, macro_f1 = evaluate(model, te_loader, device, entity_types, length_penalty=args.length_penalty, decode=args.decode, seg_bonus=args.seg_bonus)
        log.info(f'[{tag}] EVAL-ONLY  P={p:.4f}  R={r:.4f}  F1={f1:.4f}  '
                 f'(Macro P={macro_p:.4f}  R={macro_r:.4f}  F1={macro_f1:.4f})')
        result = {'tag': tag, 'eval_file': args.eval_file, 'eval_ckpt': args.eval_ckpt,
                 'test_p': p, 'test_r': r, 'test_f1': f1,
                 'test_macro_p': macro_p, 'test_macro_r': macro_r, 'test_macro_f1': macro_f1,
                 'labels': entity_types}
        with open(CKPT_DIR / f'{tag}_evalonly_results.json', 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        log.info(f'Results saved -> {CKPT_DIR}/{tag}_evalonly_results.json')
        return

    head_lr = args.lr if args.uniform_lr else C.LR_HEAD
    if model.bert is not None:
        bert_params = list(model.bert.parameters())
        head_params = [p for n, p in model.named_parameters() if not n.startswith('bert.')]
        optimizer = torch.optim.AdamW([
            {'params': bert_params, 'lr': head_lr if args.encoder == 'lstm' else args.lr},
            {'params': head_params, 'lr': head_lr},
        ], weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=head_lr, weight_decay=args.weight_decay)

    total_steps  = len(tr_loader) * args.epochs
    warmup_steps = 0 if args.no_warmup else total_steps // 10
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_f1   = 0.0
    patience  = 0
    ckpt_path = CKPT_DIR / f'{tag}_best.pt'

    log.info(f'\n{"Epoch":>5}  {"Loss":>8}  {"Dev-P":>7}  {"Dev-R":>7}  {"Dev-F1":>8}  {"Best":>8}')
    log.info('-' * 55)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            gold_spans_batch = batch['gold_spans']
            gaz_spans_batch  = batch['gaz_spans']
            batch_t = {k: v.to(device) for k, v in batch.items() if k not in _NON_TENSOR_KEYS}
            optimizer.zero_grad()
            loss = model(batch_t, gold_spans_batch, kg_aux_weight=args.kg_aux_weight,
                        gaz_spans_batch=gaz_spans_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        p, r, f1 = (evaluate_nested(model, dv_loader, device, args.nested_thresh)

                      if args.nested else evaluate(model, dv_loader, device, entity_types)[:3])
        marker = ''
        if f1 > best_f1:
            best_f1 = f1; patience = 0
            torch.save(model.state_dict(), ckpt_path)
            marker = ' ***'
        else:
            patience += 1

        log.info(f'{epoch:>5}  {total_loss/len(tr_loader):>8.4f}  '
                 f'{p:>7.4f}  {r:>7.4f}  {f1:>8.4f}  {best_f1:>8.4f}{marker}')

        if getattr(model, 'last_gate_stats', None):
            gs = ' '.join(f'mt{k}={v:.3f}' for k, v in sorted(model.last_gate_stats.items()))
            log.info(f'  [gate] {gs}')

        if patience >= args.patience:
            log.info(f'Early stopping at epoch {epoch}.')
            break

    log.info('\nLoading best checkpoint for test evaluation...')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    if args.nested:
        p, r, f1 = evaluate_nested(model, te_loader, device, args.nested_thresh)
        macro_p = macro_r = macro_f1 = 0.0
    else:
        p, r, f1, macro_p, macro_r, macro_f1 = evaluate(model, te_loader, device, entity_types, length_penalty=args.length_penalty, decode=args.decode, seg_bonus=args.seg_bonus)
    log.info(f'[{tag}] Test  P={p:.4f}  R={r:.4f}  F1={f1:.4f}  '
             f'(Macro P={macro_p:.4f}  R={macro_r:.4f}  F1={macro_f1:.4f})')
    if args.test_dump:
        _dump_test_preds(model, te_loader, test_recs, entity_types, device, args, args.test_dump)
    if args.dev_dump:
        _dump_test_preds(model, dv_loader, dev_recs, entity_types, device, args, args.dev_dump)

    result = {'tag': tag, 'test_p': p, 'test_r': r, 'test_f1': f1,
              'test_macro_p': macro_p, 'test_macro_r': macro_r, 'test_macro_f1': macro_f1,
              'best_dev_f1': best_f1, 'umls': not args.no_umls,
              'bert': args.bert, 'target': target, 'datasets': args.datasets,
              'labels': entity_types, 'arch': 'biaffine_span'}
    with open(CKPT_DIR / f'{tag}_results.json', 'w') as f:
        json.dump(result, f, indent=2)
    log.info(f'Results saved → {CKPT_DIR}/{tag}_results.json')


if __name__ == '__main__':
    main()
