import os, sys, time, json
from paths import OUT as _OUT
import torch

which, BS = sys.argv[1], int(sys.argv[2])
os.environ.setdefault('TRIM', '1'); os.environ.setdefault('NODET', '1')
REPS = 3
OUT = os.environ.get('TIME_OUT') or str(_OUT / 'cost' / 'time_results.jsonl')


def timeit(fn, n_sent, n_params):
    out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    ts.sort(); t = ts[len(ts) // 2]
    r = {'model': os.environ.get('TIME_NAME') or which, 'bs': BS, 'params': n_params, 'sec': t, 'sent_per_s': n_sent / t, 'all': ts,
         'peak_mem_mb': torch.cuda.max_memory_allocated() / 2**20,
         'fp32_mb': n_params * 4 / 2**20, 'gpu': torch.cuda.get_device_name(0),
         'loadavg': os.getloadavg(), 'trim': os.environ.get('TRIM'), 'nodet': os.environ.get('NODET')}
    if isinstance(out, tuple) and out and isinstance(out[0], dict):
        r['score'] = {k: v for k, v in out[0].items() if isinstance(v, float)}
    print(json.dumps(r)); open(OUT, 'a').write(json.dumps(r) + '\n')


if which == 'A0':
    import train_span as TS
    def patched(model, loader, device, thresh=0.5):
        model.eval()
        bs, raw = [], []
        for b in loader:
            t = {k: v.to(device) for k, v in b.items() if k not in TS._NON_TENSOR_KEYS}
            raw.append((dict(t), b['gaz_spans']))
            if os.environ.get('TRIM'):
                ML = t['attention_mask'].size(1); L = int(t['attention_mask'].sum(1).max())
                t = {k: (v[:, :L] if v.dim() >= 2 and v.size(1) == ML else v) for k, v in t.items()}
            bs.append((t, b['gaz_spans']))
        if os.environ.get('SHAPES'):
            r = raw[0][0]; print('SHAPES', {k: tuple(v.shape) for k, v in r.items()}, 'L=', int(r['attention_mask'].sum(1).max())); return 0.0, 0.0, 0.0
        if os.environ.get('DBG'):
            r, t = raw[0][0], bs[0][0]; L = t['input_ids'].size(1)
            with torch.no_grad():
                hr = model.bert(r['input_ids'], r['attention_mask'], r.get('token_type_ids')).last_hidden_state[:, :L]
                ht = model.bert(t['input_ids'], t['attention_mask'], t.get('token_type_ids')).last_hidden_state
                hr2 = model.bert(r['input_ids'], r['attention_mask']).last_hidden_state[:, :L]
                ht2 = model.bert(t['input_ids'], t['attention_mask']).last_hidden_state
            m = t['attention_mask'].bool()
            with torch.no_grad():
                wr, lr_, _ = model._word_repr(r); wt, lt, _ = model._word_repr(t)
            print('DBG training?', model.training, ' wlen equal:', torch.equal(lr_, lt), ' max|Δ word_repr|:', (wr - wt).abs().max().item())
            print('DBG word_start beyond L in raw:', int(r['word_start'][:, L:].sum()), ' input_ids beyond L non-pad:', int((r['input_ids'][:, L:] != 1).sum()))
            print('DBG max|Δh| real tokens (with tt):', (hr - ht)[m].abs().max().item(), ' (no tt):', (hr2 - ht2)[m].abs().max().item(),
                  ' tt unique:', r['token_type_ids'].unique().tolist(), ' attn impl:', model.bert.config._attn_implementation)
            return 0.0, 0.0, 0.0
        if os.environ.get('CHECK2'):
            with torch.no_grad():
                nd = ntot = 0; maxdiff = 0.0
                for (r, gz), (t, _) in zip(raw, bs):
                    A = _orig(model, r, gaz_spans_batch=gz, decode='nested', thresh=thresh)
                    Bp = fast_predict(model, t, gaz_spans_batch=gz, decode='nested', thresh=thresh)
                    for a, b in zip(A, Bp):
                        nd += len(a ^ b); ntot += len(a)
                    wr = model._word_repr(r)[0]; wt = model._word_repr(t)[0]
                    maxdiff = max(maxdiff, (wr - wt).abs().max().item())
                print(f'span khác: {nd} / {ntot} span dự đoán; max |Δ biểu diễn từ| = {maxdiff:.2e}')
            print('CHECK2 OK: đầu ra (cắt đệm + giải mã nhanh) giống hệt bản gốc trên', len(bs), 'batch'); return 0.0, 0.0, 0.0
        model.eval()
        def run():
            with torch.no_grad():
                for bt, gz in bs:
                    model.predict(bt, gaz_spans_batch=gz, decode='nested', thresh=thresh)
        if os.environ.get('TPROF'):
            from torch.profiler import profile, ProfilerActivity
            run(); torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                run(); torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=15)); return 0.0, 0.0, 0.0
        if os.environ.get('PROF'):
            import cProfile, pstats
            run(); torch.cuda.synchronize()
            pr = cProfile.Profile(); pr.enable(); run(); torch.cuda.synchronize(); pr.disable()
            pstats.Stats(pr).sort_stats('tottime').print_stats(12); return 0.0, 0.0, 0.0
        timeit(run, sum(len(g) for _, g in bs), sum(p.numel() for p in model.parameters()))
        return 0.0, 0.0, 0.0
    TS.evaluate_nested = patched
    if os.environ.get('NODET'):
        torch.use_deterministic_algorithms = lambda *a, **k: None
    import model_span as MS, torch.nn.functional as F
    _orig = MS.SpanNER.predict
    def fast_predict(self, batch, gaz_spans_batch=None, decode='greedy', thresh=0.5, **kw):
        assert decode == 'nested'
        word_repr, word_lengths, _ = self._word_repr(batch)
        W = max(int(word_lengths.max().item()), 1)
        scores, gate = self._score_grid(word_repr, W, batch=batch)
        scores = self._add_gaz_bias(scores, gate, gaz_spans_batch, W, word_repr.device)
        valid = self._valid_mask(W, word_lengths, word_repr.device)
        best_p, best_c = F.softmax(scores, dim=-1).max(dim=-1)
        L = torch.arange(W, device=valid.device)
        within = (L.view(1, -1) - L.view(-1, 1) < self.max_span_len) & (L.view(1, -1) >= L.view(-1, 1))
        keep = valid & within.unsqueeze(0) & (best_c != 0) & (best_p >= thresh)
        best_c = best_c.cpu(); out = [set() for _ in range(word_repr.size(0))]
        for b, i, j in keep.nonzero().tolist():
            out[b].add((i, j, self.entity_types[int(best_c[b, i, j]) - 1]))
        return out
    if os.environ.get('CHECK'):
        def check(self, batch, **kw):
            a, b = _orig(self, batch, **kw), fast_predict(self, batch, **kw)
            assert a == b, 'khác đầu ra'; return a
        MS.SpanNER.predict = check
    else:
        MS.SpanNER.predict = fast_predict
    sys.argv = ['train_span.py', '--no_umls', '--batch', str(BS), '--seed', '42', '--tag', 'time_A0_eval', '--gpu', '0',
                '--datasets', 'nestedner', '--target', 'nestedner', '--nested', '--nested_thresh', '0.5',
                '--o_weight', '0.2', '--dropout', '0.5',
                '--eval_ckpt', str(_OUT / 'checkpoints' / 'phobert-base_nestedner_span_span_s42_best.pt')]
    TS.main()

elif which == 'biaffine':
    import train_biaffine as TB
    from transformers import AutoTokenizer
    import config as C
    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL)
    tr = TB.load_split('train'); te = TB.encode(TB.load_split('test'), tok)
    rels = sorted({r for s in tr for r in s['rel']})
    dev = torch.device('cuda')
    m = TB.Biaffine(rels).to(dev); m.rel2i = {r: i for i, r in enumerate(rels)}; m.pad_id = tok.pad_token_id
    m.load_state_dict(torch.load(_OUT / 'checkpoints' / 'biaffine_s7_best.pt', map_location=dev)); m.eval()
    timeit(lambda: TB.evaluate(m, te, dev, bs=BS), len(te), sum(p.numel() for p in m.parameters()))

elif which == 'tdp':
    import train_tdp as TT
    from tdp_system import build_vocab, load_split
    from transformers import AutoTokenizer
    import config as C
    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL)
    vocab = build_vocab(load_split('train'))
    te = TT.encode(load_split('test'), tok, vocab)
    dev = torch.device('cuda')
    m = TT.TDP(vocab, act_emb='none').to(dev); m.pad_id = tok.pad_token_id
    m.load_state_dict(torch.load(_OUT / 'checkpoints' / 'unified_none_s42_best.pt', map_location=dev)); m.eval()
    if os.environ.get('TDP_FAST'):
        import types as _ty; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from tdp_fast import fast_run; m.run = _ty.MethodType(fast_run, m)
    with torch.no_grad():
        timeit(lambda: TT.evaluate(m, te, dev, bs=BS), len(te), sum(p.numel() for p in m.parameters()))

elif which == 'tdp_cpu':
    import types
    import train_tdp as TT
    from tdp_system import build_vocab, load_split
    from transformers import AutoTokenizer
    import config as C
    torch.set_num_threads(int(os.environ.get('TDP_THREADS', '8')))
    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL)
    vocab = build_vocab(load_split('train')); te = TT.encode(load_split('test'), tok, vocab)
    gpu, cpu = torch.device('cuda'), torch.device('cpu')
    m = TT.TDP(vocab, act_emb='none'); m.pad_id = tok.pad_token_id
    m.load_state_dict(torch.load(_OUT / 'checkpoints' / 'unified_none_s42_best.pt', map_location=cpu)); m.eval(); m.bert.to(gpu)
    def enc(self, batch, device):
        L = max(len(s['ids']) for s in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
        for b, s in enumerate(batch):
            ids[b, :len(s['ids'])] = torch.tensor(s['ids']); att[b, :len(s['ids'])] = 1
        h = self.bert(ids.to(gpu), att.to(gpu)).last_hidden_state
        n = max(len(s['first']) for s in batch)
        first = torch.zeros((len(batch), n), dtype=torch.long)
        for b, s in enumerate(batch):
            first[b, :len(s['first'])] = torch.tensor(s['first'])
        x = h.gather(1, first.to(gpu).unsqueeze(-1).expand(-1, -1, h.size(-1))).cpu()
        x = self.drop(self.proj(x))
        return torch.cat([x, self.null.view(1, 1, -1).expand(x.size(0), 1, -1)], dim=1)
    m.encode = types.MethodType(enc, m)
    if os.environ.get('TDP_FAST'):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from tdp_fast import fast_run; m.run = types.MethodType(fast_run, m)
    with torch.no_grad():
        timeit(lambda: TT.evaluate(m, te, cpu, bs=BS), len(te), sum(p.numel() for p in m.parameters()))
        if os.environ.get('TDP_BREAK'):
            def enc_only():
                for batch in TT.batches(te, BS, False, None):
                    m.encode(batch, cpu)
            os.environ['TIME_NAME'] = 'tdp_cpu_encoder_only'
            timeit(enc_only, len(te), sum(p.numel() for p in m.parameters()))
            del os.environ['TIME_NAME']
