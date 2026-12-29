import os, sys, json, types
from paths import OUT as _OUT
import torch
which, BS = sys.argv[1], int(sys.argv[2])
OUT = str(_OUT / 'cost' / 'mem_serving.jsonl'); os.makedirs(os.path.dirname(OUT), exist_ok=True)
MB = 2 ** 20


def record(models, run):
    torch.cuda.synchronize(); resident = torch.cuda.memory_allocated() / MB
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        run()
    torch.cuda.synchronize()
    r = {'system': which, 'bs': BS, 'params': sum(sum(p.numel() for p in m.parameters()) for m in models),
         'resident_mb': resident, 'peak_mb': torch.cuda.max_memory_allocated() / MB, 'gpu': torch.cuda.get_device_name(0)}
    print(json.dumps(r)); open(OUT, 'a').write(json.dumps(r) + '\n')


def biaffine_model(dev):
    import train_biaffine as TB
    from transformers import AutoTokenizer
    import config as C
    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL)
    tr = TB.load_split('train'); te = TB.encode(TB.load_split('test'), tok)
    rels = sorted({r for s in tr for r in s['rel']})
    m = TB.Biaffine(rels); m.rel2i = {r: i for i, r in enumerate(rels)}; m.pad_id = tok.pad_token_id
    return TB, m.to(dev).eval(), te


if which == 'tdp':
    import train_tdp as TT
    from tdp_system import build_vocab, load_split
    from transformers import AutoTokenizer
    import config as C
    from tdp_fast import fast_run
    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL)
    vocab = build_vocab(load_split('train')); te = TT.encode(load_split('test'), tok, vocab)
    dev = torch.device('cuda')
    m = TT.TDP(vocab, act_emb='none'); m.pad_id = tok.pad_token_id
    m.load_state_dict(torch.load(_OUT / 'checkpoints' / 'unified_none_s42_best.pt', map_location='cpu')); m.to(dev).eval()
    m.run = types.MethodType(fast_run, m)
    record([m], lambda: TT.evaluate(m, te, dev, bs=BS))

elif which == 'pipeline':
    import train_span as TS, model_span as MS
    MS.SpanNER.load_state_dict = lambda self, *a, **k: None
    _tl = torch.load
    torch.load = lambda p, *a, **k: {} if p == 'RANDOM_INIT' else _tl(p, *a, **k)

    def patched(model, loader, device, thresh=0.5):
        TB, bm, te = biaffine_model(device)
        bs = []
        for b in loader:
            bs.append(({k: v.to(device) for k, v in b.items() if k not in TS._NON_TENSOR_KEYS}, b['gaz_spans']))
        def run():
            TB.evaluate(bm, te, device, bs=BS)
            for bt, gz in bs:
                model.predict(bt, gaz_spans_batch=gz, decode='nested', thresh=thresh)
        model.eval(); record([bm, model], run)
        sys.exit(0)
    TS.evaluate_nested = patched
    TS._dump_test_preds = lambda *a, **k: None
    sys.argv = ['train_span.py', '--no_umls', '--batch', str(BS), '--seed', '42', '--tag', 'mem_pipeline', '--gpu', '0',
                '--datasets', 'nestedner', '--target', 'nestedner', '--nested', '--nested_thresh', '0.5',
                '--o_weight', '0.2', '--dropout', '0.5', '--syn_rel',
                '--syn_dir', str(_OUT / 'trees' / 'biaffine_s42'),
                '--eval_ckpt', 'RANDOM_INIT']
    TS.main()
