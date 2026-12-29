import os, sys
from pred_to_conllu import convert, word_uas
from paths import VIMQ, OUT
model, outname, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = f'{OUT}/trees/{outname}_s{seed}'
os.makedirs(d, exist_ok=True)
tr = f'{d}/train.ud.conllu'
if not os.path.lexists(tr):
    os.symlink(f'{VIMQ}/ud/train.ud.conllu', tr)
for sp in ('dev', 'test'):
    out = f'{d}/{sp}.ud.conllu'
    bad = convert(f'{OUT}/preds/{model}_s{seed}_{sp}_preds.jsonl', out)
    u, l = word_uas(f'{VIMQ}/ud/{sp}.ud.conllu', out)
    print(f'{outname}_s{seed} {sp}: từ-UAS={u:.2f} từ-LAS={l:.2f}  câu tách-dự-phòng={bad}')
