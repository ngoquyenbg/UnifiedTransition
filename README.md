# Joint word segmentation, dependency parsing and nested NER with one transition system

Code and data for the experiments of the paper *Transition-Based Joint Parsing and Nested NER for Vietnamese Medical Questions* (CITA 2027).

The repository contains the data, the models and one script per research question (RQ) that trains every system of the paper with seeds 7, 42 and 123 and computes the reported scores and significance tests.

## Layout

| Path | Content |
|---|---|
| `data/vimq_nested/` | ViMQ-Nested-UD: nested entities (`{train,dev,test}.jsonl`) and syllable-aligned dependency trees (`ud/{train,dev,test}.ud.conllu`) |
| `data/silver/` | five Vietnamese NER datasets with silver trees, used for pre-training (RQ4) |
| `src/` | models, training and evaluation |
| `rq1_unified_vs_pipeline/` | unified model versus the pipeline (biaffine parser → Span with predicted trees), cost |
| `rq2_syntax_for_ner/` | Span with gold, biaffine and unified-model trees, joint syntax learning, BiLSTM encoder |
| `rq3_design_choices/` | representations of past actions in the unified model |
| `rq4_pretraining/` | pre-training on the silver datasets, fine-tuning with 100% and 10% of the training set |
| `common.sh` | paths, seeds and shared options |

Each RQ directory has `run.sh` (training, writes predictions) and `evaluate.sh` (scores and tests from the saved predictions). RQ2, RQ3 and RQ4 reuse the outputs of RQ1, so run `rq1_unified_vs_pipeline/run.sh` first.

## Installation

- Python 3.12 and an NVIDIA GPU (the experiments ran on one RTX A6000 with 48 GB).
- `pip install -r requirements.txt`
- The encoder is PhoBERT (`vinai/phobert-base`), downloaded from the Hugging Face Hub at the first run.

## Data

**ViMQ-Nested-UD** (`data/vimq_nested/`): 7,000 / 1,000 / 1,000 medical questions (train / dev / test) with 14 entity types.

- `{split}.jsonl`: one question per line, `vi_sentence_str` (syllables separated by spaces) and `entities` (`label`, `vi_term`, `vi_start_token_idx`, `vi_end_token_idx`, inclusive syllable indices; entities may be nested).
- `ud/{split}.ud.conllu`: one Universal Dependencies tree per question at the word level. `MISC` gives the syllable span of each word (`SyllStart`, `SyllEnd`). Within the model, the syllables of a word are linked by `@w` arcs.

**Silver trees** (`data/silver/{vimedner,vietmedner,vietbioner,phoner,envimedner}/{split}.tdp.jsonl`): ViMedNER, VietMed-NER, VietBioNER, PhoNER\_COVID19 and En-ViMedNER at the syllable level, with trees predicted by the biaffine parser trained on ViMQ-Nested-UD. One sentence per line: `syll`, `head` (0-based, −1 for the root), `rel`, `ents` (`[first, last, type]`). Only these files are needed for pre-training. The En-ViMedNER training file is stored in parts (`train.tdp.jsonl.part*`), which `common.sh` joins automatically; to join them by hand, run `cat data/silver/envimedner/train.tdp.jsonl.part* > data/silver/envimedner/train.tdp.jsonl`. The entity annotations come from the original datasets, which keep their own licences.

## Running

```bash
bash rq1_unified_vs_pipeline/run.sh          # then evaluate.sh in the same directory
bash rq1_unified_vs_pipeline/cost.sh         # on an idle GPU: training time, inference time, memory
bash rq2_syntax_for_ner/run.sh
bash rq3_design_choices/run.sh
bash rq4_pretraining/run.sh
bash rq4_pretraining/evaluate.sh
```

- `PY` selects the Python interpreter (default `python`), `CUDA_VISIBLE_DEVICES` the GPU.
- `OUT_DIR` (default `outputs/`) receives predictions (`preds/`), predicted trees in CoNLL-U (`trees/`), logs (`logs/`) and the checkpoints that later steps need (`checkpoints/`). Other checkpoints are deleted after each run.
- A finished run leaves `logs/<name>.done` and is skipped when a script is restarted.
- Training is deterministic for a given seed on the same hardware and library versions.

`src/evaluate.py` scores any set of prediction files and runs the paired bootstrap test (2,000 resamples of test sentences, one-sided p-value; with several pre-training seeds, each fine-tuning run is paired with the run of the other system that has the same fine-tuning seed):

```bash
cd src
python evaluate.py --a unified_comp_pre7_s{seed} unified_comp_pre42_s{seed} unified_comp_pre123_s{seed} \
                   --b unified_comp_s{seed} --split test
```

## Systems and run names

| Run name | System |
|---|---|
| `biaffine_s*` | biaffine parser (word segmentation and parsing) |
| `span_s*` | Span classifier without trees |
| `span_biaftree_s*` | Span with the trees of the biaffine parser (pipeline) |
| `span_goldtree_s*`, `span_unifiedtree_s*` | Span with gold trees, with the trees of the unified model |
| `span_aux_s*`, `span_ctx_s*` | Span with the parsing loss, and with the transition context |
| `unified_none_s*` | unified model (base) |
| `unified_comp_s*` | unified model with composed action embeddings |
| `unified_{ctx,static,comp_static}_s*` | other representations of past actions |
| `lstm_*` | the same systems with a BiLSTM encoder |
| `pretrain_s*`, `pretrain_trees_s*` | pre-training on trees and entities, on trees only |
| `unified_comp[_f10]_pre{P}_s{S}` | fine-tuned from `pretrain_s{P}` with seed `S` (`_f10`: 10% of the training set) |
| `unified_comp[_f10]_pretrees{P}_s{S}` | fine-tuned from `pretrain_trees_s{P}` |
| `unified_comp_f10_preact{P}_s{S}` | only the action embeddings copied from `pretrain_s{P}` |
| `unified_comp_f10_{trans,trand}_s*` | fixed action vectors from a relational graph network, random vectors |
| `biaffine_f10_s*`, `span_f10[_biaftree]_s*` | pipeline with 10% of the training set |

## Expected results (test set, mean over seeds)

## Expected results (test set, mean over seeds)

| System | Seg. | UAS | LAS | NER P | NER R | NER F1 |
|---|---|---|---|---|---|---|
| Span without trees | | | | 80.07 | 86.00 | 82.93 |
| Biaffine parser → Span (pipeline) | 99.09 | 93.82 | 89.97 | 80.60 | 86.04 | 83.23 |
| Unified (base) | 99.03 | 93.42 | 89.59 | 81.20 | 84.27 | 82.71 |
| Unified + composed embedding | 99.07 | 93.22 | 89.27 | 81.72 | 83.29 | 82.50 |
| + pre-training on trees | 99.10 | 93.65 | 89.80 | 82.26 | 83.74 | 83.00 |
| + pre-training on trees and entities | 99.14 | 93.70 | 89.88 | 82.65 | 83.82 | 83.23 |
| *10% of the training set* | | | | | | |
| Span without trees | | | | 74.01 | 80.89 | 77.30 |
| Biaffine parser → Span (pipeline) | 97.33 | 88.78 | 84.41 | 74.68 | 80.48 | 77.46 |
| Unified + composed embedding | 97.19 | 87.11 | 82.51 | 75.99 | 75.49 | 75.74 |
| + pre-training on trees | 98.30 | 91.78 | 87.83 | 76.82 | 76.99 | 76.90 |
| + pre-training on trees and entities | 98.28 | 91.84 | 87.93 | 78.00 | 78.43 | 78.21 |

## Licence

The code is released under the MIT licence. ViMQ-Nested-UD is built on the questions of ViMQ; the silver-tree files keep the licences of the original NER datasets.
