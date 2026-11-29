# LGM experiments

Tests of the LGM design on public data, with no chain involved. Results land in `results/`.

## Not rerunnable from this repo alone

- The model (LGM-1), its data build and its own results live at https://github.com/nikshepsvn/lgm-1.
  This folder is a snapshot of the scripts and outputs from that work.
- The data is not committed here. Tests 1–9 use public datasets you download yourself (below) or
  simulation.
  Tests 10 and later also read built files under `$LGM_DATA` (`general/rows*.jsonl`,
  `general/norms990_locale.jsonl`, `general/people_*.jsonl`, `opinionqa/rooms.jsonl`) and LoRA
  adapters saved on a Modal volume, none of which are here. Some build scripts are here
  (`t10_general.py build`, `t14_data.py`, `t19_data.py`, `t22_opinionqa.py`, `t24_people.py`,
  `t28_data.py`), but the runs were not checked for rebuilding byte for byte from them.
- Some tests call paid outside services (Modal GPUs, OpenRouter, TypeSafe) and need your own keys.
- The files in `results/` (`t1_movielens.json` … `t29_probe.json`) are the saved outputs of the runs
  that were made. They are records, not something this repo can regenerate as is.
- Each dataset keeps its own licence (for example GlobalOpinionQA is CC BY-NC-SA 4.0 and MovieLens-1M
  is research use only); outputs derived from them carry those terms.
- `results/t29_probe.json` no longer holds question text: it was removed on 2026-11-29 and replaced by a
  short hash per row, because the source datasets hold real people's messages that can carry personal
  details. Sources, groups, answer shares and predictions are unchanged.

| Script | Question | Data |
|---|---|---|
| `t1_movielens.py` | Does a personal taste vector beat demographics for unseen people, alone and in rooms? What does a vector reveal? | MovieLens-1M (6,040 people), 5 folds |
| `t2_prism.py` | Same question for people judging chatbot replies, across 75 birth countries | PRISM (1,396 people) |
| `t3_truth_serum.py` | Does truth-serum pay keep honest minority answers, and what do herders, LLM bots and rings earn? | Simulated rooms of 50 |
| `t4_dices.py` | Vectors vs demographics when every judge rates every item (complete rooms) | DICES-350 (123 raters × 350 items) |
| `t5_pickapic.py` | Does a vector predict visual taste on new prompts? | Pick-a-Pic v1, 10 shards, SigLIP 2 embeddings (Modal) |
| `t6_global_opinions.py` | Fine-tune on real country answers vs prompting; does int8 keep the answers? | GlobalOpinionQA, Qwen3.5-4B/9B on Modal H100 |
| `modal_app.py::run_int8` | Pulsar-style noise-masked int8 GEMM cost at Qwen3.5-9B shapes (unfused proxy) | H100 |
| `t8_para.py` | Visual taste against a rich profile (census + art/photo experience + Big Five) | PARA (438 people, 807k ratings) |
| `t9_scale_vs_taste.py` | How much of a vector's gain is just the person's rating scale? | MovieLens-1M, PARA |

```sh
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python numpy pandas scikit-learn pyarrow sentence-transformers
# data, outside the repo (LGM_DATA overrides the path in common.py):
#   files.grouplens.org/datasets/movielens/ml-1m.zip           -> $LGM_DATA/ml1m/
#   huggingface.co/datasets/HannahRoseKirk/prism-alignment      -> $LGM_DATA/prism/{survey,utterances}.jsonl
.venv/bin/python t1_movielens.py   # ~3 min
.venv/bin/python t2_prism.py       # ~10 min first run (embeds 68k replies), then ~1 min
.venv/bin/python t3_truth_serum.py # ~3 min
for t in t4_dices t8_para t9_scale_vs_taste; do .venv/bin/python $t.py; done   # each under 2 min
# GPU jobs (Modal profile with a token): one entrypoint per job, each saves its own result
.venv/bin/python -m modal run modal_app.py::run_opinions --model Qwen/Qwen3.5-9B
.venv/bin/python -m modal run modal_app.py::run_int8
.venv/bin/python -m modal run modal_app.py::run_prism && LGM_PRISM_EMB=emb_qwen3e4b.npy .venv/bin/python t2_prism.py
```

Choices fixed before looking at test people: rank 16, ridge strengths, the logistic slope that turns
rating gaps into choice probabilities (1.4), and PRISM's regularisation, which is picked on held-out
answers of training people only (`tune_reg`).
