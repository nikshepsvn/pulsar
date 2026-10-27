# LGM experiments

Tests of the LGM network design (`pulsar-site/notes/2026-10-27-lgm-network.html`) on public data,
with no chain involved. Results land in `results/`.

| Script | Question | Data |
|---|---|---|
| `t1_movielens.py` | Does a personal taste vector beat demographics for unseen people, alone and in rooms? What does a vector reveal? | MovieLens-1M (6,040 people), 5 folds |
| `t2_prism.py` | Same question for people judging chatbot replies, across 75 birth countries | PRISM (1,396 people) |
| `t3_truth_serum.py` | Does truth-serum pay keep honest minority answers, and what do herders, LLM bots and rings earn? | Simulated rooms of 50 |

```sh
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python numpy pandas scikit-learn pyarrow sentence-transformers
# data, outside the repo (LGM_DATA overrides the path in common.py):
#   files.grouplens.org/datasets/movielens/ml-1m.zip           -> $LGM_DATA/ml1m/
#   huggingface.co/datasets/HannahRoseKirk/prism-alignment      -> $LGM_DATA/prism/{survey,utterances}.jsonl
.venv/bin/python t1_movielens.py   # ~3 min
.venv/bin/python t2_prism.py       # ~10 min first run (embeds 68k replies), then ~1 min
.venv/bin/python t3_truth_serum.py # ~3 min
```

Choices fixed before looking at test people: rank 16, ridge strengths, the logistic slope that turns
rating gaps into choice probabilities (1.4), and PRISM's regularisation, which is picked on held-out
answers of training people only (`tune_reg`).
