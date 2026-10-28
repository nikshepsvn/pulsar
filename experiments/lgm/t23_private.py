"""Test 23: frontier models on private judgments. The held-out questions of test 19's three open datasets
(Community Alignment reply preferences in 5 countries, D3CODE offensiveness in 21 countries, Measuring
Hate Speech by US group): the exact rows LGM-1 was scored on in test 21, never trained on. Unlike Pew
polls (test 22), no per-group answer to these items is published anywhere; a model could only know it by
averaging thousands of raw rater rows.

Run: OPENROUTER_API_KEY=... .venv/bin/python t23_private.py openai/gpt-6.1-terra,anthropic/claude-haiku-5.5
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import t12_frontier as t12
import t13_openrouter as t13
import t15_scale as t15
import t6_global_opinions as t6
from common import DATA, RESULTS

SOURCES = ("prefs", "offense", "hate")


def rows():
    """The same held-out rows test 21 scored (load() picks them with a fixed seed)."""
    g = DATA / "general"
    _, _, new, _ = t15.load(str(g / "rows.jsonl"), str(g / "rows_v2.jsonl"), str(g / "norms990_locale.jsonl"),
                            str(g / "rows_v3.jsonl"))
    return new[new.source.isin(SOURCES)].reset_index(drop=True)


def run(model: str, test) -> dict:
    with ThreadPoolExecutor(32) as pool:
        replies = list(pool.map(lambda r: t13.complete(model, t12.ask(r) + t13.INSTRUCTION), [r for _, r in test.iterrows()]))
    preds, failed = [], 0
    for r, reply in zip(test.itertuples(), replies):
        p = t12.parse_percent(reply, len(r.options))
        failed += p is None
        preds.append(p if p is not None else np.full(len(r.options), 1 / len(r.options)))
    out = {}
    for src in SOURCES:
        idx = np.flatnonzero(test.source.values == src)
        out[src] = t6.score(test.iloc[idx].reset_index(drop=True), [preds[i] for i in idx])
    return {"unparsed": failed, **out}


if __name__ == "__main__":
    test = rows()
    print(test.source.value_counts().to_dict(), flush=True)
    path = RESULTS / "t23_private_frontier.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for m in sys.argv[1].split(","):
        done[m] = run(m, test)
        path.write_text(json.dumps(done, indent=2))
        print(m, done[m], flush=True)
