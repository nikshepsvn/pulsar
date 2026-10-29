"""Test 13: the same held-out questions as tests 10 and 12, asked to big open models through OpenRouter.

APIs rarely expose option probabilities, so models write percentages (test 12's "percent" method).
Defaults are cheap strong open-weight models; pass others with --models.

Run: OPENROUTER_API_KEY=... .venv/bin/python t13_openrouter.py [--models a,b,c]
"""
import argparse
import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import t10_general as t10
from common import save
from t12_frontier import ask, parse_percent

DEFAULT = "deepseek/deepseek-v4.1-flash,qwen/qwen3.8-flash,qwen/qwen3.8-2.4t-a95b"
INSTRUCTION = ("Estimate what percentage of this group would choose each option. "
               "Reply only in the form A: 40%, B: 60% (one entry per option, summing to 100).")


def complete(model: str, text: str) -> str:
    # Flagship endpoints refuse reasoning off; REASONING_EFFORT=minimal runs them with the least reasoning they allow.
    effort = os.environ.get("REASONING_EFFORT")
    reasoning = {"effort": effort} if effort else {"enabled": False}
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 4000 if effort else 60,
                       "reasoning": reasoning, "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body, headers={
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            if e.code in (401, 402, 403):  # a bad key or no credit: stop rather than score blanks
                raise
        except Exception:  # retry transient API errors; an unparsed answer is counted below
            continue
    return ""


def run_model(model: str, test: pd.DataFrame) -> dict:
    import t6_global_opinions as t6
    out = {}
    for source in sorted(test.source.unique()):
        d = test[test.source == source].reset_index(drop=True)
        with ThreadPoolExecutor(16) as pool:
            replies = list(pool.map(lambda r: complete(model, ask(r) + INSTRUCTION), [r for _, r in d.iterrows()]))
        preds, failed = [], 0
        for r, reply in zip(d.itertuples(), replies):
            p = parse_percent(reply, len(r.options))
            failed += p is None
            preds.append(p if p is not None else np.full(len(r.options), 1 / len(r.options)))
        out[source] = {"percent": t6.score(d, preds), "percent_unparsed": failed, "rows": len(d)}
        print(model, source, out[source], flush=True)
    return out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--models", default=DEFAULT)
    args.add_argument("--sources", default="norms,opinions,taste")
    args.add_argument("--out", default="t13_openrouter")
    args.add_argument("--new-domains", action="store_true", help="score test 15's new-domain held-out rows instead")
    a = args.parse_args()
    models = a.models.split(",")
    if a.new_domains:
        import t15_scale
        test = t15_scale.load(str(t10.ROWS), str(t10.ROWS.with_name("rows_v2.jsonl")))[2]
    else:
        df = pd.read_json(t10.ROWS, lines=True)
        df["dist"] = df.dist.apply(np.asarray)
        _, test = t10.split(df)
        test = test[test.source.isin(a.sources.split(","))]
    print(save(a.out, {m: run_model(m, test) for m in models}))


if __name__ == "__main__":
    main()
