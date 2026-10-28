"""Test 25: every model's prediction for every benchmark room, saved, so plain-language accuracy can be computed:
points off per option, whether the top answer is right, and miss (100 x JSD).

Run: OPENROUTER_API_KEY=... .venv/bin/python t25_preds.py <rooms.jsonl> <model> <out.json>
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import t12_frontier as t12
import t13_openrouter as t13


class Row:
    def __init__(self, d: dict):
        self.__dict__.update(d)


def main() -> None:
    rooms_path, model, out = sys.argv[1:4]
    rooms = [json.loads(line) for line in open(rooms_path)]
    ask = lambda r: t13.complete(model, t12.ask(Row(r)) + t13.INSTRUCTION)
    with ThreadPoolExecutor(48) as pool:
        replies = list(pool.map(ask, rooms))
    preds = {}
    for r, reply in zip(rooms, replies):
        p = t12.parse_percent(reply, len(r["options"]))
        preds[r["id"]] = None if p is None else [round(float(x), 4) for x in p]
    json.dump(preds, open(out, "w"))
    print(model, "rooms", len(rooms), "unparsed", sum(v is None for v in preds.values()), flush=True)


if __name__ == "__main__":
    main()
