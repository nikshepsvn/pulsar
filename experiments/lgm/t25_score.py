"""Test 25: plain-language accuracy per domain from saved predictions (t25_preds.py and LGM-1's showcase run).

  points off   mean absolute gap per option, in percentage points (a room of 30/70 predicted 40/60 is 10 off)
  top answer   share of rooms with a clear winner (real top option ahead by 5+ points) where the model's top
               option is the real one
  miss         100 x Jensen-Shannon divergence, the score used in tests 10-24

Run: .venv/bin/python t25_score.py <rooms.jsonl> <lgm.json> <terra.json> <haiku.json> <out.json>
"""
import json
import sys

import numpy as np

import t6_global_opinions as t6

DOMAINS = {"norms": "Safety norms", "prefs": "Reply preference", "hate": "Hate speech", "offense": "Offensiveness",
           "taste": "Film taste", "decisions": "Decisions", "opinions": "World opinion", "replies": "Reply quality",
           "uspolls": "US polls (OpinionQA)"}


def metrics(rows: list[dict], preds: dict) -> dict:
    off, top, miss, missing = [], [], [], 0
    for r in rows:
        t = np.asarray(r["dist"], float)
        p = preds.get(str(r["id"]), preds.get(r["id"]))
        if p is None:
            missing += 1
            p = np.full(len(t), 1 / len(t))  # an unparsed answer counts as an even guess
        p = np.asarray(p, float)
        off.append(100 * np.mean(np.abs(p - t)))
        miss.append(100 * t6.jsd(p, t))
        s = np.sort(t)
        if s[-1] - s[-2] >= 0.05:
            top.append(float(np.argmax(p) == np.argmax(t)))
    return {"points_off": round(float(np.mean(off)), 2), "top_answer": round(100 * float(np.mean(top)), 1),
            "miss": round(float(np.mean(miss)), 2), "rooms": len(rows), "clear_rooms": len(top), "unparsed": missing}


def main() -> None:
    rooms_path, lgm_path, terra_path, haiku_path, out = sys.argv[1:6]
    rooms = [json.loads(line) for line in open(rooms_path)]
    lgm = {r["id"]: r["lgm"] for r in json.load(open(lgm_path))}
    models = {"LGM-1": lgm, "GPT-6.1 Terra": json.load(open(terra_path)), "Claude Haiku 5.5": json.load(open(haiku_path))}
    even = {r["id"]: [1 / len(r["options"])] * len(r["options"]) for r in rooms}
    result = {}
    for src, name in DOMAINS.items():
        rows = [r for r in rooms if r["source"] == src]
        if not rows:
            continue
        result[name] = {m: metrics(rows, p) for m, p in models.items()}
        result[name]["Even split"] = metrics(rows, even)
        print(name, {m: (v["points_off"], v["top_answer"], v["miss"], v["unparsed"]) for m, v in result[name].items()}, flush=True)
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
