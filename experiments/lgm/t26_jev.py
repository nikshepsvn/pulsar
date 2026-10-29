"""Test 26: TypeSafe Jev (a calibrated decision model) on every benchmark room, saved in t25's prediction format.

Each room becomes one Choice: the state holds the group and the question, the options are the room's answers,
and Jev's per-option probabilities are read as the predicted share of the room.

Run: TYPESAFE_API_KEY=... .venv/bin/python t26_jev.py <rooms.jsonl> <model> <out.json> [limit_per_source]
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

URL = "https://api.typesafe.ai/v1/systemone"
LETTERS = "ABCDEFGHIJ"
INSTRUCTIONS = ("Imagine asking every person in `group` the `question` below. Which answer would the largest share of "
                "them give? Weigh the options the way that group actually tends to answer, not the way an expert would.")


def body(room: dict, model: str) -> dict:
    criteria = {LETTERS[i]: opt for i, opt in enumerate(room["options"])}
    return {"model": model, "state": {"group": room["group"], "question": room["question"]},
            "questions": {"room": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria}}}


def call(payload: dict) -> dict | None:
    data = json.dumps(payload).encode()
    for attempt in range(6):
        req = urllib.request.Request(URL, data=data, headers={
            "Authorization": f"Bearer {os.environ['TYPESAFE_API_KEY']}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 529, 500, 502, 503):
                print("error", e.code, e.read()[:200], flush=True)
                return None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 ** attempt)
    return None


def predict(room: dict, model: str) -> tuple[list[float] | None, int]:
    out = call(body(room, model))
    if not out:
        return None, 0
    probs = out["answers"]["room"]["probabilities"]
    p = [float(probs.get(LETTERS[i], 0.0)) for i in range(len(room["options"]))]
    total = sum(p)
    tokens = out.get("usage", {}).get("input_tokens", 0)
    return ([round(x / total, 4) for x in p] if total > 0 else None), tokens


def main() -> None:
    rooms_path, model, out = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    rooms = [json.loads(line) for line in open(rooms_path)]
    if limit:
        seen = defaultdict(int)
        rooms = [r for r in rooms if (seen.__setitem__(r["source"], seen[r["source"]] + 1) or seen[r["source"]] <= limit)]
    with ThreadPoolExecutor(32) as pool:
        results = list(pool.map(lambda r: predict(r, model), rooms))
    preds = {r["id"]: p for r, (p, _) in zip(rooms, results)}
    json.dump(preds, open(out, "w"))
    print(model, "rooms", len(rooms), "unparsed", sum(v is None for v in preds.values()),
          "input tokens", sum(t for _, t in results), flush=True)


if __name__ == "__main__":
    main()
