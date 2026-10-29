"""Test 28 data: rooms for pairs of traits ("US women who are Black"), pooled from the same raters as test 19's
single-trait rooms. Only test 19's training questions are used, so no benchmark question leaks in.

Writes $LGM_DATA/general/rows_v4.jsonl.

Run: .venv/bin/python t28_data.py
"""
from itertools import combinations

import numpy as np
import pandas as pd

import t19_data as t19
from common import DATA

OUT = DATA / "general" / "rows_v4.jsonl"
GENDER = {"gender", "Gender"}

# Each trait as a clause after a noun, so two traits read as one group: "US women who are Black".
CLAUSES = {
    "hate": ("US", {"race": "who are {}", "ideology": "who call themselves {}", "age": "aged {}",
                    "religion": "who are {}", "educ": "with {}"}),
    "offense": ("", {"Region": "in the {} region", "Age": "aged {}"}),
    "prefs": ("", {"country": "in {}", "annotator_age": "aged {}", "annotator_political": "whose politics are: {}"}),
}


def phrase(source: str, a: str, va: str, b: str, vb: str) -> str:
    prefix, clauses = CLAUSES[source]
    if a in GENDER or b in GENDER:
        noun, (trait, value) = (va, (b, vb)) if a in GENDER else (vb, (a, va))
        tail = " worldwide" if source == "offense" and trait != "Region" else ""
        return " ".join(x for x in (prefix, noun, clauses[trait].format(value)) if x) + tail
    return " ".join(x for x in (prefix, "adults", clauses[a].format(va), "and", clauses[b].format(vb)) if x)


def pair_rooms(source: str, raters: pd.DataFrame, cols: dict, options: list, minimum: int, train: set) -> list[dict]:
    if "item" not in raters:
        raters = raters.assign(item=raters.question)
    item = "item"
    text = raters.drop_duplicates(item).set_index(item).question
    rows = []
    for a, b in combinations(cols, 2):
        counts = raters.groupby([item, a, b]).answer.value_counts().unstack(fill_value=0)
        for (key, va, vb), c in counts.iterrows():
            if not (isinstance(va, str) and va and isinstance(vb, str) and vb) or va == "nan" or vb == "nan":
                continue
            dist = np.array([c.get(o, 0) for o in range(len(options))], float)
            q = text[key]
            if dist.sum() >= minimum and f"{source}|{q}" in train:
                rows.append({"source": source, "question": q, "options": options, "group": phrase(source, a, va, b, vb),
                             "dist": list(dist / dist.sum()), "n": int(dist.sum()), "split": "train", "kind": "pair"})
    return rows


def main() -> None:
    v3 = pd.read_json(DATA / "general" / "rows_v3.jsonl", lines=True)
    train = set(v3[v3.split == "train"].qkey)
    rows = (pair_rooms("hate", *t19.hate_raters(), t19.HATE_OPTIONS, 30, train)
            + pair_rooms("offense", *t19.offense_raters(), t19.OFFENSE_OPTIONS, 15, train)
            + pair_rooms("prefs", *t19.prefs_raters(), t19.PREFS_OPTIONS, 12, train))
    df = pd.DataFrame(rows)
    df.to_json(OUT, orient="records", lines=True)
    print(df.groupby("source").size(), "\n", df.groupby("source").n.median(), "\n", df.sample(6, random_state=0).group.tolist(), "->", OUT)


if __name__ == "__main__":
    main()
