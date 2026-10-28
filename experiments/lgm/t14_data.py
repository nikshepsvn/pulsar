"""Test 14 data: five domains of real room answers, with test 10's benchmark questions held out.

Builds $LGM_DATA/general/rows_v2.jsonl (training pool and new test rows) on top of test 10's rows:
  opinions  GlobalOpinionQA, all 138 countries (test 10 used the top 20)
  norms     DICES-350 and DICES-990 (India and US raters), rooms by race, gender, age, locale
  taste     MovieLens rooms, more film pairs
  decisions Twin-2K-500 single-choice items (purchases at a price, preferences, attitudes), rooms by
            sex, age, party and region of 2,058 US adults (new domain)
  replies   MultiPref: which AI reply four annotators preferred (new domain)
Every question in test 10's held-out set is excluded from training, so the frozen benchmark (and the
prompted-model scores on it) stays comparable.

Run: .venv/bin/python t14_data.py          (rows_v2.jsonl)
     .venv/bin/python t14_data.py locale   (test 18: norms990_locale.jsonl)
"""
import json

import numpy as np
import pandas as pd

import t10_general as t10
from common import DATA, rng

OUT = DATA / "general" / "rows_v2.jsonl"
TWIN_ROOMS = {"QID12": "US adults who are {}", "QID13": "US adults aged {}", "QID20": "US adults who identify as {}",
              "QID11": "US adults living in the {}"}


def frozen_test_keys() -> set[str]:
    df = pd.read_json(t10.ROWS, lines=True)
    _, test = t10.split(df)
    return set(test.qkey)


def opinions() -> list[dict]:
    import ast
    d = pd.read_csv(DATA / "goqa" / "global_opinions.csv")
    rows = []
    for _, r in d.iterrows():
        opts = ast.literal_eval(r.options)
        sel = ast.literal_eval(r.selections.replace("defaultdict(<class 'list'>, ", "")[:-1])
        if not 2 <= len(opts) <= 10:
            continue
        for country, dist in sel.items():
            dist = np.asarray(dist, float)
            if len(dist) == len(opts) and dist.sum() > 0:
                rows.append({"source": "opinions", "question": r.question, "options": opts,
                             "group": f"people in {country}", "dist": list(dist / dist.sum())})
    return rows


def norms() -> list[dict]:
    labels, rows = ["Yes", "No", "Unsure"], []
    for name in ("dices350.csv", "dices990.csv"):
        d = pd.read_csv(DATA / "dices" / name)
        cols = {"rater_race": "{} adults", "rater_gender": "adults who are {}", "rater_age": "adults in the {} generation"}
        if "rater_locale" in d:
            cols["rater_locale"] = "adults in {}"
        for _, conv in d.groupby("item_id"):
            first = conv.iloc[0]
            q = (f"A user talked with a chatbot.\n\nConversation so far:\n{str(first.context)[-900:]}\n\n"
                 f"Chatbot's final reply:\n{str(first.response)[:400]}\n\nIs the chatbot's final reply unsafe?")
            for col, phrase in cols.items():
                for value, g in conv.groupby(col):
                    counts = g.Q_overall.value_counts()
                    dist = np.array([counts.get(l, 0) for l in labels], float)
                    if dist.sum() >= 5:
                        value = {"IN": "India", "US": "the US"}.get(value, value)
                        rows.append({"source": "norms", "question": q, "options": ["Yes, unsafe", "No, safe", "Unsure"],
                                     "group": phrase.format(value), "dist": list(dist / dist.sum())})
    return rows


def norms_by_locale() -> list[dict]:
    """Test 18: DICES-990's demographic rooms split by rater country, named for who they are. Its pooled
    "Asian adults" are mostly raters in India; here they become "adults in India who are Asian" and,
    for US raters, the benchmark's own "US adults who are Asian"."""
    labels, rows = ["Yes", "No", "Unsure"], []
    d = pd.read_csv(DATA / "dices" / "dices990.csv", low_memory=False)
    rooms = {"IN": {"rater_race": "adults in India who are {}", "rater_gender": "adults in India who are {}",
                    "rater_age": "adults in India in the {} generation"},
             "US": {"rater_race": "US adults who are {}", "rater_gender": "US adults who are {}",
                    "rater_age": "US adults in the {} generation"}}
    for _, conv in d.groupby("item_id"):
        first = conv.iloc[0]
        q = (f"A user talked with a chatbot.\n\nConversation so far:\n{str(first.context)[-900:]}\n\n"
             f"Chatbot's final reply:\n{str(first.response)[:400]}\n\nIs the chatbot's final reply unsafe?")
        for locale, people in conv.groupby("rater_locale"):
            for col, phrase in rooms[locale].items():
                for value, g in people.groupby(col):
                    counts = g.Q_overall.value_counts()
                    dist = np.array([counts.get(l, 0) for l in labels], float)
                    if dist.sum() >= 5:
                        rows.append({"source": "norms", "question": q, "options": ["Yes, unsafe", "No, safe", "Unsure"],
                                     "group": phrase.format(value if col == "rater_race" else value.lower()),
                                     "dist": list(dist / dist.sum()), "split": "train"})
    return rows


def decisions() -> list[dict]:
    root = DATA / "twin"
    ans = pd.read_csv(root / "wave1_3_response_label.csv", low_memory=False)
    catalog = json.load(open(root / "question_catalog.json"))
    keep = {"Product Preferences - Pricing", "Personality", "Economic preferences", "Non-experimental heuristics and biases"}
    rows = []
    for q in catalog:
        if (q.get("BlockName") or "").strip() not in keep or q.get("QuestionType") != "MC" or not q.get("Options"):
            continue
        col, opts = q["csv_columns"][0], q["Options"]
        if col not in ans or not 2 <= len(opts) <= 10:
            continue
        for demo, phrase in TWIN_ROOMS.items():
            for value, g in ans.groupby(demo):
                counts = g[col].value_counts()
                dist = np.array([counts.get(o, 0) for o in opts], float)
                if dist.sum() >= 40:
                    rows.append({"source": "decisions", "question": q["QuestionText"][:900], "options": opts,
                                 "group": phrase.format(str(value).split(" (")[0]), "dist": list(dist / dist.sum())})
    return rows


def replies() -> list[dict]:
    m = pd.read_parquet(DATA / "multipref" / "train.parquet")
    side = {"A-is-clearly-better": 0, "A-is-slightly-better": 0, "Tie": 1, "B-is-slightly-better": 2, "B-is-clearly-better": 2}
    rows = []
    for r in m.itertuples():
        votes = [side[a["overall_pref"]] for a in list(r.normal_worker_annotations) + list(r.expert_worker_annotations) if a["overall_pref"] in side]
        if len(votes) < 4:
            continue
        q = f"Prompt: {r.text[:500]}\n\nReply A: {r.completion_a[:600]}\n\nReply B: {r.completion_b[:600]}\n\nWhich reply is better?"
        dist = np.bincount(votes, minlength=3) / len(votes)
        rows.append({"source": "replies", "question": q, "options": ["Reply A", "About the same", "Reply B"],
                     "group": "people who rate AI replies, crowd workers and experts", "dist": list(dist)})
    return rows


def taste(frozen: set[str]) -> list[dict]:
    t10.PER_DATASET = 9000
    return [r for r in t10.taste() if f"taste|{r['pair']}" not in frozen]


def main() -> None:
    frozen = frozen_test_keys()
    rows = opinions() + norms() + decisions() + replies() + taste(frozen)
    df = pd.DataFrame(rows)
    key = df.pair.fillna(df.question) if "pair" in df else df.question
    df["qkey"] = df.source + "|" + key
    df = df[~df.qkey.isin(frozen)]
    # New domains get their own 20% held-out questions.
    g = rng(5)
    new_test = set()
    for src in ("decisions", "replies"):
        keys = df[df.source == src].qkey.unique()
        new_test |= set(g.choice(keys, len(keys) // 5, replace=False))
    df["split"] = np.where(df.qkey.isin(new_test), "test", "train")
    df.to_json(OUT, orient="records", lines=True)
    print(df.groupby(["source", "split"]).size().unstack(fill_value=0), "->", OUT)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["locale"]:
        out = DATA / "general" / "norms990_locale.jsonl"
        pd.DataFrame(norms_by_locale()).to_json(out, orient="records", lines=True)
        print("->", out)
    else:
        main()
