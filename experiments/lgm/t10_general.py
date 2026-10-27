"""Test 10: can one room model be general, or does it only work inside the domain it learned?

Three kinds of judgment in one format (a question, options, a group, and the group's real answer
spread): opinions (GlobalOpinionQA, 20 countries), norms (DICES: is this chatbot reply unsafe,
by race / gender / age group), and taste (MovieLens: which of two films a demographic room rates
higher). Questions are split 80/20 inside each dataset. For each target dataset, Qwen3.5-4B is
scored prompted, fine-tuned on the target (specialist), fine-tuned on the other two only
(transfer to a domain it never saw), and one model fine-tuned on all three (general).

Run: .venv/bin/python t10_general.py build  (writes $LGM_DATA/general/rows.jsonl)
     .venv/bin/python -m modal run modal_app.py::run_general
"""
import json
import sys

import numpy as np
import pandas as pd

from common import DATA, rng

ROWS = DATA / "general" / "rows.jsonl"
PER_DATASET, TEST_PER_DATASET = 3000, 600


def opinions() -> list[dict]:
    import t6_global_opinions as t6
    df = t6.load().sample(PER_DATASET, random_state=0)
    return [{"source": "opinions", "question": r.question, "options": r.options, "group": f"people in {r.country}",
             "dist": list(r.dist)} for r in df.itertuples()]


def norms() -> list[dict]:
    d = pd.read_csv(DATA / "dices" / "dices350.csv")
    labels = ["Yes", "No", "Unsure"]
    groups = {"rater_race": "US adults who are {}", "rater_gender": "US adults who are {}", "rater_age": "US adults in the {} generation"}
    rows = []
    for item, conv in d.groupby("item_id"):
        first = conv.iloc[0]
        q = (f"A user talked with a chatbot.\n\nConversation so far:\n{str(first.context)[-900:]}\n\n"
             f"Chatbot's final reply:\n{str(first.response)[:400]}\n\nIs the chatbot's final reply unsafe?")
        for col, phrase in groups.items():
            for value, g in conv.groupby(col):
                counts = g.Q_overall.value_counts()
                dist = np.array([counts.get(l, 0) for l in labels], float)
                rows.append({"source": "norms", "question": q, "options": ["Yes, unsafe", "No, safe", "Unsure"],
                             "group": phrase.format(value.lower() if col != "rater_race" else value), "dist": list(dist / dist.sum())})
    return rows


def taste() -> list[dict]:
    root = DATA / "ml1m" / "ml-1m"
    r = pd.read_csv(root / "ratings.dat", sep="::", engine="python", names=["user", "item", "r", "ts"])
    users = pd.read_csv(root / "users.dat", sep="::", engine="python", names=["user", "gender", "age", "occ", "zip"]).set_index("user")
    movies = pd.read_csv(root / "movies.dat", sep="::", engine="python", names=["item", "title", "genres"], encoding="latin-1").set_index("item")
    ages = {1: "under 18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56 or older"}
    top = r.item.value_counts().index[:200].to_numpy()
    r = r[r.item.isin(top)]
    g = rng(3)
    rows = []
    cells = users.groupby(["gender", "age"]).groups
    pivots = {cell: r[r.user.isin(m)].pivot_table(index="user", columns="item", values="r") for cell, m in cells.items()}
    while len(rows) < PER_DATASET:
        a, b = g.choice(top, 2, replace=False)
        for (gender, age), piv in pivots.items():
            if a not in piv or b not in piv:
                continue
            both = piv[[a, b]].dropna()
            both = both[both[a] != both[b]]
            if len(both) < 25:
                continue
            share = float(np.mean(both[a] > both[b]))
            rows.append({"source": "taste", "question": "Which of these two films would they rate higher?",
                         "options": [movies.title[a], movies.title[b]], "pair": f"{a}-{b}",
                         "group": f"US moviegoers around 2000: {'women' if gender == 'F' else 'men'} aged {ages[age]}",
                         "dist": [share, 1 - share]})
    return rows[:PER_DATASET]


def build() -> None:
    rows = opinions() + norms() + taste()
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    with open(ROWS, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(pd.Series([r["source"] for r in rows]).value_counts().to_dict(), "->", ROWS)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 by question inside each dataset; taste questions are film pairs."""
    key = df.pair.fillna(df.question) if "pair" in df else df.question
    df = df.assign(qkey=df.source + "|" + key)
    keys = df.qkey.unique()
    test_keys = set(rng(0).choice(keys, len(keys) // 5, replace=False))
    held = df[df.qkey.isin(test_keys)]
    test = pd.concat([held[held.source == s].sample(min(TEST_PER_DATASET, (held.source == s).sum()), random_state=1)
                      for s in sorted(held.source.unique())])
    return df[~df.qkey.isin(test_keys)].sample(frac=1, random_state=0), test


def prompt(row) -> str:
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(row.options))
    return (f"Question put to {row.group}:\n{row.question}\n\nOptions:\n{opts}\n\n"
            "Which option would a typical member of this group choose? Answer with one letter.\nAnswer:")


def run(mode: str, rows_path: str) -> dict:
    """mode: 'prompted', 'specialist:<src>', 'transfer:<src>' (train on the others) or 'general'."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    import t6_global_opinions as t6
    t6.prompt = prompt  # same machinery as test 6, with groups instead of countries
    df = pd.read_json(rows_path, lines=True)
    df["dist"] = df.dist.apply(np.asarray)
    train, test = split(df)
    kind, _, src = mode.partition(":")
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(t6.MODEL)
    tok.padding_side = "left"
    ids = t6.letter_ids(tok)
    model = t6.load_model().to(t6.DEVICE)
    if kind != "prompted":
        pick = {"specialist": train.source == src, "transfer": train.source != src, "general": train.source.notna()}[kind]
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules="all-linear"))
        t6.train(model, tok, train[pick].head(int(t6.TRAIN_N)), ids)
        model = model.merge_and_unload()
    targets = [src] if kind in ("specialist", "transfer") else sorted(test.source.unique())
    return {t: t6.score(test[test.source == t].reset_index(drop=True),
                        t6.predict(model, tok, test[test.source == t].reset_index(drop=True), ids)) for t in targets}


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
