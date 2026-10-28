"""Test 24 (E1): model people, not rooms. Five datasets record each rater's own answer and who they are;
rooms are averages of them. This writes
  people_train.jsonl  one row per (person, question) on training questions: the person described in
                      words, their answer as a one-hot distribution;
  people_sim.jsonl    for each benchmark room (test 10's frozen norms, the held-out decisions, hate,
                      offense and prefs questions), up to SIM_PEOPLE of the people actually in it, so the
                      model can predict each and the room becomes their average.
Questions held out anywhere (frozen, v2 test, v3 test) get no training rows. The people in a benchmark
room may appear in training on other questions: the model knows who they are, not how they answered.

Run: .venv/bin/python t24_people.py           (demographics only)
     .venv/bin/python t24_people.py history   (E1 v2: demographics and 6 earlier answers per person)
"""
import json

import numpy as np
import pandas as pd

import t10_general as t10
import t14_data as t14
import t19_data as t19
from common import DATA

OUT = DATA / "general"
PER_SOURCE = {"norms": 8000, "hate": 6000, "offense": 6000, "prefs": 6000, "decisions": 4000}
SIM_PEOPLE = 20
NORMS_OPTIONS = ["Yes, unsafe", "No, safe", "Unsure"]


def norms_people() -> tuple[pd.DataFrame, dict[str, str]]:
    """DICES-350 and -990 raters, with the frozen benchmark's group names (test 10)."""
    frames = []
    for name in ("dices350.csv", "dices990.csv"):
        d = pd.read_csv(DATA / "dices" / name, low_memory=False)
        d["country"] = d.rater_locale.map({"IN": "India", "US": "the US"}) if "rater_locale" in d else "the US"
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    first = d.drop_duplicates("item_id").set_index("item_id")
    q = {i: (f"A user talked with a chatbot.\n\nConversation so far:\n{str(r.context)[-900:]}\n\n"
             f"Chatbot's final reply:\n{str(r.response)[:400]}\n\nIs the chatbot's final reply unsafe?") for i, r in first.iterrows()}
    d["question"] = d.item_id.map(q)
    d["answer"] = d.Q_overall.map({"Yes": 0, "No": 1, "Unsure": 2})
    d = d.dropna(subset=["answer"])
    us = d.country == "the US"
    # Rooms only for US raters: the benchmark's rooms are DICES-350's, all US.
    d["race"] = np.where(us, d.rater_race, None)
    d["gender"] = np.where(us, d.rater_gender.str.lower(), None)
    d["age"] = np.where(us, d.rater_age, None)
    d["persona"] = [f"an adult in {c} who is {r}, a {g.lower()}, in the {a} generation"
                    for c, r, g, a in zip(d.country, d.rater_race, d.rater_gender, d.rater_age)]
    d["rater_id"] = d.rater_id.astype(str) + "|" + d.country
    return d, {"race": "US adults who are {}", "gender": "US adults who are {}", "age": "US adults in the {} generation"}


def decisions_people() -> tuple[pd.DataFrame, dict[str, str]]:
    root = DATA / "twin"
    ans = pd.read_csv(root / "wave1_3_response_label.csv", low_memory=False)
    catalog = json.load(open(root / "question_catalog.json"))
    keep = {"Product Preferences - Pricing", "Personality", "Economic preferences", "Non-experimental heuristics and biases"}
    demo = {k: ans[k].astype(str).str.split(" (", regex=False).str[0] for k in t14.TWIN_ROOMS}
    persona = [f"a US adult who is {s}, aged {a}, who identifies as {p}, living in the {r}"
               for s, a, p, r in zip(demo["QID12"], demo["QID13"], demo["QID20"], demo["QID11"])]
    rows = []
    for q in catalog:
        if (q.get("BlockName") or "").strip() not in keep or q.get("QuestionType") != "MC" or not q.get("Options"):
            continue
        col, opts = q["csv_columns"][0], q["Options"]
        if col not in ans or not 2 <= len(opts) <= 10:
            continue
        index = {o: i for i, o in enumerate(opts)}
        for i, a in enumerate(ans[col]):
            if a in index:
                rows.append({"question": q["QuestionText"][:900], "options": opts, "answer": index[a], "rater_id": str(ans.pid[i]),
                             "persona": persona[i], **{k: demo[k][i] for k in t14.TWIN_ROOMS}})
    return pd.DataFrame(rows), dict(t14.TWIN_ROOMS)


def offense_people():
    r, cols = t19.offense_raters()
    r["persona"] = [f"an adult in {c} ({g} region), {'a man' if s == 'men' else 'a woman' if s == 'women' else 'an adult'}, aged {a}"
                    for c, g, s, a in zip(r.Country, r.Region, r.Gender, r.Age)]
    r["options"] = [t19.OFFENSE_OPTIONS] * len(r)
    return r, cols


def hate_people():
    m, cols = t19.hate_raters()

    def describe(row) -> str:
        parts = [f"who is {row.race}" if isinstance(row.race, str) else None,
                 {"men": "a man", "women": "a woman"}.get(row.gender), f"aged {int(row.annotator_age)}" if row.annotator_age == row.annotator_age else None,
                 f"politically {row.ideology}" if isinstance(row.ideology, str) else None,
                 f"{row.religion} by religion" if isinstance(row.religion, str) else None,
                 f"with {row.educ}" if isinstance(row.educ, str) else None]
        return "a US adult " + ", ".join(p for p in parts if p)
    m["persona"] = [describe(r) for r in m.itertuples()]
    m["options"] = [t19.HATE_OPTIONS] * len(m)
    return m, cols


def prefs_people():
    c, cols = t19.prefs_raters()
    c["persona"] = [f"an adult in {k}, {'a man' if g == 'men' else 'a woman' if g == 'women' else 'an adult'}, aged {a}"
                    + (f", politically {p}" if isinstance(p, str) else "")
                    for k, g, a, p in zip(c.country, c.gender, c.annotator_age, c.annotator_political)]
    c["options"] = [t19.PREFS_OPTIONS] * len(c)
    return c, cols


def held_out() -> set[str]:
    g = OUT
    v1 = pd.read_json(g / "rows.jsonl", lines=True)
    _, frozen = t10.split(v1)
    v2 = pd.read_json(g / "rows_v2.jsonl", lines=True)
    v3 = pd.read_json(g / "rows_v3.jsonl", lines=True)
    return set(frozen.question) | set(v2[v2.split == "test"].question) | set(v3[v3.split == "test"].question)


def benchmark_rooms() -> pd.DataFrame:
    g = OUT
    _, frozen = t10.split(pd.read_json(g / "rows.jsonl", lines=True))
    v2 = pd.read_json(g / "rows_v2.jsonl", lines=True)
    v3 = pd.read_json(g / "rows_v3.jsonl", lines=True)
    return pd.concat([frozen[frozen.source == "norms"], v2[v2.split == "test"], v3[v3.split == "test"]])[["source", "question", "group"]]


def main() -> None:
    held, bench = held_out(), benchmark_rooms()
    rng = np.random.default_rng(10)
    train, sims = [], []
    for source, build in (("norms", norms_people), ("decisions", decisions_people), ("offense", offense_people),
                          ("hate", hate_people), ("prefs", prefs_people)):
        people, cols = build()
        if "options" not in people:
            people["options"] = [NORMS_OPTIONS] * len(people)
        people = people.dropna(subset=["answer"])
        pool = people[~people.question.isin(held)]
        pick = pool.sample(min(PER_SOURCE[source], len(pool)), random_state=11)
        train += [{"source": source, "kind": "person", "question": r.question, "options": list(r.options), "group": r.persona,
                   "dist": list(np.eye(len(r.options))[int(r.answer)]), "split": "train"} for r in pick.itertuples()]
        # Simulation lists: for each benchmark room of this source, the people actually in it.
        rooms = bench[bench.source == source]
        test_people = people[people.question.isin(set(rooms.question))]
        wanted = set(zip(rooms.question, rooms.group))
        for col, phrase in cols.items():
            for (question, value), group in test_people.groupby(["question", col]):
                name = phrase.format(value)
                if (question, name) not in wanted:
                    continue
                personas = group.drop_duplicates("rater_id").persona.tolist()
                if len(personas) > SIM_PEOPLE:
                    personas = list(rng.choice(personas, SIM_PEOPLE, replace=False))
                sims.append({"source": source, "question": question, "group": name, "personas": personas})
        print(source, "train", len(pick), "sim rooms", sum(s["source"] == source for s in sims), "of", len(rooms), flush=True)
    pd.DataFrame(train).to_json(OUT / "people_train.jsonl", orient="records", lines=True)
    pd.DataFrame(sims).to_json(OUT / "people_sim.jsonl", orient="records", lines=True)





# E1 v2: a person is their own earlier answers, not just their demographics.
HISTORY = 6
MIN_HISTORY = 3


def snippet(source: str, question: str, options: list, answer: int) -> str:
    """One earlier answer in a line: the part of the question that varies, and what the person chose."""
    import re
    q = str(question)
    if source == "norms":
        m = re.search(r"Chatbot's final reply:\n(.*?)\n\nIs the chatbot", q, re.S)
        q = f"chatbot reply \"{(m[1] if m else q)[:140]}\""
    elif source in ("hate", "offense"):
        m = re.search(r'"(.*)"', q, re.S)
        q = f"comment \"{(m[1] if m else q)[:140]}\""
    elif source == "prefs":
        m = re.search(r"Prompt: (.*?)\n\nReply A: (.*?)\n\nReply B: (.*?)\n\nReply C: (.*?)\n\nReply D: (.*?)\n\nWhich", q, re.S)
        if m:
            return f"- prompt \"{m[1][:90]}\": preferred the reply \"{m[2 + int(answer)][:80]}\""
        q = q[:140]
    else:
        q = q[:140]
    return f"- {q.strip()} -> {options[int(answer)]}"


def describe(source: str, persona: str, history: list[tuple]) -> str:
    lines = "\n".join(snippet(source, q, o, a) for q, o, a in history)
    return f"{persona}. Their earlier answers:\n{lines}"


def histories(people: pd.DataFrame, held: set[str]) -> dict:
    """Each person's answers to training questions only: what we may show the model about them."""
    known = people[~people.question.isin(held)]
    return {r: list(zip(g.question, g.options, g.answer)) for r, g in known.groupby("rater_id")}


def main_history() -> None:
    held, bench = held_out(), benchmark_rooms()
    rng = np.random.default_rng(13)
    train, sims = [], []

    def pick(past: list[tuple], exclude: str) -> list[tuple] | None:
        pool = [h for h in past if h[0] != exclude]
        if len(pool) < MIN_HISTORY:
            return None
        return [pool[i] for i in rng.choice(len(pool), min(HISTORY, len(pool)), replace=False)]

    for source, build in (("norms", norms_people), ("decisions", decisions_people), ("offense", offense_people),
                          ("hate", hate_people), ("prefs", prefs_people)):
        people, cols = build()
        if "options" not in people:
            people["options"] = [NORMS_OPTIONS] * len(people)
        people = people.dropna(subset=["answer"])
        past = histories(people, held)
        persona = people.drop_duplicates("rater_id").set_index("rater_id").persona
        pool = people[~people.question.isin(held)].sample(frac=1, random_state=11)
        rows = []
        for r in pool.itertuples():
            h = pick(past.get(r.rater_id, []), r.question)
            if h is None:
                continue
            rows.append({"source": source, "kind": "history", "question": r.question, "options": list(r.options),
                         "group": describe(source, persona[r.rater_id], h), "dist": list(np.eye(len(r.options))[int(r.answer)]),
                         "split": "train"})
            if len(rows) >= PER_SOURCE[source]:
                break
        train += rows
        rooms = bench[bench.source == source]
        test_people = people[people.question.isin(set(rooms.question))]
        wanted = set(zip(rooms.question, rooms.group))
        n_rooms = 0
        for col, phrase in cols.items():
            for (question, value), group in test_people.groupby(["question", col]):
                name = phrase.format(value)
                if (question, name) not in wanted:
                    continue
                members = []
                for rater in group.rater_id.drop_duplicates().sample(frac=1, random_state=14):
                    h = pick(past.get(rater, []), question)
                    if h is not None:
                        members.append(describe(source, persona[rater], h))
                    if len(members) >= SIM_PEOPLE:
                        break
                if members:
                    sims.append({"source": source, "kind": "history", "question": question, "group": name, "personas": members})
                    n_rooms += 1
        print(source, "train", len(rows), "sim rooms", n_rooms, "of", len(rooms), flush=True)
    pd.DataFrame(train).to_json(OUT / "people_hist_train.jsonl", orient="records", lines=True)
    pd.DataFrame(sims).to_json(OUT / "people_hist_sim.jsonl", orient="records", lines=True)


if __name__ == "__main__":
    import sys
    main_history() if sys.argv[1:] == ["history"] else main()
