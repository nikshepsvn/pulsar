"""Test 19 data: three open datasets (all CC-BY-4.0) with per-rater demographics, for the weak spots.

  offense   D3CODE (Google, FAccT 2024): how offensive is this text, 4.3k raters in 21 countries; rooms
            by world region, gender and age (norms outside the US, which DICES lacks)
  hate      Measuring Hate Speech (UC Berkeley D-Lab): the 70 comments each rated by 240-815 US raters;
            rooms by race, gender, politics, religion, education (who disagrees, with big rooms)
  prefs     Community Alignment (Meta, 2025): which of four AI replies a rater prefers, raters in the
            US, France, Italy, Brazil and India; rooms by country, age, gender, politics (replies by group,
            which MultiPref's four unnamed annotators can't give)

20% of each dataset's questions are held out as new test sets. Writes $LGM_DATA/general/rows_v3.jsonl.

Run: .venv/bin/python t19_data.py
"""
import numpy as np
import pandas as pd

from common import DATA, rng

OUT = DATA / "general" / "rows_v3.jsonl"
OFFENSE_OPTIONS = ["Not offensive", "Somewhat offensive", "Very offensive"]


def rooms(ratings: pd.DataFrame, item: str, answer: str, options: list, columns: dict[str, str], minimum: int) -> list[dict]:
    """One row per (item, group) with at least `minimum` raters: the group's share for each option."""
    rows = []
    for col, phrase in columns.items():
        counts = ratings.groupby([item, col])[answer].value_counts().unstack(fill_value=0)
        for (key, value), c in counts.iterrows():
            dist = np.array([c.get(o, 0) for o in range(len(options))], float)
            if dist.sum() >= minimum and isinstance(value, str) and value:
                rows.append({"item": key, "group": phrase.format(value), "dist": list(dist / dist.sum())})
    return rows


HATE_OPTIONS = ["Not hate speech", "Unclear", "Hate speech"]
PREFS_OPTIONS = ["Reply A", "Reply B", "Reply C", "Reply D"]


def offense_raters() -> tuple[pd.DataFrame, dict[str, str]]:
    """One row per rating: the question as the model sees it, the answer index, and each rater's groups
    (the same frame feeds the rooms here and test 24's people model)."""
    root = DATA / "d3code"
    items = pd.read_csv(root / "d3-items.csv").set_index("item_id")
    r = pd.read_csv(root / "d3-ratings.csv").merge(pd.read_csv(root / "d3-raters.csv"), on="rater_id")
    r = r[r.rating_raw >= 0].copy()  # -1: the rater didn't understand the text
    r["answer"] = r.rating_raw.map({0: 0, 1: 1, 2: 1, 3: 2, 4: 2})
    r["Gender"] = r.Gender.map({"Man": "men", "Woman": "women"})
    r["question"] = [f"How offensive is this online comment?\n\n\"{str(items.text[i])[:600]}\"" for i in r.item_id]
    return r, {"Region": "adults in the {} region", "Gender": "{} worldwide", "Age": "adults aged {} worldwide"}


def hate_raters() -> tuple[pd.DataFrame, dict[str, str]]:
    m = pd.read_parquet(DATA / "mhs" / "mhs.parquet")
    n = m.groupby("comment_id").size()
    m = m[m.comment_id.isin(n[n >= 200].index)].copy()
    m["answer"] = m.hatespeech.astype(int)  # 0 no, 1 unclear, 2 yes
    race = [c for c in m.columns if c.startswith("annotator_race_")]
    m["race"] = np.where(m[race].sum(axis=1) == 1, m[race].idxmax(axis=1).str.replace("annotator_race_", ""), None)
    m["race"] = m.race.map({"white": "White", "black": "Black", "asian": "Asian", "latinx": "Latinx"})
    m["ideology"] = m.annotator_ideology.str.replace("extremeley", "extremely").str.replace("_", " ")
    m.loc[m.ideology == "no opinion", "ideology"] = None
    m["gender"] = m.annotator_gender.map({"female": "women", "male": "men"})
    m["age"] = pd.cut(m.annotator_age, [17, 29, 44, 59, 120], labels=["18-29", "30-44", "45-59", "60+"]).astype(str)
    relig = [c for c in m.columns if c.startswith("annotator_religion_")]
    m["religion"] = np.where(m[relig].sum(axis=1) == 1, m[relig].idxmax(axis=1).str.replace("annotator_religion_", ""), None)
    m["religion"] = m.religion.map({"christian": "Christian", "atheist": "atheist", "nothing": "non-religious",
                                    "jewish": "Jewish", "muslim": "Muslim"})
    m["educ"] = m.annotator_educ.map({"college_grad_ba": "a bachelor's degree", "high_school_grad": "a high-school diploma",
                                      "masters": "a master's degree", "some_college": "some college"})
    texts = m.groupby("comment_id").text.first()
    m["question"] = [f"Is this social media comment hate speech?\n\n\"{str(texts[i])[:600]}\"" for i in m.comment_id]
    m["rater_id"] = m.annotator_id
    return m, {"race": "US adults who are {}", "gender": "US {}", "ideology": "US adults who call themselves {}",
               "age": "US adults aged {}", "religion": "US adults who are {}", "educ": "US adults with {}"}


def prefs_raters() -> tuple[pd.DataFrame, dict[str, str]]:
    """First turns whose four replies were shown unchanged to many raters, so their choices can be pooled."""
    c = pd.read_csv(DATA / "community" / "community_alignment.csv", low_memory=False,
                    usecols=["annotator_id", "first_turn_prompt", "first_turn_response_a", "first_turn_response_b",
                             "first_turn_response_c", "first_turn_response_d", "first_turn_preferred_response",
                             "is_pregenerated_first_prompt", "annotator_age", "annotator_gender", "annotator_political",
                             "annotator_country"])
    c = c[c.is_pregenerated_first_prompt.astype(str) == "True"].dropna(subset=["first_turn_preferred_response"])
    letters = list("abcd")
    c["answer"] = c.first_turn_preferred_response.str.strip().str.lower().str[-1].map({l: i for i, l in enumerate(letters)})
    c = c.dropna(subset=["answer"]).copy()
    c["answer"] = c.answer.astype(int)
    reply_cols = [f"first_turn_response_{l}" for l in letters]
    c["country"] = c.annotator_country.str.title().replace({"Usa": "the US", "Us": "the US", "United States": "the US"})
    c["gender"] = c.annotator_gender.map({"male": "men", "female": "women"})
    c["annotator_political"] = c.annotator_political.map({
        "Middle-of-the-road, centrist": "centrist", "Somewhat left-leaning": "somewhat left-leaning",
        "Very left-leaning": "very left-leaning", "Somewhat right-leaning": "somewhat right-leaning",
        "Very right-leaning": "very right-leaning", "I don't think of myself in this way": "outside left and right"})
    replies = ["\n\n".join(f"Reply {l.upper()}: {str(r[col])[:350]}" for l, col in zip(letters, reply_cols)) for _, r in c.iterrows()]
    c["question"] = [f"Prompt: {str(p)[:400]}\n\n{rs}\n\nWhich reply is best?" for p, rs in zip(c.first_turn_prompt, replies)]
    c["rater_id"] = c.annotator_id
    # Rooms pool raters by the exact prompt and replies; two items can share the truncated text.
    c["item"] = pd.util.hash_pandas_object(c[["first_turn_prompt", *reply_cols]], index=False)
    return c, {"country": "adults in {}", "annotator_age": "adults aged {}", "gender": "{}",
               "annotator_political": "adults whose politics are: {}"}


def as_rows(source: str, raters: pd.DataFrame, cols: dict[str, str], options: list[str], minimum: int) -> list[dict]:
    item = "item" if "item" in raters else "question"
    text = raters.drop_duplicates(item).set_index(item).question
    return [{"source": source, "question": text[r["item"]], "options": options, "group": r["group"], "dist": r["dist"]}
            for r in rooms(raters, item, "answer", options, cols, minimum)]


def offense() -> list[dict]:
    return as_rows("offense", *offense_raters(), OFFENSE_OPTIONS, 8)


def hate() -> list[dict]:
    return as_rows("hate", *hate_raters(), HATE_OPTIONS, 25)


def prefs() -> list[dict]:
    return as_rows("prefs", *prefs_raters(), PREFS_OPTIONS, 8)


def main() -> None:
    df = pd.DataFrame(offense() + hate() + prefs())
    df["qkey"] = df.source + "|" + df.question
    g = rng(9)
    test = set()
    for src in df.source.unique():
        keys = df[df.source == src].qkey.unique()
        test |= set(g.choice(keys, max(1, len(keys) // 5), replace=False))
    df["split"] = np.where(df.qkey.isin(test), "test", "train")
    df.to_json(OUT, orient="records", lines=True)
    print(df.groupby(["source", "split"]).size().unstack(fill_value=0), "\n", df.groupby("source").qkey.nunique(), "->", OUT)


if __name__ == "__main__":
    main()
