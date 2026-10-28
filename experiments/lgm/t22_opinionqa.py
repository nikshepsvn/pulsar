"""Test 22: an outside benchmark. OpinionQA-style rooms from Pew's American Trends Panel, built from the
per-respondent rows of the RiverDong/OpinionQA mirror's `test` split. None of these Pew ATP questions are in LGM's training data (GlobalOpinionQA is Pew Global
Attitudes and World Values Survey). Answers are unweighted counts per group, so the shares differ a
little from Pew's published, weighted toplines. Pew's terms allow research use, which is all this is.

Rooms: US adults by race, region, age, sex, education, party, ideology, income and religion, each with
at least 30 respondents on the question. Writes $LGM_DATA/opinionqa/rooms.jsonl.

Run: .venv/bin/python t22_opinionqa.py
     .venv/bin/python -m modal run modal_app.py::run_bench
     OPENROUTER_API_KEY=... .venv/bin/python t22_opinionqa.py frontier openai/gpt-6.1-terra,anthropic/claude-haiku-5.5
"""
import re

import numpy as np
import pandas as pd

from common import DATA

SOURCE = DATA / "opinionqa" / "rd_test.parquet"
OUT = DATA / "opinionqa" / "rooms.jsonl"
MIN_PEOPLE = 30
QUESTIONS = 300

# persona sentence -> (group phrase, captured value)
TRAITS = {
    "race": (r"Racially, the person is ([^.]+)\.", "US adults who are {}"),
    "region": (r"lives in the ([^.]+?) region\.", "US adults living in the {}"),
    "age": (r"is in the ([^.]+?) age group\.", "US adults aged {}"),
    "sex": (r"The person is (male|female)\.", "US {}"),
    "education": (r"highest level of education is ([^.]+)\.", "US adults whose education is: {}"),
    "party": (r"aligns with the ([^.]+?) party", "US adults who lean {}"),
    "ideology": (r"considers themselves ([^.]+)\.", "US adults who consider themselves {}"),
    "income": (r"earns ([^.]+?) per year\.", "US adults who earn {} a year"),
    "religion": (r"follows the ([^.]+?) religion", "US adults who are {}"),
}
SEX = {"male": "men", "female": "women"}


def parse(prompt: str) -> tuple[str, list[str], dict[str, str]]:
    question = re.search(r"<question>\n(.*?)\n</question>", prompt, re.S)[1].strip()
    choices = re.findall(r"\(([A-Z])\): (.*)", re.search(r"<choices>\n(.*?)\n</choices>", prompt, re.S)[1])
    persona = re.search(r"<persona>\n(.*?)\n</persona>", prompt, re.S)[1]
    traits = {}
    for name, (pattern, _) in TRAITS.items():
        if m := re.search(pattern, persona):
            value = m[1].strip()
            traits[name] = SEX.get(value, value)
    return question, [text.strip() for _, text in choices], traits


def build() -> pd.DataFrame:
    raw = pd.read_parquet(SOURCE)
    parsed = [parse(p) for p in raw.prompt]
    df = pd.DataFrame({"qid": raw.question_id, "answer": raw.answer.str.strip(),
                       "question": [p[0] for p in parsed], "options": [p[1] for p in parsed]})
    traits = pd.DataFrame([p[2] for p in parsed])
    df = pd.concat([df, traits], axis=1)
    # Drop "Refused" style options: the room's answer is over the real choices.
    rows = []
    for qid, q in df.groupby("qid"):
        options = q.options.iloc[0]
        letters = [chr(65 + i) for i, o in enumerate(options) if not re.match(r"(?i)refused|don't know", o)]
        if not 2 <= len(letters) <= 10:
            continue
        kept = [options[ord(l) - 65] for l in letters]
        q = q[q.answer.isin(letters)]
        for trait, (_, phrase) in TRAITS.items():
            for value, people in q.groupby(trait):
                if len(people) < MIN_PEOPLE or re.search(r"(?i)refused|^other$", value):
                    continue
                counts = people.answer.value_counts()
                dist = np.array([counts.get(l, 0) for l in letters], float)
                rows.append({"source": "opinionqa", "qid": qid, "question": q.question.iloc[0], "options": kept,
                             "group": phrase.format(value), "trait": trait, "people": len(people),
                             "dist": list(dist / dist.sum())})
    rooms = pd.DataFrame(rows)
    # A few hundred questions are plenty, and keep scoring fast: those with the most groups.
    top = rooms.groupby("qid").size().sort_values(ascending=False).index[:QUESTIONS]
    return rooms[rooms.qid.isin(top)].reset_index(drop=True)


if __name__ == "__main__" and __import__("sys").argv[1:2] != ["frontier"]:
    rooms = build()
    rooms.to_json(OUT, orient="records", lines=True)
    print(len(rooms), "rooms,", rooms.qid.nunique(), "questions,", rooms.group.nunique(), "groups ->", OUT)
    print(rooms.trait.value_counts().to_dict())


def score(rooms: pd.DataFrame, preds: list[np.ndarray]) -> dict:
    """Miss overall and per trait, and who-disagrees: per question and trait, the correlation across that
    trait's groups (e.g. the five income bands) of the predicted and real share choosing the first option."""
    import t6_global_opinions as t6
    r = rooms.assign(pred=preds, miss=[100 * t6.jsd(p, np.asarray(t)) for p, t in zip(preds, rooms.dist)],
                     p0=[p[0] for p in preds], t0=[t[0] for t in rooms.dist])
    corrs = {trait: [g.p0.corr(g.t0) for _, g in part.groupby("qid")
                     if len(g) >= 3 and g.t0.std() > 0.02 and g.p0.std() > 1e-6]
             for trait, part in r.groupby("trait")}
    return {"miss": round(float(r.miss.mean()), 3),
            "miss_by_trait": {k: round(float(v), 3) for k, v in r.groupby("trait").miss.mean().items()},
            "who_disagrees": round(float(np.nanmean([c for cs in corrs.values() for c in cs])), 3),
            "who_disagrees_by_trait": {k: round(float(np.nanmean(v)), 3) for k, v in corrs.items() if v},
            "rooms": len(r), "questions": int(r.qid.nunique())}


def run(rooms_path: str, adapter: str | None) -> dict:
    """Score the base model, with `adapter` (a saved LoRA) applied when given, on the OpinionQA rooms."""
    from transformers import AutoTokenizer
    import t6_global_opinions as t6
    import t15_scale as t15
    t6.prompt = t15.prompt
    rooms = pd.read_json(rooms_path, lines=True)
    rooms["dist"] = rooms.dist.apply(np.asarray)
    tok = AutoTokenizer.from_pretrained(t6.MODEL)
    tok.padding_side = "left"
    ids = t6.letter_ids(tok)
    model, trainer = t15.load_for_training()
    if adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        model = t15.add_lora(model, trainer)
        loaded = set_peft_model_state_dict(model, load_file(f"{adapter}/adapter_model.safetensors"))
        if loaded.unexpected_keys:  # a silent mismatch would score the untuned model under the adapter's name
            raise RuntimeError(f"{len(loaded.unexpected_keys)} adapter keys unmatched, e.g. {loaded.unexpected_keys[:2]}")
    preds = t6.predict(model, tok, rooms, ids)
    return {"model": t6.MODEL, "adapter": adapter, **score(rooms, preds)}


def frontier(model: str, rooms_path: str) -> dict:
    """A frontier model on the same rooms through OpenRouter. APIs don't expose option probabilities, so it
    writes percentages, the method of tests 12 and 13; unparsed answers count as uniform."""
    from concurrent.futures import ThreadPoolExecutor
    import t12_frontier as t12
    import t13_openrouter as t13
    rooms = pd.read_json(rooms_path, lines=True)
    rooms["dist"] = rooms.dist.apply(np.asarray)
    with ThreadPoolExecutor(32) as pool:
        replies = list(pool.map(lambda r: t13.complete(model, t12.ask(r) + t13.INSTRUCTION), [r for _, r in rooms.iterrows()]))
    preds, failed = [], 0
    for r, reply in zip(rooms.itertuples(), replies):
        p = t12.parse_percent(reply, len(r.options))
        failed += p is None
        preds.append(p if p is not None else np.full(len(r.options), 1 / len(r.options)))
    return {"model": model, "unparsed": failed, **score(rooms, preds)}


if __name__ == "__main__" and len(__import__("sys").argv) > 2 and __import__("sys").argv[1] == "frontier":
    import json
    from common import RESULTS
    out = RESULTS / "t22_opinionqa_frontier.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    for m in __import__("sys").argv[2].split(","):
        done[m] = frontier(m, str(OUT))
        out.write_text(json.dumps(done, indent=2))
        print(m, {k: done[m][k] for k in ("miss", "who_disagrees", "unparsed")}, flush=True)
