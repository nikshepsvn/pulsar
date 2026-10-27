"""Test 15: more data and a newer model, scored on test 10's frozen benchmark.

Trains on rows_v2.jsonl (t14_data.py), balanced per domain, and scores on
  frozen  test 10's held-out questions (opinions, norms, taste), the same rows GPT-6.1 Terra,
          Claude Haiku 5.5 and DeepSeek were scored on, so the comparison stays direct;
  new     held-out questions of the two new domains (decisions, replies).

Run: .venv/bin/python -m modal run modal_app.py::run_scale
"""
import numpy as np
import pandas as pd

PER_DOMAIN = {"opinions": 8000, "norms": 6000, "taste": 5000, "replies": 4000, "decisions": 965}
NEW_TEST_PER_DOMAIN = 500


def load(rows_v1: str, rows_v2: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import t10_general as t10
    v1 = pd.read_json(rows_v1, lines=True)
    _, frozen = t10.split(v1)
    v2 = pd.read_json(rows_v2, lines=True)
    train = pd.concat([v2[(v2.source == s) & (v2.split == "train")].sample(frac=1, random_state=0).head(n)
                       for s, n in PER_DOMAIN.items()]).sample(frac=1, random_state=1)
    new = pd.concat([v2[(v2.source == s) & (v2.split == "test")].sample(frac=1, random_state=2).head(NEW_TEST_PER_DOMAIN)
                     for s in ("decisions", "replies")])
    for d in (frozen, train, new):
        d["dist"] = d.dist.apply(np.asarray)
    return train.reset_index(drop=True), frozen, new


def score_all(model, tok, ids, frozen: pd.DataFrame, new: pd.DataFrame) -> dict:
    import t6_global_opinions as t6
    out = {}
    for name, d in (("frozen", frozen), ("new", new)):
        for src in sorted(d.source.unique()):
            part = d[d.source == src].reset_index(drop=True)
            out[f"{name}:{src}"] = t6.score(part, t6.predict(model, tok, part, ids))
    return out


def run(rows_v1: str, rows_v2: str) -> dict:
    import time
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    import t6_global_opinions as t6
    import t10_general as t10
    t6.prompt = t10.prompt
    train, frozen, new = load(rows_v1, rows_v2)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(t6.MODEL)
    tok.padding_side = "left"
    ids = t6.letter_ids(tok)
    model = t6.load_model().to(t6.DEVICE)
    result = {"model": t6.MODEL, "train_rows": len(train), "train_by_domain": train.source.value_counts().to_dict(),
              "prompted": score_all(model, tok, ids, frozen, new)}
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules="all-linear"))
    t0 = time.time()
    losses = t6.train(model, tok, train, ids)
    result["train_minutes"] = round((time.time() - t0) / 60, 1)
    result["loss_first_last_200"] = [round(float(np.mean(losses[:200])), 4), round(float(np.mean(losses[-200:])), 4)]
    model = model.merge_and_unload()
    result["fine_tuned"] = score_all(model, tok, ids, frozen, new)
    return result
