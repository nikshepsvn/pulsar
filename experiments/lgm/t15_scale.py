"""Test 15: more data and a newer model, scored on test 10's frozen benchmark.

Trains on rows_v2.jsonl (t14_data.py), balanced per domain, and scores on
  frozen  test 10's held-out questions (opinions, norms, taste), the same rows GPT-6.1 Terra,
          Claude Haiku 5.5 and DeepSeek were scored on, so the comparison stays direct;
  new     held-out questions of the two new domains (decisions, replies).

Run: .venv/bin/python -m modal run modal_app.py::run_scale
"""
import os

import numpy as np
import pandas as pd

PER_DOMAIN = {"opinions": 8000, "norms": 6000, "taste": 5000, "replies": 4000, "decisions": 965}
NEW_TEST_PER_DOMAIN = 500


TAG = os.environ.get("LGM_MODEL", "").split("/")[-1]  # prefixes log lines when several runs share one log
SMOKE = bool(os.environ.get("LGM_SMOKE"))  # tiny sizes, to check the whole path in a few minutes
if SMOKE:
    PER_DOMAIN = {k: 16 for k in PER_DOMAIN}
    NEW_TEST_PER_DOMAIN = 12


def load(rows_v1: str, rows_v2: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import t10_general as t10
    v1 = pd.read_json(rows_v1, lines=True)
    _, frozen = t10.split(v1)
    v2 = pd.read_json(rows_v2, lines=True)
    train = pd.concat([v2[(v2.source == s) & (v2.split == "train")].sample(frac=1, random_state=0).head(n)
                       for s, n in PER_DOMAIN.items()]).sample(frac=1, random_state=1)
    new = pd.concat([v2[(v2.source == s) & (v2.split == "test")].sample(frac=1, random_state=2).head(NEW_TEST_PER_DOMAIN)
                     for s in ("decisions", "replies")])
    if SMOKE:
        frozen = frozen.groupby("source").head(12)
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


CURVE_SAMPLE = 6 if SMOKE else 300  # benchmark questions per domain scored at each checkpoint
EVERY = 4 if SMOKE else int(os.environ.get("LGM_EVERY", 1000))  # steps between checkpoints


def sample_for_curve(frozen: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    parts = [d[d.source == s].sample(min(CURVE_SAMPLE, (d.source == s).sum()), random_state=3)
             for d in (frozen, new) for s in sorted(d.source.unique())]
    return pd.concat(parts).reset_index(drop=True)


def checkpointer(save_dir, model, tok, ids, sample: pd.DataFrame, commit, started: float):
    """Progress every 100 steps; every 1,000 a saved adapter, a score on the fixed sample, and a commit,
    so the run is visible, its learning curve readable while it trains, and a crash loses one segment."""
    import json
    import time
    import t6_global_opinions as t6
    curve = []

    def on_step(step: int, total: int, losses: list[float]) -> None:
        if step % 100 == 0 or step == total:
            rate = step / max(time.time() - started, 1e-6)
            print(f"[{TAG}] step {step}/{total} · loss {np.mean(losses[-100:]):.4f} · eta {(total - step) / rate / 60:.0f} min", flush=True)
        if step % EVERY and step != total:
            return
        model.eval()
        scores = {src: t6.score(part.reset_index(drop=True), t6.predict(model, tok, part.reset_index(drop=True), ids))["one_minus_jsd"]
                  for src, part in sample.groupby("source")}
        model.train()
        point = {"step": step, "rows_seen": step * t6.BATCH, "loss": round(float(np.mean(losses[-200:])), 4),
                 "miss": {s: round(100 * (1 - v), 2) for s, v in scores.items()}}
        curve.append(point)
        print(f"[{TAG}] checkpoint {step}: {point['miss']}", flush=True)
        if save_dir:
            model.save_pretrained(f"{save_dir}/step-{step}")
            with open(f"{save_dir}/curve.json", "w") as f:
                json.dump(curve, f, indent=1)
            commit()
    on_step.curve = curve
    return on_step


LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05)
UNSLOTH_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_for_training():
    """Unsloth's patched kernels when it supports the model (about 2x faster), plain transformers otherwise."""
    import t6_global_opinions as t6
    if os.environ.get("LGM_UNSLOTH"):
        try:
            from unsloth import FastModel
            model, _ = FastModel.from_pretrained(t6.MODEL, max_seq_length=1024, load_in_4bit=False, load_in_16bit=True)
            return model, "unsloth"
        except Exception as e:  # unsupported architecture: fall back rather than lose the run
            print(f"unsloth unavailable for {t6.MODEL}: {e!r}; using transformers", flush=True)
    return t6.load_model().to(t6.DEVICE), "transformers"


def add_lora(model, trainer: str):
    if trainer == "unsloth":
        from unsloth import FastModel
        return FastModel.get_peft_model(model, target_modules=UNSLOTH_TARGETS, bias="none",
                                        use_gradient_checkpointing="unsloth", random_state=0, **LORA)
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear", **LORA))


def run(rows_v1: str, rows_v2: str, save_dir: str | None = None, commit=lambda: None) -> dict:
    import time
    import torch
    from transformers import AutoTokenizer
    import t6_global_opinions as t6
    import t10_general as t10
    t6.prompt = t10.prompt
    train, frozen, new = load(rows_v1, rows_v2)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(t6.MODEL, trust_remote_code=t6.REMOTE_CODE)
    tok.padding_side = "left"
    ids = t6.letter_ids(tok)
    model, trainer = load_for_training()
    result = {"model": t6.MODEL, "trainer": trainer, "lr": t6.LR, "batch": t6.BATCH, "train_rows": len(train),
              "train_by_domain": train.source.value_counts().to_dict(), "prompted": score_all(model, tok, ids, frozen, new)}
    model = add_lora(model, trainer)
    t0 = time.time()
    print(f"[{TAG}] prompted scores done: {result['prompted']}; training {len(train)} rows", flush=True)
    hook = checkpointer(save_dir, model, tok, ids, sample_for_curve(frozen, new), commit, t0)
    losses = t6.train(model, tok, train, ids, hook)
    result["curve"] = hook.curve
    result["train_minutes"] = round((time.time() - t0) / 60, 1)
    result["loss_first_last_200"] = [round(float(np.mean(losses[:200])), 4), round(float(np.mean(losses[-200:])), 4)]
    if save_dir:
        model.save_pretrained(f"{save_dir}/final")
        commit()
        result["adapter"] = f"{save_dir}/final"
    model = model.merge_and_unload()
    result["fine_tuned"] = score_all(model, tok, ids, frozen, new)
    return result
