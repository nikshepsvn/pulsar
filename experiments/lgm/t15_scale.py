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


TAG = os.environ.get("LGM_TAG") or os.environ.get("LGM_MODEL", "").split("/")[-1]  # prefixes log lines when several runs share one log
SMOKE = bool(os.environ.get("LGM_SMOKE"))  # tiny sizes, to check the whole path in a few minutes
if SMOKE:
    PER_DOMAIN = {k: 16 for k in PER_DOMAIN}
    NEW_TEST_PER_DOMAIN = 12


# Test 17. The frozen benchmark names norms groups "US adults who are White"; rows_v2 says "White adults"
# and shares none of its 13 group names with it, so the model never learned the names it is tested on.
# Each training row gets one of several wordings of its group, the benchmark's among them, which also
# teaches that differently worded descriptions of one group are the same group.
GROUP_TEMPLATES = {
    "race": ["{x} adults", "US adults who are {x}", "adults who are {x}", "people who are {x}"],
    "gender": ["adults who are {x}", "US adults who are {x}", "people who are {x}"],
    "age": ["adults in the {x} generation", "US adults in the {x} generation", "people in the {x} generation"],
}


def reword_group(group: str, seed: int) -> str:
    import re
    if m := re.fullmatch(r"adults in the (.+) generation", group):
        kind, x = "age", m[1]
    elif m := re.fullmatch(r"adults who are (.+)", group):
        kind, x = "gender", m[1].lower()
    elif m := re.fullmatch(r"(.+) adults", group):
        kind, x = "race", m[1]
    else:
        return group  # "adults in India", "adults in the US": countries keep their wording
    options = GROUP_TEMPLATES[kind]
    return options[seed % len(options)].format(x=x)


def load(rows_v1: str, rows_v2: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import t10_general as t10
    v1 = pd.read_json(rows_v1, lines=True)
    _, frozen = t10.split(v1)
    v2 = pd.read_json(rows_v2, lines=True)
    if os.environ.get("LGM_NORMS_US_ONLY"):
        # DICES-990's demographic groups pool raters from India and the US, so its "Asian adults" are mostly
        # Indian raters while the benchmark's (DICES-350, US raters) are Asian Americans: same name, different
        # people. Keep its India/US country rows, and demographic rows only from DICES-350's questions.
        dices350 = set(v1[v1.source == "norms"].question)
        country = v2.group.isin(["adults in India", "adults in the US"])
        v2 = v2[(v2.source != "norms") | v2.question.isin(dices350) | country]
    per_domain = {**PER_DOMAIN, "norms": int(os.environ.get("LGM_NORMS_N", PER_DOMAIN["norms"]))}
    train = pd.concat([v2[(v2.source == s) & (v2.split == "train")].sample(frac=1, random_state=0).head(n)
                       for s, n in per_domain.items()]).sample(frac=1, random_state=1)
    if os.environ.get("LGM_GROUP_AUG"):
        train["group"] = [reword_group(g, i) if src == "norms" else g for i, (g, src) in enumerate(zip(train.group, train.source))]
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
        full = {src: t6.score(part.reset_index(drop=True), t6.predict(model, tok, part.reset_index(drop=True), ids))
                for src, part in sample.groupby("source")}
        scores = {src: v["one_minus_jsd"] for src, v in full.items()}
        model.train()
        point = {"step": step, "rows_seen": step * t6.BATCH, "loss": round(float(np.mean(losses[-200:])), 4),
                 "miss": {s: round(100 * (1 - v), 2) for s, v in scores.items()},
                 "split": {s: v["country_split_corr"] for s, v in full.items() if s in ("norms", "opinions")}}
        curve.append(point)
        print(f"[{TAG}] checkpoint {step}: {point['miss']} who-disagrees {point['split']}", flush=True)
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


def question_batches(df: pd.DataFrame, size: int) -> list[pd.DataFrame]:
    """Batches that keep a question's groups together, so the loss can see how they differ."""
    chunks = [g.iloc[i:i + size] for _, g in df.groupby(df.source + "|" + df.question, sort=False) for i in range(0, len(g), size)]
    order = np.random.default_rng(1).permutation(len(chunks))
    batches, current = [], []
    for k in order:
        if current and sum(len(c) for c in current) + len(chunks[k]) > size:
            batches.append(pd.concat(current))
            current = []
        current.append(chunks[k])
    return batches + ([pd.concat(current)] if current else [])


def train_grouped(model, tok, df, ids, on_step, weight: float) -> list[float]:
    """Soft-label cross-entropy plus a who-disagrees term: for each question in the batch, the squared
    gap between predicted and real deviations of each group from the question's mean answer."""
    import torch
    import t6_global_opinions as t6
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t6.LR)
    batches, losses = question_batches(df, t6.BATCH), []
    for batch in batches:
        rows = [r for _, r in batch.iterrows()]
        lps = t6.option_logprobs(model, tok, rows, ids)
        targets = [torch.tensor(r.dist, dtype=lp.dtype, device=t6.DEVICE) for r, lp in zip(rows, lps)]
        ce = torch.stack([-(t * lp).sum() for t, lp in zip(targets, lps)]).mean()
        contrast = []
        for _, idx in batch.reset_index(drop=True).groupby("question").groups.items():
            if len(idx) < 2:
                continue
            p = torch.stack([lps[i].exp() for i in idx])
            t = torch.stack([targets[i] for i in idx])
            contrast.append((((p - p.mean(0)) - (t - t.mean(0))) ** 2).sum(1).mean())
        loss = ce + weight * torch.stack(contrast).mean() if contrast else ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(ce.detach()))
        on_step(len(losses), len(batches), losses)
    return losses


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
    weight = float(os.environ.get("LGM_CONTRAST", 0))
    losses = train_grouped(model, tok, train, ids, hook, weight) if weight else t6.train(model, tok, train, ids, hook)
    result["contrast_weight"] = weight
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
