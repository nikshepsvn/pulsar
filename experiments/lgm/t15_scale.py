"""Test 15: more data and a newer model, scored on test 10's frozen benchmark.

Trains on rows_v2.jsonl (t14_data.py), balanced per domain, and scores on
  frozen  test 10's held-out questions (opinions, norms, taste), the same rows GPT-6.1 Terra,
          Claude Haiku 5.5 and DeepSeek were scored on, so the comparison stays direct;
  new     held-out questions of the two new domains (decisions, replies).

Test 18 adds, behind LGM_* flags: DICES-990 rooms split by rater country, a warmup + cosine schedule,
LoRA rank, more reply rows, known-group anchors in the prompt, and a validation split that picks the
checkpoint (or an average of the last three) and fits a temperature per domain.

Run: .venv/bin/python -m modal run modal_app.py::run_scale
     .venv/bin/python -m modal run modal_app.py::run_sweep
"""
import os

import numpy as np
import pandas as pd

PER_DOMAIN = {"opinions": 8000, "norms": 6000, "taste": 5000, "replies": 4000, "decisions": 965}
NEW_TEST_PER_DOMAIN = 500


TAG = os.environ.get("LGM_TAG") or os.environ.get("LGM_MODEL", "").split("/")[-1]  # prefixes log lines when several runs share one log
SEED = int(os.environ.get("LGM_SEED", 0))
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


def load(rows_v1: str, rows_v2: str, rows_locale: str | None = None, rows_v3: str | None = None) -> tuple[pd.DataFrame, ...]:
    import t10_general as t10
    v1 = pd.read_json(rows_v1, lines=True)
    _, frozen = t10.split(v1)
    v2 = pd.read_json(rows_v2, lines=True)
    relabel = bool(os.environ.get("LGM_NORMS_RELABEL"))
    if os.environ.get("LGM_NORMS_US_ONLY") or relabel:
        # DICES-990's demographic groups pool raters from India and the US, so its "Asian adults" are mostly
        # Indian raters while the benchmark's (DICES-350, US raters) are Asian Americans: same name, different
        # people. Keep its India/US country rows, and demographic rows only from DICES-350's questions.
        dices350 = set(v1[v1.source == "norms"].question)
        country = v2.group.isin(["adults in India", "adults in the US"])
        v2 = v2[(v2.source != "norms") | v2.question.isin(dices350) | country]
    if relabel:
        # Test 18: add DICES-990's rooms back, split by rater country and named for who they are (t14_data.py locale).
        v2 = pd.concat([v2, pd.read_json(rows_locale, lines=True)], ignore_index=True)
    if rows_v3:
        # Test 19: the new datasets' test questions are always scored; their training rows only with LGM_V3.
        v2 = pd.concat([v2, pd.read_json(rows_v3, lines=True)], ignore_index=True)
    v2, val = hold_out_val(v2)
    per_domain = dict(PER_DOMAIN)
    if os.environ.get("LGM_V3"):
        # "1" adds all three new datasets; a comma list ("offense,hate") adds just those.
        picked = V3_PER_DOMAIN if os.environ["LGM_V3"] == "1" else os.environ["LGM_V3"].split(",")
        per_domain.update({k: (16 if SMOKE else V3_PER_DOMAIN[k]) for k in picked})
    if os.environ.get("LGM_OPINIONS_N") and not SMOKE:
        per_domain["opinions"] = int(os.environ["LGM_OPINIONS_N"])
    if os.environ.get("LGM_NORMS_N") and not SMOKE:
        per_domain["norms"] = int(os.environ["LGM_NORMS_N"])
    if os.environ.get("LGM_REBAL") and not SMOKE:
        per_domain["replies"] = 8000  # the weakest domain gets twice the rows
    train = pd.concat([v2[(v2.source == s) & (v2.split == "train")].sample(frac=1, random_state=0).head(n)
                       for s, n in per_domain.items()])
    if os.environ.get("LGM_REBAL"):
        train = pd.concat([train, train[train.source == "decisions"]])  # 965 rows is all there is: show them twice
    train = train.sample(frac=1, random_state=1 + SEED)  # a different seed also changes the order rows are seen in
    if os.environ.get("LGM_ANCHOR"):
        train = add_anchors(train, share=0.5, seed=4)
    if os.environ.get("LGM_GROUP_AUG"):
        train["group"] = [reword_group(g, i) if src == "norms" else g for i, (g, src) in enumerate(zip(train.group, train.source))]
    new = pd.concat([v2[(v2.source == s) & (v2.split == "test")].sample(frac=1, random_state=2).head(NEW_TEST_PER_DOMAIN)
                     for s in ("decisions", "replies", *V3_PER_DOMAIN) if (v2.source == s).any()])
    if SMOKE:
        frozen = frozen.groupby("source").head(12)
    if SMOKE:
        val = val.groupby("source").head(12)
    for d in (frozen, train, new, val):
        d["dist"] = d.dist.apply(np.asarray)
    return train.reset_index(drop=True), frozen, new, val.reset_index(drop=True)


VAL_PER_DOMAIN = 200
V3_PER_DOMAIN = {"offense": 8000, "hate": 2000, "prefs": 6000}


def hold_out_val(v2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test 18: 5% of each domain's training questions, never trained on, to pick a checkpoint and fit a
    temperature without peeking at the benchmark."""
    key = v2.qkey.fillna(v2.source + "|" + v2.question)  # relabelled rows have no qkey; their questions are text
    g = np.random.default_rng(6)
    keys = set()
    sources = [s for s in [*PER_DOMAIN, *V3_PER_DOMAIN] if (v2.source == s).any()]
    for src in sources:
        ks = key[(v2.split == "train") & (v2.source == src)].unique()
        keys |= set(g.choice(ks, max(1, len(ks) // 20), replace=False))
    held = key.isin(keys) & (v2.split == "train")
    val = pd.concat([v2[held & (v2.source == s)].sample(frac=1, random_state=7).head(VAL_PER_DOMAIN) for s in sources])
    return v2[~held], val


def add_anchors(df: pd.DataFrame, share: float, seed: int) -> pd.DataFrame:
    """Test 18: on `share` of rows whose question was put to several groups, show one other group's real
    answer in the prompt, so the model learns to read a known room into an unknown one."""
    g = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    groups, dists = df.group.tolist(), df.dist.tolist()
    anchor_group, anchor_dist = [None] * len(df), [None] * len(df)
    # Taste rows share one question text, so a question is its text plus its options.
    for idx in df.groupby(df.source + "|" + df.question.astype(str) + "|" + df.options.astype(str)).indices.values():
        for i in idx:
            others = [j for j in idx if groups[j] != groups[i]]  # never a row's own answer, even a duplicate
            if others and g.random() < share:
                j = others[g.integers(len(others))]
                anchor_group[i], anchor_dist[i] = groups[j], dists[j]
    return df.assign(anchor_group=anchor_group, anchor_dist=anchor_dist)


def prompt(row) -> str:
    import t10_general as t10
    base = t10.prompt(row)
    group = row.get("anchor_group")
    if not isinstance(group, str):
        return base
    letters = "ABCDEFGHIJ"
    known = ", ".join(f"{letters[i]} {round(100 * float(x))}%" for i, x in enumerate(row["anchor_dist"]))
    return f"Known answers from {group}: {known}.\n\n{base}"


def score_all(model, tok, ids, frozen: pd.DataFrame, new: pd.DataFrame) -> dict:
    import t6_global_opinions as t6
    out = {}
    for name, d in (("frozen", frozen), ("new", new)):
        for src in sorted(d.source.unique()):
            part = d[d.source == src].reset_index(drop=True)
            out[f"{name}:{src}"] = t6.score(part, t6.predict(model, tok, part, ids))
    return out


EVERY = 4 if SMOKE else int(os.environ.get("LGM_EVERY", 1000))  # steps between checkpoints


def checkpointer(save_dir, model, tok, ids, sample: pd.DataFrame, commit, started: float):
    """Progress every 100 steps; every 1,000 a saved adapter, a score on validation, and a commit,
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


RANK = int(os.environ.get("LGM_RANK", 16))
LORA = dict(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05)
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
                                        use_gradient_checkpointing="unsloth", random_state=SEED, **LORA)
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear", **LORA))


def question_batches(df: pd.DataFrame, size: int) -> list[pd.DataFrame]:
    """Batches that keep a question's groups together, so the loss can see how they differ."""
    key = df.source + "|" + df.question + "|" + df.options.astype(str)
    chunks = [g.iloc[i:i + size] for _, g in df.groupby(key, sort=False) for i in range(0, len(g), size)]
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
    batches, losses = question_batches(df, t6.BATCH), []
    opt, after_backward = t6.optimizer(model, len(batches))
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
        after_backward()
        losses.append(float(ce.detach()))
        on_step(len(losses), len(batches), losses)
    return losses


def anchored(frozen: pd.DataFrame) -> pd.DataFrame:
    """The benchmark's norms and opinions rows, each shown one other group's real answer to the same question."""
    d = frozen[frozen.source.isin(["norms", "opinions"])].reset_index(drop=True)
    return add_anchors(d, share=1.0, seed=8)


def probs(model, tok, ids, df: pd.DataFrame) -> list[np.ndarray]:
    import t6_global_opinions as t6
    return t6.predict(model, tok, df.reset_index(drop=True), ids)


def sharpen(ps: list[np.ndarray], temp: float) -> list[np.ndarray]:
    out = [np.power(np.clip(p, 1e-9, None), 1 / temp) for p in ps]
    return [p / p.sum() for p in out]


def fit_temperature(val: pd.DataFrame, ps: list[np.ndarray]) -> dict[str, float]:
    """One temperature per domain, the one that brings validation answers closest to the real ones."""
    import t6_global_opinions as t6
    grid = np.round(np.arange(0.5, 2.01, 0.05), 2)
    out = {}
    for src in val.source.unique():
        idx = np.flatnonzero(val.source.values == src)
        miss = [np.mean([t6.jsd(p, val.dist.iloc[i]) for p, i in zip(sharpen([ps[i] for i in idx], t), idx)]) for t in grid]
        out[src] = float(grid[int(np.argmin(miss))])
    return out


def score_with(df: pd.DataFrame, ps: list[np.ndarray], temps: dict[str, float] | None = None) -> dict:
    import t6_global_opinions as t6
    out = {}
    for src in sorted(df.source.unique()):
        idx = np.flatnonzero(df.source.values == src)
        part = [ps[i] for i in idx]
        if temps:
            part = sharpen(part, temps.get(src, 1.0))
        out[src] = t6.score(df.iloc[idx].reset_index(drop=True), part)
    return out


def val_miss(val: pd.DataFrame, ps: list[np.ndarray]) -> float:
    """Mean miss across domains, each domain weighted equally."""
    s = score_with(val, ps)
    return round(100 * (1 - float(np.mean([v["one_minus_jsd"] for v in s.values()]))), 3)


def load_adapter(model, path: str) -> dict:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    weights = load_file(f"{path}/adapter_model.safetensors")
    set_peft_model_state_dict(model, weights)
    return weights


def choose(model, tok, ids, save_dir: str, steps: list[int], val: pd.DataFrame) -> dict:
    """Score each saved checkpoint and an average of the last three ("soup") on validation; keep the best."""
    import torch
    from peft import set_peft_model_state_dict
    model.eval()
    cands, weights = {}, {}
    for step in steps:
        weights[step] = load_adapter(model, f"{save_dir}/step-{step}")
        cands[f"step-{step}"] = val_miss(val, probs(model, tok, ids, val))
    last = steps[-3:]
    if len(last) >= 2:
        soup = {k: torch.stack([weights[s][k].float() for s in last]).mean(0).to(weights[last[0]][k].dtype) for k in weights[last[0]]}
        set_peft_model_state_dict(model, soup)
        cands["soup"] = val_miss(val, probs(model, tok, ids, val))
        weights["soup"] = soup
    best = min(cands, key=cands.get)
    set_peft_model_state_dict(model, weights["soup" if best == "soup" else int(best.split("-")[1])])
    return {"val_miss": cands, "chosen": best}


def evaluate(model, tok, ids, frozen, new, val) -> dict:
    bench = pd.concat([frozen.assign(source="frozen:" + frozen.source), new.assign(source="new:" + new.source)]).reset_index(drop=True)
    pb, pv = probs(model, tok, ids, bench), probs(model, tok, ids, val)
    temps = fit_temperature(val, pv)
    bench_temps = {f"{k}:{s}": t for s, t in temps.items() for k in ("frozen", "new")}
    anc = anchored(frozen)
    return {"plain": score_with(bench, pb), "temperature": temps, "with_temperature": score_with(bench, pb, bench_temps),
            "anchored": score_with(anc, probs(model, tok, ids, anc))}


def run(rows_v1: str, rows_v2: str, save_dir: str | None = None, commit=lambda: None, rows_locale: str | None = None,
        rows_v3: str | None = None) -> dict:
    import time
    import torch
    from transformers import AutoTokenizer
    import t6_global_opinions as t6
    t6.prompt = prompt
    train, frozen, new, val = load(rows_v1, rows_v2, rows_locale, rows_v3)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(t6.MODEL, trust_remote_code=t6.REMOTE_CODE)
    tok.padding_side = "left"
    ids = t6.letter_ids(tok)
    model, trainer = load_for_training()
    flags = {k: v for k, v in os.environ.items() if k.startswith("LGM_")}
    result = {"model": t6.MODEL, "trainer": trainer, "flags": flags, "lr": t6.LR, "batch": t6.BATCH, "rank": RANK,
              "train_rows": len(train), "train_by_domain": train.source.value_counts().to_dict()}
    model = add_lora(model, trainer)
    t0 = time.time()
    print(f"[{TAG}] training {len(train)} rows {result['train_by_domain']}", flush=True)
    hook = checkpointer(save_dir, model, tok, ids, val, commit, t0)
    weight = float(os.environ.get("LGM_CONTRAST", 0))
    losses = train_grouped(model, tok, train, ids, hook, weight) if weight else t6.train(model, tok, train, ids, hook)
    result["curve"] = hook.curve
    result["train_minutes"] = round((time.time() - t0) / 60, 1)
    result["loss_first_last_200"] = [round(float(np.mean(losses[:200])), 4), round(float(np.mean(losses[-200:])), 4)]
    result["last"] = evaluate(model, tok, ids, frozen, new, val)
    print(f"[{TAG}] last: {brief(result['last'])}", flush=True)
    if save_dir:
        # Judge checkpoints only on domains this run trained on; untrained ones reward stopping early.
        trained = val[val.source.isin(train.source.unique())].reset_index(drop=True)
        result["selection"] = choose(model, tok, ids, save_dir, [p["step"] for p in hook.curve], trained)
        result["chosen"] = evaluate(model, tok, ids, frozen, new, val)
        print(f"[{TAG}] chosen {result['selection']['chosen']}: {brief(result['chosen'])}", flush=True)
        model.save_pretrained(f"{save_dir}/chosen")
        commit()
        result["adapter"] = f"{save_dir}/chosen"
    return result


def brief(ev: dict) -> str:
    """miss per domain, temperature-fitted miss, and who-disagrees, in one line."""
    miss = {k.split(":")[1]: round(100 * (1 - v["one_minus_jsd"]), 2) for k, v in ev["plain"].items()}
    temp = {k.split(":")[1]: round(100 * (1 - v["one_minus_jsd"]), 2) for k, v in ev["with_temperature"].items()}
    split = {k: round(v["country_split_corr"], 3) for k, v in ev["plain"].items() if k in ("frozen:norms", "frozen:opinions")}
    anc = {k: round(v["country_split_corr"], 3) for k, v in ev["anchored"].items()}
    return f"miss {miss} · +temp {temp} · split {split} · anchored split {anc}"
