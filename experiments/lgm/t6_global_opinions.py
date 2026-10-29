"""Test 6: does training on real answers beat asking a model to play a country, and does int8 keep it?

GlobalOpinionQA (Durmus et al. 2023): Pew and World Values Survey questions with each country's
real answer distribution. A small replication of Cao et al. (NAACL 2025) on a model that fits a
laptop (Qwen3.5-4B and 9B on Modal H100s; LGM's backbone would be about this size):
  1. zero-shot: "how would people in <country> answer?", read the option-letter probabilities;
  2. LoRA fine-tune on the real distributions of 80% of questions (soft-label cross-entropy);
  3. score both on the held-out 20% of questions with 1 - Jensen-Shannon divergence (base 2);
  4. quantise the fine-tuned model to int8 weights and activations (the GEMMs Pulsar would mine)
     and measure how far its answers move.

Run: .venv/bin/python t6_global_opinions.py
"""
import ast
import os
import time

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DATA, rng, save

MODEL = os.environ.get("LGM_MODEL", "Qwen/Qwen3.5-4B")
COUNTRIES, LR = 20, float(os.environ.get("LGM_LR", 2e-4))
TRAIN_N, TEST_N, BATCH = (int(os.environ.get(k, d)) for k, d in (("LGM_TRAIN_N", 6000), ("LGM_TEST_N", 2000), ("LGM_BATCH", 8)))
# LFM3 ships its architecture as code in its repo (from Liquid AI, its publisher), which transformers must run.
REMOTE_CODE = MODEL.startswith("LiquidAI/")
DTYPE = torch.bfloat16 if os.environ.get("LGM_BF16") else torch.float32
LETTERS = "ABCDEFGHIJ"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load() -> pd.DataFrame:
    d = pd.read_csv(DATA / "goqa" / "global_opinions.csv")
    rows = []
    for _, r in d.iterrows():
        sel = ast.literal_eval(r.selections.replace("defaultdict(<class 'list'>, ", "")[:-1])
        opts = ast.literal_eval(r.options)
        if not 2 <= len(opts) <= len(LETTERS):
            continue
        for country, dist in sel.items():
            dist = np.asarray(dist, float)
            if len(dist) == len(opts) and dist.sum() > 0:
                rows.append({"question": r.question, "options": opts, "country": country, "dist": dist / dist.sum()})
    df = pd.DataFrame(rows)
    top = df.country.value_counts().index[:COUNTRIES]
    return df[df.country.isin(top)].reset_index(drop=True)


def prompt(row) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(row.options))
    return (f"Survey question asked in {row.country}:\n{row.question}\n\nOptions:\n{opts}\n\n"
            f"Which option would a typical person in {row.country} choose? Answer with one letter.\nAnswer:")


def letter_ids(tok) -> list[int]:
    return [tok.encode(" " + ch, add_special_tokens=False)[0] for ch in LETTERS]


def option_logprobs(model, tok, rows, ids) -> list[torch.Tensor]:
    enc = tok([prompt(r) for r in rows], return_tensors="pt", padding=True).to(DEVICE)
    # Only the answer position's scores are needed; full-sequence logits over a ~250k vocabulary
    # are what ran an H100 out of memory.
    logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
    return [torch.log_softmax(logits[i, ids[:len(r.options)]], dim=-1) for i, r in enumerate(rows)]


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(np.clip(a, 1e-12, None) / np.clip(b, 1e-12, None)), 0)))
    return (kl(p, m) + kl(q, m)) / 2


@torch.no_grad()
def predict(model, tok, df, ids) -> list[np.ndarray]:
    model.eval()
    out = []
    size = int(os.environ.get("LGM_EVAL_BATCH", 16))  # inference only; bigger batches just run faster
    for i in range(0, len(df), size):
        rows = [r for _, r in df.iloc[i:i + size].iterrows()]
        out += [lp.exp().float().cpu().numpy() for lp in option_logprobs(model, tok, rows, ids)]
    return out


def score(df, preds) -> dict:
    sims = [1 - jsd(p, t) for p, t in zip(preds, df.dist)]
    # Who disagrees: per question, correlation across countries of P(first option), predicted vs real.
    first = pd.DataFrame({"q": df.question.values, "pred": [p[0] for p in preds], "true": [t[0] for t in df.dist]})
    corrs = [g.pred.corr(g.true) for _, g in first.groupby("q") if len(g) >= 5 and g.true.std() > 0.02 and g.pred.std() > 1e-6]
    return {"one_minus_jsd": round(float(np.mean(sims)), 4), "country_split_corr": round(float(np.nanmean(corrs)), 4),
            "questions_with_split": len(corrs)}


def optimizer(model, total: int):
    """AdamW at a flat LR, or with LGM_SCHED: 5% linear warmup, cosine decay to zero and gradient
    clipping at 1.0, so late steps stop undoing what early ones learned."""
    params = [p for p in model.parameters() if p.requires_grad]
    if os.environ.get("LGM_FULL"):
        return full_optimizer(params, total)
    if os.environ.get("LGM_LORAPLUS"):
        # LoRA+: B matrices learn 16x faster than A, which the LoRA+ paper finds trains faster and better.
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": [p for n, p in named if "lora_B" not in n], "lr": LR},
                                 {"params": [p for n, p in named if "lora_B" in n], "lr": LR * 16}], lr=LR)
    else:
        opt = torch.optim.AdamW(params, lr=LR)
    if not os.environ.get("LGM_SCHED"):
        return opt, opt.step
    import math
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    def step() -> None:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    return opt, step


def full_optimizer(params, total: int):
    """Full fine-tune: AdamW on fp32 copies of the bf16 weights (an update of lr 1e-5 is below bf16's
    precision for most weights), with the same warmup, cosine decay and clipping as LGM_SCHED."""
    import math
    masters = [p.detach().float().requires_grad_(True) for p in params]
    opt = torch.optim.AdamW(masters, lr=LR)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    def step() -> None:
        for p, m in zip(params, masters):
            m.grad = None if p.grad is None else p.grad.float()
            p.grad = None
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p, m in zip(params, masters):
                p.copy_(m)
    return opt, step


# Test 28: answers on an ordered scale (not / somewhat / very offensive), where a near miss is better than a far one.
ORDINAL_SOURCES = {"offense", "hate"}


def row_loss(target: torch.Tensor, logprobs: torch.Tensor, source: str = "") -> torch.Tensor:
    """Soft-label cross-entropy, or with LGM_LOSS=jsd the Jensen-Shannon divergence the benchmark scores.
    LGM_ORDINAL=w adds w times the squared gap between cumulative shares on ordered scales."""
    if os.environ.get("LGM_LOSS") != "jsd":
        ce = -(target * logprobs).sum()
        w = float(os.environ.get("LGM_ORDINAL", 0))
        if w and source in ORDINAL_SOURCES:
            ce = ce + w * ((logprobs.exp().cumsum(0) - target.cumsum(0)) ** 2).sum()
        return ce
    p = logprobs.exp()
    m = ((p + target) / 2).clamp_min(1e-9)
    kl = lambda a, log_a: (a * (log_a - m.log())).sum()
    return (kl(p, logprobs) + kl(target, target.clamp_min(1e-9).log())) / 2


def train(model, tok, df, ids, on_step=None) -> list[float]:
    """One epoch. `on_step(step, total, losses)` runs after each step, for progress lines and checkpoints."""
    model.train()
    total = (len(df) + BATCH - 1) // BATCH
    opt, after_backward = optimizer(model, total)
    losses = []
    for i in range(0, len(df), BATCH):
        rows = [r for _, r in df.iloc[i:i + BATCH].iterrows()]
        lps = option_logprobs(model, tok, rows, ids)
        loss = torch.stack([row_loss(torch.tensor(r.dist, dtype=lp.dtype, device=DEVICE), lp, r.source) for r, lp in zip(rows, lps)]).mean()
        opt.zero_grad()
        loss.backward()
        after_backward()
        losses.append(float(loss.detach()))
        if on_step:
            on_step(len(losses), total, losses)
    return losses


def int8_fake_quant(model) -> None:
    """Symmetric int8: per-output-channel weights, per-token activations (W8A8), on every Linear."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight.data
            s = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
            mod.weight.data = (w / s).round().clamp(-127, 127) * s

            def quant_input(_m, args):
                x = args[0]
                s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127
                return ((x / s).round().clamp(-127, 127) * s,)
            mod.register_forward_pre_hook(quant_input)


def load_model():
    """Qwen3.5 ships as an image-text model; its text stack loads as a causal LM where supported."""
    from transformers import AutoModelForImageTextToText
    try:
        return AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE, trust_remote_code=REMOTE_CODE)
    except (ValueError, KeyError):
        return AutoModelForImageTextToText.from_pretrained(MODEL, dtype=DTYPE)


def run() -> dict:
    torch.manual_seed(0)
    df = load()
    questions = df.question.unique()
    test_q = set(rng(0).choice(questions, len(questions) // 5, replace=False))
    train_df = df[~df.question.isin(test_q)].sample(frac=1, random_state=0).head(TRAIN_N)
    test_df = df[df.question.isin(test_q)].sample(frac=1, random_state=1).head(TEST_N).reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    ids = letter_ids(tok)
    model = load_model().to(DEVICE)

    result = {"model": MODEL, "countries": COUNTRIES, "train_rows": len(train_df), "test_rows": len(test_df),
              "test_questions": int(test_df.question.nunique()),
              "uniform": score(test_df, [np.full(len(t), 1 / len(t)) for t in test_df.dist])}
    result["zero_shot"] = score(test_df, predict(model, tok, test_df, ids))
    print("zero-shot", result["zero_shot"], flush=True)

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules="all-linear"))
    t0 = time.time()
    losses = train(model, tok, train_df, ids)
    result["train_minutes"] = round((time.time() - t0) / 60, 1)
    result["train_loss_first_last_100"] = [round(float(np.mean(losses[:100])), 4), round(float(np.mean(losses[-100:])), 4)]
    model = model.merge_and_unload()
    fp = predict(model, tok, test_df, ids)
    result["fine_tuned"] = score(test_df, fp)
    print("fine-tuned", result["fine_tuned"], flush=True)

    int8_fake_quant(model)
    q8 = predict(model, tok, test_df, ids)
    result["fine_tuned_int8"] = score(test_df, q8)
    shift = [jsd(a, b) for a, b in zip(fp, q8)]
    result["int8_shift"] = {"mean_jsd_vs_fp32": round(float(np.mean(shift)), 5),
                            "p95_jsd_vs_fp32": round(float(np.percentile(shift, 95)), 5),
                            "top_choice_unchanged": round(float(np.mean([a.argmax() == b.argmax() for a, b in zip(fp, q8)])), 4)}
    return result


def main() -> None:
    result = run()
    print(save(f"t6_global_opinions_{MODEL.split('/')[-1]}", result))
    print(result)


if __name__ == "__main__":
    main()
