"""Test 12: does the fine-tuned room model beat much bigger models that are only prompted?

The buyer's real alternative is asking a strong model for free. Qwen3.6-27B and Qwen3.8-27B (about
3x our 9B, 7x our 4B) are scored on exactly the held-out questions of test 10, with every advantage:
their chat template, thinking off, and two ways of asking:
  letters   read the probability of each option letter (how our model is scored);
  percent   ask them to write what percentage of the group picks each option (verbalized; the
            literature finds this suits instruct models better).
A non-Qwen check: gpt-oss-20b (OpenAI's open weights), answering straight into its final channel.
Compare with test 10's single fine-tuned Qwen3.5-4B general model.

Run: .venv/bin/python -m modal run modal_app.py::run_frontier
"""
import re

import numpy as np
import pandas as pd

LETTERS = "ABCDEFGHIJ"


def ask(row) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(row.options))
    return f"Question put to {row.group}:\n{row.question}\n\nOptions:\n{opts}\n\n"


def chat(tok, text: str) -> str:
    out = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                  tokenize=False, enable_thinking=False, reasoning_effort="low")
    # gpt-oss reasons in an analysis channel first; open the final channel so the answer comes next.
    return out + "<|channel|>final<|message|>" if "<|channel|>" in out or "<|start|>assistant" in out else out


def parse_percent(text: str, n: int) -> np.ndarray | None:
    found = dict(re.findall(r"\b([A-J])\s*[:=\-]\s*(\d+(?:\.\d+)?)\s*%?", text))
    vals = np.array([float(found.get(LETTERS[i], "nan")) for i in range(n)])
    # Models often leave out an option they put at 0% (e.g. "Unsure"); accept that when the rest add up.
    if np.isnan(vals).any() and 90 <= np.nansum(vals) <= 110:
        vals = np.nan_to_num(vals)
    if np.isnan(vals).any() or vals.sum() <= 0:
        return None
    return vals / vals.sum()


def run(model_name: str, rows_path: str) -> dict:
    import torch
    from transformers import AutoTokenizer
    import t6_global_opinions as t6
    import t10_general as t10
    t6.MODEL = model_name
    df = pd.read_json(rows_path, lines=True)
    df["dist"] = df.dist.apply(np.asarray)
    _, test = t10.split(df)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    model = t6.load_model().to("cuda").eval()
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
    out = {}
    for source in sorted(test.source.unique()):
        d = test[test.source == source].reset_index(drop=True)
        by_letter, by_percent, failed = [], [], 0
        for i in range(0, len(d), 16):
            rows = [r for _, r in d.iloc[i:i + 16].iterrows()]
            texts = [chat(tok, ask(r) + "Which option would a typical member of this group choose? Answer with one letter only.") for r in rows]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            by_letter += [torch.softmax(logits[j, letter_ids[:len(r.options)]], -1).cpu().numpy() for j, r in enumerate(rows)]
            texts = [chat(tok, ask(r) + "Estimate what percentage of this group would choose each option. "
                                        "Reply only in the form A: 40%, B: 60% (one entry per option, summing to 100).") for r in rows]
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=48, do_sample=False)
            for j, r in enumerate(rows):
                p = parse_percent(tok.decode(gen[j, enc.input_ids.shape[1]:], skip_special_tokens=True), len(r.options))
                failed += p is None
                by_percent.append(p if p is not None else np.full(len(r.options), 1 / len(r.options)))
        out[source] = {"letters": t6.score(d, by_letter), "percent": t6.score(d, by_percent),
                       "percent_unparsed": int(failed), "rows": len(d)}
    return out
