"""Test 29: two ways to get more from a trained LGM without retraining it. Runs on Modal (modal_app.run_t29).

  probe    A linear read-out of the model's hidden state at the answer position, after "LLMs know more about
           opinions than their outputs reveal" (ICLR 2026). Two kinds: on the untuned base, trained on training
           rooms (a probe instead of fine-tuning), and on LGM as a correction added to its own letter scores,
           trained on the validation rooms (which LGM never trained on). Both scored on the benchmark.
  compose  For a pair of traits ("US women who are Black"), combine LGM's answers for each trait alone with its
           answer for everyone: p ∝ p(a) · p(b) / p(all). Scored on pair rooms from held-out questions, against
           asking LGM about the pair directly.
"""
import hashlib

import numpy as np
import pandas as pd
import torch

LAYERS = (0.5, 0.75, 1.0)  # fractions of depth


def features(model, tok, ids, df: pd.DataFrame, batch: int = 32) -> tuple[list[np.ndarray], np.ndarray]:
    """Hidden states at the answer position for a few depths, and the letter scores."""
    import t6_global_opinions as t6
    hs, letters = [], []
    with torch.no_grad():
        for i in range(0, len(df), batch):
            rows = [r for _, r in df.iloc[i:i + batch].iterrows()]
            enc = tok([t6.prompt(r) for r in rows], return_tensors="pt", padding=True).to(t6.DEVICE)
            out = model(**enc, output_hidden_states=True, logits_to_keep=1)
            depth = len(out.hidden_states) - 1
            hs.append(torch.stack([out.hidden_states[round(f * depth)][:, -1, :] for f in LAYERS], 1).float().cpu())
            letters.append(out.logits[:, -1, ids].float().cpu())
    return torch.cat(hs).numpy(), torch.cat(letters).numpy()


def masked_softmax(logits: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    mask = torch.arange(logits.shape[1], device=logits.device)[None, :] >= n[:, None]
    return torch.softmax(logits.masked_fill(mask, -1e9), dim=1)


def fit_probe(h_tr, l_tr, y_tr, n_tr, h_ev, l_ev, n_ev, residual: bool, val_frac: float = 0.15) -> tuple[np.ndarray, dict]:
    """A linear head per depth, soft-label cross-entropy, weight decay and epoch picked on a held-back slice."""
    dev = "cuda"
    g = np.random.default_rng(0)
    idx = g.permutation(len(y_tr))
    cut = int(len(idx) * val_frac)
    va, tr = idx[:cut], idx[cut:]
    T = lambda a: torch.tensor(a, device=dev)
    best = (1e9, None, None)
    for layer in range(len(LAYERS)):
        X = T(h_tr[:, layer]); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-4
        X = (X - mu) / sd
        Xe = (T(h_ev[:, layer]) - mu) / sd
        for wd in (1e-3, 1e-2, 1e-1):
            torch.manual_seed(0)
            head = torch.nn.Linear(X.shape[1], l_tr.shape[1]).to(dev)
            torch.nn.init.zeros_(head.weight); torch.nn.init.zeros_(head.bias)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=wd)
            base_tr = T(l_tr) if residual else torch.zeros_like(T(l_tr))
            Y, N = T(y_tr), T(n_tr)
            for epoch in range(400):
                p = masked_softmax(base_tr[tr] + head(X[tr]), N[tr])
                loss = -(Y[tr] * p.clamp_min(1e-9).log()).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if epoch % 20 == 19:
                    with torch.no_grad():
                        pv = masked_softmax(base_tr[va] + head(X[va]), N[va])
                        miss = float(jsd_t(pv, Y[va]).mean())
                    if miss < best[0]:
                        with torch.no_grad():
                            base_ev = T(l_ev) if residual else torch.zeros_like(T(l_ev))
                            pe = masked_softmax(base_ev + head(Xe), T(n_ev)).cpu().numpy()
                        best = (miss, pe, {"layer": LAYERS[layer], "wd": wd, "epoch": epoch + 1, "val_miss": round(100 * miss, 3)})
    return best[1], best[2]


def jsd_t(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = ((p + q) / 2).clamp_min(1e-12)
    kl = lambda a: (a * (a.clamp_min(1e-12) / m).log2()).sum(1)
    return (kl(p) + kl(q)) / 2


def dist_matrix(df: pd.DataFrame, width: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros((len(df), width), np.float32)
    for i, d in enumerate(df.dist):
        y[i, :len(d)] = d
    return y, np.array([len(o) for o in df.options])


def run(rows: tuple[str, str, str, str], pairs_path: str, adapter: str) -> dict:
    import t6_global_opinions as t6
    import t15_scale as t15
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    t6.prompt = t15.prompt
    train, frozen, new, val = t15.load(*rows)
    bench = pd.concat([frozen.assign(set="frozen"), new.assign(set="new")], ignore_index=True)
    train = train[train.get("kind", pd.Series("", index=train.index)).fillna("") == ""]
    train = train.groupby("source", group_keys=False).apply(lambda d: d.head(2000)).reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(t6.MODEL)
    tok.padding_side = "left"
    ids = t6.letter_ids(tok)
    # The same loading as the benchmark (t22): PeftModel.from_pretrained silently skipped this Unsloth adapter.
    base, trainer = t15.load_for_training()
    model = t15.add_lora(base, trainer)
    loaded = set_peft_model_state_dict(model, load_file(f"{adapter}/adapter_model.safetensors"))
    if loaded.unexpected_keys:
        raise RuntimeError(f"{len(loaded.unexpected_keys)} adapter keys unmatched, e.g. {loaded.unexpected_keys[:2]}")
    model.eval()
    width = len(ids)
    out = {"bench": bench[["source", "set", "group", "question"]].to_dict(orient="list"),
           "bench_dist": [list(map(float, d)) for d in bench.dist]}
    # The saved file is public: keep a hash of each question, not its text. The source datasets hold
    # real people's messages, which can carry personal details.
    out["bench"]["question"] = ["sha256:" + hashlib.sha256(q.encode("utf-8")).hexdigest()[:16]
                                for q in out["bench"]["question"]]

    # Probe on LGM: a correction to its own letter scores, learned on validation rooms.
    h_val, l_val = features(model, tok, ids, val)
    h_b, l_b = features(model, tok, ids, bench)
    y_val, n_val = dist_matrix(val, width)
    _, n_b = dist_matrix(bench, width)
    out["lgm_direct"] = masked_softmax(torch.tensor(l_b), torch.tensor(n_b)).numpy().tolist()
    p, info = fit_probe(h_val, l_val, y_val, n_val, h_b, l_b, n_b, residual=True)
    out["lgm_probe"], out["lgm_probe_info"] = p.tolist(), info

    # Probe on the untuned base: is a read-out of what it already knows as good as fine-tuning?
    with model.disable_adapter():
        h_tr, l_tr = features(model, tok, ids, train)
        h_b0, l_b0 = features(model, tok, ids, bench)
    y_tr, n_tr = dist_matrix(train, width)
    out["base_direct"] = masked_softmax(torch.tensor(l_b0), torch.tensor(n_b)).numpy().tolist()
    p, info = fit_probe(h_tr, l_tr, y_tr, n_tr, h_b0, l_b0, n_b, residual=False)
    out["base_probe"], out["base_probe_info"] = p.tolist(), info

    # Compose: ask about the pair, each trait alone, and everyone.
    pairs = pd.read_json(pairs_path, lines=True)
    asks = {k: t15.probs(model, tok, ids, pairs.assign(group=pairs[col])) for k, col in
            (("pair", "group"), ("a", "group_a"), ("b", "group_b"), ("all", "everyone"))}
    out["pairs"] = pairs[["source", "group", "group_a", "group_b", "n"]].to_dict(orient="list")
    out["pairs_dist"] = [list(map(float, d)) for d in pairs.dist]
    out["pairs_preds"] = {k: [list(map(float, x)) for x in v] for k, v in asks.items()}
    out["train_rows"] = len(train)
    return out
