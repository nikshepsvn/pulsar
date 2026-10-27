"""Test 5: does a personal vector predict visual taste on prompts the person hasn't seen?

Pick-a-Pic v1 (Kirstain et al., NeurIPS 2023): people type a prompt, get two AI images, and pick
one. A slice of 40 shards is embedded with SigLIP 2 (so400m) on Modal. Same model as test 2: a shared
reward plus K personal taste dimensions over the image embedding, learned from 80% of people; for
unseen people only the K numbers are fitted, from k of their picks. No demographics are recorded,
so the comparison is personal vs one shared model of taste.

Run: modal run modal_app.py::all_jobs (SigLIP 2 embeddings of 40 shards), then .venv/bin/python t5_pickapic.py
"""
import os

import numpy as np
import pandas as pd

import t2_prism as shared_model
from common import DATA, rng, save, split_people

KS, MIN_PICKS, CAL_MAX = [0, 5, 10, 20, 40], 50, 40


def load() -> tuple[pd.DataFrame, np.ndarray]:
    folder = DATA / os.environ.get("LGM_PICKAPIC_DIR", "pickapic_siglip")
    parts = [np.load(f, allow_pickle=True) for f in sorted(folder.glob("*.npz"))]
    users = np.concatenate([z["user"] for z in parts])
    e0 = np.concatenate([z["e0"] for z in parts]).astype(np.float32)
    e1 = np.concatenate([z["e1"] for z in parts]).astype(np.float32)
    y = np.concatenate([z["y"] for z in parts]).astype(int)
    n = len(users)
    emb = np.vstack([e0, e1])
    pairs = pd.DataFrame({"user": users, "inter": np.arange(n), "a": np.arange(n), "b": n + np.arange(n), "y": y})
    counts = pairs.user.value_counts()
    return pairs[pairs.user.isin(counts[counts >= 20].index)].reset_index(drop=True), emb


def evaluate(p, emb, w0, basis, train_vecs, test_users) -> pd.DataFrame:
    g = rng(3)
    mean_all = np.mean(list(train_vecs.values()), axis=0)
    b, w0n = basis.numpy(), w0.numpy()
    rows = []
    for u, d in p[p.user.isin(test_users)].groupby("user"):
        if len(d) < MIN_PICKS:
            continue
        d = d.iloc[g.permutation(len(d))]
        cal, ev = d.iloc[:CAL_MAX], d.iloc[CAL_MAX:]
        diff_ev = emb[ev.a.to_numpy()] - emb[ev.b.to_numpy()]
        z_ev, base_ev = diff_ev @ b.T, diff_ev @ w0n
        for k in KS:
            c = cal.iloc[:k]
            diff_c = emb[c.a.to_numpy()] - emb[c.b.to_numpy()]
            vec = mean_all if k == 0 else shared_model.fit_person(diff_c @ b.T, c.y.to_numpy(float), diff_c @ w0n, mean_all)
            acc = float(np.mean(((base_ev + z_ev @ vec) > 0) == ev.y.astype(bool).to_numpy()))
            rows.append({"user": u, "label": "everyone" if k == 0 else f"vector k={k}", "acc": acc, "n_eval": len(ev)})
    return pd.DataFrame(rows)


def main() -> None:
    p, emb = load()
    train_users, test_users = split_people(p.user.to_numpy(), 0.2, seed=0)
    train_p = p[p.user.isin(train_users)]
    tuning = shared_model.tune_reg(train_p, emb, sorted(train_users))
    shared_model.REG_W = max(tuning, key=lambda r: tuning[r]["personal"])
    w0, basis, train_vecs = shared_model.train_basis(train_p, emb, sorted(train_users))
    rows = evaluate(p, emb, w0, basis, train_vecs, test_users)
    result = {"dataset": "Pick-a-Pic v1 (slice)", "picks": len(p), "people": int(p.user.nunique()),
              "train_people": len(train_users), "reg_w": shared_model.REG_W, "seen_people_heldout": tuning,
              "unseen_people_scored": int(rows.user.nunique()),
              "accuracy": rows.groupby("label").acc.mean().round(4).to_dict(),
              "accuracy_weighted_by_picks": rows.groupby("label").apply(
                  lambda d: float(np.average(d.acc, weights=d.n_eval))).round(4).to_dict()}
    print(save("t5_pickapic", result))
    print(result)


if __name__ == "__main__":
    main()
