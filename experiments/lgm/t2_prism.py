"""Test 2: personal vectors vs demographics on real people judging chatbot answers, across countries.

PRISM (Kirk et al., NeurIPS 2024): 1,396 people born in 75 countries score several model replies
per prompt. A shared reward basis (K taste dimensions over a sentence embedding) is learned from 80%
of people. For each unseen person only a K-number vector is fitted, from k of their choices, and we
predict which reply they score higher on their other choices.

Run: .venv/bin/python t2_prism.py
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import DATA, rng, save, split_people

K, KS, EPOCHS = 16, [0, 2, 5, 10], 400
REG_W, REG_B = 1e-3, 1e-4  # tuned on seen people's held-out answers (tune_reg), never on test people
ROOT = DATA / "prism"
EMB = os.environ.get("LGM_PRISM_EMB", "emb.npy")  # emb_qwen3e4b.npy: Qwen3-Embedding-4B from modal_app.py


def embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    return model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False)


def load() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    utt = pd.read_json(ROOT / "utterances.jsonl", lines=True)
    survey = pd.read_json(ROOT / "survey.jsonl", lines=True).set_index("user_id")
    cache = ROOT / EMB
    if cache.exists():
        emb = np.load(cache).astype(np.float32)
    else:
        emb = embed((utt.user_prompt.str[:300] + "\n\n" + utt.model_response.str[:1200]).tolist())
        np.save(cache, emb)
    return utt, emb, survey


def pairs(utt: pd.DataFrame) -> pd.DataFrame:
    """Every two replies in one interaction with different scores; label 1 if the first scored higher."""
    rows = []
    for (user, inter), d in utt.groupby(["user_id", "interaction_id"]):
        idx, sc = d.index.to_numpy(), d.score.to_numpy()
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if sc[i] != sc[j]:
                    rows.append((user, inter, idx[i], idx[j], int(sc[i] > sc[j])))
    return pd.DataFrame(rows, columns=["user", "inter", "a", "b", "y"])


def train_basis(p: pd.DataFrame, emb: np.ndarray, users: list) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Shared w0 (everyone), basis B (K x d) and one K-vector per training person, by logistic loss."""
    torch.manual_seed(0)
    uix = {u: i for i, u in enumerate(users)}
    diff = torch.tensor(emb[p.a.to_numpy()] - emb[p.b.to_numpy()], dtype=torch.float32)
    y = torch.tensor(p.y.to_numpy(), dtype=torch.float32)
    who = torch.tensor(p.user.map(uix).to_numpy())
    d = emb.shape[1]
    w0 = torch.zeros(d, requires_grad=True)
    basis = (0.05 * torch.randn(K, d)).requires_grad_()
    w = torch.zeros(len(users), K, requires_grad=True)
    opt = torch.optim.Adam([w0, basis, w], lr=0.02)
    for _ in range(EPOCHS):
        opt.zero_grad()
        logit = diff @ w0 + ((diff @ basis.T) * w[who]).sum(1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
        loss = loss + REG_W * (w ** 2).sum(1).mean() + REG_B * (basis ** 2).sum()
        loss.backward()
        opt.step()
    return w0.detach(), basis.detach(), {u: w[i].detach().numpy() for u, i in uix.items()}


def fit_person(z: np.ndarray, y: np.ndarray, offset: np.ndarray, prior: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """K-number personal vector: Newton steps on logistic loss, shared reward as a fixed offset."""
    w = prior.copy()
    diff_k, y_k = z, y
    for _ in range(25):
        p = 1 / (1 + np.exp(-(offset + diff_k @ w)))
        grad = diff_k.T @ (p - y_k) + lam * (w - prior)
        hess = (diff_k.T * (p * (1 - p))) @ diff_k + lam * np.eye(len(w))
        w -= np.linalg.solve(hess, grad)
    return w


def group_of(survey: pd.DataFrame, u: str) -> tuple:
    loc = survey.at[u, "location"]
    return (loc["birth_region"], survey.at[u, "age"], survey.at[u, "gender"])


def evaluate(p, emb, survey, w0, basis, train_vecs, test_users) -> tuple[dict, dict]:
    g = rng(3)
    groups = {}
    for u, v in train_vecs.items():
        for key in (group_of(survey, u), group_of(survey, u)[:1]):
            groups.setdefault(key, []).append(v)
    mean_all = np.mean(list(train_vecs.values()), axis=0)
    demo = lambda u: np.mean(groups.get(group_of(survey, u), groups.get(group_of(survey, u)[:1], [mean_all])), axis=0)
    b, w0n = basis.numpy(), w0.numpy()
    rows, vecs = [], {}
    for u, d in p[p.user.isin(test_users)].groupby("user"):
        inters = g.permutation(d.inter.unique())
        if len(inters) < 15:
            continue
        ev = d[d.inter.isin(inters[10:])]
        z_ev = (emb[ev.a] - emb[ev.b]) @ b.T
        base_ev = (emb[ev.a] - emb[ev.b]) @ w0n
        for k in KS:
            cal = d[d.inter.isin(inters[:k])]
            z_cal = (emb[cal.a] - emb[cal.b]) @ b.T
            base_cal = (emb[cal.a] - emb[cal.b]) @ w0n
            for name, prior in (("everyone", mean_all), ("demographics", demo(u))):
                vec = prior if k == 0 else fit_person(z_cal, cal.y.to_numpy(float), base_cal, prior)
                acc = float(np.mean(((base_ev + z_ev @ vec) > 0) == ev.y.astype(bool)))
                label = name if k == 0 else f"vector k={k}" + (" +demo" if name == "demographics" else "")
                rows.append({"user": u, "region": group_of(survey, u)[0], "label": label, "acc": acc})
                if k == 10 and name == "everyone":
                    vecs[u] = vec
    df = pd.DataFrame(rows).drop_duplicates(["user", "label"])
    by_region = df.pivot_table(index="region", columns="label", values="acc").round(4)
    counts = df[df.label == "everyone"].region.value_counts()
    out = {"people": int(df.user.nunique()), "accuracy": df.groupby("label").acc.mean().round(4).to_dict(),
           "by_region": {r: {**by_region.loc[r].to_dict(), "people": int(counts[r])} for r in by_region.index}}
    return out, vecs


def privacy(train_vecs: dict, test_vecs: dict, survey: pd.DataFrame) -> dict:
    keep = lambda us: [u for u in us if survey.at[u, "gender"] in ("Male", "Female")]
    tr, te = keep(train_vecs), keep(test_vecs)
    clf = LogisticRegression(max_iter=2000).fit(np.array([train_vecs[u] for u in tr]),
                                                [survey.at[u, "gender"] == "Female" for u in tr])
    auc = roc_auc_score([survey.at[u, "gender"] == "Female" for u in te],
                        clf.predict_proba(np.array([test_vecs[u] for u in te]))[:, 1])
    return {"people": len(te), "gender_auc_from_vector": float(auc)}


def tune_reg(p_train: pd.DataFrame, emb: np.ndarray, users: list) -> dict:
    """Seen people only: hold out 30% of each one's interactions and compare shared vs personal."""
    global REG_W
    g = rng(1)
    held = set()
    for _, d in p_train.groupby("user"):
        ints = d.inter.unique()
        held |= set(g.choice(ints, max(1, int(0.3 * len(ints))), replace=False))
    fit, ev = p_train[~p_train.inter.isin(held)], p_train[p_train.inter.isin(held)]
    diff = emb[ev.a.to_numpy()] - emb[ev.b.to_numpy()]
    y = ev.y.astype(bool).to_numpy()
    out = {}
    for reg in (0.001, 0.03, 0.3, 3.0):
        REG_W = reg
        w0, basis, vecs = train_basis(fit, emb, users)
        shared = diff @ w0.numpy()
        personal = shared + ((diff @ basis.numpy().T) * np.array([vecs[u] for u in ev.user])).sum(1)
        out[reg] = {"shared": round(float(np.mean((shared > 0) == y)), 4),
                    "personal": round(float(np.mean((personal > 0) == y)), 4)}
    return out


def main() -> None:
    global REG_W
    utt, emb, survey = load()
    p = pairs(utt)
    train_users, test_users = split_people(p.user.to_numpy(), 0.2, seed=0)
    tuning = tune_reg(p[p.user.isin(train_users)], emb, sorted(train_users))
    REG_W = max(tuning, key=lambda r: tuning[r]["personal"])
    w0, basis, train_vecs = train_basis(p[p.user.isin(train_users)], emb, sorted(train_users))
    person, test_vecs = evaluate(p, emb, survey, w0, basis, train_vecs, test_users)
    result = {"dataset": "PRISM", "taste_dims": K, "reg_w": REG_W, "pairs": len(p),
              "train_people": len(train_users), "seen_people_heldout": tuning,
              "person": person, "privacy": privacy(train_vecs, test_vecs, survey)}
    result["embedder"] = "MiniLM-L6" if EMB == "emb.npy" else EMB
    print(save("t2_prism" if EMB == "emb.npy" else "t2_prism_qwen3e4b", result))
    print(person["accuracy"], result["privacy"])


if __name__ == "__main__":
    main()
