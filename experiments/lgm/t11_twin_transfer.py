"""Test 11: does a person's vector carry from one part of life to another?

Twin-2K-500 (Toubia et al., 2025): 2,058 representative US adults each answer ~500 questions
across personality, cognitive tests, economic preferences, 40 priced purchase decisions and
heuristics-and-biases items. Answers are z-scored per question. Shared dimensions are learned
from 80% of people across all domains; for each unseen person we fit their vector from ONE
domain only and predict another. Compared with: everyone's average, demographics, the person's
answer style alone (a single offset), and a vector fitted inside the target domain (the ceiling).

Run: .venv/bin/python t11_twin_transfer.py
"""
import json

import numpy as np
import pandas as pd

import t1_movielens as mf
from common import DATA, ridge, rng, save

DOMAINS = {"Personality": "personality", "Cognitive tests": "cognitive", "Economic preferences": "economic",
           "Product Preferences - Pricing": "buying", "Non-experimental heuristics and biases": "heuristics"}
K_IN_DOMAIN = 20


def load() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    root = DATA / "twin"
    resp = pd.read_csv(root / "wave1_3_response.csv").set_index("pid")
    catalog = json.load(open(root / "question_catalog.json"))
    domain_of, demo_cols = {}, []
    for q in catalog:
        block = (q.get("BlockName") or "").strip()  # the catalog pads some block names with spaces
        for col in q.get("csv_columns", []):
            if block == "Demographics":
                demo_cols.append(col)
            elif block in DOMAINS and q.get("QuestionType") in ("MC", "Matrix", "Slider"):
                domain_of[col] = DOMAINS[block]
    cols = [c for c in domain_of if c in resp and pd.api.types.is_numeric_dtype(resp[c])
            and resp[c].notna().mean() > 0.5 and resp[c].nunique() > 1]
    demo = resp[[c for c in demo_cols if c in resp]].astype(str)
    return resp[cols], {c: domain_of[c] for c in cols}, demo


def long_format(z: pd.DataFrame, people) -> pd.DataFrame:
    sub = z.loc[people].copy()
    sub.columns = range(sub.shape[1])
    out = sub.stack().reset_index()
    out.columns = ["user", "item", "r"]
    return out.dropna()  # newer pandas keeps missing answers in stack()


def learned_mappings(z: pd.DataFrame, col_domain: np.ndarray, train, domains) -> dict:
    """Supervised transfer, the most generous test: on training people, ridge-regress every
    target-domain answer on the top 16 principal components of the source-domain answers."""
    zt = z.loc[train].fillna(0).to_numpy()
    out = {}
    for src in domains:
        xs = zt[:, col_domain == src]
        mean = xs.mean(0)
        _, _, vt = np.linalg.svd(xs - mean, full_matrices=False)
        comps = vt[:16].T
        feats = np.hstack([(xs - mean) @ comps, np.ones((len(xs), 1))])
        for tgt in domains:
            if tgt == src:
                continue
            y = zt[:, col_domain == tgt]
            w = np.linalg.solve(feats.T @ feats + 10.0 * np.eye(feats.shape[1]), feats.T @ y)
            out[(src, tgt)] = lambda v, m=mean, c=comps, w=w: np.append((v - m) @ c, 1.0) @ w
    return out


def main() -> None:
    mf.ITERS = 10
    answers, domain_of, demo = load()
    people = rng(0).permutation(answers.index.to_numpy())
    test, train = people[: len(people) // 5], people[len(people) // 5:]
    z = (answers - answers.loc[train].mean()) / answers.loc[train].std()
    col_domain = np.array([domain_of[c] for c in answers.columns])
    mu, item_mat, train_vecs = mf.als(long_format(z, train), z.shape[1])
    everyone = np.mean(list(train_vecs.values()), axis=0)

    x_all = pd.get_dummies(demo).to_numpy(float)
    pos = {p: i for i, p in enumerate(demo.index)}
    tr_x = np.hstack([x_all[[pos[p] for p in train_vecs]], np.ones((len(train_vecs), 1))])
    coef = np.linalg.solve(tr_x.T @ tr_x + 3.0 * np.eye(tr_x.shape[1]), tr_x.T @ np.array(list(train_vecs.values())))
    demo_vec = lambda p: np.append(x_all[pos[p]], 1.0) @ coef

    domains = sorted(set(col_domain))
    mapping = learned_mappings(z, col_domain, train, domains)
    g = rng(5)
    rows = []
    for p in test:
        vals = z.loc[p].to_numpy()
        seen = ~np.isnan(vals)
        for src in domains:
            s_items = np.flatnonzero((col_domain == src) & seen)
            vec_src = mf.fit_person(mu, item_mat, s_items, vals[s_items], everyone)
            style = everyone.copy()
            style[mf.RANK] += ridge(np.ones((len(s_items), 1)), vals[s_items] - mf.predict(mu, item_mat, everyone, s_items), mf.LAM_USER)[0]
            for tgt in domains:
                if tgt == src:
                    continue
                t_items = np.flatnonzero((col_domain == tgt) & seen)
                cal = g.choice(t_items, min(K_IN_DOMAIN, len(t_items) // 2), replace=False)
                ev = np.setdiff1d(t_items, cal)
                vec_in = mf.fit_person(mu, item_mat, cal, vals[cal], everyone)
                content_only = vec_src.copy()
                content_only[mf.RANK] = everyone[mf.RANK]
                for label, vec in (("everyone", everyone), ("demographics", demo_vec(p)), ("answer style only", style),
                                   ("vector from other domain", vec_src), ("other-domain vector, style removed", content_only),
                                   (f"vector in-domain k={K_IN_DOMAIN}", vec_in)):
                    err = mf.predict(mu, item_mat, vec, ev) - vals[ev]
                    rows.append({"src": src, "tgt": tgt, "label": label, "mse": float(np.mean(err ** 2))})
                pred = mapping[(src, tgt)](np.nan_to_num(vals[col_domain == src]))
                tgt_cols = np.flatnonzero(col_domain == tgt)
                keep = np.isin(tgt_cols, ev)
                rows.append({"src": src, "tgt": tgt, "label": "learned mapping from other domain",
                             "mse": float(np.mean((pred[keep] - vals[tgt_cols[keep]]) ** 2))})
    df = pd.DataFrame(rows).groupby(["src", "tgt", "label"]).mse.mean().unstack("label")
    gain = lambda m: (100 * (1 - df[m] / df["everyone"])).round(1)
    pairs = pd.DataFrame({m: gain(m) for m in df.columns if m != "everyone"})
    result = {"dataset": "Twin-2K-500", "people_tested": len(test), "questions": int(z.shape[1]),
              "questions_per_domain": pd.Series(col_domain).value_counts().to_dict(),
              "metric": "% less squared error than everyone's average, on z-scored answers",
              "average_over_pairs": pairs.mean().round(1).to_dict(),
              "by_target": pairs.groupby("tgt").mean().round(1).to_dict(orient="index"),
              "pairs": {f"{s} -> {t}": r for (s, t), r in pairs.to_dict(orient="index").items()}}
    print(save("t11_twin_transfer", result))
    print(json.dumps({k: result[k] for k in ("questions_per_domain", "average_over_pairs", "by_target")}, indent=1))


if __name__ == "__main__":
    main()
