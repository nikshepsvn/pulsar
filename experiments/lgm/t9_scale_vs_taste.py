"""Test 9: how much of a personal vector's gain is just the person's rating scale?

A "scale-only" fit learns one number from k ratings, the person's offset (generous or harsh), and
keeps everyone's average taste. The full vector also learns which kinds of items they prefer.
If scale-only captures most of the error reduction, people differ more in how they rate than in
what they prefer. Pairwise accuracy (which of two items they rated higher) ignores the offset, so
only real preference can move it. One fold of MovieLens-1M and PARA.

Run: .venv/bin/python t9_scale_vs_taste.py
"""
import numpy as np
import pandas as pd

import t1_movielens as mf
import t8_para
from common import ridge, rng, save

K = 20


def scale_only(mu, item_mat, its, r, prior) -> np.ndarray:
    resid = r - mf.predict(mu, item_mat, prior, its)
    vec = prior.copy()
    vec[mf.RANK] += ridge(np.ones((len(its), 1)), resid, mf.LAM_USER)[0]
    return vec


def run(name: str, ratings: pd.DataFrame, min_ratings: int) -> dict:
    users = rng(0).permutation(ratings.user.unique())
    test_ids = set(users[::5])
    mu, item_mat, train_vecs = mf.als(ratings[~ratings.user.isin(test_ids)], ratings.item.max() + 1)
    prior = np.mean(list(train_vecs.values()), axis=0)
    g = rng(7)
    rows = []
    for u, d in ratings[ratings.user.isin(test_ids)].groupby("user"):
        if len(d) < min_ratings:
            continue
        o = g.permutation(len(d))
        its, r = d.item.to_numpy()[o], d.r.to_numpy()[o]
        ev_its, ev_r = its[40:], r[40:]
        for label, vec in (("everyone", prior), ("scale only", scale_only(mu, item_mat, its[:K], r[:K], prior)),
                           ("full vector", mf.fit_person(mu, item_mat, its[:K], r[:K], prior))):
            p = mf.predict(mu, item_mat, vec, ev_its)
            rows.append({"label": label, "rmse": float(np.sqrt(np.mean((p - ev_r) ** 2))),
                         "pair_acc": mf.pair_accuracy(p, ev_r, rng(int(u)))})
    df = pd.DataFrame(rows).groupby("label")[["rmse", "pair_acc"]].mean()
    gain_full = df.rmse["everyone"] - df.rmse["full vector"]
    gain_scale = df.rmse["everyone"] - df.rmse["scale only"]
    return {"dataset": name, "k": K, "by_model": df.round(4).to_dict(orient="index"),
            "share_of_error_reduction_from_scale": round(float(gain_scale / gain_full), 3)}


def main() -> None:
    mf.ITERS = 8
    ml, _ = mf.load()
    para, _ = t8_para.load()
    result = {"movielens": run("MovieLens-1M", ml, 60), "para": run("PARA", para, 300)}
    print(save("t9_scale_vs_taste", result))
    print(result)


if __name__ == "__main__":
    main()
