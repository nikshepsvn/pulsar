"""Test 8: visual taste with a rich profile to beat — does a vector still win?

PARA (Yang et al., CVPR 2022): 438 people rate the aesthetics of 31,220 photos (807k ratings), and
each person's profile is recorded: age, gender, education, art and photography experience, and Big
Five personality. Five folds over people; the shared taste dimensions come from the training folds.
For each unseen person we compare three priors with a vector fitted on k of their ratings:
everyone, census (age, gender, education), and the full profile (census + art and photography
experience + personality).

Run: .venv/bin/python t8_para.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import t1_movielens as mf
from common import DATA, rng, save

FOLDS, KS, MIN_RATINGS = 5, [0, 5, 10, 20, 40, 100], 300
CENSUS = ["age", "gender", "EducationalLevel"]
PROFILE = CENSUS + ["artExperience", "photographyExperience"]
BIG5 = ["personality-E", "personality-A", "personality-N", "personality-O", "personality-C"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    root = DATA / "para" / "PARA" / "annotation"
    d = pd.read_csv(root / "PARA-Images.csv", usecols=["imageName", "userId", "aestheticScore"])
    people = pd.read_csv(root / "PARA-UserInfo.csv").set_index("userId")
    d["item"] = d.imageName.astype("category").cat.codes
    d["user"] = d.userId.map({u: i for i, u in enumerate(people.index)})
    people.index = range(len(people))
    return d.rename(columns={"aestheticScore": "r"})[["user", "item", "r"]].dropna(), people


def features(people: pd.DataFrame, kind: str) -> np.ndarray:
    cols = CENSUS if kind == "census" else PROFILE
    x = pd.get_dummies(people[cols].astype(str)).to_numpy(float)
    if kind == "profile":
        big5 = people[BIG5].to_numpy(float)
        x = np.hstack([x, (big5 - big5.mean(0)) / big5.std(0)])
    return x


def prior_fn(people: pd.DataFrame, kind: str, train_vecs: dict):
    x_all = features(people, kind)
    ids = list(train_vecs)
    x = np.hstack([x_all[ids], np.ones((len(ids), 1))])
    coef = np.linalg.solve(x.T @ x + 1.0 * np.eye(x.shape[1]), x.T @ np.array([train_vecs[u] for u in ids]))
    return lambda u: np.append(x_all[u], 1.0) @ coef


def main() -> None:
    mf.ITERS = 8
    ratings, people = load()
    order = rng(0).permutation(len(people))
    g = rng(7)
    rows, vec_rows = [], []
    for fold in range(FOLDS):
        test_ids = set(order[fold::FOLDS])
        mu, item_mat, train_vecs = mf.als(ratings[~ratings.user.isin(test_ids)], ratings.item.max() + 1)
        priors = {"everyone": lambda u, m=np.mean(list(train_vecs.values()), axis=0): m,
                  "census": prior_fn(people, "census", train_vecs), "profile": prior_fn(people, "profile", train_vecs)}
        for u, d in ratings[ratings.user.isin(test_ids)].groupby("user"):
            if len(d) < MIN_RATINGS:
                continue
            o = g.permutation(len(d))
            its, r = d.item.to_numpy()[o], d.r.to_numpy()[o]
            ev_its, ev_r = its[max(KS):], r[max(KS):]
            for k in KS:
                for name, prior in priors.items():
                    if k > 0 and name == "census":
                        continue
                    vec = mf.fit_person(mu, item_mat, its[:k], r[:k], prior(u))
                    p = mf.predict(mu, item_mat, vec, ev_its)
                    label = name if k == 0 else f"vector k={k}" + (" +profile" if name == "profile" else "")
                    rows.append({"user": u, "label": label, "rmse": float(np.sqrt(np.mean((p - ev_r) ** 2))),
                                 "pair_acc": mf.pair_accuracy(p, ev_r, g)})
            vec_rows.append((u, mf.fit_person(mu, item_mat, its[:100], r[:100], priors["everyone"](u))))
        print(f"fold {fold} done", flush=True)
    df = pd.DataFrame(rows)
    ids = [u for u, _ in vec_rows]
    vecs = np.array([v for _, v in vec_rows])
    leak = {}
    for col, pos in (("gender", "female"), ("artExperience", "proficient")):
        y = (people.loc[ids, col] == pos).to_numpy()
        folds = rng(2).permutation(len(y)) % 5
        s = np.zeros(len(y))
        for f in range(5):
            s[folds == f] = LogisticRegression(max_iter=2000).fit(vecs[folds != f], y[folds != f]).predict_proba(vecs[folds == f])[:, 1]
        leak[f"{col}={pos} auc"] = round(float(roc_auc_score(y, s)), 4)
    result = {"dataset": "PARA", "ratings": len(ratings), "people": len(people), "people_scored": int(df.user.nunique()),
              "by_model": df.groupby("label")[["rmse", "pair_acc"]].mean().round(4).to_dict(orient="index"),
              "privacy_from_100_rating_vector": leak}
    print(save("t8_para", result))
    print(result)


if __name__ == "__main__":
    main()
