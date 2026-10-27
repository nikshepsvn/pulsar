"""Test 1: does a personal taste vector beat demographics for people the model never saw?

MovieLens-1M (6,040 people, 1M ratings, gender/age/occupation). The shared model learns item
"taste dimensions" from 80% of people. For each unseen person we fit only their vector, from k
ratings, and predict the rest. Also asks rooms (gender x age cells) which of two films they
prefer, and checks how much a vector reveals about its owner (test 4).

Run: .venv/bin/python t1_movielens.py
"""
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import DATA, ridge, rng, save

RANK, LAM, ITERS, LAM_USER, FOLDS, ROOM_K = 16, 8.0, 12, 5.0, 5, 20
KS = [0, 5, 10, 20, 40]
AGE_NAMES = {1: "<18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56+"}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    root = DATA / "ml1m" / "ml-1m"
    ratings = pd.read_csv(root / "ratings.dat", sep="::", engine="python", names=["user", "item", "r", "ts"])
    users = pd.read_csv(root / "users.dat", sep="::", engine="python", names=["user", "gender", "age", "occ", "zip"])
    return ratings, users.set_index("user")


def als(train: pd.DataFrame, n_items: int) -> tuple[float, np.ndarray, dict]:
    """Alternating least squares with a bias column: user vector [w, b_u], item vector [v, 1]."""
    mu = train.r.mean()
    g = rng(1)
    items = g.normal(0, 0.1, (n_items, RANK))
    by_user = {u: (d.item.to_numpy(), d.r.to_numpy() - mu) for u, d in train.groupby("user")}
    by_item = {i: (d.user.to_numpy(), d.r.to_numpy() - mu) for i, d in train.groupby("item")}
    users = {u: np.zeros(RANK + 1) for u in by_user}
    item_bias = np.zeros(n_items)
    for _ in range(ITERS):
        for u, (its, y) in by_user.items():
            x = np.hstack([items[its], np.ones((len(its), 1))])
            users[u] = ridge(x, y - item_bias[its], LAM)
        for i, (us, y) in by_item.items():
            w = np.array([users[u] for u in us])
            x = np.hstack([w[:, :RANK], np.ones((len(us), 1))])
            sol = ridge(x, y - w[:, RANK], LAM)
            items[i], item_bias[i] = sol[:RANK], sol[RANK]
    return mu, np.hstack([items, item_bias[:, None]]), users


def demo_features(users: pd.DataFrame, ids) -> np.ndarray:
    cols = pd.get_dummies(users[["gender", "age", "occ"]].astype(str))
    return cols.loc[list(ids)].to_numpy(float)


def demographic_prior(users: pd.DataFrame, vecs: dict) -> Callable[[int], np.ndarray]:
    """Predicts a person's vector from gender, age and occupation: the strongest demographic baseline."""
    ids = list(vecs)
    x = np.hstack([demo_features(users, ids), np.ones((len(ids), 1))])
    y = np.array([vecs[u] for u in ids])
    coef = np.linalg.solve(x.T @ x + 1.0 * np.eye(x.shape[1]), x.T @ y)
    return lambda u: np.append(demo_features(users, [u])[0], 1.0) @ coef


def predict(mu: float, item_mat: np.ndarray, vec: np.ndarray, its: np.ndarray) -> np.ndarray:
    return mu + item_mat[its, :RANK] @ vec[:RANK] + vec[RANK] + item_mat[its, RANK]


def fit_person(mu, item_mat, its, r, prior) -> np.ndarray:
    if len(its) == 0:
        return prior.copy()
    x = np.hstack([item_mat[its, :RANK], np.ones((len(its), 1))])
    return ridge(x, r - mu - item_mat[its, RANK], LAM_USER, prior=prior)


def pair_accuracy(pred: np.ndarray, true: np.ndarray, g: np.random.Generator, n: int = 400) -> float:
    a, b = g.integers(0, len(true), n), g.integers(0, len(true), n)
    keep = true[a] != true[b]
    return float(np.mean((pred[a] > pred[b])[keep] == (true[a] > true[b])[keep]))


def person_eval(ratings, users, mu, item_mat, mean_vec, demo_vec, test_ids) -> pd.DataFrame:
    g = rng(7)
    rows = []
    for u, d in ratings[ratings.user.isin(test_ids)].groupby("user"):
        if len(d) < 60:
            continue
        order = g.permutation(len(d))
        its, r = d.item.to_numpy()[order], d.r.to_numpy()[order]
        ev_its, ev_r = its[40:], r[40:]
        dprior = demo_vec(u)
        for k in KS:
            for name, prior in (("everyone", mean_vec), ("demographics", dprior)):
                vec = fit_person(mu, item_mat, its[:k], r[:k], prior)
                p = predict(mu, item_mat, vec, ev_its)
                label = name if k == 0 else f"vector k={k}" + (" +demo" if name == "demographics" else "")
                rows.append({"user": u, "label": label, "k": k, "rmse": float(np.sqrt(np.mean((p - ev_r) ** 2))),
                             "pair_acc": pair_accuracy(p, ev_r, g)})
    return pd.DataFrame(rows).drop_duplicates(["user", "label"])


def summarize_people(df: pd.DataFrame) -> dict:
    out = df.groupby("label")[["rmse", "pair_acc"]].mean()
    return {"people": int(df.user.nunique()), "by_model": out.round(4).to_dict(orient="index")}


GENRES = ["Sci-Fi", "Horror", "Romance", "Children's", "Film-Noir", "War", "Musical", "Documentary"]


def rooms(ratings, users, test_ids, question_items) -> dict:
    """Demographic rooms (gender x age) and taste rooms (fans of a genre).

    A fan rated at least 5 films of the genre, outside the question films, and averaged 4 or more.
    Only a network that holds people's taste can be asked for a taste room.
    """
    movies = pd.read_csv(DATA / "ml1m" / "ml-1m" / "movies.dat", sep="::", engine="python",
                         names=["item", "title", "genres"], encoding="latin-1").set_index("item")
    test = ratings[ratings.user.isin(test_ids) & ~ratings.item.isin(question_items)]
    out = {f"{g} {AGE_NAMES[a]}": ("demographic", list(m))
           for (g, a), m in users.loc[sorted(test_ids)].groupby(["gender", "age"]).groups.items()}
    for genre in GENRES:
        in_genre = test[test.item.map(movies.genres.str.contains(genre, regex=False))]
        stats = in_genre.groupby("user").r.agg(["count", "mean"])
        out[f"{genre} fans"] = ("taste", stats[(stats["count"] >= 5) & (stats["mean"] >= 4)].index.tolist())
    return out


def room_eval(ratings, users, mu, item_mat, mean_vec, demo_vec, test_ids, k: int = ROOM_K) -> pd.DataFrame:
    """Ask a room which of two popular films it prefers; compare with the room's real ratings."""
    g = rng(11)
    test = ratings[ratings.user.isin(test_ids)]
    question_items = test.item.value_counts().index[:200].to_numpy()
    history = {u: (d.item.to_numpy(), d.r.to_numpy()) for u, d in test.groupby("user")}
    scale = 1.4  # logistic slope on rating gaps, fixed before looking at rooms
    models = ["everyone", "demographics", f"vectors k={k}"]
    rows = []
    for name, (kind, members) in rooms(ratings, users, test_ids, question_items).items():
        piv = test[test.user.isin(members) & test.item.isin(question_items)].pivot_table(
            index="user", columns="item", values="r")
        for _ in range(150):
            a, b = g.choice(question_items, 2, replace=False)
            if a not in piv or b not in piv:
                continue
            both = piv[[a, b]].dropna()
            both = both[both[a] != both[b]]
            if len(both) < 20:
                continue
            preds = {m: [] for m in models}
            for u in both.index:
                its, r = history[u]
                keep = ~np.isin(its, [a, b])
                pick = g.permutation(keep.sum())[:k]
                personal = fit_person(mu, item_mat, its[keep][pick], r[keep][pick], demo_vec(u))
                for m, vec in zip(models, (mean_vec, demo_vec(u), personal)):
                    gap = predict(mu, item_mat, vec, np.array([a, b]))
                    preds[m].append(1 / (1 + np.exp(-scale * (gap[0] - gap[1]))))
            rows.append({"room": name, "kind": kind, "n": len(both), "truth": float(np.mean(both[a] > both[b])),
                         **{m: float(np.mean(v)) for m, v in preds.items()}})
    return pd.DataFrame(rows)


def paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 0) -> list[float]:
    """95% bootstrap interval for mean(a - b) over questions."""
    g, diff = rng(seed), a - b
    boots = [diff[g.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def summarize_rooms(df: pd.DataFrame) -> dict:
    models = ["everyone", "demographics", f"vectors k={ROOM_K}"]
    summary = {}
    for kind, d in df.groupby("kind"):
        err = {m: np.abs(d[m] - d.truth).to_numpy() for m in models}
        split = d[(d.truth > 0.35) & (d.truth < 0.65)]
        summary[kind] = {
            "questions": len(d), "rooms": int(d.room.nunique()), "median_room_size": float(d.n.median()),
            "mae": {m: round(float(err[m].mean()), 4) for m in models},
            "vectors_minus_demographics_mae_ci95": paired_ci(err[models[2]], err["demographics"]),
            "mae_contested": {m: round(float(np.mean(np.abs(split[m] - split.truth))), 4) for m in models},
            "contested_questions": len(split),
            "vectors_closer_share": round(float(np.mean(err[models[2]] < err["demographics"])), 4),
            "by_room": d.assign(err_v=err[models[2]], err_d=err["demographics"]).groupby("room")[["err_d", "err_v"]]
                        .mean().round(4).to_dict(orient="index"),
        }
    summary["examples"] = df.groupby("kind").sample(4, random_state=3).round(3).to_dict(orient="records")
    return summary


def privacy_eval(ratings, users, mu, item_mat, train_vecs, test_ids) -> dict:
    """What a vector reveals: gender from the vector alone, and matching two halves of one person."""
    g = rng(5)
    tr = list(train_vecs)
    clf = LogisticRegression(max_iter=2000).fit(np.array([train_vecs[u] for u in tr]),
                                                (users.loc[tr].gender == "F").to_numpy())
    vecs_a, vecs_b, ids = [], [], []
    zero = np.zeros(RANK + 1)
    for u, d in ratings[ratings.user.isin(test_ids)].groupby("user"):
        if len(d) < 80:
            continue
        order = g.permutation(len(d))
        its, r = d.item.to_numpy()[order], d.r.to_numpy()[order]
        vecs_a.append(fit_person(mu, item_mat, its[:40], r[:40], zero))
        vecs_b.append(fit_person(mu, item_mat, its[40:80], r[40:80], zero))
        ids.append(u)
    va, vb = np.array(vecs_a), np.array(vecs_b)
    auc = roc_auc_score((users.loc[ids].gender == "F").to_numpy(), clf.predict_proba(va)[:, 1])
    na = va[:, :RANK] / np.linalg.norm(va[:, :RANK], axis=1, keepdims=True)
    nb = vb[:, :RANK] / np.linalg.norm(vb[:, :RANK], axis=1, keepdims=True)
    hits = []
    for i in range(len(ids)):
        others = g.choice(np.delete(np.arange(len(ids)), i), 99, replace=False)
        cand = np.append(others, i)
        hits.append(cand[np.argmax(nb[cand] @ na[i])] == i)
    return {"people": len(ids), "gender_auc_from_vector": float(auc),
            "reidentify_top1_of_100": float(np.mean(hits)), "chance_top1": 0.01}


def main() -> None:
    """Five folds of people: everyone is an unseen person exactly once."""
    ratings, users = load()
    order = rng(0).permutation(np.unique(ratings.user))
    people, room_rows, privacy = [], [], None
    for fold in range(FOLDS):
        test_ids = set(order[fold::FOLDS])
        train = ratings[~ratings.user.isin(test_ids)]
        mu, item_mat, train_vecs = als(train, ratings.item.max() + 1)
        mean_vec = np.mean(list(train_vecs.values()), axis=0)
        demo_vec = demographic_prior(users, train_vecs)
        people.append(person_eval(ratings, users, mu, item_mat, mean_vec, demo_vec, test_ids))
        room_rows.append(room_eval(ratings, users, mu, item_mat, mean_vec, demo_vec, test_ids).assign(fold=fold))
        if fold == 0:
            privacy = privacy_eval(ratings, users, mu, item_mat, train_vecs, test_ids)
        print(f"fold {fold} done", flush=True)
    result = {"dataset": "MovieLens-1M", "rank": RANK, "folds": FOLDS, "people_total": len(order),
              "person": summarize_people(pd.concat(people)),
              "room": summarize_rooms(pd.concat(room_rows)), "privacy": privacy}
    print(save("t1_movielens", result))
    print(result["person"], {k: {kk: vv for kk, vv in v.items() if kk != "by_room"}
                             for k, v in result["room"].items() if k != "examples"}, privacy)


if __name__ == "__main__":
    main()
