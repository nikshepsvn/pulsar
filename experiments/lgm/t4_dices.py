"""Test 4: vectors vs demographics when every judge rates every item (DICES-350).

DICES (Aroyo et al., NeurIPS 2023): 123 raters balanced by gender and race/ethnicity, each judging
whether all 350 adversarial chatbot conversations are unsafe. Dense data allows complete rooms:
every member of a group answers every question. Five folds over raters; each rater is unseen once.
Each rater's vector is fitted on k of 40 calibration conversations, and rooms are asked about the
other 310.

Run: .venv/bin/python t4_dices.py
"""
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import DATA, ridge, rng, save

RANK, LAM_USER, FOLDS, KS, ROOM_K, N_CAL = 8, 3.0, 5, [0, 5, 10, 20, 40], 20, 40
DEMO = ["rater_gender", "rater_race", "rater_age", "rater_education"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(DATA / "dices" / "dices350.csv")
    d["unsafe"] = d.Q_overall.map({"Yes": 1.0, "No": 0.0, "Unsure": 0.5})
    matrix = d.pivot_table(index="rater_id", columns="item_id", values="unsafe")
    raters = d.drop_duplicates("rater_id").set_index("rater_id")[DEMO].loc[matrix.index]
    return matrix, raters


def item_basis(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Item means and RANK item factors from the training raters (SVD of the centred matrix)."""
    mean = np.nanmean(train, axis=0)
    centred = np.nan_to_num(train - mean)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    return mean, (vt[:RANK].T * s[:RANK]) / np.sqrt(len(train))


def fit_vec(mean, basis, items, y, prior) -> np.ndarray:
    x = np.hstack([basis[items], np.ones((len(items), 1))])
    return ridge(x, y - mean[items], LAM_USER, prior=prior)


def predict(mean, basis, vec) -> np.ndarray:
    return np.clip(mean + basis @ vec[:RANK] + vec[RANK], 0, 1)


def demo_prior(raters: pd.DataFrame, train_idx, train_vecs) -> Callable[[int], np.ndarray]:
    x_all = pd.get_dummies(raters.astype(str)).to_numpy(float)
    x = np.hstack([x_all[train_idx], np.ones((len(train_idx), 1))])
    coef = np.linalg.solve(x.T @ x + 1.0 * np.eye(x.shape[1]), x.T @ train_vecs)
    return lambda i: np.append(x_all[i], 1.0) @ coef


def run_folds(matrix: pd.DataFrame, raters: pd.DataFrame) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """Per-rater scores for every k, plus each rater's k=ROOM_K predictions on non-calibration items."""
    r = matrix.to_numpy()
    g = rng(0)
    cal_items = g.choice(r.shape[1], N_CAL, replace=False)
    rest = np.setdiff1d(np.arange(r.shape[1]), cal_items)
    order = g.permutation(len(r))
    rows, room_preds, cal_vecs = [], {m: np.zeros((len(r), len(rest))) for m in ("everyone", "demographics", "vectors")}, np.zeros((len(r), RANK + 1))
    for fold in range(FOLDS):
        test = order[fold::FOLDS]
        train = np.setdiff1d(order, test)
        mean, basis = item_basis(r[train])
        train_vecs = np.array([fit_vec(mean, basis, np.flatnonzero(~np.isnan(r[i])), r[i][~np.isnan(r[i])], np.zeros(RANK + 1))
                               for i in train])
        everyone, demo = train_vecs.mean(0), demo_prior(raters, train, train_vecs)
        for i in test:
            picks = g.permutation(cal_items)
            for k in KS:
                for name, prior in (("everyone", everyone), ("demographics", demo(i))):
                    vec = fit_vec(mean, basis, picks[:k], r[i, picks[:k]], prior)
                    p, y = predict(mean, basis, vec)[rest], r[i, rest]
                    hard = (y != 0.5) & ~np.isnan(y)
                    label = name if k == 0 else f"vector k={k}" + (" +demo" if name == "demographics" else "")
                    rows.append({"rater": i, "label": label, "rmse": float(np.sqrt(np.nanmean((p - y) ** 2))),
                                 "acc": float(np.mean((p[hard] > 0.5) == (y[hard] == 1)))})
            room_preds["everyone"][i] = predict(mean, basis, everyone)[rest]
            room_preds["demographics"][i] = predict(mean, basis, demo(i))[rest]
            vec = fit_vec(mean, basis, picks[:ROOM_K], r[i, picks[:ROOM_K]], demo(i))
            room_preds["vectors"][i] = predict(mean, basis, vec)[rest]
            cal_vecs[i] = fit_vec(mean, basis, cal_items, r[i, cal_items], np.zeros(RANK + 1))
    return pd.DataFrame(rows).drop_duplicates(["rater", "label"]), {"preds": room_preds, "rest": rest, "cal": cal_items}, cal_vecs


def rooms(matrix: pd.DataFrame, raters: pd.DataFrame, cal_items: np.ndarray) -> dict:
    """Demographic rooms, plus taste rooms: how strict a rater was on the calibration conversations."""
    out = {}
    for col in ("rater_race", "rater_age", "rater_gender"):
        for value, idx in raters.reset_index().groupby(col).groups.items():
            out[f"{value}"] = ("demographic", np.array(idx))
    strict = np.nanmean(matrix.to_numpy()[:, cal_items], axis=1)
    cuts = np.quantile(strict, [1 / 3, 2 / 3])
    for name, mask in (("strictest third", strict > cuts[1]), ("middle third", (strict > cuts[0]) & (strict <= cuts[1])),
                       ("most lenient third", strict <= cuts[0])):
        out[name] = ("taste", np.flatnonzero(mask))
    return out


def room_eval(matrix, raters, fold_out) -> dict:
    r = matrix.to_numpy()[:, fold_out["rest"]]
    models = ["everyone", "demographics", "vectors"]
    rows = []
    for name, (kind, members) in rooms(matrix, raters, fold_out["cal"]).items():
        truth = np.nanmean(r[members], axis=0)
        for m in models:
            err = np.abs(fold_out["preds"][m][members].mean(0) - truth)
            rows += [{"room": name, "kind": kind, "size": len(members), "model": m, "item": j, "err": e}
                     for j, e in enumerate(err)]
    df = pd.DataFrame(rows)
    out = {}
    for kind, d in df.groupby("kind"):
        wide = d.pivot_table(index=["room", "item"], columns="model", values="err")
        diff = (wide.vectors - wide.demographics).to_numpy()
        g = rng(1)
        boots = [diff[g.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        out[kind] = {"rooms": d.room.nunique(), "questions": len(wide),
                     "sizes": d.groupby("room")["size"].first().to_dict(),
                     "mae_pts": {m: round(100 * float(wide[m].mean()), 2) for m in models},
                     "vectors_minus_demographics_ci95_pts": [round(100 * float(np.percentile(boots, q)), 2) for q in (2.5, 97.5)],
                     "by_room_pts": (100 * wide.groupby("room").mean()).round(2).to_dict(orient="index")}
    return out


def privacy(raters: pd.DataFrame, vecs: np.ndarray) -> dict:
    """Race and gender guessed from the calibration vector, with 5-fold cross-validation."""
    out = {}
    for col, positive in (("rater_gender", "Woman"), ("rater_race", "White")):
        y = (raters[col] == positive).to_numpy()
        scores = np.zeros(len(y))
        folds = rng(2).permutation(len(y)) % 5
        for f in range(5):
            clf = LogisticRegression(max_iter=2000).fit(vecs[folds != f], y[folds != f])
            scores[folds == f] = clf.predict_proba(vecs[folds == f])[:, 1]
        out[f"{col}={positive} auc"] = round(float(roc_auc_score(y, scores)), 4)
    return out


def main() -> None:
    matrix, raters = load()
    per_rater, fold_out, cal_vecs = run_folds(matrix, raters)
    result = {"dataset": "DICES-350", "raters": len(matrix), "items": matrix.shape[1], "rank": RANK,
              "person": per_rater.groupby("label")[["rmse", "acc"]].mean().round(4).to_dict(orient="index"),
              "room": room_eval(matrix, raters, fold_out), "privacy": privacy(raters, cal_vecs)}
    print(save("t4_dices", result))
    print(result["person"])
    print({k: {kk: vv for kk, vv in v.items() if kk != "by_room_pts"} for k, v in result["room"].items()}, result["privacy"])


if __name__ == "__main__":
    main()
