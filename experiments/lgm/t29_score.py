"""Score test 29 (t29_probe.py): points off and miss per domain for each way of reading LGM.

Run: python t29_score.py results/t29_probe.json
"""
import json
import sys

import numpy as np


def points_off(p: np.ndarray, t: np.ndarray) -> float:
    return 100 * float(np.abs(p - t).mean())


def miss(p: np.ndarray, t: np.ndarray) -> float:
    m = (p + t) / 2
    kl = lambda a: float(np.sum(np.where(a > 0, a * np.log2(np.clip(a, 1e-12, None) / np.clip(m, 1e-12, None)), 0)))
    return 100 * (kl(p) + kl(t)) / 2


def table(sources: list[str], truth: list, preds: dict[str, list]) -> dict:
    out = {}
    for src in sorted(set(sources)):
        idx = [i for i, s in enumerate(sources) if s == src]
        out[src] = {}
        for name, ps in preds.items():
            pairs = [(np.asarray(ps[i][:len(truth[i])], float), np.asarray(truth[i], float)) for i in idx]
            pairs = [(p / p.sum(), t) for p, t in pairs]
            out[src][name] = {"off": round(np.mean([points_off(p, t) for p, t in pairs]), 2),
                              "miss": round(np.mean([miss(p, t) for p, t in pairs]), 2)}
    names = list(preds)
    out["average"] = {n: {k: round(np.mean([out[s][n][k] for s in out if s != "average"]), 2) for k in ("off", "miss")} for n in names}
    return out


def compose(r: dict) -> dict:
    a, b, every = (np.asarray(r["pairs_preds"][k], dtype=object) for k in ("a", "b", "all"))
    poe, mean = [], []
    for pa, pb, pall in zip(a, b, every):
        pa, pb, pall = (np.clip(np.asarray(x, float), 1e-6, None) for x in (pa, pb, pall))
        poe.append(pa * pb / pall / (pa * pb / pall).sum())
        mean.append((pa + pb) / 2)
    return {"ask the pair": r["pairs_preds"]["pair"], "average the two traits": mean, "combine (a·b/all)": poe}


def main() -> None:
    r = json.load(open(sys.argv[1]))
    bench = {k: r[k] for k in ("lgm_direct", "lgm_probe", "base_direct", "base_probe")}
    print("probe info: lgm", r["lgm_probe_info"], "| base", r["base_probe_info"])
    for name, t in (("benchmark", table(r["bench"]["source"], r["bench_dist"], bench)),
                    ("held-out pairs", table(r["pairs"]["source"], r["pairs_dist"], compose(r)))):
        print(f"\n{name}: points off / miss")
        cols = list(t["average"])
        print(f"{'':14}" + "".join(f"{c:>26}" for c in cols))
        for src, row in t.items():
            print(f"{src:14}" + "".join(f"{row[c]['off']:>16.2f} / {row[c]['miss']:<7.2f}" for c in cols))


if __name__ == "__main__":
    main()
