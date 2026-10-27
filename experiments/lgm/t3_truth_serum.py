"""Test 3: does paying by truth serum keep honest minority answers, and what do cheaters earn?

Simulated rooms of 50 on two-option taste questions. Each question has a true share p of people
who prefer A, drawn from a prior everyone knows (Beta(a, b), new per question). Honest people
answer their own taste and predict the room with their posterior, so people who like A expect
more A (the false-consensus effect the truth serum relies on).

Pay rules: majority (paid for matching the room's majority), BTS (Prelec 2004, alpha = 1), and
RBTS (Witkowski & Parkes 2012, binary, works for n >= 3). Strategies replacing some honest
people: herder (always the expected majority), LLM bot (knows the room roughly, answers its
majority), random clicker, and a colluding ring (all answer A and predict A is rare).

Run: .venv/bin/python t3_truth_serum.py
"""
import numpy as np

from common import rng, save

N, QUESTIONS, EPS = 50, 20000, 1e-3


def bts(ans: np.ndarray, pred: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Prelec's score per person with Laplace-smoothed frequencies; pred is each person's P(A).
    alpha = 0 keeps only the information score (no reward for guessing the room)."""
    n = len(ans)
    xa = (ans.sum() + 1) / (n + 2)
    x = np.array([1 - xa, xa])
    y = np.clip(np.stack([1 - pred, pred], 1), EPS, 1 - EPS)
    log_ybar = np.log(y).mean(0)
    info = np.log(x[ans]) - log_ybar[ans]
    pred_score = (x * (np.log(y) - np.log(x))).sum(1)
    return info + alpha * pred_score


def rbts(ans: np.ndarray, pred: np.ndarray, g: np.random.Generator) -> np.ndarray:
    """Robust BTS: shadow the reference's prediction toward your answer, score both against a peer."""
    n = len(ans)
    j = (np.arange(n) + g.integers(1, n, n)) % n
    k = (j + g.integers(1, n - 1, n)) % n
    k = np.where(k == np.arange(n), (k + 1) % n, k)
    yj = pred[j]
    delta = np.minimum(yj, 1 - yj)
    shadow = np.where(ans == 1, yj + delta, yj - delta)
    quad = lambda y, w: 2 * np.where(w == 1, y, 1 - y) - (y ** 2 + (1 - y) ** 2)
    return quad(shadow, ans[k]) + quad(pred, ans[k])


def majority(ans: np.ndarray) -> np.ndarray:
    return (ans == int(ans.mean() > 0.5)).astype(float)


def all_rules(ans: np.ndarray, pred: np.ndarray, g: np.random.Generator) -> dict:
    return {"majority": majority(ans), "bts": bts(ans, pred), "bts info only": bts(ans, pred, 0.0),
            "rbts": rbts(ans, pred, g)}


def room(g, strategy: str, share_bad: float) -> dict:
    """One question: honest answers and predictions, with some people replaced by a strategy."""
    a, b = g.uniform(1, 8, 2)
    p = g.beta(a, b)
    ans = (g.random(N) < p).astype(int)
    pred = np.where(ans == 1, (a + 1) / (a + b + 1), a / (a + b + 1))
    bad = g.random(N) < share_bad
    prior_mean = a / (a + b)
    if strategy == "herder":
        ans[bad], pred[bad] = int(prior_mean > 0.5), prior_mean
    elif strategy.startswith("llm bot"):
        # Strong bot knows the room's share to within 0.10; weak one to within 0.25, closer to
        # what SimBench measures for frontier models asked to simulate a population.
        guess = np.clip(p + g.normal(0, 0.25 if "weak" in strategy else 0.1), 0.01, 0.99)
        ans[bad], pred[bad] = int(guess > 0.5), guess
    elif strategy == "random":
        ans[bad], pred[bad] = g.integers(0, 2, bad.sum()), 0.5
    elif strategy == "ring":
        ans[bad], pred[bad] = 1, 0.05
    return {"p": p, "ans": ans, "pred": pred, "bad": bad}


def pay_gap(strategy: str, share_bad: float, seed: int) -> dict:
    """Average pay of the strategy minus average pay of honest people in the same rooms."""
    g = rng(seed)
    gaps = {}
    for _ in range(QUESTIONS // 4):
        r = room(g, strategy, share_bad)
        if r["bad"].sum() == 0 or r["bad"].all():
            continue
        for name, pay in all_rules(r["ans"], r["pred"], g).items():
            gaps.setdefault(name, []).append(pay[r["bad"]].mean() - pay[~r["bad"]].mean())
    return {k: float(np.mean(v)) for k, v in gaps.items()}


def lying_gain(seed: int) -> dict:
    """The incentive test: a person whose honest taste is the expected minority switches to the
    expected majority answer (and the matching prediction). Positive = lying pays."""
    g = rng(seed)
    out = {}
    for _ in range(QUESTIONS * 4):
        r = room(g, "honest", 0.0)
        a_is_minority = r["pred"][r["ans"] == 1].mean() < 0.5 if (r["ans"] == 1).any() else True
        minority_answer = 1 if a_is_minority else 0
        # A random person, kept only if their taste is the minority one: conditions on their own
        # signal. (Picking "someone who answered A" would average over the prior instead.)
        i = int(g.integers(0, N))
        if r["ans"][i] != minority_answer:
            continue
        honest = all_rules(r["ans"], r["pred"], rng(seed + 1000))
        ans, pred = r["ans"].copy(), r["pred"].copy()
        others = np.flatnonzero(ans != minority_answer)
        ans[i] = 1 - minority_answer
        pred[i] = r["pred"][others[0]] if len(others) else 1 - pred[i]
        lied = all_rules(ans, pred, rng(seed + 1000))
        for name in honest:
            out.setdefault(name, []).append(lied[name][i] - honest[name][i])
    return {k: float(np.mean(v)) for k, v in out.items()}


def contamination_sweep(seed: int) -> dict:
    """How much of a room can cheat before cheating beats honesty, per rule."""
    out = {}
    for s_i, strategy in enumerate(("herder", "llm bot", "llm bot weak", "ring")):
        for f_i, share in enumerate((0.05, 0.1, 0.2, 0.3, 0.4)):
            gap = pay_gap(strategy, share, seed + 10 * s_i + f_i)
            out.setdefault(strategy, {})[str(share)] = {k: round(gap[k], 4) for k in ("majority", "bts", "rbts")}
    return out


def best_response_record(seed: int) -> dict:
    """If people answer whatever pays best, what share of A does the network record?

    Under majority pay a minority taste holder should report the expected majority, so the record
    collapses toward it. Under BTS honest reporting is the equilibrium (Prelec), so the record stays
    the true share. Error is |recorded share - true share| over questions.
    """
    g = rng(seed)
    errs_major, errs_truth = [], []
    for _ in range(QUESTIONS):
        a, b = g.uniform(1, 8, 2)
        p = g.beta(a, b)
        honest = (g.random(N) < p).astype(int)
        herd = np.full(N, int(a / (a + b) > 0.5))
        errs_major.append(abs(herd.mean() - p))
        errs_truth.append(abs(honest.mean() - p))
    return {"majority_pay_record_error": float(np.mean(errs_major)),
            "truth_serum_record_error": float(np.mean(errs_truth))}


def main() -> None:
    result = {
        "room_size": N, "questions": QUESTIONS,
        "minority_gain_from_lying": lying_gain(4),
        "strategy_minus_honest_pay": contamination_sweep(2),
        "recorded_distribution": best_response_record(9),
    }
    print(save("t3_truth_serum", result))
    for k, v in result.items():
        print(k, v)


if __name__ == "__main__":
    main()
