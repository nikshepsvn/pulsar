"""M0: attacks on slice-ticket hardness.

Every attack here produces the *same slices* an honest miner would (checked for exact
equality), and we time it against the honest computation on the same BLAS engine
(numpy + Apple Accelerate, float64, exact for these integer magnitudes).

The noise layouts mirror crates/pulsar-core/src/noise.rs:
  E = E_L · E_R   (E_L dense n×s, E_R sparse: one +1 and one −1 per column)
  F = F_L · F_R   (F_L sparse: one +1 and one −1 per row, F_R dense s×n)
A slice is P = A'[i-block, chunk] · B'[chunk, j-block]; honest cost t²r per slice, n²r per chunk.

Usage: python attacks.py [--n 2048] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

import numpy as np

T = 64
R = 256
Res = TypeVar("Res")


@dataclass(frozen=True)
class Layout:
    name: str
    kind: str  # RandomSparse | PermCycle | PermPath
    s: int


def inner_maps(kind: str, n: int, r: int, s: int, g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """+1 and −1 positions for each of the n columns of E_R (or rows of F_L)."""
    plus = np.empty(n, dtype=np.int64)
    minus = np.empty(n, dtype=np.int64)
    for ch in range(n // r):
        cols = slice(ch * r, (ch + 1) * r)
        if kind == "RandomSparse":
            a = g.integers(0, s, r)
            b = g.integers(0, s, r)
            b = np.where(a == b, (b + 1) % s, b)
            plus[cols], minus[cols] = a, b
        else:
            perm = g.permutation(s)
            plus[cols] = perm[:r]
            minus[cols] = perm[(np.arange(r) + 1) % r] if kind == "PermCycle" else perm[1 : r + 1]
    return plus, minus


def dense(g: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    return g.integers(-32, 32, size=(rows, cols)).astype(np.float64)


def inputs(g: np.random.Generator, n: int) -> np.ndarray:
    return g.integers(-64, 64, size=(n, n)).astype(np.float64)


def best_of(fn: Callable[[], Res], k: int = 3) -> tuple[float, Res]:
    best = float("inf")
    out = fn()
    for _ in range(k):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def core_times(honest: list[tuple[np.ndarray, np.ndarray]], attack: list[tuple[np.ndarray, np.ndarray]],
               k: int = 5) -> tuple[float, float]:
    """Best-of-k time of the dominant GEMMs only, honest and attack interleaved.

    Operands are prepared (contiguous) beforehand so this measures the arithmetic each
    strategy needs, not numpy copying. Preparation costs are O(n²) or less and reported
    separately where they matter.
    """
    def run(pairs: list[tuple[np.ndarray, np.ndarray]]) -> float:
        t0 = time.perf_counter()
        for x, y in pairs:
            x @ y
        return time.perf_counter() - t0

    th, ta = float("inf"), float("inf")
    for _ in range(k):
        th = min(th, run(honest))
        ta = min(ta, run(attack))
    return th, ta


def honest_pairs(ap: np.ndarray, bp: np.ndarray, r: int) -> list[tuple[np.ndarray, np.ndarray]]:
    n = ap.shape[0]
    return [(np.ascontiguousarray(ap[:, l * r : (l + 1) * r]), np.ascontiguousarray(bp[l * r : (l + 1) * r, :]))
            for l in range(n // r)]


def honest_chunks(ap: np.ndarray, bp: np.ndarray, r: int) -> list[np.ndarray]:
    """All slices, chunk by chunk: the honest miner's work (n²r MACs per chunk)."""
    n = ap.shape[0]
    return [ap[:, l * r : (l + 1) * r] @ bp[l * r : (l + 1) * r, :] for l in range(n // r)]


def rows_touched(plus: np.ndarray, minus: np.ndarray, cols: slice) -> np.ndarray:
    return np.unique(np.concatenate([plus[cols], minus[cols]]))


def segment_sum(rows: np.ndarray, values: np.ndarray, num_rows: int) -> np.ndarray:
    """out[q] = sum of values[k] with rows[k] == q, via one sort and reduceat (fast)."""
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    starts = np.flatnonzero(np.r_[True, sorted_rows[1:] != sorted_rows[:-1]])
    out = np.zeros((num_rows, values.shape[1]))
    out[sorted_rows[starts]] = np.add.reduceat(values[order], starts, axis=0)
    return out


# --------------------------------------------------------------------------------------
# Attack A: linear folds. If the ticket hashed a linear sketch (sum of entries), the
# sketch factors as (row sums of A')·(column sums of B') and the multiply disappears.
# XOR folds leak the same way in their lowest bit.
# --------------------------------------------------------------------------------------
def attack_linear_fold(n: int, g: np.random.Generator) -> dict:
    s = R + 1
    el, fr = dense(g, n, s), dense(g, s, n)
    ep, em = inner_maps("PermPath", n, R, s, g)
    fp, fm = inner_maps("PermPath", n, R, s, g)
    ap = inputs(g, n) + el[:, ep] - el[:, em]
    bp = inputs(g, n) + fr[fp, :] - fr[fm, :]
    nb = n // T

    def honest() -> list[np.ndarray]:
        return [p.reshape(nb, T, nb, T).sum(axis=(1, 3)) for p in honest_chunks(ap, bp, R)]

    def attack() -> list[np.ndarray]:
        out = []
        for l in range(n // R):
            cols = slice(l * R, (l + 1) * R)
            a_sums = ap[:, cols].reshape(nb, T, R).sum(axis=1)  # nb × r
            b_sums = bp[cols, :].reshape(R, nb, T).sum(axis=2)  # r × nb
            out.append(a_sums @ b_sums)
        return out

    th, sk_h = best_of(honest)
    ta, sk_a = best_of(attack)
    equal = all(np.array_equal(x, y) for x, y in zip(sk_h, sk_a))

    # XOR fold: bit 0 of XOR over entries = parity of the sum, so it leaks; bit 1 does not.
    chunks = honest_chunks(ap, bp, R)
    bit0_match, bit1_match, total = 0, 0, 0
    for p, sk in zip(chunks, sk_a):
        blocks = p.astype(np.int64).reshape(nb, T, nb, T).transpose(0, 2, 1, 3).reshape(nb, nb, T * T)
        xor = np.bitwise_xor.reduce(blocks & 0xFFFFFFFF, axis=2)
        pred = sk.astype(np.int64)
        bit0_match += int(np.sum((xor & 1) == (pred & 1)))
        bit1_match += int(np.sum(((xor >> 1) & 1) == ((pred >> 1) & 1)))
        total += nb * nb
    return {
        "attack": "A: linear-sketch fold",
        "slices": total,
        "attack_equals_honest": bool(equal),
        "honest_s": th,
        "attack_s": ta,
        "speedup": th / ta,
        "mac_ratio_attack_over_honest": (2 * n * R + (n // T) ** 2 * R) / (n * n * R),
        "xor_fold_bit0_predicted_fraction": bit0_match / total,
        "xor_fold_bit1_predicted_fraction": bit1_match / total,
        "verdict": "BROKEN for linear or XOR folds; Pulsar's fold scrambles every entry (fmix32) first",
    }


# --------------------------------------------------------------------------------------
# Attack B: zero-input (pure mining). With A = 0, A' = E = E_L·E_R. In chunk l only the
# rows U touched by E_R's ±1s matter, so P = E_L[:, U] · (D_U · B'), cost n²·|U| instead
# of n²·r. If D_U is rank deficient (PermCycle), factor once more for n²·rank.
# --------------------------------------------------------------------------------------
def cycle_factor(d_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact integer factorization of a cycle incidence matrix: columns sum to zero."""
    r = d_u.shape[1]
    x = d_u[:, : r - 1]
    y = np.hstack([np.eye(r - 1), -np.ones((r - 1, 1))])
    assert np.array_equal(x @ y, d_u)
    return x, y


def attack_zero_input(n: int, layout: Layout, g: np.random.Generator) -> dict:
    s = layout.s
    el = dense(g, n, s)
    ep, em = inner_maps(layout.kind, n, R, s, g)
    # B's noise doesn't matter to this attack; give it the final layout.
    fr = dense(g, R + 1, n)
    fp, fm = inner_maps("PermPath", n, R, R + 1, g)
    bp = inputs(g, n) + fr[fp, :] - fr[fm, :]
    ap = el[:, ep] - el[:, em]  # A = 0

    # Precompute per-chunk structure (part of the attacker's cost, timed below).
    def attack() -> tuple[list[np.ndarray], list[int], list[tuple[np.ndarray, np.ndarray]]]:
        out, widths, pairs = [], [], []
        for l in range(n // R):
            cols = slice(l * R, (l + 1) * R)
            u = rows_touched(ep, em, cols)
            pos = {int(q): k for k, q in enumerate(u)}
            b_chunk = bp[cols, :]
            if layout.kind == "PermCycle":
                d_u = np.zeros((len(u), R))
                for c in range(R):
                    d_u[pos[int(ep[l * R + c])], c] += 1
                    d_u[pos[int(em[l * R + c])], c] -= 1
                x, y = cycle_factor(d_u)
                left, right = el[:, u] @ x, y @ b_chunk
                out.append(left @ right)
                pairs.append((np.ascontiguousarray(left), np.ascontiguousarray(right)))
                widths.append(R - 1)
            else:
                idx = np.searchsorted(u, np.concatenate([ep[cols], em[cols]]))
                m = segment_sum(idx, np.vstack([b_chunk, -b_chunk]), len(u))
                left = np.ascontiguousarray(el[:, u])
                out.append(left @ m)
                pairs.append((left, m))
                widths.append(len(u))
        return out, widths, pairs

    th, honest = best_of(lambda: honest_chunks(ap, bp, R))
    ta, (att, widths, pairs) = best_of(attack)
    equal = all(np.array_equal(x, y) for x, y in zip(honest, att))
    width = float(np.mean(widths))
    core_h, core_a = core_times(honest_pairs(ap, bp, R), pairs)
    return {
        "attack": "B: zero-input low-rank (pure mining)",
        "layout": layout.name,
        "s": s,
        "attack_equals_honest": bool(equal),
        "inner_width_used": width,
        "mac_ratio_attack_over_honest": width / R,
        "honest_s": th,
        "attack_s": ta,
        "wall_ratio_attack_over_honest": ta / th,
        "core_gemm_honest_s": core_h,
        "core_gemm_attack_s": core_a,
        "core_ratio_attack_over_honest": core_a / core_h,
        "verdict": ("BROKEN: cheaper than honest" if width < R - 0.5 else "holds: no cheaper than honest")
        if layout.kind != "PermCycle"
        else "negligible: one rank short (1/r)",
    }


# --------------------------------------------------------------------------------------
# Attack D: sparse *outer* factor. If B's noise were F_L(dense)·F_R(sparse), a miner with
# B = 0 computes G = A'_chunk·F_L once per chunk (n·r·s) and every slice column is a
# difference of two columns of G. This is why Pulsar keeps the outer factors dense.
# --------------------------------------------------------------------------------------
def attack_sparse_outer(n: int, g: np.random.Generator) -> dict:
    s = R + 1
    el = dense(g, n, s)
    ep, em = inner_maps("PermPath", n, R, s, g)
    ap = inputs(g, n) + el[:, ep] - el[:, em]
    fl = dense(g, n, s)  # dense F_L (bad layout)
    sp_plus = g.integers(0, s, n)
    sp_minus = (sp_plus + 1 + g.integers(0, s - 1, n)) % s  # sparse F_R columns
    bp = fl[:, sp_plus] - fl[:, sp_minus]  # B = 0, so B' = F

    def attack() -> list[np.ndarray]:
        out = []
        for l in range(n // R):
            cols = slice(l * R, (l + 1) * R)
            gm = ap[:, cols] @ fl[cols, :]  # n × s
            out.append(gm[:, sp_plus] - gm[:, sp_minus])
        return out

    th, honest = best_of(lambda: honest_chunks(ap, bp, R))
    ta, att = best_of(attack)
    att_pairs = [(np.ascontiguousarray(ap[:, l * R : (l + 1) * R]), np.ascontiguousarray(fl[l * R : (l + 1) * R, :]))
                 for l in range(n // R)]
    core_h, core_a = core_times(honest_pairs(ap, bp, R), att_pairs)
    gm = att_pairs[0][0] @ att_pairs[0][1]
    t_gather, _ = best_of(lambda: [gm[:, sp_plus] - gm[:, sp_minus] for _ in range(n // R)])
    return {
        "attack": "D: sparse outer noise factor, B = 0",
        "core_gemm_honest_s": core_h,
        "core_gemm_attack_s": core_a,
        "gather_s": t_gather,
        "core_ratio_attack_over_honest": (core_a + t_gather) / core_h,
        "attack_equals_honest": all(np.array_equal(x, y) for x, y in zip(honest, att)),
        "mac_ratio_attack_over_honest": (n * R * s + n * n) / (n * n * R),
        "honest_s": th,
        "attack_s": ta,
        "wall_ratio_attack_over_honest": ta / th,
        "verdict": "BROKEN for that layout; Pulsar's outer factors (E_L, F_R) are dense",
    }


# --------------------------------------------------------------------------------------
# Attack C: precomputation across seeds. A miner holding every slice for seed 1 wants the
# slices for seed 2 (new epoch beacon) on the same A, B. P2 = P1 + ΔA·B'1 + A'2·ΔB.
# --------------------------------------------------------------------------------------
def attack_reseed(n: int, g: np.random.Generator) -> dict:
    s = R + 1
    a, b = inputs(g, n), inputs(g, n)

    def noisy(seed_g: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        el, fr = dense(seed_g, n, s), dense(seed_g, s, n)
        ep, em = inner_maps("PermPath", n, R, s, seed_g)
        fp, fm = inner_maps("PermPath", n, R, s, seed_g)
        return a + el[:, ep] - el[:, em], b + fr[fp, :] - fr[fm, :]

    ap1, bp1 = noisy(np.random.default_rng(101))
    ap2, bp2 = noisy(np.random.default_rng(202))
    old = honest_chunks(ap1, bp1, R)
    da, db = ap2 - ap1, bp2 - bp1

    def update() -> list[np.ndarray]:
        out = []
        for l, p1 in enumerate(old):
            cols = slice(l * R, (l + 1) * R)
            out.append(p1 + da[:, cols] @ bp1[cols, :] + ap2[:, cols] @ db[cols, :])
        return out

    tf, fresh = best_of(lambda: honest_chunks(ap2, bp2, R))
    tu, upd = best_of(update)
    upd_pairs = []
    for l in range(n // R):
        cols = slice(l * R, (l + 1) * R)
        upd_pairs += [(np.ascontiguousarray(da[:, cols]), np.ascontiguousarray(bp1[cols, :])),
                      (np.ascontiguousarray(ap2[:, cols]), np.ascontiguousarray(db[cols, :]))]
    core_f, core_u = core_times(honest_pairs(ap2, bp2, R), upd_pairs)
    return {
        "attack": "C: reuse work across seeds",
        "attack_equals_honest": all(np.array_equal(x, y) for x, y in zip(fresh, upd)),
        "mac_ratio_attack_over_honest": 2.0,
        "fresh_s": tf,
        "update_s": tu,
        "wall_ratio_attack_over_honest": tu / tf,
        "core_ratio_attack_over_honest": core_u / core_f,
        "verdict": "holds: updating old work costs about 2x computing fresh",
    }


# --------------------------------------------------------------------------------------
# Attack E: pure mining with both inputs zero under the final layout. A' = E, B' = F, and
# P = (E_L[:,U]·D_U)·(S·F_R[U_F,:]): an n×r times r×n product, the same as honest.
# --------------------------------------------------------------------------------------
def attack_both_zero(n: int, g: np.random.Generator) -> dict:
    s = R + 1
    el, fr = dense(g, n, s), dense(g, s, n)
    ep, em = inner_maps("PermPath", n, R, s, g)
    fp, fm = inner_maps("PermPath", n, R, s, g)
    ap = el[:, ep] - el[:, em]
    bp = fr[fp, :] - fr[fm, :]
    ranks = []
    for l in range(n // R):
        cols = slice(l * R, (l + 1) * R)
        d = np.zeros((s, R))
        d[ep[cols], np.arange(R)] += 1
        d[em[cols], np.arange(R)] -= 1
        ranks.append(int(np.linalg.matrix_rank(d)))
    th, _ = best_of(lambda: honest_chunks(ap, bp, R))
    # Grinding for weak noise: does any seed give a rank-deficient t-row block of E_L?
    block_ranks = [int(np.linalg.matrix_rank(dense(g, T, s))) for _ in range(2000)]
    return {
        "attack": "E: both inputs zero (pure mining), final layout",
        "el_block_rank_min_over_2000_seeds": min(block_ranks),
        "chunk_noise_rank_min": min(ranks),
        "chunk_noise_rank_max": max(ranks),
        "best_known_mac_ratio": min(ranks) / R,
        "honest_s": th,
        "verdict": "holds: best factorization is n×r·r×n, the honest shape",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    n = args.n
    g = np.random.default_rng(2026)
    layouts = [
        Layout("RandomSparse s=r (Pearl-like layout)", "RandomSparse", R),
        Layout("RandomSparse s=r/4 (rank below depth)", "RandomSparse", R // 4),
        Layout("PermCycle s=r", "PermCycle", R),
        Layout("PermPath s=r+1 (Pulsar design)", "PermPath", R + 1),
    ]
    results = {"n": n, "t": T, "r": R, "blas": "numpy+Accelerate float64", "attacks": []}
    results["attacks"].append(attack_linear_fold(n, g))
    for lay in layouts:
        results["attacks"].append(attack_zero_input(n, lay, g))
    results["attacks"].append(attack_sparse_outer(n, g))
    results["attacks"].append(attack_reseed(n, g))
    results["attacks"].append(attack_both_zero(n, g))
    text = json.dumps(results, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
