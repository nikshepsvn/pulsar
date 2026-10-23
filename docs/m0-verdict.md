# M0 verdict: slice tickets on an Apple M3

**Verdict: partly broken as first sketched, fixed, and the fixed design held against every
attack we ran. Hardness is still unproven.**

Every number below comes from runs in this repo, logged in `docs/results/`. Machine: MacBook Air
M3 (Mac15,12, fanless), 8 CPU cores, 10-core GPU, 24 GB, macOS 26.5.1. Long GPU runs heat this
machine and it throttles; we rotate configurations between iterations and report medians.

## What was built

| Piece | Where | Status |
|---|---|---|
| Slice-ticket math: seed, noise, Merkle commitments, slice product, fold, ticket hash | `crates/pulsar-core` | 11 unit tests |
| CPU verifier for one ticket | `pulsar_core::verify` | measured below |
| Metal GPU miner: noise kernel, mining kernel (64×64 blocks, simdgroup matrices, fold and BLAKE3 on GPU), noise removal back to A·B | `crates/pulsar-metal` | bit-exact against CPU |
| Hardness attacks | `experiments/m0/attacks.py` | every attack checked for exact equality with honest slices |

Design point after M0: `n = 4096`, slice `t = 64`, chunk depth `r = 256`, noise rank `s = 257`,
noise layout **PermPath**, fold = two-lane sum of `fmix32(entry ⊕ key)`, ticket hash = BLAKE3 of
`seed ‖ i ‖ j ‖ ℓ ‖ fold` (52 bytes, one compression).

## Targets

| Target | Measured | Status |
|---|---|---|
| Verify a ticket in about 1 ms | p50 **200 µs**, p99 535 µs (n = 4096, 300 tickets, one core); p50 225 µs, p99 233 µs (n = 8192); standalone benchmark p50 226 µs (Phase 2) | met |
| About 32 KB per ticket | **33,550 B** (n = 4096), 33,678 B (n = 8192), 33,806 B (n = 16384) | met (Merkle paths grow with log n) |
| GPU agrees with CPU | 0 score mismatches of 64 sampled tickets per run; full equality on every slice at n = 512 (unit test); exact `A·B` (0 mismatches of 256 entries per run) | met |

At n = 16384 the verify run came right after ~1 minute of full GPU load and showed p50 577 µs,
p99 2.0 ms. We attribute this to CPU throttling on the fanless machine and re-measure
verification standalone in the Phase 2 benchmarks.

## GPU mining on the M3 (rotated order, medians)

| n | plain GEMM (baseline) | tickets only | tickets + noisy product | useful A·B end to end | slices/s |
|---|---|---|---|---|---|
| 4096 | 58.5 ms, 1.17 TMAC/s | +7.0% | +12.9% | +37.3% | 1.08 M |
| 8192 | 512.0 ms, 1.07 TMAC/s | +8.4% | +10.8% | +19.4% | 0.96 M |
| 16384 | 4142 ms, 1.06 TMAC/s | +8.8% | +10.2% | +12.4% | 0.93 M |

n = 4096 and 8192 are from the final reproduction run (commit `976425d`); n = 16384 is from the
M0 run and is not rerun by `scripts/reproduce.sh`. Earlier runs gave 58.9 ms / +6.5% and
464.6 ms / +8.5%. One reproduction attempt measured 1,435 ms at n = 8192 while another process
was using the GPU; we discarded it and reran (468.6 ms, +5.1%) before the final run.

- **Baseline:** our own float32 GEMM kernel, same tiling, about two-thirds of the M3's FP32
  peak.
- **Fold and hash overhead:** 5–9% across runs and sizes, roughly constant, as expected since it
  scales with 1/r.
- **Noise removal:** turning A'·B' back into A·B costs about 2s/n of the multiply. It drops
  from 14 ms of 59 ms at n = 4096 to 204 ms of 4.1 s at n = 16384.
- **Per-attempt time:** about 1 µs per slice, which makes mining a near-memoryless lottery.

## Attacks

Each attack recomputes the *same* slices an honest miner would (checked exact). "MACs" is the
attack's multiply-adds over the honest count. "Core time" is the dominant GEMMs only, interleaved
best-of-5 on numpy with Apple Accelerate, operands prepared beforehand. Wall clock varies about
±8% between runs.

| Attack | Layout | MACs vs honest | Core time vs honest (n = 2048 / 4096) | Result |
|---|---|---|---|---|
| A. Linear-sketch fold (sum of entries) | any | **0.0012× / 0.0007×** | wall speedup 11.7× / 18.2× (all 8,192 / 65,536 slices exact) | **broken** for linear folds |
| A'. XOR fold, low bit | any | same sketch | bit 0 predicted **100%**; bit 1 49–50% (chance) | XOR folds leak their low bit |
| B. Zero input (A = 0), noise rank below depth | RandomSparse, s = r/4 | **0.25×** | 0.32× / 0.39× | **broken**: need s ≥ r |
| B. Zero input, random sparse ±1 placement | RandomSparse, s = r (Pearl-like layout, our reimplementation) | **0.87–0.88×** (only ~222 of 256 rows touched per chunk) | 0.90× / 0.98× | **broken**: ~12% cheaper |
| B. Zero input, cycle permutation | PermCycle, s = r | 0.996× (rank r−1) | 0.99× / 1.05× | negligible (1/r) |
| B. Zero input, final layout | **PermPath, s = r+1** | **1.004×** | 0.92× / 1.03× (noise) | **holds** |
| D. Sparse *outer* noise factor, B = 0 | dense F_L, sparse F_R | 0.13× / 0.07× | 1.21× / 1.57× in our CPU code (an n² gather dominates) | algorithmic break, not shown in wall time; avoided by keeping outer factors dense |
| C. Reuse old work after the seed changes | PermPath | 2.0× | 2.03× / 1.98× | **holds**: cheaper to start fresh |
| E. Both inputs zero (pure mining) | PermPath | 1.0× (chunk noise rank 256 = r in every chunk) | n/a | **holds**: best factorization is the honest shape |
| Grinding for weak noise | PermPath | E_L t-row blocks: minimum rank 64 = t over 2,000 draws | n/a | no weak seeds found |

### What the attacks changed in the design

1. **Fold must be nonlinear in every entry.** We use a multiset sum of `fmix32(v ⊕ key)` over two
   lanes, since linear or XOR folds give the multiply away.
2. **Noise rank at least the chunk depth.** With s < r, an all-zero-input miner pays t²s per slice
   instead of t²r.
3. **Structured ±1 placement.** With random placement (as in a Pearl-like layout) only ~86% of
   noise rows get touched in a chunk, so the zero-input miner saves ~12%. A per-chunk permutation
   with the −1 shifted along a *path* over r+1 rows gives chunk noise of full rank r.
4. **Dense outer factors.** E_L (next to the output rows) and F_R (next to the output columns)
   must be dense, or a pure miner can factor slices into tiny pieces.

These are statements about *our* reimplementation of a Pearl-like layout with per-chunk slice
tickets. Pearl's own protocol hashes full-depth tiles with a different transcript; we did not
test Pearl's code and make no claim about it.

## What is still unproven

- **No hardness proof.** The claim that a slice can't be computed in fewer than about t²r
  operations is a conjecture in the spirit of cuPOW's Assumption 6.4. We tested the attack
  classes above, not all attacks.
- **Generic fast multiplication helps everyone.** Strassen-style or Four-Russians tricks speed
  up honest and attacking miners alike. They aren't a break, but they move the absolute cost.
- **The fold is research-grade.** `fmix32` is a mixing function, not a vetted cryptographic
  primitive. The security argument only needs it to have no algebraic shortcut over the
  integers, which we haven't proven.
- **Pure miners are cheaper than useful miners.** A miner that keeps no useful output skips noise
  removal: +12% to +37% on this GPU, depending on n. This is the "usefulness gap" again, in
  numbers. Pulsar's design rule (consensus weight counts work, rewards may favor useful work)
  exists because of it.
- **One machine, one GPU family.** NVIDIA int8 tensor cores would change absolute rates and maybe
  the fold-to-MAC cost ratio.

## Reproduce

```sh
cargo test -p pulsar-core -p pulsar-metal --release
cargo build --release -p pulsar-metal --bins
./target/release/m0_gpu --n 4096 --iters 8 --verify 300 --out docs/results/m0_gpu_n4096.json
cd experiments && uv venv .venv && uv pip install --python .venv/bin/python numpy
.venv/bin/python m0/attacks.py --n 2048 --out ../docs/results/m0_attacks_n2048.json
```
