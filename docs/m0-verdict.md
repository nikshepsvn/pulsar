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
| Verify a ticket in about 1 ms | Job tickets p50 **199 µs**, p99 207 µs; tickets mined on beacon inputs p50 242 µs; a job's correction tickets p50 699 µs (n = 4096, one core, quiet machine, `bench_verify.json`). About twice that under heavy load. | met |
| About 32 KB per ticket | Job tickets, which carry their inputs: **33,566 B** (n = 4096), 33,694 B (n = 8192). Tickets mined on beacon inputs: **156 B**, a job's correction tickets 153 B, at any n | met |
| GPU agrees with CPU | 0 score mismatches of 64 sampled tickets per run; full equality on every slice at n = 512 (unit test); exact `A·B` (0 mismatches of 256 entries per run) | met |

At n = 16384 the verify run came right after ~1 minute of full GPU load and showed p50 577 µs,
p99 2.0 ms. We attribute this to CPU throttling on the fanless machine and re-measure
verification standalone in the Phase 2 benchmarks.

## GPU mining on the M3 (rotated order, ratios of minimum times)

Configurations are interleaved and rotated. Each overhead is the ratio of minimum times, the run
least disturbed by other work sharing the GPU. Medians drift when the GEMM baseline and the
mining runs see different heat.

| n | plain GEMM (baseline) | tickets only | tickets + noisy product | useful A·B end to end | slices/s | source |
|---|---|---|---|---|---|---|
| 4096 (s = 257) | 56.1 ms, 1.23 TMAC/s | +6.6% | +11.6% | +30.0% | 1.14 M | `m0_gpu_n4096.json`, reproduction on `d3ec2d4` |
| 8192 (s = 257) | 444.3 ms, 1.24 TMAC/s | +6.5% | +9.0% | +17.8% | 1.13 M | `m0_gpu_n8192.json`, reproduction on `d3ec2d4` |

- **n = 16384 has no clean run with the current kernel.** In the latest reproduction it ran at
  0.73 TMAC/s (best GEMM 6.0 s) against 1.23 for the smaller sizes, with other processes quiet;
  we attribute that to thermal throttling of this fanless machine after a minute of full load
  (inference). Earlier attempts were disturbed by other applications sharing the GPU. The file
  is kept as raw output and not used. The earlier two-pass kernel measured +12.4% useful at
  n = 16384 (`0ecde08`).
- **Baseline:** our own float32 GEMM kernel, same tiling, about two-thirds of the M3's FP32
  peak.
- **Fold and hash overhead:** 5–7% across runs and sizes, roughly constant, as expected since it
  scales with 1/r.
- **Noise correction:** fused into the mining kernel, it costs about 2s/n of the multiply plus
  set-up. Since `cc3ec2f` it flushes float partials straight into the totals, without a separate
  int32 accumulator; that took useful overhead at n = 4096 from 33.4% to 30.0%. An interleaved quiet-GPU A/B against the earlier two-pass removal
  (`docs/results/ab_fused_correction.json`) found only a small gain at n = 4096: useful overhead
  36.9% → 34.5%. An earlier A/B under GPU contention suggested much more; that was contention.
- **Per-attempt time:** about 1 µs per slice, which makes mining a near-memoryless lottery.
- **Ticket format:** tickets now carry their claimed fold (33,566 B at n = 4096 for a job's ticket). Verification
  checks the claim's hash first and then requires the product to fold to it exactly. Before
  that, a miner could submit unworked candidates and let validators find its winners
  (`research/hardness.md` §5.0, fixed in `40c94ef`).

## Construction T: the correction becomes mined work (measured)

A pure miner skips the noise correction, which made useful mining cost about a quarter more per
ticket. `research/useful-gap.md` proves a floor: while miners choose their own inputs and the
useful product is a sum of ticketed layers, a miner that knows its product (A = 0) can always
skip one layer. Construction T reaches that floor. It appends the correction to the multiply as
two more ticketed layers:

  Ã = [A′ | −X₁ | −E_L],  B̃ = [B′ ; F_R ; W₂],  X₁ = A·F_L + E_L·Π,  W₂ = E_R·B′ − Π·F_R,

so Ã·B̃ = A·B exactly. Inputs are bound before the seed exists (routed jobs or beacon-derived
fallback inputs), so A·F_L and E_R·B′ are fixed by then and Π comes from the seed. A first
version drew Π from commitments to the two gathers; a review found nothing tied those
commitments to the miner's inputs, and they are gone (`b3e9d15`).

- **Int8 limbs.** X₁ and W₂ are about 12 bits wide, so each is split into signed base-128 limbs
  and the correction is four int8 layers of depth s, weighted 128, 1, 128, 1. Each layer's sum is
  exact in float32 on its own, so the GPU runs it like a main chunk (since `cc3ec2f`).
- **Jobs only.** Correction tickets exist only for routed jobs (since `d3ec2d4`): on beacon
  inputs the correction produces nothing useful, and narrow-multiplier hardware could compute
  limb layers (3-7 bits) below a main chunk's cost and farm those tickets.
- **Reference and kernel:** `pulsar_core::telescoped` defines the layers. The Metal miner runs T
  as its own specialized pipeline and matches the reference bit for bit: every correction score
  and an exact A·B, including extreme inputs.
- **Measured** on this M3 with s = 288, interleaved and rotated, with a clean GPU (best GEMM
  55.6 ms at n = 4096, 443.7 ms at 8192). From `docs/results/m0_telescoped_n{4096,8192}.json`,
  reproduction on `d3ec2d4`:

| n | Today: useful vs pure per ticket | T: useful vs a miner that knows its product | Cost-model floor | T with bound inputs: per ticketed depth vs pure, kernel only |
|---|---|---|---|---|
| 4096 | +23.3% | **+3.7%** | +5.8% | +5.8% |
| 8192 | +11.5% | **+2.9%** | +3.2% | +3.5% |

Reading:

- **With self-chosen inputs, T is under the cost-model floor:** 3.7% against 5.8% at
  n = 4096, 2.9% against 3.2% at 8192. The floor counts multiply-adds only; fixed costs such as
  noise application, limb preparation and the product write are shared by both miners.
- **With inputs bound to routed jobs, what remains is about the product.** At n = 4096 the 5.8%
  is mostly keeping and writing the useful product: tickets plus the product cost 3.9% more
  than tickets alone in the plain runs (59.82 vs 57.55 ms). It shrinks as 1/n. Writing the block
  with coalesced 16-byte stores instead of scattered pairs left that cost unchanged, so it is not
  the store pattern; we suspect the 32 exact totals each thread keeps in registers (inference).
- **How the correction loop caught up** (all interleaved A/Bs on a clean GPU):
  - Not bandwidth: int16 operands instead of float32 changed nothing.
  - Not the float-to-int flushes: every 3 steps or every 64 gave 72.6 vs 72.5 ms
    (`m0_telescoped_flush_diag.json`).
  - Register pressure: a timing-only variant without the per-layer int32 accumulator cut the
    per-depth overhead from 9.0% to 6.2-6.9% (`ab_correction_registers.json`).
  - Int8 limbs remove that accumulator for real: 8.1-8.2% to 5.9-6.3% at n = 4096 and
    5.2-5.6% to 3.3-3.6% at 8192 (`ab_limbs.json`). The cost is twice the correction depth: a
    job's product takes 9% longer at n = 4096 and 4% at 8192.
  - The staged, coalesced product write added about 1% on the useful pipeline.
- **Set-up:** 2.7 ms at n = 4096 and 8.1 ms at 8192, down from 11 and 31 ms before Π came from
  the seed, including the limb split.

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
- **Pure miners are still a little cheaper than useful miners.**
  - With the correction unticketed, a miner that keeps no useful output skips it: +17.8% to
    +30.0% on this GPU.
  - Construction T (above) brings that under the cost-model floor (3.7% at n = 4096) while
    miners choose their inputs.
  - With inputs bound to routed jobs, what remains is keeping and writing the product, about 4%
    at n = 4096.
  - T is on chain for routed jobs: the server mines the job's multiply, its correction layers win
    tickets (153 bytes), and it commits to the product of that pass (`d3ec2d4`). Verifiers need
    the job's inputs, which this MVP regenerates from a seed; a deployment needs data
    availability.
  - Pulsar's design rule therefore stands: consensus weight counts work, and rewards may favor
    useful work.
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
