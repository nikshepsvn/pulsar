# Closing the useful-vs-pure mining gap

Research note, 2026-10-24. Scope: slice tickets (paper §4), the noise correction, and routed
demand (§8). No repo code was changed. Numerical checks ran in numpy on one core at `nice -n 19`;
the script is reproduced in Appendix A.

Every claim carries one label:
- **proved**: the proof is given here;
- **checked numerically**: what ran is stated;
- **cost-model estimate**: the arithmetic is shown;
- **conjecture**.

## 0. Results

| # | Result | Label |
|---|---|---|
| R1 | **Floor (operands fixed before mining).** Suppose miners choose their own inputs, the extended operands are fixed before mining, and the useful product is the sum of per-layer partial products, as in Pulsar, cuPOW, Pearl and the rotation variant of cuPOW's Appendix A. Then a miner with A = 0 knows the product, skips any one layer and recovers that layer as minus the sum of the others. Useful mining therefore costs at least d_max/(D − d_max) more per ticket than pure mining, where d_max is the deepest layer and D the total depth. It can never be the cheapest way to mine (§2). | proved (the attack); the gap bound assumes no miner can shortcut honest layers (Conjecture 1 form) |
| R2 | **Today's design sits at 2× the floor, and that is the best any unticketed correction can do.** It leaves the whole 2s-deep correction unrewarded, so the gap is 2s/n. In a row-wise linear model, a correction cheaper than about 2rn² hands the same speedup to zero-input miners (§3). One instance: Hadamard outer factors make a pure miner's slices 10.6× cheaper. | proved (conditional on Conjecture 1); Hadamard instance checked numerically |
| R3 | **Construction T (telescoped correction).** Append the correction to the inner dimension and ticket it: Ã = [A′ \| −(X_A + E_LΠ) \| −E_L], B̃ = [B′ ; F_R ; Y_B − ΠF_R], so that Ã·B̃ = A·B exactly. The useful product is just the accumulator, and every multiply-add earns tickets. T reaches the floor. Per-ticket gap: 12.5% → 5.9% (n = 4096), 6.3% → 3.0% (8192), 3.1% → 1.5% (16384) (§4). | exactness proved and checked numerically; gap is a cost-model estimate; hardness is Conjecture 1′ |
| R4 | **With input binding, useful mining becomes the cheapest way to earn.** Inputs come from routed paid jobs or from a beacon PRG (fallback), so no miner knows its product. Under T, serving a job then costs the same per ticket as fallback mining, up to O(n²) preparation (about 0.1%), and the fee comes on top. A self-dealing poster gains at most one layer. Proposition 5 prices that layer with a fee floor of about 4.5% of the job's compute value at a 1/3 coalition (§5). | cost-model estimate, conditional on Conjecture 1′ and the routing assumptions of Proposition 5′ |
| R6 | **T-chain goes below the floor.** Theorem 1 assumes the operands are fixed before mining. In T-chain each block's correction is mixed by a permutation keyed to that block's own main-chunk folds, so only a small last-group piece can be skipped. Self-chosen-input gap: about 1.6% at n = 4096 and 0.45% at n = 16384 with 64-deep pieces. Price: a post-inclusion challenge with slashing of about 5 ticket rewards, and 1.5–3% more fold work for everyone (§9). | exactness checked numerically; skip bound proved given a generic-product assumption; numbers are cost-model estimates |
| R5 | **Amortization does not help.** The correction scales with each job's output, so sharing it across jobs saves only O(n²). What does amortize is the inner dimension K: the gap is 2s/K today and d_max/K under T, so weight-gradient GEMMs with K ~ 10⁶ already have a negligible gap (§6). | proved (dimension count); cost-model estimate |
| C1 | **Caveat: int8 tensor cores.** T's correction operands are 12–13 bits wide and cost about 2× per multiply-add there. With input binding that leaves 2s/D ≈ 11% at n = 4096 (today's design: 25%). A zero-input miner's narrow operands make it about 18% under self-chosen inputs (§4.5, §7). **Addressed by T8 (§10):** split the correction into int8 limbs, each ticketed, so w = 1. With input binding the gap falls back to preparation only. With self-chosen inputs it is about 2.2% at n = 32768 (the floor plus a sparse carry limb). The bigger NVIDIA finding is that today's fmix32 fold costs 2–5× the tensor-core time at r = 256. The recommendation is r = 512, a one-lane fold over prefix sums, overlapped with the MMA, and K ≥ 16384. | cost-model estimate; limb exactness and ranks checked numerically |
| C2 | **Caveat: measured preparation is large.** Building L and R takes 2.7 ms today (4.7% of a GEMM at n = 4096). T needs about half of that work, and it must be fused into the noise kernels. Estimated M3 per-ticket gap under T is 6–12% with self-chosen inputs, against 25.4% measured today (§4.8). | cost-model estimate scaled by measured rates |

**Verdict.** If the operands are fixed in advance, "useful ≤ pure" is impossible while miners
choose their own inputs: R1 is a clean impossibility, and the best possible gap is one ticket layer
per output. Construction T reaches that bound. T-chain (R6) steps outside the impossibility's model
by making the correction's mixing depend on each block's results. It cuts the gap to one small
piece, but never to zero. Combined with routed demand plus a beacon-input fallback at full reward, T makes useful
mining cost the same per ticket as any available pure strategy, with fees on top, in the cost model
and assuming hardness. What's left to build and measure: T in `pulsar-core` and the Metal kernel (§8),
and a fused preparation step.

---

## 1. What I verified in the code

- `params.rs`: the design point is n = 4096, t = 64, r = 256, s = 257, PermPath.
- `noise.rs`:
  - E_L and F_R entries are `(byte & 63) − 32`, in [−32, 31].
  - PermPath: chunk ℓ draws a permutation π of [s], and column c of E_R holds +1 at π(c) and −1 at π(c+1).
  - So each noise row is touched at most twice per chunk, and a column of F_L or a row of E_R has at most 2n/r nonzeros.
- `ticket.rs`:
  - The seed is H(beacon, miner, root_A, root_B).
  - Inputs are range-checked to [−64, 63].
  - A ticket opens a t×r block of A and an r×t block of B.
- `slice.rs`: a slice is a t×t output block over one r-wide chunk. The fold is the two-lane fmix32 sum, and the hash is one BLAKE3 block.
- `crates/pulsar-metal`: the useful pipeline builds L = [A·F_L | E_L] and R = [F_R ; E_R·B′] as float32, with k = round_up(2s, 32) = 544. It subtracts L·R in the `mine` kernel epilogue, outside the chunk loop, so the correction is never ticketed.

**Measured numbers used** (`docs/results/m0_gpu_n4096.json`, `ab_fused_correction.json`, n = 4096):

| Quantity | Value |
|---|---|
| plain GEMM | 57.8 ms |
| tickets only | 58.9 ms |
| noise application | 3.5 ms |
| noisy-product mining | 62.1 ms |
| useful pipeline | 77.9 ms |
| correction preparation | 2.7 ms |
| useful `mine` kernel (with the L·R epilogue) | 71.0 ms, against 61.5 ms without it |

So the 544-deep epilogue costs 9.5 ms. That is 0.96 TMAC/s, against 1.17 TMAC/s for the main loop,
so a correction multiply-add costs about 1.24× a main one today. Per ticket, useful mining costs
77.9/62.1 = **1.254×** pure mining.

## 2. The floor (R1)

### 2.1 Model M (linear-accumulation PoUW)

A job takes inputs A ∈ ℤ^{n×K}, B ∈ ℤ^{K×n} and a seed σ, and defines:
- integer matrices Ã (n×D) and B̃ (D×n);
- a partition of the inner index set [D] into layers L_1 … L_m of depths d_ℓ;
- a split of the layers into ticketed (T) and unticketed (U).

Two rules hold:
1. **Usefulness:** Ã·B̃ = A·B. For output block b, let P_{b,ℓ} = Ã_{b,L_ℓ}·B̃_{L_ℓ,b}. Then (AB)_b = Σ_ℓ P_{b,ℓ}.
2. **Tickets:** each ticket of block b is *any* function of σ, b and (P_{b,ℓ})_{ℓ∈T}. This covers per-layer folds (Pulsar), prefix-sum transcripts and whole-transcript hashes (cuPOW), and XOR-folded tiles (Pearl).

Instances:
- **Pulsar today:** Ã = [A′ | −L], B̃ = [B′ ; R]. T is the n/r main chunks; U is the correction, of depth 2s.
- **cuPOW** (Komargodski–Weinstein, [arXiv:2504.09971](https://arxiv.org/abs/2504.09971)): the same shape, with tickets on the transcript of intermediate blocks and the correction C″ = (A·F_L)F_R + E_L(E_R·B′) subtracted in Decode.
- **Rotation variant** (cuPOW Appendix A): Ã = A·R, B̃ = Rᵀ·B with R·Rᵀ = I, and U = ∅.

### 2.2 Theorem 1

**Theorem 1 (known-output skip).** In model M, suppose a miner may choose inputs whose product A·B
it already knows; A = 0 always qualifies. Then it can produce every ticket of the job while
computing the layer products of every layer except a set S, plus at most m·n² additions. S may be
either U, or a single ticketed layer {ℓ*} of its choice. **proved**

*Proof.*
- **S = U:** no ticket depends on an unticketed layer.
- **S = {ℓ*}:** for every block b, P_{b,ℓ*} = (AB)_b − Σ_{ℓ≠ℓ*} P_{b,ℓ}. That costs (m−1)t² additions per block. Every layer product is then known, so every ticket function can be evaluated. ∎

**Corollary 1 (the gap floor).** Let c_ℓ be the cost of layer ℓ's products. Assume a miner that
does not know A·B pays Σ_ℓ c_ℓ, i.e. there is no shortcut beyond the generic speedups that help
everyone. This is assumption H; for the main layers it is Conjecture 1. The pure miner then saves

  Δ ≥ max( Σ_{ℓ∈U} c_ℓ , max_{ℓ∈T} c_ℓ ) − m·n²

per job. With c_ℓ = n²·d_ℓ and U = ∅, the per-ticket ratio is useful/pure ≥ D/(D − d_max).
**proved, given H**

Hardness needs layers at least about r deep, and the fold cost per multiply-add grows as 1/d. So
d_max ≥ r in any practical design, and **no design in model M with self-chosen inputs gets the
gap below about r/(D − r).**

Remarks:
- **Degenerate inputs are not needed.** A miner can compute A·B once for any (A, B) and reuse that pair under many miner identities. Each identity gives a fresh seed and the same known product. No input-validity rule (rank tests, nonzero checks) can remove the premise; only taking input choice away from miners can (§5).
- **Applied to today's design.** U is the 2s-deep correction, so Δ = 2s·n² and the gap is 2s/n = 12.5% at n = 4096 in the cost model. That is twice the floor r/(D − r) ≈ 5.9%.
- **Applied to cuPOW.** cuPOW notes that a miner can skip Decode and conjectures this gives no noticeable advantage asymptotically, since overhead is 1 + o(1). Theorem 1 gives the non-asymptotic statement: the advantage is at least one layer per output, Θ(r/K).
- **Outside the model.** Model M does not cover schemes whose useful output is a nonlinear function of layer products. It also does not cover schemes where the miner never forms A·B, such as client-side correction. In those, the floor moves to whoever extracts A·B.

## 3. An unticketed correction cannot be cheaper than about 2rn² (R2)

**Proposition 2.** Consider a design that:
- uses A′ = A + E and B′ = B + F;
- tickets r-deep chunk slices as now;
- recovers A·B with an unticketed correction that evaluates x ↦ xF on the n rows of A and y ↦ Ey on the n columns of B′, using linear circuits of size C_F and C_E operations per vector.

If C_F ≤ (1 − ε)·r·n, a zero-input miner computes every main slice in (1 − ε)·n³ + O(n²) operations,
contradicting Conjecture 1. The same holds for C_E. So, under Conjecture 1 and in this row-wise
linear model, the correction costs at least 2(1 − o(1))·r·n². **proved (conditional on Conjecture 1)**

*Proof.* With A = B = 0, the entries of chunk ℓ's slices are those of E_{:,ℓ}F_{ℓ,:}. Row x of that
matrix is u·F, where u is row x of E with the entries outside chunk ℓ zeroed. Running F's circuit
once per (x, ℓ) yields everything in (n/r)·n·C_F operations. ∎

Today C_F = n·s + 2n (sparse F_L, then dense F_R). The correction is therefore 2(r+1)n², which is
optimal for this family up to 1/r.

**Instance (checked numerically).** Take E_L = D·H_n[:, S] and F_R = H_n[S′, :]·D′, where H_n is the
Walsh–Hadamard matrix and D, D′ random signs. These make C_F = O(n log n). But 64 consecutive rows
of H_n equal H_64 times a matrix with one ±1 per column. A zero-input slice therefore factors as

  D_i · H_64 · (W_i M V_j) · H_64 · D′_j,

which is 4r scatter-adds plus two 64-point transforms.

`hadamard_break.py`, n = 1024, r = 128:
- exact equality on 3 blocks;
- 49,537 operations against 524,288 honest multiply-adds, i.e. **10.6×** cheaper;
- at r = 256 the ratio would be about 21×.

The same block-Kronecker structure appears in any fast transform with a hierarchical (butterfly)
decomposition, so "noise in a transformed domain" that is cheap to correct falls to this.

This matches `research/hardness.md` §9.2 (Proposition 8): a cheap correction forces correlated
chunks. Proposition 2 is the converse direction: a cheap *uncorrelated* correction is impossible.

## 4. Construction T: the telescoped correction (R3)

### 4.1 Definition

Keep A′ = A + E_L E_R and B′ = B + F_L F_R exactly as now. Define:

- X_A = A·F_L (n×s) and Y_B = E_R·B′ (s×n). These are the two sparse gathers the GPU already computes.
- Π: a uniform s×s permutation matrix, drawn from a second seed σ₂ (§4.2). Convention: Π[k][q] = 1 iff k = π(q), so (E_LΠ)[x][q] = E_L[x][π(q)] and (ΠF_R)[q][y] = F_R[π⁻¹(q)][y].
- X₁ = X_A + E_L·Π (n×s) and W₂ = Y_B − Π·F_R (s×n).
- Ã = [ A′ | −X₁ | −E_L ] (n × (n+2s)) and B̃ = [ B′ ; F_R ; W₂ ] ((n+2s) × n).

Then

  Ã·B̃ = A′B′ − X_A F_R − E_LΠF_R − E_L Y_B + E_LΠF_R = A′B′ − A·F − E·B′ = A·B.

**proved** (algebra). **checked numerically**: exact integer equality at (n, r, s) = (512, 128, 129),
(1024, 256, 257) and (1024, 256, 288).

There is no correction step. The useful product is the accumulator after the last layer, and the
fused L·R epilogue becomes two more chunks of the same mining loop. Each of those chunks is folded
and hashed like any other, so every multiply-add of the job is ticketed.

### 4.2 Seeds and commitments

1. σ₁ = H(beacon, miner, root_A, root_B), as now. It determines E_L, E_R, F_L and F_R.
2. The miner computes X_A and Y_B and commits:
   - root_X over the t×s row blocks of X_A (int16);
   - root_Y over the s×t column blocks of Y_B (int16).
3. σ₂ = H(σ₁, root_X, root_Y). It determines Π and keys the two correction layers' tickets.

**Why σ₂.** X_A and Y_B are not checked against A and B, because checking would need whole rows
of A. The miner may commit to anything. If Π were known when X_A is chosen, then X_A = −E_LΠ would
zero the first correction layer and give free tickets. With Π drawn after the commitment, every
committed X_A leaves the E_LΠ term intact. Lying only corrupts the miner's own output (§4.7 bounds
what lying can buy).

**Range checks.** The verifier rejects |X_A| > 64·(2n/r) and |Y_B| > 127·(2n/r). These are the honest
bounds, because a column of F_L has at most two nonzeros per chunk. At n = 4096 they are 2048 and
4064. They keep verifier int32 and GPU float32 arithmetic exact.

### 4.3 Layers and ticket weights

The layers are:
- the n/r main chunks, of depth r, as now;
- L_X: columns n … n+s;
- L_Y: columns n+s … n+2s.

**Layers must not straddle the two halves.** With A = 0, a straddling layer holds columns E_LΠ[:, q]
and E_L[:, q′] that coincide whenever π(q) = q′, so its inner rank drops. **checked numerically**: a
171-deep straddling layer had rank 147 at n = 1024. Every within-half layer had full rank.

**Recommended s = 288 = 9·32.** It satisfies s ≥ r+1, so PermPath still gives every main chunk rank
r, and each correction layer is a whole number of the kernel's 32-wide K steps.

- **Option L1:** one layer per half, depth s. Simplest kernel, and fewer folds per multiply-add than a main chunk. Floor 6.6% at n = 4096.
- **Option L2:** split each half 160 + 128, so d_max = r. Floor 5.8%, at the cost of more folds per multiply-add.

**Ticket weight.** A slice of a d-deep layer wins with probability proportional to d
(target_ℓ = target·d_ℓ/r), and every winning ticket earns the same reward. Tickets therefore pay
per multiply-add.

Changing s from 257 to 288 alters the main layers' noise too. `experiments/m0/attacks.py` should
be rerun at s = 288 before adopting it.

### 4.4 Verification

- **Main ticket:** unchanged.
- **L_X ticket (block i, j):**
  - It opens the t×s block X_A[i] (int16, 36.9 KB at s = 288) against root_X, with a 6-level path (64 leaves).
  - The verifier regenerates the E_L rows of block i, Π from σ₂, and the F_R columns of block j.
  - It computes −(X_A[i] + E_L[i]Π)·F_R[:, j], folds it, and hashes with σ₂.
  - That is t·s·t = 1.18 M multiply-adds, against 1.05 M for a main ticket.
- **L_Y ticket:** it opens Y_B[:, j] (s×t, int16) against root_Y and computes −E_L[i]·(Y_B[:, j] − ΠF_R[:, j]).
- **Size:** about 37 KB plus header, close to today's 33.5 KB.
- **Exact in i32:**
  - |X₁|·|F_R|·s ≤ 2080·32·288 ≈ 1.9·10⁷;
  - |E_L|·|W₂|·s ≤ 32·4096·288 ≈ 3.8·10⁷ < 2³¹.

### 4.5 Cost model

Notation:
- D = n + 2s is the ticketed depth.
- w is the cost of one correction multiply-add relative to a main one.
- Preparation beyond what a pure miner does:
  - the X_A and Y_B gathers, 4n² additions;
  - index remaps for E_LΠ and ΠF_R, free if fused into tile loads;
  - hashing X_A and Y_B, 4ns bytes = 4.7 MB at n = 4096, s = 288.

Per-ticket cost, useful divided by best pure, minus 1:

| n | today (pure skips correction): 2s·w/n | T, self-chosen inputs: d_max/(D − d_max) | T + input binding (§5), w = 1: preparation only | T + binding, w = 2 (int8 cores): 2s/D |
|---|---|---|---|---|
| 4096 | 12.55% (w=1), 25.1% (w=2) | 5.90% (s = 257), 6.57% (s = 288, L1), 5.80% (L2) | ≈ 0.09% | 11.2% (s = 257), 12.3% (s = 288) |
| 8192 | 6.27%, 12.5% | 3.04%, 3.40%, 3.01% | ≈ 0.05% | 5.9%, 6.6% |
| 16384 | 3.14%, 6.27% | 1.54%, 1.73%, 1.53% | ≈ 0.02% | 3.0%, 3.4% |

All entries are **cost-model estimates**. The arithmetic for n = 4096, s = 257, L1:
- useful costs D = 4610 depth units per 4610 units of tickets;
- the A = 0 miner skips one 257-deep layer, paying 4353 for 4610;
- 4610/4353 − 1 = 5.90%.

**With w > 1**, the pure miner's best is to skip the correction layers. Under binding the gap is
then (n + 2sw)/D − 1 = 2s(w − 1)/D.

**On int8 cores with self-chosen inputs** it is worse, because of precision asymmetry
(`research/hardness.md` §5.2). The A = 0 miner's L_X operand E_LΠ fits in int8 while an honest X₁
does not. So the pure miner computes L_X at w = 1 and skips L_Y, giving
(n + 4s)/(n + s) − 1 = 5124/4353 − 1 = 17.7% at n = 4096. Today's design on int8 cores: 25.1%.

### 4.6 Hardness: what T relies on

**Conjecture 1′ (telescoped slices).** Take T with the layout of §4.3 and Π drawn from σ₂. For any
committed (A, B, X_A, Y_B):
- (a) every slice of a d-deep layer costs (1 − o(1))·t²·d multiply-adds, generic fast multiplication aside;
- (b) the only saving across layers is the relation Σ_ℓ P_ℓ = A·B, which helps only a miner that knows A·B.

So a miner that does not know its product pays (1 − o(1))·n²·D per job. **conjecture**

What supports it:
1. **Main layers are unchanged**, so Conjecture 1 and the attack results of M0 and `hardness.md` carry over.
2. **The correction layers are the same kind of slice problem.** Each is (X + noise)·(random) with noise E_LΠ of full rank s over depth s, which is denser than the main layers' rank-r sparse-inner noise.
3. **With zero inputs every layer has the form E_L·N·F_R with N of rank d.** The main layers have N = E_R[ℓ]F_L[ℓ] (rank r). L_X has N = Π (rank s). L_Y has N = G − Π, where G = E_R F_L.
4. **checked numerically:**
   - every layer's n×n product has full inner rank for A = B = 0, A = 0 only and B = 0 only, at (512, 128, 129), (1024, 256, 257) and (1024, 256, 288);
   - G − Π had full rank in 300 of 300 draws at n = 4096, for both s = 257 and s = 288;
   - the stacked slices of one block have rank m − 1 with zero inputs (exactly one relation, the free layer) and rank m with random inputs.
5. **Heuristic reduction.** Let S(a, b) = Σ_c E_L[:, a_c]·F_R[b_c, :] be a "matching product" over a partial matching (a, b). A zero-input main slice is a signed sum of four of them, each r deep: (a, b), (a, b⁺), (a⁺, b) and (a⁺, b⁺), where ⁺ shifts the matching one step along the path. A zero-input L_X slice is one such product. So an algorithm that computes L_X-type slices k× faster would compute main slices at most 4/k of honest cost. Conjecture 1 thus rules out speedups beyond about 4× for L_X. This loses a factor of 4 and assumes the speedup carries over to partial matchings. **argument, not a proof**
6. **In the bilinear (Tucker) view** of `hardness.md` §9.2, T adds the core slices Π and G − Π. With A = B = 0 they sum with the main slices to zero, and that relation is the free layer: its recombination costs one addition per entry. Adding these slices does not change the correlated-chunk slack ratio: with R(𝒢_T) ≤ R(𝒢) + s, the slack is (n+2s)/(R(𝒢)+s) ≈ 2 at R(𝒢) ≈ n/2, the same as today. **cost-model estimate**

### 4.7 Attacks considered against T

| Attack | Outcome | Label |
|---|---|---|
| Known output (A = 0, or inputs reused across identities): skip the deepest layer | Works: saves n²·d_max. This is the floor of Theorem 1, and T is tight to it | proved; checked numerically (exact derivation of the skipped layer at n = 512 and 1024) |
| Skip both correction layers and mine only main chunks | Per-ticket equal to honest when w = 1. Residual 2s(w−1)/D otherwise | cost-model estimate |
| Choose X_A after seeing Π, to zero L_X | Blocked: Π comes from σ₂, after root_X | by construction |
| Lie about X_A and Y_B to create extra relations among layers | At most one relation exists whatever is committed (proof below) | proved (genericity checked numerically) |
| Layer straddling the halves | Loses inner rank (147 of 171) | checked numerically; the layout forbids it |
| Zero input on one or both sides | Every layer keeps full inner rank | checked numerically |
| Grind σ₂ (recommit) for a weak Π | Any permutation keeps L_X at rank s, and G − Π was full rank in 300/300 draws. Each try costs rehashing 4.7 MB | checked numerically |
| Out-of-range X_A or Y_B, to break GPU exactness or verifier arithmetic | Range-checked | design rule |
| Reuse work across jobs | Seeds are per job; zero-input correction layers depend only on the seed | same as M0 attack C |
| Precision asymmetry: a zero-input L_X is 6-bit | Matters on int8 cores (C1), not on the M3 float path | cost-model estimate |

**Proof of the lying row.** Work with A = B = 0. Let the committed X_A = E_L·C + X⊥, with X⊥'s
columns outside col(E_L), and Y_B = Z·F_R + Y⊥. The layer "middle matrices" are M_ℓ (main), −(C + Π)
(L_X) and −(Z − Π) (L_Y), plus the ⊥ parts. A ⊥ part cannot cancel against anything else, because
E_L has full column rank and F_R full row rank. Π is unknown when C and Z are chosen, so any
relation must give L_X and L_Y equal weight to cancel Π. That leaves Σ a_ℓ M_ℓ = C + Z: one
relation. Main-only relations do not exist generically. The per-block slice rank check, m − 1 with
honest zero inputs, is consistent with this. ∎

### 4.8 Estimated M3 time from measured rates (n = 4096, s = 288, L1)

**cost-model estimate scaled by measured rates. Not measured.**

Measured components:
- noise application N = 3.5 ms;
- main loop with folds M = 58.9 ms.

Estimated components:
- correction layers (576 deep): 576/4096·58.9 = 8.3 ms at the main rate, up to 10.3 ms at today's epilogue rate (×1.24);
- preparation P between 0 (fully fused) and 2.7 ms (today, unfused).

Ticket units per job: 4672/4096 = 1.141.

| Strategy | ms per ticket unit |
|---|---|
| Useful (T) | (N + M + 8.3…10.3 + P)/1.141 = 61.97 … 66.11 |
| Pure, main chunks only | N + M = 62.4 |
| Pure, A = 0 with the free layer (skips one 288-deep layer and the X_A gather) | (62.4 + 4.15…5.15)/1.141 = 58.35 … 59.22 |
| *Today:* useful / pure | 77.9 / 62.1 = 1.254 |

So under T the useful/pure ratio is about 1.06–1.12 with self-chosen inputs and 0.99–1.06 with
input binding. The 0.99 lower end is real: under T, per-job overheads such as noise application
spread over 14% more tickets.

## 5. Input binding: routed jobs plus a beacon fallback (R4, direction 2)

### 5.1 Ticket classes

1. **Routed-job tickets.**
   - A's root is the registered weight root and B's root is the job's input root. The job is posted with fee F, and β·F is burned.
   - The seed is bound to the routed server, as in paper §8.
   - The job runs under T.
2. **Fallback tickets.**
   - A and B blocks are PRG(H(beacon, miner, nonce)). The verifier regenerates them, so there are no openings or Merkle paths, and the ticket is about 200 B.
   - They use the same noise as routed jobs, so noise application costs both sides equally. Correction layers are optional; fallback miners will skip them.
3. **No self-chosen inputs** for consensus tickets.
   - Alternatively, allow them with a burned fee of at least one layer's ticket value. That makes the honest self-chosen miner pay the floor as a transfer instead of as wasted compute.

Two binding rules are needed:
- **A job must bind one seed and one server.** If anyone could mine a posted job (the seed includes the miner), one fee would buy unlimited seeds on a known-output job: post A = 0 once, then mine it under many identities.
- **Duplicate inputs should be deduplicated.** If the same (root_A, root_B) is served twice, the second server knows the product and gets the free layer. Dedupe per window, or accept it as a small gift to servers.

### 5.2 Per-ticket costs

Assume Conjecture 1′ and a secure PRG. Then neither a routed server nor a fallback miner knows its
product, so neither gets a free layer. Under T:

- routed per-ticket cost = fallback per-ticket cost + preparation (+ the w term on int8 cores);
- the server also earns (1−β)F + B.

**Consequences:**
- Serving routed jobs is the cheapest way to earn whenever the fee exceeds the preparation cost. **cost-model estimate**
- A server never gains by skipping the correction. It would lose the fee and gain nothing per ticket.

**Connection to Bar-On, Komargodski, Weinstein** ([arXiv:2505.21685](https://arxiv.org/abs/2505.21685)).
- Their equilibrium model treats external rewards as "compute coupons" that offset cost. With linear rewards, Corollary 1 gives h_i = β_i + ρ/α_i.
- That premise, that useful work costs the same per unit as mining, is false for Pulsar today: 1.254× per ticket. T with input binding makes it true in the cost model.
- Their paper contains no PoUW construction and no lower bound on the useful-vs-pure gap. R1 is new relative to it.

### 5.3 Self-dealing with the free layer (Proposition 5′ extended)

A coalition with gravity share s_g posts a known-output job (A = 0). The job routes back to the
coalition with probability p_w(s_g). If it does, the coalition gains (1−β)F + B + c_L, where c_L is
one layer's ticket value, c_L ≈ (d_max/D)·V_J. Otherwise it loses F.

Faking is unprofitable iff B + c_L < F·(1/p_w − 1 + β). **proved** (same argument as Proposition 5′)

Under T no bonus is needed to compensate useful work, so B = 0 and the fee floor is
F_min = c_L/(1/p_w − 1 + β).

| s_g | p_w (with withholding) | β | F_min / c_L | F_min / V_J (n = 4096, s = 288, c_L = 6.16% V_J) |
|---|---|---|---|---|
| 0.20 | 0.243 | 0.1 | 0.31 | 1.9% |
| 1/3 | 0.441 | 0.1 | 0.73 | 4.5% |
| 1/3 | 0.441 | 0.5 | 0.57 | 3.5% |

The table is a **cost-model estimate**: p_w from the series in Proposition 5′, β = 0.1 as in the
paper's demand simulation. Any real customer pays roughly the market price of the compute, about V_J,
so the floor binds only fake jobs.

### 5.4 Low demand, and why the fallback should pay full reward

Under T useful work carries no compute tax, so there is nothing for a reduced fallback reward γ < 1
to compensate. A reduced γ also hurts in two ways:
- It cuts the security budget exactly when demand is low.
- It adds (1−γ)·V_J to the self-dealing gain, because a fake job converts fallback-priced tickets into full-price ones. The fee floor becomes (c_L + (1−γ)V_J)/(1/p_w − 1 + β). At γ = 0.9 and s_g = 1/3 that is 11.8% of V_J instead of 4.5%. **cost-model estimate**

**Recommendation:** γ = 1.
- The useful share of mining is then routed multiply-adds over total multiply-adds, i.e. whatever demand exists.
- Consensus weight stays independent of usefulness, as the paper requires. The difference is that this independence no longer costs useful miners anything.
- This matches Demirel ([ePrint 2026/1492](https://eprint.iacr.org/2026/1492)): Proposition 4 says liveness at zero demand needs a demand-independent election path; Corollary 4 says any boost a coalition can buy by paying itself must be capped against that floor. With γ = 1 the purchasable boost is just c_L.

### 5.5 Ways to game it

- **Wrong results.** Tickets do not certify Σ_ℓ P_ℓ, so a server could mine and return garbage. The row-claim Freivalds protocol of `research/verified-jobs.md` closes this. Its "every job's GEMM as a mining run" idea composes directly with T, because under T the job's GEMM *is* the mining run.
- **Job splitting.** Set the fee floor per multiply-add, not per job.
- **Choosing jobs.** Not possible: routing is by gravity.
- **Withholding to steer routing.** Priced by p_w in Proposition 5′.
- **Grinding fallback inputs.** A random oracle and a PRG: a weak 4096×4096 int7 matrix never occurs by chance.
- **Own workloads.** Users who want *their own* GPU to run *their own* job cannot use routing. They can mine fallback and buy compute, or, if self-chosen inputs are allowed with a fee, pay the floor (6.6% at n = 4096) as a burn. Theorem 1 says no protocol can do better for them.

## 6. Amortization (direction 3)

- **Sharing the correction across jobs does not work.** The correction is rank 2s on an n_rows×n_cols output, so it costs 2s·n_rows·n_cols. That scales with each job's output. For fixed weights A (inference), only the O(n²) gather X_A could be shared, and only if F_L is shared across jobs. X_A·F_R and E_L·Y_B are per output. **proved** (dimension count)
- **The inner dimension K does amortize.** The relative gap is 2s/K today and d_max/K under T. Weight-gradient GEMMs reduce over tokens, with K ~ 10⁵–10⁶; at K = 2²⁰ today's gap is 514/2²⁰ = 0.05%. The gap bites for square and inference shapes, where K = d_model or d_ff (4096–16384). **cost-model estimate**
- **Shallower layers lower T's floor but cost everyone.** The floor is d/D, while fold-and-hash overhead grows as 1/d for all miners (measured 5–9% at d = 256). At d = 128 the floor is about 3% at n = 4096, but the fold costs roughly 10–18%. Not worth it. **cost-model estimate**

## 7. Dead ends

| Idea | Why it fails | Label |
|---|---|---|
| Multiplicative mask A′ = AR, B′ = R⁻¹B (cuPOW App. A; random invertible structured R) | A = 0 zeroes every layer. Forcing high rank (cuPOW suggests adding a permuted identity) puts it in model M, so the floor applies. Rotated entries outgrow int8 (by up to √n for Hadamard), and preparation is n² log n. No better than T | proved (model M); cost-model estimate |
| One-sided noise + augmented inner dimension | B = 0 zeroes every main layer | proved |
| Augmented inner dimension without the Π mix | With A = 0 the X_A half is zero (free tickets); if Π is known early, a lying X_A cancels E_L | proved |
| Fast or structured outer factors ("noise in a transformed domain") | Proposition 2: the speedup transfers to zero-input miners (Hadamard: 10.6×) | proved, conditional; checked numerically |
| Keyed prefix-sum tickets whose total is A·B | This is T's family; Theorem 1 holds for any ticket function | proved |
| Input-validity rules (rank, nonzero, entropy checks) | Defeated by reusing one computed (A, B) under many identities | proved |
| Open demand-bound jobs (anyone may mine a posted job) | One fee buys unlimited seeds on a known-output job | proved |
| Reduced fallback reward γ < 1 | Raises the self-dealing gain by (1−γ)V_J (§5.4) | cost-model estimate |
| Ticketed int8 limb split of the correction: X₁ = Lo + 128·(H + U_h), plus a compensation layer −128·U_h·F_R | Makes w = 1 on int8 cores, but with known-output inputs H = 0 and the H-layer is the negative of the compensation layer: a second free layer. Might be acceptable under input binding (PRG or job inputs make H dense); unproven | conjecture |
| Sparse or low-entropy honest data (small activations) | Makes the server's own layers cheaper. That is a gift to useful miners, not an attack | n/a |

## 8. Implementation sketch

Against the files named in the brief, with the Metal crate last. No code was written for this note.

**`params.rs`**
- Add `telescoped: bool` (or `Layout::{Corrected, Telescoped}`) to `SliceParams`.
- `depth() = n + 2s`.
- `layers() -> Vec<Layer>`, with `Layer { kind: Main(l) | CorrX | CorrY, start, len }`. L1 gives CorrX = [n, n+s) and CorrY = [n+s, n+2s). L2 splits each half without straddling.
- `deg_max() = 2n/r`. Bounds `XA_MAX = 64·deg_max` and `YB_MAX = 127·deg_max`; check that YB_MAX ≤ i16::MAX, which needs n/r ≤ 129.
- `validate()`: for GPU builds, s % 32 == 0 (recommend s = 288); s ≥ r+1; no layer straddles.
- `macs_per_slice(layer) = t²·len`.
- `target_for_layer(target, len)`, computed in u128 as target·len/r.

**`noise.rs`**
- `pi_perm(seed2, s)`, reusing `permutation(seed2, b"PI", 0, s)`.
- `x_a(a, nf, p) -> Vec<i16>`: for each row x and column c, X_A[x][f_plus[c]] += A[x][c] and X_A[x][f_minus[c]] −= A[x][c].
- `y_b(bp, nf, p) -> Vec<i16>`: for each c, Y_B[e_plus[c]][:] += B′[c][:] and Y_B[e_minus[c]][:] −= B′[c][:].
- Verifier helpers:
  - `x1_block(xa_block, seed, seed2, p, bi)`: X₁[x][q] = X_A[x][q] + E_L[x][π(q)];
  - `w2_block(yb_block, seed, seed2, p, bj)`: W₂[q][y] = Y_B[q][y] − F_R[π⁻¹(q)][y].

**`matrix.rs`**
- `commit_xa` (n/t leaves of t×s int16, little-endian) and `commit_yb` (n/t leaves of s×t).

**`slice.rs`**
- `slice_product_wide(left: &[i32], right: &[i32], t, d) -> Vec<i32>`, exact by §4.4.
- `fold` and `ticket_message` are unchanged. Layer indices continue after the main chunks: CorrX = n/r, CorrY = n/r + 1.
- Correction tickets hash with σ₂.

**`ticket.rs`**
- `derive_seed2(seed, root_x, root_y)`.
- `Ticket` gains `root_x`, `root_y` and a body enum: `Main { a_block, b_block, a_path, b_path }`, `CorrX { xa_block, xa_path }`, `CorrY { yb_block, yb_path }`.
- `verify`: shape check, range check (XA_MAX / YB_MAX), Merkle opening, rebuild X₁ or W₂, regenerate E_L and F_R, compute the product with the sign from Ã, fold, hash with σ₂, then compare with the layer-scaled target.
- `MinerJob` gains `xa`, `yb`, `tree_x`, `tree_y` and `seed2`.
- The ticket id includes the layer kind.

**`mine_cpu.rs`**
- `all_scores_telescoped`, ordered [i][j][layer].
- `useful_from_layers` (the sum of layer products) for tests.

**Tests**
1. The sum of all layer products equals A·B exactly, including for extreme constant inputs (−64, 63).
2. With A = 0, the deepest layer equals minus the sum of the others. This documents the floor.
3. Correction tickets round-trip, and tampering with xa_block gives `BadOpening`.
4. Out-of-range X_A is rejected.
5. Target scaling is correct.
6. `validate()` rejects straddling layouts.

**`crates/pulsar-metal`**
- Replace the fused L·R epilogue with two more iterations of the chunk loop in `mine`:
  - L_X loads X₁ tiles: X_A as int16 → float, plus E_L[x, π(q)] gathered from an E_L row in threadgroup memory, or a precomputed int16 X₁. It loads F_R tiles as int8.
  - L_Y loads E_L tiles (int8) and W₂ tiles (int16).
  - Each layer folds and hashes with σ₂ and the layer target, and subtracts into the int32 `tot` (Ã carries the minus signs).
- Exactness:
  - L_X partials reach 2080·32·288 ≈ 1.9·10⁷ > 2²⁴, so flush to int32 every 4 K-steps (128 deep: ≤ 8.5·10⁶).
  - L_Y partials reach 32·4096·128 = 2²⁴ at 4 K-steps, so flush every 4 K-steps (or every 3 for margin).
  - The fold takes the layer's int32 total.
- Fuse the gathers:
  - X_A into `apply_noise_a`: one threadgroup per row reads A once, writes A′, and gathers X_A from the CSR lists `gather_right` already uses.
  - Y_B into `apply_noise_b`, with `gather_left`'s lists.
- Hash the 64 leaves of X_A and of Y_B (BLAKE3 on GPU or CPU) to get root_X and root_Y, then σ₂.
- Store X₁ and W₂ as int16, not float32, to cut the 1.24× epilogue penalty.

**T-chain delta (§9), after T works:**
- `params.rs`: s = 320, piece depth d (64 recommended), and fold-weighted targets ∝ (d + f) with f a protocol constant set slightly high.
- `ticket.rs`: group-2 tickets carry the block's 16 main-chunk folds. `digest_b = H(σ₂, i, j, folds)`, and Π_b comes from `permutation(digest_b, b"PB", 0, s)`.
- Ledger: add a challenge window. A later block's VRF picks one main chunk of block b, and the miner must open it, as in a main ticket. A mismatch or a timeout voids the ticket and slashes about 5 ticket rewards. This sits outside the five core files.
- Metal: after the chunk loop, each threadgroup hashes its own folds, draws Π_b (one BLAKE3 XOF of s words, then Fisher–Yates), and builds X₁⁽ᵇ⁾ and W₂⁽ᵇ⁾ tiles on load: X_A tile plus E_L[x][π_b(q)], and Y_B tile minus F_R[π_b⁻¹(q)][y]. It then runs 2s/d short chunks with a fold and hash each.

**Measurement plan** (for `m0_gpu`, once the GPU is free):

| Mode | What it is | Gives |
|---|---|---|
| (a) `MainOnly` | today's TicketsOnly plus noise | pure miner, option (b) |
| (b) `Telescoped` | all layers, writes C = A·B | useful miner |
| (c) `ZeroInputFreeLayer` | A = B = 0, skips one correction layer | pure miner, option (a) |

- Report ms per ticket unit, i.e. (ms)/(D/n).
- Check C = A·B on 256 entries.
- Interleave and rotate as in M0.
- Success criterion: (b)/(a) ≤ 1.02 and (b)/(c) ≈ D/(D − d_max).

## 9. Beyond the floor: T-chain, mixing keyed to each block's own results

### 9.1 Why Theorem 1 does not apply

Model M assumes the extended operands Ã and B̃ are fixed by (A, B, σ) *before* any layer is
computed. The skip in Theorem 1 then works because the miner can compute every other layer
without the skipped one.

If later layers' operands depend on earlier layers' *results*, that is no longer true. To build
layer k the miner needs layer k−1's result, and to derive layer k−1 from the known output it needs
layer k. The relation is circular for every layer except those in the last group. So only a layer
in the final group can be skipped, and that group can be cut into small pieces.

### 9.2 Construction

Start from T with s = 320. For each t×t output block b = (i, j):

- **Group 1 (main):** the n/r main chunks P_{b,1} … P_{b,n/r}, exactly as in T.
- **Block key:** digest_b = H(σ₂, b, φ(P_{b,1}), …, φ(P_{b,n/r})), where φ is the slice fold the tickets already compute. Π_b is the permutation of [s] drawn from digest_b.
- **Group 2 (correction):** build the block's own operands
  - X₁⁽ᵇ⁾ = X_A[i] + E_L[i]·Π_b (t×s) and W₂⁽ᵇ⁾ = Y_B[:, j] − Π_b·F_R[:, j] (s×t);
  - cut each half into pieces of depth d, and ticket each piece: −X₁⁽ᵇ⁾[:, Q]·F_R[Q, j] and −E_L[i, Q]·W₂⁽ᵇ⁾[Q, :].

**Exactness.** The Π_b terms cancel between the two halves for *every* Π_b, so the block's pieces
sum to −(X_A F_R + E_L Y_B)_b and Σ (all layers of b) = (A·B)_b. **proved** (algebra of §4.1, per
block). **checked numerically** (`tchain.py`, n = 1024, r = 256, s = 288, d = 32): exact on 3 blocks
with random and with zero inputs; the correction total is identical under a second, independent
permutation; every piece's slice has rank 32.

**Cost to the honest miner.** Π_b changes per block, so X₁⁽ᵇ⁾ and W₂⁽ᵇ⁾ are built per block. That is
2·t·s additions against 2·t²·s multiply-adds, i.e. 1/t ≈ 1.6% extra simple operations on the
correction layers alone (**cost-model estimate**). No global barrier is needed: each threadgroup owns
its block, already holds its main-chunk folds, and continues straight into group 2.

### 9.3 What a known-output miner can still skip

**Theorem 2 (one small piece).** Under T-chain, consider a miner with A = 0 (any inputs with known
product). Assume:
- (i) the fold is ideal, so digest_b requires every main slice of b exactly;
- (ii) digest_b is checked (§9.4);
- (iii) for this block, computing the correction total C_b by any route other than the honest pieces costs at least t²(s−1). This is a ⟨t, s−1, t⟩ product of generic factors, here E_L[i] times G·F_R[:, j].

Then the miner's cheapest strategy skips exactly one group-2 piece per block. Deriving a main
chunk instead costs at least (s − 1 − r)·t² more than it saves. **proved, given (i)–(iii)**; (iii) is a
**conjecture** (it is the same kind of generic-product assumption as Conjecture 1).

*Proof.*
- **Skipping a main chunk ℓ*.** The miner needs P_{b,ℓ*} = (AB)_b − Σ_{ℓ≠ℓ*} P_{b,ℓ} − C_b. It can get C_b in two ways:
  - (a) Compute C_b directly: ≥ t²(s−1) by (iii).
  - (b) Sum the group-2 pieces under some permutation. The total does not depend on Π_b, but the pieces cost 2s·t² in total, and their tickets are valid only under the true Π_b. That Π_b needs fold(P_{b,ℓ*}), which is exactly what the miner is trying to avoid computing. Without a valid digest (ii) the group-2 tickets fail, so the miner must pay for group 2 again under the true Π_b.

  Either way the miner pays at least t²(s−1) to save t²·r.
- **Skipping a group-2 piece.** Once all main chunks are known, C_b = (AB)_b − Σ_ℓ P_{b,ℓ}. Any one piece is then C_b minus the others. That saves one piece, d·t² plus its fold.
- **Only one piece.** There is one relation per block. ∎

With ticket weight ∝ (d + f), where f ≈ 18 multiply-add equivalents is the measured fold+hash cost
per output entry (7% at depth 256), every piece pays the same per unit of work. The gap is then one
piece's (d + f) over the block's total.

| n | s | piece depth d | gap (useful/pure − 1) | extra fold vs depth-r pieces, paid by everyone |
|---|---|---|---|---|
| 4096 | 320 | 64 | 1.60% | 2.8% |
| 4096 | 288 | 96 | 2.30% | 1.4% |
| 4096 | 288 | 32 | 0.95% | 6.0% |
| 8192 | 320 | 64 | 0.86% | 1.5% |
| 16384 | 320 | 64 | 0.45% | 0.8% |

**cost-model estimate.** For comparison: T gives 5.8–6.6% and today's design 12.5% at n = 4096. The
margin in (iii) is s − 1 − r: 31 at s = 288 and 63 at s = 320. Use s = 320 for safety.

The pieces cannot be mined on their own: every group-2 operand depends on that block's group-1
results. So a mis-set f only shifts reward between the groups. If f is set too low, group 2 is
underpaid and a pure miner skips group 2 entirely, which brings back a gap of roughly
2s·(f − f_set)/total. Set f slightly high.

### 9.4 The price: checking the digest

A group-2 ticket carries the block's n/r = 16 main-chunk fold values (128 B), so the verifier can
recompute Π_b. But the folds themselves are unchecked.

**The attack.** A miner skips main chunk ℓ* and writes a fake fold for it. It then computes the
group-2 pieces under the fake Π_b, sums them to get C_b, derives the true P_{b,ℓ*}, and submits a
valid main ticket for ℓ*. The block's group-2 tickets still carry the fake fold.

**The fix: a post-inclusion challenge plus slashing.**
- After a group-2 ticket is included, a later block's VRF picks one of the 16 main chunks of block b.
- The miner must open that slice (A and B blocks, as in a main ticket), and anyone can recompute its fold.
- A mismatch, or no opening within W blocks, voids the ticket and burns S of the miner's gravity.
- The challenge is drawn *after* inclusion, so the miner cannot withhold the tickets that would be caught.

**Size of S.** The attack saves one main chunk per block: 256/(total ≈ 5204) ≈ 4.9% of the miner's
work at n = 4096, s = 320, d = 64. Group-2 tickets carry 15.8% of ticket weight, so the saving per
group-2 win is 0.049/0.158 ≈ 0.31 ticket rewards (v). Each such win is caught with probability 1/16,
so deterrence needs S ≥ 16·0.31·v ≈ **5 ticket rewards per caught fake** (with c challenged chunks:
5v/c). Gravity is the collateral. **cost-model estimate**

**Verification cost.** One extra main-slice check for each group-2 win: about +33.5 KB and +200 µs,
on about 16% of winning tickets.

### 9.5 Attacks considered against T-chain

| Attack | Outcome | Label |
|---|---|---|
| Skip one group-2 piece (known output) | Works: this is the residual gap in §9.3 | proved |
| Skip a main chunk; get C_b directly | Costs t²(s−1) > t²r | proved, given (iii) |
| Skip a main chunk; fake its fold in the digest | Caught by the post-inclusion challenge with probability 1/16 per group-2 win; slashed | cost-model estimate |
| Skip all of group 2, mine main chunks only | Fair when f is set correctly; a gap appears if f is set below its true value | cost-model estimate |
| Grind digest_b for a weak Π_b | The folds are fixed by the inputs, so the only freedom is a fake fold, which is challenged. Any Π_b keeps L_X pieces at full rank | proved / checked numerically |
| Withhold group-2 tickets that would fail a check | The challenge is chosen after inclusion | by construction |
| Precision asymmetry on int8 cores | As in T (C1) | cost-model estimate |

**What this means.** Theorem 1's floor holds only when the operands are fixed in advance. Keying
the correction's mixing to each block's own results pushes the self-chosen-input gap from about 6%
down to about 1–2% at n = 4096, and to below 1% at n ≥ 8192. The price is:
- an interactive challenge with slashing;
- 1.5–3% more fold work for everyone;
- per-block operand construction in the kernel.

**Chaining further does not help** (**proved**, same argument). Suppose the correction is split into
parts, each keyed to the parts before it. Each part's total does not depend on its own key. For
A = 0 a part's total is one product of the part's depth, half the cost of its two pieces. So a
miner can always pay a later part's total directly and skip a piece of the part before it. The
skippable piece is then the larger of the two, never smaller. One boundary, between the main
chunks and the correction, is the useful one: the correction's total has rank s − 1 > r, which
makes it dearer than any main chunk.

It does not reach zero: some piece in the last group is always skippable, so the residual is one
piece of depth d. A d chosen for the gap pays fold overhead as 1/d. This is new as far as I know.
Its weakest link is assumption (iii), together with the challenge economics.

### 9.6 Two smaller ideas

**The fold sets the floor for adaptive designs** (**proved**, from §9.3). The last group always
has one piece that a known-output miner can skip, and that piece must be folded. So the gap is at
least about f/(per-block total), roughly 0.35% at n = 4096, however small d gets. Shrinking d
raises everyone's fold cost as (2s/d)·f.

A single-lane fold on group-2 pieces would halve f (one fmix32 per entry instead of two). That
halves both the floor and the extra fold work. Its security is the same open question as today's
two-lane fold (`hardness.md` §6). **cost-model estimate**

**A public-goods fallback** (**design option**, not analyzed in depth). When paid demand is low,
the fallback could route jobs from a curated public queue instead of PRG matrices. One example is
embedding a public corpus with an open-weight model. Mining at zero demand would then still
produce public outputs.

Problems:
- Queue items are public in advance, so a server could precompute their products and know its output. Under T that brings the full free layer back (about 6%); under T-chain only one small piece (about 1.6%).
- Items should be released by the beacon at routing time and deduplicated.
- Whether anyone wants the outputs is exactly what receipts cannot show (Demirel).

So pair this only with T-chain, and treat the usefulness of the outputs as unproven.

## 10. NVIDIA int8 tensor cores (T8)

NVIDIA tensor cores (H100, B200, RTX) run int8×int8 → int32 multiply-adds at a fixed cost,
whatever the bit width of the operands. T's correction operands are wider than int8: |X₁| ≤ 64·(2n/r) + 32
and |W₂| ≤ 127·(2n/r) + 32, i.e. 12–13 bits. That is why C1 charges w ≈ 2. This section makes every
ticketed multiply-add an int8 tensor-core op, then works out what the fold costs next to tensor-core
throughput and which parameters follow.

### 10.1 Limb-split correction layers

Split each wide operand V into int8 limbs, V = b·H + L, with L ∈ [−b/2, b/2) and H = (V − L)/b.
The correction becomes four int8 layers of depth s, each ticketed like a chunk:

  −L_X·F_R,  −b·(H_X·F_R),  −E_L·L_W,  −b·(E_L·H_W)

where (H_X, L_X) are the limbs of X₁ and (H_W, L_W) the limbs of W₂. The factor b is applied when a
layer's int32 result is added to the useful accumulator: a shift, not a multiply-add.

**Exactness.** Σ(main layers) plus these four layers equals A·B. **proved** (V = bH + L exactly).
**checked numerically** (`limbs.py`, n = 1024, r = 256, s = 288, b = 256): exact with random inputs
and with zero inputs, and every limb operand fits int8.

**int32 headroom.** No flushes are needed on tensor cores, because int8 MMA accumulates in exact
int32. The bounds at n = 16384, r = 512 are:
- a chunk is at most 127²·r = 8.3·10⁶;
- the running total is at most 127²·n = 2.6·10⁸, below 2³¹ for n up to 133k;
- a hi-limb layer is at most b·|H|·32·s.

Pick b so that |H| ≤ 127. At n = 16384 the bounds are |X₁| ≤ 4128 and |W₂| ≤ 8160, so b ≥ 65 is
needed and **b = 64 is not enough for W₂**. Use b = 128 (|H_W| ≤ 64) or b = 256. **proved** (bounds).

**Rank.** With random inputs every limb layer has full inner rank s (288 of 288). **checked numerically**

### 10.2 The hi limb is degenerate or sparse, and that matters

1. **Zero inputs make H_X identically 0.** With A = 0, X₁ = E_LΠ ∈ [−32, 31], so with b ≥ 64 the hi limb is all zeros. Its slices are zero and its tickets are free (**checked numerically**: H_X·F_R has rank 0). Under self-chosen inputs this is a break, not just a gap. Do not ticket hi limbs unless one of the following holds:
   - (a) **input binding:** routed jobs or PRG fallback (§5), so A is never zero by the miner's choice;
   - (b) **the offset variant:** split X₁ + O, where O is a σ₂-derived int8 matrix, and add a ticketed compensation layer +O·F_R (likewise O′ on the W side). It is exact (**checked numerically**). With A = 0 the hi limb becomes a carry in {−1, 0, 1}, the hi layer has full rank 288, and the compensation layer creates no extra skip. With A = 0, any two of {lo, hi, comp} plus one narrow pass computing X₁F_R directly give the third, for the same three passes (**proved**, counting passes).
2. **The hi limb is sparse.** With b = 256, H_X is 80% zeros for random inputs at n = 1024, and 94% zeros for the offset variant with A = 0 (**checked numerically**). Sparsity matters on NVIDIA because 2:4 structured sparsity runs int8 tensor-core MMAs at 2× when the left operand has at most 2 nonzeros in every group of 4.
   - At density p = 0.2, 97.3% of groups already qualify (1 − 4p³(1−p) − p⁴), so a hi layer runs at about 0.5–0.55× cost with a small fix-up (**cost-model estimate**). That is a real GPU shortcut.
   - **Fix:** choose b so the hi limb is dense. Under input binding at n = 16384, X₁ has σ ≈ 37·√(2n/s) ≈ 290 (**cost-model estimate**, from the sum of ±A terms). With b = 128 the hi limb has σ ≈ 2.3 and about 17% zeros: no 2:4 gain. b = 128 also satisfies the headroom bound above.
   - Under self-chosen inputs, the offset variant's carry limb stays very sparse whatever b is. So T8 with self-chosen inputs loses about half a layer per hi limb on GPUs with sparse tensor cores (**cost-model estimate**).
3. **Low entropy and Four Russians.** A hi limb with alphabet size q can be multiplied with Four-Russians tables. Precompute all q^k combinations of k rows of F_R for each column block, amortized over the n/t row blocks. That costs about 1/k + q^k/(k·n) vector additions per honest multiply-add (**cost-model estimate**):
   - q = 7, k = 3, n = 16384: 0.34, i.e. 3× fewer operations;
   - q = 3 (offset carry), k = 6: about 0.17.

   But the table lookups and additions run on CUDA cores. Their int32 throughput on an H100 is 30–59× below int8 tensor-core throughput (§10.4), so Four Russians is 10–20× *slower* on NVIDIA. It does matter for a bit-serial or CPU cost model, where low-entropy limbs are cheaper. That joins the precision-asymmetry caveat of `hardness.md` §5.2. **cost-model estimate**

### 10.3 Floor and gap for T8

**With input binding** (recommended on NVIDIA):
- The correction is 4 int8 layers of depth s, so every ticketed multiply-add is one int8 tensor-core op (w = 1).
- The useful-vs-fallback gap falls back to preparation only, O(n²): noise application, the X_A and Y_B gathers, the limb split and hashing. At n = 16384 that is about 0.05% in the operation count, before memory effects (**cost-model estimate**).
- A self-dealing poster with A = 0 gains the free layer (Theorem 1) plus the zero hi limb, i.e. about 2 layers of depth s, which goes into the fee floor of §5.3.

**With self-chosen inputs:**
- The correction is 6 layers: lo, hi and comp, for both X and W.
- The floor is one layer: s/(n + 5s), which is 1.45% at n = 32768, r = 512.
- Add the 2:4-sparse X carry limb, about 0.5·s/(n + 6s) ≈ 0.7% more. W₂ stays wide even with B = 0, because Y_B = E_R·F, so its hi limb is dense at b = 128.
- Total about 2.2% at n = 32768 (**cost-model estimate**).
- T-chain (§9) can cut the free-layer part. The sparse-carry part remains.

**Today's design on int8 tensor cores**, for comparison: 4s/n, i.e. 12.5% at n = 16384 with
s = 513 (wide correction at w = 2, unticketed).

### 10.4 Fold cost against tensor-core throughput

**Throughput assumptions.**
- **H100 SXM dense int8:** 3958 TOPS with sparsity, halved for dense = 1979 TOPS = 989.5 T multiply-adds/s. The datasheet states the sparse figure and that dense is half ([Cisco-hosted datasheet](https://bxin.cisco.com/c/dam/en/us/products/collateral/servers-unified-computing/ucs-c-series-rack-servers/nvidia-h100-80-gpu.pdf), [Colfax](https://colfax-intl.com/nvidia/nvidia-h100), via search).
- **H100 CUDA-core int32:** assumed 64–128 simple ops per clock per SM × 132 SMs × 1.98 GHz = 16.7–33.5 T ops/s. **Assumption from memory:** I could not retrieve the CUDA guide's throughput table to confirm it.
- **Ratio:** R_mac/R_int ≈ 30–59 on the H100.
- **RTX 4090** (from memory, unverified): 660 dense int8 TOPS against about 20.6 T int ops/s, a ratio of about 16.

**Fold operation count** per output entry per slice, in int32 ops:
- today's two-lane fmix32 fold: 20;
- a one-lane fold v ↦ acc + ((v ⊕ k)·M ⊕ ((v ⊕ k)·M ≫ 15)): about 5;
- BLAKE3 per slice: about 0.2 per entry at t = 64, negligible.

The one-lane fold is as research-grade as fmix32. Both are nonlinear in every entry, which is what
`hardness.md` asks of a fold. A degree-2 fold would be broken (Gram attack).

**Fold time over MMA time** = (ops per entry)·(R_mac/R_int)/r. **cost-model estimate**

| r | fmix32 ×2, H100 | fmix32 ×2, RTX 4090 | 1-lane, H100 | 1-lane, RTX 4090 |
|---|---|---|---|---|
| 256 | 2.3–4.6 | 1.25 | 0.58–1.16 | 0.31 |
| 512 | 1.2–2.3 | 0.62 | 0.29–0.58 | 0.16 |
| 1024 | 0.58–1.16 | 0.31 | 0.14–0.29 | 0.08 |
| 2048 | 0.29–0.58 | 0.16 | 0.07–0.14 | 0.04 |

So on an H100 the fold, not the multiply, is the bottleneck at today's r = 256: 2–5× the tensor-core
time (consistent with `hardness.md` E1's 1.6–2.3×, which assumed the faster integer rate). There are
two ways to bring it to 5–10%:
- **Sequential**, with fold and MMA serialized: the one-lane fold at r = 2048 gives 7–14%. With fmix32, r ≥ 8192 is needed.
- **Overlapped:** CUDA cores fold one warpgroup's finished chunk while the tensor cores run the other warpgroup's next chunk (CUTLASS-style ping-pong). The fold is then hidden whenever fold/MMA < 1, i.e. the one-lane fold at r ≥ 512 (0.29–0.58). The residual is issue contention, which must be measured. **conjecture**

**One more useful-only cost to remove.** If tickets fold each chunk's product P_ℓ, the useful miner
must also keep the running total: one extra int32 op per entry per chunk, which is 6–12% of MMA time
at r = 512 on an H100. The pure miner skips it by zeroing accumulators per chunk.
- **Fix:** fold the running prefix sum S_ℓ = Σ_{ℓ′≤ℓ} P_ℓ′ instead, as cuPOW's transcript does. The MMA accumulates without ever resetting, and every miner reads the same register values.
- Theorem 1, T and T-chain carry over unchanged, because Theorem 1 holds for any ticket function. Hardness is equivalent, since S_ℓ is not available without P_ℓ.

**proved** (equivalence of the ticket objects); the cost is a **cost-model estimate**.

**How s grows with r.** s ≥ r+1, and T8 with binding has a 4s-deep correction, so
correction/n ≤ 15% needs n ≥ 4s/0.15 ≈ 27s. **cost-model estimate**

| r | s | n (correction share) | self-chosen, 6 layers: n (floor) |
|---|---|---|---|
| 512 | 513 | 16384 (12.5%) | 32768 (1.45%) |
| 1024 | 1025 | 32768 (12.5%) | 65536 (1.45%) |
| 2048 | 2049 | 65536 (12.5%) | 131072 (1.45%) |

For rectangular jobs n_rows × K × n_cols, replace n with the inner dimension K. Large-K jobs (weight
gradients) fit any row; forward and inference GEMMs with K = 4096–16384 fit only r = 512.

### 10.5 Recommended NVIDIA parameters

| Parameter | Value | Why |
|---|---|---|
| t | 64 | Ticket granularity only. The CTA tile can be 128×128 (4 slices per tile). A ticket opens 2·t·r = 64 KB, and the CPU verifies 2.1 M multiply-adds (about 0.5 ms) |
| r | 512 | One-lane fold at 0.29–0.58 of MMA time, hidden with ping-pong |
| s | 513 (T) or 544 (T-chain, margin s − 1 − r = 31) | s ≥ r+1, and a multiple of 32 for T-chain alignment |
| K (inner dimension) | ≥ 16384 | Correction 4s/K ≤ 12.5% |
| Inputs | 7-bit, [−64, 63] | So that A + E fits int8. Full-range int8 workloads would need their own limb split on the main layers (2× cost), so quantize to 7 bits |
| Limb base b | 128 | Fits |H_W| ≤ 64, and keeps the hi limb dense (no 2:4 gain) |
| Fold | one-lane mul-xorshift over prefix sums S_ℓ | 4× cheaper than fmix32 ×2, and no useful-only total update |
| Inputs for consensus tickets | routed jobs + PRG fallback (§5) | Needed so the hi limb is never zero by choice |

If ping-pong overlap fails on real hardware, the sequential fallback is r = 2048, s = 2049 and
K ≥ 65536. That is only realistic for weight-gradient GEMMs.

All of §10.5 is a **cost-model estimate** plus design choices. Nothing here has run on NVIDIA hardware.

### 10.6 CUDA kernel sketch (sm_90, with an sm_80/89 path)

**Pre-pass kernels** (memory-bound, O(n²)):
1. **Noise:** A′ = A + E and B′ = B + F as int8, as Metal's `apply_noise_a/b` do.
2. **Correction factors:** X_A = A·F_L and Y_B = E_R·B′ by CSR gathers, the same inverse lists as `gather_right/left`.
3. **Limbs:** X₁ = X_A + E_L[·, π(·)] and W₂ = Y_B − F_R[π⁻¹(·), ·], split into int8 limbs L_X, H_X, L_W, H_W with b = 128.
4. **Commitments:** BLAKE3 leaves of X_A and Y_B for root_X and root_Y, then σ₂ (T) or digest_b (T-chain, in the main kernel instead).

Steps 1–3 can be fused into two kernels, one per side.

**Main kernel**, persistent, one CTA per 128×128 output tile, warp-specialized as in CUTLASS:
- **Producer warp:** TMA loads 128×64 tiles of A′ and 64×128 tiles of B′ into shared memory, multi-stage.
- **Two consumer warpgroups** ping-pong on two output tiles. Each issues `wgmma.mma_async` int8 → int32 into register accumulators. On sm_80/89, `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
- **Chunk boundary**, every r = 512 of K:
  - the warpgroup waits for its wgmma group;
  - each thread applies the one-lane fold to the accumulator entries it holds. These are prefix sums, so nothing is reset;
  - warp shuffle-reduce, then a shared-memory reduce per 64×64 slice, giving 4 slices per tile;
  - one thread per slice runs a single BLAKE3 compression on (σ, i, j, ℓ, fold) and compares the result with the layer target. Winners go to a global queue with `atomicAdd`. Unlike today's Metal kernel, scores are not written for every slice.
  - The other warpgroup's wgmma keeps the tensor cores busy meanwhile.
- **Correction layers:** after the n/r main chunks, the same loop runs four more "chunks" of depth s over [L_X | H_X | E_L | E_L] × [F_R ; F_R ; L_W ; H_W]. These are separate accumulators, so the factor b = 128 can be applied when they are combined: total += lo + 128·hi. Each layer is folded and hashed with σ₂. With prefix-sum tickets, a layer's "prefix" is the running useful total after that layer, so the order of the four layers is fixed by the protocol.
- **T-chain:** at the main/correction boundary, each CTA hashes its slices' main-chunk folds into digest_b. It draws Π_b with a short BLAKE3 XOF plus Fisher–Yates over s (in shared memory), then builds X₁⁽ᵇ⁾ and W₂⁽ᵇ⁾ tiles on load from X_A, E_L, Y_B and F_R with π_b gathers. In that case the limb split happens in the loader, not the pre-pass.
- **Epilogue:** store the int32 total, which is A·B, with TMA.

**Flush schedule:** none needed. Int8 MMA accumulates in exact int32, and the bounds in §10.1 stay below
2³¹ for K ≤ 133k. This is unlike the M3 float32 path.

**Registers:** a 128×128 int32 accumulator is 64 KB per warpgroup, i.e. 128 registers per thread at
128 threads. With prefix sums there is no second "total" copy. Ping-pong means two warpgroups, each
with its own accumulator. This matches CUTLASS's int8 ping-pong configurations (**design choice, not
built**).

### 10.7 What must be measured on real NVIDIA hardware

1. **Fold cost:** the SASS instruction count and pipe of the one-lane fold and of fmix32, and the actual int32 issue rate on sm_90, which settles R_int (the 30–59 ratio range).
2. **Overlap:** main-loop throughput with chunk-boundary folds at r ∈ {512, 1024, 2048}, sequential against ping-pong, as a fraction of plain int8 GEMM (cuBLASLt `s8s8s32`). This decides r.
3. **Three modes:** as on M3 — main only; T8 useful (all layers, C = A·B checked); zero-input with the free layer. Report ms per ticket unit.
4. **Pre-pass cost:** noise, gathers, limbs and hashing at n = 16384. It has to be a small fraction of the 4.4 ms GEMM (16384³ / 989.5 T).
5. **Sparse tensor cores:** whether `mma.sp` on 2:4-pruned hi limbs gives the predicted about 2× for b = 256 limbs and nothing for b = 128 limbs.
6. **Exactness** on extreme inputs (A = −64, B = 63 constant) at the largest K used.
7. **Power and clocks:** a fold-heavy kernel may throttle tensor-core clocks differently from cuBLAS.

## 11. Open problems

1. **Conjecture 1′.** Prove it, or reduce L_X and L_Y hardness to Conjecture 1 without §4.6's factor-4 loss.
2. **Escaping model M.** Is there a useful output that is not a linear function of ticketed layer products, yet is cheap to extract? Theorem 1 does not apply to such a scheme.
3. **int8 tensor cores.** Either prove the limb-split variant under input binding, or find a correction with narrow operands. The column degree of F_L is at least 2n/s, so X_A is at least 2n/s·64 wide.
4. **Preparation.** Fuse it and measure.
5. **T-chain assumption (iii).** Prove that computing the correction total C_b = E_L[i]·G·F_R[:, j] without the pieces costs t²(s−1), at least in the bilinear model. Separately, check that the challenge-and-slash parameters hold when gravity is spread across many identities, since the slash can only burn the gravity that identity holds.
6. **Self-chosen inputs.** Users who want to mine on their own workload pay the floor d_max/D under T, or about one piece under T-chain. Decide whether to allow this with a burned fee (§5.1) or to disallow it.

## References (opened for this note)

- I. Komargodski, O. Weinstein. *Proofs of Useful Work from Arbitrary Matrix Multiplication.* [arXiv:2504.09971](https://arxiv.org/abs/2504.09971). Covers Decode and the correction cost O(n²r), Assumption 6.4, the remark on skipping Decode, and Appendix A (self-canceling rotation, defeated by A = B = 0).
- Y. Bar-On, I. Komargodski, O. Weinstein. *Proof of Work With External Utilities.* [arXiv:2505.21685](https://arxiv.org/abs/2505.21685). An equilibrium model with compute coupons; no construction and no lower bound.
- Pearl Research Labs. *Pearl INT whitepaper.* [pearlresearch.ai/research/int-whitepaper](https://pearlresearch.ai/research/int-whitepaper). It requires a direct-execution proof against degenerate inputs. It assumes in an illustrative example that useful processors pay about a 10% overhead, and it has no mechanism binding inputs to paid jobs.
- Ö. Demirel. *Proof of Demand Is Not Proof of Work.* [ePrint 2026/1492](https://eprint.iacr.org/2026/1492). Proposition 4 and Corollary 4, read from the abstract only.

Sibling notes in this repo: `research/hardness.md` (§5.2 precision asymmetry, §9.2 Proposition 8)
and `research/verified-jobs.md` (row-claim Freivalds for routed jobs).

## Appendix A: numerical checks

All checks ran in numpy 2.3.5 at `nice -n 19` with single-threaded BLAS, each in under 3 s. Every
value stays below 2⁵³, so float64 BLAS products are exact integers.

| Check | Result |
|---|---|
| Ã·B̃ = A·B | exact at (512,128,129), (1024,256,257), (1024,256,288) |
| Free layer with A = 0: the deepest layer equals minus the sum of the others | exact on 3 blocks per size |
| Rank of the stacked layer slices of one block | m − 1 with zero inputs, m with random inputs |
| Inner rank of each layer's n×n product (zero inputs, A = 0, B = 0) | equal to its depth for every within-half layer |
| Straddling layer | 147 of 171 at n = 1024; 70–73 of 86 at n = 512 |
| G − Π rank at n = 4096 | full in 300/300 draws for s = 257 and 288 |
| Max \|X_A\|, \|Y_B\| at n = 1024 | 412–449 and 540–644 (honest bounds 512 and 1016) |
| Hadamard outer factors, n = 1024, r = 128 | exact; 49,537 operations against 524,288 multiply-adds (10.6×) |
| T8 limbs (§10), n = 1024, r = 256, s = 288, b = 256 (`limbs.py`) | exact, with random and with zero inputs; every limb fits int8; all four limb layers have rank 288 with random inputs; with zero inputs H_X ≡ 0 (rank 0, free tickets); the offset variant is exact, its hi limb is in {−1, 0, 1} with 94% zeros, and it has rank 288 |
| T-chain (§9), n = 1024, r = 256, s = 288, d = 32, Π_b from a BLAKE2b digest of the block's main slices | exact per block (random and zero inputs); correction total identical under an independent second permutation; every piece's slice has rank 32 |

```python
# Construction T check (condensed from the scratch script used for this note).
import numpy as np
def permpath(rng, n, r, s):                      # n x s, PermPath per r-chunk, as in noise.rs
    m = np.zeros((n, s))
    for l in range(n // r):
        p = rng.permutation(s); rows = np.arange(l*r, (l+1)*r)
        m[rows, p[:r]] += 1; m[rows, p[1:r+1]] -= 1
    return m
def build(n, r, s, rng, zero=False):
    A = np.zeros((n, n)) if zero else rng.integers(-64, 64, (n, n)).astype(float)
    B = np.zeros((n, n)) if zero else rng.integers(-64, 64, (n, n)).astype(float)
    EL = rng.integers(-32, 32, (n, s)).astype(float); FR = rng.integers(-32, 32, (s, n)).astype(float)
    ER = permpath(rng, n, r, s).T; FL = permpath(rng, n, r, s)
    Ap, Bp = A + EL @ ER, B + FL @ FR
    XA, YB = A @ FL, ER @ Bp
    Pi = np.eye(s)[:, rng.permutation(s)]        # drawn from sigma_2, after root_X, root_Y
    At = np.concatenate([Ap, -(XA + EL @ Pi), -EL], axis=1)
    Bt = np.concatenate([Bp, FR, YB - Pi @ FR], axis=0)
    return A, B, At, Bt
rng = np.random.default_rng(1); n, r, s, t = 1024, 256, 288, 64
A, B, At, Bt = build(n, r, s, rng)
assert np.array_equal(At @ Bt, A @ B)            # usefulness is exact
layers = [(l*r, (l+1)*r) for l in range(n // r)] + [(n, n+s), (n+s, n+2*s)]
_, _, Z, W = build(n, r, s, rng, zero=True)      # pure miner, A = B = 0
P = [Z[:t, a:b] @ W[a:b, :t] for a, b in layers]
assert np.array_equal(-(sum(P) - P[-1]), P[-1])  # the free layer (Theorem 1)
print([np.linalg.matrix_rank(Z[:, a:b] @ W[a:b, :]) for a, b in layers])  # depths: full rank
```
