# Slice-ticket hardness: models, reductions and attacks

Status: research note, 2026-10-24. It covers Conjecture 1 (whitepaper §4.3, assumption A4) for the
final layout: PermPath, s = r+1, dense outer factors, fmix32 fold, n = 4096, t = 64, r = 256.

Every claim carries one label:

- **proved**: the proof is given here;
- **checked numerically**: the script and its output are named (scripts are in the session scratch
  folder, listed in §8; all ran on one core at `nice -n 19`, each in under 10 s);
- **cost-model estimate**: arithmetic on stated assumptions, not measured;
- **conjecture**: open.

## 0. Results at a glance

| # | Result | Label |
|---|---|---|
| T1 | Ticket hardness reduces to computing the slice's entries, once the fold is ideal and the ticket carries its fold value (§2) | proved (ideal fold) |
| T2 | **Depth-3 lower bound.** Every algorithm that forms products of free affine forms and accumulates them into outputs pays at least t²·rank(D_ℓD′_ℓ) accumulations per slice. That is exactly t²r for the final layout, for every seed, every A, B, any precomputation and any sharing of products across slices, chunks or beacons. The bound reproduces Table 1's inner-layout breaks, the B rows (§3.1) | proved |
| T3 | **Non-scalar model.** One slice (or one whole chunk) has the same non-scalar complexity as generic ⟨t,r,t⟩ (resp. ⟨n,r,n⟩) matrix multiplication, for every A, B and every seed. This formalizes the clause "except generic fast-multiplication speedups" (§3.2) | proved |
| T4 | **Multi-chunk.** In the pure bilinear model, the pure miner's 16 chunks per seed have about half the tensor rank of 16 independent chunks, so direct sum fails for these correlated instances. The saving disappears once recombination is charged (§3.3) | proved (structure) + checked numerically (rank) |
| T5 | **Reduction from matrix multiplication.** Over F_p with uniform noise, a slice or chunk attack at cost T gives worst-case matrix multiplication at cost 4T + O(n²) (§4) | proved (F_p idealization) |
| A0 | **Protocol hole, not hardness.** The ledger and mempool accept unchecked tickets, and a ticket wins with probability p whether or not anyone computed it. A miner who submits blind tickets pays 0 multiply-adds per attempt; the verifiers pay t²r. At devnet parameters this yields about one free ticket per full block (§5.0). **Fixed** in 40c94ef and c3818ea | proved (code reading, before the fix) |
| A1 | **Forest attack** on the old RandomSparse layout: 0.836× honest, cheaper than Table 1's 0.865×. The final layout holds at exactly 1.000× (§5.1) | checked numerically |
| A2 | **Precision asymmetry.** The pure miner's operands are 7-bit where honest operands are 8-bit. That gives 0.75–0.77× in a bit-operation cost model, 1.0× on int8 tensor cores (§5.2) | cost-model estimate |
| A3 | Zero-skipping, fold guessing, reuse of AB, transpose symmetry, fmix32 low bits, degree-2 folds and more (§5.3–5.9) | mixed; none beats 1.0× for the final layout |
| T6 | **Universality.** Honest and pure miners evaluate the same bilinear map on different input distributions, so any pure-miner edge is distributional: narrower operands, different value frequencies, or cross-chunk correlation (§9.1) | proved |
| T7 | **End-to-end.** With a slice-keyed, position-bound fold F* (§9.3), random oracles, ΣΠΣ arithmetic and large-field noise, every winning ticket costs at least t²r accumulations (§9.4). The 64-value real noise is the precise gap left | proved (idealized) |
| D1 | Cheap correction forces correlated chunks. Wide noise, s ≈ 2r + m/2, removes the bilinear-model slack at about 2× the correction cost; kept in reserve (§9.2) | cost-model estimate + checked numerically |
| E1 | The fold may cost more than the multiply on int8-tensor-core GPUs: about 1.6–2.3× the slice's MAC time on an H100-class part at r = 256 (§7) | cost-model estimate |

**Verdict.** No attack on the final layout's *hardness* goes below 1.0× honest multiply-adds, in any
model here. The depth-3 model is the strongest unconditional statement, and it is tight. Three
things stay open and are stated as precise conjectures in §6: algorithms that share partial sums
(depth ≥ 4), the real fold versus an ideal one, and integers versus F_p. Fix A0 in the protocol
regardless of the hardness question.

## 1. Setup and four structural lemmas

Fix a seed σ and a slice (i, j, ℓ). Write m = n/r = 16 for the number of chunks.

- U := E_L restricted to row block i, a t×s matrix with i.i.d. entries uniform on [−32, 31].
- W := F_R restricted to column block j, an s×t matrix with the same distribution.
- D := E_R restricted to chunk ℓ, an s×r matrix. Column c is e_π(c) − e_π(c+1), where π is the chunk's
  permutation of [s].
- D′ := F_L restricted to chunk ℓ, an r×s matrix. Row c is (e_π′(c) − e_π′(c+1))ᵀ.
- X := UD (t×r) and Y := D′W (r×t) are the noise blocks.

The slice is P = (A_iℓ + X)(B_ℓj + Y). Honest cost is t²r multiply-adds (MACs), here 2²⁰.

**Lemma 1 (the chunk noise is a permuted path Laplacian).** DD′ = Π L Π′ᵀ. Here Π has columns
e_π(0), …, e_π(r), and Π′ likewise for π′. L is the Laplacian of the path 0–1–…–r: diagonal
(1, 2, …, 2, 1), off-diagonals −1. Its rank is r, and its kernel is spanned by the all-ones vector 1.
**proved**

*Proof.* Expand (DD′)[π(k), π′(k′)] = Σ_c D[π(k), c]·D′[c, π′(k′)]. D[π(k), c] is +1 when c = k and −1
when c = k−1. D′[c, π′(k′)] is +1 when k′ = c and −1 when k′ = c+1. So the entry is 2 on k′ = k for
interior k, 1 at the two ends, and −1 on k′ = k ± 1. ∎ (Checked numerically as well:
`check_structure.py` §1 prints `G == P_pi L P_pi'^T : True`, rank r.)

**Lemma 2 (exact change of variables).** For each row u ∈ Z^s, the map u ↦ (uD, u_π(r)) is a
bijection Z^s → Z^r × Z with an integer inverse. So (U, W) ↔ (X, z, Y, z′) is an invertible integral
linear change of variables. It costs O(tr) additions each way. **proved**

*Proof.* D = Π D₀, where D₀ is the standard path incidence. Delete row r of D₀ and an upper-bidiagonal
r×r matrix with unit diagonal remains (det 1). The inverse is the suffix sum
u_π(k) = u_π(r) + Σ_{c ≥ k} x_c. ∎ (`check_structure.py` §2: det = 1, 1ᵀD = 0.)

**Lemma 3 (single-chunk distribution does not depend on π).** Each row of X equals
(v₀ − v₁, v₁ − v₂, …, v_{r−1} − v_r) with v_k = u_π(k). Because s = r+1, π visits every index, and a
permutation of an i.i.d. vector is i.i.d. So X has the same law for every π. Across chunks ℓ ≠ ℓ′,
X_ℓ and X_ℓ′ are correlated, since both are linear images of the same E_L. **proved**

**Lemma 4 (no weak permutations for the pure miner).** When A = B = 0, P = (UΠ) L (Π′ᵀW). The pair
(UΠ, Π′ᵀW) has the same law as (U, W), and relabelling columns is free. So for every pair (π, π′),
the slice problem is the single problem "compute U L W for i.i.d. U and W", up to a free relabelling.
Grinding seeds for weak permutations gains nothing. Only U and W could be weak, and they are uniform
over 64^{2ts} values. **proved**

A consequence of Lemmas 1–2 (**proved**): Table 1's zero-input row (PermPath, 1.004×) is exactly 1.000×
in MACs. Compute X = UD with tr subtractions, then XY. Its 0.4% excess came from multiplying by
E_L[:, U] with s = r+1 columns instead of first forming the r differences.

## 2. From tickets to slices (ideal fold)

**Model.** BLAKE3 is a random oracle H, and the score is the first 64 bits of its output; a ticket
wins when the score is below T, with p := T/2⁶⁴. The ideal fold is a second random oracle
Φ(σ, i, j, ℓ, M) → {0,1}⁶⁴, independent of H, where M is the multiset of the slice's t² entries. (The
real fold, Φ(M) = (Σ_v g_a(v), Σ_v g_b(v)) mod 2³² with g_x(v) = fmix32(v ⊕ k_x), is discussed after
the theorem.) The **φ-ticket** format (recommendation R1, §7) adds the claimed fold φ to the ticket.
The verifier first checks H(σ‖i‖j‖ℓ‖φ) < T, which costs one hash, and only then recomputes the slice
and checks that φ is correct.

**Theorem 1.** Take φ-tickets and an adversary that makes q_Φ queries to Φ and q_H queries to H, then
submits tickets. Each submitted ticket whose multiset M_τ was never queried to Φ is valid with
probability at most 2⁻⁶⁴. Hence the expected number of valid tickets is at most
p·(number of distinct slices whose full multiset was queried to Φ) + q_sub·2⁻⁶⁴. So the cost per win
is at least the cost of producing 1/p slice multisets. **proved**

*Proof.* If M_τ was never queried, Φ(M_τ) is uniform and independent of the adversary's view. The
claimed φ therefore equals it with probability 2⁻⁶⁴. When M_τ was queried, the adversary knows φ, and
H(σ‖i‖j‖ℓ‖φ) is a fresh uniform value unless it was queried. Each queried slice therefore wins with
probability p, and the adversary cannot influence that, since σ is fixed by the commitments. ∎

**Remarks.**

1. **The current format is different, and this matters.** Today the ticket carries no φ. A
   submitter who never computed the slice still wins with probability exactly p, because validity is
   a property of (σ, i, j, ℓ), not of what the submitter did. The verifier pays for the draw. See
   §5.0.
2. **The real fold is not an ideal oracle.** Its domain is small: entries satisfy
   |v| ≤ r·127² ≈ 2²², so g can be tabulated once. It is also additive over the multiset, so fold
   collisions are easy (generalized birthday). Collisions do not matter for proof of work; what the
   reduction needs is unpredictability. Two facts support that.
   - (a) *Universality* (**proved**). For a uniformly random g and two distinct histograms N ≠ N′, the
     folds collide in one lane with probability ≤ 2^{12−32}. They differ at some value v with
     0 < |N_v − N′_v| ≤ t² = 2¹², and (N_v − N′_v)·g(v) mod 2³² is then uniform on a coset of size
     ≥ 2²⁰. The two lanes evaluate g at disjoint points: v ⊕ k_a = v′ ⊕ k_b has no solutions in the
     entry range (**checked numerically**: `check_structure.py` §5 prints 0 collisions over all
     8,258,049 values). Two lanes together give ≤ 2⁻⁴⁰. So a strategy that commits to a wrong
     histogram before g is fixed is right with probability ≤ 2⁻⁴⁰.
   - (b) *No low-bit shortcut* (**checked numerically**). Output bit 0 of fmix32 flips with
     probability 0.498–0.502 when any single one of the 32 input bits flips (`check_structure.py` §6).
     So the fold's low bits are not a function of the entries' low bits. That would have been the
     XOR-fold failure in Table 1 (A′).

   What is not proved: that no algorithm computes Σ fmix32(P_xy ⊕ k) faster than computing every P_xy.
   This is Conjecture F in §6.
3. **Guessing slack** (**cost-model estimate**). Guessing b bits of φ costs 2^b hash calls per
   candidate slice. If one BLAKE3 compression costs about 2¹⁰–2¹² MAC-equivalents, guessing pays only
   for b ≤ ~9. Even then, the remaining ≥ 55 bits would have to come almost free. Leaving k entries
   uncomputed and guessing them saves k·r MACs but divides the success probability by roughly 2^{14.7k}.
   For the pure miner each entry is close to Gaussian with standard deviation
   ≈ √256 · 682.5 ≈ 1.1·10⁴, which is about 14.7 bits of min-entropy. This is never worthwhile.

## 3. Lower bounds in restricted models

Throughout, the *input variables* are the noise entries (E_L and F_R as indeterminates). The miner's
A and B are constants of its choice. Programs may depend arbitrarily on everything discrete: the
permutations, A, B, the indices, and any precomputation that does not use the beacon.

### 3.1 Depth-3 accumulation model: tight, and it explains the inner-layout breaks in Table 1

**Model ΣΠΣ.** A program computes, at no cost, any affine forms λ_k and μ_k of the variables. It forms
products z_k = λ_k·μ_k, and each product can be reused by any number of outputs at no cost. It then
outputs each requested entry o as o = Σ_k γ_{o,k}·z_k + (an affine form). Cost is the number of
nonzero γ_{o,k}, that is, the accumulation edges. On any hardware each edge is at least one add or
MAC. The model includes:

- all GEMM-shaped attacks, including every Table 1 attack except D;
- the low-rank and forest factorizations;
- summation by parts;
- reuse of products across slices, rows, chunks and beacons;
- precomputing AB or anything else that does not use the beacon.

It excludes *shared partial sums of products* (depth ≥ 4), which is where Strassen-type algorithms
and attack D live.

**Theorem 2.** In model ΣΠΣ, any program that outputs every entry of a set S of slices costs at least
|S|·t²·ρ, where ρ = rank(D_ℓ D′_ℓ). The bound holds even if the program is correct only on a fraction
greater than 1/32 of the noise values. For PermPath, ρ = r for every seed (Lemma 1), so the bound is
|S|·t²·r, which honest GEMM achieves. The factor is exactly 1, not 1−o(1). **proved**

*Proof.* Fix one output o = P[x, y]. Its homogeneous degree-2 part is q_o = u_x (DD′) w_y, where u_x is
row x of U and w_y is column y of W. Terms involving A and B have degree ≤ 1. As a symmetric quadratic
form on (u_x, w_y), q_o has the matrix [[0, G], [Gᵀ, 0]] with G = DD′, so its rank is 2ρ. Each
product z_k has degree-2 part λ_k^lin·μ_k^lin, whose symmetric matrix λμᵀ + μλᵀ has rank ≤ 2. Compare
degree-2 parts in o = Σ_k γ_{o,k} z_k + (affine): 2ρ ≤ 2·#{k : γ_{o,k} ≠ 0}.

Correctness only on the grid: o − Σ γ z − (affine) has total degree ≤ 2. If it is nonzero, it
vanishes on at most a 2/64 fraction of [−32, 31]^N (Schwartz–Zippel). So correctness on more than a
1/32 fraction forces an identity. Sum over the |S|·t² outputs. ∎

**The bound tracks every layout break** (**checked numerically**: `check_attacks.py`, 200 random
chunks per layout, r = 256):

| Layout | Best attack in Table 1 | ρ/r (Theorem 2 bound, A = B = 0) | New: forest attack, A = 0 (§5.1) |
|---|---|---|---|
| RandomSparse, s = r | 0.865× | 0.826 (min 197/256) | **0.836×** |
| RandomSparse, s = r/4 | 0.25× | 0.246 | 0.246× |
| PermCycle, s = r | 0.996× | 0.996 | 0.996× |
| **PermPath, s = r+1 (final)** | 1.004× | **1.000 (every seed)** | **1.000×** |

Attack D, the sparse *outer* factor, is depth 4 and lies outside the model. Design rule 4 still rests on that measured attack, not on Theorem 2. Within the model, it shows *why* the inner layout is right. Rank of the chunk noise is the only
quantity a depth-3 attacker can exploit, and PermPath maximizes it. The same table also reveals a
stronger attack on the old layout than Table 1 found (§5.1).

### 3.2 Non-scalar (Ostrowski) model: one slice is generic matrix multiplication

**Model.** Straight-line programs over Q on the noise variables. Additions and multiplications by
constants are free, and constants may depend on the discrete data above. Cost is the number of
non-scalar multiplications, L. This is the classical model in which Strassen-type algorithms live.

**Theorem 3.** For every A and B, every seed and every slice, L(P_ijℓ) = L(⟨t,r,t⟩), the non-scalar
complexity of multiplying a generic t×r matrix by a generic r×t one. Likewise, all n² entries of one
chunk ℓ have complexity L(⟨n,r,n⟩). **proved**

*Proof.* Lemma 2 gives an invertible linear change of variables (U, W) → (X, z, Y, z′), and
invertible linear maps are free in this model. In the new variables,
P = XY + A·Y + X·B + A·B; the last three terms are affine and need no non-scalar multiplications.
So programs for P and for XY convert into each other at equal L, and XY in fresh indeterminates is
exactly ⟨t,r,t⟩. For a chunk, apply Lemma 2 row by row to E_L (n×s) with the chunk's D_ℓ, and
likewise to F_R. ∎

*Reading.* In this model, any shortcut for one slice or one chunk *is* a generic fast
matrix-multiplication algorithm, which honest miners can use equally. This makes the clause "except
through generic fast-multiplication speedups" precise for one slice and one chunk. Constants are
free, so the conclusion holds for any choice of A and B and any precomputation that does not use the
beacon. The model is too coarse to see constant factors, which is why §3.1 exists.

### 3.3 Several chunks: correlated instances, where direct sum fails in the bilinear model

Different chunks of one seed share E_L and F_R; only the permutations differ. For the pure miner
(A = B = 0), all m chunks together form the bilinear map (E_L, F_R) ↦ (E_L G_ℓ F_R) for ℓ ≤ m, with
G_ℓ = D_ℓD′_ℓ. Its tensor is ⟨n,1,n⟩ ⊠ 𝒢, where 𝒢 ∈ Q^{s×s×m} has slices G_ℓ (**proved**: entry
(x, y, ℓ) is e_xᵀ G_ℓ f_y). So its bilinear rank is at most n²·R(𝒢), against n²·m·r for chunk-by-chunk
work.

**Proposition 4: R(𝒢) is about half of m·r.** The parameter-count estimate of the generic rank is
⌈s²m/(2s+m−2)⌉, which is 2002 against m·r = 4096 at the design point (**cost-model estimate**).
Alternating least squares finds real approximate decompositions of 𝒢 well below the trivial rank
(**checked numerically**, `als_rank.py`):

| (s, m) | trivial m·r | estimate | rank R reached (relative residual) |
|---|---|---|---|
| (9, 4) | 32 | 17 | R = 16: 1.4·10⁻⁸; R = 15: 6·10⁻³ |
| (17, 4) | 64 | 33 | R = 36: 4.2·10⁻⁸; R = 33: 1.1·10⁻⁴ |

These are approximate decompositions, which shows the border rank is about half; exact rank over Q
was not established. So in the pure bilinear model, the multi-chunk problem is *not* a direct sum of
m independent chunk problems. That would be a roughly 2× "break" if linear operations were free.
Strassen's direct-sum conjecture is false for tensors in general (Shitov, arXiv:1712.08660), so no
general theorem could rule this out.

**Proposition 5: the saving is paid back in recombination.** Any algorithm that uses a CP
decomposition 𝒢 = Σ_k a_k ⊗ b_k ⊗ c_k computes z_k(x, y) = (E_L a_k)[x]·(b_kᵀF_R)[y] and outputs
P_ℓ[x, y] = Σ_k c_k[ℓ]·z_k(x, y). Such an algorithm pays at least Σ_k |supp c_k| ≥ m·r accumulations
per (x, y), which is honest cost. **proved**

*Proof.* G_ℓ = Σ_{k: c_k[ℓ] ≠ 0} c_k[ℓ]·a_k b_kᵀ has rank r, so at least r terms have c_k[ℓ] ≠ 0.
Sum over ℓ. ∎

*What is open.* Recombination through a fast linear circuit, meaning shared partial sums over the c_k,
is outside Proposition 5 and Theorem 2. A break along this route needs R(𝒢) plus the linear
complexity of applying the m×R matrix (c_k[ℓ]) to come in under 2mr operations per (x, y). Any such
circuit must read all R products, so this needs R(𝒢) < m·r with a nearly free recombination; we found
no structure that allows it.

### 3.4 Batching across beacons and seeds

Different seeds have independent noise variables. Theorem 2 bounds each output separately, so batching
seeds does not help in model ΣΠΣ (**proved**). In the non-scalar model, K seeds with fixed A and B form
a direct sum of K copies of the problem in Theorem 3. Whether that sum is additive is the open
direct-sum question for ⟨t,r,t⟩. Table 1's attack C (reusing work from an old seed costs 2×) is
consistent with additivity.

## 4. Reduction from matrix multiplication (F_p idealization)

**Model F_p-slices.** The same layout, with noise entries uniform on F_p, arithmetic mod p, and A, B
arbitrary in F_p. The attacker gets the noise factors as input (an ideal seed expansion).

**Theorem 6.**

- (a) For every A, B and every seed, a slice's input pair (A_iℓ + X, B_ℓj + Y) is uniform on
  F_p^{t×r} × F_p^{r×t}. The same holds for a whole chunk on F_p^{n×r} × F_p^{r×n}.
- (b) Suppose an algorithm, for some fixed A and B, computes a fresh slice (resp. chunk) correctly
  with probability ≥ 7/8 in time T. Then there is an algorithm that computes MN for *worst-case*
  M ∈ F_p^{t×r} and N ∈ F_p^{r×t} (resp. n×r and r×n) in time 4T + O(tr + t²) (resp. O(nr + n²)), with
  probability ≥ 1/2.

**proved**

*Proof.*

(a) X = UD with U uniform. D is onto F_p^r over any field (it has an r×r minor of determinant 1,
Lemma 2), so X is uniform. Adding the constant A preserves uniformity, and X and Y are independent.

(b) Given uniform (M′, N′), build noise with A + UD = M′: solve UD = M′ − A, which is possible since
D is onto, and choose the free coordinate at random so that U is uniform. Do the same for W. Run the
algorithm; this gives M′N′ with probability ≥ 7/8. For worst-case M and N, draw uniform R and S and
use

MN = (M+R)(N+S) − (M+R)S − R(N+S) + RS.

In each of the four products, both factors are uniform and independent of each other. A union bound
gives all four correct with probability ≥ 1/2. ∎

*Reading.* In the F_p world, any attack on one slice or one chunk, under any A and B, is a
random-matrix-multiplication algorithm. The standard random self-reduction above turns it into a
worst-case one, losing a factor of 4. Stronger reductions over finite fields start from algorithms
that succeed on only a small fraction of inputs, or on a 1/p + ε fraction of entries. See Asadi,
Golovnev, Gur and Shinkar (arXiv:2202.08996) and Hirahara and Shimizu (ICALP 2025). We did not check
their overheads for this setting.

The reduction is honest about its limits:

1. The factor of 4 means it excludes only *large* breaks (more than 4×). Classical-versus-Strassen
   savings at t = 64 are smaller than that, so the reduction cannot rule out 1.0×-level attacks.
2. The real system works over Z with bounded, non-uniform noise (differences of uniform values on
   [−32, 31]). Lemma 2 is exact over Z, but uniformity is not, so A + X is not uniform over Z.
3. It covers one chunk. Several chunks of one seed are *correlated* instances (§3.3). That is exactly
   cuPOW's "direct-product problem of correlated instances" (Komargodski–Weinstein,
   arXiv:2504.09971, §1.1 and §2), which they also leave as a conjecture (Assumption 6.4, §6.5).

## 5. Attacks beyond Table 1

Costs are in MACs relative to honest t²r per slice unless stated otherwise.

### 5.0 Blind tickets: the verifier pays for the lottery (protocol, not hardness)

> **Status:** fixed in commits 40c94ef and c3818ea. Tickets now carry φ, and nodes run `check_ticket`, which checks the hash before recomputing, before keeping or relaying a ticket (R1). This comes from the team lead and was not re-verified here. The analysis below describes the code before the fix.

**proved** (by reading the code). In `crates/pulsar-node`:

- `Node::add_tx` puts any `Tx::Ticket` into the mempool and relays it without verifying it.
- `Ledger::ticket` verifies the ticket while applying the block. A failure becomes a
  `LedgerEvent::TicketRejected`; the block stays valid and the submitter pays nothing.

A ticket that opens committed blocks with correct Merkle paths wins with probability exactly p,
whether or not its sender computed the slice. Validity depends only on (σ, i, j, ℓ). So a miner can
commit once to A = B = 0 and submit unchecked tickets at **0 multiply-adds** each. Every validator
then spends ~200 µs per ticket computing the slice for it.

- At devnet parameters (`initial_target = u64::MAX/400`, so p = 1/400; `max_txs_per_block = 400`),
  a block full of blind tickets yields about one accepted ticket at zero mining cost. A leader can
  fill its own blocks this way.
- In general the spammer's share of tickets is about C/(C + S_h). Here C is the number of block slots
  per orbit it can fill (≤ 150 × 400 = 60,000 at devnet settings) and S_h is the number of honest
  slices per orbit.
- At design scale S_h is around 10¹⁰ or more, so the gravity gained is negligible. The cost moves to
  validators instead: about 60,000 × 200 µs ≈ 12 core-seconds per 30 s orbit, plus 13 MB of tickets
  per full block (**cost-model estimate**).

The fix (R1) is cheap. Put φ in the ticket (8 bytes), check the hash before recomputing, verify before
relaying, and drop peers or reject blocks that carry invalid tickets. After the fix, a blind ticket
that passes the hash check costs the sender 1/p hash calls and is valid with probability 2⁻⁶⁴
(Theorem 1).

### 5.1 Forest attack (old layouts; the final layout holds)

**checked numerically** (`check_attacks.py`). With A = 0, a chunk's noise is A′ = U·D, and D is the
incidence matrix of a graph on s nodes with r edges. Over Z, D = K·M exactly, where:

- K holds the edges of a spanning forest (ρ = touched nodes − components columns);
- M writes each edge as a ±1 path in the forest (incidence matrices are totally unimodular).

So P = (UK)(M B′) costs t²ρ per slice. M B′ is shared by every row block, so it amortizes to
O(ρ r t / (n/t)).

- RandomSparse, s = r: ρ/r = **0.836**, against Table 1's touched-rows attack at 0.865.
- Exactness was checked on one chunk (`forest attack exact: True`, inner width 215 of 256).
- PermPath is already a path, a tree on all s nodes, so ρ = r: **1.000×**.
- With both A and B zero the Theorem 2 bound for RandomSparse is 0.826. Reaching it needs a factor of
  DD′ rather than of D, which was not built.

### 5.2 Precision asymmetry: pure miners multiply narrower numbers

**cost-model estimate**, using ranges **checked numerically** in `check_structure.py` §3–4.

- Honest A′ = A + E lies in [−127, 126]: 8 bits.
- With A = B = 0, X = UD and Y = D′W lie in [−63, 63]: 7 bits.
- Alternatively, P = U·(DB′) with U in [−32, 31] (6 bits) and DB′ in [−126, 126] (8 bits).

If multiplier cost scales with the product of operand widths, as with bit-serial or bit-plane
arithmetic and roughly with ASIC multiplier area, a pure miner pays 49/64 = **0.77×** or
48·257/(64·256) = **0.75×**.

On int8 tensor cores, which charge the same for a 7-bit operand as for an 8-bit one, it pays 1.0×.
FP8 does not help: E4M3 cannot represent every integer in [−32, 31] exactly. Splitting into int4
pieces needs two nibbles per operand either way.

The gap cannot be closed by changing the noise. Since width(A + E) ≥ width(E), a pure miner with
A = 0 always saves about one bit. Conjecture 1 should therefore name its unit (R5).

### 5.3 Zero-skipping

**checked numerically** (`check_structure.py` §4): Pr[E = 0] = 0.01558 ≈ 1/64, and
Pr[A + E = 0] = 0.00782 ≈ 1/128 for uniform A.

A sparse kernel skips products with a zero operand. That saves 1 − (63/64)² ≈ 3.1% for a pure miner
and about 1.6% for an honest miner with uniform data. Real useful data (for example ReLU activations)
may well be sparser, so the asymmetry can go either way. The sparsity is unstructured, so dense
tensor cores cannot exploit it. Net effect: ≤ 1.6 percentage points in MAC count, 0 in practice
(**cost-model estimate**).

### 5.4 Precomputing the useful product, or anything without the beacon

AB can be precomputed and reused across beacons. The remainder A·Y + X·B′ is a product of inner
dimension 2s: [A D′ | U]·[W ; D B′]. That costs 2t²s ≈ **2.0×**. Theorem 2 already bounds every
algorithm in its model at 1.0× whatever was precomputed, and Theorem 3 makes such precomputation free
and still useless. Low-rank A (rank ρ_A) changes nothing: the U·DB′ term alone costs t²s
(**cost-model estimate**, consistent with Table 1 attack C).

### 5.5 Reuse across rows, chunks, edges and outer products

- *Rows.* Every row block uses the same path D_ℓ. By Lemma 2 this is exactly honest GEMM structure,
  with nothing more to share (**proved**).
- *Edges shared between chunks.* A column of X in chunk ℓ equals ± a column in chunk ℓ′ when the two
  paths share an edge; two random paths share about r²/C(s, 2) ≈ 2 edges. A product can be reused
  only if the X column *and* the Y row both coincide at the same index. Expected coincident pairs per
  seed: about (r·m)²/2 · C(s, 2)⁻² ≈ 0.008 (**cost-model estimate**).
- *Expanding into outer products.* Writing each P_ℓ through the s² outer products u_q w_q′ᵀ uses
  nnz(L) = 3r + 1 terms per chunk. That is 3× worse.
- *Tensor decomposition across chunks.* See §3.3: about half the rank, but at least the honest cost
  once recombination is charged.

### 5.6 The fold is a multiset hash: transpose symmetry

The fold does not depend on the order of entries, so it cannot tell P from Pᵀ. If E and F were
derived from the same stream, so that E_L = F_Rᵀ and D_ℓ = D′_ℓᵀ, a miner choosing A = Bᵀ would get
P_jiℓ = P_ijℓᵀ. That is two tickets for the price of one, a 0.5× break.

The current code is safe: E_L, F_R, E_R and F_L use separate XOF labels (`EL`, `FR`, `PE`, `PF` in
`noise.rs`) (**proved** by inspection). Keep this as a tested invariant, or bind each entry's position
into the fold (R2), which removes all such symmetries.

### 5.7 A degree-2 fold would break: the Gram attack

**proved** identity, **checked numerically** (`check_attacks.py` §2: exact). The problem is the
square fold, not fmix32. A simplification of the fold to Σ P_xy² (or any polynomial of degree ≤ 2 in
the entries) would be badly broken:

Σ_xy P_xy² = ⟨A′ᵀA′, B′B′ᵀ⟩.

- The r×r Gram matrices are shared across all n/t partner blocks.
- Per slice, the inner product of symmetric Gram matrices costs r(r+1)/2 MACs.
- Amortized Gram construction adds 2·t·r(r+1)/2/(n/t).
- Total ≈ 98.7k MACs, about **0.094×** at n = 4096.

Degree d costs about C(r+d−1, d) per slice. At d = 3 that is ≈ 2.7×, so the attack is safe there.

Design rule: the per-entry function must not be a low-degree polynomial over Z. fmix32's
xor-shifts are not polynomial over Z or Z/2³², and §2(b) is consistent with that.

### 5.8 Lattice, modular and bit-sliced evaluation

Computing P mod q for small moduli q and recombining by the Chinese remainder theorem needs a full
t×r×t product per modulus. Recovering the ≥ 24-bit entries needs ≥ 24 bits of moduli. In the
bit-operation model this costs at least as much as §5.2; with int8 MACs it costs more.

The fold needs every bit of every entry (§2(b)). So a cheap GF(2) or Four-Russians computation of the
low bits gives nothing usable.

Four-Russians on the 6-bit U: grouping k columns builds tables of 64^k rows. At n = 4096 = 64², k = 2
spends as much building the tables as it saves (**cost-model estimate**).

### 5.9 Early abort and partial evaluation

The ticket hash needs all 64 bits of φ, and φ needs every entry, so no stage can abort early. Skipping
entries is the guessing case in §2, remark 3: a factor of about 2^{14.7} per skipped entry for a gain
of 1/4096 (**cost-model estimate**).

## 6. What remains conjectural, stated precisely

Conjecture 1 splits into three independent parts. Together with Theorem 1 they imply it.

**Conjecture F (fold unpredictability).** Let P be a fresh slice: its seed has not been seen before the
algorithm starts, and A and B are arbitrary. No algorithm outputs
φ(P) = (Σ fmix32(P_xy ⊕ k_a), Σ fmix32(P_xy ⊕ k_b)) mod 2³² with probability greater than
2^{−b} · C_P/C at cost C < C_P. Here C_P is the cost of computing all entries of P, and b ≤ 9 is the
guessing slack from §2. Evidence: §2(a) and §2(b), and §5.7, which shows exactly how polynomial
folds fail. The conjecture is about the specific function fmix32; no reduction exists.

**Conjecture CDP (correlated direct product).** For the PermPath layout over Z, computing all entries
of any k slices of one seed, for any A and B and with any precomputation that does not use the beacon,
costs at least (1−o(1))·k·T_MM(t,r,t). Here T_MM(t,r,t) is the cost of the best *generic* algorithm
for t×r by r×t integer matrix multiplication, in the same cost model and on the same hardware, with
entries of the same width (see §5.2 for why width must be pinned).

- Proven parts: Theorem 2 (model ΣΠΣ, any k, factor exactly 1); Theorem 3 (k = 1 slice or 1 chunk,
  non-scalar model); Proposition 5 (tensor-decomposition route).
- Open: depth ≥ 4 algorithms that share partial sums across the m correlated chunks of one seed. The
  bilinear-rank slack exists (Proposition 4, about 2×), but recombination seems to cost all of it back.

**Conjecture Z (integers versus F_p).** Moving from uniform F_p noise to bounded integer noise, built
as differences of uniform values on [−32, 31], does not make slices easier. Theorem 6 is exact over
F_p. Over Z only the change of variables (Lemma 2) is exact.

## 7. Recommendations

**R1. Add the fold to the ticket and pre-check it (urgent, about 0 cost).** Add φ (8 bytes) to
`Ticket`. Verify by checking BLAKE3(σ‖i‖j‖ℓ‖φ) < T first (one compression), then recomputing the slice
and requiring φ to match. In addition:

- verify tickets before mempool admission and relay;
- treat a block that contains an invalid ticket as invalid, or charge a fee for rejected tickets.

This closes §5.0 and makes Theorem 1 apply.

**R2. Bind the fold to the seed and to position (+1–2 integer operations per entry).** Use
g(x, y, v) = fmix32(v ⊕ k_σ ⊕ c·(x·t + y)), with per-seed lane keys k_σ derived from σ. This removes
the multiset symmetries of §5.6. It also means no structure of a single fixed function can be studied
before the beacon. The GPU sum stays order-independent, since each thread knows its own (x, y).

**R3. Vetted-primitive option, with its stated cost.** The most direct vetted fold is BLAKE3 over the
serialized slice (t²·4 B = 16 KiB, about 271 compressions). That is roughly 35 integer operations per
entry, against about 20 for the two-lane fmix32 fold (**cost-model estimate**, counting about 560
operations per compression). Scaling the measured 5–9% fold-and-hash overhead on the M3 gives about
9–16% there. It is about 1.75× the fold cost on hardware where the fold dominates (R4). No vetted
32-bit per-entry PRF exists at fmix32's price. Our recommendation is to keep the per-entry fold, apply
R2, and record Conjecture F as an explicit assumption next to A3. Switch to BLAKE3 over the slice only
if R4 shows the fold to be a small share on the target hardware.

**R4. Size r for the target hardware (cost-model estimate; measure it).** The fold costs Θ(1) ALU
operations per entry, while each entry costs r tensor MACs. NVIDIA lists the H100 SXM at 3,958 INT8
tensor TOPS (with sparsity, so about 990 T MAC/s dense) and 67 FP32 TFLOPS (about 33.5 T lane-ops/s).
Integer throughput is at most that. With 14–20 operations per entry for the two lanes, one slice
costs:

- fold: ≥ 4096 × (14–20) / 33.5·10¹² ≈ 1.7–2.4 ns;
- MACs: 4096 × 256 / 990·10¹² ≈ 1.06 ns.

So at r = 256 the fold would take **about 1.6–2.3× as long as the multiply**. Mining on such hardware
would be mostly fmix32, and the usefulness gap would widen accordingly. The M3's 5–9% does not carry
over, because the M3 has no int8 tensor cores. Fold time per MAC falls as 1/r. Either measure on
tensor-core GPUs and raise r (r = 1024 or 2048 means 4–8× the verify time and a 128–256 KiB ticket),
or find a cheaper per-entry nonlinearity. Do *not* fold a subset of entries: the slice cost would
collapse to (#folded)·r.

**R5. Restate Conjecture 1 with units.** Suggested wording: "…below (1−o(1))·t²r int8×int8→int32
multiply-adds per slice, on hardware whose MAC cost does not depend on operand width, except through
generic fast multiplication." Then cite Theorems 2 and 3 as evidence, §5.2 as the reason for pinning
the unit, and Conjectures F, CDP and Z as what remains. In Table 1, the PermPath zero-input row is
1.000× (summation by parts, §1), not 1.004×.

**R6. Turn the layout invariants into tests.**

- rank(D_ℓD′_ℓ) = r for every chunk. This is exact for PermPath (Lemma 1), so a structural test
  suffices: the path must visit all r+1 nodes.
- E and F use independent labels (§5.6).
- s ≥ r+1.

**R7. Update Table 1 with the forest attack (§5.1).** The Pearl-like RandomSparse layout comes out at
0.836×, not 0.865×. This strengthens the case for design rule 3.

## 8. Reproducibility and references

Scratch scripts, not in the repo; each is short and dependency-free apart from numpy:

- `/private/tmp/claude-501/-Users-nikshepsvn/f16ef1d4-d1d3-48c5-86f9-77d036581412/scratchpad/hardness/check_structure.py`
  covers Lemma 1, Lemma 2, the ranges, zero density, lane disjointness and fmix32 bit dependence.
- `/private/tmp/claude-501/-Users-nikshepsvn/f16ef1d4-d1d3-48c5-86f9-77d036581412/scratchpad/hardness/check_attacks.py`
  covers the forest attack, the ranks per layout and the Gram identity.
- `/private/tmp/claude-501/-Users-nikshepsvn/f16ef1d4-d1d3-48c5-86f9-77d036581412/scratchpad/hardness/als_rank.py`
  covers Proposition 4 and §9.2. Arguments are `s m ranks [r]`, for example `17 4 28,32,36 8`.

Run them with `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 nice -n 19 python3 <script>`; the
outputs quoted above come from such runs. Nothing touched the GPU, cargo or `target/`.

Prior work. These are links we opened; the notes say what we took from each.

- I. Komargodski, O. Weinstein, *Proofs of Useful Work from Arbitrary Matrix Multiplication*,
  [arXiv:2504.09971](https://arxiv.org/abs/2504.09971) (HTML v4). Definition 5.1 (hardness with
  preprocessing), Definition 6.2 (transcript unpredictability), Assumptions 6.3 and 6.4, and the
  "direct-product problem of correlated instances". Hardness is conjectured, not proved.
- Y. Bar-On, I. Komargodski, O. Weinstein, *Proof of Work With External Utilities*,
  [arXiv:2505.21685](https://arxiv.org/abs/2505.21685). A game-theoretic model of miners with external
  rewards. Its abstract states no hardness assumption.
- M. Ball, A. Rosen, M. Sabin, P. N. Vasudevan, *Proofs of Useful Work*,
  [ePrint 2017/203](https://eprint.iacr.org/2017/203). Proofs of work from evaluating low-degree
  polynomials (OV, 3SUM, APSP). Its definition was later found to be met by a naive construction.
- Same authors, *Proofs of Work from Worst-Case Assumptions*,
  [ePrint 2018/559](https://eprint.iacr.org/2018/559), CRYPTO 2018. Non-amortizability via an
  average-case direct-sum theorem for those polynomials. This is the model for what a CDP proof would
  need to look like.
- Y. Shitov, *A counterexample to Strassen's direct sum conjecture*,
  [arXiv:1712.08660](https://arxiv.org/abs/1712.08660). Tensor rank is not additive.
- V. R. Asadi, A. Golovnev, T. Gur, I. Shinkar, *Worst-Case to Average-Case Reductions via Additive
  Combinatorics*, [arXiv:2202.08996](https://arxiv.org/abs/2202.08996).
- S. Hirahara, N. Shimizu, *An Optimal Error-Correcting Reduction for Matrix Multiplication*,
  [ICALP 2025](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ICALP.2025.97).
- NVIDIA H100 specifications, [nvidia.com/en-us/data-center/h100](https://www.nvidia.com/en-us/data-center/h100/).
  Used for R4.

"cuPOW" here means the protocol of arXiv:2504.09971 (whitepaper reference [1]); we did not search for
other writeups. The random self-reduction in Theorem 6 is the standard one, and its proof is given in
full above.

## 9. New techniques and redesigns (second pass)

This pass goes past the literature. It does three things: it reframes the threat model, it proposes
redesigns that make the proofs above go through end to end, and it records the attacks we tried that
failed. Labels as before.

### 9.1 One map, two distributions: every pure-miner advantage is distributional

**Theorem 7 (universality).** By Lemma 2, there are unique integer matrices Ã and B̃ with
ÃD = A_iℓ, Ã·e_π(r) = 0, D′B̃ = B_ℓj and e_π′(r)ᵀB̃ = 0. They are suffix sums, costing O(tr)
additions. With them, P = (A + X)(B + Y) = (Ã + U)·Π L Π′ᵀ·(B̃ + W). So every miner, honest or pure,
evaluates the same bilinear map. In X-coordinates that map is generic ⟨t,r,t⟩ multiplication. The
miners differ only in the input distribution: honest inputs are (A + X, B + Y), pure inputs are
(X, Y). **proved**

**Corollary.** An algorithm that is correct on every input in a box, as every GEMM kernel is, costs a
pure miner exactly what it costs an honest one. So a pure-miner advantage needs an algorithm that is
cheaper *on the noise-only distribution*. We know three features of that distribution an algorithm
could exploit:

- (i) operands one bit narrower (§5.2);
- (ii) different value and zero frequencies (§5.3);
- (iii) correlation across chunks of one seed, all of which come from the same U and W (§3.3).

Honest inputs share (iii) only when the useful data A has low entropy. **proved** for the corollary;
the list is our classification, not a theorem.

This reframing makes Conjecture CDP a statement about *average-case matrix multiplication*: "noise-only
inputs, correlated across 16 chunks as in Lemma 1, are not an easy distribution for exact integer
matrix multiplication." That is a cleaner object to attack, and to cite, than Conjecture 1.

### 9.2 Cheap correction forces correlation, and wider noise trades it away

**Proposition 8 (the tension).** Write the noise as E = E_L E_R with E_L of shape n×s. Then the
useful correction costs about 2n²s, and the pure miner's work over all chunks is the Tucker form
(E_L, F_R) ↦ (E_L G_ℓ F_R) with an s×s×m core 𝒢. The same s sets both. **proved** (structure)

Making chunks independent would need a separate E_L per chunk. That would make the correction a full
GEMM: overhead about 2s/r, roughly 200% (**cost-model estimate**). So correlated chunks are the price
of a cheap usefulness correction, not a quirk of PermPath.

**How much slack the correlation leaves, and how to remove it.** In the free-recombination bilinear
model the slack is m·r/R(𝒢). The parameter count R ≈ s²m/(2s+m−2) gives a slack ≥ 1 exactly when
s < r + √(r² + r(m−2)), that is, when s is below about 2r + m/2.

- At s = r+1 the slack is about 2 (§3.3).
- At s ≈ 2r + 8 = 520 for the design point, it is about 1.

(**cost-model estimate**, from the parameter count.)

Small check (**checked numerically**, `als_rank.py` with r = 8, m = 4; 6 restarts, 12,000 iterations):

- s = r+1 = 9: R = 16 reaches residual 1.4·10⁻⁸, half the trivial 32.
- s = 2r+1 = 17: nothing at R ≤ 32 gets below 2·10⁻⁴, and only R = 36 converges (5·10⁻⁸).

ALS also fails to recover the trivial exact rank-32 decomposition, so this is consistent with no
slack but does not prove it.

**Redesign option W (wide noise): s ≈ 2r + m/2.** It closes the bilinear-model slack in expectation.
Usefulness overhead 2s/n rises from 12.5% to about 25% at n = 4096, and from 3.1% to 6.3% at n = 16384.
Verification barely changes: the slice still costs t²r, and the verifier regenerates 2t noise
vectors of length s instead of r+1. PermPath over r+1 of the s nodes keeps every chunk at rank r, so
Theorem 2 stays exact. We do *not*
recommend it today. Proposition 5 shows the slack cannot be used without a fast recombination
circuit, and we found none. It is the right move only if such a circuit appears.

### 9.3 A fold that makes the random-oracle argument clean (redesign F*)

The obstacle in §2 was that the real fold applies one fixed public 32-bit function to a small range,
so it can be tabulated and the random-oracle idealization says little. The fix is to key the fold to
the slice and to the entry's position:

- k_slice = BLAKE3(σ‖i‖j‖ℓ), one compression per slice, about 0.2% of the fold's cost;
- φ = Σ_{x,y} h(k_slice, x·t + y, P_xy) mod 2⁶⁴, for example with
  h = fmix64(P_xy ⊕ k_slice ⊕ (x·t + y)·c) as a single 64-bit lane;
- the ticket carries φ (R1).

The cost is one 64-bit lane instead of two 32-bit lanes, plus about 2 operations per entry
(**cost-model estimate**). The sum stays order-independent for the GPU, since each thread knows its
own (x, y).

**Theorem 1′.** Model h and H as random oracles and use φ-tickets. A submitted ticket is valid with
probability at most 2⁻⁶⁴ + p·[the adversary queried h at (k_slice, x·t+y, P_xy) for *every* entry].
**proved**

*Proof.* An unqueried term is uniform on Z/2⁶⁴ and independent of everything else, so φ is uniform
given the adversary's view. ∎

Tabulating h no longer helps. It is fresh for every slice, and covering the entry range costs about
2²³ queries per slice, against honest's 2¹². So in this model the attacker must produce every entry
of a winning slice as an explicit integer. That is the "knowledge of the whole slice" property that
cuPOW's transcript-hashing aims for, obtained here at per-entry granularity without a transcript.
The residual assumption is the usual one: fmix64 with a key and position stands in for a random
oracle, just as A3 does for BLAKE3.

### 9.4 An end-to-end theorem in an idealized world

**Theorem 9.** Assume:

- (a) F* and φ-tickets, with h and H random oracles;
- (b) noise entries uniform over a set of size q ≥ 2⁴⁰ (the large-field idealization; real noise has
  q = 64);
- (c) the attacker produces every integer it feeds to h with a ΣΠΣ program (§3.1).

Then its expected cost is at least t²·r accumulations per winning ticket, up to an additive
probability of K·(2/q + 2⁻⁶⁴) per attempt, where K is the number of candidate values it tries.
**proved**

*Proof.* By Theorem 1′, a win needs the exact value of all t² entries. If the program for some entry
is deficient (fan-in < r), Theorem 2 says its output differs from P_xy as a polynomial of degree ≤ 2.
Schwartz–Zippel then gives equality with probability ≤ 2/q. So, except with that probability per
candidate, each winning slice used non-deficient programs for all t² entries. These cost ≥ t²r
accumulation edges, and edges are not shared between distinct outputs. ∎

**The gap with q = 64.** Schwartz–Zippel gives only 2/64 per entry, and the t² entries are not
independent, because programs may mix variables. So the theorem does not yet transfer to the real
noise. One partial result:

**Lemma 10.** Two deficient outputs in disjoint blocks (x ≠ x′, y ≠ y′) cannot have the same error
polynomial. **proved**

*Proof.* Let M_xy be the symmetric matrix of P_xy's quadratic part (rank 2r, supported on the
(u_x, w_y) block), and suppose both errors equal e, whose quadratic part has symmetric matrix F.
Deficiency (fan-in < r) means rank(M_xy + F) < 2r and rank(M_x′y′ + F) < 2r. Their difference,
M_xy − M_x′y′, is supported on two disjoint blocks and has rank 4r. That is a contradiction. ∎

So the attacker cannot make a single "lucky" event cover all t² entries. We conjecture
(**conjecture**) that the joint success probability of any deficient program is 2^{−Ω(t)}. The natural
attack, dropping one inner index c₀ for every entry, succeeds only when X[:,c₀] = 0 or Y[c₀,:] = 0,
which has probability about 2·64^{−t} ≈ 2^{−383}.

### 9.5 Attacks tried in this pass, all failed

| Idea | Why it fails | Cost vs honest | Label |
|---|---|---|---|
| Four-Russians on the 6-bit E_L, whose table could be shared by all chunks | the table must be indexed through Z_ℓ = G_ℓF_R, which depends on the chunk, so nothing is shared; at n = 4096, k = 2 groups break even | ≥ 1.0× | cost-model estimate |
| Precomputed 64×64 product table with lookups along the tridiagonal L | 3r+1 lookups and adds per entry against r MACs | ≈ 3× | cost-model estimate |
| Grinding for chunk pairs with equal noise (equal G_ℓ, or reversed paths, since JLJ = L), giving duplicate slices and free tickets | needs (π_ℓ′, π′_ℓ′) ∈ {(π_ℓ, π′_ℓ), (π_ℓ∘rev, π′_ℓ∘rev)}, probability about 2/(s!)² | — | proved |
| Grinding seeds for repeated E_L rows across row blocks (row reuse) | probability 64^{−257} per pair | — | proved |
| Bilinear tensor-rank attack across chunks (§3.3) | about half the rank, but recombination costs ≥ m·r per entry (Proposition 5) | ≥ 1.0× | proved |
| Pure miner computing U·[Z_1 … Z_m] as one wide GEMM | equals the s/r route; a more favourable shape does not change the multiply-add count | 1.004× | proved |
| Tickets on the de-noised product, to close the usefulness gap | A = B = 0 makes AB = 0, so there is no hardness; per-slice correction costs 2×. The gap 2s/n appears inherent to noise-then-correct designs | — | cost-model estimate |

### 9.6 What this pass changes in the recommendations

- **R2 becomes F*** (§9.3): key the fold to the slice, bind position, use one 64-bit lane, carry φ.
  This is what makes Theorems 1′ and 9 apply. Cost: about one BLAKE3 compression per slice plus about
  2 operations per entry, likely *cheaper* than two 32-bit lanes.
- **Option W** (§9.2): keep it in reserve, with its cost stated.
- **Restate Conjecture CDP** in the form of §9.1, as average-case matrix multiplication over the
  noise-only distribution. Pair it with Lemma 10 and the q = 64 gap as the precise open problems.
