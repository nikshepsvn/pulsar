# Verified routed jobs: row-claim Freivalds for int8 matrix products

Research design, 2026-10-24. Nothing here is implemented. No benchmark was run for this note,
because a measurement run held the machine, so every time or throughput figure is a
cost-model estimate unless it cites a measurement already in the repo.

**Labels.**

| Label | Meaning |
|---|---|
| **[proved]** | A short proof is given here. It assumes the whitepaper's A1–A3, with BLAKE3 as a random oracle. |
| **[checked numerically]** | A small numpy script was run. What it did and what it printed are in Appendix B. |
| **[cost-model estimate]** | Arithmetic on operation and byte counts, not a measurement. |
| **[design choice]** | A decision, with its reason. |

Facts about the current code cite `file:line` and carry no label. Facts about other work cite a
source from §10; I opened every one of them.

Sections 0–10 are the first pass. Section 11 is a second pass that adds new mechanisms and
supersedes the audit design of §6.3 and §7 Stage 3.

---

## 0. Summary

> **Second pass (§11): the encoded variant supersedes the audit tier described below.**
>
> **The main result: constant-size audits.**
> - Commit to B and C in Reed–Solomon-encoded form along the row index. These are *encoded row claims* (ERC).
> - Every result the user cannot repair then fails more than γ/(1+γ) of one family's row equations, which is more than half at rate 1/2. Every server that saves more than O(n² log² n) work does the same [proved].
> - One honest party reading q random rows of each family catches it with probability ≥ 1 − 2^-q. That breaks the Lemma 3 barrier, which holds only for plain commitments.
>
> **Cost** [cost-model estimate]:
> - At n = 4096, gravity-weighted audit seats reach p_d ≈ 0.9995 for about 2 MiB of audit traffic per job. The plain scheme below needs about 125 MiB for p_d ≈ 0.61.
> - The price is server-side encoding: O(n² log n) field operations plus 16–128 MiB of parity to hash, depending on rate and field.
> - Single wrong entries become *repairable* by the user from parity rows ("correct, don't punish"). Checking users still slash them.
>
> **New ways to tie verification to the chain** (§11.2–§11.6):
> - instant settlement with beacon-chosen rows, grinding bounded by (1−s)/(1−2s)·2^-q [proved];
> - every job's GEMM as a mining run, so cheating saves only 3–28% of a GEMM [cost-model estimate from M0 measurements];
> - audit duty paid in routing eligibility, using the existing bench machinery;
> - "fast pay, slow slash" against gravity;
> - light clients auditing jobs.
>
> **What failed.** §11.7 lists eight ideas that failed or were rejected, with the reason for each.

**The gap today.**
- A routed server is paid on the strength of one job-bound slice ticket (`ledger.rs:547-574`).
- The server never computes the product: `output_root` is `H(job, seed)` (`node.rs:966-967`).
- The result is therefore not checked at all.

**The protocol** (row-claim Freivalds) [design choice]:
1. The server commits to C = A·B with a Merkle root over the rows of C.
2. A challenge vector r ∈ F_p^n (p = 2^61 − 1) is derived from block VRFs finalized after the commitment. It uses the same beat rule as routing.
3. The server posts z = B·r and y = A·z. That is 16n bytes: 8 KiB at n = 512, 64 KiB at n = 4096.
4. Validators check y = A·z, using the model weights they already hold.
5. During a fraud window, anyone holding a row of B or C that breaks its equation posts that one row:
   - `B_k·r ≠ z_k`, or
   - `C_i·r ≠ y_i`.
6. Checking a fraud proof costs O(n) multiply-adds and at most 4n bytes plus a Merkle path.

**Soundness.**
- If C ≠ A·B, a fraud proof exists except with probability ≤ 2^-60 per job [proved].
- A coalition that withholds its last j blocks before the challenge beat raises this to ≤ 2^(j−60) [proved].
- An honest server can never be framed, because fraud proofs are deterministic checks against its own commitments [proved].

**Catching a single wrong entry.**
- Any party that checks every row catches it with probability 1 − 2^-60. That costs 2n² multiply-adds and reading B and C [proved].
- The user already holds B (its input) and receives C, so the user is the natural full checker. The user does not need the model, because y is on chain.
- No checker that reads only q rows of a plain Merkle commitment can do better than q/n against one wrong entry at a random position [proved]. Third-party sampling therefore costs Θ(|B| + |C|) bytes in total for constant detection.
- What Freivalds buys over spot recomputation is O(n) multiply-adds per checked row instead of O(n²). At n = 4096, for 50% single-entry detection, sampling needs 2.3·10^7 multiply-adds; recomputing rows or tiles needs 4.8·10^10, about as much as the job itself [cost-model estimate].

**Economics.**
- Cheating has negative expected value whenever the slashable stake satisfies S ≥ P(1 − p_d)/p_d [proved]. Here P is the server's payment and p_d is the probability of detection.
- Detection by dark audit seats with α = 1/3 colluding is about 0.61 at the proposed devnet parameters [proved, formula; checked numerically]. That gives S* ≈ 0.64 P, so a bond of one fee suffices before any gravity slash.
- With verification, the self-dealing bonus bound of Proposition 5 loosens by exactly the honest compute cost κ [proved].

**Integration.**
- Stage 1: three new transactions (`JobCommit`, `JobOpen`, `JobFraud`) and one new job phase per transaction. All deadlines count finalized blocks, like `job_timeout_blocks` today.
- Stage 2: two transactions for data availability.
- Stage 3: two transactions for paid dark audits.
- §7 lists files, functions and tests.

**Beyond matmul.**
- Integer dense layers and integer multi-layer networks extend exactly, with one-round, row-local fraud proofs and no bisection.
- Float inference does not extend. It needs TOPLOC-style tolerant checks or Verde-style reproducible operators.
- Input provenance is a separate problem and stays open (§1).

---

## 1. What is stubbed today, precisely

From the code:

- **Posting.** `Tx::JobPost` carries `model`, `fee`, `input_root` (a Merkle root over r×t blocks of B, the layout of `commit_b`, `matrix.rs:55`) and `input_seed` (`types.rs:176-186`). The fee is debited at post time (`ledger.rs:541`).
- **Routing.** At a checkpoint beat, a job posted at least two checkpoints earlier, whose routing hash holds at least `checkpoint_views/2` later block VRFs, goes to a gravity-weighted server (`ledger.rs:420-445`). The refund deadline is `vrf_count + job_timeout_blocks`, counted in finalized blocks (`ledger.rs:432, 447-462`).
- **Serving.** The server regenerates B from the seed and A from the model seed. It builds a `MinerJob`, publishes the ticket for slice (0,0,0), and sets `output_root = H("pulsar v0 job output", job, seed)` (`node.rs:950-972`). No product is computed.
- **Settlement.** `job_result` checks:
  - that the job is routed to this server;
  - the signature;
  - that the ticket's A root is the model root, its B root is the job's `input_root`, and its miner is the server;
  - that the ticket verifies.

  It then pays `(1−β)F + bonus` at once (`ledger.rs:547-574`).

The stub comment (`ledger.rs:563-564`), the "Inference replay check" row of `docs/phase2-mvp.md` and whitepaper §8 all describe the
missing check as *input provenance*: "confirm B really is model activations for the posted prompt".
That is a different gap from the one this note closes. There are two:

| Gap | Question | This note |
|---|---|---|
| G1. Result correctness | Did the server return C = A·B for the committed A and B? | Closed for int8 matmul and integer dense layers (§3–§7). |
| G2. Input provenance | Is B a real activation from a real prompt, or a random matrix? | For a single-product job any B is a legitimate input, so G2 is meaningless there. For whole-inference jobs, G2 becomes G1 over the full trace from the prompt (§8). Whether the demand itself is genuine cannot be certified from receipts (whitepaper ref [7]); verification only guarantees the work was done. |

---

## 2. Setting and notation

- **A** ∈ [−64, 63]^{n×n}: the whitelisted model's weights.
  - Today it is registered by a block root (`params.rs` `model_root`).
  - We add a rows root. Validators hold A [design choice: models are few and long-lived; at n = 4096 one matrix is 16 MiB].
- **B** ∈ [−64, 63]^{n×n}: the job input, committed by the poster at post time. The existing block root stays, for the job ticket, and a new rows root is added.
- **C** = A·B ∈ Z^{n×n}, exact, stored as i32. |C_ij| ≤ n·64·64 = 2^24 at n = 4096, so i32 is exact [proved].
- **p** = 2^61 − 1, a Mersenne prime. **F_p** is the field the checks run in.
  - r_j is the low 61 bits of an XOF word, with the value p mapped to 0. Each value of r_j therefore has probability ≤ 2^-60.
- **Rows tree**: a binary BLAKE3 Merkle tree whose leaf i is `H("pulsar v1 row leaf", row_i bytes)`, with i8 or i32 little-endian rows. It uses the existing `MerkleTree` (`merkle.rs`) and `verify_path_exact` (`merkle.rs:60`), so the index is bound and the depth is exact. The separate leaf domain keeps row leaves apart from block leaves [design choice].
- **Adversary**: the server (rational or malicious). It may collude with:
  - the poster;
  - some audit seats;
  - leaders holding less than 1/3 of gravity.
- **P** = (1−β)F + bonus, the server's payment for an accepted job. κ is the server's honest cost (GPU, hashing, bandwidth).

The design point is square n×n (n = 512 in the devnet, 4096 in the design). Rectangular shapes, such as inference
with weights d_out×d_in and activations d_in×b, are covered in §8.

---

## 3. The protocol

### 3.1 Idea

Freivalds checks A·(B·r) = C·r for a random r. The algorithm reads A, B and C in full and costs O(n²)
instead of O(n³). With r ∈ {0,1}^n a wrong C passes with probability ≤ 1/2 per trial (Freivalds
page, §10). Over F_p with r uniform, a nonzero row of C − A·B vanishes with probability ≤ 1/p:
fix every coordinate but one where the row is nonzero, and at most one value of that coordinate
zeroes the dot product.

The check splits into 3n scalar equations, each touching one row of one committed matrix:

| Equation | Statement | Rows involved |
|---|---|---|
| E_B(k) | B_k · r = z_k | row k of B |
| E_A(i) | A_i · z = y_i | row i of A |
| E_C(i) | C_i · r = y_i | row i of C |

If all 3n equations hold, then C·r = y = A·z = A·B·r, which is exactly the Freivalds check. So if the
check fails, at least one equation fails. That equation, together with the one row it touches and that row's
Merkle path, is a complete fraud proof. The chain verifies it with one dot product.

The server posts z and y after r is fixed, so the chain holds a 16n-byte sketch of the job that makes every
claim about it row-local. This is why no interactive bisection is needed, unlike
optimistic rollups or refereed delegation (§10) [proved; Lemma 1].

### 3.2 Timeline and states

Every deadline counts finalized blocks (`vrf_count`), never wall time, as `job_timeout_blocks`
does today.

```
JobPost (fee F locked)
  │ beat c ≥ posted_cp+2, ≥ need VRFs after post   (unchanged routing rule)
  ▼
Routed(v) ── job_timeout_blocks ──► Refunded            (no penalty, as today)
  │ JobCommit (c_root, ticket; bond S_b locked from v's account)
  ▼
Committed(v)
  │ beat c ≥ commit_cp+2, ≥ need VRFs after commit  (same predicate as routing)
  │ challenge seed fixed → r
  ▼
Challenged(v) ── open_timeout_blocks ──► BondForfeit → Refunded
  │ JobOpen (z, y); validators check y = A·z (else → Fraud)
  ▼
Opened(v) ── fraud_window_blocks ──► Done: pay P, return S_b
  │ JobFraud (valid RowB/RowC/RowA claim)          (Stage 2: DataChallenge extends the window)
  ▼
Fraud(v): refund F; S_b split bounty/user/burn; gravity slashed
```

### 3.3 Message formats

These are Rust types in `types.rs`. Byte counts assume the current bincode framing: an 8-byte `Vec`
length and a 4-byte enum tag [cost-model estimate].

```rust
// Changed: the poster also commits B by rows (leaf = one row of n i8).
Tx::JobPost { poster: AccountId, nonce: u64, model: u32, fee: u64,
              input_root: Hash,        // r×t block root, as today (job ticket)
              input_rows_root: Hash,   // NEW: rows root of B (audits)
              input_seed: u64, sig: SigBytes }

// Replaces Tx::JobResult. c_root is the rows root of C (leaf = n i32 LE).
Tx::JobCommit { job: Hash, server: ValidatorId, c_root: Hash, ticket: Vec<u8>, sig: SigBytes }
//   sig over job_commit_message(job, server, c_root, H(ticket))

Tx::JobOpen { job: Hash, server: ValidatorId, z: Vec<u64>, y: Vec<u64>, sig: SigBytes }
//   z = B·r mod p, y = A·z mod p; each length n, each entry < p
//   sig over job_open_message(job, server, H(z ‖ y))

Tx::JobFraud { job: Hash, challenger: AccountId, claim: FraudClaim, sig: SigBytes }
enum FraudClaim {
    RowB { k: u32, row: Vec<i8>,  path: Vec<Hash> },   // shows B_k·r ≠ z_k
    RowC { i: u32, row: Vec<i32>, path: Vec<Hash> },   // shows C_i·r ≠ y_i
    RowA { i: u32 },                                   // shows A_i·z ≠ y_i (validators hold A)
}
//   sig over job_fraud_message(job, challenger, H(claim)); the bounty goes to `challenger`
```

| Message | n = 512 | n = 4096 |
|---|---|---|
| JobCommit (dominated by the existing job ticket) | ≈ 33.3 KB | ≈ 33.7 KB |
| JobOpen | 8,338 B | 65,682 B |
| JobFraud RowC | 2,492 B | 16,924 B |
| JobFraud RowB | 956 B | 4,636 B |
| JobFraud RowA | 140 B | 140 B |

All sizes in this table are cost-model estimates.

### 3.4 Challenge derivation

At beat c, for each `Committed` job that satisfies the routing predicate on
`(commit_checkpoint, commit_vrf_count)`, the challenge seed is

    seed = H("pulsar v1 job challenge", beacon(orbit of c), vrf_chain, job_id, c_root)
    r    = challenge_vector(seed, n)        // XOF, 8 bytes per entry, & (2^61−1), p ↦ 0

[design choice] The rule is the same as routing: two checkpoints after the commit, and at least half a
checkpoint of later block VRFs. The withholding analysis of Proposition 5′ then carries over
unchanged (§4.4), and stalls delay the challenge instead of making it predictable. Including
`c_root` and `job_id` makes r job-specific even when two jobs share a beat.

### 3.5 Who checks what

| Tier | Who | Work per job | What it catches |
|---|---|---|---|
| V (validators) | Every validator | Syntax checks on JobOpen (lengths, entries < p). Then E_A by one of two modes: **eager** (devnet), y == A·z at n² MACs; or **private-key** (at scale), 2n MACs per job (below). Each fraud proof costs ≤ 2n MACs and one path. | Any E_A failure, deterministically. Any claimed fraud, deterministically. |
| U (user) | The poster, who holds B and receives C | Checks every E_B and E_C: 2n² MACs. It can first run its own private r_u to learn at once, then wait for the public r to build the proof. It needs no model. | Any error, with probability 1 − 2^-60. |
| J (dark audit) | Stage 3 seats from a BLS-VRF lottery per job | Each seat samples q rows of B and q rows of C from its own VRF output, which the server cannot know. It fetches them from the server and checks E_B and E_C on them: 2q·n MACs and q·(5n + 2·path) bytes. | A single failing row with p_d = 1 − exp(−(1−α)·λ_a·(1 − (1 − 1/n)^q)) (§4.1). |

**Private-key check of E_A** [design choice; soundness proved]:
1. Each validator v keeps a secret s_v ∈ F_p^n and precomputes w_v = s_v^T·A once per model (n² MACs).
2. Per job it checks s_v·y = w_v·z, which is 2n MACs. If y ≠ A·z, the check fails with probability ≥ 1 − 2^-60.
3. On failure, v computes A·z in full, finds an i with A_i·z ≠ y_i, and submits a RowA claim.

Block validity stays deterministic, because only the RowA proof changes state and the private
check only decides whether to look.

---

## 4. Soundness and cost

### 4.1 Statements

**Lemma 1 (row-claim soundness) [proved].** Fix the following:
- A, the model;
- B, the rows openable under `input_rows_root`, fixed at post time;
- C, the rows the server can open under `c_root`.

Under the random-oracle model, C is fixed when the commitment is made: the tree is extractable, and two openings of one index would be a BLAKE3 collision. Suppose C ≠ A·B, and that r is derived as in §3.4 from VRFs of blocks finalized after the commitment. Then, for any z and y the server posts, at least one of E_B, E_A, E_C fails, except with probability ≤ 2^-60.

*Proof.*
1. Let D = C − A·B. Each claimed entry is an i32 and |(A·B)_ij| ≤ 2^24, so |D_ij| < 2^31 + 2^24 < p. Every nonzero entry of D is therefore nonzero mod p.
2. If every equation holds, then C·r = y = A·z = A·B·r, so D·r ≡ 0.
3. D and r are independent: D is fixed before r, and r is a random-oracle output on VRFs that did not exist at commitment time, which (A1) makes unpredictable.
4. Pick a row i with D_i ≠ 0 and a column j with D_ij ≠ 0. Conditioned on every other coordinate of r, at most one value of r_j gives D_i·r ≡ 0, and each value of r_j has probability ≤ 2^-60. ∎

**Lemma 2 (no framing) [proved].** If C = A·B, z = B·r and y = A·z, every one of the 3n
equations holds, so no RowA, RowB or RowC claim can verify unless the challenger opens some row two ways,
which is a BLAKE3 collision. An honest server that also passes its own pre-commit check (§6.5)
is never slashed.

**Lemma 3 (a sampling lower bound for plain commitments) [proved].** Suppose the server corrupts one
entry of C at a position chosen uniformly at random. Then any checker that opens q rows of C, chosen
independently of that position, detects the error with probability ≤ q/n. If it opens single entries,
the bound is q/n².

*Proof.* If the bad row is not opened:
- every opened row is correct and its path verifies;
- z and y can be the honest B·r and A·B·r, so every check passes.

The checker's view then differs from an honest run only in the value of `c_root`, a hash it cannot tell apart from the honest one. ∎

Consequence: constant-probability detection of one wrong entry needs Ω(n) row reads in total, which is Ω(n²) bytes, by somebody. Only the user and full checkers get 1 − 2^-60.

**Lemma 4 (where the cheater's one failing equation can sit) [proved; checked numerically].**
- Let C' = A·B + D and z = B·r + Δ, and let y = A·z (validators enforce this).
- The failing E_B rows are supp(Δ). The failing E_C rows are supp(A·Δ − D·r).
- If both sets are empty, then D·r = 0, which Lemma 1 rules out.

The cheater can make exactly one equation fail in either matrix:
- **In C:** use Δ = 0 with a single wrong entry. Exactly one E_C row then fails (E1: 2,300 of 2,300 trials).
- **In B:** use D = A_{:,k}·d^T, which is the product computed with input row k replaced, and Δ = (d·r)·e_k. Exactly one E_B row then fails and no E_C row fails (E2(b): 1 failing E_B row, 0 failing E_C rows, while 7,980 of 9,216 entries of C were wrong).

Moving a single-entry error into z instead needs Δ = A^{-1}·D·r, which is dense: all 96 of 96 E_B rows failed in all 20 trials (E2(a)).

So audits must sample rows of B as well as rows of C. Rows of B are four times cheaper.

**Lemma 5 (audit detection) [proved; checked numerically].**
- Audit seats are Poisson(λ_a), a fraction α of them collude, and each honest seat samples q rows uniformly with replacement.
- Let f be the fraction of failing rows on the sampled side.

Then p_d = 1 − exp(−(1−α)·λ_a·(1 − (1−f)^q)) by Poisson thinning. Monte Carlo at n = 4096 (E3) agrees within sampling error:

| λ_a | q | α | failing rows | MC | formula |
|---|---|---|---|---|---|
| 16 | 64 | 0 | 1 | 0.2218 | 0.2197 |
| 16 | 256 | 0 | 1 | 0.6167 | 0.6207 |
| 16 | 256 | 1/3 | 1 | 0.4746 | 0.4760 |
| 32 | 384 | 1/3 | 1 | 0.8556 | 0.8518 |
| 16 | 64 | 1/3 | 41 | 0.9922 | 0.9937 |

Each MC entry used 20,000 trials.

**Freivalds sanity checks** [checked numerically, E1]:
- Honest products always passed.
- A single wrong entry with |δ| up to 2^31 was caught in 2,000 of 2,000 trials at n = 64 and 300 of 300 at n = 256 with F_p vectors.
- With {0,1} vectors it was caught 996/2,000 and 149/300 times, matching the ≤ 1/2 bound from the Freivalds page.
- The script used p = 2^31 − 1, so that numpy int64 does not overflow. The design uses 2^61 − 1, and Lemma 1 covers both.

### 4.2 One wrong entry, or a fraction ε of wrong entries

Corruption is packed adversarially into the fewest units the check can see:
- a single wrong entry gives one bad unit;
- an ε fraction of entries gives at most an ε fraction of bad units.

Freivalds' advantage is the cost per checked unit. Recomputing a row or tile costs n² or t²·n multiply-adds. Checking a row equation costs n, because A·B·r is computed once and shared through y and z.

Cost model, with t = 64 tiles and sampling with replacement [cost-model estimate, E4]:

**n = 4096** (job: n³ = 6.9·10^10 MACs, |B| = 16 MiB, |C| = 64 MiB)

| Check | One wrong entry: cost for p_d = 0.5 | p_d = 0.9 | p_d = 0.99 | ε = 1%: cost for p_d = 0.99 |
|---|---|---|---|---|
| Entry spot-checks (recompute) | 4.8·10^10 MACs, 89 GiB read | 1.6·10^11 MACs | 3.2·10^11 MACs | 458 samples: 1.9·10^6 MACs |
| Tile spot-checks (recompute) | 4.8·10^10 MACs, 1.4 GiB | 1.6·10^11 MACs, 4.8 GiB | 3.2·10^11 MACs, 9.5 GiB | 458 tiles |
| Row recompute (needs all of B) | 4.8·10^10 MACs | 1.6·10^11 MACs | 3.2·10^11 MACs | 458 rows |
| **Row-claim audits** (Q rows each of B and C) | **2.3·10^7 MACs, 57.5 MiB** | 7.7·10^7 MACs, 191 MiB | 1.6·10^8 MACs, 382 MiB | 3.8·10^6 MACs, 9.3 MiB |
| **Full row-claim check** (user) | p_d = 1 − 2^-60 for any error: 3.4·10^7 MACs (2n²), reads 80 MiB | | | |

**n = 512, devnet** (job: 1.3·10^8 MACs, |B| = 256 KiB, |C| = 1 MiB)

| Check | One wrong entry: cost for p_d = 0.5 | p_d = 0.9 | p_d = 0.99 |
|---|---|---|---|
| Recompute-based (any unit) | 9.3·10^7 MACs | 3.1·10^8 MACs | 6.2·10^8 MACs |
| **Row-claim audits** | **3.6·10^5 MACs, 1.06 MiB** | 1.2·10^6 MACs, 3.5 MiB | 2.4·10^6 MACs, 7.1 MiB |
| **Full row-claim check** | 5.2·10^5 MACs (2n²), reads 1.25 MiB, p_d = 1 − 2^-60 | | |

Reading the tables:
- Against one wrong entry, every recompute-based spot check costs about 0.7·n³ multiply-adds for even odds, which is the price of the job. They are useless there.
- Row-claim sampling costs about n³/3000 multiply-adds at n = 4096. In bytes it costs about as much as one full download of B and C, as Lemma 3 says it must.
- Against a large ε, every method is cheap. The single-entry case is what decides the design.

### 4.3 Per-job costs of the protocol

| Who | n = 512 | n = 4096 | Note |
|---|---|---|---|
| Server, extra over the job | 2n² MACs for z and y, plus 2n² for an optional self-check, plus hashing C into a rows tree (1 MiB). | 6.7·10^7 MACs, plus hashing 64 MiB. | The job itself measured 58.5 ms (plain GEMM) and about 80 ms (exact A·B, +37.3%) on the M3 GPU at n = 4096 (`docs/m0-verdict.md`). |
| On chain | c_root plus 8 KiB JobOpen | c_root plus 64 KiB JobOpen | The existing job ticket adds ≈ 33 KB. |
| Validators, eager E_A | 2.6·10^5 MACs | 1.7·10^7 MACs | At scale use the private-key mode: 8,192 MACs per job. |
| Validators, per fraud proof | ≤ 1,024 MACs and one path | ≤ 8,192 MACs and one path | Paid only when a proof is filed. |
| User full check | 5.2·10^5 MACs, B and C (1.25 MiB) | 3.4·10^7 MACs, B and C (80 MiB) | The user downloads C anyway. |

All figures in this table are cost-model estimates, except the cited M0 measurement.

One honest caveat [cost-model estimate]: at n = 4096 the GPU is so fast that the job is about 80 ms. A CPU check of 2n² multiply-adds is of the same order if one core manages 0.5–2 ns per i8×F_p step. That rate is assumed, not measured. The ratio favours checking linearly in n: at n = 16384 the job measured 4.1 s on the GPU, while 2n² = 5.4·10^8 MACs. Moving C (64 MiB) dominates both the job and its check at this size. The server should compute z and y on the GPU, since C·r is a GEMV, and the user should check while streaming C.

### 4.4 Withholding and grinding

The challenge uses the routing beat, so Proposition 5′'s model applies:
- A coalition that leads the last j blocks before the beat can withhold some of them and choose among ≤ 2^j challenge values.
- Freivalds succeeds against each value with probability ≤ 2^-60, so the total is ≤ 2^(j−60). That is 2.8·10^-14 even at j = 16 [proved, E4].

Publicly derived spot-check *indices* would be grindable in the same way: a coalition picks among 2^j sample sets to miss its bad row. That is one reason audit rows come from each seat's private VRF output and not from the beacon [design choice]. A threshold beacon would remove this, as the whitepaper already notes.

---

## 5. Data availability

**Who holds what** [design choice]:

| Data | Size, n = 4096 | Held by | How a verifier gets a row |
|---|---|---|---|
| A (model) | 16 MiB per matrix | Every validator, verified against the block and rows roots at whitelisting. The MVP regenerates it from `model_weights` (`params.rs`). | Locally. RowA claims carry only the index. |
| B (input) | 16 MiB | The poster, and the routed server, which needs B to compute and must keep it until settlement. The MVP regenerates it from `input_seed`. | From the poster or the server, with a path to `input_rows_root`. |
| C (result) | 64 MiB (i32) | The server until settlement. It is delivered to the poster. | From the server, with a path to `c_root`. |
| z, y | 64 KiB | The chain, in JobOpen. | From the chain. |
| Roots, challenge | 32 B each | The chain. | From the chain. |

**Off-chain retrieval.** Stage 2 adds `Msg::RowRequest { job, matrix: B|C, index }` and `Msg::RowReply { job, matrix, index, row, path }`, sent with the existing `Out::SendTo` (`node.rs:32`). The request names a row index and nothing else. Hiding which auditor asked is not needed for soundness, because the rows were committed before the auditor chose them. It would only matter against targeted bribery (§6.4).

**If the server withholds rows: an on-chain DataChallenge** (Stage 2) [design choice]:

```rust
Tx::DataChallenge { job: Hash, challenger: AccountId, matrix: RowMatrix /*B|C*/, rows: Vec<u32>, // ≤ k_max (16)
                    deposit: u64, nonce: u64, sig: SigBytes }
Tx::DataResponse  { job: Hash, server: ValidatorId, matrix: RowMatrix,
                    rows: Vec<(u32, Vec<u8>, Vec<Hash>)>, sig: SigBytes }
```

1. The challenger pays a deposit per row that is at least the chain cost of posting a row. This stops a griefer from forcing a server to post rows on chain for free.
2. The server must answer within `da_timeout_blocks`. An open challenge holds the job in `Opened`, delaying settlement, until it is resolved.
3. If the server answers, its rows are checked against the root and against their equation (E_B or E_C) automatically:
   - if an equation fails, that is a proven fraud (§6);
   - if every equation holds, the deposit goes to the server as compensation.
4. If the server does not answer, it is treated like a missed JobOpen: the bond is forfeited, the fee refunded, and the deposit returned with a bounty share.

The key property [proved, from Lemma 1 and the automatic check]: **withholding a sampled row is no safer for the server than revealing it.** The row either reaches the auditor off chain, or reaches the chain, where every validator checks it. A server that committed rows it never computed cannot answer with rows that pass their equations, except with probability ≤ 2^-60.

**What DA does not give: delivery of all of C to the user.**
- On-chain challenges can force any *specific* rows on chain. They cannot cheaply force all n rows (64 MiB).
- A server that did the work loses nothing by delivering. Only spite withholding remains, and "the user says it got nothing" is the classic fair-exchange problem.

Mitigations, none implemented [design choice]:
- the user's DataChallenges at its own cost;
- reputation, for example benching servers with unanswered DataChallenges from routing;
- result erasure coding held by audit seats (§9, open issue 1).

---

## 6. Economics

### 6.1 Server: bond size

Let:
- p_d be the probability that a wrong result is proven within the window;
- S be the stake lost on proof (liquid bond S_b plus the value of slashed gravity);
- P = (1−β)F + bonus.

The server's choices and their values:

| Choice | Expected value |
|---|---|
| Honest | P − κ |
| Cheat | (1 − p_d)·P − p_d·S |
| Abstain (no commit; the fee refunds as today) | 0 |

**Claim [proved].** Cheating is never better than both alternatives if

    S ≥ S* = P·(1 − p_d)/p_d.

*Proof.* At S ≥ S*, (1−p_d)P − p_d·S ≤ 0. Cheating is then no better than abstaining, for any κ. When κ ≤ P, abstaining is in turn no better than honesty. ∎

- The bound is tight when κ ≥ P, an unprofitable job the server would otherwise fake. For κ < P the weaker S > κ/p_d − P already suffices.
- **Partial cheating** (skipping a fraction φ of the work) saves only φκ. A full checker detects any nonzero error with the same probability, and samplers detect more bad rows more easily (Lemma 5). So partial cheating is dominated [proved].
- **Gravity.** Ticket rewards in this code only add vesting grants (`ledger.rs` `ticket()`); vesting never credits a balance. The value of slashed gravity is therefore its replacement cost, which is the mining needed to re-earn it, plus the routed-fee and jury income it would have drawn [design note].

**S*/P for detection probability p_d** [proved, formula]:

| p_d | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.61 | 0.9 | 0.99 |
|---|---|---|---|---|---|---|---|---|
| S*/P | 19 | 9 | 4 | 2.33 | 1 | 0.64 | 0.11 | 0.01 |

**Devnet proposal** [design choice]: S_b = 1·F, plus the full gravity slash on proven fraud. The audit seats alone give the following:
- With λ_a = 12, q = n/8 and α = 1/3, p_d = 1 − exp(−8·(1 − (1−1/n)^{n/8})) ≈ 0.61 at any n ≥ 128.
- That gives S* ≈ 0.64P = 608 at F = 1000 and bonus 50. A bond of 1000 covers it before gravity counts.
- Any user that checks raises p_d toward 1.

**The cost knob at scale.** Audits can run on a fraction π_j of jobs, chosen by the challenge seed. Expected audit traffic and p_d both scale by π_j, while S* scales by 1/π_j:

| π_j | Audit traffic per job, n = 4096 (λ_a = 12, q = 512) | p_d (audits only) | S*/P |
|---|---|---|---|
| 1 | ≈ 125 MiB | 0.61 | 0.64 |
| 0.25 | ≈ 31 MiB | 0.15 | 5.6 |
| 0.1 | ≈ 12.5 MiB | 0.061 | 15 |

All figures in this table are cost-model estimates. When stake is cheap (gravity is large), small π_j is the economical choice.

### 6.2 Self-dealing: Proposition 5 with verification

Take a coalition holding gravity share s that posts a fake job of fee F.
- Without verification, the whitepaper's Proposition 5 says faking loses iff B < F(1/s − 1 + β), where B is the bonus.
- With verification and S ≥ S*, a self-routed job must actually be computed (cost κ), or it loses in expectation.

So EV = −F + s·((1−β)F + B − κ), and faking loses iff

    B < F·(1/s − 1 + β) + κ.          [proved, under Proposition 5's assumptions]

Under withholding, s becomes p_w(s), as in Proposition 5′. The largest safe bonus grows by exactly the honest compute cost. The bonus now pays for *verified* work, though still not for genuine demand.

If part of the burn β is redirected to pay auditors (§6.3), the coalition earns back a share s of that part. The effective β in the bound drops to β_burn + (1−s)·β_audit, and parameters must account for this [proved].

### 6.3 Lazy auditors (the verifier's dilemma)

If honest servers never cheat, a bounty-only auditor earns nothing and stops fetching rows. The fix is to pay for verified receipts [design choice], using Stage 3 transactions:

```rust
Tx::AuditReceipt { job: Hash, auditor: ValidatorId, vrf_proof: SigBytes, seat: u32,
                   digest: Hash,   // Merkle root over H("pulsar v1 receipt" ‖ vrf ‖ idx ‖ row bytes) for its 2q rows
                   sig: SigBytes }
Tx::AuditReveal  { job: Hash, auditor: ValidatorId, seat: u32, matrix: RowMatrix, idx: u32,
                   row: Vec<u8>, path: Vec<Hash>, receipt_path: Vec<Hash>, sig: SigBytes }
```

How it works:
- **Seats.** A seat is drawn by `jury::seats_from_vrf` on a BLS VRF over `("pulsar v1 audit lottery", beacon, job_id)`, with mean λ_a·w/W.
- **Rows.** A seat's rows come from H(vrf output, seat), so they are secret until the receipt is posted.
- **Verification.** After the window, the beacon picks a fraction π_r of receipts and one row in each. The auditor must post that row on chain, and its hash must match the receipt.
- **Pay.** Only verified receipts are paid, at f_a/π_r each.

**Claim [proved].** If c_a is the cost of fetching and checking one seat's rows:
- an auditor who fetches nothing earns 0, because any revealed row fails to match its receipt and unverified receipts are never paid;
- an honest auditor expects f_a − c_a.

Honest fetching dominates iff f_a > c_a. Once the rows are fetched, checking them costs 2qn multiply-adds, which is negligible next to the download, so fetching implies checking.

The on-chain cost is π_r revealed rows per seat. Note that this defends only against laziness. A receipt computed for the auditor by a colluding server is collusion, covered next.

### 6.4 Collusion

| Colluding parties | Effect | Defence |
|---|---|---|
| Server and poster (self-dealing) | No user check. | Audit seats (§6.1) and §6.2. |
| Server and some auditors | Colluders stay silent. | One honest checker is enough: a fraud proof is objective and needs no vote [proved, Lemma 1]. α enters p_d only through (1−α) (Lemma 5). Seats are secret until used, so the server cannot target bribes in advance. An open "don't report" bribe cannot be enforced, since there are no contracts and the auditor can take it and still report [design argument, not proved]. |
| Server and challenger (self-report to recycle the bond) | | The bond is split 50% to the challenger, 25% to the user and 25% burned, and gravity is slashed. Self-reporting always loses at least 25% of S_b plus the gravity [proved]. This is the same pattern as optimistic rollups, where "part of the malicious asserter's bond is awarded to the challenger, while the other part is burned" (§10). |
| Server and leaders (censorship of fraud proofs) | | Leaders below 1/3 of gravity lead a fraction ≈ s of views. The window is 150 blocks, so all of its leaders being hostile has probability about s^150, around 10^-72 at s = 1/3 [proved, if leaders are independent gravity-weighted draws per view]. Leader benching only removes failed leaders. |
| Leaders front-running the bounty | A leader copies a fraud proof and claims it under its own account. | Open issue 4. |
| ≥ 2/3 of validators | Can finalize anything. | Outside the model. |

Why use fraud proofs and not a jury vote on validity [design choice]: a vote needs an honest
majority of the voters, and a fraud proof needs one honest checker. The CRR and Verde protocols make the same
"at least one honest party" bet (§10).

### 6.5 Honest servers

An honest server runs Freivalds with a private random vector before committing. That costs 2n² multiply-adds and
catches GPU faults with probability 1 − 2^-60. With Lemma 2, an honest server is then never slashed
[proved]. This is what makes a full gravity slash for proven fraud defensible [design choice].

---

## 7. Integration plan

The plan is staged. Each stage leaves the workspace building and every existing test passing. The
whitepaper and `docs/` updates are left to the authors.

The second pass changes this plan in two ways:
- use an NTT-friendly field from the start;
- insert Stage 1b (encoded row claims), which replaces the Stage 3 audit design.

The deltas are listed in §11.8.

### Stage 1: commit, challenge, open, fraud, settle

**1. `crates/pulsar-core/src/freivalds.rs` (new; export it from `lib.rs`).**

Functions:
- `pub const P: u64 = (1 << 61) - 1;`
- `fn reduce(x: u128) -> u64` and `fn reduce_signed(x: i128) -> u64`, with Mersenne folding.
- `pub fn challenge_vector(seed: &Hash32, len: usize) -> Vec<u64>`. It makes one `hash::xof` call with label `b"r"` and 8·len bytes, masks each word with `& P` and maps `P` to 0.
- `pub fn dot_i8(row: &[i8], v: &[u64]) -> u64` and `pub fn dot_i32(row: &[i32], v: &[u64]) -> u64`. Both accumulate in i128: |sum| < 2^104 at n = 4096, so one reduction at the end suffices.
- `pub fn matvec_i8(m: &[i8], cols: usize, v: &[u64]) -> Vec<u64>` and `matvec_i32`.
- `pub fn row_leaf_i8(row: &[i8]) -> Hash32` and `row_leaf_i32(row: &[i32]) -> Hash32`. Each hashes under the domain `"pulsar v1 row leaf"`; the i32 rows are little-endian.
- `pub fn rows_tree_i8(m: &[i8], cols: usize) -> MerkleTree` and `rows_tree_i32`, built from `rayon` and `MerkleTree::from_leaves`.
- `pub fn matmul_i8_i32(a: &[i8], b: &[i8], n: usize) -> Vec<i32>`: an exact CPU product for the MVP and for tests. The Metal useful-product path already produces exact A·B (`docs/m0-verdict.md`).

Unit tests:
- `reduce` matches u128 `%` on edge values.
- `challenge_vector` is deterministic, has every entry < P, and gives different seeds different vectors.
- An honest `matvec` satisfies C·r == A·(B·r).
- Flipping one entry of C makes `dot_i32` fail on exactly that row.
- Replacing input row k (Lemma 4) makes exactly E_B(k) fail.
- A rows-tree path verifies with `verify_path_exact` and rejects a wrong index.

**2. `crates/pulsar-node/src/params.rs`.**

Add to `ChainParams`, with devnet values [design choice]:

```rust
pub server_bond_frac: f64,       // 1.0: bond = fee
pub open_timeout_blocks: u64,    // 75
pub fraud_window_blocks: u64,    // 150 (one orbit, ~30 s)
pub fraud_bounty_frac: f64,      // 0.5 of bond to challenger
pub fraud_user_frac: f64,        // 0.25 of bond to poster (rest burned)
pub fraud_slash_gravity: bool,   // true
pub eager_open_checks: bool,     // true: ledger checks y == A·z at JobOpen
```

Also:
- Add `model_rows: Vec<Hash>` to `Genesis`.
- Add `pub fn model_rows_root(model, p) -> Hash`, which uses `rows_tree_i8(&model_weights(..))`.
- Fill `model_rows` in `devnet_genesis`.

**3. `crates/pulsar-node/src/types.rs`.**
- Add `input_rows_root` to `Tx::JobPost`, `job_post_message` and `job_id`.
- Replace `Tx::JobResult` with `JobCommit`.
- Add `JobOpen`, `JobFraud` and `FraudClaim` (§3.3).
- Add `job_commit_message`, `job_open_message` and `job_fraud_message`, each under a `"pulsar v1 …"` domain.

**4. `crates/pulsar-node/src/ledger.rs`.**

New status and job fields:

```rust
pub enum JobStatus { Open, Routed(ValidatorId), Committed(ValidatorId), Challenged(ValidatorId),
                     Opened(ValidatorId), Done, Refunded, Fraud(ValidatorId) }
// Job gains: input_rows_root, c_root, bond, commit_checkpoint, commit_vrf_count,
//            challenge: Hash, z: Vec<u64>, y: Vec<u64>, deadline: u64
// LedgerEvent gains: JobCommitted{job, server}, JobChallenged{job, server, seed},
//            JobOpened{job, server}, JobFraudProven{job, server, challenger, kind, bond}, JobBondForfeited{job, server}
// Ledger gains: model_rows: Vec<Hash>, model_cache: HashMap<u32, Vec<i8>> (derived, deterministic)
```

Functions:
- **`beat_ready(posted_cp, posted_count, c, count) -> bool`.** Factor this out of `route_jobs` (`ledger.rs:435`) and use it for both routing and challenges.
- **`route_jobs` becomes `run_beat(c)`.**
  - Route `Open` jobs, unchanged. Set `job.deadline = count + job_timeout_blocks`.
  - For each `Committed` job with `beat_ready(commit_cp, commit_count, c, count)`: derive the seed (§3.4), set it to `Challenged`, set `deadline = count + open_timeout_blocks`, and emit `JobChallenged`.
- **`job_result` becomes `job_commit`.**
  - Keep every existing check: status `Routed(server)`, signature, ticket binding, ticket verification.
  - Lock `bond = ceil(server_bond_frac·fee)` from `accounts[server]`. If the balance is too low, reject; the job will refund at its deadline.
  - Set `Committed` and record `commit_checkpoint` and `commit_vrf_count`.
  - Pay nothing.
- **`job_open`.**
  - Require status `Challenged(server)`, a valid signature, `z.len() == y.len() == n` and every entry < P. Otherwise `Err`; the server may retry until the deadline.
  - If `eager_open_checks` and `matvec_i8(A, z) != y`, call `punish(job, None)` at once. This is deterministic.
  - Otherwise store z and y, set `Opened`, and set `deadline = count + fraud_window_blocks`.
- **`job_fraud`.**
  - Require status `Opened(_)` and a valid challenger signature.
  - Verify the claim:
    - RowB: `verify_path_exact(input_rows_root, row_leaf_i8(row), k, path, n)` and `dot_i8(row, r) != z[k]`.
    - RowC: the same against `c_root` with `dot_i32(row, r) != y[i]`.
    - RowA: `dot_i8(A_i, z) != y[i]`.
  - Recompute r from the stored challenge seed. On success call `punish`; otherwise `Err("no fraud")`, which leaves balances unchanged.
- **`punish(job, challenger)`.**
  - Refund F to the poster.
  - Split the bond: `fraud_bounty_frac` to the challenger (or the user if there is none), `fraud_user_frac` to the poster, the rest added to `burned`.
  - If `fraud_slash_gravity`, call `self.slash(server, "job fraud")` (`ledger.rs:591`).
  - Set `Fraud(server)`, mint no bonus, and clear z and y.
- **`refund_overdue` becomes `expire_jobs`.**
  - Pop `(deadline, id)` and skip the entry unless `job.deadline == deadline`. Entries left over from earlier phases are skipped this way.
  - `Routed` → refund, as today.
  - `Challenged` → forfeit the bond (burn it, or give it to the poster as a design option), refund F, emit `JobBondForfeited`.
  - `Opened` → settle: burn βF, pay `(1−β)F + bonus` to the server, return the bond, set `Done`, clear z and y.
- **`apply_tx`.** Add arms for the three new transactions. Ordering inside `apply_block` stays as it is (`ledger.rs:348-377`): transactions are applied before `expire_jobs`, so a fraud proof in the block that closes the window still counts. This mirrors today's rule that "a result and its deadline in one block still pays".

**5. `crates/pulsar-node/src/node.rs`.**
- **`serve_job`** (`node.rs:950`):
  - Regenerate A and B as today and also check `input_rows_root`.
  - Compute C with `matmul_i8_i32`. In the devnet, do this on the miner thread or the Metal useful-product path so the event loop does not block.
  - Run a private-r self-check, build the rows tree, and post `JobCommit`.
  - Keep `served: HashMap<Hash, ServedJob { b, c, tree_b_rows, tree_c }>` until settlement.
- **On `LedgerEvent::JobChallenged { server == self.id }`:** compute r, z = B·r and y = A·z, and post `JobOpen`.
- **New behaviours:**
  - `WrongJobResult`: flip one entry of C before committing, then open honestly.
  - `WrongJobInput`: compute with input row k altered and post the matching z.
  - `NoOpen`.
  - `BadOpen`: y ≠ A·z.
- **Stage-1 checker.** On `JobOpened`, every honest node acts as an auditor. It regenerates B from the seed, since inputs are public in the MVP, and requests rows of C via Stage 2 `RowRequest`. In Stage 1 the simulator may read C from the server node directly, to model delivery. It checks E_B and E_C and posts `JobFraud` with its own account as challenger.

**6. `crates/pulsar-node/src/sim.rs`.**
- `post_job` also computes `input_rows_root`.
- `SimConfig` gets the new parameters.
- `SimReport` counts `JobFraudProven`, `JobBondForfeited` and settled jobs.

**7. Tests.** New file `crates/pulsar-node/tests/verified_jobs.rs`, ledger-level, reusing the `block`/`apply` helpers of `tests/ledger_timing.rs:9-25`.

| Test | Scenario | Assert |
|---|---|---|
| `honest_job_settles_only_after_the_fraud_window` | post → route → commit → challenge → open | No payment before `fraud_window_blocks`. Afterwards the server balance rose by P and the bond came back. `burned` rose by βF. |
| `one_wrong_entry_is_proven_with_one_row_of_c` | Commit C with one entry changed, then open honestly. | The RowC claim for that row gives `JobFraudProven`. The poster gets F back plus 25% of the bond, the challenger 50%, the server is slashed, and no bonus is minted. A RowC claim for any other row is rejected. |
| `wrong_input_row_is_proven_with_one_row_of_b` | Lemma 4 case | RowB(k) succeeds; every RowC claim fails. |
| `fraud_claims_against_an_honest_server_fail` | Honest job | A correct row gives "no fraud". A tampered row fails its path. A wrong index fails. Balances are unchanged. |
| `open_with_y_not_az_is_punished_at_once` | eager on | Punished at once. With eager off, a RowA claim proves it instead. |
| `missing_open_forfeits_the_bond_and_refunds` | No JobOpen | Bond forfeited, fee refunded. |
| `missing_commit_refunds_without_penalty` | No JobCommit | The existing refund behaviour holds. |
| `challenge_waits_for_later_vrfs_and_window_counts_blocks` | Mirror of `ledger_timing.rs:41` | A long empty gap neither challenges the job nor closes the window. Only finalized blocks after the commit do. |
| `fraud_after_the_window_is_rejected`, `fraud_in_the_closing_block_counts` | | As named. |
| `bond_requires_balance` | Server with an empty account | Commit rejected; refund at deadline. |

Simulator tests in `tests/adversarial.rs`:
- **`wrong_job_result_is_slashed_and_refunded`.** Use `Behavior::WrongJobResult` on one node of 5, with full checks (q = n) for determinism. Assert that it is slashed with reason "job fraud", that its jobs are refunded, and that no honest server is slashed.
- **`routed_jobs_settle_with_burn`** (`adversarial.rs:49`). Settlement now waits for the window. Either set `fraud_window_blocks = 30` in that test's config or extend the duration. The assertion on routing time (≤ 3 checkpoints) is unchanged.
- **`ledger_timing.rs`.** The test builds `JobPost` and needs the new field added.

### Stage 2: data availability

- Add `Msg::RowRequest`, `Msg::RowReply`, `Tx::DataChallenge` and `Tx::DataResponse` (§5).
- Add the parameters `da_timeout_blocks`, `da_deposit_per_row` and `da_max_rows`.
- An open DataChallenge holds settlement.
- Tests:
  - a withheld row forfeits the bond;
  - an answered bad row proves fraud;
  - an answered good row pays the deposit to the server.

### Stage 3: paid dark audits

- Add `AuditReceipt` and `AuditReveal` (§6.3).
- Add the parameters `audit_lambda` (12), `audit_rows` (n/8), `audit_fee_frac` (taken from β), `receipt_check_frac` (π_r) and `audit_job_frac` (π_j).
- Seats use `jury::seats_from_vrf`.
- Tests:
  - the measured detection rate in the simulator matches Lemma 5;
  - a lazy auditor that posts a random digest is never paid;
  - audit income stays within the Proposition 5 accounting of §6.2.

### Stage 4: scale

- Private-key E_A with `eager_open_checks = false` and RowA claims.
- z and y computed on the GPU.
- B propagated through a blob or DA layer instead of seeds.
- Rectangular shapes (§8).

### Timing and refunds, summarized

| Phase | Starts | Deadline (finalized blocks) | If missed |
|---|---|---|---|
| Routed | beat ≥ post+2 checkpoints with ≥ need later VRFs | `job_timeout_blocks` | Refund, no penalty (as today). |
| Committed | JobCommit applied | Next ready beat (no deadline; a stall delays it) | n/a |
| Challenged | Beat ≥ commit+2 checkpoints with ≥ need later VRFs | `open_timeout_blocks` | Bond forfeited, fee refunded. |
| Opened | JobOpen applied | `fraud_window_blocks` (extended by open DataChallenges) | Settle. |

**Worst-case lock of the user's fee:**
- `job_timeout + open_timeout + fraud_window + 2·(2 checkpoints)`;
- devnet: 150 + 75 + 150 blocks plus about 60 views, roughly 90 s at 200 ms views;
- today it is `job_timeout_blocks` [cost-model estimate].

**Happy-path payment latency:**
- grows from about 2 checkpoints to about 4 checkpoints plus the window;
- devnet: about 45 s;
- at design scale it is set by how long checkers need to fetch C [design choice].

---

## 8. Beyond a single matrix product

| Workload | Extends? | How, or why not |
|---|---|---|
| Rectangular A (d_out×d_in) · B (d_in×b) | Yes [proved; same lemma] | r ∈ F_p^b, z ∈ F_p^{d_in}, y ∈ F_p^{d_out}. Fraud rows have b entries: 4b bytes for C and b for B. Users and auditors do O(d·b) work, about the size of the I/O. Validators do d_out·d_in for eager E_A, or d_in + d_out with private keys. For inference shapes (b ≪ d) the user's check is about 1/d of the job [cost-model estimate]. |
| Integer dense layer X' = f(A·X + bias), with f an elementwise integer requantize or LUT activation | Yes | Commit to the accumulator C and the output X', both by rows. Add `FraudClaim::RowAct { i, c_row, x_row, paths }`: the chain recomputes f on n entries [design choice]. A single wrong entry of X' needs a full checker, as in Lemma 3. |
| Integer multi-layer network, all intermediates committed | Yes, one round | Commit one rows root per layer, about 32 B each. Use an independent r_l per layer from the challenge seed, and post z_l and y_l per layer. Each layer's equations are independent given the committed intermediates, so any failing equation in any layer is a one-row fraud proof. No bisection is needed. The cost is that checkers must fetch every intermediate activation [design choice]. |
| Same, with intermediates not committed up front | Yes, interactive | Binary search over layers, as in CRR's referee (log T + 3 rounds, one honest server suffices, a publicly verifiable proof of cheating when messages are signed) or Verde's multi-level localisation. It ends in a single-layer row-claim proof instead of re-running an operator. |
| Products of server-computed matrices (QKᵀ, attention·V) | Yes | Freivalds needs only committed operands, not public ones. Row-wise integer softmax or layernorm with a bit-exact reference gives row-local claims. |
| Composed products without shipping intermediates | Possible, not designed | Thaler's protocol (Theorem 3) has prover cost T(n) + O(n²), communication n² + O(log n) and a streaming verifier. Section 8.2.1 notes that Freivalds would need the intermediate matrices sent for composed products, while sum-check avoids that. Nonlinear layers between products would need to be arithmetized. Out of scope. |
| Float (bf16/fp16/fp32) inference on commodity GPUs | **No, not exactly** | Outputs are not bitwise reproducible, so equality checks fail on honest servers. Options: **TOPLOC** or **Verde**, below. Pulsar's int8 path avoids the problem: the Metal kernel's float32 partial sums stay below 2^23, so the product is exact and bit-identical to the CPU (`docs/m0-verdict.md`, whitepaper §4.4). |
| Token sampling | Yes if the logits are exact integers and the sampler is seeded and specified | TOPLOC treats sampling as out of scope and cannot detect speculative decoding. |
| Private inputs | No | Every checker here needs B and C. Privacy needs ZK or MPC. |
| Is the demand genuine (G2)? | No | Verification shows that work was done, not that anyone needed it (§1). |

**TOPLOC.**
- How it works: it hashes the top-k values of last-layer hidden states into a polynomial.
- Cost and tolerance: 258 B per 32 tokens. Validation is one prefill, compared under thresholds (for bf16: exponent mismatches 38, mean mantissa difference 10, median 8).
- What it detects: model, prompt and precision changes.
- What it does not detect: speculative decoding; small prompt tweaks are harder. The verifier pays about one forward pass, far more than O(n²).

**Verde.**
- Structure: two trainers, at least one honest. Disputes are localised to one operator, which the referee re-runs.
- RepOps: it fixes the order of floating-point operations, at a cost of about 30–70% for large matmuls and 58–374% end to end depending on GPU (Table 1). It covers FP32 on CUDA, single-GPU only.

---

## 9. Open issues

1. **Delivery of all of C to the user is not guaranteed** (§5). Fair exchange remains.
   - Under ERC (§11.1) any n passing rows rebuild C. The proximity argument this item used to need turned out to be unnecessary, because each row is checked against the exact ŷ.
   - Bulk delivery still has no on-chain guarantee. The audit seats hold only about 4–8 rows each, far fewer than the n needed to rebuild C.
2. **Third-party audit bytes are Θ(|B|+|C|) for constant single-entry detection** (Lemma 3).
   - **Addressed by §11.1 for every error that is unrepairable or saves work.** Errors that are repairable and save no work stay invisible to samplers. They are caught by checking users.
   - The user's own cost stays Θ(|C|), because the user must read the result.
3. **The two input roots.** Consistency between `input_root` (blocks, for the ticket) and `input_rows_root` (rows, for audits) is enforced only by honest servers refusing mismatches. A self-dealing coalition can post inconsistent roots, but that buys nothing beyond Proposition 5. A cheaper option may be to drop the job ticket from jobs: it proves one slice of work (t²r MACs), which is now redundant for correctness.
4. **Bounty front-running.** A leader can copy a fraud proof under its own account. Commit–reveal of claims (hash first, open after inclusion) would fix it, at the cost of one extra round.
5. **The cost of E_A at scale.** Eager y = A·z is n² per job per validator, about 1.7·10^7 MACs at n = 4096. The private-key mode makes RowA claims the norm and needs per-validator precomputation for each whitelisted model. Validators must also store every whitelisted model; real models are GBs, not 16 MiB.
6. **Gravity slashing for job fraud** ties consensus weight to the job market, against the spirit of "usefulness never pays gravity", though only as a penalty. A hardware fault on a server that skips its self-check would cost all its gravity. A partial slash is an alternative; the trade-off is not quantified.
7. **Payment latency.** A user-signed `JobAccept` could settle the fee at once. The bonus must still wait for audits, or a self-dealing coalition would accept its own fake jobs.
8. **Audit pay and Proposition 5.** Funding auditors from β changes the self-dealing bound (§6.2). The parameters need re-deriving together.
9. **Network anonymity of auditors** (the whitepaper's Table 4 issue) matters less here, because rows are committed before sampling. It still matters against bribery once an auditor is identified.
10. **Withholding at beats.** The 2^j bias is harmless for Freivalds but would matter for any public spot-check indices (§4.4). A threshold beacon removes it.
11. **Float models are out of reach for exact checks** (§8).
12. **Nothing here is measured.** The next step is to implement Stage 1 and benchmark three things: z, y and C·r on CPU and GPU, rows-tree hashing of C, and fraud-proof verification. The figures of §4.3 should then be replaced.

---

## 10. Sources (all opened for this note)

- Freivalds' algorithm, Wikipedia (en.wikipedia.org/wiki/Freivalds%27_algorithm). Random r ∈ {0,1}^n, check A(Br) = Cr, wrong answer with probability ≤ 1/2, k repetitions give 2^-k at O(kn²).
- R. Canetti, B. Riva, G. N. Rothblum, "Practical delegation of computation using multiple servers", CCS 2011, and the journal version "Refereed Delegation of Computation" (guyrothblum.wordpress.com/wp-content/uploads/2017/08/crr11.pdf).
  - Correct answer if one server is honest.
  - Binary search over Merkle-committed intermediate states; the client simulates one step.
  - log T(n) + 3 rounds.
  - Publicly verifiable proof of cheating when messages are signed.
- Verde, arXiv:2502.19405 (HTML v1). Multi-level checkpoint localisation and then operator-level; at least one honest trainer; RepOps; the overheads quoted in §8.
- TOPLOC, arXiv:2501.16007 (HTML). Top-k polynomial encoding, 258 B per 32 tokens, the thresholds and limitations quoted in §8.
- J. Thaler, "Time-Optimal Interactive Proofs for Circuit Evaluation", arXiv:1304.3812 (ar5iv HTML). Theorem 3 on matmul, and Section 8.2.1 comparing it with Freivalds.
- ethereum.org, "Optimistic rollups". About a 7-day challenge period, bisection to one step, the asserter's bond split between challenger and burn, and calldata/blob DA as the precondition for fraud proofs.
- In-repo: `docs/phase2-mvp.md`, `docs/m0-verdict.md`, `paper/whitepaper.template.html` §4, §7, §8 and §12, and the code cited inline.

---

## 11. Second pass: past the baseline

The baseline (§3–§7) inherits a hard limit from Lemma 3. With plain Merkle commitments, a third party
must read Θ(|B| + |C|) bytes to catch one bad entry. This section removes that limit for every error that
either hurts the user or saves the server work. It then ties verification into mining, gravity and
routing. Every idea ends with a verdict, and §11.7 lists the ones that failed.

On novelty: the pieces are standard (Reed–Solomon codes, Freivalds, Merkle sampling). Two parts of the
combination are my own construction: using the exact ŷ to drop any proximity test, and repairing errors
instead of detecting them. I did not survey tensor-code commitment papers for this note, so I cannot say
whether either appears elsewhere.

### 11.1 Encoded row claims (ERC)

**Construction** [design choice]:

| Element | Definition |
|---|---|
| Field | An NTT-friendly prime field F, recommended Goldilocks (p = 2^64 − 2^32 + 1, so 2^-64 per row equation). At scale, a 31-bit field (parity at 4 bytes per entry) with r drawn from its quadratic extension. The Mersenne prime of §2 has 2-adicity 1 and so no power-of-two NTT; that is the reason for the switch. |
| Code | Systematic Reed–Solomon along the row index, with length m = (1+γ)n, dimension n and distance γn + 1. For X ∈ F^{n×k}, Enc(X) keeps X as rows 0..n−1 and adds γn parity rows, so every column is a codeword. |
| Input commitment | The poster commits B̂ = Enc(B) by rows (`input_code_root`, replacing `input_rows_root`). An honest server re-encodes B and compares the root before it commits, so it can never be framed through a malformed B̂ (Lemma 2 carries over). |
| Output commitment | The server commits Ĉ = Enc(C) by rows (`c_code_root`, replacing `c_root`). |
| Challenge and open | As in §3. Validators still enforce y = A·z, and also compute ẑ = Enc(z) and ŷ = Enc(y): two length-m encodings, O(m log m) work. |
| Row equations | Ê_B(a): B̂_a · r = ẑ_a, and Ê_C(a): Ĉ_a · r = ŷ_a, for every a ∈ [m]. A fraud proof is still one failing row with its path. Parity rows carry field elements. |
| Result | The user's result is defined as **Dec(Ĉ)**: take any n rows that pass Ê_C and erasure-decode. |

**Lemma 6 (unrepairable ⇒ more than γ/(1+γ) of a family fails) [proved].** Except with probability ≤ 2m/p over r, one of the following holds:
- (i) z ≠ B·r, and then at least γn + 1 rows of B̂ fail;
- (ii) z = B·r, and then the failing rows of Ĉ are exactly the nonzero rows of Δ = Ĉ − Enc(AB);
- (iii) if Δ has at most γn nonzero rows, the user's repair returns exactly AB.

*Proof.*
- (i) B̂ = Enc(B). If z ≠ Br, then ẑ − Enc(Br) = Enc(z − Br) is a nonzero codeword, nonzero in at least γn + 1 positions. At each of those, B̂_a · r = Enc(Br)_a ≠ ẑ_a.
- (ii) With z = Br, y = A·B·r and ŷ = Enc(AB)·r. Row a fails iff Δ_a · r ≠ 0. Δ was fixed before r, so this holds for every nonzero Δ_a except with probability 1/p each; take a union bound over m rows.
- (iii) The ≥ n passing rows are rows of Enc(AB), and any n rows of an MDS codeword determine the message. ∎

So a result the user cannot repair makes more than d = (γn + 1)/m of one family fail, and d > 1/2 at γ = 1. A party sampling q uniform rows of each family catches it with probability ≥ 1 − (1 − d)^q.

**Lemma 7 (no partial work) [proved, by reduction].** Suppose a server's output fails at most γn rows in each family. Then AB can be computed from the public data and that output with O(n² log² n) further field operations:
1. compute B·r, y* = A·B·r and ŷ*;
2. check all m rows;
3. erasure-decode the n columns, which is O(m log² m) each with fast interpolation.

Hence a server that saves more than O(n² log² n) work against computing AB must fail more than γn rows of some family. It is caught with probability ≥ 1 − (1−d)^q, however small the saving.

This is the property the plain scheme lacks. There, p_d shrinks with the number of bad rows. The last row of the table in §11.7 records why a work bound for plain commitments could not be proved.

**What becomes of one wrong entry.**
- If the parity is left honest, the error touches one row. It is *repairable*: the user drops the failing row, fetches one parity row and decodes AB. It is also nearly invisible to samplers, with detection 1/m per sample. It saved the server nothing (Lemma 7).
- If the parity is encoded consistently around the wrong entry, γn + 1 rows fail, and samplers catch it easily.

So samplers no longer need to catch single entries: either the user gets AB anyway, or the deviation is loud. A user who checks still files a RowC proof for any failing row, so a malicious one-entry corruption is still slashable. The one residual risk is a user who reads systematic rows without checking them. That user can be fed a wrong entry by a server that gains nothing from it, the same exposure as the baseline [design choice: "correct, don't punish" for third parties, punish via users].

**Checked numerically (E5).** Exact arithmetic mod 2^31 − 1, n = 24, three random trials per row. Each cell gives (failing Ĉ rows, failing B̂ rows):

| Strategy | γ = 1: m = 48, repairable iff ≤ 24 rows wrong | γ = 1/4: m = 30, repairable iff ≤ 6 |
|---|---|---|
| Honest | (0, 0) | (0, 0) |
| One wrong entry, honest parity | (1, 0); repair returned AB 3/3 | (1, 0); repair returned AB 3/3 |
| One wrong entry, consistent parity | (25, 0) | (7, 0) |
| Half the work (n/2 rows of AB, rest 0), consistent parity | (36, 0) | (18, 0) |
| γn random rows corrupted (still repairable) | (24, 0) | (6, 0) |
| γn + 1 random rows corrupted (unrepairable) | (25, 0) | (7, 0) |
| Wrong input row k (B' = B + e_k dᵀ), everything consistent | (0, 25) | (0, 7) |
| Wrong z in one entry, honest C | (48, 25) | (29–30, 7) |

The wrong-input attack is the one that hid from plain B rows (Lemma 4: 1 failing row of 96). Under ERC it fails γn + 1 rows of B̂.

**Cost** (E6, E7) [cost-model estimate]:

| | n = 512 | n = 4096 |
|---|---|---|
| Parity per matrix, γ = 1 (Goldilocks / 31-bit) | 2 MiB / 1 MiB | 128 MiB / 64 MiB |
| Parity per matrix, γ = 1/4 (Goldilocks / 31-bit) | 512 KiB / 256 KiB | 32 MiB / 16 MiB |
| Encoding, γ = 1 | 5.2·10^6 field mults | 4.4·10^8 field mults |
| One sampler, detection 1 − 2^-20, γ = 1 (q = 20 rows per family) | 78–118 KiB | 536–856 KiB |
| One sampler, detection 1 − 2^-20, γ = 1/4 (q = 63 rows per family) | 212–262 KiB | 1.4–1.8 MiB |
| Plain scheme (§4.2), for comparison | 1.06 MiB for p_d = 0.5 | 57.5 MiB for p_d = 0.5 |

Audit seats under ERC, with α = 1/3, seats Poisson(λ_a), and p_d capped at 1 − e^{−(1−α)λ_a} by the chance of no honest seat:

| n = 4096, code | λ_a, q per family | p_d | S*/P | Audit traffic per job |
|---|---|---|---|---|
| γ = 1, Goldilocks | 8, 4 | 0.9933 | 6.8·10^-3 | 1.3 MiB |
| γ = 1, Goldilocks | 12, 4 | 0.99945 | 5.5·10^-4 | 2.0 MiB |
| γ = 1/4, 31-bit | 12, 4 | 0.9911 | 9.0·10^-3 | 1.1 MiB |
| γ = 1/4, 31-bit | 12, 8 | 0.9987 | 1.3·10^-3 | 2.2 MiB |

At n = 512 the same seats move 0.11–0.55 MiB per job. Against the plain scheme's 125 MiB for p_d = 0.61 at n = 4096, ERC moves about 60× fewer bytes, and its miss probability is about 700× lower [cost-model estimate]. The bond requirement S* collapses to under 1% of P.

**The price is paid by the server and the poster** [cost-model estimate]:
- an O(n² log n) NTT encoding;
- hashing the parity rows.

At n = 4096 with γ = 1 on a 64-bit field, this is 4.4·10^8 field multiplies and 128 MiB of extra hashing. In wall time that is comparable to the ~80 ms GPU job unless the encoding runs on the GPU. A 31-bit field with γ = 1/4 cuts the parity to 16 MiB. The overhead shrinks relative to n³ as n grows. Parity rows need not be stored: a parity row is a fixed linear combination of the n rows of C, which is n² multiplies to recompute on demand.

**ERC-lite** (encode only C; the poster checks z itself). Lemma 6 then covers only servers that post z = B·r. The wrong-input family is caught only by the user, or by B-row samples with probability 1/n each. That family saves at most |T|·n² work for |T| changed rows, but I could show this only with white-box access to the server's B' (not proved). Recommendation: full ERC [design choice].

**Verdict: works.** This is the main result of the second pass.

### 11.2 Instant settlement with beacon-chosen rows

[design choice] The challenge seed also selects q rows of each family. JobOpen must carry those rows with their paths. Validators check them deterministically:
- any failing row means immediate punishment;
- all rows passing means the fee is paid at once, with no fraud window for payment (fraud proofs stay valid against gravity; §11.5).

**Lemma 8 (grinding) [proved].** Under Proposition 5′'s model, a coalition of gravity share s < 1/2 leads the last j blocks before the beat with probability s^j(1−s) and sees at most 2^j sample sets. If each set lets an unrepairable result pass with probability π = (1−d)^q, then the coalition succeeds with probability at most

    Σ_j s^j(1−s)·2^j·π = (1−s)/(1−2s) · π.

The exact series matches the bound (E6). For example, at s = 1/3, d = 1/2, q = 21, the exact value is 9.53·10^-7 against a bound of 9.54·10^-7.

**Cost** [cost-model estimate]: 1 − 2^-20 against a one-third coalition needs 21 rows per family at γ = 1. That is 81–123 KiB on chain per job at n = 512, and 563–899 KiB at n = 4096.

**Verdict: works.** It is cheap enough for the devnet, but heavy at n = 4096. There it is better as a per-job option paid by users who want instant settlement.

### 11.3 Every job is a mining run

The job's noisy GEMM uses the seed H(beacon, server, root_a = model, root_b = input). That is a valid mining run: every winning slice is an ordinary `Tx::Ticket` (`ledger.rs` `ticket()` accepts any inputs in range).

From the M0 measurements in `docs/m0-verdict.md`, serving the useful product on top of mining costs [cost-model estimate]:

| n | Tickets only | Useful A·B | Serving on top of mining |
|---|---|---|---|
| 4096 | +7.0% | +37.3% | 28.3% of a mining run |
| 8192 | +8.4% | +19.4% | 10.1% |
| 16384 | +8.8% | +12.4% | 3.3% |

**Lemma 9 (subsidised honesty) [proved, algebra].** Assume:
- the server would mine at the job's size anyway;
- it values its tickets at their mining cost.

Then skipping the GEMM saves nothing net, because the GEMM's tickets are lost too, and cheating saves at most κ_marg: correction, encoding, hashing and bandwidth. The stake needed becomes S* = max(0, κ_marg/p_d − P), which is zero whenever P ≥ κ_marg/p_d.

The same algebra cuts the other way for self-dealing. The self-dealing bonus bound of §6.2 becomes B < F(1/s − 1 + β) + κ_marg, which is smaller than with κ, because honest self-dealt jobs now cost little.

**Verdict: works, but under the stated assumptions.** It also gives users a reason to choose n near the mining size.

### 11.4 Audit-to-serve: duties weighted by gravity, paid in routing

[design choice] Audit seats are drawn per job with mean λ_a·w/W, the same weighting that decides routing income. There is no new token flow. A validator that fails its audit duty is benched from *routing*, reusing the leader-bench machinery (`fix_benches`, doubling per strike).

The difficulty is that seats are secret, so the chain cannot see a missing receipt. The fix is **secret now, accountable later**:
1. Seats derive from H(sig_v("pulsar v1 audit", orbit beacon) ‖ job_id), where sig_v is a BLS signature, unique to its key.
2. The validator posts sig_v once, after its orbit's jobs settle. That costs 96 bytes per validator per orbit.
3. Everyone can then recompute its seats. A missing or failed receipt, or no reveal at all, triggers a bench.
4. During the audit window the seats stay secret from servers.

**Deterrence condition [proved, algebra].** Let:
- c_a be the cost of one seat (about 0.2 MiB at n = 4096 with q = 4);
- π_r the fraction of receipts that are checked;
- k the bench length in checkpoints;
- J the number of jobs routed per checkpoint.

A lazy validator loses about π_r·k·J·P·(w/W) per lazy seat. Honest auditing dominates when that exceeds c_a.

**Verdict: works for validators with meaningful routed income. Fails for very small w.** Those validators need the liquid receipt pay of §6.3.

### 11.5 Fast pay, slow slash

[design choice] The two jobs a fraud window does are separated:
- **payment** happens fast: at instant settlement (§11.2) or after k clean receipts;
- **accountability** lasts longer: fraud proofs about the job stay valid against the server's *gravity* for W_long blocks, for example one orbit.

Gravity cannot be transferred and vests slowly, so it is natural collateral.

**Condition** [proved, algebra]: the gravity remaining at the end of the window must be at least S*. Under ERC S* is below 1% of P, so even modest gravity suffices. A server whose gravity is about to vest away must not be routed jobs it could cheat on before the window closes. Add a routing floor: route to v only if `gravity(v, height + W_long) ≥ S*`. The ledger can compute this exactly from `Grant::unvested`. A simple multiplicative discount would be wrong, because grants close to fully vested lose almost all of what remains within the window.

**Verdict: works.** Payment latency drops from a fraud window to seconds.

### 11.6 Light clients can audit jobs

Under ERC, anyone holding the following can check any job to 1 − 2^-20:
- z and y (64 KiB);
- the roots and r;
- 20 rows of each family, about 0.5–0.9 MiB at n = 4096.

A phone can therefore audit a job before downloading C, or sample historical jobs the way Starlight samples historical tickets [cost-model estimate]. It trusts the chain only for "y = A·z was checked", which follows from finality.

**Verdict: works.**

### 11.7 Tried and failed, or rejected

| Idea | Verdict | Why |
|---|---|---|
| Bind the ticket seed to `c_root`, so mining requires the committed output | **Fails** | Circular. The noise depends on the output, and the output on the noisy product. Breaking the circle costs a second GEMM. |
| Use challenge-selected job slices as proof of prior work | **Fails** | Any one slice (t²r ≈ 10^6 MACs) can be computed after the challenge. Committing to all slice folds first fixes that, but Lemma 7 already bounds work. |
| Shadow miners recompute jobs and are paid for matching roots | **Partly fails** | It catches everything: a 32-byte root comparison, |B| of bandwidth, compute mostly paid by tickets. But paying for agreement invites copying the root from a colluding server, and the verifier's dilemma returns. It works only with receipts or §11.4, and ERC sampling is cheaper. |
| Encode A instead of C, so the GEMM emits Ĉ = Enc(A)·B directly | **Fails** | Parity rows of A are field elements, not int8, so the GEMM leaves the int8 path. Sparse integer codes keep int8 but lose distance: one bad row touches few parity rows. |
| Unmask jurors who vouched for a bad job, using the fraud proof as the "second point" | **Fails** | A vote is one point, and a fraud proof is not a second opening by the juror. Escrowing the identity under the fraud statement needs witness encryption, which is impractical. |
| Pay verified-useful tickets extra gravity | **Rejected** | Fees would buy gravity. A coalition farming fake jobs gains μ times the gravity per GEMM at cost F(1 − s(1−β)), which is profitable for cheap jobs. That breaks "gravity cannot be bought", on which Proposition 1 rests [proved, algebra]. Usefulness keeps paying liquid only. |
| Free result delivery to the user | **Impossible** | The user must read n rows to hold the result. ERC moves third-party cost to O(qn), but the user's cost stays Θ(|C|). |
| A work bound for *plain* commitments from failing fractions | **Not proved** | The wrong-input family hides C-side failures behind one B-side failure. I could bound the work saved only with white-box access to the server's B'. ERC removes the need. |

### 11.8 Revised recommendation and plan deltas

[design choice]

**Field.** Use Goldilocks from Stage 1, replacing 2^61 − 1. Soundness is the same order (2^-64 per row), and it enables ERC.

**Stage 1b (ERC), inserted before Stage 2:**
- **`pulsar-core`.** Add `field.rs` (Goldilocks arithmetic) and `code.rs`:
  - `encode_rows(x: &[F], n, cols, gamma) -> Vec<F>`, using an NTT over a size-2^k domain with γ chosen so that m is a power of two;
  - `parity_row(c, a)`, for on-demand recomputation;
  - `erasure_decode(rows: &[(usize, Vec<F>)], n) -> Vec<F>`.

  Port E5's cases to unit tests:
  - honest output gives 0 failures;
  - one entry with honest parity gives 1 failure, and repair returns AB;
  - one entry with consistent parity gives γn + 1 failures;
  - a wrong input row gives γn + 1 B̂ failures;
  - corrupting γn rows is repairable, while γn + 1 is not.
- **`types.rs`.** Replace `input_rows_root` with `input_code_root`, and `c_root` with `c_code_root`. Row indices in `FraudClaim` range over m; parity rows are `Vec<u64>`.
- **`ledger.rs`.** `job_open` computes and stores ẑ and ŷ. `job_fraud` indexes into them. Add a parameter `gamma` (devnet: 1).
- **`node.rs`.** The server encodes C after the product and keeps C (parity is recomputable). Auditors sample from both families.

**Stage 2:** instant mode (beacon-chosen rows in JobOpen) for n ≤ 512, plus fast pay, slow slash (§11.5).

**Stage 3 (replaces §7's Stage 3):** audit-to-serve (§11.4) with λ_a = 12 and q = 4 per family. Liquid receipt pay (§6.3) only for validators below the deterrence threshold.

**Still open:** benchmarks of encoding and hashing on GPU and CPU, which decide γ and the field. Also bulk delivery (§9, item 1).

---

## Appendix A: parameter sets used above

| | Devnet (proposed) | Design scale (illustrative) |
|---|---|---|
| n | 512 (sim tests: 128) | 4096 |
| p | 2^61 − 1 | 2^61 − 1 |
| Bond S_b | 1·F | ≥ S* for the chosen π_j (§6.1) |
| open_timeout_blocks | 75 | about one checkpoint after the challenge |
| fraud_window_blocks | 150 (one orbit) | long enough to fetch C (64 MiB) plus DA rounds; minutes, not seconds |
| λ_a, q | 12, n/8 | 12, n/8, on a fraction π_j of jobs |
| p_d (audits only, α = 1/3, single bad row) | 0.61 | 0.61·π_j |
| Bond split | 50% challenger, 25% poster, 25% burned | same |

---

## Appendix B: experiments that were run

**Environment.**
- Scripts in `/private/tmp/claude-501/verified-jobs/exp/` (scratch, outside the repo).
- `nice -n 19`, single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1`), numpy, `python3 -I`.
- Each run took under 10 s. No GPU, cargo or benchmark was used.

**E1 (`e1_freivalds.py`).**
- Setup: A and B uniform in [−64, 63], C = AB exact in int64, p = 2^31 − 1.
- Per trial: one entry of C is changed by ±δ, δ uniform in [1, 2^31). r is drawn uniform in F_p, and z = Br and y = Az are formed honestly. The script counts failing rows of C·r vs y, and repeats the check with r ∈ {0,1}^n.
- Output:
  ```
  {'n': 64,  'trials': 2000, 'honest_pass': True, 'caught_Fp': 2000, 'caught_01': 996, 'exactly_one_row_fails': 2000}
  {'n': 256, 'trials': 300,  'honest_pass': True, 'caught_Fp': 300,  'caught_01': 149, 'exactly_one_row_fails': 300}
  ```

**E2 (`e2_shift.py`), n = 96, p = 2^31 − 1, Gaussian elimination mod p.**
- (a) Twenty single-entry D: solving A·Δ = D·r always gave a fully dense Δ.
- (b) D = A_{:,5}·dᵀ with Δ = (d·r)·e_5.
- Output:
  ```
  (a) n=96: failing E_B rows when all E_C rows are made to pass: min 96 max 96 of 96
  (b) wrong input row: failing E_B rows 1, failing E_C rows 0, wrong entries of C 7980
  ```

**E3 (`e3_sampling.py`).**
- n = 4096 and 20,000 trials per row. Honest seats are Poisson((1−α)λ_a), and each samples q rows uniformly with replacement.
- Output: the table under Lemma 5.

**E4 (`e4_costs.py`).**
- Pure arithmetic, the source of every figure labelled cost-model estimate in §3.3, §4.2 and §6.1.
- Sample counts use q = ln(1/(1−p_d))·(number of units) for one bad unit, and q = ln(100)/(−ln(1−ε)) for an ε fraction.
- Row-claim bytes count one row of B and one of C plus two paths per sample.

**E5 (`e5_erc.py`): encoded row claims, exact arithmetic.**
- Setup: Python integers mod p = 2^31 − 1, n = 24, γ ∈ {1, 1/4}, evaluation points 1..m.
- Encoding: parity is computed by a Lagrange matrix over the n systematic points. Repair erasure-decodes from the first n passing rows.
- Strategies and output: the table in §11.1. All three trials gave identical counts, except "wrong z entry" at γ = 1/4, which gave 30, 29 and 30 failing Ĉ rows.

**E6 (`e6_erc_costs.py`).**
- (a) The exact grinding series Σ_j s^j(1−s)(1 − (1−π)^{2^j}) against the bound (1−s)/(1−2s)·π. The bound held in all 12 cases (s ∈ {0.2, 1/3, 0.45}); at s = 0.45 it is loose by up to 1.5×.
- (b) The ERC cost model of §11.1–§11.2. Per sample, it counts one average row of each family plus two paths: systematic rows are i32 for C and i8 for B, parity rows 8 or 4 bytes per entry.
- (c) Ratios of the M0 overheads in §11.3.

**E7 (`e7_seats.py`).**
- p_d = 1 − exp(−(1−α)λ_a·(1 − (1−d)^q)), with d = 1/2 for γ = 1 and d = 1/5 for γ = 1/4.
- Audit traffic is λ_a·q times E6's bytes per sample.
- Output: the seat table in §11.1.
