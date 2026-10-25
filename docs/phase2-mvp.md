# Phase 2: MVP devnet and benchmarks

Every number below comes from a run in this repo. Raw outputs are in `docs/results/`, all from
one run of `scripts/reproduce.sh` on commit `c3818ea` (recorded in `docs/results/COMMIT`), except where a
file says otherwise.
Labels: **measured** (real processes on this machine), **simulated** (the real node state machine
in virtual time, network only), **target** (design goal), **stub** (simplified, see the table).

Machine: MacBook Air M3 (Mac15,12, fanless), 8 CPU cores, 10-core GPU, 24 GB, macOS 26.5.1.

## What runs

`cargo test --workspace --release` passes **67 tests, 0 failures**:

| Area | Tests |
|---|---|
| Slice tickets (core), including the claimed fold | 14 |
| Construction T and fallback tickets (limb layers sum to A·B, the known-product floor, regenerated inputs, forged and misattributed correction tickets) | 6 |
| BLS and line crypto | 3 |
| Sloth VDF (step inverts, field arithmetic, outputs verify, tampering fails) | 3 |
| Metal GPU miner, including Construction T against the reference | 4 |
| Jury lottery and seals | 3 |
| Freivalds row checks | 1 |
| Adversarial scenarios: equivocation, juror double vote, silent node, routed jobs, message loss, wrong product, unworked ticket, routed jobs mined with job-bound correction tickets | 8 |
| End-to-end happy path | 1 |
| Light client | 1 |
| Beacon: VDF of older VRFs, wrong-VRF proposals, one post check per validator, junk posts can't use up a block's check | 4 |
| Ledger timing: frozen committees, routing and refunds, slashes, leader benches, capability routing, declaration delay and queue, input checked at posting | 9 |
| Vote checking, early nullify, adaptive timeouts | 5 |
| Verified jobs: payment, fraud proof, audit rows, forfeit, malformed sketch | 5 |

The devnet launcher (`pulsar-devnet`) starts N separate node processes. They talk over a TCP mesh
on localhost, where each link holds frames for an emulated one-way WAN delay. Each node:

- **Runs Simplex-style BFT weighted by gravity.** A leader proposes; the block is notarized
  after 2 hops and final after 3; a stalled view times out and is nullified.
- **Keeps faulty leaders cheap.** None of these rules is needed for safety:
  - a view is nullified as soon as the checked notarize votes leave every block short of a
    quorum, so an equivocating leader's view ends in about two hops;
  - the ledger benches leaders whose views were skipped, and the slashed. Benches are fixed per
    checkpoint with one checkpoint of lag, and each repeat episode doubles them, as in DiemBFT
    v4's leader reputation;
  - the timeout doubles (up to 8×) when a view a node voted for fails right after another
    failed view, and shrinks 10% per notarized view.
- **Applies finalized blocks to a deterministic ledger.** The ledger covers:
  - accounts;
  - gravity that vests linearly;
  - real slice tickets, mined on a background thread and verified on receipt;
  - routed jobs;
  - seals;
  - slashing on evidence.
- **Starts each orbit (the slow clock) on schedule.** The first finalized block of orbit k fixes
  beacon(k+1) and the ticket target, and freezes committee(k+2), so tickets mined up to orbit k−1
  decide who votes in k+2. A slash removes the validator from frozen committees not yet in use.
- **Draws randomness from every block, through a VDF.** Each header carries its proposer's BLS
  VRF on (orbit, view, beacon), checked before voting. The VRFs of every finalized block of orbit
  k−2 become the input of a Sloth VDF when orbit k−1 starts; a node evaluates it (2^22 steps,
  nodes taking turns) and posts the output, signed, during orbit k−1; every node checks it
  (at most once per validator and orbit, at most once per block), and
  beacon(k+1) is fixed from it when orbit k starts. Withholding leaders can't evaluate it in
  time to choose; if no output was posted for an orbit, a deterministic fallback keeps the chain
  live. Jobs are routed on the checkpoint beat, two
  checkpoints after posting, by a running hash of block VRFs that must include half a checkpoint
  of blocks after the job. A job goes only to a validator that declared its model; declarations
  take effect two checkpoints after inclusion and queue, so the leader before a routing beat
  can't steer its own eligibility. A job's input is checked against its root when it is posted.
- **Checks votes optimistically.** Votes are tallied first and a quorum is checked as one BLS
  aggregate; a failed aggregate falls back to per-vote checks, and conflicting votes are checked
  at once.
- **Mines routed jobs and proves them.** The server mines the job's multiply like any work: its
  main chunks and Construction T's correction layers win tickets, and the exact product C = A·B
  left in the accumulator (one telescoped GPU pass in the devnet) is what it commits to, by a
  Merkle root over its rows, locking a bond. At a later beat the ledger draws a challenge r from block VRFs.
  The server then posts z = B·r and y = A·z over F_p (p = 2^61 − 1) with eight audit rows the
  challenge picked. Validators check these against the public inputs. During a fraud window,
  anyone holding C can post one row with C_i·r ≠ y_i: the poster is refunded and takes half the
  bond, and the server is slashed (`research/verified-jobs.md`). The bounty goes to the poster,
  not the submitter, because a broadcast proof could otherwise be copied by whoever includes it.
- **Seals and votes as a juror.** It draws dark-jury seats with a BLS VRF weighted by gravity,
  posts seals, and votes once per seat with one point on a Pedersen-committed line. Two votes from
  one seat unmask the juror and slash it.
- **Signs handoffs.** It signs the next committee's digest (Merkle root of members, summed key,
  total weight) plus the previous orbit's ticket root, rebuilds the certificate as signatures
  arrive, and serves a light-client endpoint.
- **Mines fallback inputs when no job is routed.** Fallback inputs expand from (beacon, miner,
  nonce), A by rows and B by columns, and the ledger only accepts tickets whose inputs are those
  or a job routed to the miner. A fallback ticket carries no inputs (156 bytes): the verifier
  regenerates the blocks it needs. Fallback mining produces nothing useful, so it wins main
  tickets only.
- **Tickets a routed job's correction (Construction T).** The correction is four int8 limb
  layers. Their tickets (153 bytes) name the job's input roots and input seed and are accepted
  only while the job is live and routed to the miner. Validators check them against the job's
  inputs, which they keep while the job is live; light clients regenerate the input from its
  seed and check its root. Limited to jobs because narrow-multiplier hardware could compute
  limb layers below a main chunk's cost, and on fallback inputs anyone could farm them.
- **Mines on the GPU** with `--miner metal` (the `metal` feature): fallback rounds score main
  chunks only, and a routed job runs the M0 kernel's telescoped pipeline.

## What is real and what is stubbed

| Component | Status |
|---|---|
| BLS signatures, aggregation, VRF lottery (blst) | real |
| Pedersen line commitments, opening checks, double-vote unmasking (Ristretto) | real |
| Slice-ticket mining (Metal GPU with `--miner metal`, or CPU; n = 512) and verification | real |
| Gravity vesting, slashing on equivocation and juror double votes | real |
| Orbit beacon: every block's VRF through a Sloth VDF (2^22 steps), posted by a node and checked by all; committees frozen before it can be known | real; sequentiality conjectured; a deterministic fallback if no output is posted for an orbit |
| Job routing on the checkpoint beat by later block VRFs, fee burn, job-to-ticket binding | real; withholding bound in Phase 3 |
| Capability routing: model declarations (delayed two checkpoints, queued), refunds for jobs nobody serves, routing bench for lapsing servers, input checked at posting | real |
| Routed jobs mined like any work, product committed from the mining pass | real (GPU in devnets, CPU in simulation) |
| Light client: committee digests, handoffs, finality certificates, inclusion proofs, historical ticket sampling | real |
| Leader reputation, early nullify, adaptive timeouts | real (liveness only; safety does not depend on them) |
| **Seal zero-knowledge proof** | **stub**: a trusted attester checks the private witness (VRF proof, seat count, identity, line) and signs. The attester key is shared across the devnet, so this models a sound proof but is not one. |
| Verified matrix jobs (row-claim Freivalds): commit to C = A·B by rows, VRF challenge, sketch, audit rows, fraud proofs, bond | real; users fetch C straight from the server (delivery and fair exchange are not modelled) |
| Construction T on chain: four int8 limb layers, ticketed for routed jobs only | real |
| **Job inputs for verifiers of correction tickets** | **stub**: regenerated from the job's seed; a deployment needs data availability |
| **Input provenance** | **stub**: job inputs are public, regenerated from a seed. Nothing checks that an input came from a real forward pass (a TOPLOC-style replay check would). |
| Threshold beacon and DKG | not implemented; the VDF covers withholding bias, and committee digests make handoffs constant-size |
| Validator registry | fixed at genesis; no joins, no delegation, no committee cap |
| Jury vote transport | direct broadcast; no relays or mixnet (see the Phase 3 deanonymization study) |
| Network | one machine with emulated delay; message loss only in the simulator; no real WAN |
| Persistence, state sync, smart contracts | not implemented (in-memory; transfers and jobs only) |

## Targets

### Finality, about 0.4 s (target)

| Setup | p50 | p90 | p99 | Kind |
|---|---|---|---|---|
| Devnet, 7 nodes, 5 regions + 10 ms jitter, GPU mining | **201 ms** | 227 ms | 237 ms | measured |
| Devnet, 13 nodes, 5 regions + 10 ms jitter, GPU mining | **230 ms** | 279 ms | 300 ms | measured, load-sensitive (below) |
| Sim, 7 nodes, 50 ms constant | 150 ms | 150 ms | 150 ms | simulated |
| Sim, 7 nodes, uniform 40–150 ms | 295 ms | 324 ms | 345 ms | simulated |
| Sim, 7 nodes, 5 regions | 185 ms | 211 ms | 221 ms | simulated |
| Sim, 13 nodes, 5 regions | 218 ms | 265 ms | 285 ms | simulated |
| Sim, 19 nodes, 5 regions | 252 ms | 285 ms | 307 ms | simulated |
| Sim, 7 nodes, 5 regions, 5% message loss | 197 ms | 242 ms | 293 ms | simulated |
| Sim, 13 nodes, 5 regions, 5% message loss | 230 ms | 277 ms | 313 ms | simulated |

Finality here is proposal to finalized, at every node, for every block. The 5-region delays
are an input assumption, roughly half of typical public inter-region round-trip times; see
`net::REGION_ONE_WAY_MS`.

- **The 0.4 s target is met at every size tested,** at the median and at p99, by both devnets
  and every simulated network.
- **The 13-node devnet's tail depends on machine load, not on this code.** 13 node processes,
  their miners and BLS checks share 8 cores, so other work on the laptop stretches the tail.
  - This run's 13-node p99 was 300 ms, with no nullified views, on a quiet machine (other
    processes about 15% CPU). An earlier run under about 200% had a p99 of 793 ms and 26
    nullified views.
  - An interleaved A/B of 13-node devnets against `c94184c`, the code before this session's
    liveness, job and ticket changes (three rounds each, `docs/results/ab_13node_load.json`), ran
    while other processes used about 410% CPU. The old code averaged 0.38 of a core per node and
    a finality p99 of 1,553 ms; the new code 0.36 and 1,155 ms. That is no regression, just a
    noisy machine.
  - In the earlier committed run on a quieter machine (`976425d`), the 13-node p99 was 429 ms.
    The simulator, which has no CPU contention, gives 285 ms.
- **Optimistic vote checking:** an interleaved A/B of 13-node devnets on a quiet machine
  (`scripts/ab_vote_check.sh`, two runs per side) moved each node's state-machine CPU from 0.43
  to 0.07 of a core and finality p99 from 443 to 338 ms (measured).
- **Mining load:** with `--miner metal`, each node's miner thread used under 1% of a core and its
  state machine about 6% (devnet ticket size, n = 512).
- **Useful work won tickets:** routed jobs' multiplies won 8 main and 22 correction tickets beside
  237 fallback tickets (7 nodes), and 15 and 47 beside 338 (13 nodes).
- **Other latencies:** transaction submit-to-final was p50 333 ms (7 nodes) and 370 ms
  (13 nodes). Dark finality, the jury seal on a checkpoint, was p50 425 ms (7 nodes) and
  487 ms (13 nodes).
- **Health:** zero height disagreements across nodes. Every routed job was either paid or still
  inside its check window when the run ended: 46 of 47 paid (7 nodes) and 86 of 92 paid
  (13 nodes), none failed, refunded or forfeited. Each committed product is the one the server's
  own mining pass produced.

### Ticket verification cost (target about 1 ms, about 32 KB)

One CPU core, quiet machine, 1,000 tickets per row (`bench_verify.json`), t = 64, r = 256,
s = 288:

| Params | Ticket | Bytes | p50 | p90 | p99 |
|---|---|---|---|---|---|
| design (n = 4096) | job (inputs opened) | 33,566 | 199 µs | 202 µs | 207 µs |
| design (n = 4096) | mined on beacon inputs (regenerated) | 156 | 242 µs | 243 µs | 253 µs |
| design (n = 4096) | job's correction layer | 153 | 699 µs | 760 µs | 824 µs |
| devnet (n = 512) | job | 33,182 | 196 µs | 199 µs | 205 µs |
| devnet (n = 512) | mined on beacon inputs | 156 | 242 µs | 243 µs | 252 µs |
| devnet (n = 512) | job's correction layer | 153 | 169 µs | 170 µs | 175 µs |

- **Every kind meets the 1 ms target.** A mined ticket costs about 20% more CPU than a job's,
  for expanding 32 KB of input from BLAKE3 instead of reading it, and is 215 times smaller.
- **Correction tickets grow with n:** the verifier recomputes whole rows of X₁ or columns of W₂
  from the job's inputs, which validators keep while the job is live, because the sparse factors
  gather across all n columns. Correction is 4s/(n + 4s) of a job's ticketed multiply-adds (22%
  at n = 4096).
- **Light-client samples** of historical tickets in the devnets were 316–412 bytes on the wire
  with their Merkle path, against 33.4 KB before. Checks took 260–267 µs (7 nodes) and
  333–398 µs (13 nodes); the one job correction ticket sampled took 964 µs, since the client
  regenerates the job's input and checks its root.

### Light client, about 3 MB a year (target)

A handoff names the next committee by a constant-size digest (Merkle root of its members, their
summed BLS key, total weight, size) and carries one aggregate signature. A member who did not
sign is listed with its Merkle path, and the client subtracts its key. Sizes are measured with
real BLS aggregates; per-year figures assume one-hour orbits.

| Committee | All signed | One absent | Every orbit, all signed | Every orbit, one absent | Previous format (explicit list) |
|---|---|---|---|---|---|
| 4 | 236 B | 370 B | 2.07 MB/yr | 3.24 MB/yr | 385 B, 3.37 MB/yr |
| 7 | 236 B | 402 B | 2.07 MB/yr | 3.52 MB/yr | 559 B, 4.90 MB/yr |
| 16 | 236 B | 434 B | 2.07 MB/yr | 3.80 MB/yr | 1,082 B, 9.48 MB/yr |
| 50 | 236 B | 498 B | 2.07 MB/yr | 4.37 MB/yr | 3,059 B, 26.82 MB/yr |
| 150 | 236 B | 562 B | 2.07 MB/yr | 4.93 MB/yr | 8,871 B, 77.76 MB/yr |
| 1,000 | 236 B | 626 B | 2.07 MB/yr | 5.49 MB/yr | 58,277 B, 510.86 MB/yr |

- **Verdict: target met with full participation, at any committee size.** A phone that checks
  every hourly handoff downloads 2.07 MB a year when every member signs, without a threshold key
  or DKG.
- **Each absent signer costs a Merkle path and a key.** One absent member per handoff takes the
  same phone to 3.2–5.5 MB a year, above target. Ten absent in a 1,000-member committee:
  4,136 B per handoff, 36.3 MB a year. Inactive validators therefore cost light clients, which
  argues for an inactivity leak.
- **Devnet light-client probes (measured):**
  - followed 6 of 6 (7 nodes) and 5 of 5 (13 nodes) handoffs, at 236 B each, every member
    signing;
  - verified a finality certificate and a payment's Merkle inclusion;
  - checked one historical slice ticket from every closed orbit.

## Reproduce

```sh
cargo test --workspace --release
./scripts/reproduce.sh            # everything below, one job at a time, into docs/results
# or piecemeal:
cargo build --release -p pulsar-node --bins
./target/release/pulsar-devnet --n 7 --duration-s 150 --latency regions:10 --out-dir docs/results/devnet_n7_regions
./target/release/pulsar-bench verify  --out docs/results/bench_verify.json
./target/release/pulsar-bench handoff --out docs/results/bench_handoff.json
./target/release/pulsar-bench sim     --out docs/results/bench_sim.json
```
