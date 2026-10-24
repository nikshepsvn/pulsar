# Phase 2: MVP devnet and benchmarks

Every number below comes from a run in this repo. Raw outputs are in `docs/results/`, all from
one run of `scripts/reproduce.sh` on commit `c3818ea` (recorded in `docs/results/COMMIT`), except where a
file says otherwise.
Labels: **measured** (real processes on this machine), **simulated** (the real node state machine
in virtual time, network only), **target** (design goal), **stub** (simplified, see the table).

Machine: MacBook Air M3 (Mac15,12, fanless), 8 CPU cores, 10-core GPU, 24 GB, macOS 26.5.1.

## What runs

`cargo test --workspace --release` passes **62 tests, 0 failures**:

| Area | Tests |
|---|---|
| Slice tickets (core), including the claimed fold | 14 |
| Construction T and fallback tickets (layers sum to A·B, the known-product floor, regenerated inputs, forged and moved correction tickets) | 6 |
| BLS and line crypto | 3 |
| Metal GPU miner, including Construction T against the reference | 4 |
| Jury lottery and seals | 3 |
| Freivalds row checks | 1 |
| Adversarial scenarios: equivocation, juror double vote, silent node, routed jobs, message loss, wrong product, unworked ticket, chosen-input correction tickets | 8 |
| End-to-end happy path | 1 |
| Light client | 1 |
| Beacon | 2 |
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
- **Draws randomness from every block.** Each header carries its proposer's BLS VRF on (orbit,
  view, beacon), checked before voting. Beacon(k+1) mixes the VRFs of every finalized block of
  orbit k−1, after committee(k+1) was frozen. Jobs are routed on the checkpoint beat, two
  checkpoints after posting, by a running hash of block VRFs that must include half a checkpoint
  of blocks after the job. A job goes only to a validator that declared its model; declarations
  take effect two checkpoints after inclusion and queue, so the leader before a routing beat
  can't steer its own eligibility. A job's input is checked against its root when it is posted.
- **Checks votes optimistically.** Votes are tallied first and a quorum is checked as one BLS
  aggregate; a failed aggregate falls back to per-vote checks, and conflicting votes are checked
  at once.
- **Serves routed jobs and proves them.** The server computes C = A·B, commits a Merkle root
  over its rows and locks a bond. At a later beat the ledger draws a challenge r from block VRFs.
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
- **Mines the useful product's correction too (Construction T).** Fallback mining inputs
  expand from (beacon, miner, nonce), A by rows and B by columns, and the ledger only accepts
  tickets whose inputs are those or a job routed to the miner. A fallback ticket carries no
  inputs (156 bytes): the verifier regenerates the blocks it needs. Main chunks and both
  correction layers win tickets; correction tickets (89 bytes, fallback inputs only) are checked
  by regenerating the rows and columns the layer needs and recomputing it.
- **Mines on the GPU** with `--miner metal` (the `metal` feature), using the M0 kernel in its
  telescoped mode.

## What is real and what is stubbed

| Component | Status |
|---|---|
| BLS signatures, aggregation, VRF lottery (blst) | real |
| Pedersen line commitments, opening checks, double-vote unmasking (Ristretto) | real |
| Slice-ticket mining (Metal GPU with `--miner metal`, or CPU; n = 512) and verification | real |
| Gravity vesting, slashing on equivocation and juror double votes | real |
| Orbit beacon from every block's VRF; committees frozen before their beacon | real; the last leaders of an orbit can withhold blocks (about one bit each) |
| Job routing on the checkpoint beat by later block VRFs, fee burn, job-to-ticket binding | real; withholding bound in Phase 3 |
| Capability routing: model declarations (delayed two checkpoints, queued), refunds for jobs nobody serves, routing bench for lapsing servers, input checked at posting | real |
| Light client: committee digests, handoffs, finality certificates, inclusion proofs, historical ticket sampling | real |
| Leader reputation, early nullify, adaptive timeouts | real (liveness only; safety does not depend on them) |
| **Seal zero-knowledge proof** | **stub**: a trusted attester checks the private witness (VRF proof, seat count, identity, line) and signs. The attester key is shared across the devnet, so this models a sound proof but is not one. |
| Verified matrix jobs (row-claim Freivalds): commit to C = A·B by rows, VRF challenge, sketch, audit rows, fraud proofs, bond | real; users fetch C straight from the server (delivery and fair exchange are not modelled) |
| Construction T on chain: beacon-bound fallback inputs regenerated by the verifier, correction-layer tickets | real; a job's correction is computed but not ticketed |
| **Input provenance** | **stub**: job inputs are public, regenerated from a seed. Nothing checks that an input came from a real forward pass (a TOPLOC-style replay check would). |
| Threshold beacon and DKG | not implemented; committee digests make handoffs constant-size without them |
| Validator registry | fixed at genesis; no joins, no delegation, no committee cap |
| Jury vote transport | direct broadcast; no relays or mixnet (see the Phase 3 deanonymization study) |
| Network | one machine with emulated delay; message loss only in the simulator; no real WAN |
| Persistence, state sync, smart contracts | not implemented (in-memory; transfers and jobs only) |

## Targets

### Finality, about 0.4 s (target)

| Setup | p50 | p90 | p99 | Kind |
|---|---|---|---|---|
| Devnet, 7 nodes, 5 regions + 10 ms jitter, GPU mining | **200 ms** | 227 ms | 236 ms | measured |
| Devnet, 13 nodes, 5 regions + 10 ms jitter, GPU mining | **231 ms** | 279 ms | 300 ms | measured, load-sensitive (below) |
| Sim, 7 nodes, 50 ms constant | 150 ms | 150 ms | 150 ms | simulated |
| Sim, 7 nodes, uniform 40–150 ms | 296 ms | 327 ms | 353 ms | simulated |
| Sim, 7 nodes, 5 regions | 185 ms | 211 ms | 220 ms | simulated |
| Sim, 13 nodes, 5 regions | 219 ms | 266 ms | 285 ms | simulated |
| Sim, 19 nodes, 5 regions | 252 ms | 285 ms | 308 ms | simulated |
| Sim, 7 nodes, 5 regions, 5% message loss | 201 ms | 249 ms | 294 ms | simulated |
| Sim, 13 nodes, 5 regions, 5% message loss | 234 ms | 280 ms | 311 ms | simulated |

Finality here is proposal to finalized, at every node, for every block. The 5-region delays
are an input assumption, roughly half of typical public inter-region round-trip times; see
`net::REGION_ONE_WAY_MS`.

- **The 0.4 s target is met at every size tested,** at the median and at p99, by both devnets
  and every simulated network.
- **The 13-node devnet's tail depends on machine load, not on this code.** 13 node processes,
  their miners and BLS checks share 8 cores, so other work on the laptop stretches the tail.
  - This run's 13-node p99 was 300 ms, with no nullified views, while other processes used about
    280% CPU. An earlier run under about 200% had a p99 of 793 ms and 26 nullified views.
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
- **Other latencies:** transaction submit-to-final was p50 332 ms (7 nodes) and 375 ms
  (13 nodes). Dark finality, the jury seal on a checkpoint, was p50 431 ms (7 nodes) and
  485 ms (13 nodes).
- **Health:** zero height disagreements across nodes. Every routed job was either paid or still
  inside its check window when the run ended: 46 of 47 paid (7 nodes) and 86 of 92 paid
  (13 nodes), none failed, refunded or forfeited.

### Ticket verification cost (target about 1 ms, about 32 KB)

One CPU core, quiet machine, 1,000 tickets per row (`bench_verify.json`), t = 64, r = 256,
s = 288:

| Params | Ticket | Bytes | p50 | p90 | p99 |
|---|---|---|---|---|---|
| design (n = 4096) | job (inputs opened) | 33,566 | 202 µs | 208 µs | 221 µs |
| design (n = 4096) | mined on beacon inputs (regenerated) | 156 | 245 µs | 249 µs | 259 µs |
| design (n = 4096) | correction layer | 89 | 781 µs | 794 µs | 819 µs |
| devnet (n = 512) | job | 33,182 | 201 µs | 208 µs | 217 µs |
| devnet (n = 512) | mined on beacon inputs | 156 | 246 µs | 248 µs | 256 µs |
| devnet (n = 512) | correction layer | 89 | 192 µs | 197 µs | 208 µs |

- **Every kind meets the 1 ms target.** A mined ticket costs about 20% more CPU than a job's,
  for expanding 32 KB of input from BLAKE3 instead of reading it, and is 215 times smaller.
- **Correction tickets grow with n:** the verifier regenerates whole rows of A and columns of
  B′, because the sparse factors gather across all n columns. They are 2s/(n + 2s) of a job's
  multiply-adds (12% at n = 4096).
- **Light-client samples** of historical tickets in the devnets were 249–412 bytes on the wire
  with their Merkle path, against 33.4 KB before, and took 236–299 µs (7 nodes) and 208–392 µs
  (13 nodes) to check.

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
