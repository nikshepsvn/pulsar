# Phase 2: MVP devnet and benchmarks

Every number below comes from a run in this repo. Raw outputs are in `docs/results/`, all from
one run of `scripts/reproduce.sh` on commit `976425d` (recorded in `docs/results/COMMIT`).
Labels: **measured** (real processes on this machine), **simulated** (the real node state machine
in virtual time, network only), **target** (design goal), **stub** (simplified, see the table).

Machine: MacBook Air M3 (Mac15,12, fanless), 8 CPU cores, 10-core GPU, 24 GB, macOS 26.5.1.

## What runs

`cargo test --workspace --release` passes **27 tests, 0 failures**:

| Area | Tests |
|---|---|
| Slice tickets (core) | 13 |
| BLS and line crypto | 3 |
| Metal GPU miner | 2 |
| Jury lottery and seals | 3 |
| Adversarial scenarios: equivocation, juror double vote, silent node, routed jobs | 4 |
| End-to-end happy path | 1 |
| Light client | 1 |

The devnet launcher (`pulsar-devnet`) starts N separate node processes. They talk over a TCP mesh
on localhost, where each link holds frames for an emulated one-way WAN delay. Each node:

- **Runs Simplex-style BFT weighted by gravity.** A leader proposes; the block is notarized
  after 2 hops and final after 3; a stalled view times out and is nullified.
- **Applies finalized blocks to a deterministic ledger.** The ledger covers:
  - accounts;
  - gravity that vests linearly;
  - real slice tickets, mined on a background thread and verified on receipt;
  - routed jobs;
  - seals;
  - slashing on evidence.
- **Starts each orbit (the slow clock) on schedule.** The first finalized block of orbit k fixes
  beacon(k+1), committee(k+1) and the ticket target, so tickets mined in orbit k−1 decide who
  votes in k+1.
- **Seals and votes as a juror.** It draws dark-jury seats with a BLS VRF weighted by gravity,
  posts seals, and votes once per seat with one point on a Pedersen-committed line. Two votes from
  one seat unmask the juror and slash it.
- **Signs handoffs.** It signs the next committee plus the previous orbit's ticket root, and
  serves a light-client endpoint.

## What is real and what is stubbed

| Component | Status |
|---|---|
| BLS signatures, aggregation, VRF lottery (blst) | real |
| Pedersen line commitments, opening checks, double-vote unmasking (Ristretto) | real |
| Slice-ticket mining (CPU, n = 512) and verification | real |
| Gravity vesting, slashing on equivocation and juror double votes | real |
| Job routing by beacon, fee burn, job-to-ticket commitment binding | real |
| Light client: handoffs, finality certificates, inclusion proofs, historical ticket sampling | real |
| **Seal zero-knowledge proof** | **stub**: a trusted attester checks the private witness (VRF proof, seat count, identity, line) and signs. The attester key is shared across the devnet, so this models a sound proof but is not one. |
| **Orbit beacon** | **stub**: a hash chain over finalized blocks, which the trigger block's leader could bias. Production would use a threshold signature. |
| **Inference replay check** | **stub**: job inputs are public, regenerated from a seed. The chain checks that the server's slice multiplies the whitelisted model's committed weights by the job's committed input. It does not check that the input came from a real forward pass. |
| Threshold keys and DKG | not implemented; handoffs carry explicit committee lists |
| Validator registry | fixed at genesis; no joins, no delegation, no committee cap |
| GPU mining in the devnet | not used; the devnet mines on the CPU. The Metal miner is benchmarked separately in M0. |
| Jury vote transport | direct broadcast; no relays or mixnet (see the Phase 3 deanonymization study) |
| Network | one machine with emulated delay; no packet loss, no real WAN |
| Persistence, state sync, smart contracts | not implemented (in-memory; transfers and jobs only) |

## Targets

### Finality, about 0.4 s (target)

| Setup | p50 | p90 | p99 | Kind |
|---|---|---|---|---|
| Devnet, 7 nodes, 5 regions + 10 ms jitter | **199 ms** | 225 ms | 235 ms | measured |
| Devnet, 13 nodes, 5 regions + 10 ms jitter | **244 ms** | 309 ms | 429 ms | measured |
| Sim, 7 nodes, 50 ms constant | 150 ms | 150 ms | 150 ms | simulated |
| Sim, 7 nodes, uniform 40–150 ms | 294 ms | 326 ms | 348 ms | simulated |
| Sim, 7 nodes, 5 regions | 185 ms | 212 ms | 221 ms | simulated |
| Sim, 13 nodes, 5 regions | 217 ms | 265 ms | 285 ms | simulated |
| Sim, 19 nodes, 5 regions | 252 ms | 285 ms | 308 ms | simulated |

Finality here is proposal to finalized, at every node, for every block. The 5-region delays
are an input assumption, roughly half of typical public inter-region round-trip times; see
`net::REGION_ONE_WAY_MS`.

- **Median:** the 0.4 s target is met at every size tested.
- **13-node tail and run-to-run spread:** this run's p99 was 429 ms, just above target. The
  simulation with the same network and no compute gives a p99 of 285 ms, so the gap is CPU
  contention: 13 node processes, BLS checks and miners on one 8-core laptop. The 13-node median
  also moves with machine load: 254 ms (commit `f9e310b`), 309 ms (`e7c4233`), 351 ms (an
  uncommitted rerun on `e7c4233` while other processes were busy) and 244 ms here. The 7-node
  median has stayed between 198 and 205 ms.
- **Other latencies:** transaction submit-to-final was p50 327 ms (7 nodes) and 403 ms (13 nodes).
  Dark finality, the jury seal on a checkpoint, was p50 425 ms (7 nodes) and 519 ms (13 nodes).
- **Health:** zero height disagreements across nodes in every devnet run. Routed jobs settled:
  46 of 46 (7 nodes) and 84 of 84 (13 nodes).

### Ticket verification cost (target about 1 ms, about 32 KB)

| Params | Ticket bytes | p50 | p90 | p99 | Kind |
|---|---|---|---|---|---|
| devnet (n = 512) | 33,166 | 224 µs | 230 µs | 440 µs | measured, one core |
| design (n = 4096) | 33,550 | 226 µs | 236 µs | 243 µs | measured, one core |

Earlier runs measured the design-size median at 196 µs (machine idle) and 283 µs (right after the
GPU benchmarks, on this fanless laptop); every run is well under the 1 ms target. Light-client
samples of historical tickets in the devnets, including the Merkle check, took 211–226 µs
(7 nodes) and 485–602 µs (13 nodes, under load) each, at 33.3–33.4 KB on the wire.

### Light client, about 3 MB a year (target)

Handoffs with real BLS aggregates and explicit committee lists, one-hour orbits (measured sizes;
per-year figures are size × count):

| Committee | Handoff | Every orbit | Skip daily | Skip weekly |
|---|---|---|---|---|
| 4 | 385 B | 3.37 MB/yr | 0.23 MB/yr | 0.03 MB/yr |
| 7 | 559 B | 4.90 MB/yr | 0.36 MB/yr | 0.05 MB/yr |
| 16 | 1,082 B | 9.48 MB/yr | 0.74 MB/yr | 0.11 MB/yr |
| 50 | 3,059 B | 26.82 MB/yr | 2.18 MB/yr | 0.31 MB/yr |
| 150 | 8,871 B | 77.76 MB/yr | 6.42 MB/yr | 0.92 MB/yr |

- **Verdict: target met only with skipping, not as originally designed.** The blueprint's "a few
  hundred bytes per handoff" holds only if a handoff carries no committee list. That requires a
  threshold group key, which needs a DKG we did not build.
- **What explicit lists support:**
  - a phone following every orbit stays near 3 MB a year only with ~4 validators;
  - with daily skipping (Tendermint-style, ≥ 1/3 of the trusted committee's weight) it stays under
    3 MB a year up to ~50 validators;
  - with weekly skipping, up to 150 validators.
- **Devnet light-client probes (measured):**
  - followed 6 of 6 (7 nodes) and 5 of 5 (13 nodes) handoffs, at 559 B and 908 B each;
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
