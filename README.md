<p align="center">
  <img src="assets/readme/hero.png" width="100%" alt="Pulsar. 'Every pulse is a block': a trace of blocks the seven-node devnet finalized, at the times they finalized. A research blockchain secured by useful GPU work (matrix multiplication). Research prototype, local only, no token.">
</p>

<p align="center">
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-8fd3ff?style=flat-square&labelColor=10141b"></a>
  <img alt="Rust, with a Metal miner for Apple Silicon" src="https://img.shields.io/badge/Rust-Metal%20miner-8fd3ff?style=flat-square&logo=rust&logoColor=e9edf2&labelColor=10141b">
  <img alt="Status: research prototype, local only" src="https://img.shields.io/badge/status-research%20prototype%2C%20local%20only-a3adba?style=flat-square&labelColor=10141b">
</p>

# Pulsar

Pulsar is a research prototype of a low-latency L1 secured by useful GPU work (matrix
multiplication). GPUs mine *slice tickets* on a slow clock; accepted tickets grant *gravity*,
voting power that vests and cannot be transferred; a committee weighted by gravity finalizes
blocks on a fast clock, and a secret jury seals checkpoints. It is written in Rust, with a Metal
miner for Apple Silicon, and the results in `docs/` were produced on one laptop.
**Local only: no token, no testnet, no mainnet, no real funds or keys.**

## The two limits that matter most

- **Slice-ticket security is unproven.** It rests on the assumption that a slice ticket cannot be
  produced much more cheaply than by doing the multiply. No attack we tried on the final layout beat
  honest work, but there is no reduction to a known hardness assumption (`docs/m0-verdict.md`,
  `research/hardness.md`).
- **The jury's zero-knowledge seal proof is a stub.** A single devnet-wide trusted attester key
  checks the private witness and signs in its place (`crates/pulsar-node/src/jury.rs`,
  `crates/pulsar-node/src/params.rs`, `attester()`). It models a sound proof; it is not one.

<p align="center">
  <img src="assets/readme/claims.png" width="100%" alt="What is proven and what is not, four cards. MEASURED: 201 ms median finality on the seven-process devnet (docs/results/devnet_n7_regions/summary.json). SIMULATED: 0 safety violations in attack runs at or below a third of gravity (docs/results/attack_consensus.json). CONJECTURE, a limit: the cheapest attack found on the final layout costs 1.004 times honest work, but slice-ticket security rests on an unproven hardness assumption (docs/m0-verdict.md, research/hardness.md). STUB, a limit: one shared devnet attester key stands in for the jury's zero-knowledge seal proof (crates/pulsar-node/src/jury.rs, params.rs).">
</p>

Every claim in the whitepaper carries one of these labels: **measured** (real processes on our
machine), **simulated** (real code in virtual time, or a network model), **target** (design goal),
**conjecture** (believed, unproven) or **derived** (follows from a stated derivation). The full list
of what is real and what is stubbed is in [`docs/phase2-mvp.md`](docs/phase2-mvp.md#what-is-real-and-what-is-stubbed).

## How a block gets made and checked

<p align="center">
  <img src="assets/readme/architecture.png" width="100%" alt="Five stages, left to right. 1, GPU work (pulsar-metal): mines a noisy multiply; each slice of a chunk is folded and hashed. 2, slice ticket (pulsar-core): a slice whose hash falls below the target; a job's ticket carries its inputs, one mined on beacon inputs does not. 3, verify (pulsar-core): every node checks the claimed fold's hash and the openings, regenerates the noise and recomputes one slice. 4, consensus (pulsar-node): gravity-weighted Simplex BFT, notarized after 2 hops and final after 3. 5, dark jury (pulsar-node, jury): secret VRF seats seal each checkpoint; two votes from one seat unmask and slash the juror; its seal proof is a stub. Underneath: on the slow clock (orbit), accepted tickets grant gravity, and tickets mined up to orbit k-1 decide the committee of orbit k+2; on the fast clock (spin), gravity weights every vote and jury seat.">
</p>

The whitepaper describes each stage: slice tickets in §4, the two clocks and gravity in §5, spin
consensus in §6, the dark jury in §7. Routed jobs (§8) and the Starlight light client (§9) build
on the same pieces.

## Results

Every number in `docs/` comes from a run in this repo; raw outputs are in `docs/results/`. The
machine is a MacBook Air M3 (fanless). The charts below are drawn from those files by
`scripts/readme_figures.py`; the full tables, with their caveats, are in the docs each caption
names.

<p align="center">
  <img src="assets/readme/verify.png" width="100%" alt="Bar chart, measured: every ticket kind verifies in under 1 ms on one CPU core at the design size n = 4,096, 1,000 tickets per row. Median verify time: job ticket 199 µs (33,566 bytes), ticket mined on beacon inputs 242 µs (156 bytes), a job's correction layer 699 µs (153 bytes). Source: docs/results/bench_verify.json.">
</p>

Verification cost per ticket kind, from [`docs/phase2-mvp.md`](docs/phase2-mvp.md#ticket-verification-cost-target-about-1-ms-about-32-kb).

<p align="center">
  <img src="assets/readme/finality.png" width="100%" alt="Range chart, measured: blocks finalize in 201 ms at the median on the seven-process devnet with five emulated regions, p99 237 ms, against a 0.4 s target. Notarized p50 126 ms, transaction submit-to-final p50 333 ms, dark finality (jury seal) p50 425 ms. Source: docs/results/devnet_n7_regions/summary.json.">
</p>

Latency on the seven-process devnet. The 13-node devnet, the simulator and the load caveats are in
[`docs/phase2-mvp.md`](docs/phase2-mvp.md#finality-about-04-s-target).

<p align="center">
  <img src="assets/readme/vote-check.png" width="100%" alt="Bar chart, measured: in an interleaved A/B of 13-node devnets, optimistic vote checking moved each node's state-machine CPU from 0.43 to 0.07 of a core and finality p99 from 443 to 338 ms. Source: docs/results/ab_vote_check.json.">
</p>

Optimistic vote checking, an interleaved A/B (`scripts/ab_vote_check.sh`).

<p align="center">
  <img src="assets/readme/hardness-attacks.png" width="100%" alt="Bar chart, measured: multiply-adds each hardness attack needs relative to honest mining at n = 4,096. Broken: a linear fold sketch, zero-input attacks on random sparse noise layouts, and a sparse outer noise factor. On the final PermPath layout the cheapest attack found costs 1.004 times honest work; reusing work after the seed changes costs 2 times. Holding against these attacks is not a proof. Source: docs/results/m0_attacks_n4096.json.">
</p>

Hardness attacks on slice tickets, and what each one changed in the design, are in
[`docs/m0-verdict.md`](docs/m0-verdict.md#attacks).

<p align="center">
  <img src="assets/readme/attacks-consensus.png" width="100%" alt="Bar charts, simulated: no attack with a third of gravity or less broke consensus safety, whether the coalition equivocated, stayed silent, or equivocated while delaying messages between two network halves by 2 s. Bars show honest chain height against the all-honest baseline over 60 s. Safety broke only at 40% of gravity with network control, and the attackers were slashed. Source: docs/results/attack_consensus.json.">
</p>

<p align="center">
  <img src="assets/readme/attacks-jury.png" width="100%" alt="Bar chart, simulated: a juror coalition voting only for a fake checkpoint never got one certified. With 24 expected jury seats per checkpoint and a quorum of 16, the share of checkpoints honest jurors can seal alone falls from 0.963 with no attacker to 0.541 at a 33% attacker. Source: docs/results/attack_jury.json.">
</p>

Consensus and jury attacks, network deanonymization of jurors and faked demand are in
[`docs/phase3-attacks.md`](docs/phase3-attacks.md).

## What is in the repo

| Path | What |
|---|---|
| `crates/pulsar-core` | Slice-ticket puzzle: noise, commitments, slices, folds, verifier; `telescoped` (Construction T, the mined correction) |
| `crates/pulsar-metal` | Metal GPU miner for Apple Silicon (`m0_gpu` benchmark) |
| `crates/pulsar-crypto` | BLS signatures/VRF (blst), Pedersen line commitments with double-vote unmasking |
| `crates/pulsar-node` | Node state machine, simulator, multi-process devnet, light client, benches, attack sims (feature `metal`: GPU mining in the devnet) |
| `experiments/m0` | Hardness attacks on slice tickets (numpy + Accelerate) |
| `experiments/lgm` | Tests of LGM-1, a related model; saved outputs only, not rerunnable from this repo (see below) |
| `docs/` | Phase write-ups; raw results in `docs/results/` (see below) |
| `research/` | Research notes (see below) |
| `paper/` | Whitepaper template and `build.py`, which fills every number from `docs/results/` |
| `site/` | Landing page: `src/` (page, JS port of the ticket verifier, vendored noble-hashes BLAKE3) and `build.py` |
| `scripts/` | `reproduce.sh`, the interleaved A/B scripts, and `readme_figures.py` (this README's images) |

## Run it locally

```sh
cargo test --workspace --release                       # 67 tests
cargo build --release -p pulsar-node --features metal --bins
./target/release/pulsar-devnet --n 7 --duration-s 150 --latency regions:10 --miner metal --out-dir runs/devnet
./target/release/pulsar-attacks consensus --out-dir runs
./scripts/reproduce.sh                                 # every benchmark and attack study into docs/results (~45 min)
./scripts/ab_vote_check.sh                             # interleaved A/B: optimistic vs one-by-one vote checks
./scripts/ab_fused_correction.sh                       # interleaved A/B: fused vs two-pass GPU noise correction
./scripts/ab_liveness.sh                               # consensus attack study before/after the liveness rules
./target/release/m0_gpu --n 4096 --s 288 --telescoped 1   # Construction T vs pure mining on the GPU
python3 paper/build.py                                 # paper/whitepaper.html
cargo run --release -p pulsar-core --example dump_ticket > site/ticket.json
python3 site/build.py --whitepaper https://github.com/nikshepsvn/pulsar/tree/main/paper \
  --blueprint https://github.com/nikshepsvn/pulsar/tree/main/research   # site/dist/ (needs npx for esbuild)
```

The Metal miner needs Apple Silicon. Regenerate this README's images with
`python3 scripts/readme_figures.py` (needs `matplotlib` and `fonttools`; it downloads the
Newsreader font once into `~/.cache`).

## Whitepaper, research notes and the landing page

- **Whitepaper.** `python3 paper/build.py` writes `paper/whitepaper.html` from
  `paper/whitepaper.template.html`, filling every number from `docs/results/`. It fails loudly if
  any placeholder is left unfilled.
- **Phase write-ups** in `docs/`:
  - [`docs/m0-verdict.md`](docs/m0-verdict.md): Phase 1: GPU kernel, verification cost, attacks, verdict.
  - [`docs/phase2-mvp.md`](docs/phase2-mvp.md): Phase 2: devnet, what's real vs stubbed, benchmarks vs targets.
  - [`docs/phase3-attacks.md`](docs/phase3-attacks.md): Phase 3: attack simulations.
- **Research notes** in `research/`: slice hardness ([`hardness.md`](research/hardness.md)),
  verified jobs, row-claim Freivalds ([`verified-jobs.md`](research/verified-jobs.md)), and the
  usefulness gap: floor theorem, Construction T, NVIDIA ([`useful-gap.md`](research/useful-gap.md)).
- **Landing page.** The landing page verifies a real design-size job ticket (the kind that carries
  its inputs) in the browser. `site/src/verify.js` is a line-for-line port of the Rust verifier for
  that kind; `dump_ticket` prints every intermediate value so the two can be cross-checked. Mined
  tickets on beacon inputs (156 bytes) and routed jobs' correction tickets (153 bytes) are verified
  in Rust only.

## LGM experiments

`experiments/lgm/` holds tests of LGM-1, a related research model of group opinions and taste (one
test measures Pulsar-style noise-masked int8 GEMM cost at its layer shapes). They cannot be rerun
from this repo alone: most scripts read data files (`$LGM_DATA`, for example `general/rows*.jsonl`,
`opinionqa/rooms.jsonl`, `general/people_*.jsonl`) and trained adapters that are not committed
here. The model, its data build and its own results live at https://github.com/nikshepsvn/lgm-1.
The JSON files in `experiments/lgm/results/` are the saved outputs of the runs. The whitepaper and
`docs/` do not use them. See `experiments/lgm/README.md`.

## Citing

See [`CITATION.cff`](CITATION.cff), or use GitHub's "Cite this repository".

## Licence

MIT, see [`LICENSE`](LICENSE).
