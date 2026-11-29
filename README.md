# Pulsar

Research prototype of a low-latency L1 secured by useful GPU work (matrix multiplication).
Local only: no token, no testnet, no mainnet, no real funds or keys.

Two limits matter most:

- **Slice-ticket security is unproven.** It rests on the assumption that a slice ticket cannot be
  produced much more cheaply than by doing the multiply. No attack we tried on the final layout beat
  honest work, but there is no reduction to a known hardness assumption (`docs/m0-verdict.md`,
  `research/hardness.md`).
- **The jury's zero-knowledge seal proof is a stub.** A single devnet-wide trusted attester key
  checks the private witness and signs in its place (`crates/pulsar-node/src/jury.rs`,
  `crates/pulsar-node/src/params.rs`, `attester()`). It models a sound proof; it is not one.

| Path | What |
|---|---|
| `crates/pulsar-core` | Slice-ticket puzzle: noise, commitments, slices, folds, verifier; `telescoped` (Construction T, the mined correction) |
| `crates/pulsar-metal` | Metal GPU miner for Apple Silicon (`m0_gpu` benchmark) |
| `crates/pulsar-crypto` | BLS signatures/VRF (blst), Pedersen line commitments with double-vote unmasking |
| `crates/pulsar-node` | Node state machine, simulator, multi-process devnet, light client, benches, attack sims (feature `metal`: GPU mining in the devnet) |
| `experiments/m0` | Hardness attacks on slice tickets (numpy + Accelerate) |
| `experiments/lgm` | Tests of LGM-1, a related model; saved outputs only, not rerunnable from this repo (see below) |
| `docs/m0-verdict.md` | Phase 1: GPU kernel, verification cost, attacks, verdict |
| `docs/phase2-mvp.md` | Phase 2: devnet, what's real vs stubbed, benchmarks vs targets |
| `docs/phase3-attacks.md` | Phase 3: attack simulations |
| `research/` | Research notes: slice hardness, verified jobs (row-claim Freivalds), the usefulness gap (floor theorem, Construction T, NVIDIA) |
| `paper/` | Whitepaper template and `build.py`, which fills every number from `docs/results/` |
| `site/` | Landing page: `src/` (page, JS port of the ticket verifier, vendored noble-hashes BLAKE3) and `build.py` |

Every number in `docs/` comes from a run in this repo; raw outputs are in `docs/results/`.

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

The landing page verifies a real design-size job ticket (the kind that carries its inputs) in
the browser. `site/src/verify.js` is a line-for-line port of the Rust verifier for that kind;
`dump_ticket` prints every intermediate value so the two can be cross-checked. Mined tickets on
beacon inputs (156 bytes) and routed jobs' correction tickets (153 bytes) are verified in Rust
only.

## LGM experiments

`experiments/lgm/` holds tests of LGM-1, a related research model of group opinions and taste (one
test measures Pulsar-style noise-masked int8 GEMM cost at its layer shapes). They cannot be rerun from this repo alone: most scripts read data files (`$LGM_DATA`,
for example `general/rows*.jsonl`, `opinionqa/rooms.jsonl`, `general/people_*.jsonl`) and trained
adapters that are not committed here. The model, its data build and its own results live at
https://github.com/nikshepsvn/lgm-1. The JSON files in `experiments/lgm/results/` are the saved
outputs of the runs. The whitepaper and `docs/` do not use them. See `experiments/lgm/README.md`.

## Licence

MIT, see `LICENSE`.
