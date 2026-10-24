# Pulsar

Research prototype of a low-latency L1 secured by useful GPU work (matrix multiplication).
Local only: no token, no testnet, no mainnet, no real funds or keys.

| Path | What |
|---|---|
| `crates/pulsar-core` | Slice-ticket puzzle: noise, commitments, slices, folds, verifier |
| `crates/pulsar-metal` | Metal GPU miner for Apple Silicon (`m0_gpu` benchmark) |
| `crates/pulsar-crypto` | BLS signatures/VRF (blst), Pedersen line commitments with double-vote unmasking |
| `crates/pulsar-node` | Node state machine, simulator, multi-process devnet, light client, benches, attack sims (feature `metal`: GPU mining in the devnet) |
| `experiments/m0` | Hardness attacks on slice tickets (numpy + Accelerate) |
| `docs/m0-verdict.md` | Phase 1: GPU kernel, verification cost, attacks, verdict |
| `docs/phase2-mvp.md` | Phase 2: devnet, what's real vs stubbed, benchmarks vs targets |
| `docs/phase3-attacks.md` | Phase 3: attack simulations |
| `paper/` | Whitepaper template and `build.py`, which fills every number from `docs/results/` |
| `site/` | Landing page: `src/` (page, JS port of the ticket verifier, vendored noble-hashes BLAKE3) and `build.py` |

Every number in `docs/` comes from a run in this repo; raw outputs are in `docs/results/`.

```sh
cargo test --workspace --release                       # 37 tests
cargo build --release -p pulsar-node --features metal --bins
./target/release/pulsar-devnet --n 7 --duration-s 150 --latency regions:10 --miner metal --out-dir runs/devnet
./target/release/pulsar-attacks consensus --out-dir runs
./scripts/reproduce.sh                                 # every benchmark and attack study into docs/results (~45 min)
./scripts/ab_vote_check.sh                             # interleaved A/B: optimistic vs one-by-one vote checks
./scripts/ab_fused_correction.sh                       # interleaved A/B: fused vs two-pass GPU noise correction
python3 paper/build.py                                 # paper/whitepaper.html
cargo run --release -p pulsar-core --example dump_ticket > site/ticket.json
python3 site/build.py --whitepaper <url> --blueprint <url>   # site/dist/ (needs npx for esbuild)
```

The landing page verifies a real design-size ticket in the browser. `site/src/verify.js` is a
line-for-line port of the Rust verifier; `dump_ticket` prints every intermediate value so the
two can be cross-checked.
