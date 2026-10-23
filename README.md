# Pulsar

Research prototype of a low-latency L1 secured by useful GPU work (matrix multiplication).
Local only: no token, no testnet, no mainnet, no real funds or keys.

- `crates/pulsar-core` — slice-ticket puzzle: noise, commitments, slices, folds, verifier.
- `crates/pulsar-metal` — Metal GPU miner for Apple Silicon.
- `experiments/m0` — hardness attacks on slice tickets.
- `docs/m0-verdict.md` — M0 results and verdict.

Every number in `docs/` comes from a run in this repo; raw outputs are in `docs/results/`.
