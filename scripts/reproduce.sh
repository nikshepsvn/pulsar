#!/bin/sh
# Re-run every benchmark and attack study, one job at a time, at low priority.
# Writes to docs/results/. Takes roughly 45 minutes on a MacBook Air M3. GPU numbers need a
# quiet GPU: compare min_of_samples with the medians in m0_gpu_*.json to judge a run.
set -e
cd "$(dirname "$0")/.."
R=docs/results
# Tests first: they rebuild the binaries without the GPU miner, so the feature build follows.
nice -n 10 cargo test --workspace --release 2>&1 | grep -E "^test result" | awk '{p+=$4; f+=$6} END {print p" passed, "f" failed"}' > $R/tests_run.txt
nice -n 10 cargo build --release -p pulsar-metal --bins
# Devnet nodes mine on the GPU (Metal); the CPU path stays available with --miner cpu.
nice -n 10 cargo build --release -p pulsar-node --features metal --bins
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "M0 GPU n=4096";  nice -n 10 ./target/release/m0_gpu --n 4096 --iters 8 --verify 300 --out $R/m0_gpu_n4096.json > /dev/null
log "M0 GPU n=8192";  nice -n 10 ./target/release/m0_gpu --n 8192 --iters 8 --verify 300 --out $R/m0_gpu_n8192.json > /dev/null
log "bench verify";   nice -n 10 ./target/release/pulsar-bench verify  --out $R/bench_verify.json > /dev/null
log "bench handoff";  nice -n 10 ./target/release/pulsar-bench handoff --out $R/bench_handoff.json > /dev/null
log "bench sim";      nice -n 10 ./target/release/pulsar-bench sim     --out $R/bench_sim.json > /dev/null
log "bench vdf";      nice -n 10 ./target/release/pulsar-bench vdf     --out $R/bench_vdf.json > /dev/null
log "devnet n=7";     nice -n 10 ./target/release/pulsar-devnet --n 7  --duration-s 150 --latency regions:10 --base-port 47700 --miner metal --out-dir $R/devnet_n7_regions > /dev/null
log "devnet n=13";    nice -n 10 ./target/release/pulsar-devnet --n 13 --duration-s 150 --latency regions:10 --base-port 47800 --miner metal --out-dir $R/devnet_n13_regions > /dev/null
log "attacks consensus"; nice -n 10 ./target/release/pulsar-attacks consensus --duration-ms 60000 --out-dir $R > /dev/null
log "attacks jury";      nice -n 10 ./target/release/pulsar-attacks jury --duration-ms 60000 --out-dir $R > /dev/null
log "attacks deanon";    nice -n 10 ./target/release/pulsar-attacks deanon --out-dir $R > /dev/null
log "attacks demand";    nice -n 10 ./target/release/pulsar-attacks demand --duration-ms 120000 --out-dir $R > /dev/null
# Last, because a minute of full GPU load heats this fanless machine for whatever follows.
log "M0 GPU n=16384"; nice -n 10 ./target/release/m0_gpu --n 16384 --iters 4 --verify 300 --out $R/m0_gpu_n16384.json > /dev/null
git rev-parse --short HEAD > $R/COMMIT
log "done"
