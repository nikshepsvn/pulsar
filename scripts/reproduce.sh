#!/bin/sh
# Re-run every benchmark and attack study, one job at a time, at low priority.
# Writes to docs/results/. Takes roughly 40 minutes on a MacBook Air M3.
set -e
cd "$(dirname "$0")/.."
R=docs/results
nice -n 10 cargo build --release -p pulsar-metal -p pulsar-node --bins
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "M0 GPU n=4096";  nice -n 10 ./target/release/m0_gpu --n 4096 --iters 8 --verify 300 --out $R/m0_gpu_n4096.json > /dev/null
log "M0 GPU n=8192";  nice -n 10 ./target/release/m0_gpu --n 8192 --iters 8 --verify 300 --out $R/m0_gpu_n8192.json > /dev/null
log "bench verify";   nice -n 10 ./target/release/pulsar-bench verify  --out $R/bench_verify.json > /dev/null
log "bench handoff";  nice -n 10 ./target/release/pulsar-bench handoff --out $R/bench_handoff.json > /dev/null
log "bench sim";      nice -n 10 ./target/release/pulsar-bench sim     --out $R/bench_sim.json > /dev/null
log "devnet n=7";     nice -n 10 ./target/release/pulsar-devnet --n 7  --duration-s 150 --latency regions:10 --base-port 47700 --out-dir $R/devnet_n7_regions > /dev/null
log "devnet n=13";    nice -n 10 ./target/release/pulsar-devnet --n 13 --duration-s 150 --latency regions:10 --base-port 47800 --out-dir $R/devnet_n13_regions > /dev/null
log "attacks consensus"; nice -n 10 ./target/release/pulsar-attacks consensus --duration-ms 60000 --out-dir $R > /dev/null
log "attacks jury";      nice -n 10 ./target/release/pulsar-attacks jury --duration-ms 60000 --out-dir $R > /dev/null
log "attacks deanon";    nice -n 10 ./target/release/pulsar-attacks deanon --out-dir $R > /dev/null
log "attacks demand";    nice -n 10 ./target/release/pulsar-attacks demand --duration-ms 120000 --out-dir $R > /dev/null
git rev-parse --short HEAD > $R/COMMIT
log "done"
