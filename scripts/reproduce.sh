#!/bin/sh
# Re-run every benchmark and attack study, one job at a time, at low priority.
# Writes to docs/results/. Takes roughly an hour on a MacBook Air M3. GPU runs at n = 4096 and
# 8192 are retried until their best GEMM is clean (see gpu below); the verify bench and the
# devnets are load-sensitive, so check the logged CPU load of other processes before using them.
set -e
cd "$(dirname "$0")/.."
R=docs/results
# Tests first: they rebuild the binaries without the GPU miner, so the feature build follows.
nice -n 10 cargo test --workspace --release 2>&1 | grep -E "^test result" | awk '{p+=$4; f+=$6} END {print p" passed, "f" failed"}' > $R/tests_run.txt
nice -n 10 cargo build --release -p pulsar-metal --bins
# Devnet nodes mine on the GPU (Metal); the CPU path stays available with --miner cpu.
nice -n 10 cargo build --release -p pulsar-node --features metal --bins
log() { echo "[$(date +%H:%M:%S)] $*"; }
# CPU used by every other process, in percent of one core.
load() { log "  other processes: $(ps -Ao pid=,%cpu= | awk -v me=$$ '$1 != me {s += $2} END {printf "%d%%", s}') CPU"; }
# A GPU run counts only if its best GEMM sample is within gate_ms (a quiet GPU on this M3 gives
# about 56 ms at n = 4096 and 445 ms at 8192). Up to four attempts with a cool-down between;
# if none is clean, the best attempt is kept and the log says so.
gpu() {
  gate=$1; out=$2; shift 2; best=""
  for try in 1 2 3 4; do
    nice -n 10 ./target/release/m0_gpu "$@" --out "$out.try" > /dev/null
    g=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["min_of_samples"]["gemm_ms"])' "$out.try")
    if [ -z "$best" ] || python3 -c 'import sys; sys.exit(float(sys.argv[1]) >= float(sys.argv[2]))' "$g" "$best"; then
      best=$g; mv "$out.try" "$out"
    fi
    if python3 -c 'import sys; sys.exit(float(sys.argv[1]) > float(sys.argv[2]))' "$g" "$gate"; then
      log "  GEMM $g ms, clean (gate $gate)"; rm -f "$out.try"; return
    fi
    log "  GEMM $g ms over the $gate ms gate (attempt $try)"; rm -f "$out.try"
    if [ "$try" -lt 4 ]; then sleep 120; fi
  done
  log "  NO CLEAN RUN: kept best GEMM $best ms"
}
log "M0 GPU n=4096";  gpu 62  $R/m0_gpu_n4096.json --n 4096 --iters 8 --verify 300
log "M0 GPU n=8192";  gpu 495 $R/m0_gpu_n8192.json --n 8192 --iters 8 --verify 300
log "Construction T n=4096"; gpu 62  $R/m0_telescoped_n4096.json --n 4096 --s 288 --telescoped 1 --iters 8 --verify 300
log "Construction T n=8192"; gpu 495 $R/m0_telescoped_n8192.json --n 8192 --s 288 --telescoped 1 --iters 6 --verify 300
log "bench verify";   load; nice -n 10 ./target/release/pulsar-bench verify  --out $R/bench_verify.json > /dev/null
log "bench handoff";  nice -n 10 ./target/release/pulsar-bench handoff --out $R/bench_handoff.json > /dev/null
log "bench sim";      nice -n 10 ./target/release/pulsar-bench sim     --out $R/bench_sim.json > /dev/null
log "bench vdf";      nice -n 10 ./target/release/pulsar-bench vdf     --out $R/bench_vdf.json > /dev/null
log "devnet n=7";     load; nice -n 10 ./target/release/pulsar-devnet --n 7  --duration-s 150 --latency regions:10 --base-port 47700 --miner metal --out-dir $R/devnet_n7_regions > /dev/null
log "devnet n=13";    load; nice -n 10 ./target/release/pulsar-devnet --n 13 --duration-s 150 --latency regions:10 --base-port 47800 --miner metal --out-dir $R/devnet_n13_regions > /dev/null
log "devnet n=4 (VDF beacon)"; nice -n 10 ./target/release/pulsar-devnet --n 4 --duration-s 90 --latency regions:10 --base-port 47900 --miner metal --out-dir $R/devnet_n4_vdf > /dev/null
log "attacks consensus"; nice -n 10 ./target/release/pulsar-attacks consensus --duration-ms 60000 --out-dir $R > /dev/null
log "attacks jury";      nice -n 10 ./target/release/pulsar-attacks jury --duration-ms 60000 --out-dir $R > /dev/null
log "attacks deanon";    nice -n 10 ./target/release/pulsar-attacks deanon --out-dir $R > /dev/null
log "attacks demand";    nice -n 10 ./target/release/pulsar-attacks demand --duration-ms 120000 --out-dir $R > /dev/null
# Last, because a minute of full GPU load heats this fanless machine for whatever follows.
log "M0 GPU n=16384"; nice -n 10 ./target/release/m0_gpu --n 16384 --iters 4 --verify 300 --out $R/m0_gpu_n16384.json > /dev/null
git rev-parse --short HEAD > $R/COMMIT
log "done"
