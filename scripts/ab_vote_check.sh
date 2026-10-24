#!/bin/sh
# Interleaved A/B of optimistic vote checking: 13-node devnets alternating between the last
# commit that checked every vote on its own (1ba669c) and HEAD, both mining on the CPU.
# Writes docs/results/ab_vote_check.json. About 8 minutes; run on a quiet machine.
set -e
cd "$(dirname "$0")/.."
R=docs/results/ab_vote_check
OLD=$(mktemp -d)/pulsar-old
git worktree add -q "$OLD" 1ba669c
trap 'git worktree remove --force "$OLD"' EXIT
(cd "$OLD" && CARGO_TARGET_DIR="$OLD/target" nice -n 10 cargo build --release -q -p pulsar-node --bins)
nice -n 10 cargo build --release -q -p pulsar-node --bins
mkdir -p $R
for round in 1 2; do
  for side in old new; do
    bin=./target/release/pulsar-devnet; [ $side = old ] && bin="$OLD/target/release/pulsar-devnet"
    echo "[$(date +%H:%M:%S)] round $round $side"
    nice -n 10 "$bin" --n 13 --duration-s 90 --latency regions:10 --base-port 47900 --miner cpu --out-dir $R/${side}_$round > /dev/null
  done
done
python3 - "$R" <<'PY'
import json, sys, statistics
from pathlib import Path
r = Path(sys.argv[1]); out = {"study": "optimistic vote checking, interleaved A/B", "old": "1ba669c", "nodes": 13, "duration_s": 90, "runs": []}
for d in sorted(r.iterdir()):
    if not d.is_dir(): continue
    s = json.loads((d / "summary.json").read_text())
    out["runs"].append({"run": d.name, "finality_ms": s["finality_ms"], "state_machine_core_share_mean": statistics.mean(s["state_machine_core_share"]),
                        "height_disagreements": s["height_disagreements"]})
for side in ("old", "new"):
    rs = [x for x in out["runs"] if x["run"].startswith(side)]
    out[side + "_summary"] = {"core_share_mean": statistics.mean(x["state_machine_core_share_mean"] for x in rs),
                              "finality_p50_mean": statistics.mean(x["finality_ms"]["p50"] for x in rs),
                              "finality_p99_mean": statistics.mean(x["finality_ms"]["p99"] for x in rs)}
Path(str(r) + ".json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("old_summary", "new_summary")}, indent=2))
PY
