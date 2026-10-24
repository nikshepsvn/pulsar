#!/bin/sh
# Interleaved A/B of the fused noise correction: the M0 GPU benchmark alternating between
# the last commit with two-pass noise removal (96ffe7d) and HEAD, at n = 4096.
# Writes docs/results/ab_fused_correction.json. About 10 minutes; needs a quiet GPU.
set -e
cd "$(dirname "$0")/.."
R=docs/results/ab_fused_correction
OLD=$(mktemp -d)/pulsar-old
git worktree add -q "$OLD" 96ffe7d
trap 'git worktree remove --force "$OLD"' EXIT
(cd "$OLD" && CARGO_TARGET_DIR="$OLD/target" nice -n 10 cargo build --release -q -p pulsar-metal --bins)
nice -n 10 cargo build --release -q -p pulsar-metal --bins
mkdir -p $R
for round in 1 2 3; do
  for side in old new; do
    bin=./target/release/m0_gpu; [ $side = old ] && bin="$OLD/target/release/m0_gpu"
    echo "[$(date +%H:%M:%S)] round $round $side"
    nice -n 10 "$bin" --n 4096 --iters 8 --verify 10 --out $R/${side}_$round.json > /dev/null
  done
done
python3 - "$R" <<'PY'
import json, sys, statistics
from pathlib import Path
r = Path(sys.argv[1])
keys = ["gemm_baseline_ms", "mine_with_product_ms", "useful_pipeline_ms", "overhead_incl_noise_vs_gemm", "overhead_useful_vs_gemm", "useful_product_mismatches_of_256"]
out = {"study": "fused noise correction vs two-pass removal, interleaved A/B, n = 4096, medians per run", "old": "96ffe7d", "runs": []}
for f in sorted(r.glob("*.json")):
    g = json.loads(f.read_text())
    out["runs"].append({"run": f.stem, **{k: g[k] for k in keys}})
for side in ("old", "new"):
    rs = [x for x in out["runs"] if x["run"].startswith(side)]
    out[side + "_summary"] = {k: statistics.median(x[k] for x in rs) for k in keys[:5]}
    out[side + "_summary"]["useful_minus_noisy_pts"] = 100 * (out[side + "_summary"]["overhead_useful_vs_gemm"] - out[side + "_summary"]["overhead_incl_noise_vs_gemm"])
Path(str(r) + ".json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("old_summary", "new_summary")}, indent=2))
PY
