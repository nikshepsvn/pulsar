#!/bin/sh
# A/B of the liveness rules (early nullify, leader reputation, adaptive timeouts): the
# consensus attack study on the last commit without them (c94184c), built with HEAD's attack
# harness so both sides run identical scenarios. The simulator is deterministic, so the new
# side is docs/results/attack_consensus.json from scripts/reproduce.sh at HEAD.
# Writes docs/results/ab_liveness.json. About 12 minutes.
set -e
cd "$(dirname "$0")/.."
R=docs/results/ab_liveness
OLD=$(mktemp -d)/pulsar-old
git worktree add -q "$OLD" c94184c
trap 'git worktree remove --force "$OLD"' EXIT
git show HEAD:crates/pulsar-node/src/bin/pulsar-attacks.rs > "$OLD/crates/pulsar-node/src/bin/pulsar-attacks.rs"
(cd "$OLD" && CARGO_TARGET_DIR="$OLD/target" nice -n 10 cargo build --release -q -p pulsar-node --bin pulsar-attacks)
mkdir -p $R
echo "[$(date +%H:%M:%S)] old consensus study"
nice -n 10 "$OLD/target/release/pulsar-attacks" consensus --duration-ms 60000 --out-dir $R > /dev/null 2>&1
python3 - "$R" <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
old = json.loads((r / "attack_consensus.json").read_text())["rows"]
new = json.loads(Path("docs/results/attack_consensus.json").read_text())["rows"]
key = lambda x: (x["attack"], x["attacker_gravity_share"], x["network_adversary"], x["duration_ms"])
by_old = {key(x): x for x in old}
rows = []
for n in new:
    o = by_old[key(n)]
    rows.append({"attack": n["attack"], "share": n["attacker_gravity_share"], "network_adversary": n["network_adversary"], "duration_ms": n["duration_ms"],
                 "old": {k: o[k] for k in ("safety_violations", "honest_min_height", "liveness_vs_baseline", "second_half_vs_baseline")},
                 "new": {k: n[k] for k in ("safety_violations", "honest_min_height", "liveness_vs_baseline", "second_half_vs_baseline")}})
out = {"study": "liveness rules, A/B on identical simulated scenarios", "old": "c94184c", "new": Path("docs/results/COMMIT").read_text().strip(), "kind": "simulated", "rows": rows}
Path(str(r) + ".json").write_text(json.dumps(out, indent=2))
for x in rows:
    print(f'{x["attack"]:10} {x["share"]:<4} {x["network_adversary"][:12]:12} {x["duration_ms"]//1000:>3}s  {x["old"]["liveness_vs_baseline"]:.0%} -> {x["new"]["liveness_vs_baseline"]:.0%}  (second half {x["old"]["second_half_vs_baseline"]:.0%} -> {x["new"]["second_half_vs_baseline"]:.0%})  violations {x["old"]["safety_violations"]} -> {x["new"]["safety_violations"]}')
PY
