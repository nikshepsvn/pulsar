"""Build the landing page: fill site/src/index.html from docs/results and site/ticket.json.

Every figure on the page comes from a result file, so the page can't drift from the runs.
The JS (verifier + page behaviour) is bundled with esbuild and inlined; pictures stay as files.

Usage: python3 site/build.py --whitepaper <whitepaper link> --blueprint <design notes link>   (writes site/dist/)
  e.g. --whitepaper https://github.com/nikshepsvn/pulsar/tree/main/paper
       --blueprint https://github.com/nikshepsvn/pulsar/tree/main/research
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
RES = ROOT / "docs" / "results"
DIST = SITE / "dist"
IMAGES = [
    "arecibo-radiotelescopio-sju-06-2019-7472.jpg",
    "pioneer-plaque-pulsar-map.jpg",
    "crab-nebula.jpg",
    "vela-pulsar-14039782592.jpg",
    "bp-crucis-pulsar.webm",
]
POSTERS = ["bp-crucis-pulsar-poster.jpg"]
# Which downloaded original each published picture came from (the Pioneer map is a crop).
CREDIT_SOURCE = {
    "pioneer-plaque-pulsar-map.jpg": "pioneer10-plaque.jpg",
    "vela-pulsar-14039782592.jpg": "vela-pulsar-14039782592.png",
    "bp-crucis-pulsar.webm": "wind-accreting-pulsar-visualization-svs20417-shot-01.webm",
}
ESBUILD = "esbuild@0.24.0"


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def sci(value: int) -> str:
    digits = str(value)
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{digits[0]}.{digits[1:3]} × 10{str(len(digits) - 1).translate(sup)}"


def replay(n7_dir: Path, seconds: int = 60) -> list[list[int]]:
    """Blocks node 0 finalized during one minute, as [ms after start, finality ms, txs]."""
    blocks = json.loads((n7_dir / "node-0.json").read_text())["blocks"]
    steady = blocks[20:]
    start = steady[0]["finalized_ms"]
    return [
        [b["finalized_ms"] - start, b["finalized_ms"] - b["proposed_ms"], b["txs"]]
        for b in steady
        if b["finalized_ms"] - start < seconds * 1000
    ]


def devnet_values() -> dict[str, str]:
    d7 = load("devnet_n7_regions/summary.json")
    d13 = load("devnet_n13_regions/summary.json")
    fin, notar, dark = d7["finality_ms"]["p50"], d7["notarize_ms"]["p50"], d7["dark_finality_ms"]["p50"]
    return {
        "dev7.fin_p50": str(fin),
        "dev7.fin_count": f'{d7["finality_ms"]["count"]:,}',
        "dev7.not_p50": str(notar),
        "dev7.dark_p50": str(dark),
        "dev7.not_pos": f"{100 * notar / dark:.1f}",
        "dev7.fin_pos": f"{100 * fin / dark:.1f}",
        "dev13.fin_p50": str(d13["finality_ms"]["p50"]),
        "dev13.fin_p99": str(d13["finality_ms"]["p99"]),
    }


def gpu_values() -> dict[str, str]:
    # Ratios of minimum times, as in the paper's Table 2: each configuration's least-disturbed run.
    g = load("m0_gpu_n4096.json")["min_of_samples"]
    mine = 100 * g["overhead_mine_vs_gemm"]
    whole, frac = f"{mine:.1f}".split(".")
    return {
        "gpu.gemm_ms": f'{g["gemm_ms"]:.1f}',
        "gpu.mine_pct": f"{mine:.1f}",
        "gpu.mine_whole": whole,
        "gpu.mine_frac": frac,
        "gpu.useful_pct": f'{100 * g["overhead_useful_vs_gemm"]:.1f}',
        # Construction T: useful vs a miner that already knows its product, per ticket.
        "gpu.tele_gap_pct": f'{100 * (load("m0_telescoped_n4096.json")["telescoped"]["ratios_median"]["vs_known_product_miner"] - 1):.1f}',
    }


def bench_values() -> dict[str, str]:
    # bench_verify.json, design size: the demo is a job ticket; the stats row is a mined one.
    design = {c["kind"]: c for c in load("bench_verify.json")["cases"] if c["params"] == "design"}
    ms = design["committed"]["verify_us"]["p50"] / 1000
    mined_ms = design["fallback"]["verify_us"]["p50"] / 1000
    attacks = load("m0_attacks_n4096.json")["attacks"]
    final = next(a for a in attacks if a.get("layout", "").startswith("PermPath"))
    cheapest = f'{final["mac_ratio_attack_over_honest"]:.3f}'
    return {
        "bench.verify_ms": f"{ms:.2f}",
        "bench.mined_whole": f"{mined_ms:.2f}".split(".")[0],
        "bench.mined_frac": f"{mined_ms:.2f}".split(".")[1],
        "bench.mined_bytes": f'{design["fallback"]["ticket_bytes"]:,}',
        "m0.cheapest": cheapest,
        "m0.cheapest_frac": cheapest.split(".")[1],
    }


def attack_values() -> dict[str, str]:
    cons = load("attack_consensus.json")["rows"]
    first = next(r for r in cons if r.get("attack", "equivocate") == "equivocate" and r["attacker_gravity_share"] == 0.15 and r["network_adversary"] == "none")
    found = re.search(r"burned: (\d+)", first["evidence_events"][0])
    if found is None:
        raise SystemExit("attack_consensus.json: no slash amount in the 15% run's evidence")
    burned = found.group(1)
    fake = sum(r["fake_block_certified"] for r in load("attack_jury.json")["rows"])
    demand = load("attack_demand.json")["rows"]
    losses = [-100 * r["attacker_net_per_fee_unit"] for r in demand]
    deanon = [r for r in load("attack_deanon.json")["rows"] if r["stem_hops"] > 0]
    ten = [100 * r["exposed_after_10_votes"] for r in deanon]
    third = next(r for r in cons if r.get("attack") == "equivocate" and r["attacker_gravity_share"] == 0.33 and r["network_adversary"] == "none")
    return {
        "live.eq33": f'{100 * third["liveness_vs_baseline"]:.0f}',
        "attack.slash_burned": f"{int(burned):,}",
        "attack.fake_certified": str(fake),
        "attack.demand_loss_min": f"{min(losses):.0f}",
        "attack.demand_loss_max": f"{max(losses):.0f}",
        "deanon.ten_min": f"{min(ten):.0f}",
        "deanon.ten_max": f"{max(ten):.0f}",
    }


def handoff_values() -> dict[str, str]:
    rows = load("bench_handoff.json")["rows"]
    full = [r for r in rows if r["absent"] == 0]
    one = {r["committee"]: r for r in rows if r["absent"] == 1}
    per_absent = [one[r["committee"]]["handoff_bytes"] - r["handoff_bytes"] for r in full if r["committee"] in one]
    return {
        "handoff.full": f'{min(r["handoff_bytes"] for r in full):.0f}',
        "handoff.full_mb": f'{max(r["mb_per_year_every_orbit"] for r in full):.2f}',
        "handoff.max_committee": f'{max(r["committee"] for r in full):,}',
        "handoff.absent_min": f"{min(per_absent):.0f}",
        "handoff.absent_max": f"{max(per_absent):.0f}",
        "handoff.one150_mb": f'{one[150]["mb_per_year_every_orbit"]:.1f}',
        "handoff.prev150_mb": f'{next(r["previous_mb_per_year_every_orbit"] for r in full if r["committee"] == 150):.0f}',
    }


def ticket_values(ticket: dict) -> dict[str, str]:
    return {
        "ticket.i": str(ticket["i"]),
        "ticket.j": str(ticket["j"]),
        "ticket.l": str(ticket["l"]),
        "ticket.bytes": f'{ticket["ticket_bytes"]:,}',
        "ticket.winners": str(ticket["winners"]),
        "ticket.score": sci(int(ticket["score"])),
        "ticket.target": sci(int(ticket["target"])),
    }


def credits() -> str:
    table = {Path(c["file"]).name: c for c in json.loads((SITE / "assets" / "credits.json").read_text())}
    parts = []
    for img in IMAGES:
        c = table[CREDIT_SOURCE.get(img, img)]
        creator = re.sub(r"\s+", " ", c["creator"]).replace(" ,", ",").replace(" .", ".").strip()
        crop = ", cropped" if img in CREDIT_SOURCE and img.endswith("map.jpg") else ""
        parts.append(f'<a href="{c["page"]}">{c["title"]}</a>, {creator}, {c["license"]}{crop}')
    return "; ".join(parts) + "."


def bundle() -> str:
    out = subprocess.run(
        ["npx", "--yes", ESBUILD, str(SITE / "src" / "main.js"), "--bundle", "--format=esm", "--minify", "--target=es2020"],
        check=True, capture_output=True, text=True,
    )
    return out.stdout.replace("</script", "<\\/script")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--whitepaper", required=True)
    ap.add_argument("--blueprint", required=True)
    args = ap.parse_args()

    ticket = json.loads((SITE / "ticket.json").read_text())
    data = {
        "ticket": {"hex": ticket["ticket_hex"], "target": ticket["target"]},
        "winners": ticket["winners_ijl"],
        "replay": replay(RES / "devnet_n7_regions"),
    }
    values = {
        "url.whitepaper": args.whitepaper,
        "url.blueprint": args.blueprint,
        "meta.commit": (RES / "COMMIT").read_text().strip()[:7] if (RES / "COMMIT").exists() else "unrecorded",
        "credits": credits(),
        **devnet_values(), **gpu_values(), **bench_values(), **attack_values(), **handoff_values(), **ticket_values(ticket),
        "json:data": json.dumps(data, separators=(",", ":")),
        "js:main": bundle(),
    }
    tpl = (SITE / "src" / "index.html").read_text()
    out = re.sub(r"\{\{([^}]+)\}\}", lambda m: values[m.group(1)], tpl)
    left = re.findall(r"\{\{[^}]+\}\}", out)
    if left:
        raise SystemExit(f"unfilled placeholders: {left}")
    DIST.mkdir(exist_ok=True)
    (DIST / "img").mkdir(exist_ok=True)
    for img in IMAGES + POSTERS:
        shutil.copy(SITE / "img" / img, DIST / "img" / img)
    (DIST / "index.html").write_text(out)
    # The Artifact host wraps the page in this skeleton; local checks use the same wrapper.
    skeleton = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><style>body{margin:0;font:14px system-ui}img{max-width:100%}</style>'
    (DIST / "preview.html").write_text(skeleton + "</head><body>" + out + "</body></html>")
    print(f"wrote {DIST / 'index.html'} ({len(out):,} bytes), {len(data['replay'])} replay blocks")


if __name__ == "__main__":
    main()
