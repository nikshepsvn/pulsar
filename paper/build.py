"""Fill the whitepaper template from docs/results/*.json.

Every number in the paper's results comes from here, so the text can't drift from the data.
Derived quantities (rental optimum, jury failure odds) are recomputed with the formulas in
the paper. Fails loudly if any placeholder is left unfilled.

Usage: python3 paper/build.py   (writes paper/whitepaper.html)
"""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import AbstractSet

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "docs" / "results"


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def lab(kind: str) -> str:
    names = {"m": "measured", "s": "simulated", "t": "target", "c": "conjecture", "d": "derived"}
    return f'<span class="lab {kind}">{names[kind]}</span>'


def table(caption: str, head: list[str], rows: list[list[str]], numeric: AbstractSet[int] = frozenset()) -> str:
    th = "".join(f'<th class="{"n" if i in numeric else ""}">{h}</th>' for i, h in enumerate(head))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"n" if i in numeric else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows
    )
    return f"<table><caption>{caption}</caption><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


# ----------------------------------------------------------------------------- derived math


def rental_optimum() -> tuple[float, float, float]:
    best = (math.inf, 0.0, 0.0)
    u = 0.001
    while u <= 1.0000001:
        a = 1 / (3 * (2 * u - u * u))
        if a < 1:
            x = a / (1 - a)
            if x * u < best[0]:
                best = (x * u, u, x)
        u += 0.001
    return best


def lpois(k: int, mu: float) -> float:
    return k * math.log(mu) - mu - math.lgamma(k + 1)


def lse(vals: list[float]) -> float:
    m = max(vals)
    if m == -math.inf:
        return m
    return m + math.log(sum(math.exp(v - m) for v in vals))


def jury_best(lam: int, a: float, u: float) -> tuple[int, float]:
    mu_h, mu_a = u * (1 - a) * lam, a * lam
    sd = math.sqrt(mu_h)
    lo, hi = max(0, int(mu_h - 18 * sd - 10)), int(mu_h + 18 * sd + 10)
    lp_h = [lpois(h, mu_h) for h in range(lo, hi + 1)]
    k_max = int(mu_a + 18 * math.sqrt(mu_a) + 20)
    tail = [0.0] * (k_max + 2)
    tail[k_max + 1] = lpois(k_max + 1, mu_a) - math.log(1 - mu_a / (k_max + 2))
    for k in range(k_max, -1, -1):
        tail[k] = lse([lpois(k, mu_a), tail[k + 1]])

    def tail_a(k: int) -> float:
        if k <= 0:
            return 0.0
        if k <= k_max + 1:
            return tail[k]
        return lpois(k, mu_a) - math.log(1 - mu_a / (k + 1))

    best = (0, math.inf)
    step = max(1, lam // 400)
    for q in range(lam // 2, lam + 1, step):
        live = -math.inf if q - 1 < lo else lse(lp_h[: q - lo]) if q - 1 <= hi else 0.0
        safe = lse([lp + tail_a(math.ceil(q - (lo + i) / 2)) for i, lp in enumerate(lp_h)])
        worst = max(live, safe)
        if worst < best[1]:
            best = (q, worst)
    return best[0], best[1] / math.log(10)


# ----------------------------------------------------------------------------- sections


def m0_attack_table() -> str:
    a2, a4 = load("m0_attacks_n2048.json")["attacks"], load("m0_attacks_n4096.json")["attacks"]
    rows = []
    for x2, x4 in zip(a2, a4):
        name = x4["attack"].split(": ", 1)[1]
        layout = x4.get("layout", "")
        mac = x4.get("mac_ratio_attack_over_honest", x4.get("best_known_mac_ratio"))
        core = lambda x: (f'{x["core_ratio_attack_over_honest"]:.2f}×' if "core_ratio_attack_over_honest" in x else
                          f'{1 / x["speedup"]:.3f}× (wall)' if "speedup" in x else "—")
        verdict = x4["verdict"].split(":")[0].split(";")[0]
        extra = ""
        if "xor_fold_bit0_predicted_fraction" in x4:
            extra = f'; XOR bit 0 predicted {x4["xor_fold_bit0_predicted_fraction"]:.0%}, bit 1 {x4["xor_fold_bit1_predicted_fraction"]:.0%}'
        if "chunk_noise_rank_min" in x4:
            extra = f'; chunk noise rank {x4["chunk_noise_rank_min"]} = r, min E_L block rank {x4["el_block_rank_min_over_2000_seeds"]}'
        rows.append([html.escape(name) + extra, html.escape(layout), f"{mac:.4f}×", f"{core(x2)} / {core(x4)}", html.escape(verdict)])
    return table(
        f"<b>Table 1.</b> Hardness attacks. MACs are relative to honest; core time is the dominant GEMMs only, "
        f"interleaved best-of-5 on numpy + Accelerate at n = 2048 / 4096. Every attack reproduced the honest slices exactly. {lab('m')}",
        ["Attack", "Layout", "MACs (n=4096)", "Core time", "Result"], rows, {2, 3})


def m0_gpu_rows() -> tuple[str, dict]:
    rows, over, useful = [], [], []
    for n in (4096, 8192, 16384):
        d = load(f"m0_gpu_n{n}.json")
        over.append(d["overhead_mine_vs_gemm"] * 100)
        useful.append(d["overhead_useful_vs_gemm"] * 100)
        rows.append([str(n), f'{d["gemm_baseline_ms"]:.1f} ms', f'{d["gemm_tmacs"]:.2f}', pct(d["overhead_mine_vs_gemm"]),
                     pct(d["overhead_incl_noise_vs_gemm"]), pct(d["overhead_useful_vs_gemm"]), f'{d["slices_per_s"] / 1e6:.2f} M',
                     f'{d["verify_us"]["p50"]:.0f} µs', f'{d["gpu_cpu_score_mismatches_of_64"]} / {d["useful_product_mismatches_of_256"]}'])
    t = table(
        f"<b>Table 2.</b> Metal miner on the M3 GPU, medians with configurations rotated between iterations. Overheads are relative to a plain "
        f"float32 GEMM with the same tiling. The last column counts GPU/CPU score mismatches (of 64) and wrong A·B entries (of 256). {lab('m')}",
        ["n", "Plain GEMM", "TMAC/s", "Tickets only", "+ noisy product", "Useful A·B", "Slices/s", "Verify p50", "Mismatches"],
        rows, {1, 2, 3, 4, 5, 6, 7, 8})
    return t, {"overhead_min": f"{min(over):.1f}", "overhead_max": f"{max(over):.1f}",
               "useful_min": f"{min(useful):.1f}", "useful_max": f"{max(useful):.1f}"}


def jury_design_table() -> str:
    rows = []
    for lam in (500, 1000, 2000, 4000):
        cells = [f"{lam:,}"]
        for a in (0.10, 0.15, 0.20, 0.25):
            q, l10 = jury_best(lam, a, 0.95)
            cells.append(f"10<sup>{l10:.1f}</sup> (Q={q / lam:.2f}λ)")
        rows.append(cells)
    return table(
        f"<b>Table 3a.</b> Worst-case failure probability per checkpoint (stall or conflict) at the best quorum, "
        f"95% of honest jurors online, exact Poisson sums. {lab('d')}",
        ["λ (expected seats)", "α = 10%", "α = 15%", "α = 20%", "α = 25%"], rows, {1, 2, 3, 4})


def jury_sim_table() -> str:
    d = load("attack_jury.json")
    mc = {r["attacker_gravity_share"]: r for r in d["lottery_monte_carlo"]["rows"]}
    rows = []
    for r in d["rows"]:
        s = r["attacker_gravity_share"]
        m = mc[s]
        rows.append([f"{s:.0%}", f'{m["honest_reach_quorum_measured"]:.3f}', f'{m["analytic"]:.3f}', f'{m["honest_seats_mean"]:.2f} / {m["expected_mean"]:.2f}',
                     f'{round(r["dark_final_real_fraction"] * r["checkpoints_observed"])} / {r["checkpoints_observed"]}', str(r["fake_block_certified"])])
    lam, q = d["lottery_monte_carlo"]["lambda"], d["lottery_monte_carlo"]["quorum_seats"]
    return table(
        f"<b>Table 3b.</b> A juror coalition votes only for a fake block (λ = {lam:g}, quorum {q} seats). Columns: the implementation's lottery "
        f"(real BLS VRF, {d['lottery_monte_carlo']['rows'][0]['draws']} random beacons) against the Poisson analysis; full-node runs "
        f"(orbit-1 draws shared across runs, so correlated); fake blocks ever certified. {lab('s')}",
        ["Attacker gravity", "Honest reach quorum (lottery MC)", "Analytic", "Mean honest seats (MC / expected)", "Full nodes: dark-final", "Fake certified"],
        rows, {1, 2, 3, 4, 5})


def deanon_table() -> str:
    d = load("attack_deanon.json")
    rows = [[f'{r["adversary_node_share"]:.0%}', "direct broadcast (MVP)" if r["stem_hops"] == 0 else f'{r["stem_hops"]} relay hop{"s" if r["stem_hops"] > 1 else ""}',
             f'{r["per_vote_deanonymization"]:.3f}', f'{r["exposed_after_10_votes"]:.3f}', f'{r["exposed_after_100_votes"]:.3f}', f'{r["mean_added_latency_ms"]:.0f} ms']
            for r in d["rows"]]
    return table(
        f"<b>Table 4.</b> Juror deanonymization by an adversary running a share of 100 nodes in five regions "
        f"({d['votes_per_cell']:,} votes per row). It sees the link a vote arrives on and its timing. {lab('s')} (network model)",
        ["Adversary nodes", "Transport", "Per vote", "After 10 votes", "After 100 votes", "Added latency"], rows, {2, 3, 4, 5})


def demand_table() -> str:
    d = load("attack_demand.json")
    rows = [[f'{r["coalition_gravity_share"]:.0%}', f'{r["routing_mc_fraction_to_coalition"]:.4f}', str(r["fake_jobs_settled"]), str(r["routed_back_to_coalition"]),
             f'{r["attacker_net_per_fee_unit"]:+.3f}', f'{r["formula_return_per_fee_unit"]:+.3f}', f'{r["max_safe_bonus_over_fee"]:.2f}'] for r in d["rows"]]
    r0 = d["rows"][0]
    return table(
        f"<b>Table 5.</b> Faked demand: fee {r0['fee']:g}, burn β = {r0['burn']:g}, bonus {r0['bonus']}. Routing column: Monte Carlo of the real routing "
        f"function (200k draws). Net per unit of fee: measured in full-node runs against Proposition 5. {lab('s')}",
        ["Coalition gravity", "Routed to coalition", "Fake jobs settled", "Routed back", "Net / fee (runs)", "Formula", "Largest safe B/F"],
        rows, {1, 2, 3, 4, 5, 6})


def handoff_table() -> str:
    d = load("bench_handoff.json")
    rows = [[str(r["committee"]), f'{r["handoff_bytes"]:,.0f} B', f'{r["verify_ms"]:.2f} ms', f'{r["mb_per_year_every_orbit"]:.2f}',
             f'{r["mb_per_year_skip_daily"]:.2f}', f'{r["mb_per_year_skip_weekly"]:.2f}'] for r in d["rows"]]
    return table(
        f"<b>Table 6.</b> Light-client handoffs with real BLS aggregates and explicit committee lists. Sizes and verify times {lab('m')}; "
        f"MB per year at one-hour orbits {lab('d')}. The target was about 3 MB a year {lab('t')}.",
        ["Committee", "Handoff", "Verify", "MB/yr, every orbit", "MB/yr, skip daily", "MB/yr, skip weekly"], rows, {1, 2, 3, 4, 5})


STUBS = [
    ("BLS signatures, aggregation, VRF lottery (blst)", "real"),
    ("Pedersen line commitments, openings, double-vote unmasking (Ristretto)", "real"),
    ("Slice-ticket mining (CPU in the devnet, Metal GPU in M0) and verification", "real"),
    ("Gravity vesting; slashing on consensus and juror double votes", "real"),
    ("Beacon-routed jobs, fee burn, job-to-ticket commitment binding", "real"),
    ("Light client: handoffs, finality, inclusion, historical ticket sampling", "real"),
    ("Seal zero-knowledge proof", "<b>stub</b>: a trusted attester checks the witness and signs; its key is shared in the devnet"),
    ("Orbit beacon", "<b>stub</b>: hash chain over finalized blocks, biasable by one leader; production needs a threshold signature"),
    ("Inference replay check (inputs are real activations)", "<b>stub</b>: inputs are public, regenerated from a seed"),
    ("Threshold keys, DKG, SNARK-compressed handoffs", "not implemented"),
    ("Delegation, validator caps, inactivity leak, persistence, state sync, contracts", "not implemented"),
    ("Jury vote transport", "direct broadcast; no relays or mixnet"),
]


def stub_table() -> str:
    return table("<b>Table 7.</b> What the MVP implements and what it stubs.", ["Component", "Status"], [[a, b] for a, b in STUBS])


def finality_section() -> tuple[str, list[dict], dict]:
    rows, fig = [], []
    for n in (7, 13):
        d = load(f"devnet_n{n}_regions/summary.json")
        f = d["finality_ms"]
        rows.append([f"Devnet, {n} processes, 5 regions + 10 ms jitter", lab("m"), str(f["p50"]), str(f["p90"]), str(f["p99"]), str(d["notarize_ms"]["p50"]),
                     str(d["tx_latency_ms"]["p50"]), str(d["dark_finality_ms"]["p50"]), str(d["height_disagreements"]), f'{d["jobs_settled"]}/{d["jobs_routed"]}'])
        fig.append({"label": f"devnet · {n} nodes", "p50": f["p50"], "p99": f["p99"]})
    for r in load("bench_sim.json")["runs"]:
        rep = r["report"]
        f = rep["finality_ms"]
        rows.append([f'Simulator, {r["validators"]} validators, {r["latency"]}', lab("s"), str(f["p50"]), str(f["p90"]), str(f["p99"]), str(rep["notarize_ms"]["p50"]),
                     str(rep["tx_latency_ms"]["p50"]), str(rep["dark_finality_ms"]["p50"]), str(rep["safety_violations"]), "—"])
        if "regions" in r["latency"]:
            fig.append({"label": f'sim · {r["validators"]} nodes', "p50": f["p50"], "p99": f["p99"]})
    t = table("<b>Table 8a.</b> Finality and related latencies in ms (proposal → finalized at every node, every block). "
              "The last two columns are cross-node disagreements (devnet) or safety violations (simulator), and routed jobs settled.",
              ["Setup", "Kind", "p50", "p90", "p99", "Notarize p50", "Tx p50", "Dark p50", "Disagree / viol.", "Jobs"], rows, {2, 3, 4, 5, 6, 7, 8, 9})
    d7, d13 = load("devnet_n7_regions/summary.json"), load("devnet_n13_regions/summary.json")
    return t, fig, {"dev7": d7, "dev13": d13}


def consensus_section() -> tuple[str, list[dict]]:
    d = load("attack_consensus.json")
    rows, fig = [], []
    for r in d["rows"]:
        net = "none" if r["network_adversary"] == "none" else "2 s cross-half delay"
        rows.append([f'{r["attacker_gravity_share"]:.0%}', net, str(r["safety_violations"]), f'{r["attackers_slashed"]} of 2', str(r["honest_slashed"]),
                     f'{r["honest_min_height"]} / {r["honest_baseline_height"]} ({r["liveness_vs_baseline"]:.0%})'])
        fig.append({"share": r["attacker_gravity_share"], "partition": net != "none", "live": r["liveness_vs_baseline"], "violations": r["safety_violations"]})
    t = table(f"<b>Table 8b.</b> Equivocating coalitions (2 attacker and 8 honest validators, 60 s, five regions). {lab('s')}",
              ["Attacker gravity", "Network control", "Safety violations", "Attackers slashed", "Honest slashed", "Honest height vs baseline"],
              rows, {2, 3, 4, 5})
    return t, fig


def main() -> None:
    tpl = (ROOT / "paper" / "whitepaper.template.html").read_text()
    gpu_table, gpu_vals = m0_gpu_rows()
    fin_table, fin_fig, dev = finality_section()
    cons_table, cons_fig = consensus_section()
    attacks4 = load("m0_attacks_n4096.json")["attacks"]
    final = next(a for a in attacks4 if a.get("layout", "").startswith("PermPath"))
    bench = {c["params"]: c for c in load("bench_verify.json")["cases"]}
    c, u, x = rental_optimum()
    s_day = 320_000 * 0.20 * 24
    tests = (RES / "tests.txt").read_text().strip() if (RES / "tests.txt").exists() else "the test suite"
    values = {
        "meta.date": "October 24, 2026",
        "meta.commit": (RES / "COMMIT").read_text().strip() if (RES / "COMMIT").exists() else "unknown",
        "meta.tests": tests,
        "bench.verify_design_p50": f'{bench["design"]["verify_us"]["p50"]:.0f}',
        "bench.verify_design_p99": f'{bench["design"]["verify_us"]["p99"]:.0f}',
        "bench.verify_design_bytes": f'{bench["design"]["ticket_bytes"]:,}',
        "bench.verify_devnet_p50": f'{bench["devnet"]["verify_us"]["p50"]:.0f}',
        "bench.verify_devnet_bytes": f'{bench["devnet"]["ticket_bytes"]:,}',
        "m0.overhead_min": gpu_vals["overhead_min"],
        "m0.overhead_max": gpu_vals["overhead_max"],
        "m0.useful_min": gpu_vals["useful_min"],
        "m0.useful_max": gpu_vals["useful_max"],
        "m0.cheapest_final": f'{final["mac_ratio_attack_over_honest"]:.3f}',
        "derived.rent_c": f"{c:.3f}",
        "derived.rent_u": f"{u:.3f}",
        "derived.rent_x": f"{x:.3f}",
        "derived.rent_pulsar_m": f"{c * s_day * 14 / 1e6:.1f}",
        "derived.rent_pearl_k": f"{s_day * 6 * 194 / 86400 / 1e3:.1f}",
        "dev7.fin_p50": str(dev["dev7"]["finality_ms"]["p50"]),
        "dev13.fin_p50": str(dev["dev13"]["finality_ms"]["p50"]),
        "table:m0_attacks": m0_attack_table(),
        "table:m0_gpu": gpu_table,
        "table:jury_design": jury_design_table(),
        "table:jury_sim": jury_sim_table(),
        "table:deanon": deanon_table(),
        "table:demand": demand_table(),
        "table:handoff": handoff_table(),
        "table:stubs": stub_table(),
        "table:finality": fin_table,
        "table:consensus": cons_table,
        "json:data": json.dumps({"finality": fin_fig, "consensus": cons_fig}),
    }
    out = re.sub(r"\{\{([^}]+)\}\}", lambda m: values[m.group(1)], tpl)
    left = re.findall(r"\{\{[^}]+\}\}", out)
    if left:
        raise SystemExit(f"unfilled placeholders: {left}")
    (ROOT / "paper" / "whitepaper.html").write_text(out)
    print("wrote paper/whitepaper.html", len(out), "bytes")


if __name__ == "__main__":
    main()
