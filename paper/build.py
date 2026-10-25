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


# Only runs whose GEMM baseline is near the clean rate (about 1.1–1.2 TMAC/s on this GPU): the
# n = 4096 and 8192 runs are gated on it. n = 16384 comes after a minute of full load on this
# fanless machine and has not had a clean run, so it is left out.
GPU_ROWS = ["m0_gpu_n4096.json", "m0_gpu_n8192.json"]


def m0_gpu_rows() -> tuple[str, dict]:
    # Ratios of minimum times: each configuration's least-disturbed run. Medians drift when the
    # GEMM baseline and the mining runs see different heat, as in the n = 8192 run.
    rows, over, useful = [], [], []
    for f in GPU_ROWS:
        d = load(f)
        n, m = d["params"]["n"], d["min_of_samples"]
        over.append(m["overhead_mine_vs_gemm"] * 100)
        useful.append(m["overhead_useful_vs_gemm"] * 100)
        rows.append([f'{n} (s = {d["params"]["s"]})', f'{m["gemm_ms"]:.1f} ms', f'{n ** 3 / (m["gemm_ms"] / 1e3) / 1e12:.2f}',
                     pct(m["overhead_mine_vs_gemm"]), pct(m["overhead_incl_noise_vs_gemm"]), pct(m["overhead_useful_vs_gemm"]),
                     f'{d["slices_per_s"] / 1e6:.2f} M', f'{d["verify_us"]["p50"]:.0f} µs',
                     f'{d["gpu_cpu_score_mismatches_of_64"]} / {d["useful_product_mismatches_of_256"]}'])
    t = table(
        f"<b>Table 2.</b> Metal miner on the M3 GPU. Configurations are interleaved and rotated between iterations, and each figure is a ratio "
        f"of minimum times, the run least disturbed by other work sharing the GPU. The useful product's noise correction runs inside the mining "
        f"kernel. Overheads are relative to a plain float32 GEMM with the same tiling. The last column counts GPU/CPU score mismatches (of 64) "
        f"and wrong A·B entries (of 256). n = 16384 is omitted: it ran at 0.73 TMAC/s against 1.23 for the sizes shown, which we attribute to "
        f"thermal throttling of this fanless machine after a minute of full load. {lab('m')}",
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
             f'{r["attacker_net_per_fee_unit"]:+.3f}', f'{r["formula_return_per_fee_unit"]:+.3f}', f'{r["max_safe_bonus_over_fee"]:.2f}',
             f'{r["self_route_with_withholding"]:.3f}', f'{r["max_safe_bonus_over_fee_with_withholding"]:.2f}'] for r in d["rows"]]
    r0 = d["rows"][0]
    return table(
        f"<b>Table 5.</b> Faked demand: fee {r0['fee']:g}, burn β = {r0['burn']:g}, bonus {r0['bonus']}. Routing column: Monte Carlo of the real routing "
        f"function (200k draws). Net per unit of fee: measured in full-node runs against Proposition 5 {lab('s')}. The last two columns allow "
        f"the coalition to withhold the blocks it leads at the end of a routing window (Proposition 5′) {lab('d')}.",
        ["Coalition gravity", "Routed to coalition", "Fake jobs settled", "Routed back", "Net / fee (runs)", "Formula", "Largest safe B/F",
         "Self-route, withholding", "Largest safe B/F, withholding"],
        rows, {1, 2, 3, 4, 5, 6, 7, 8})


def handoff_table() -> str:
    d = load("bench_handoff.json")
    rows = [[str(r["committee"]), str(r["absent"]), f'{r["handoff_bytes"]:,.0f} B', f'{r["verify_ms"]:.2f} ms', f'{r["mb_per_year_every_orbit"]:.2f}',
             f'{r["previous_format_bytes"]:,} B', f'{r["previous_mb_per_year_every_orbit"]:.2f}', f'{r["mb_per_year_skip_daily"]:.2f}']
            for r in d["rows"] if r["absent"] <= max(1, r["committee"] // 100)]
    return table(
        f"<b>Table 6.</b> Light-client handoffs with real BLS aggregates: committee digests, with each member that did not sign listed with "
        f"its Merkle path. Sizes and verify times {lab('m')}; MB per year at one-hour orbits {lab('d')}; the format this replaces, which "
        f"carried the whole committee, is computed with the same encoder. The target was about 3 MB a year {lab('t')}.",
        ["Committee", "Absent", "Handoff", "Verify", "MB/yr, every orbit", "Previous handoff", "Previous MB/yr", "MB/yr, skip daily"],
        rows, {1, 2, 3, 4, 5, 6, 7})


def ab_values() -> dict:
    d = load("ab_vote_check.json")
    old, new = d["old_summary"], d["new_summary"]
    return {
        "ab.cpu_before": f'{old["core_share_mean"]:.2f}',
        "ab.cpu_after": f'{new["core_share_mean"]:.2f}',
        "ab.p99_before": f'{old["finality_p99_mean"]:.0f}',
        "ab.p99_after": f'{new["finality_p99_mean"]:.0f}',
    }


def telescoped_values() -> tuple[dict, str]:
    vals, rows = {}, []
    for n in (4096, 8192):
        d = load(f"m0_telescoped_n{n}.json")
        t = d["telescoped"]
        pct = lambda x: f"{100 * (x - 1):.1f}"
        vals.update({
            f"tele.gap{n}": pct(t["ratios_median"]["vs_known_product_miner"]),
            f"tele.floor{n}": pct(t["floor_vs_known_product_miner"]),
            f"tele.today{n}": pct(t["ratios_median"]["today_useful_vs_pure"]),
            f"tele.bound{n}": pct(t["ratios_kernel_only_median"]["per_depth_vs_pure_mining"]),
        })
        rows.append([f"{n:,}", f'{d["min_of_samples"]["gemm_ms"]:.1f}', "+" + vals[f"tele.today{n}"] + "%", "+" + vals[f"tele.gap{n}"] + "%",
                     "+" + vals[f"tele.floor{n}"] + "%", "+" + vals[f"tele.bound{n}"] + "%"])
    t = table(f"<b>Table 2b.</b> The usefulness gap per ticket on the M3 GPU (s = 288, four int8 limb layers, medians of interleaved "
              f"runs, product exact). The floor is Theorem B's, in multiply-adds. The last column compares cost per unit of ticketed "
              f"depth with pure mining, kernel only. {lab('m')}",
              ["n", "Best GEMM (ms)", "Today: useful vs pure", "T: useful vs known-product miner", "Floor (MACs)", "T, bound inputs"],
              rows, {1, 2, 3, 4, 5})
    return vals, t


def liveness_values() -> dict:
    d = load("ab_liveness.json")
    short = min(r["duration_ms"] for r in d["rows"])
    pick = lambda attack, net, ms: [r for r in d["rows"] if r["attack"] == attack and (net in r["network_adversary"]) and r["duration_ms"] == ms and r["share"] < 0.34]
    pct = lambda rows, side, key="liveness_vs_baseline": ", ".join(f'{r[side][key]:.0%}' for r in rows[:-1]) + f' and {rows[-1][side][key]:.0%}'
    span = lambda xs: f"{min(xs)}" if min(xs) == max(xs) else f"{min(xs)}–{max(xs)}"
    eq, si, part = pick("equivocate", "none", short), pick("silent", "none", short), pick("equivocate", "delays", short)
    long_ms = max(r["duration_ms"] for r in d["rows"])
    si_long = pick("silent", "none", long_ms)
    return {
        "live.eq_before": pct(eq, "old"), "live.eq_after": pct(eq, "new"),
        "live.si_before": pct(si, "old"), "live.si_after": pct(si, "new"),
        "live.si_long": pct(si_long, "new", "second_half_vs_baseline"), "live.long_s": f"{long_ms // 1000}",
        "live.part_before": span([r["old"]["honest_min_height"] for r in part]),
        "live.part_after": span([r["new"]["honest_min_height"] for r in part]),
    }


def handoff_values() -> dict:
    rows = load("bench_handoff.json")["rows"]
    full = [r for r in rows if r["absent"] == 0]
    one = {r["committee"]: r for r in rows if r["absent"] == 1}
    big = max(r["committee"] for r in full)
    per_absent = [(one[r["committee"]]["handoff_bytes"] - r["handoff_bytes"]) for r in full if r["committee"] in one]
    return {
        "handoff.full_bytes": f'{min(r["handoff_bytes"] for r in full):.0f}',
        "handoff.full_bytes_max": f'{max(r["handoff_bytes"] for r in full):.0f}',
        "handoff.full_mb": f'{max(r["mb_per_year_every_orbit"] for r in full):.2f}',
        "handoff.max_committee": f"{big:,}",
        "handoff.absent_min": f"{min(per_absent):.0f}",
        "handoff.absent_max": f"{max(per_absent):.0f}",
        "handoff.prev150_mb": f'{next(r["previous_mb_per_year_every_orbit"] for r in full if r["committee"] == 150):.2f}',
        "handoff.one150_mb": f'{one[150]["mb_per_year_every_orbit"]:.2f}',
    }


STUBS = [
    ("BLS signatures, aggregation, VRF lottery (blst)", "real"),
    ("Pedersen line commitments, openings, double-vote unmasking (Ristretto)", "real"),
    ("Slice-ticket mining on the Metal GPU (devnet and M0) and verification", "real"),
    ("Gravity vesting; slashing on consensus and juror double votes", "real"),
    ("Orbit beacon: every block's VRF through a Sloth VDF; committees frozen before it can be known", "real; sequentiality conjectured; fallback if no output is posted for an orbit"),
    ("Jobs routed on the checkpoint beat by later block VRFs, fee burn, job-to-ticket binding", "real"),
    ("Capability routing: delayed, queued model declarations; refunds; routing bench; input checked at posting", "real"),
    ("Light client: committee digests, handoffs, finality, inclusion, historical ticket sampling", "real"),
    ("Seal zero-knowledge proof", "<b>stub</b>: a trusted attester checks the witness and signs; its key is shared in the devnet"),
    ("Verified matrix jobs: row commitment, VRF challenge, Freivalds sketch, audit rows, fraud proofs, bond", "real; users read the product from the server (delivery is not modelled)"),
    ("Routed jobs mined like any work; the product committed comes from the mining pass", "real (GPU in devnets, CPU in simulation)"),
    ("Construction T: four int8 limb layers, ticketed for routed jobs only", "real"),
    ("Fallback mining on beacon-derived inputs the verifier regenerates", "real"),
    ("Input provenance (inputs are real activations)", "<b>stub</b>: inputs are public, regenerated from a seed"),
    ("Job inputs available to verifiers of correction tickets", "<b>stub</b>: regenerated from the job's seed; a deployment needs data availability"),
    ("Threshold beacon (a VDF instead), DKG, SNARK-compressed handoffs", "not implemented"),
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
            loss = f' · {r["drop_rate"]:.0%} loss' if r.get("drop_rate") else ""
            fig.append({"label": f'sim · {r["validators"]} nodes{loss}', "p50": f["p50"], "p99": f["p99"]})
    t = table("<b>Table 8a.</b> Finality and related latencies in ms (proposal → finalized at every node, every block). "
              "The last two columns are cross-node disagreements (devnet) or safety violations (simulator), and routed jobs settled.",
              ["Setup", "Kind", "p50", "p90", "p99", "Notarize p50", "Tx p50", "Dark p50", "Disagree / viol.", "Jobs"], rows, {2, 3, 4, 5, 6, 7, 8, 9})
    d7, d13 = load("devnet_n7_regions/summary.json"), load("devnet_n13_regions/summary.json")
    return t, fig, {"dev7": d7, "dev13": d13}


def consensus_section() -> tuple[str, list[dict]]:
    d = load("attack_consensus.json")
    short = d["setup"]["duration_ms"]
    rows, fig = [], []
    for r in d["rows"]:
        attack = r.get("attack", "equivocate")
        net = "none" if r["network_adversary"] == "none" else "2 s cross-half delay"
        window = f'{r.get("duration_ms", short) // 1000} s'
        rows.append([attack, f'{r["attacker_gravity_share"]:.0%}', net, window, str(r["safety_violations"]),
                     f'{r["attackers_slashed"]} of 2', str(r["honest_slashed"]),
                     f'{r["honest_min_height"]} / {r["honest_baseline_height"]} ({r["liveness_vs_baseline"]:.0%})',
                     f'{r["second_half_vs_baseline"]:.0%}'])
        if r.get("duration_ms", short) == short:
            series = "partition" if net != "none" else attack
            fig.append({"share": r["attacker_gravity_share"], "series": series, "live": r["liveness_vs_baseline"], "violations": r["safety_violations"]})
    t = table(f"<b>Table 8b.</b> Equivocating and silent coalitions (2 attacker and 8 honest validators, five regions). "
              f"The last column is the second half of the run against the baseline's second half, once leader reputation has reacted. {lab('s')}",
              ["Attack", "Attacker gravity", "Network control", "Run", "Safety violations", "Attackers slashed", "Honest slashed",
               "Honest height vs baseline", "Second half"],
              rows, {4, 5, 6, 7, 8})
    return t, fig


def verify_section() -> tuple[dict[str, str], str]:
    """Table 2a and the ticket figures the text quotes, from bench_verify.json (one CPU core)."""
    cases = load("bench_verify.json")["cases"]
    names = {"committed": "job (inputs opened)", "fallback": "mined (inputs regenerated)", "correction": "job's correction layer"}
    rows = [
        [c["params"], f'{c["n"]:,}', names[c["kind"]], f'{c["ticket_bytes"]:,}', f'{c["verify_us"]["p50"]:.0f}', f'{c["verify_us"]["p99"]:.0f}']
        for c in cases
    ]
    t = table(
        f"<b>Table 2a.</b> Ticket verification on one M3 core ({cases[0]['samples']:,} tickets per row, t = {cases[0]['t']}, "
        f"r = {cases[0]['r']}, s = {cases[0]['s']}). A correction ticket is checked against the job's inputs, which validators "
        f"hold while the job is live; it recomputes whole rows of length n, so it costs more as n grows. Correction is "
        f"4s/(n + 4s) of a job's ticketed multiply-adds.",
        ["Size", "n", "Ticket", "Bytes", "p50 µs", "p99 µs"],
        rows,
        numeric={1, 3, 4, 5},
    )
    design = {c["kind"]: c for c in cases if c["params"] == "design"}
    vals = {f"verify.{k}_bytes": f'{c["ticket_bytes"]:,}' for k, c in design.items()}
    vals |= {f"verify.{k}_p50": f'{c["verify_us"]["p50"]:.0f}' for k, c in design.items()}
    return vals, t


def main() -> None:
    tpl = (ROOT / "paper" / "whitepaper.template.html").read_text()
    gpu_table, gpu_vals = m0_gpu_rows()
    fin_table, fin_fig, dev = finality_section()
    cons_table, cons_fig = consensus_section()
    tele_vals, tele_table = telescoped_values()
    attacks4 = load("m0_attacks_n4096.json")["attacks"]
    final = next(a for a in attacks4 if a.get("layout", "").startswith("PermPath"))
    verify_vals, verify_table = verify_section()
    kinds = load("devnet_n7_regions/summary.json")["tickets_by_kind"]
    vdf = {r["steps"]: r for r in load("bench_vdf.json")["rows"]}
    big = vdf[max(vdf)]
    per_step = big["evaluate_s"] / big["steps"]
    devnet_steps = 1 << 22
    beacons = [load("devnet_n4_vdf/summary.json")["beacons"]]
    c, u, x = rental_optimum()
    s_day = 320_000 * 0.20 * 24
    tests = (RES / "tests.txt").read_text().strip()
    # tests.txt is a hand-kept breakdown; the reproduction's own count must agree with it.
    passed, failed = re.match(r"(\d+) passed, (\d+) failed", (RES / "tests_run.txt").read_text()).groups()
    if failed != "0" or not tests.startswith(f"{passed} tests "):
        raise SystemExit(f"tests_run.txt ({passed} passed, {failed} failed) disagrees with tests.txt: {tests[:40]}")
    values = {
        "meta.date": "October 24, 2026",
        "meta.commit": (RES / "COMMIT").read_text().strip() if (RES / "COMMIT").exists() else "unknown",
        "meta.tests": tests,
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
        **ab_values(),
        **liveness_values(),
        **tele_vals,
        **verify_vals,
        **{f"dev.{k}": f"{v:,}" for k, v in kinds.items()},
        # The devnet's 2^22 steps at the per-step rate of the longest timed run.
        "vdf.step_us": f"{per_step * 1e6:.2f}",
        "vdf.eval_s": f"{per_step * devnet_steps:.1f}",
        "vdf.verify_ms": f"{big['verify_s'] / big['steps'] * devnet_steps * 1e3:.0f}",
        "vdf.ratio": f"{big['ratio']:.0f}",
        "vdf.devnet_from_vdf": str(sum(b["from_vdf"] for b in beacons)),
        "vdf.devnet_total": str(sum(b["from_vdf"] + b["fallback"] for b in beacons)),
        "table:handoff": handoff_table(),
        **handoff_values(),
        "table:stubs": stub_table(),
        "table:finality": fin_table,
        "table:consensus": cons_table,
        "table:telescoped": tele_table,
        "table:verify": verify_table,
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
