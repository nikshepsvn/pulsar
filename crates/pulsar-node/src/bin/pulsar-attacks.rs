//! Phase 3 attack simulations. Every run uses the real node state machine in the
//! simulator (virtual time) except the network-timing study, which is a network model.
//!   pulsar-attacks consensus|jury|deanon|demand|all --out-dir DIR

use pulsar_core::hash::hash_parts;
use pulsar_node::ledger::{Committee, JobStatus};
use pulsar_node::net::REGION_ONE_WAY_MS;
use pulsar_node::node::Behavior;
use pulsar_node::sim::{Latency, Sim, SimConfig};
use pulsar_node::types::Member;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::HashSet;

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

const SCALE: f64 = 100_000.0;
const HONEST: usize = 8;
const ATTACKERS: usize = 2;

fn regions(n: usize) -> Latency {
    Latency::Regions { region_of: (0..n).map(|i| i % 5).collect(), one_way_ms: REGION_ONE_WAY_MS.iter().map(|r| r.to_vec()).collect(), jitter_ms: 10 }
}

/// 8 honest validators share 1−s of the gravity; 2 attacker validators (ids 8, 9) share s.
/// Mining rates follow gravity so shares stay put as tickets add new gravity.
fn config(share: f64, attacker: Behavior, seed: u64, duration_ms: u64) -> SimConfig {
    let n = HONEST + ATTACKERS;
    let mut cfg = SimConfig::small(n as u16);
    cfg.seed = seed;
    cfg.duration_ms = duration_ms;
    cfg.latency = regions(n);
    cfg.gravity = (0..n).map(|i| if i < HONEST { ((1.0 - share) / HONEST as f64 * SCALE) as u64 } else { (share / ATTACKERS as f64 * SCALE) as u64 }).collect();
    let total_rate = 10.0;
    cfg.mining_jobs_per_s = cfg.gravity.iter().map(|g| total_rate * *g as f64 / SCALE).collect();
    cfg.behaviors = (0..n).map(|i| if i < HONEST { Behavior::Honest } else { attacker }).collect();
    cfg
}

/// Blocks honest node 0 finalized in the second half of the run: the rate once leader
/// reputation has had a few checkpoints to react.
fn second_half(sim: &Sim, duration_ms: u64) -> usize {
    sim.nodes[0].metrics.blocks.iter().filter(|b| b.finalized_ms >= duration_ms / 2).count()
}

fn consensus(duration_ms: u64) -> Value {
    let baseline = |duration_ms: u64| {
        let mut sim = Sim::new(config(0.0, Behavior::Honest, 7, duration_ms));
        sim.run();
        (sim.report().min_finalized_height, second_half(&sim, duration_ms))
    };
    let short = baseline(duration_ms);
    let long_ms = duration_ms * 5;
    let long = baseline(long_ms);
    let mut rows = Vec::new();
    // Equivocators split the vote; silent validators (crashed or withholding) cost every
    // view they lead a full timeout until benched. The partition adds network control to
    // equivocation. Benches double with each strike, so a silent coalition returns ever
    // more rarely: the longer silent runs show the rate it settles to.
    let mut scenarios: Vec<(Behavior, Option<u64>, u64, &[f64])> = vec![
        (Behavior::Equivocate, None, duration_ms, &[0.15, 0.20, 0.33, 0.40]),
        (Behavior::Silent, None, duration_ms, &[0.15, 0.20, 0.33, 0.40]),
        (Behavior::Equivocate, Some(2_000u64), duration_ms, &[0.15, 0.20, 0.33, 0.40]),
    ];
    scenarios.push((Behavior::Silent, None, long_ms, &[0.15, 0.20, 0.33]));
    for (attack, partition, duration_ms, shares) in scenarios {
        let (base, base_late) = if duration_ms == long_ms { long } else { short };
        for &s in shares {
            let mut cfg = config(s, attack, 7, duration_ms);
            cfg.partition_delay_ms = partition;
            let mut sim = Sim::new(cfg);
            sim.run();
            let r = sim.report();
            let late = second_half(&sim, duration_ms);
            let slashed_attackers = r.slashed.iter().filter(|e| e.contains("validator: 8") || e.contains("validator: 9")).count();
            let slashed_honest = r.slashed.len() - slashed_attackers;
            eprintln!("consensus {attack:?} s={s} partition={partition:?} {duration_ms} ms: violations {} slashed attackers {slashed_attackers} honest {slashed_honest} height {} (base {base})", r.safety_violations, r.min_finalized_height);
            rows.push(json!({
                "attack": format!("{attack:?}").to_lowercase(),
                "duration_ms": duration_ms,
                "attacker_gravity_share": s,
                "network_adversary": partition.map(|d| format!("delays honest cross-half messages by {d} ms")).unwrap_or_else(|| "none".into()),
                "beyond_stated_threshold": s > 1.0 / 3.0,
                "safety_violations": r.safety_violations,
                "attackers_slashed": slashed_attackers,
                "honest_slashed": slashed_honest,
                "honest_min_height": r.min_finalized_height,
                "honest_baseline_height": base,
                "liveness_vs_baseline": r.min_finalized_height as f64 / base.max(1) as f64,
                "second_half_blocks": late,
                "second_half_baseline": base_late,
                "second_half_vs_baseline": late as f64 / base_late.max(1) as f64,
                "finality_ms": r.finality_ms,
                "evidence_events": r.slashed,
            }));
        }
    }
    json!({ "study": "equivocating validators (conflicting blocks to two honest halves, coalition votes for both and sends each vote only to the matching half) and silent validators (send nothing)",
            "setup": { "honest_validators": HONEST, "attacker_validators": ATTACKERS, "latency": "5 regions + 10 ms jitter", "duration_ms": duration_ms, "kind": "simulated" },
            "rows": rows })
}

/// Poisson probability that honest seats reach the quorum.
fn poisson_at_least(mean: f64, k: u32) -> f64 {
    let (mut p, mut cdf) = ((-mean).exp(), 0.0);
    for i in 0..k {
        cdf += p;
        p *= mean / (i + 1) as f64;
    }
    1.0 - cdf
}

fn jury(duration_ms: u64) -> Value {
    let rows: Vec<Value> = [0.0, 0.15, 0.20, 0.33]
        .iter()
        .map(|&s| {
            let cfg = config(s, Behavior::JurorFake, 11, duration_ms);
            let params = cfg.params.clone();
            let mut sim = Sim::new(cfg);
            sim.run();
            let per = params.checkpoints_per_orbit();
            let (mut real, mut fake, mut total) = (0usize, 0usize, 0usize);
            for i in sim.honest() {
                let node = &sim.nodes[i];
                for rec in node.metrics.checkpoints.iter().filter(|c| c.checkpoint >= per) {
                    total += 1;
                    let end = (rec.checkpoint + 1) * params.checkpoint_views;
                    let real_block = node.chain.iter().rev().find(|c| c.0 < end).map(|c| c.1);
                    match node.dark_final.get(&rec.checkpoint) {
                        Some(h) if Some(*h) == real_block => real += 1,
                        Some(_) => fake += 1,
                        None => {}
                    }
                }
            }
            let q = pulsar_node::jury::quorum(&params);
            let analytic = poisson_at_least((1.0 - s) * params.jury_lambda, q);
            // Honest seats behind the real block, per checkpoint, as seen by honest node 0.
            let node = &sim.nodes[0];
            let seats: Vec<u32> = node
                .metrics
                .checkpoints
                .iter()
                .filter(|c| c.checkpoint >= per)
                .map(|c| {
                    let end = (c.checkpoint + 1) * params.checkpoint_views;
                    let real = node.chain.iter().rev().find(|x| x.0 < end).map(|x| x.1).unwrap_or([0; 32]);
                    node.jury_tally.get(&(c.checkpoint, real)).copied().unwrap_or(0)
                })
                .collect();
            let committee_share = node.ledger.committee(1).map(|c| c.members.iter().filter(|m| m.id as usize >= HONEST).map(|m| m.weight).sum::<u64>() as f64 / c.total as f64).unwrap_or(0.0);
            let mean_seats = seats.iter().map(|x| *x as f64).sum::<f64>() / seats.len().max(1) as f64;
            eprintln!("jury s={s}: real {real}/{total} fake {fake} analytic {analytic:.3} honest seats mean {mean_seats:.1} (expected {:.1}) attacker committee share {committee_share:.3}", (1.0 - s) * params.jury_lambda);
            json!({
                "attacker_gravity_share": s,
                "checkpoints_observed": total,
                "dark_final_real_fraction": real as f64 / total.max(1) as f64,
                "fake_block_certified": fake,
                "analytic_honest_reach_quorum": analytic,
                "lambda": params.jury_lambda, "quorum_seats": q,
                "honest_seats_per_checkpoint": seats,
                "honest_seats_mean": mean_seats,
                "attacker_share_of_orbit1_committee": committee_share,
            })
        })
        .collect();
    // Monte Carlo of the real lottery (BLS VRF + Poisson seat draw) over random beacons:
    // does the implementation match the analysis? Honest seats ≥ quorum = dark finality.
    let draws: u32 = arg("--lottery-draws", 3000);
    let params = pulsar_node::params::ChainParams::devnet();
    let q = pulsar_node::jury::quorum(&params);
    let idents: Vec<_> = (0..(HONEST + ATTACKERS) as u16).map(pulsar_node::params::identity).collect();
    let lottery: Vec<Value> = [0.0, 0.15, 0.20, 0.33]
        .iter()
        .map(|&s| {
            let weights: Vec<u64> = (0..HONEST + ATTACKERS).map(|i| if i < HONEST { ((1.0 - s) / HONEST as f64 * SCALE) as u64 } else { (s / ATTACKERS as f64 * SCALE) as u64 }).collect();
            let total: u64 = weights.iter().sum();
            let mut reach = 0u32;
            let mut seat_sum = 0u64;
            for d in 0..draws {
                let beacon = hash_parts("lottery mc beacon", &[&d.to_le_bytes()]);
                let honest: u32 = (0..HONEST)
                    .map(|i| {
                        let msg = [b"pulsar v0 jury lottery".as_slice(), &beacon, &1u64.to_le_bytes(), &(10u64 + d as u64 % 10).to_le_bytes()].concat();
                        let (out, _) = idents[i].key.vrf(&msg);
                        pulsar_node::jury::seats_from_vrf(&out, weights[i], total, params.jury_lambda)
                    })
                    .sum();
                seat_sum += honest as u64;
                reach += (honest >= q) as u32;
            }
            let measured = reach as f64 / draws as f64;
            let analytic = poisson_at_least((1.0 - s) * params.jury_lambda, q);
            eprintln!("lottery s={s}: honest reach quorum {measured:.3} (analytic {analytic:.3}), mean seats {:.2}", seat_sum as f64 / draws as f64);
            json!({ "attacker_gravity_share": s, "draws": draws, "honest_reach_quorum_measured": measured, "analytic": analytic,
                    "honest_seats_mean": seat_sum as f64 / draws as f64, "expected_mean": (1.0 - s) * params.jury_lambda })
        })
        .collect();
    json!({ "study": "attacker jurors vote only for a fake checkpoint block (withholding the real vote)",
            "lottery_monte_carlo": { "kind": "simulated (real VRF and seat draw, random beacons)", "lambda": params.jury_lambda, "quorum_seats": q, "rows": lottery },
            "note": "full-node runs share orbit 1's genesis-fixed beacon across shares, so their few checkpoints are correlated; the lottery Monte Carlo is the cleaner check of the model",
            "setup": { "validators": HONEST + ATTACKERS, "lambda_devnet": 24, "checkpoints_from_orbit": 1, "duration_ms": duration_ms, "kind": "simulated" },
            "rows": rows })
}

/// Network model: who sent a jury vote, as seen by an adversary running a fraction of nodes.
/// Direct broadcast (the MVP) arrives on the juror's own connection. With a stem of random
/// relays (Dandelion-style) the adversary's best link-level guess is the predecessor of the
/// first relay it controls.
fn deanon() -> Value {
    let m = 100usize;
    let votes = 20_000usize;
    let mut rows = Vec::new();
    for &f in &[0.15, 0.20, 0.33] {
        for &stem in &[0usize, 1, 2, 4] {
            let mut rng = ChaCha8Rng::seed_from_u64(99);
            let mut nodes: Vec<usize> = (0..m).collect();
            nodes.shuffle(&mut rng);
            let bad: HashSet<usize> = nodes[..(f * m as f64) as usize].iter().copied().collect();
            let honest: Vec<usize> = (0..m).filter(|i| !bad.contains(i)).collect();
            let (mut hit, mut added_ms) = (0usize, 0u64);
            for _ in 0..votes {
                let origin = *honest.choose(&mut rng).unwrap();
                let mut path = vec![origin];
                for _ in 0..stem {
                    let last = *path.last().unwrap();
                    let mut next = rng.gen_range(0..m);
                    while next == last || next == origin {
                        next = rng.gen_range(0..m);
                    }
                    added_ms += REGION_ONE_WAY_MS[last % 5][next % 5] + rng.gen_range(0..=10);
                    path.push(next);
                }
                // The first adversary node on the path (or any node, at fluff) sees the
                // previous hop as the sender.
                let guess = match path.iter().skip(1).position(|p| bad.contains(p)) {
                    Some(k) => path[k],
                    None => *path.last().unwrap(),
                };
                hit += (guess == origin) as usize;
            }
            let p = hit as f64 / votes as f64;
            rows.push(json!({
                "adversary_node_share": f,
                "stem_hops": stem,
                "per_vote_deanonymization": p,
                "exposed_after_10_votes": 1.0 - (1.0 - p).powi(10),
                "exposed_after_100_votes": 1.0 - (1.0 - p).powi(100),
                "mean_added_latency_ms": added_ms as f64 / votes as f64,
            }));
        }
    }
    json!({ "study": "juror deanonymization from the network (link + timing), 100 nodes in 5 regions",
            "note": "stem 0 = direct broadcast, which is what the MVP devnet does",
            "kind": "simulated (network model, no consensus)", "votes_per_cell": votes, "rows": rows })
}

/// Chance a coalition with gravity share `s` routes a job to itself when it may withhold
/// its own blocks at the end of the routing window. Leading the last k blocks before a beat
/// (probability s^k(1−s)), it can publish or withhold each of them: 2^k candidate routing
/// hashes, of which it keeps the best. Without withholding this is just s.
fn self_route_with_withholding(s: f64) -> f64 {
    (0..40).map(|k| s.powi(k) * (1.0 - s) * (1.0 - (1.0 - s).powf(2f64.powi(k)))).sum()
}

fn demand(duration_ms: u64) -> Value {
    let rows: Vec<Value> = [0.15, 0.20, 0.33]
        .iter()
        .map(|&s| {
            let mut cfg = config(s, Behavior::Honest, 23, duration_ms);
            cfg.users = 2;
            cfg.transfers_per_s = 0.0;
            cfg.job_posts_per_s = vec![0.6, 0.2]; // user 0 = attacker's fake demand, user 1 = honest
            let params = cfg.params.clone();
            let mut sim = Sim::new(cfg);
            sim.run();
            let attacker_account = (HONEST + ATTACKERS) as u32;
            let coalition = |v: u16| v as usize >= HONEST;
            let ledger = &sim.nodes[0].ledger;
            let (mut jobs, mut to_self, mut net) = (0usize, 0usize, 0i64);
            for j in ledger.jobs.values().filter(|j| j.poster == attacker_account && j.status == JobStatus::Done) {
                jobs += 1;
                let burn = (j.fee as f64 * params.fee_burn) as i64;
                net -= j.fee as i64;
                if j.server.map(coalition).unwrap_or(false) {
                    to_self += 1;
                    net += j.fee as i64 - burn + params.job_bonus as i64;
                }
            }
            // Monte Carlo of the exact routing function over the same weights.
            let members: Vec<Member> = (0..HONEST + ATTACKERS)
                .map(|i| Member { id: i as u16, pk: [0u8; 48], weight: sim.cfg.gravity[i] })
                .collect();
            let total = members.iter().map(|m| m.weight).sum();
            let c = Committee { orbit: 0, members, total };
            let draws = 200_000u32;
            let self_routed = (0..draws).filter(|i| coalition(c.pick(&hash_parts("route mc", &[&i.to_le_bytes()])))).count();
            let frac = self_routed as f64 / draws as f64;
            let f = 1_000.0;
            let bf = params.job_bonus as f64 / f;
            let formula = s * ((1.0 - params.fee_burn) + bf) - 1.0;
            let p_w = self_route_with_withholding(s);
            eprintln!("demand s={s}: settled {jobs}, to coalition {to_self}, net {net}, mc frac {frac:.4}");
            json!({
                "coalition_gravity_share": s,
                "fake_jobs_settled": jobs,
                "routed_back_to_coalition": to_self,
                "attacker_net_tokens": net,
                "attacker_net_per_fee_unit": net as f64 / (jobs.max(1) as f64 * f),
                "routing_mc_fraction_to_coalition": frac,
                "formula_return_per_fee_unit": formula,
                "max_safe_bonus_over_fee": 1.0 / s - 1.0 + params.fee_burn,
                "self_route_with_withholding": p_w,
                "formula_return_with_withholding": p_w * ((1.0 - params.fee_burn) + bf) - 1.0,
                "max_safe_bonus_over_fee_with_withholding": 1.0 / p_w - 1.0 + params.fee_burn,
                "fee": f, "burn": params.fee_burn, "bonus": params.job_bonus,
            })
        })
        .collect();
    json!({ "study": "faked demand: a coalition posts paid jobs to itself and hopes routing sends them back",
            "kind": "simulated (full nodes) + Monte Carlo of the routing function", "duration_ms": duration_ms, "rows": rows })
}

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_default();
    let dir: String = arg("--out-dir", "docs/results".to_string());
    let dur: u64 = arg("--duration-ms", 60_000);
    let run = |name: &str, v: Value| {
        let text = serde_json::to_string_pretty(&v).unwrap();
        std::fs::write(format!("{dir}/attack_{name}.json"), &text).unwrap();
        println!("{text}");
    };
    match cmd.as_str() {
        "consensus" => run("consensus", consensus(dur)),
        "jury" => run("jury", jury(dur)),
        "deanon" => run("deanon", deanon()),
        "demand" => run("demand", demand(dur.max(90_000))),
        _ => eprintln!("usage: pulsar-attacks consensus|jury|deanon|demand [--duration-ms N] [--out-dir DIR]"),
    }
}
