//! Benchmarks against the Phase 2 targets.
//!   pulsar-bench verify   --out FILE   ticket verification cost (one CPU core)
//!   pulsar-bench handoff  --out FILE   light-client bytes per handoff and per year
//!   pulsar-bench sim      --out FILE   simulated finality across latency models and sizes
//!   pulsar-bench vdf      --out FILE   beacon VDF: evaluation and verification time per step

use pulsar_core::matrix::sample_matrix;
use pulsar_core::telescoped::{telescope, verify_corr, LAYERS};
use pulsar_core::ticket::{verify, MinerJob};
use pulsar_core::{NoiseKind, SliceParams};
use pulsar_node::light::{build_handoff, LightClient};
use pulsar_node::params::{devnet_genesis, identity, ChainParams};
use pulsar_node::sim::{Latency, Sim, SimConfig};
use pulsar_node::types::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// Median-friendly timing of `check` over every ticket, after warming caches on the first 20.
fn time_checks<T>(tickets: &[T], check: impl Fn(&T)) -> Value {
    tickets.iter().take(20).for_each(&check);
    let mut us: Vec<f64> = tickets
        .iter()
        .map(|t| {
            let t0 = Instant::now();
            check(std::hint::black_box(t));
            t0.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    let mean = us.iter().sum::<f64>() / us.len() as f64;
    json!({ "mean": mean, "p50": pct(&mut us, 0.5), "p90": pct(&mut us, 0.9), "p99": pct(&mut us, 0.99) })
}

/// Every kind of ticket a validator checks: a job's (committed inputs, opened with Merkle
/// paths), fallback mining's (inputs regenerated from beacon, miner and nonce) and
/// Construction T's correction layers (routed jobs only). s = 288 is T's depth (a multiple of 32
/// for the GPU), as the devnet runs.
fn bench_verify() -> Value {
    let cases = [
        ("devnet", ChainParams::devnet().slice),
        ("design", SliceParams { n: 4096, t: 64, r: 256, s: 288, noise: NoiseKind::PermPath }),
    ];
    let samples = arg("--samples", 1000usize);
    let mut rows = Vec::new();
    for (name, p) in cases {
        let nb = p.row_blocks();
        let pick = |k: usize| (((k * 7) % nb) as u32, ((k * 13 + 3) % nb) as u32, (k % p.chunks()) as u32);
        let row = |kind: &str, bytes: usize, verify_us: Value| {
            json!({ "params": name, "kind": kind, "n": p.n, "t": p.t, "r": p.r, "s": p.s, "samples": samples, "ticket_bytes": bytes, "verify_us": verify_us })
        };
        let job = MinerJob::new(p, [1; 32], [2; 32], sample_matrix(p.n, 31), sample_matrix(p.n, 32));
        let tickets: Vec<_> = (0..samples).map(|k| { let (i, j, l) = pick(k); job.ticket(i, j, l) }).collect();
        rows.push(row("committed", tickets[0].to_bytes().len(), time_checks(&tickets, |t| { verify(t, &p, u64::MAX).unwrap(); })));
        let fb = MinerJob::fallback(p, [1; 32], [2; 32], 1);
        let tickets: Vec<_> = (0..samples).map(|k| { let (i, j, l) = pick(k); fb.ticket(i, j, l) }).collect();
        rows.push(row("fallback", tickets[0].to_bytes().len(), time_checks(&tickets, |t| { verify(t, &p, u64::MAX).unwrap(); })));
        // A routed job's correction, with the job's inputs in hand as a validator keeps them
        // while the job is live.
        let tel = telescope(&job);
        let tickets: Vec<_> = (0..samples).map(|k| { let (i, j, _) = pick(k); job.corr_ticket(&tel, i, j, (k % LAYERS as usize) as u8, 32) }).collect();
        rows.push(row("correction", tickets[0].to_bytes().len(), time_checks(&tickets, |t| { verify_corr(t, &p, u64::MAX, &job.a, &job.b).unwrap(); })));
    }
    json!({ "bench": "ticket verification, one CPU core", "cases": rows })
}

/// The beacon VDF on one core: evaluation is sequential square roots, verification one
/// squaring per step; the ratio is what lets every node check what one node computed.
fn bench_vdf() -> Value {
    use pulsar_crypto::vdf;
    let rows: Vec<Value> = [1u64 << 14, 1 << 16, 1 << 18]
        .into_iter()
        .map(|steps| {
            let seed = [steps as u8; 32];
            let t0 = Instant::now();
            let y = vdf::evaluate(&seed, steps);
            let eval_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            assert!(vdf::verify(&seed, steps, &y));
            let verify_s = t1.elapsed().as_secs_f64();
            json!({ "steps": steps, "evaluate_s": eval_s, "verify_s": verify_s, "ratio": eval_s / verify_s,
                    "evaluate_us_per_step": eval_s * 1e6 / steps as f64 })
        })
        .collect();
    json!({ "bench": "Sloth VDF over 2^127 - 1, one CPU core", "rows": rows })
}

fn bench_handoff() -> Value {
    const ORBITS_PER_YEAR: f64 = 365.25 * 24.0; // one-hour orbits
    let mut rows = Vec::new();
    for &n in &[4u16, 7, 16, 50, 100, 150, 500, 1000] {
        let genesis = devnet_genesis(ChainParams::devnet(), n, 0, |_| 10_000);
        let members: Vec<Member> = genesis.validators.iter().map(|v| Member { id: v.id, pk: v.pk, weight: v.gravity }).collect();
        let next = committee_digest(&members);
        let digest = handoff_digest(1, &next, &[7u8; 32]);
        let sigs: Vec<[u8; 96]> = (0..n).map(|i| identity(i).key.sign(&digest)).collect();
        // The format this replaces carried the whole next committee and a signer bitmap.
        let list_bytes = encode(&members).len();
        let previous_bytes = 8 + list_bytes + 32 + 8 + (n as usize).div_ceil(8) + 96;
        let absent_counts: Vec<usize> = [0usize, 1, (n as usize).div_ceil(100), (n as usize * 5).div_ceil(100)].into_iter().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        for absent in absent_counts {
            let signed: BTreeMap<u16, [u8; 96]> = (0..n - absent as u16).map(|i| (i, sigs[i as usize])).collect();
            let Some(cert) = build_handoff(1, &members, next, [7u8; 32], &signed) else { continue };
            let mut lc = LightClient::from_genesis(&genesis);
            let t0 = Instant::now();
            let ok = lc.follow(&cert).is_ok();
            let verify_ms = t0.elapsed().as_secs_f64() * 1e3;
            let bytes = encode(&cert).len() as f64;
            // Skipping sends the trusted and the claimed member lists as well.
            let skip_bytes = bytes + 2.0 * list_bytes as f64;
            rows.push(json!({
                "committee": n,
                "absent": absent,
                "verified": ok,
                "verify_ms": verify_ms,
                "handoff_bytes": bytes,
                "previous_format_bytes": previous_bytes,
                "mb_per_year_every_orbit": bytes * ORBITS_PER_YEAR / 1e6,
                "previous_mb_per_year_every_orbit": previous_bytes as f64 * ORBITS_PER_YEAR / 1e6,
                "mb_per_year_skip_daily": skip_bytes * 365.25 / 1e6,
                "mb_per_year_skip_weekly": skip_bytes * 52.18 / 1e6,
            }));
        }
    }
    json!({ "bench": "light-client handoffs (real BLS aggregates; committee digests, absent members with Merkle paths)", "orbit": "1 hour", "rows": rows })
}

fn bench_sim() -> Value {
    let runs: Vec<(u16, &str, Latency, f64)> = vec![
        (7, "const 50 ms", Latency::Constant(50), 0.0),
        (7, "uniform 40-150 ms", Latency::Uniform { min: 40, max: 150 }, 0.0),
        (7, "5 regions + 10 ms jitter", regions(7), 0.0),
        (13, "5 regions + 10 ms jitter", regions(13), 0.0),
        (19, "5 regions + 10 ms jitter", regions(19), 0.0),
        (7, "5 regions + 10 ms jitter, 5% loss", regions(7), 0.05),
        (13, "5 regions + 10 ms jitter, 5% loss", regions(13), 0.05),
    ];
    let duration = arg("--duration-ms", 60_000u64);
    let rows: Vec<Value> = runs
        .into_iter()
        .map(|(n, name, lat, drop)| {
            let mut cfg = SimConfig::small(n);
            cfg.latency = lat;
            cfg.drop_rate = drop;
            cfg.duration_ms = duration;
            cfg.mining_jobs_per_s = vec![1.0; n as usize];
            let t0 = Instant::now();
            let mut sim = Sim::new(cfg);
            sim.run();
            let r = sim.report();
            eprintln!("sim n={n} {name}: finality p50 {} ms ({:.0}s wall)", r.finality_ms.p50, t0.elapsed().as_secs_f64());
            json!({ "validators": n, "latency": name, "drop_rate": drop, "dropped": sim.dropped, "report": r })
        })
        .collect();
    json!({ "bench": "simulated finality (virtual time; network only, compute excluded)", "duration_ms": duration, "runs": rows })
}

fn regions(n: u16) -> Latency {
    use pulsar_node::net::REGION_ONE_WAY_MS;
    Latency::Regions {
        region_of: (0..n as usize).map(|i| i % 5).collect(),
        one_way_ms: REGION_ONE_WAY_MS.iter().map(|r| r.to_vec()).collect(),
        jitter_ms: 10,
    }
}

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_default();
    let out: String = arg("--out", String::new());
    let result = match cmd.as_str() {
        "verify" => bench_verify(),
        "handoff" => bench_handoff(),
        "sim" => bench_sim(),
        "vdf" => bench_vdf(),
        _ => {
            eprintln!("usage: pulsar-bench verify|handoff|sim|vdf [--out FILE]");
            std::process::exit(2);
        }
    };
    let text = serde_json::to_string_pretty(&result).unwrap();
    if !out.is_empty() {
        std::fs::write(&out, &text).unwrap();
    }
    println!("{text}");
}
