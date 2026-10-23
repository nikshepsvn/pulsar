//! Benchmarks against the Phase 2 targets.
//!   pulsar-bench verify   --out FILE   ticket verification cost (one CPU core)
//!   pulsar-bench handoff  --out FILE   light-client bytes per handoff and per year
//!   pulsar-bench sim      --out FILE   simulated finality across latency models and sizes

use pulsar_core::matrix::sample_matrix;
use pulsar_core::ticket::{verify, MinerJob};
use pulsar_core::{NoiseKind, SliceParams};
use pulsar_crypto::bls;
use pulsar_node::light::LightClient;
use pulsar_node::params::{devnet_genesis, identity, ChainParams};
use pulsar_node::sim::{Latency, Sim, SimConfig};
use pulsar_node::types::*;
use serde_json::{json, Value};
use std::time::Instant;

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn bench_verify() -> Value {
    let cases = [
        ("devnet", SliceParams { n: 512, t: 64, r: 256, s: 257, noise: NoiseKind::PermPath }),
        ("design", SliceParams::default_design()),
    ];
    let samples = arg("--samples", 1000usize);
    let rows: Vec<Value> = cases
        .iter()
        .map(|(name, p)| {
            let job = MinerJob::new(*p, [1; 32], [2; 32], sample_matrix(p.n, 31), sample_matrix(p.n, 32));
            let nb = p.row_blocks();
            let tickets: Vec<_> = (0..samples).map(|k| job.ticket(((k * 7) % nb) as u32, ((k * 13 + 3) % nb) as u32, (k % p.chunks()) as u32)).collect();
            for t in tickets.iter().take(20) {
                verify(t, p, u64::MAX).unwrap(); // warm caches
            }
            let mut us: Vec<f64> = tickets
                .iter()
                .map(|t| {
                    let t0 = Instant::now();
                    verify(std::hint::black_box(t), p, u64::MAX).unwrap();
                    t0.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            let bytes = tickets[0].to_bytes().len();
            let mean = us.iter().sum::<f64>() / us.len() as f64;
            json!({ "params": name, "n": p.n, "t": p.t, "r": p.r, "s": p.s, "samples": samples, "ticket_bytes": bytes,
                    "verify_us": { "mean": mean, "p50": pct(&mut us, 0.5), "p90": pct(&mut us, 0.9), "p99": pct(&mut us, 0.99) } })
        })
        .collect();
    json!({ "bench": "ticket verification, one CPU core", "cases": rows })
}

fn bench_handoff() -> Value {
    const ORBITS_PER_YEAR: f64 = 365.25 * 24.0; // one-hour orbits
    let rows: Vec<Value> = [4u16, 7, 16, 50, 100, 150]
        .iter()
        .map(|&n| {
            let genesis = devnet_genesis(ChainParams::devnet(), n, 0, |_| 10_000);
            let members: Vec<Member> = (0..n).map(|i| Member { id: i, pk: identity(i).key.pk, weight: 10_000 }).collect();
            let digest = handoff_digest(1, &committee_root(&members), &[7u8; 32]);
            let signers = (2 * n as usize) / 3 + 1;
            let mut bits = vec![0u8; (n as usize).div_ceil(8)];
            let sigs: Vec<[u8; 96]> = (0..signers)
                .map(|i| {
                    bitmap_set(&mut bits, i);
                    identity(i as u16).key.sign(&digest)
                })
                .collect();
            let cert = HandoffCert { orbit: 1, next: members.clone(), ticket_root: [7u8; 32], signers: bits, agg: bls::aggregate(&sigs).unwrap() };
            let mut lc = LightClient::from_genesis(&genesis);
            let t0 = Instant::now();
            let ok = lc.follow(&cert).is_ok();
            let verify_ms = t0.elapsed().as_secs_f64() * 1e3;
            let cert_bytes = encode(&cert).len() as f64;
            let list_bytes = encode(&members).len() as f64;
            json!({
                "committee": n,
                "verified": ok,
                "verify_ms": verify_ms,
                "handoff_bytes": cert_bytes,
                "mb_per_year_every_orbit": cert_bytes * ORBITS_PER_YEAR / 1e6,
                "mb_per_year_skip_daily": (cert_bytes + list_bytes) * 365.25 / 1e6,
                "mb_per_year_skip_weekly": (cert_bytes + list_bytes) * 52.18 / 1e6,
            })
        })
        .collect();
    json!({ "bench": "light-client handoffs (real BLS aggregates, explicit committee lists)", "orbit": "1 hour", "rows": rows })
}

fn bench_sim() -> Value {
    let runs: Vec<(u16, &str, Latency)> = vec![
        (7, "const 50 ms", Latency::Constant(50)),
        (7, "uniform 40-150 ms", Latency::Uniform { min: 40, max: 150 }),
        (7, "5 regions + 10 ms jitter", regions(7)),
        (13, "5 regions + 10 ms jitter", regions(13)),
        (19, "5 regions + 10 ms jitter", regions(19)),
    ];
    let duration = arg("--duration-ms", 60_000u64);
    let rows: Vec<Value> = runs
        .into_iter()
        .map(|(n, name, lat)| {
            let mut cfg = SimConfig::small(n);
            cfg.latency = lat;
            cfg.duration_ms = duration;
            cfg.mining_jobs_per_s = vec![1.0; n as usize];
            let t0 = Instant::now();
            let mut sim = Sim::new(cfg);
            sim.run();
            let r = sim.report();
            eprintln!("sim n={n} {name}: finality p50 {} ms ({:.0}s wall)", r.finality_ms.p50, t0.elapsed().as_secs_f64());
            json!({ "validators": n, "latency": name, "report": r })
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
        _ => {
            eprintln!("usage: pulsar-bench verify|handoff|sim [--out FILE]");
            std::process::exit(2);
        }
    };
    let text = serde_json::to_string_pretty(&result).unwrap();
    if !out.is_empty() {
        std::fs::write(&out, &text).unwrap();
    }
    println!("{text}");
}
