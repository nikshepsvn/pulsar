//! M0 benchmark: GPU mining throughput, overhead versus a plain GEMM, and CPU ticket
//! verification cost. Writes JSON to the path given by --out.

use pulsar_core::matrix::sample_matrix;
use pulsar_core::slice::target_for_rate;
use pulsar_core::ticket::{verify, MinerJob};
use pulsar_core::{NoiseKind, SliceParams};
use pulsar_metal::{GpuMiner, Output};
use serde_json::json;
use std::time::Instant;

fn arg(name: &str, default: usize) -> usize {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn out_path() -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == "--out").and_then(|i| args.get(i + 1).cloned())
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn main() -> Result<(), String> {
    let n = arg("--n", 4096);
    let iters = arg("--iters", 5);
    let r = arg("--r", 256);
    let s = arg("--s", r + 1);
    let verify_samples = arg("--verify", 300);
    let p = SliceParams { n, t: 64, r, s, noise: NoiseKind::PermPath };
    p.validate()?;
    let miner = GpuMiner::new()?;
    println!("device: {} | n={n} t=64 r={r} s={s}", miner.device_name());

    let t_prep = Instant::now();
    let job = MinerJob::new(p, [5; 32], [6; 32], sample_matrix(n, 21), sample_matrix(n, 22));
    let prep = t_prep.elapsed().as_secs_f64();

    let warm = miner.mine_job(&job, Output::TicketsOnly)?;
    // Cross-check: GPU scores must equal what an independent CPU verifier computes.
    let nb = p.row_blocks();
    let nc = p.chunks();
    let mut mismatches = 0usize;
    for k in 0..64usize {
        let (i, j, l) = ((k * 7) % nb, (k * 13 + 5) % nb, (k * 3) % nc);
        let gpu = warm.scores[(i * nb + j) * nc + l];
        let cpu = verify(&job.ticket(i as u32, j as u32, l as u32), &p, u64::MAX).map_err(|e| format!("{e:?}"))?;
        mismatches += (gpu != cpu) as usize;
    }

    let mut mine_s = Vec::new();
    let mut mine_c_s = Vec::new();
    let mut useful_s = Vec::new();
    let mut prep_s = Vec::new();
    let mut prep_cpu_s = Vec::new();
    let mut useful_mine_s = Vec::new();
    let mut noise_s = Vec::new();
    let mut gemm_s = Vec::new();
    let (ap, bp) = job.noisy_inputs();
    let mut useful_mismatches = 0usize;
    // Rotate the order every iteration so GPU heat doesn't always land on the same config.
    for it in 0..iters {
        for slot in 0..4 {
            match (slot + it) % 4 {
                0 => {
                    let run = miner.mine_job(&job, Output::TicketsOnly)?;
                    mine_s.push(run.mine_time.as_secs_f64());
                    noise_s.push(run.noise_time.as_secs_f64());
                }
                1 => mine_c_s.push(miner.mine_job(&job, Output::NoisyProduct)?.mine_time.as_secs_f64()),
                2 => {
                    let run_u = miner.mine_job(&job, Output::UsefulProduct)?;
                    useful_s.push((run_u.noise_time + run_u.correction_prep_time + run_u.mine_time).as_secs_f64());
                    prep_s.push(run_u.correction_prep_time.as_secs_f64());
                    prep_cpu_s.push(run_u.correction_cpu_time.as_secs_f64());
                    useful_mine_s.push(run_u.mine_time.as_secs_f64());
                    if it == 0 {
                        // Spot-check the recovered A·B against an exact CPU dot product.
                        let ab = run_u.product.as_ref().unwrap();
                        for k in 0..256usize {
                            let (x, y) = ((k * 977) % n, (k * 613 + 11) % n);
                            let want: i64 = (0..n).map(|q| job.a[x * n + q] as i64 * job.b[q * n + y] as i64).sum();
                            useful_mismatches += (ab[x * n + y] as i64 != want) as usize;
                        }
                    }
                }
                _ => gemm_s.push(miner.gemm_time(&ap, &bp, n)?.as_secs_f64()),
            }
        }
    }
    // Raw samples, so a run on a shared GPU can be judged by its minimum (the run least
    // disturbed by other work) as well as its median.
    let samples = json!({ "mine_ms": mine_s.iter().map(|x| x * 1e3).collect::<Vec<_>>(),
                          "mine_with_product_ms": mine_c_s.iter().map(|x| x * 1e3).collect::<Vec<_>>(),
                          "noise_apply_ms": noise_s.iter().map(|x| x * 1e3).collect::<Vec<_>>(),
                          "useful_pipeline_ms": useful_s.iter().map(|x| x * 1e3).collect::<Vec<_>>(),
                          "gemm_ms": gemm_s.iter().map(|x| x * 1e3).collect::<Vec<_>>() });
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let mins = json!({ "gemm_ms": min(&gemm_s) * 1e3, "mine_ms": min(&mine_s) * 1e3, "mine_with_product_ms": min(&mine_c_s) * 1e3,
                       "noise_apply_ms": min(&noise_s) * 1e3, "useful_pipeline_ms": min(&useful_s) * 1e3,
                       "overhead_mine_vs_gemm": min(&mine_c_s) / min(&gemm_s) - 1.0,
                       "overhead_incl_noise_vs_gemm": (min(&mine_c_s) + min(&noise_s)) / min(&gemm_s) - 1.0,
                       "overhead_useful_vs_gemm": min(&useful_s) / min(&gemm_s) - 1.0 });
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let (mine, mine_c, noise, gemm) = (med(&mut mine_s), med(&mut mine_c_s), med(&mut noise_s), med(&mut gemm_s));
    let (useful, corr_prep, corr_cpu, useful_mine) = (med(&mut useful_s), med(&mut prep_s), med(&mut prep_cpu_s), med(&mut useful_mine_s));
    let macs = (n as f64).powi(3);
    let slices = p.slices_per_gemm() as f64;

    // Ticket verification on one CPU core: build tickets, then time verify() alone.
    let target = target_for_rate(1.0);
    let tickets: Vec<_> = (0..verify_samples)
        .map(|k| job.ticket(((k * 11) % nb) as u32, ((k * 29 + 1) % nb) as u32, ((k * 5) % nc) as u32))
        .collect();
    let sizes: Vec<usize> = tickets.iter().map(|t| t.to_bytes().len()).collect();
    let mut verify_us: Vec<f64> = tickets
        .iter()
        .map(|t| {
            let t0 = Instant::now();
            let r = verify(std::hint::black_box(t), &p, target);
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            assert!(r.is_ok());
            dt
        })
        .collect();
    verify_us.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let report = json!({
        "device": miner.device_name(),
        "params": { "n": n, "t": 64, "r": r, "s": s, "noise": "PermPath" },
        "iters": iters,
        "cpu_prep_s": prep,
        "gpu_cpu_score_mismatches_of_64": mismatches,
        "noise_apply_ms": noise * 1e3,
        "mine_ms": mine * 1e3,
        "mine_with_product_ms": mine_c * 1e3,
        "gemm_baseline_ms": gemm * 1e3,
        "gemm_tmacs": macs / gemm / 1e12,
        "mine_tmacs": macs / mine / 1e12,
        "slices_per_s": slices / mine,
        "overhead_mine_vs_gemm": mine_c / gemm - 1.0,
        "overhead_incl_noise_vs_gemm": (mine_c + noise) / gemm - 1.0,
        "correction": "fused: L.R subtracted inside the mine kernel; L, R built on the GPU",
        "correction_prep_ms": corr_prep * 1e3,
        "correction_prep_cpu_ms": corr_cpu * 1e3,
        "useful_mine_ms": useful_mine * 1e3,
        "correction_theoretical_macs_fraction": ((2 * s + 31) / 32 * 32) as f64 / n as f64,
        "useful_pipeline_ms": useful * 1e3,
        "overhead_useful_vs_gemm": useful / gemm - 1.0,
        "useful_product_mismatches_of_256": useful_mismatches,
        "min_of_samples": mins,
        "samples": samples,
        "verify_us": { "p50": percentile(&verify_us, 0.5), "p90": percentile(&verify_us, 0.9),
                       "p99": percentile(&verify_us, 0.99), "mean": verify_us.iter().sum::<f64>() / verify_us.len() as f64,
                       "samples": verify_us.len() },
        "ticket_bytes": { "min": sizes.iter().min(), "max": sizes.iter().max() },
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    if let Some(path) = out_path() {
        std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).map_err(|e| e.to_string())?;
    }
    Ok(())
}
