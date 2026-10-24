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
    // Also time Construction T (needs s a multiple of 32, e.g. --s 288 at r = 256).
    let telescoped = arg("--telescoped", 0) != 0;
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
    let mut pure_s = Vec::new();
    let mut tele_s = Vec::new();
    let mut skip_s = Vec::new();
    let (mut tele_kernel_s, mut skip_kernel_s, mut tele_prep_s) = (Vec::new(), Vec::new(), Vec::new());
    let mut tele_mismatches = 0usize;
    let (ap, bp) = job.noisy_inputs();
    let mut useful_mismatches = 0usize;
    let slots = if telescoped { 6 } else { 4 };
    // Rotate the order every iteration so GPU heat doesn't always land on the same config.
    for it in 0..iters {
        for slot in 0..slots {
            match (slot + it) % slots {
                0 => {
                    let run = miner.mine_job(&job, Output::TicketsOnly)?;
                    mine_s.push(run.mine_time.as_secs_f64());
                    noise_s.push(run.noise_time.as_secs_f64());
                    pure_s.push((run.noise_time + run.mine_time).as_secs_f64());
                }
                4 => {
                    let run = miner.mine_job(&job, Output::Telescoped)?;
                    tele_s.push((run.noise_time + run.correction_prep_time + run.mine_time).as_secs_f64());
                    tele_kernel_s.push(run.mine_time.as_secs_f64());
                    tele_prep_s.push(run.correction_prep_time.as_secs_f64());
                    if tele_s.len() == 1 {
                        let ab = run.product.as_ref().unwrap();
                        for k in 0..256usize {
                            let (x, y) = ((k * 977) % n, (k * 613 + 11) % n);
                            let want: i64 = (0..n).map(|q| job.a[x * n + q] as i64 * job.b[q * n + y] as i64).sum();
                            tele_mismatches += (ab[x * n + y] as i64 != want) as usize;
                        }
                    }
                }
                5 => {
                    let run = miner.mine_job(&job, Output::TelescopedSkipLast)?;
                    skip_s.push((run.noise_time + run.correction_prep_time + run.mine_time).as_secs_f64());
                    skip_kernel_s.push(run.mine_time.as_secs_f64());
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
                3 => gemm_s.push(miner.gemm_time(&ap, &bp, n)?.as_secs_f64()),
                _ => unreachable!(),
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

    // Construction T. Tickets now cover the whole depth D = n + 4s (four int8 limb layers of
    // depth s), so compare cost per unit of ticketed depth. With inputs bound to jobs or the
    // beacon nobody knows its product, so the useful miner competes with pure mining per unit
    // (ideal ratio 1). With self-chosen inputs a miner that knows its product skips the last
    // layer (floor D / (D − s)).
    let tele = telescoped.then(|| {
        let depth = (n + pulsar_core::telescoped::LAYERS as usize * s) as f64;
        let ratios = |t: f64, k: f64, pu: f64, u: f64| {
            json!({ "per_depth_vs_pure_mining": (t / depth) / (pu / n as f64),
                    "vs_known_product_miner": t / k,
                    "today_useful_vs_pure": u / pu })
        };
        let summary = ratios(med(&mut tele_s.clone()), med(&mut skip_s.clone()), med(&mut pure_s.clone()), useful);
        let best = ratios(min(&tele_s), min(&skip_s), min(&pure_s), min(&useful_s));
        // The mine kernel alone: what a build that fuses the correction set-up into the noise
        // kernels would approach. Set-up is reported separately.
        let kernel = ratios(med(&mut tele_kernel_s.clone()), med(&mut skip_kernel_s.clone()), mine, useful_mine);
        json!({
            "depth_total": depth,
            "floor_vs_known_product_miner": depth / (depth - s as f64),
            "pipeline_ms": med(&mut tele_s.clone()) * 1e3,
            "skip_last_pipeline_ms": med(&mut skip_s.clone()) * 1e3,
            "pure_pipeline_ms": med(&mut pure_s.clone()) * 1e3,
            "ratios_median": summary,
            "ratios_best_samples": best,
            "ratios_kernel_only_median": kernel,
            "kernel_ms": med(&mut tele_kernel_s.clone()) * 1e3,
            "prep_ms": med(&mut tele_prep_s.clone()) * 1e3,
            "product_mismatches_of_256": tele_mismatches,
            "samples": { "telescoped_ms": tele_s.iter().map(|x| x * 1e3).collect::<Vec<_>>(),
                         "skip_last_ms": skip_s.iter().map(|x| x * 1e3).collect::<Vec<_>>(),
                         "pure_ms": pure_s.iter().map(|x| x * 1e3).collect::<Vec<_>>() },
        })
    });

    let report = json!({
        "telescoped": tele,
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
