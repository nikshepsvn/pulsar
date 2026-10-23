//! Mine one design-parameter job on the CPU and print a winning ticket as JSON, plus the
//! intermediate values a second implementation (the landing page's JS verifier) must reproduce.
//!
//! cargo run --release -p pulsar-core --example dump_ticket > site/ticket.json

use pulsar_core::hash::hash_parts;
use pulsar_core::matrix::sample_matrix;
use pulsar_core::mine_cpu::all_scores;
use pulsar_core::noise::{a_prime_block, b_prime_block};
use pulsar_core::params::SliceParams;
use pulsar_core::slice::{fold, slice_product, target_for_rate, ticket_hash};
use pulsar_core::ticket::{verify, MinerJob};

/// One win per 4,096 slices, so a 65,536-slice job expects 16 winners.
const SLICES_PER_WIN: f64 = 4096.0;

fn main() {
    let p = SliceParams::default_design();
    let beacon = hash_parts("pulsar landing demo", &[b"beacon"]);
    let miner = hash_parts("pulsar landing demo", &[b"miner"]);
    let job = MinerJob::new(p, beacon, miner, sample_matrix(p.n, 1), sample_matrix(p.n, 2));
    let (ap, bp) = job.noisy_inputs();
    let scores = all_scores(&ap, &bp, &job.seed, &p);

    let target = target_for_rate(SLICES_PER_WIN);
    let winners: Vec<usize> = (0..scores.len()).filter(|&k| scores[k] < target).collect();
    let (nb, nc) = (p.row_blocks(), p.chunks());
    let k = winners[0];
    let (i, j, l) = (k / (nb * nc), (k % (nb * nc)) / nc, k % nc);
    let ticket = job.ticket(i as u32, j as u32, l as u32);

    // Timings are left out on purpose: bench_verify measures them on an idle machine.
    verify(&ticket, &p, target).expect("winning ticket verifies");

    // Intermediates for cross-checking another implementation step by step.
    let seed = ticket.seed();
    let a2 = a_prime_block(&ticket.a_block, &seed, &p, i, l);
    let b2 = b_prime_block(&ticket.b_block, &seed, &p, l, j);
    let entries = slice_product(&a2, &b2, p.t, p.r);
    let folded = fold(&entries);
    let hash = ticket_hash(&seed, i as u32, j as u32, l as u32, folded);
    let bytes = ticket.to_bytes();

    let out = serde_json::json!({
        "params": {"n": p.n, "t": p.t, "r": p.r, "s": p.s, "noise": "PermPath"},
        "slices": scores.len(),
        "slices_per_win": SLICES_PER_WIN,
        "target": target.to_string(),
        "winners": winners.len(),
        "winners_ijl": winners.iter().map(|&w| [w / (nb * nc), (w % (nb * nc)) / nc, w % nc]).collect::<Vec<_>>(),
        "i": i, "j": j, "l": l,
        "seed": hex::encode(seed),
        "a_prime_first8": &a2[..8],
        "b_prime_first8": &b2[..8],
        "entries_first4": &entries[..4],
        "fold": [folded.0, folded.1],
        "hash": hex::encode(hash),
        "score": scores[k].to_string(),
        "ticket_bytes": bytes.len(),
        "ticket_hex": hex::encode(&bytes),
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
