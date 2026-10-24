//! Launch a local multi-process devnet, probe it with a light client, and summarize.
//! Every node process exits on its own when the run ends, so nothing is left running.

use pulsar_node::light::{tx_proof, LightClient};
use pulsar_node::net::{light_request, now_ms, LightReq};
use pulsar_node::node::Metrics;
use pulsar_node::params::{devnet_genesis, ChainParams};
use pulsar_node::sim::Dist;
use pulsar_node::types::{encode, Block, Cert, HandoffCert, Member, Tx};
use serde_json::json;
use std::collections::BTreeMap;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let n: u16 = arg("--n", 7);
    let duration_s: u64 = arg("--duration-s", 120);
    let latency: String = arg("--latency", "regions:10".to_string());
    let base_port: u16 = arg("--base-port", 47100);
    let mine: f64 = arg("--mine", 1.0);
    let tps: f64 = arg("--tps", 2.0);
    let jobs: f64 = arg("--jobs", 0.05);
    let miner: String = arg("--miner", "cpu".to_string());
    let out_dir: String = arg("--out-dir", "docs/results/devnet".to_string());
    std::fs::create_dir_all(&out_dir).unwrap();
    let exe = std::env::current_exe().unwrap().parent().unwrap().join("pulsar-node");
    let start_at = now_ms() + 3_000;
    let duration_ms = duration_s * 1000;

    let mut children: Vec<Child> = (0..n)
        .map(|i| {
            Command::new(&exe)
                .args(["--id", &i.to_string(), "--n", &n.to_string(), "--base-port", &base_port.to_string()])
                .args(["--latency", &latency, "--duration-ms", &duration_ms.to_string(), "--start-at-ms", &start_at.to_string()])
                .args(["--mine", &mine.to_string(), "--tps", &tps.to_string(), "--jobs", &jobs.to_string(), "--miner", &miner])
                .args(["--out", &format!("{out_dir}/node-{i}.json")])
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .expect("spawn pulsar-node")
        })
        .collect();
    println!("devnet: {n} nodes, {duration_s}s, latency {latency}, results in {out_dir}");

    // Light-client probe a few seconds before the end, against node 0.
    let probe_at = start_at + duration_ms.saturating_sub(6_000);
    std::thread::sleep(Duration::from_millis(probe_at.saturating_sub(now_ms())));
    let genesis = devnet_genesis(ChainParams::devnet(), n, n as u32, |_| 10_000);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let light = rt.block_on(light_probe(base_port + 1000, &genesis));

    let deadline = start_at + duration_ms + 30_000;
    for c in children.iter_mut() {
        loop {
            if c.try_wait().unwrap().is_some() {
                break;
            }
            if now_ms() > deadline {
                let _ = c.kill();
                let _ = c.wait();
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    let metrics: Vec<Metrics> = (0..n)
        .filter_map(|i| std::fs::read(format!("{out_dir}/node-{i}.json")).ok())
        .filter_map(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .map(|v| serde_json::from_value(v).unwrap_or_default())
        .collect();
    let mut summary = summarize(&metrics, light);
    summary["miner"] = json!(miner);
    let text = serde_json::to_string_pretty(&summary).unwrap();
    std::fs::write(format!("{out_dir}/summary.json"), &text).unwrap();
    println!("{text}");
}

async fn light_probe(port: u16, genesis: &pulsar_node::params::Genesis) -> serde_json::Value {
    let mut lc = LightClient::from_genesis(genesis);
    let Some((certs, wire_handoffs)) = light_request::<Vec<HandoffCert>>(port, &LightReq::Handoffs).await else {
        return json!({"error": "light endpoint unreachable"});
    };
    let followed = certs.iter().take_while(|c| lc.follow(c).is_ok()).count();
    let per_handoff: Vec<usize> = certs.iter().map(|c| encode(c).len()).collect();
    let mut finality_ok = false;
    let mut inclusion_ok = None;
    if let Some((finals, _)) = light_request::<Vec<(Block, Cert)>>(port, &LightReq::Finals).await {
        let trusted: Vec<&(Block, Cert)> = finals.iter().filter(|(b, _)| lc.history.contains_key(&genesis.params.orbit_of(b.header.view))).collect();
        // Most blocks carry no transfer, so pick one that does; checking only the first trusted block left inclusion unchecked (null) whenever it was empty.
        let is_transfer = |t: &Tx| matches!(t, Tx::Transfer { .. });
        let probe = trusted.iter().find(|(b, _)| b.txs.iter().any(is_transfer)).or(trusted.first());
        if let Some((b, c)) = probe {
            let orbit = genesis.params.orbit_of(b.header.view);
            let members = light_request::<Vec<Member>>(port, &LightReq::Committee(orbit)).await.map(|(m, _)| m).unwrap_or_default();
            finality_ok = lc.verify_finality(&b.header, c, &members);
            if let Some((i, tx)) = b.txs.iter().enumerate().find(|(_, t)| is_transfer(t)) {
                inclusion_ok = Some(lc.verify_inclusion(&b.header, tx, i, b.txs.len(), &tx_proof(b, i)));
            }
        }
    }
    let mut samples = Vec::new();
    for (orbit, root) in lc.ticket_roots.clone() {
        if root == [0u8; 32] {
            continue;
        }
        if let Some((tickets, _)) = light_request::<Vec<Vec<u8>>>(port, &LightReq::Tickets(orbit)).await {
            if tickets.is_empty() {
                continue;
            }
            let ids: Vec<_> = tickets.iter().filter_map(|t| pulsar_node::light::ticket_id(t, &genesis.params.slice)).map(|id| pulsar_core::merkle::leaf_hash(&id)).collect();
            let tree = pulsar_core::merkle::MerkleTree::from_leaves(ids);
            let idx = tickets.len() / 2;
            let path = tree.path(idx);
            let t0 = std::time::Instant::now();
            let ok = lc.sample_ticket(orbit, &tickets[idx], idx, tickets.len(), &path);
            samples.push(json!({"orbit": orbit, "ok": ok, "wire_bytes": tickets[idx].len() + 32 * path.len(), "check_us": t0.elapsed().as_micros()}));
        }
    }
    json!({
        "light_client_bytes": lc.bytes,
        "handoff_absent_members": certs.iter().map(|c| c.absent.len()).collect::<Vec<_>>(),
        "handoffs_served": certs.len(),
        "handoffs_followed": followed,
        "handoff_bytes_each": per_handoff,
        "handoff_wire_bytes_total": wire_handoffs,
        "finality_cert_verified": finality_ok,
        "payment_inclusion_verified": inclusion_ok,
        "ticket_samples": samples,
        "validators": genesis.validators.len(),
    })
}

fn summarize(metrics: &[Metrics], light: serde_json::Value) -> serde_json::Value {
    let mut fin = Vec::new();
    let mut not = Vec::new();
    let mut txl = Vec::new();
    let mut dark = Vec::new();
    let (mut cps, mut cps_dark) = (0usize, 0usize);
    let mut by_height: BTreeMap<u64, [u8; 32]> = BTreeMap::new();
    let mut disagreements = 0usize;
    for m in metrics {
        for b in &m.blocks {
            fin.push(b.finalized_ms.saturating_sub(b.proposed_ms));
            not.push(b.notarized_ms.saturating_sub(b.proposed_ms));
            match by_height.get(&b.height) {
                Some(h) if *h != b.hash => disagreements += 1,
                None => {
                    by_height.insert(b.height, b.hash);
                }
                _ => {}
            }
        }
        txl.extend(m.tx_latency_ms.iter().copied());
        for c in &m.checkpoints {
            cps += 1;
            if let Some(d) = c.dark_final_ms {
                cps_dark += 1;
                dark.push(d.saturating_sub(c.block_proposed_ms));
            }
        }
    }
    let heights: Vec<u64> = metrics.iter().map(|m| m.blocks.last().map(|b| b.height).unwrap_or(0)).collect();
    // Share of one core each node's state machine and miner thread kept busy.
    let share = |us: u64, m: &Metrics| (us as f64 / 1000.0 / m.run_ms.max(1) as f64 * 1000.0).round() / 1000.0;
    let handler_core: Vec<f64> = metrics.iter().map(|m| share(m.handler_us, m)).collect();
    let mining_core: Vec<f64> = metrics.iter().map(|m| share(m.mining_us, m)).collect();
    let events: Vec<&String> = metrics.first().map(|m| m.ledger_events.iter().collect()).unwrap_or_default();
    let count = |p: &str| events.iter().filter(|e| e.starts_with(p)).count();
    json!({
        "nodes_reporting": metrics.len(),
        "tickets_by_kind": metrics.first().map(|m| m.tickets_by_kind),
        "beacons": metrics.first().map(|m| json!({ "from_vdf": m.beacons_by_vdf, "fallback": m.beacons_by_fallback })),
        "final_heights": heights,
        "height_disagreements": disagreements,
        "finality_ms": Dist::of(fin),
        "notarize_ms": Dist::of(not),
        "tx_latency_ms": Dist::of(txl),
        "dark_finality_ms": Dist::of(dark),
        "checkpoints_dark_final": cps_dark,
        "checkpoints_total": cps,
        "orbits_started": count("OrbitStarted"),
        "jobs_routed": count("JobRouted"),
        "jobs_settled": count("JobSettled"),
        "slashes": count("Slashed"),
        "nullified_views": metrics.iter().map(|m| m.nullified_views).sum::<usize>(),
        "state_machine_core_share": handler_core,
        "miner_core_share": mining_core,
        "light_client": light,
    })
}
