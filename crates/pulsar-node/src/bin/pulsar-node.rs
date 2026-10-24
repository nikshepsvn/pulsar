//! One devnet node process. Usually started by `pulsar-devnet`, not by hand.

use pulsar_node::net::{run_node, LatencySpec, NodeOpts};
use pulsar_node::params::{devnet_genesis, ChainParams};

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let n: u16 = arg("--n", 7);
    let opts = NodeOpts {
        id: arg("--id", 0),
        n,
        base_port: arg("--base-port", 47000),
        latency: LatencySpec::parse(&arg("--latency", "const:50".to_string())).expect("latency: const:D | uniform:A:B | regions:JITTER"),
        duration_ms: arg("--duration-ms", 60_000),
        start_at_ms: arg("--start-at-ms", 0),
        mining_jobs_per_s: arg("--mine", 1.0),
        transfers_per_s: arg("--tps", 2.0),
        job_posts_per_s: arg("--jobs", 0.05),
        gpu_miner: arg("--miner", "cpu".to_string()) == "metal",
    };
    let out: String = arg("--out", format!("node-{}.json", opts.id));
    let genesis = devnet_genesis(ChainParams::devnet(), n, n as u32, |_| 10_000);
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let metrics = rt.block_on(run_node(opts, genesis));
    std::fs::write(&out, serde_json::to_vec(&metrics).unwrap()).expect("write metrics");
    rt.shutdown_timeout(std::time::Duration::from_millis(200));
}
