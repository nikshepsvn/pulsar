//! Real multi-process devnet transport: TCP full mesh on localhost with emulated WAN delay.
//!
//! Each directed link has its own sender task that holds every frame until
//! `max(previous due time, now + one-way delay)`, so links stay FIFO under jitter. Clocks are
//! wall-clock milliseconds, shared by all processes on this machine.

use crate::node::{JobWork, MinedJob, Node, Out, TimerKind};
use crate::params::{user_key, Genesis};
use crate::types::*;
use pulsar_core::matrix::sample_matrix;
use pulsar_core::ticket::MinerJob;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64
}

/// Assumed one-way delays (ms) between five regions: roughly half of typical public
/// inter-region round-trip times. An input assumption, not a measurement.
pub const REGIONS: [&str; 5] = ["us-east", "us-west", "eu-west", "ap-northeast", "sa-east"];
pub const REGION_ONE_WAY_MS: [[u64; 5]; 5] = [
    [2, 33, 38, 75, 60],
    [33, 2, 70, 52, 90],
    [38, 70, 2, 115, 95],
    [75, 52, 115, 2, 140],
    [60, 90, 95, 140, 2],
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum LatencySpec {
    Constant(u64),
    Uniform(u64, u64),
    /// Node i sits in region i % 5; plus uniform jitter up to the given ms.
    Regions(u64),
}

impl LatencySpec {
    pub fn parse(s: &str) -> Option<Self> {
        let parts: Vec<&str> = s.split(':').collect();
        match parts.as_slice() {
            ["const", d] => d.parse().ok().map(LatencySpec::Constant),
            ["uniform", a, b] => Some(LatencySpec::Uniform(a.parse().ok()?, b.parse().ok()?)),
            ["regions", j] => j.parse().ok().map(LatencySpec::Regions),
            _ => None,
        }
    }

    fn sample(&self, from: usize, to: usize, rng: &mut ChaCha8Rng) -> u64 {
        match self {
            LatencySpec::Constant(d) => *d,
            LatencySpec::Uniform(a, b) => rng.gen_range(*a..=*b),
            LatencySpec::Regions(j) => REGION_ONE_WAY_MS[from % 5][to % 5] + rng.gen_range(0..=*j),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeOpts {
    pub id: u16,
    pub n: u16,
    pub base_port: u16,
    pub latency: LatencySpec,
    pub duration_ms: u64,
    pub start_at_ms: u64,
    pub mining_jobs_per_s: f64,
    pub transfers_per_s: f64,
    pub job_posts_per_s: f64,
    /// Score slices on the GPU (needs the `metal` feature) instead of the CPU.
    #[serde(default)]
    pub gpu_miner: bool,
}

/// What the light-client endpoint serves; refreshed by the event loop.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct LightSnapshot {
    pub handoffs: Vec<HandoffCert>,
    /// Recent finalized blocks with their finalization certificates.
    pub finals: Vec<(Block, Cert)>,
    /// Tickets per closed orbit (orbit, ticket bytes in order) for sampling.
    pub tickets: Vec<(u64, Vec<Vec<u8>>)>,
    /// Member lists by orbit, for clients checking finality certificates.
    pub committees: Vec<(u64, Vec<Member>)>,
}

#[derive(Serialize, Deserialize)]
pub enum LightReq {
    Handoffs,
    Finals,
    Tickets(u64),
    Committee(u64),
}

enum Input {
    Net(Msg),
    Timer(TimerKind),
    LocalTx(Tx),
    JobMined(MinedJob),
    BeaconOutput { orbit: u64, output: [u8; 16] },
}

/// Largest frame a peer may send: a full block of tickets is ~13 MB, so 32 MB is ample.
const MAX_FRAME: usize = 32 << 20;

async fn read_frame(s: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let len = s.read_u32().await? as usize;
    if len > MAX_FRAME {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "frame too large"));
    }
    // Grow as bytes actually arrive instead of trusting the claimed length up front.
    let mut buf = Vec::with_capacity(len.min(1 << 20));
    (&mut *s).take(len as u64).read_to_end(&mut buf).await?;
    if buf.len() != len {
        return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short frame"));
    }
    Ok(buf)
}

async fn write_frame(s: &mut TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    s.write_u32(bytes.len() as u32).await?;
    s.write_all(bytes).await
}

async fn connect_retry(port: u16) -> TcpStream {
    loop {
        if let Ok(s) = TcpStream::connect(("127.0.0.1", port)).await {
            s.set_nodelay(true).ok();
            return s;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Per-link sender: delays each frame by the link's one-way latency, keeping FIFO order.
fn spawn_link(to_port: u16, from: usize, to: usize, latency: LatencySpec, seed: u64) -> mpsc::UnboundedSender<Vec<u8>> {
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    tokio::spawn(async move {
        let mut stream = connect_retry(to_port).await;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut last_due = 0u64;
        let (dtx, mut drx) = mpsc::unbounded_channel::<(u64, Vec<u8>)>();
        tokio::spawn(async move {
            while let Some(frame) = rx.recv().await {
                let due = (now_ms() + latency.sample(from, to, &mut rng)).max(last_due);
                last_due = due;
                if dtx.send((due, frame)).is_err() {
                    break;
                }
            }
        });
        while let Some((due, frame)) = drx.recv().await {
            let wait = due.saturating_sub(now_ms());
            if wait > 0 {
                tokio::time::sleep(Duration::from_millis(wait)).await;
            }
            if write_frame(&mut stream, &frame).await.is_err() {
                break;
            }
        }
    });
    tx
}

fn spawn_listener(port: u16, inbox: mpsc::UnboundedSender<Input>) {
    tokio::spawn(async move {
        let listener = TcpListener::bind(("127.0.0.1", port)).await.expect("bind node port");
        while let Ok((mut s, _)) = listener.accept().await {
            s.set_nodelay(true).ok();
            let inbox = inbox.clone();
            tokio::spawn(async move {
                while let Ok(frame) = read_frame(&mut s).await {
                    if let Some(msg) = decode::<Msg>(&frame) {
                        if inbox.send(Input::Net(msg)).is_err() {
                            break;
                        }
                    }
                }
            });
        }
    });
}

fn spawn_light_server(port: u16, snap: Arc<Mutex<LightSnapshot>>) {
    tokio::spawn(async move {
        let listener = TcpListener::bind(("127.0.0.1", port)).await.expect("bind light port");
        while let Ok((mut s, _)) = listener.accept().await {
            let snap = snap.clone();
            tokio::spawn(async move {
                while let Ok(frame) = read_frame(&mut s).await {
                    let reply = {
                        let data = snap.lock().unwrap();
                        match decode::<LightReq>(&frame) {
                            Some(LightReq::Handoffs) => encode(&data.handoffs),
                            Some(LightReq::Finals) => encode(&data.finals),
                            Some(LightReq::Tickets(o)) => encode(&data.tickets.iter().find(|(x, _)| *x == o).map(|(_, t)| t.clone()).unwrap_or_default()),
                            Some(LightReq::Committee(o)) => encode(&data.committees.iter().find(|(x, _)| *x == o).map(|(_, m)| m.clone()).unwrap_or_default()),
                            None => break,
                        }
                    };
                    if write_frame(&mut s, &reply).await.is_err() {
                        break;
                    }
                }
            });
        }
    });
}

/// Main slice scores ([i][j][l]) of fallback mining: on the GPU when asked and built with
/// `metal`, else on the CPU.
fn score_slices(job: &MinerJob, gpu: Option<&Gpu>) -> Vec<u64> {
    #[cfg(feature = "metal")]
    if let Some(g) = gpu {
        if let Ok(run) = g.mine_job(job, pulsar_metal::Output::TicketsOnly) {
            return run.scores;
        }
    }
    #[cfg(not(feature = "metal"))]
    let _ = gpu;
    crate::node::cpu_main_scores(job)
}

/// Mine a routed job: on the GPU, one telescoped pass scores every main slice and correction
/// layer and leaves the exact useful product in the accumulator; otherwise the CPU path.
fn mine_routed(work: &JobWork, params: &pulsar_core::SliceParams, id: u16, miner: Hash, gpu: Option<&Gpu>) -> MinedJob {
    #[cfg(feature = "metal")]
    if let Some(g) = gpu {
        let job = MinerJob::new(*params, work.beacon, miner, crate::params::model_weights(work.model, params), sample_matrix(params.n, work.input_seed));
        if let Ok(pulsar_metal::GpuRun { product: Some(product), scores, correction_scores, .. }) = g.mine_job(&job, pulsar_metal::Output::Telescoped) {
            let tickets = crate::node::mined_tickets(&job, id, work.target, &scores, Some((&correction_scores, work.input_seed)));
            return MinedJob { id: work.id, product, commit_ticket: job.ticket(0, 0, 0).to_bytes(), tickets };
        }
    }
    #[cfg(not(feature = "metal"))]
    let _ = gpu;
    crate::node::mine_job_cpu(work, params, id, miner)
}

#[cfg(feature = "metal")]
type Gpu = pulsar_metal::GpuMiner;
#[cfg(not(feature = "metal"))]
type Gpu = ();

fn open_gpu(wanted: bool) -> Option<Gpu> {
    #[cfg(feature = "metal")]
    if wanted {
        return pulsar_metal::GpuMiner::new().map_err(|e| eprintln!("GPU miner unavailable, mining on the CPU: {e}")).ok();
    }
    if wanted {
        eprintln!("built without the `metal` feature: mining on the CPU");
    }
    None
}

/// What the miner thread mines against: (orbit, beacon, target, miner id), from `Node::mining_context`.
type MiningCtx = Arc<Mutex<Option<(u64, Hash, u64, Hash)>>>;

/// Real mining on a background OS thread (GPU or CPU): a job routed to this node first, then
/// beacon-derived fallback inputs, main slices only.
#[allow(clippy::too_many_arguments)]
fn spawn_miner(params: pulsar_core::SliceParams, id: u16, ctx: MiningCtx, job_ctx: Arc<Mutex<Option<JobWork>>>, inbox: mpsc::UnboundedSender<Input>, jobs_per_s: f64, stop_at: u64, busy_us: Arc<AtomicU64>, gpu: bool) {
    if jobs_per_s <= 0.0 {
        return;
    }
    std::thread::spawn(move || {
        let gpu = open_gpu(gpu);
        let mut round = 0u64;
        let mut mined_jobs = HashSet::new();
        while now_ms() < stop_at {
            let t0 = now_ms();
            let work = job_ctx.lock().unwrap().clone().filter(|w| !mined_jobs.contains(&w.id));
            let context = *ctx.lock().unwrap();
            if let (Some(w), Some((_, _, _, miner))) = (work, context) {
                mined_jobs.insert(w.id);
                let _ = inbox.send(Input::JobMined(mine_routed(&w, &params, id, miner, gpu.as_ref())));
                busy_us.fetch_add((now_ms() - t0) * 1000, Ordering::Relaxed);
                continue; // a paying job doesn't wait for the fallback cadence
            }
            if let Some((_, beacon, target, miner)) = context {
                round += 1;
                let job = MinerJob::fallback(params, beacon, miner, round);
                let main = score_slices(&job, gpu.as_ref());
                for tx in crate::node::mined_tickets(&job, id, target, &main, None) {
                    let _ = inbox.send(Input::LocalTx(tx));
                }
            }
            let spent = now_ms() - t0;
            busy_us.fetch_add(spent * 1000, Ordering::Relaxed);
            let period = (1000.0 / jobs_per_s) as u64;
            std::thread::sleep(Duration::from_millis(period.saturating_sub(spent).max(5)));
        }
    });
}

/// A beacon to evaluate: (orbit, VDF input, when this node should start).
type BeaconCtx = Arc<Mutex<Option<(u64, Hash, u64)>>>;

/// Evaluate beacon VDFs on a background OS thread. Nodes take turns by orbit, each starting
/// one stagger after the previous, so usually one or a few nodes spend the CPU and the rest
/// only verify, and every node's turn comes within half an orbit.
fn spawn_beacon_worker(steps: u64, ctx: BeaconCtx, inbox: mpsc::UnboundedSender<Input>, stop_at: u64) {
    std::thread::spawn(move || {
        let mut done = HashSet::new();
        while now_ms() < stop_at {
            let work = *ctx.lock().unwrap();
            match work {
                Some((orbit, input, start)) if now_ms() >= start && done.insert(orbit) => {
                    let output = pulsar_crypto::vdf::evaluate(&input, steps);
                    let _ = inbox.send(Input::BeaconOutput { orbit, output });
                }
                _ => std::thread::sleep(Duration::from_millis(50)),
            }
        }
    });
}

/// When a node starts evaluating a beacon: its turn this orbit times a stagger that fits all n
/// turns in the first half of the shortest possible orbit, leaving the rest for evaluation.
fn beacon_start(params: &crate::params::ChainParams, id: u16, n: u16, orbit: u64, now: u64) -> u64 {
    let turn = (id as u64 + n as u64 - orbit % n as u64) % n as u64;
    let stagger = params.orbit_views * params.min_block_ms / (2 * n as u64);
    now + turn * stagger
}

fn refresh_snapshot(node: &Node, snap: &Arc<Mutex<LightSnapshot>>) {
    let mut s = snap.lock().unwrap();
    s.handoffs = node.handoff_certs.values().cloned().collect();
    s.finals = node
        .chain
        .iter()
        .rev()
        .filter_map(|(v, h, _, _)| Some((node.block(h)?.clone(), node.finalized_certs.get(v)?.clone())))
        .take(3)
        .collect();
    s.tickets = node
        .ledger
        .tickets_in_orbit
        .iter()
        .filter(|(o, _)| node.ledger.ticket_roots.contains_key(o))
        .map(|(o, ids)| (*o, ids.iter().filter_map(|i| node.ledger.ticket_bytes.get(i).cloned()).collect()))
        .collect();
    s.committees = node.ledger.committees.iter().map(|(o, c)| (*o, c.members.clone())).collect();
}

/// Run one devnet node until `duration_ms` after `start_at_ms`; returns its metrics.
pub async fn run_node(opts: NodeOpts, genesis: Genesis) -> crate::node::Metrics {
    let id = opts.id as usize;
    let (inbox_tx, mut inbox) = mpsc::unbounded_channel::<Input>();
    spawn_listener(opts.base_port + opts.id, inbox_tx.clone());
    let snap = Arc::new(Mutex::new(LightSnapshot::default()));
    spawn_light_server(opts.base_port + 1000 + opts.id, snap.clone());
    let links: Vec<Option<mpsc::UnboundedSender<Vec<u8>>>> = (0..opts.n as usize)
        .map(|j| (j != id).then(|| spawn_link(opts.base_port + j as u16, id, j, opts.latency.clone(), (id * 1000 + j) as u64)))
        .collect();

    let wait = opts.start_at_ms.saturating_sub(now_ms());
    tokio::time::sleep(Duration::from_millis(wait)).await;
    let stop_at = opts.start_at_ms + opts.duration_ms;
    let mut node = Node::new(opts.id, &genesis, crate::node::Behavior::Honest);
    let mining_ctx = Arc::new(Mutex::new(None));
    let job_ctx = Arc::new(Mutex::new(None));
    let beacon_ctx: BeaconCtx = Arc::new(Mutex::new(None));
    spawn_beacon_worker(genesis.params.vdf_steps, beacon_ctx.clone(), inbox_tx.clone(), stop_at);
    let mining_us = Arc::new(AtomicU64::new(0));
    spawn_miner(genesis.params.slice, opts.id, mining_ctx.clone(), job_ctx.clone(), inbox_tx.clone(), opts.mining_jobs_per_s, stop_at, mining_us.clone(), opts.gpu_miner);
    let mut handler_us = 0u64;
    let run_start = now_ms();

    let send_outs = |outs: Vec<Out>, inbox_tx: &mpsc::UnboundedSender<Input>| {
        for o in outs {
            match o {
                Out::Broadcast(m) => {
                    let bytes = encode(&m);
                    links.iter().flatten().for_each(|l| {
                        let _ = l.send(bytes.clone());
                    });
                }
                Out::SendTo(to, m) => {
                    if let Some(Some(l)) = links.get(to as usize) {
                        let _ = l.send(encode(&m));
                    }
                }
                Out::Timer { at_ms, kind } => {
                    let tx = inbox_tx.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(at_ms.saturating_sub(now_ms()))).await;
                        let _ = tx.send(Input::Timer(kind));
                    });
                }
            }
        }
    };

    let outs = node.start(now_ms());
    send_outs(outs, &inbox_tx);

    // Client load: this node's own user account sends transfers and posts jobs.
    let users_per_node = 1;
    let account = opts.n as u32 + opts.id as u32 * users_per_node;
    let mut rng = ChaCha8Rng::seed_from_u64(42 + opts.id as u64);
    let mut nonce = 0u64;
    let mut next_tx = now_ms() + 500;
    let mut next_refresh = now_ms();

    while now_ms() < stop_at {
        let tick = tokio::time::sleep(Duration::from_millis(20));
        tokio::select! {
            Some(input) = inbox.recv() => {
                let now = now_ms();
                let t0 = Instant::now();
                let outs = match input {
                    Input::Net(m) => node.on_message(now, m),
                    Input::Timer(k) => node.on_timer(now, k),
                    Input::LocalTx(tx) => node.submit_tx(now, tx),
                    Input::JobMined(m) => node.job_mined(now, m),
                    Input::BeaconOutput { orbit, output } => node.post_beacon(now, orbit, output),
                };
                handler_us += t0.elapsed().as_micros() as u64;
                send_outs(outs, &inbox_tx);
            }
            _ = tick => {}
        }
        let now = now_ms();
        if now >= next_tx && (opts.transfers_per_s > 0.0 || opts.job_posts_per_s > 0.0) {
            let total = opts.transfers_per_s + opts.job_posts_per_s;
            let tx = if rng.gen_bool(opts.job_posts_per_s / total) {
                job_post(&genesis, account, nonce)
            } else {
                let to = rng.gen_range(0..opts.n as u32);
                Tx::Transfer { from: account, to, amount: 1, nonce, sig: user_key(account).sign(&transfer_message(account, to, 1, nonce)) }
            };
            nonce += 1;
            let outs = node.submit_tx(now, tx);
            send_outs(outs, &inbox_tx);
            next_tx = now + ((-rng.gen_range(1e-9f64..1.0).ln() / total) * 1000.0) as u64;
        }
        if now >= next_refresh {
            *mining_ctx.lock().unwrap() = node.mining_context();
            *job_ctx.lock().unwrap() = node.job_work();
            let mut beacon = beacon_ctx.lock().unwrap();
            *beacon = match (node.ledger.pending_beacon(), *beacon) {
                (Some((o, input)), Some((seen, _, start))) if seen == o => Some((o, input, start)),
                (Some((o, input)), _) => Some((o, input, beacon_start(&genesis.params, opts.id, opts.n, o, now))),
                (None, _) => None,
            };
            refresh_snapshot(&node, &snap);
            next_refresh = now + 250;
        }
    }
    refresh_snapshot(&node, &snap);
    let mut metrics = node.metrics.clone();
    metrics.tickets_by_kind = node.ticket_kinds();
    (metrics.beacons_by_vdf, metrics.beacons_by_fallback) = (node.ledger.beacons_by_vdf, node.ledger.beacons_by_fallback);
    metrics.handler_us = handler_us;
    metrics.mining_us = mining_us.load(Ordering::Relaxed);
    metrics.run_ms = now_ms() - run_start;
    metrics
}

fn job_post(genesis: &Genesis, account: u32, nonce: u64) -> Tx {
    let p = genesis.params.slice;
    let input_seed = 9_100_000 + account as u64 * 10_000 + nonce;
    let input_root = pulsar_core::matrix::commit_b(&sample_matrix(p.n, input_seed), &p).root();
    let fee = 1_000;
    let sig = user_key(account).sign(&job_post_message(account, nonce, 0, fee, &input_root, input_seed));
    Tx::JobPost { poster: account, nonce, model: 0, fee, input_root, input_seed, sig }
}

/// Light-client request helper (used by the `pulsar-light` binary).
pub async fn light_request<T: for<'de> Deserialize<'de>>(port: u16, req: &LightReq) -> Option<(T, usize)> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).await.ok()?;
    write_frame(&mut s, &encode(req)).await.ok()?;
    let frame = read_frame(&mut s).await.ok()?;
    let n = frame.len();
    decode(&frame).map(|v| (v, n))
}
