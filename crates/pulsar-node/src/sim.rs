//! Discrete-event simulator: N real `Node` state machines, a virtual clock, and a network
//! that delivers every message after a modelled latency. Signatures, tickets and jury
//! openings are all real; only time is virtual (compute time is not modelled here, the
//! multi-process devnet measures it).

use crate::node::{Behavior, Node, Out, TimerKind};
use crate::params::{devnet_genesis, user_key, ChainParams, Genesis};
use crate::types::*;
use pulsar_core::matrix::sample_matrix;
use pulsar_core::ticket::MinerJob;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

#[derive(Clone, Debug)]
pub enum Latency {
    /// Same one-way delay on every link.
    Constant(u64),
    /// Uniform one-way delay per message in [min, max].
    Uniform { min: u64, max: u64 },
    /// Nodes placed in regions; one-way delay from a region matrix plus uniform jitter.
    Regions { region_of: Vec<usize>, one_way_ms: Vec<Vec<u64>>, jitter_ms: u64 },
}

impl Latency {
    fn sample(&self, from: usize, to: usize, rng: &mut ChaCha8Rng) -> u64 {
        match self {
            Latency::Constant(d) => *d,
            Latency::Uniform { min, max } => rng.gen_range(*min..=*max),
            Latency::Regions { region_of, one_way_ms, jitter_ms } => {
                one_way_ms[region_of[from]][region_of[to]] + rng.gen_range(0..=*jitter_ms)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub params: ChainParams,
    pub behaviors: Vec<Behavior>,
    pub gravity: Vec<u64>,
    pub latency: Latency,
    pub duration_ms: u64,
    pub seed: u64,
    /// Mining jobs per second per node (each job scores every slice of one multiply).
    pub mining_jobs_per_s: Vec<f64>,
    pub transfers_per_s: f64,
    /// Jobs per second posted by each funded user account (index = user number).
    pub job_posts_per_s: Vec<f64>,
    pub users: u32,
    /// Worst-case network adversary: extra delay on honest↔honest messages that cross
    /// between the two honest halves (alternate honest nodes by id). `None` = no control.
    pub partition_delay_ms: Option<u64>,
    /// Probability that any one message is lost in transit (independent per message).
    pub drop_rate: f64,
    /// Virtual time one beacon VDF evaluation takes (the devnet's takes about 3.2 s).
    pub vdf_delay_ms: u64,
}

impl SimConfig {
    /// Small, fast defaults: tiny slices so real mining stays cheap in virtual time.
    pub fn small(n: u16) -> Self {
        let mut params = ChainParams::devnet();
        params.slice = pulsar_core::SliceParams { n: 128, t: 64, r: 64, s: 65, noise: pulsar_core::NoiseKind::PermPath };
        params.initial_target = u64::MAX / 24;
        params.tickets_per_orbit = 24;
        // Few steps so tests stay fast; the evaluation's duration is modelled by vdf_delay_ms.
        params.vdf_steps = 1 << 10;
        Self {
            params,
            behaviors: vec![Behavior::Honest; n as usize],
            gravity: vec![10_000; n as usize],
            latency: Latency::Constant(50),
            duration_ms: 60_000,
            seed: 1,
            mining_jobs_per_s: vec![2.0; n as usize],
            transfers_per_s: 5.0,
            job_posts_per_s: vec![],
            users: 4,
            partition_delay_ms: None,
            drop_rate: 0.0,
            vdf_delay_ms: 3_200,
        }
    }
}

/// How often simulated users look for opened jobs to check.
const USER_CHECK_MS: u64 = 500;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Event {
    Deliver { to: usize, from: usize, seq: u64 },
    Timer { node: usize, view: View, propose: bool },
    Mine { node: usize },
    /// The beacon VDF of `orbit` is ready at its `turn`-th evaluator (backups follow).
    Beacon { orbit: u64, turn: u64 },
    Transfer,
    JobPost { user: usize },
    UserCheck,
}

pub struct Sim {
    pub cfg: SimConfig,
    pub genesis: Genesis,
    checked_jobs: std::collections::HashSet<Hash>,
    pub frauds_reported: usize,
    pub nodes: Vec<Node>,
    pub now: u64,
    queue: BinaryHeap<Reverse<(u64, u64, Event)>>,
    payloads: HashMap<u64, Msg>,
    seq: u64,
    rng: ChaCha8Rng,
    user_nonce: Vec<u64>,
    mine_round: Vec<u64>,
    beacons_scheduled: HashSet<u64>,
    /// Every message delivery: (time, from, to, kind) — the attacker's view in timing sims.
    pub trace: Vec<(u64, usize, usize, &'static str, u64)>,
    pub record_trace: bool,
    pub messages: u64,
    pub bytes: u64,
    pub dropped: u64,
}

fn kind_of(m: &Msg) -> &'static str {
    match m {
        Msg::Propose { .. } => "propose",
        Msg::Vote(_) => "vote",
        Msg::Cert(_) => "cert",
        Msg::Tx(_) => "tx",
        Msg::Jury(_) => "jury",
        Msg::Handoff(_) => "handoff",
        Msg::BlockRequest { .. } => "block_request",
    }
}

impl Sim {
    pub fn new(cfg: SimConfig) -> Self {
        let n = cfg.behaviors.len() as u16;
        let gravity = cfg.gravity.clone();
        let genesis = devnet_genesis(cfg.params.clone(), n, cfg.users, |i| gravity[i as usize]);
        let coalition: Vec<u16> = (0..n).filter(|i| cfg.behaviors[*i as usize] != Behavior::Honest).collect();
        let nodes = (0..n)
            .map(|i| {
                let mut node = Node::new(i, &genesis, cfg.behaviors[i as usize]);
                if node.behavior != Behavior::Honest {
                    node.coalition = coalition.clone();
                }
                node
            })
            .collect();
        let rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let users = cfg.users as usize;
        let mut sim = Sim {
            genesis,
            nodes,
            now: 0,
            queue: BinaryHeap::new(),
            payloads: HashMap::new(),
            seq: 0,
            rng,
            user_nonce: vec![0; n as usize + users],
            mine_round: vec![0; n as usize],
            beacons_scheduled: HashSet::new(),
            trace: Vec::new(),
            record_trace: false,
            messages: 0,
            bytes: 0,
            dropped: 0,
            checked_jobs: Default::default(),
            frauds_reported: 0,
            cfg,
        };
        for i in 0..n as usize {
            let outs = sim.nodes[i].start(0);
            sim.dispatch(i, outs);
            if sim.cfg.mining_jobs_per_s[i] > 0.0 {
                let at = sim.exp_delay(sim.cfg.mining_jobs_per_s[i]);
                sim.push(at, Event::Mine { node: i });
            }
        }
        if sim.cfg.transfers_per_s > 0.0 {
            let at = sim.exp_delay(sim.cfg.transfers_per_s);
            sim.push(at, Event::Transfer);
        }
        for (u, rate) in sim.cfg.job_posts_per_s.clone().into_iter().enumerate() {
            if rate > 0.0 {
                let at = sim.exp_delay(rate);
                sim.push(at, Event::JobPost { user: u });
            }
        }
        if sim.cfg.job_posts_per_s.iter().any(|r| *r > 0.0) {
            sim.push(USER_CHECK_MS, Event::UserCheck);
        }
        sim
    }

    fn exp_delay(&mut self, rate_per_s: f64) -> u64 {
        let u: f64 = self.rng.gen_range(1e-9..1.0);
        self.now + ((-u.ln() / rate_per_s) * 1000.0) as u64
    }

    fn push(&mut self, at: u64, ev: Event) {
        self.seq += 1;
        self.queue.push(Reverse((at, self.seq, ev)));
    }

    fn honest_half(&self, i: usize) -> Option<usize> {
        let honest: Vec<usize> = (0..self.nodes.len()).filter(|j| self.cfg.behaviors[*j] == Behavior::Honest).collect();
        honest.iter().position(|j| *j == i).map(|k| k % 2)
    }

    fn send(&mut self, from: usize, to: usize, msg: Msg) {
        let mut delay = self.cfg.latency.sample(from, to, &mut self.rng);
        if let Some(extra) = self.cfg.partition_delay_ms {
            if let (Some(a), Some(b)) = (self.honest_half(from), self.honest_half(to)) {
                if a != b {
                    delay += extra;
                }
            }
        }
        if self.cfg.drop_rate > 0.0 && self.rng.gen_bool(self.cfg.drop_rate) {
            self.dropped += 1;
            return;
        }
        self.seq += 1;
        let id = self.seq;
        self.messages += 1;
        self.bytes += encode(&msg).len() as u64;
        if self.record_trace {
            self.trace.push((self.now + delay, from, to, kind_of(&msg), id));
        }
        self.payloads.insert(id, msg);
        self.push(self.now + delay, Event::Deliver { to, from, seq: id });
    }

    fn dispatch(&mut self, from: usize, outs: Vec<Out>) {
        for o in outs {
            match o {
                Out::Broadcast(m) => {
                    for to in 0..self.nodes.len() {
                        if to != from {
                            self.send(from, to, m.clone());
                        }
                    }
                }
                Out::SendTo(to, m) => {
                    if to as usize != from {
                        self.send(from, to as usize, m);
                    }
                }
                Out::Timer { at_ms, kind } => {
                    let (view, propose) = match kind {
                        TimerKind::ViewTimeout(v) => (v, false),
                        TimerKind::Propose(v) => (v, true),
                    };
                    self.push(at_ms, Event::Timer { node: from, view, propose });
                }
            }
        }
    }

    pub fn run(&mut self) {
        while let Some(Reverse((at, _, ev))) = self.queue.pop() {
            if at > self.cfg.duration_ms {
                break;
            }
            self.now = at;
            self.step(ev);
        }
        self.now = self.cfg.duration_ms;
    }

    fn step(&mut self, ev: Event) {
        match ev {
            Event::Deliver { to, from: _, seq } => {
                if let Some(msg) = self.payloads.remove(&seq) {
                    let outs = self.nodes[to].on_message(self.now, msg);
                    self.dispatch(to, outs);
                    self.serve_jobs(to);
                    self.schedule_beacon(to);
                }
            }
            Event::Timer { node, view, propose } => {
                let kind = if propose { TimerKind::Propose(view) } else { TimerKind::ViewTimeout(view) };
                let outs = self.nodes[node].on_timer(self.now, kind);
                self.dispatch(node, outs);
                self.serve_jobs(node);
                self.schedule_beacon(node);
            }
            Event::Beacon { orbit, turn } => self.post_beacon(orbit, turn),
            Event::Mine { node } => {
                self.mine(node);
                let at = self.exp_delay(self.cfg.mining_jobs_per_s[node]);
                self.push(at, Event::Mine { node });
            }
            Event::Transfer => {
                self.transfer();
                let at = self.exp_delay(self.cfg.transfers_per_s);
                self.push(at, Event::Transfer);
            }
            Event::JobPost { user } => {
                self.post_job(user);
                let at = self.exp_delay(self.cfg.job_posts_per_s[user]);
                self.push(at, Event::JobPost { user });
            }
            Event::UserCheck => {
                self.check_jobs();
                self.push(self.now + USER_CHECK_MS, Event::UserCheck);
            }
        }
    }

    /// Users as full checkers: once a job they posted is opened, they check every row of the
    /// product against the sketch and post a fraud proof for a row that fails. A user reads
    /// the product from its server directly; delivering it (fair exchange) is not modelled.
    fn check_jobs(&mut self) {
        let Some(&watcher) = self.honest().first() else { return };
        let n = self.nodes.len();
        let p = self.cfg.params.slice.n;
        let opened: Vec<_> = self.nodes[watcher]
            .ledger
            .jobs
            .values()
            .filter(|j| matches!(j.status, crate::ledger::JobStatus::Opened(_)) && j.poster as usize >= n && !self.checked_jobs.contains(&j.id))
            .cloned()
            .collect();
        for job in opened {
            self.checked_jobs.insert(job.id);
            let Some(server) = job.server else { continue };
            let Some((c, tree)) = self.nodes[server as usize].job_output(&job.id) else { continue };
            let r = crate::freivalds::challenge_vector(&job.challenge.unwrap_or_default(), p);
            let Some(i) = (0..p).find(|&i| crate::freivalds::row_dot(&c[i * p..(i + 1) * p], &r) != job.sketch_y[i]) else { continue };
            let row = RowOpening { index: i as u32, row: c[i * p..(i + 1) * p].to_vec(), path: tree.path(i) };
            let sig = user_key(job.poster).sign(&job_fraud_message(&job.id, job.poster, &row));
            self.frauds_reported += 1;
            let entry = self.rng.gen_range(0..n);
            let outs = self.nodes[entry].submit_tx(self.now, Tx::JobFraud { job: job.id, challenger: job.poster, row, sig });
            self.dispatch(entry, outs);
        }
    }

    /// One real mining job: beacon-derived fallback inputs, every main slice scored, winners
    /// submitted.
    fn mine(&mut self, i: usize) {
        if self.nodes[i].behavior == Behavior::Silent {
            return;
        }
        let Some((_, beacon, target, miner)) = self.nodes[i].mining_context() else { return };
        self.mine_round[i] += 1;
        let job = MinerJob::fallback(self.cfg.params.slice, beacon, miner, self.mine_round[i]);
        let main = crate::node::cpu_main_scores(&job);
        for tx in crate::node::mined_tickets(&job, i as u16, target, &main, None) {
            let outs = self.nodes[i].submit_tx(self.now, tx);
            self.dispatch(i, outs);
        }
    }

    /// Schedule a beacon VDF once some node's ledger has its input. Evaluation takes
    /// `vdf_delay_ms` of virtual time, as it would on a devnet core.
    fn schedule_beacon(&mut self, i: usize) {
        if let Some((orbit, _)) = self.nodes[i].ledger.pending_beacon() {
            if self.beacons_scheduled.insert(orbit) {
                self.push(self.now + self.cfg.vdf_delay_ms, Event::Beacon { orbit, turn: 0 });
            }
        }
    }

    /// The orbit's evaluator for this turn posts the output if the beacon is still missing in
    /// its ledger; the next evaluator is a backup one evaluation later.
    fn post_beacon(&mut self, orbit: u64, turn: u64) {
        let n = self.nodes.len();
        if turn as usize >= n {
            return;
        }
        let i = ((orbit + turn) % n as u64) as usize;
        if let Some((o, input)) = self.nodes[i].ledger.pending_beacon().filter(|(o, _)| *o == orbit) {
            let output = pulsar_crypto::vdf::evaluate(&input, self.cfg.params.vdf_steps);
            let outs = self.nodes[i].submit_tx(self.now, Tx::Beacon { orbit: o, output });
            self.dispatch(i, outs);
        }
        self.push(self.now + self.cfg.vdf_delay_ms, Event::Beacon { orbit, turn: turn + 1 });
    }

    /// Mine a job routed to node `i` as soon as it arrives, as a devnet miner does before its
    /// next fallback round: the multiply's tickets and the product it commits to.
    fn serve_jobs(&mut self, i: usize) {
        if self.nodes[i].behavior == Behavior::Silent {
            return;
        }
        while let Some(work) = self.nodes[i].job_work() {
            let Some((_, _, _, miner)) = self.nodes[i].mining_context() else { return };
            let mined = crate::node::mine_job_cpu(&work, &self.cfg.params.slice, i as u16, miner);
            let outs = self.nodes[i].job_mined(self.now, mined);
            self.dispatch(i, outs);
        }
    }

    fn transfer(&mut self) {
        let n = self.nodes.len();
        let users = self.cfg.users as usize;
        if users < 2 {
            return;
        }
        let from = n + self.rng.gen_range(0..users);
        let mut to = n + self.rng.gen_range(0..users);
        if to == from {
            to = n + (to - n + 1) % users;
        }
        let nonce = self.user_nonce[from];
        self.user_nonce[from] += 1;
        let sig = user_key(from as u32).sign(&transfer_message(from as u32, to as u32, 1, nonce));
        let tx = Tx::Transfer { from: from as u32, to: to as u32, amount: 1, nonce, sig };
        let entry = self.rng.gen_range(0..n);
        let outs = self.nodes[entry].submit_tx(self.now, tx);
        self.dispatch(entry, outs);
    }

    fn post_job(&mut self, user: usize) {
        let n = self.nodes.len();
        let account = n + user;
        let nonce = self.user_nonce[account];
        self.user_nonce[account] += 1;
        let p = self.cfg.params.slice;
        let input_seed = 7_000_000 + (account as u64) * 100_000 + nonce;
        let input_root = pulsar_core::matrix::commit_b(&sample_matrix(p.n, input_seed), &p).root();
        let fee = 1_000;
        let msg = job_post_message(account as u32, nonce, 0, fee, &input_root, input_seed);
        let sig = user_key(account as u32).sign(&msg);
        let tx = Tx::JobPost { poster: account as u32, nonce, model: 0, fee, input_root, input_seed, sig };
        let entry = self.rng.gen_range(0..n);
        let outs = self.nodes[entry].submit_tx(self.now, tx);
        self.dispatch(entry, outs);
    }

    pub fn honest(&self) -> Vec<usize> {
        (0..self.nodes.len()).filter(|i| self.nodes[*i].behavior == Behavior::Honest).collect()
    }

    pub fn report(&self) -> SimReport {
        SimReport::from_sim(self)
    }
}

fn pct(sorted: &[u64], q: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

#[derive(Clone, Debug, Serialize)]
pub struct Dist {
    pub count: usize,
    pub p50: u64,
    pub p90: u64,
    pub p99: u64,
    pub max: u64,
}

impl Dist {
    pub fn of(mut v: Vec<u64>) -> Self {
        v.sort_unstable();
        Dist { count: v.len(), p50: pct(&v, 0.5), p90: pct(&v, 0.9), p99: pct(&v, 0.99), max: v.last().copied().unwrap_or(0) }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SimReport {
    pub duration_ms: u64,
    pub honest_nodes: usize,
    pub min_finalized_height: u64,
    pub blocks_per_s: f64,
    /// Proposal → finalized, over every honest node and block.
    pub finality_ms: Dist,
    /// Proposal → notarized (block is in).
    pub notarize_ms: Dist,
    /// Client submit → finalized.
    pub tx_latency_ms: Dist,
    /// Checkpoint block proposal → dark finality (jury quorum seen).
    pub dark_finality_ms: Dist,
    pub checkpoints_dark_final: usize,
    pub checkpoints_total: usize,
    /// Heights where two honest nodes finalized different blocks.
    pub safety_violations: usize,
    pub slashed: Vec<String>,
    pub orbits_started: usize,
    pub tickets_accepted: usize,
    pub jobs_settled: usize,
    pub messages: u64,
    pub bytes: u64,
}

impl SimReport {
    fn from_sim(sim: &Sim) -> Self {
        let honest = sim.honest();
        let first = honest[0];
        let mut fin = Vec::new();
        let mut not = Vec::new();
        let mut txl = Vec::new();
        let mut dark = Vec::new();
        let (mut cps, mut cps_dark) = (0, 0);
        for &i in &honest {
            let m = &sim.nodes[i].metrics;
            for b in &m.blocks {
                fin.push(b.finalized_ms.saturating_sub(b.proposed_ms));
                not.push(b.notarized_ms.saturating_sub(b.proposed_ms));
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
        let mut by_height: BTreeMap<u64, Hash> = BTreeMap::new();
        let mut violations = 0;
        for &i in &honest {
            for (_, h, height, _) in &sim.nodes[i].chain {
                match by_height.get(height) {
                    Some(prev) if prev != h => violations += 1,
                    None => {
                        by_height.insert(*height, *h);
                    }
                    _ => {}
                }
            }
            violations += sim.nodes[i].metrics.ledger_events.iter().filter(|e| e.starts_with("SAFETY VIOLATION")).count();
        }
        let events = &sim.nodes[first].metrics.ledger_events;
        let min_h = honest.iter().map(|i| sim.nodes[*i].finalized_height()).min().unwrap_or(0);
        SimReport {
            duration_ms: sim.cfg.duration_ms,
            honest_nodes: honest.len(),
            min_finalized_height: min_h,
            blocks_per_s: min_h as f64 / (sim.cfg.duration_ms as f64 / 1000.0),
            finality_ms: Dist::of(fin),
            notarize_ms: Dist::of(not),
            tx_latency_ms: Dist::of(txl),
            dark_finality_ms: Dist::of(dark),
            checkpoints_dark_final: cps_dark,
            checkpoints_total: cps,
            safety_violations: violations,
            slashed: events.iter().filter(|e| e.starts_with("Slashed")).cloned().collect(),
            orbits_started: events.iter().filter(|e| e.starts_with("OrbitStarted")).count(),
            tickets_accepted: sim.nodes[first].ledger.seen_tickets.len(),
            jobs_settled: events.iter().filter(|e| e.starts_with("JobSettled")).count(),
            messages: sim.messages,
            bytes: sim.bytes,
        }
    }
}
