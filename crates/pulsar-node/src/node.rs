//! A Pulsar node as a deterministic state machine: messages and timers in, messages and
//! timers out. The devnet (real TCP) and the simulator (virtual time) both drive this.
//!
//! Spin (fast clock) is a Simplex-style BFT protocol weighted by gravity:
//!   leader proposes (hop 1) → notarize votes (hop 2, block is in) → finalize votes (hop 3).
//! A view that stalls past its timeout is nullified and the next leader takes over.
//! Three liveness rules sit on top, none of which safety depends on:
//!   - a view whose notarize votes leave no block a quorum is nullified at once;
//!   - leaders whose views were skipped are benched by the ledger (leader reputation);
//!   - the timeout doubles when a view this node voted for fails to certify in time right
//!     after another failed view, and shrinks as views succeed again.

use crate::freivalds;
use crate::jury::{self, SeatSecret};
use crate::ledger::{Committee, JobStatus, Ledger, LedgerEvent};
use crate::params::{identity, model_weights, ChainParams, Genesis, Identity};
use crate::types::*;
use pulsar_core::matrix::sample_matrix;
use pulsar_core::ticket::MinerJob;
use pulsar_crypto::bls;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimerKind {
    ViewTimeout(View),
    Propose(View),
}

#[derive(Clone, Debug)]
pub enum Out {
    Broadcast(Msg),
    SendTo(ValidatorId, Msg),
    Timer { at_ms: u64, kind: TimerKind },
}

/// Scripted misbehaviour for attack simulations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Behavior {
    Honest,
    /// Sends nothing (crash or withholding).
    Silent,
    /// As leader, sends conflicting blocks to two halves of the network; as voter, signs
    /// every block it sees in a view (notarize and finalize).
    Equivocate,
    /// As a juror, votes for the real checkpoint block and for a fake one.
    JurorDoubleVote,
    /// As a juror, withholds the real vote and votes only for a fake block.
    JurorFake,
    /// As a routed server, commits to a product with one wrong entry.
    WrongResult,
}

#[derive(Clone, Debug, Default, Serialize, serde::Deserialize)]
pub struct BlockRecord {
    pub hash: Hash,
    pub view: View,
    pub height: u64,
    pub proposer: ValidatorId,
    pub proposed_ms: u64,
    pub notarized_ms: u64,
    pub finalized_ms: u64,
    pub txs: usize,
}

#[derive(Clone, Debug, Default, Serialize, serde::Deserialize)]
pub struct CheckpointRecord {
    pub checkpoint: u64,
    pub block_view: View,
    pub block_proposed_ms: u64,
    pub spin_final_ms: u64,
    pub dark_final_ms: Option<u64>,
}

#[derive(Clone, Debug, Default, Serialize, serde::Deserialize)]
pub struct Metrics {
    pub blocks: Vec<BlockRecord>,
    pub tx_latency_ms: Vec<u64>,
    pub checkpoints: Vec<CheckpointRecord>,
    pub ledger_events: Vec<String>,
    pub evidence_sent: usize,
    pub nullified_views: usize,
    /// Devnet only: wall time spent inside the state machine, the miner thread's busy
    /// time, and the run length, so CPU per node can be compared across changes.
    #[serde(default)]
    pub handler_us: u64,
    #[serde(default)]
    pub mining_us: u64,
    #[serde(default)]
    pub run_ms: u64,
    /// Accepted tickets in this node's ledger by kind: fallback mining, a routed job's main
    /// chunks, and a routed job's correction layers.
    #[serde(default)]
    pub tickets_by_kind: TicketKinds,
    /// Beacons this node's ledger fixed from a posted VDF output, and from the fallback.
    #[serde(default)]
    pub beacons_by_vdf: u64,
    #[serde(default)]
    pub beacons_by_fallback: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct TicketKinds {
    pub fallback: usize,
    pub job_main: usize,
    pub job_correction: usize,
}

impl Node {
    /// Count the accepted tickets in this node's ledger by kind.
    pub fn ticket_kinds(&self) -> TicketKinds {
        let p = self.params.slice;
        self.ledger.ticket_bytes.values().fold(TicketKinds::default(), |mut k, b| {
            match pulsar_core::ticket::Ticket::from_bytes(b, &p) {
                Some(t) if t.nonce > 0 => k.fallback += 1,
                Some(_) => k.job_main += 1,
                None => k.job_correction += 1,
            }
            k
        })
    }
}

#[derive(Default)]
struct Sent {
    notarize: Vec<Hash>,
    nullify: bool,
    finalize: Vec<Hash>,
    /// This node's own signatures, so its votes count as checked when they loop back.
    sigs: Vec<(VoteKind, Hash, [u8; 96])>,
}

/// A vote and whether its signature has been checked on its own.
type Tallied = (Vote, bool);

pub struct Node {
    pub id: ValidatorId,
    pub behavior: Behavior,
    /// Fellow attackers (attack simulations only): equivocating leaders send them both blocks.
    pub coalition: Vec<ValidatorId>,
    pub ident: Identity,
    pub params: ChainParams,
    pub ledger: Ledger,
    pub view: View,
    blocks: HashMap<Hash, Block>,
    block_sigs: HashMap<Hash, [u8; 96]>,
    requested: HashSet<Hash>,
    proposals: HashMap<View, Vec<Hash>>,
    notarized: BTreeMap<View, (Hash, Cert)>,
    nullified: BTreeMap<View, Cert>,
    pub finalized_certs: BTreeMap<u64, Cert>,
    votes: HashMap<(View, VoteKind), BTreeMap<ValidatorId, Vec<Tallied>>>,
    sent: HashMap<View, Sent>,
    relayed: HashSet<(View, VoteKind, Hash)>,
    proposed: HashSet<View>,
    /// Finalized chain: (view, hash, height, proposed_ms).
    pub chain: Vec<(View, Hash, u64, u64)>,
    notarized_at: HashMap<Hash, u64>,
    deferred: Vec<Msg>,
    deferred_seen: HashSet<Hash>,
    /// Occupied deferral slots: (kind, view or checkpoint, sender / block / nullifier).
    deferred_slots: HashMap<(u8, u64, u64), usize>,
    /// Deferred messages per (kind, view or checkpoint), for the per-group cap.
    deferred_groups: HashMap<(u8, u64), usize>,
    mempool: VecDeque<Tx>,
    mempool_seen: HashSet<Hash>,
    /// Tickets that failed for good (bounded), so a resent forgery is not verified again.
    bad_tickets: HashSet<Hash>,
    /// (orbit, validator) pairs whose beacon post got its one VDF check, and the valid post
    /// this node holds for each orbit still waiting. A VDF output is unique, so with one in
    /// hand any other output is refused unchecked; the held post is proposed until the ledger
    /// has it, so one leader can't bury it.
    beacon_tries: BTreeSet<(u64, ValidatorId)>,
    beacon_valid: BTreeMap<u64, Tx>,
    final_txs: HashSet<Hash>,
    submitted: HashMap<Hash, u64>,
    seats: HashMap<u64, SeatSecret>,
    sealed_orbits: HashSet<u64>,
    pending_seals: Vec<Seal>,
    finalized_set: HashSet<Hash>,
    jury_seen: HashMap<u64, HashMap<Hash, JuryVote>>,
    pub jury_tally: HashMap<(u64, Hash), u32>,
    pub dark_final: BTreeMap<u64, Hash>,
    next_checkpoint: u64,
    handoff_votes: HashMap<u64, BTreeMap<ValidatorId, [u8; 96]>>,
    pub handoff_certs: BTreeMap<u64, HandoffCert>,
    served_jobs: HashSet<Hash>,
    /// Jobs routed here and waiting for the miner, which mines their multiply and hands back
    /// the product (see `job_mined`).
    jobs_to_mine: VecDeque<JobWork>,
    /// Products of jobs this node served, kept until they settle (its user would hold them).
    job_outputs: HashMap<Hash, (Vec<i32>, pulsar_core::merkle::MerkleTree)>,
    pub metrics: Metrics,
    pub now_ms: u64,
    /// Current view timeout (see `ChainParams::view_timeout_ms`), and how many views in a row
    /// this node has timed out on since the last notarization.
    timeout_ms: u64,
    failed_in_row: u32,
}

/// Winning tickets of one mined job: main chunks from `main` ([i][j][l] scores) and, for a
/// routed job, every correction layer of Construction T (`corr`: [i][j][layer] scores and the
/// job's input seed), whose target scales with their depth. The correction layers are rebuilt
/// only if one of their slices won.
pub fn mined_tickets(job: &MinerJob, id: ValidatorId, target: u64, main: &[u64], corr: Option<(&[u64], u64)>) -> Vec<Tx> {
    let p = job.params;
    let (nb, nc) = (p.row_blocks(), p.chunks());
    let mut out: Vec<Tx> = main
        .iter()
        .enumerate()
        .filter(|(_, s)| **s < target)
        .map(|(k, _)| Tx::Ticket { miner: id, bytes: job.ticket((k / (nb * nc)) as u32, ((k / nc) % nb) as u32, (k % nc) as u32).to_bytes() })
        .collect();
    let corr_target = pulsar_core::telescoped::layer_target(target, &p);
    let Some((scores, input_seed)) = corr.filter(|_| job.nonce == 0) else { return out };
    let winners: Vec<usize> = scores.iter().enumerate().filter(|(_, s)| **s < corr_target).map(|(k, _)| k).collect();
    if !winners.is_empty() {
        let tel = pulsar_core::telescoped::telescope(job);
        let nl = pulsar_core::telescoped::LAYERS as usize;
        for k in winners {
            let t = job.corr_ticket(&tel, (k / (nb * nl)) as u32, ((k / nl) % nb) as u32, (k % nl) as u8, input_seed);
            out.push(Tx::CorrTicket { miner: id, bytes: t.to_bytes() });
        }
    }
    out
}

/// CPU scores of the main slices only: fallback mining, whose correction earns nothing.
pub fn cpu_main_scores(job: &MinerJob) -> Vec<u64> {
    let (ap, bp) = job.noisy_inputs();
    pulsar_core::mine_cpu::all_scores(&ap, &bp, &job.seed, &job.params)
}

/// A routed job this node has yet to mine: what a miner needs to rebuild the job's inputs and
/// the beacon and target its tickets use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobWork {
    pub id: Hash,
    pub model: u32,
    pub input_seed: u64,
    pub beacon: Hash,
    pub target: u64,
}

/// What mining a routed job hands back to its node: the useful product from the mining pass,
/// the job-bound ticket for the commitment, and the winning tickets.
pub struct MinedJob {
    pub id: Hash,
    pub product: Vec<i32>,
    pub commit_ticket: Vec<u8>,
    pub tickets: Vec<Tx>,
}

/// Mine a routed job on the CPU: every main slice and correction layer scored, the useful
/// product computed exactly. The GPU path in `net` does the same in one telescoped pass.
pub fn mine_job_cpu(work: &JobWork, params: &pulsar_core::SliceParams, id: ValidatorId, miner: Hash) -> MinedJob {
    let job = MinerJob::new(*params, work.beacon, miner, model_weights(work.model, params), sample_matrix(params.n, work.input_seed));
    let (main, corr) = cpu_scores(&job);
    MinedJob {
        id: work.id,
        product: freivalds::product(&job.a, &job.b, params.n),
        commit_ticket: job.ticket(0, 0, 0).to_bytes(),
        tickets: mined_tickets(&job, id, work.target, &main, Some((&corr, work.input_seed))),
    }
}

/// CPU scores of one job: every main slice, and every correction layer of every block.
pub fn cpu_scores(job: &MinerJob) -> (Vec<u64>, Vec<u64>) {
    let (ap, bp) = job.noisy_inputs();
    let main = pulsar_core::mine_cpu::all_scores(&ap, &bp, &job.seed, &job.params);
    let tel = pulsar_core::telescoped::telescope(job);
    (main, pulsar_core::telescoped::correction_scores(job, &tel))
}

fn genesis_header() -> Header {
    Header { height: 0, view: 0, parent: [0; 32], parent_view: 0, proposer: 0, tx_root: [0; 32], time_ms: 0, beacon_vrf: [0; 96] }
}

pub fn tx_root(txs: &[Tx]) -> Hash {
    let ids: Vec<Hash> = txs.iter().map(tx_hash).collect();
    crate::ledger::ticket_root(&ids)
}

impl Node {
    pub fn new(id: ValidatorId, genesis: &Genesis, behavior: Behavior) -> Self {
        let g = Block { header: genesis_header(), txs: vec![] };
        let gh = g.header.hash();
        let dummy = Cert { kind: VoteKind::Notarize, view: 0, block: gh, signers: vec![], agg: [0; 96] };
        let mut n = Node {
            id,
            behavior,
            coalition: Vec::new(),
            ident: identity(id),
            params: genesis.params.clone(),
            ledger: Ledger::genesis(genesis),
            view: 0,
            blocks: HashMap::from([(gh, g)]),
            block_sigs: HashMap::new(),
            requested: HashSet::new(),
            proposals: HashMap::new(),
            notarized: BTreeMap::from([(0, (gh, dummy))]),
            nullified: BTreeMap::new(),
            finalized_certs: BTreeMap::new(),
            votes: HashMap::new(),
            sent: HashMap::new(),
            relayed: HashSet::new(),
            proposed: HashSet::new(),
            chain: vec![(0, gh, 0, 0)],
            notarized_at: HashMap::new(),
            deferred: Vec::new(),
            deferred_seen: HashSet::new(),
            deferred_slots: HashMap::new(),
            deferred_groups: HashMap::new(),
            mempool: VecDeque::new(),
            mempool_seen: HashSet::new(),
            bad_tickets: HashSet::new(),
            beacon_tries: BTreeSet::new(),
            beacon_valid: BTreeMap::new(),
            final_txs: HashSet::new(),
            submitted: HashMap::new(),
            seats: HashMap::new(),
            sealed_orbits: HashSet::new(),
            pending_seals: Vec::new(),
            finalized_set: HashSet::from([gh]),
            jury_seen: HashMap::new(),
            jury_tally: HashMap::new(),
            dark_final: BTreeMap::new(),
            next_checkpoint: 0,
            handoff_votes: HashMap::new(),
            handoff_certs: BTreeMap::new(),
            served_jobs: HashSet::new(),
            jobs_to_mine: VecDeque::new(),
            job_outputs: HashMap::new(),
            metrics: Metrics::default(),
            now_ms: 0,
            timeout_ms: genesis.params.view_timeout_ms,
            failed_in_row: 0,
        };
        n.draw_seats_for(1);
        n
    }

    // ---------------------------------------------------------------- helpers

    /// The committee for `view`, once its orbit's beacon is fixed too. Committees are frozen
    /// two orbits ahead but slashes still reach them until then; from the beacon on they
    /// never change, so every node tallies a view against the same weights.
    fn committee(&self, view: View) -> Option<&Committee> {
        let o = self.params.orbit_of(view);
        self.ledger.beacon(o)?;
        self.ledger.committee(o)
    }

    pub fn leader(&self, view: View) -> Option<ValidatorId> {
        self.ledger.leader(view)
    }

    fn in_committee(&self, view: View) -> bool {
        self.committee(view).map(|c| c.index_of(self.id).is_some()).unwrap_or(false)
    }

    fn header_ok(&self, h: &Header) -> bool {
        self.blocks.get(&h.parent).map(|p| p.header.height + 1 == h.height && p.header.view == h.parent_view).unwrap_or(false)
            && h.parent_view < h.view
    }

    /// A parent is acceptable for view `v` if it is notarized and every view strictly
    /// between them is nullified (Simplex's extension rule).
    fn parent_ok(&self, h: &Header) -> bool {
        self.notarized.get(&h.parent_view).map(|(b, _)| *b == h.parent).unwrap_or(false)
            && (h.parent_view + 1..h.view).all(|w| self.nullified.contains_key(&w))
    }

    fn best_parent(&self, v: View) -> Option<(View, Hash)> {
        let mut w = v.checked_sub(1)?;
        loop {
            if let Some((h, _)) = self.notarized.get(&w) {
                return Some((w, *h));
            }
            if !self.nullified.contains_key(&w) {
                return None;
            }
            w = w.checked_sub(1)?;
        }
    }

    pub fn finalized_height(&self) -> u64 {
        self.chain.last().map(|c| c.2).unwrap_or(0)
    }

    pub fn finalized_view(&self) -> View {
        self.chain.last().map(|c| c.0).unwrap_or(0)
    }

    // ---------------------------------------------------------------- entry points

    pub fn start(&mut self, now: u64) -> Vec<Out> {
        self.now_ms = now;
        let mut out = Vec::new();
        self.submit_seals(1, &mut out);
        self.enter_view(1, &mut out);
        self.filter(out)
    }

    pub fn on_message(&mut self, now: u64, msg: Msg) -> Vec<Out> {
        self.now_ms = now;
        let mut out = Vec::new();
        self.handle(msg, &mut out);
        self.filter(out)
    }

    pub fn on_timer(&mut self, now: u64, kind: TimerKind) -> Vec<Out> {
        self.now_ms = now;
        let mut out = Vec::new();
        match kind {
            TimerKind::ViewTimeout(v) => self.timeout(v, &mut out),
            TimerKind::Propose(v) => self.propose(v, &mut out),
        }
        self.filter(out)
    }

    /// A client hands this node a transaction.
    pub fn submit_tx(&mut self, now: u64, tx: Tx) -> Vec<Out> {
        self.now_ms = now;
        self.submitted.insert(tx_hash(&tx), now);
        let mut out = Vec::new();
        if self.add_tx(tx.clone()) {
            out.push(Out::Broadcast(Msg::Tx(tx)));
        }
        self.filter(out)
    }

    fn filter(&self, out: Vec<Out>) -> Vec<Out> {
        match self.behavior {
            Behavior::Silent => out.into_iter().filter(|o| matches!(o, Out::Timer { .. })).collect(),
            _ => out,
        }
    }

    fn handle(&mut self, msg: Msg, out: &mut Vec<Out>) {
        let mut queue = VecDeque::from([msg]);
        while let Some(m) = queue.pop_front() {
            match m {
                Msg::Propose { block, sig } => self.on_propose(block, sig, out, &mut queue),
                Msg::Vote(v) => self.on_vote(v, out, &mut queue),
                Msg::Cert(c) => self.on_cert(c, out, &mut queue),
                Msg::Tx(tx) => {
                    self.add_tx(tx);
                }
                Msg::Jury(j) => self.on_jury(j, out),
                Msg::Handoff(h) => self.on_handoff(h),
                Msg::BlockRequest { hash, from } => {
                    if let (Some(b), Some(sig)) = (self.blocks.get(&hash), self.block_sigs.get(&hash)) {
                        out.push(Out::SendTo(from, Msg::Propose { block: b.clone(), sig: *sig }));
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- views

    fn enter_view(&mut self, v: View, out: &mut Vec<Out>) {
        if v <= self.view {
            return;
        }
        self.view = v;
        out.push(Out::Timer { at_ms: self.now_ms + self.timeout_ms, kind: TimerKind::ViewTimeout(v) });
        if self.leader(v) == Some(self.id) {
            let parent_time = self.best_parent(v).and_then(|(_, h)| self.blocks.get(&h)).map(|b| b.header.time_ms).unwrap_or(0);
            let at = self.now_ms.max(parent_time + self.params.min_block_ms);
            out.push(Out::Timer { at_ms: at, kind: TimerKind::Propose(v) });
        }
    }

    fn timeout(&mut self, v: View, out: &mut Vec<Out>) {
        if self.view != v || self.notarized.contains_key(&v) {
            return;
        }
        // A view this node voted for didn't certify in time, right after another failed
        // view: the network may be slower than the timeout assumes, so wait longer. One
        // failure is not enough, because a faulty leader can stage it in its own view (a
        // prompt proposal to too few voters); it would need back-to-back slots. A view with
        // no proposal says nothing about the network: its leader is benched instead.
        let s = self.sent.get(&v);
        if !s.is_some_and(|s| s.nullify) {
            if self.failed_in_row > 0 && s.is_some_and(|s| !s.notarize.is_empty()) {
                self.timeout_ms = (self.timeout_ms * 2).min(self.params.view_timeout_ms * 8);
            }
            self.failed_in_row += 1;
        }
        let mut queue = VecDeque::new();
        self.send_vote(VoteKind::Nullify, v, [0; 32], out, &mut queue);
        // Re-arm so a stuck view keeps re-broadcasting its nullify until it resolves.
        out.push(Out::Timer { at_ms: self.now_ms + self.timeout_ms, kind: TimerKind::ViewTimeout(v) });
        while let Some(m) = queue.pop_front() {
            self.handle(m, out);
        }
    }

    fn propose(&mut self, v: View, out: &mut Vec<Out>) {
        if self.view != v || self.proposed.contains(&v) || self.leader(v) != Some(self.id) {
            return;
        }
        let Some((pv, ph)) = self.best_parent(v) else { return };
        let Some(parent) = self.blocks.get(&ph) else { return };
        let height = parent.header.height + 1;
        let orbit = self.params.orbit_of(v);
        let Some(beacon) = self.ledger.beacon(orbit) else { return };
        let beacon_vrf = self.ident.key.sign(&beacon_vrf_message(orbit, v, &beacon));
        let pending: HashSet<Hash> = self.unfinalized_tx_hashes();
        // The valid beacon post this node holds goes first, and again in every block until the
        // ledger has an output, even if an earlier block carried it unchecked behind a bad one.
        let fresh = |t: &&Tx| {
            let h = tx_hash(t);
            !pending.contains(&h) && !self.final_txs.contains(&h)
        };
        let beacon = self.ledger.pending_beacon().and_then(|(o, _)| self.beacon_valid.get(&o));
        let rest = self.mempool.iter().filter(fresh).filter(|t| !matches!(t, Tx::Beacon { .. }));
        let txs: Vec<Tx> = beacon.into_iter().chain(rest).take(self.params.max_txs_per_block).cloned().collect();
        self.proposed.insert(v);
        let make = |txs: Vec<Tx>, salt: u64| -> Block {
            let header = Header { height, view: v, parent: ph, parent_view: pv, proposer: self.id, tx_root: tx_root(&txs), time_ms: self.now_ms + salt, beacon_vrf };
            Block { header, txs }
        };
        let block = make(txs, 0);
        let sig = self.ident.key.sign(&block.header.hash());
        if self.behavior == Behavior::Equivocate {
            // Conflicting twin: same height and view, different contents, sent to the other half.
            let twin = make(vec![], 1);
            let tsig = self.ident.key.sign(&twin.header.hash());
            // Fellow attackers get both blocks; honest members are split in two halves.
            let members = self.committee(v).map(|c| c.members.clone()).unwrap_or_default();
            let mut honest_seen = 0usize;
            for m in &members {
                if self.coalition.contains(&m.id) {
                    out.push(Out::SendTo(m.id, Msg::Propose { block: block.clone(), sig }));
                    out.push(Out::SendTo(m.id, Msg::Propose { block: twin.clone(), sig: tsig }));
                    continue;
                }
                let (b, s) = if honest_seen % 2 == 0 { (block.clone(), sig) } else { (twin.clone(), tsig) };
                honest_seen += 1;
                out.push(Out::SendTo(m.id, Msg::Propose { block: b, sig: s }));
            }
            let mut q = VecDeque::new();
            self.on_propose(block, sig, out, &mut q);
            self.on_propose(twin, tsig, out, &mut q);
            while let Some(m) = q.pop_front() {
                self.handle(m, out);
            }
            return;
        }
        out.push(Out::Broadcast(Msg::Propose { block: block.clone(), sig }));
        let mut q = VecDeque::new();
        self.on_propose(block, sig, out, &mut q);
        while let Some(m) = q.pop_front() {
            self.handle(m, out);
        }
    }

    fn unfinalized_tx_hashes(&self) -> HashSet<Hash> {
        let fv = self.finalized_view();
        self.notarized
            .range(fv + 1..)
            .filter_map(|(_, (h, _))| self.blocks.get(h))
            .flat_map(|b| b.txs.iter().map(tx_hash))
            .collect()
    }

    fn on_propose(&mut self, block: Block, sig: [u8; 96], out: &mut Vec<Out>, queue: &mut VecDeque<Msg>) {
        let v = block.header.view;
        let Some(leader) = self.leader(v) else {
            self.defer_view(v, Msg::Propose { block, sig });
            return;
        };
        let hash = block.header.hash();
        // A certified block is taken from any committee member: a quorum already voted for
        // it, and a node whose lagging ledger expects another leader must still follow.
        let certified = [VoteKind::Notarize, VoteKind::Finalize].iter().any(|k| self.relayed.contains(&(v, *k, hash)));
        if self.blocks.contains_key(&hash) || (block.header.proposer != leader && !certified) || block.header.tx_root != tx_root(&block.txs) {
            return;
        }
        let c = self.committee(v).unwrap();
        let Some(i) = c.index_of(block.header.proposer) else { return };
        let pk = &c.members[i].pk;
        let orbit = self.params.orbit_of(v);
        let beacon_ok = self.ledger.beacon(orbit).map(|b| bls::verify(pk, &beacon_vrf_message(orbit, v, &b), &block.header.beacon_vrf)).unwrap_or(false);
        if !beacon_ok || !bls::verify(pk, &hash, &sig) {
            return;
        }
        self.blocks.insert(hash, block);
        self.block_sigs.insert(hash, sig);
        self.proposals.entry(v).or_default().push(hash);
        self.try_vote(v, out, queue);
        // A late block may unblock voting in the current view or a stalled finalization.
        if v != self.view {
            self.try_vote(self.view, out, queue);
        }
        self.retry_finalize(out);
    }

    fn request_block(&mut self, hash: Hash, out: &mut Vec<Out>) {
        if !self.blocks.contains_key(&hash) && self.requested.insert(hash) {
            out.push(Out::Broadcast(Msg::BlockRequest { hash, from: self.id }));
        }
    }

    fn retry_finalize(&mut self, out: &mut Vec<Out>) {
        let pending = self.finalized_certs.values().rev().map(|c| c.block).find(|h| !self.finalized_set.contains(h));
        if let Some(h) = pending {
            self.finalize(h, out);
        }
    }

    fn try_vote(&mut self, v: View, out: &mut Vec<Out>, queue: &mut VecDeque<Msg>) {
        if self.view != v || !self.in_committee(v) {
            return;
        }
        let candidates = self.proposals.get(&v).cloned().unwrap_or_default();
        let leader = self.leader(v);
        for h in candidates {
            let header = self.blocks[&h].header.clone();
            if Some(header.proposer) != leader || !self.header_ok(&header) || !self.parent_ok(&header) {
                continue;
            }
            let s = self.sent.entry(v).or_default();
            let fresh = !s.notarize.contains(&h);
            let allowed = match self.behavior {
                Behavior::Equivocate => fresh,
                _ => s.notarize.is_empty() && !s.nullify,
            };
            if allowed {
                self.send_vote(VoteKind::Notarize, v, h, out, queue);
            }
        }
    }

    fn send_vote(&mut self, kind: VoteKind, v: View, block: Hash, out: &mut Vec<Out>, queue: &mut VecDeque<Msg>) {
        if !self.in_committee(v) {
            return;
        }
        let s = self.sent.entry(v).or_default();
        match kind {
            VoteKind::Notarize => s.notarize.push(block),
            VoteKind::Nullify => {
                if s.nullify {
                    return;
                }
                s.nullify = true;
            }
            VoteKind::Finalize => s.finalize.push(block),
        }
        let sig = self.ident.key.sign(&vote_message(kind, v, &block));
        s.sigs.push((kind, block, sig));
        let vote = Vote { kind, view: v, block, voter: self.id, sig };
        match self.split_targets(v, &block, kind) {
            Some(targets) => targets.into_iter().for_each(|to| out.push(Out::SendTo(to, Msg::Vote(vote.clone())))),
            None => out.push(Out::Broadcast(Msg::Vote(vote.clone()))),
        }
        queue.push_back(Msg::Vote(vote));
    }

    /// Byzantine coalitions keep the two halves apart: a vote for one of two conflicting
    /// blocks goes only to the honest half that was shown that block, plus fellow attackers.
    fn split_targets(&self, v: View, block: &Hash, kind: VoteKind) -> Option<Vec<ValidatorId>> {
        if self.behavior != Behavior::Equivocate || kind == VoteKind::Nullify {
            return None;
        }
        let mut twins: Vec<&Block> = self.proposals.get(&v)?.iter().filter_map(|h| self.blocks.get(h)).collect();
        if twins.len() < 2 {
            return None;
        }
        twins.sort_by_key(|b| b.header.time_ms);
        let side = twins.iter().position(|b| b.header.hash() == *block)?;
        let members = self.committee(v)?.members.clone();
        let honest: Vec<ValidatorId> = members.iter().map(|m| m.id).filter(|id| !self.coalition.contains(id)).collect();
        let mut targets: Vec<ValidatorId> = honest.into_iter().enumerate().filter(|(i, _)| i % 2 == side).map(|(_, id)| id).collect();
        targets.extend(self.coalition.iter().copied().filter(|id| *id != self.id));
        Some(targets)
    }

    // ---------------------------------------------------------------- votes & certs

    /// Votes are tallied before their signatures are checked. When a block's backers reach a
    /// quorum, their signatures are checked together as one aggregate (two pairings, not two
    /// per vote); only if that fails is each checked and forgeries dropped. A vote that
    /// conflicts with a stored one is checked at once: a second block is equivocation, and a
    /// second signature for the same block means one is forged (BLS signatures are unique).
    fn on_vote(&mut self, vote: Vote, out: &mut Vec<Out>, queue: &mut VecDeque<Msg>) {
        let Some(c) = self.committee(vote.view).cloned() else {
            self.defer_view(vote.view, Msg::Vote(vote));
            return;
        };
        let Some(idx) = c.index_of(vote.voter) else { return };
        let pk = c.members[idx].pk;
        let own = vote.voter == self.id && self.sent.get(&vote.view).map(|s| s.sigs.contains(&(vote.kind, vote.block, vote.sig))).unwrap_or(false);
        let genuine = |v: &Vote| bls::verify(&pk, &vote_message(v.kind, v.view, &v.block), &v.sig);
        let entry = self.votes.entry((vote.view, vote.kind)).or_default().entry(vote.voter).or_default();
        let mut equivocation = None;
        match entry.iter().position(|(e, _)| e.block == vote.block) {
            Some(i) if entry[i].0.sig == vote.sig => return,
            Some(i) => {
                if entry[i].1 || !(own || genuine(&vote)) {
                    return;
                }
                entry[i] = (vote.clone(), true);
            }
            None if vote.kind != VoteKind::Nullify && !entry.is_empty() => {
                if !(own || genuine(&vote)) {
                    return;
                }
                let (prev, checked) = entry[0].clone();
                if checked || genuine(&prev) {
                    entry[0].1 = true;
                    equivocation = Some(prev);
                } else {
                    entry.remove(0);
                }
                entry.push((vote.clone(), true));
            }
            None => entry.push((vote.clone(), own)),
        }
        // Two signed votes for different blocks in one view: provable equivocation.
        if let Some(prev) = equivocation {
            let ev = Tx::Evidence(Evidence::DoubleVote(prev, vote.clone()));
            if self.mempool_seen.insert(tx_hash(&ev)) {
                self.mempool.push_back(ev.clone());
                self.metrics.evidence_sent += 1;
                out.push(Out::Broadcast(Msg::Tx(ev)));
            }
        }
        self.tally(vote.view, vote.kind, vote.block, &c, out, queue);
        if vote.kind == VoteKind::Notarize {
            self.skip_if_hopeless(vote.view, &c, out, queue);
        }
    }

    /// Nullify as soon as no block of view `v` can reach a notarize quorum, instead of
    /// waiting out the timeout (an equivocating leader's view ends in about two hops).
    /// Safe at any time, since a node never finalizes a view it nullified; the votes behind
    /// the verdict are checked first, so forgeries can't end an honest view early.
    fn skip_if_hopeless(&mut self, v: View, c: &Committee, out: &mut Vec<Out>, queue: &mut VecDeque<Msg>) {
        let done = self.notarized.contains_key(&v) || self.sent.get(&v).is_some_and(|s| s.nullify);
        if self.behavior != Behavior::Honest || self.view != v || done || !self.hopeless(v, c) {
            return;
        }
        let blocks: HashSet<Hash> = self.votes.get(&(v, VoteKind::Notarize)).into_iter().flat_map(|by| by.values().flatten().map(|(x, _)| x.block)).collect();
        for b in blocks {
            self.check_each(v, VoteKind::Notarize, &b, c, &vote_message(VoteKind::Notarize, v, &b));
        }
        if self.hopeless(v, c) {
            self.send_vote(VoteKind::Nullify, v, [0; 32], out, queue);
        }
    }

    /// No block can reach a quorum even if every member yet to vote backs it.
    fn hopeless(&self, v: View, c: &Committee) -> bool {
        let Some(by) = self.votes.get(&(v, VoteKind::Notarize)) else { return false };
        let mut backing: HashMap<Hash, u64> = HashMap::new();
        let mut voted = 0;
        for (id, vs) in by.iter().filter(|(_, vs)| !vs.is_empty()) {
            voted += c.weight_of(*id);
            vs.iter().for_each(|(x, _)| *backing.entry(x.block).or_default() += c.weight_of(*id));
        }
        let best = backing.values().max().copied().unwrap_or(0);
        best + (c.total - voted) < c.quorum()
    }

    fn backers(&self, v: View, kind: VoteKind, block: &Hash) -> Vec<Tallied> {
        self.votes.get(&(v, kind)).map(|by| by.values().filter_map(|vs| vs.iter().find(|(x, _)| x.block == *block).cloned()).collect()).unwrap_or_default()
    }

    /// Certify `block` once its backers hold a quorum: one aggregate check covers every
    /// unchecked signature; if it fails, check each, drop forgeries and try once more.
    fn tally(&mut self, v: View, kind: VoteKind, block: Hash, c: &Committee, out: &mut Vec<Out>, queue: &mut VecDeque<Msg>) {
        if self.relayed.contains(&(v, kind, block)) {
            return;
        }
        let msg = vote_message(kind, v, &block);
        for attempt in 0..2 {
            let set = self.backers(v, kind, &block);
            if set.iter().map(|(x, _)| c.weight_of(x.voter)).sum::<u64>() < c.quorum() {
                return;
            }
            let sigs: Vec<[u8; 96]> = set.iter().map(|(x, _)| x.sig).collect();
            let pks: Vec<_> = set.iter().map(|(x, _)| c.members[c.index_of(x.voter).unwrap()].pk).collect();
            let all_checked = set.iter().all(|(_, ok)| *ok);
            if let Some(agg) = bls::aggregate(&sigs).filter(|a| all_checked || bls::verify_aggregate(&pks, &msg, a)) {
                let mut bits = vec![0u8; c.members.len().div_ceil(8)];
                set.iter().for_each(|(x, _)| bitmap_set(&mut bits, c.index_of(x.voter).unwrap()));
                self.apply_cert(Cert { kind, view: v, block, signers: bits, agg }, out, queue);
                return;
            }
            if attempt == 0 {
                self.check_each(v, kind, &block, c, &msg);
            }
        }
    }

    /// Check every unchecked vote for `block` on its own and drop the ones that fail.
    fn check_each(&mut self, v: View, kind: VoteKind, block: &Hash, c: &Committee, msg: &[u8]) {
        let Some(by) = self.votes.get_mut(&(v, kind)) else { return };
        for (voter, vs) in by.iter_mut() {
            let Some(pk) = c.index_of(*voter).map(|i| c.members[i].pk) else { continue };
            vs.retain_mut(|(x, ok)| {
                if x.block != *block || *ok {
                    return true;
                }
                *ok = bls::verify(&pk, msg, &x.sig);
                *ok
            });
        }
    }

    fn on_cert(&mut self, cert: Cert, out: &mut Vec<Out>, queue: &mut VecDeque<Msg>) {
        // A certificate for an orbit whose committee isn't known yet can't be checked, so it
        // is dropped, not queued: the same certificate is rebuilt later from the deferred,
        // individually authenticated votes.
        let Some(c) = self.committee(cert.view).cloned() else { return };
        if self.relayed.contains(&(cert.view, cert.kind, cert.block)) {
            return;
        }
        if c.bitmap_weight(&cert.signers) < c.quorum()
            || !bls::verify_aggregate(&c.bitmap_pks(&cert.signers), &vote_message(cert.kind, cert.view, &cert.block), &cert.agg)
        {
            return;
        }
        self.apply_cert(cert, out, queue);
    }

    fn apply_cert(&mut self, cert: Cert, out: &mut Vec<Out>, queue: &mut VecDeque<Msg>) {
        if !self.relayed.insert((cert.view, cert.kind, cert.block)) {
            return;
        }
        // Forward once so nodes that missed votes catch up (Simplex relies on this).
        out.push(Out::Broadcast(Msg::Cert(cert.clone())));
        if cert.kind != VoteKind::Nullify {
            self.request_block(cert.block, out);
        }
        let v = cert.view;
        match cert.kind {
            VoteKind::Notarize => {
                if self.behavior == Behavior::Equivocate && !self.sent.get(&v).map(|s| s.finalize.contains(&cert.block)).unwrap_or(false) {
                    // A Byzantine voter finalizes every block it sees notarized.
                    self.send_vote(VoteKind::Finalize, v, cert.block, out, queue);
                }
                if self.notarized.contains_key(&v) {
                    return;
                }
                self.notarized_at.insert(cert.block, self.now_ms);
                self.notarized.insert(v, (cert.block, cert.clone()));
                if v >= self.view {
                    self.timeout_ms = (self.timeout_ms * 9 / 10).max(self.params.view_timeout_ms);
                    self.failed_in_row = 0;
                    let s = self.sent.entry(v).or_default();
                    if !s.nullify && !s.finalize.contains(&cert.block) {
                        self.send_vote(VoteKind::Finalize, v, cert.block, out, queue);
                    }
                    self.enter_view(v + 1, out);
                    self.try_vote(v + 1, out, queue);
                }
            }
            VoteKind::Nullify => {
                self.nullified.insert(v, cert);
                self.metrics.nullified_views += 1;
                if v >= self.view {
                    self.enter_view(v + 1, out);
                }
                self.try_vote(self.view, out, queue);
            }
            VoteKind::Finalize => {
                self.finalized_certs.entry(v).or_insert(cert.clone());
                self.finalize(cert.block, out);
            }
        }
    }

    // ---------------------------------------------------------------- finality

    fn finalize(&mut self, head: Hash, out: &mut Vec<Out>) {
        if self.finalized_set.contains(&head) {
            return;
        }
        let last = self.chain.last().unwrap().1;
        let mut path = Vec::new();
        let mut cur = head;
        while cur != last {
            let Some(b) = self.blocks.get(&cur) else {
                self.request_block(cur, out);
                return;
            };
            if b.header.height <= self.finalized_height() {
                // A conflicting branch reached finality: a safety violation (only possible
                // when ≥ 1/3 of the weight equivocates). Record it for the attack reports.
                self.metrics.ledger_events.push(format!("SAFETY VIOLATION: conflicting finalized block at height {}", b.header.height));
                return;
            }
            path.push(cur);
            cur = b.header.parent;
        }
        for h in path.into_iter().rev() {
            let block = self.blocks[&h].clone();
            let events = self.ledger.apply_block(&block);
            let now = self.now_ms;
            for tx in &block.txs {
                let th = tx_hash(tx);
                self.final_txs.insert(th);
                if let Some(t0) = self.submitted.remove(&th) {
                    self.metrics.tx_latency_ms.push(now.saturating_sub(t0));
                }
            }
            self.mempool.retain(|t| !self.final_txs.contains(&tx_hash(t)));
            self.metrics.blocks.push(BlockRecord {
                hash: h,
                view: block.header.view,
                height: block.header.height,
                proposer: block.header.proposer,
                proposed_ms: block.header.time_ms,
                notarized_ms: self.notarized_at.get(&h).copied().unwrap_or(now),
                finalized_ms: now,
                txs: block.txs.len(),
            });
            self.chain.push((block.header.view, h, block.header.height, block.header.time_ms));
            self.finalized_set.insert(h);
            self.after_events(events, out);
        }
        self.after_finality(out);
    }

    fn after_events(&mut self, events: Vec<LedgerEvent>, out: &mut Vec<Out>) {
        for ev in events {
            match &ev {
                LedgerEvent::OrbitStarted { orbit, .. } => {
                    let next = *orbit;
                    self.sign_handoff(next - 1, out);
                    self.draw_seats_for(next);
                    self.submit_seals(next, out);
                }
                LedgerEvent::JobRouted { job, server, .. } if *server == self.id => self.serve_job(*job),
                LedgerEvent::JobChallenged { job, server } if *server == self.id => self.open_job(*job, out),
                LedgerEvent::JobSettled { job, .. } | LedgerEvent::JobFraud { job, .. } | LedgerEvent::JobForfeited { job, .. } => {
                    self.job_outputs.remove(job);
                }
                _ => {}
            }
            if !matches!(ev, LedgerEvent::TicketAccepted { .. }) {
                self.metrics.ledger_events.push(format!("{ev:?}"));
            }
        }
    }

    fn after_finality(&mut self, out: &mut Vec<Out>) {
        let deferred = std::mem::take(&mut self.deferred);
        self.deferred_seen.clear();
        self.deferred_slots.clear();
        self.deferred_groups.clear();
        for m in deferred {
            self.handle(m, out);
        }
        self.jury_checkpoints(out);
    }

    // ---------------------------------------------------------------- deferral

    /// Messages for orbits this node can't check yet wait here, but only a bounded number
    /// and only for views within two orbits of the present, so peers can't fill memory.
    fn defer_view(&mut self, view: View, m: Msg) {
        if view <= self.view.saturating_add(self.params.orbit_views.saturating_mul(2)) {
            self.defer(m);
        }
    }

    /// Defer only authenticated messages: votes and proposals, checked against the fixed
    /// validator keys, one per sender per slot, with a per-view cap and a global backstop.
    /// Anything that can't be authenticated yet (certificates, jury votes) is not deferred.
    fn defer(&mut self, m: Msg) {
        const BACKSTOP: usize = 100_000;
        let kind_code = |k: VoteKind| match k {
            VoteKind::Notarize => 0u64,
            VoteKind::Nullify => 1,
            VoteKind::Finalize => 2,
        };
        let (slot, group, group_cap, authentic) = match &m {
            Msg::Vote(v) => {
                let key = v.view.saturating_mul(4) + kind_code(v.kind);
                let ok = self.ledger.validators.get(v.voter as usize).map(|val| bls::verify(&val.pk, &vote_message(v.kind, v.view, &v.block), &v.sig)).unwrap_or(false);
                ((1u8, key, v.voter as u64), (1u8, key), self.ledger.validators.len(), ok)
            }
            Msg::Propose { block, sig } => {
                let ok = self.ledger.validators.get(block.header.proposer as usize).map(|val| bls::verify(&val.pk, &block.header.hash(), sig)).unwrap_or(false);
                ((2u8, block.header.view, block.header.proposer as u64), (2u8, block.header.view), self.ledger.validators.len(), ok)
            }
            _ => ((5u8, 0, 0), (5u8, 0), 0, false),
        };
        if !authentic || self.deferred.len() >= BACKSTOP || self.deferred_slots.contains_key(&slot) {
            return;
        }
        let in_group = self.deferred_groups.entry(group).or_default();
        if *in_group >= group_cap || !self.deferred_seen.insert(hash_of("pulsar v0 deferred", &[&encode(&m)])) {
            return;
        }
        *in_group += 1;
        self.deferred_slots.insert(slot, 1);
        self.deferred.push(m);
    }

    // ---------------------------------------------------------------- mempool

    /// A beacon post before it is kept or relayed. The VDF check costs tens of milliseconds,
    /// so it runs at most once per validator and orbit, only after the signature (so a forger
    /// can't spend a validator's try), and not at all once this node holds a valid output.
    fn check_beacon_post(&mut self, orbit: u64, output: &[u8; 16], poster: ValidatorId, sig: &[u8; 96]) -> Result<(), String> {
        if self.beacon_valid.contains_key(&orbit) {
            return Err("beacon output already known".into());
        }
        self.ledger.check_beacon_poster(orbit, output, poster, sig)?;
        if !self.beacon_tries.insert((orbit, poster)) {
            return Err("one beacon try per validator and orbit".into());
        }
        let done = self.ledger.known_orbit;
        self.beacon_tries.retain(|(o, _)| *o >= done);
        self.beacon_valid.retain(|o, _| *o >= done);
        self.ledger.check_beacon(orbit, output)?;
        let sig = *sig;
        self.beacon_valid.insert(orbit, Tx::Beacon { orbit, output: *output, poster, sig });
        Ok(())
    }

    /// Post a beacon VDF output this node evaluated.
    pub fn post_beacon(&mut self, now: u64, orbit: u64, output: [u8; 16]) -> Vec<Out> {
        let sig = self.ident.key.sign(&beacon_post_message(orbit, &output));
        self.submit_tx(now, Tx::Beacon { orbit, output, poster: self.id, sig })
    }

    /// Keep a transaction for inclusion; false if it is known, final or an invalid ticket.
    fn add_tx(&mut self, tx: Tx) -> bool {
        let h = tx_hash(&tx);
        if self.final_txs.contains(&h) || self.mempool_seen.contains(&h) || self.bad_tickets.contains(&h) {
            return false;
        }
        // A ticket is checked before it is kept or relayed: its claimed fold must win and the
        // product must fold to it. Unchecked tickets would let a miner skip the multiply and
        // have validators find its winners. A rejected ticket isn't marked seen, so one that
        // failed only because this ledger lagged can arrive again.
        let orbit = self.params.orbit_of(self.view.max(self.ledger.last_view));
        let checked = match &tx {
            Tx::Ticket { miner, bytes } => Some(self.ledger.check_ticket(*miner, bytes, orbit)),
            Tx::CorrTicket { miner, bytes } => Some(self.ledger.check_corr_ticket(*miner, bytes, orbit)),
            Tx::Beacon { orbit, output, poster, sig } => Some(self.check_beacon_post(*orbit, output, *poster, sig).map(|_| h)),
            _ => None,
        };
        if let Some(checked) = checked {
            if let Err(reason) = checked {
                // Remember definite failures so a resent forgery costs a lookup, not a
                // verification. A beacon or VDF input this ledger doesn't know yet may become
                // valid once it catches up.
                if !reason.starts_with("stale or unknown beacon") && !reason.starts_with("no VDF input") {
                    if self.bad_tickets.len() >= 100_000 {
                        self.bad_tickets.clear();
                    }
                    self.bad_tickets.insert(h);
                }
                return false;
            }
        }
        self.mempool_seen.insert(h);
        self.mempool.push_back(tx);
        true
    }

    // ---------------------------------------------------------------- orbit duties

    fn sign_handoff(&mut self, orbit: u64, out: &mut Vec<Out>) {
        let (Some(cur), Some(next)) = (self.ledger.committee(orbit), self.ledger.committee(orbit + 1)) else { return };
        if cur.index_of(self.id).is_none() {
            return;
        }
        let ticket_root = self.ledger.ticket_roots.get(&orbit.saturating_sub(1)).copied().unwrap_or([0; 32]);
        let digest = handoff_digest(orbit, &committee_digest(&next.members), &ticket_root);
        let vote = HandoffVote { orbit, digest, voter: self.id, sig: self.ident.key.sign(&digest) };
        out.push(Out::Broadcast(Msg::Handoff(vote.clone())));
        self.on_handoff(vote);
    }

    fn on_handoff(&mut self, h: HandoffVote) {
        // committee(orbit+1) is final only once beacon(orbit+1) is fixed (slashes stop there).
        if self.ledger.beacon(h.orbit + 1).is_none() {
            return;
        }
        let (Some(cur), Some(next)) = (self.ledger.committee(h.orbit).cloned(), self.ledger.committee(h.orbit + 1).cloned()) else { return };
        let ticket_root = self.ledger.ticket_roots.get(&h.orbit.saturating_sub(1)).copied().unwrap_or([0; 32]);
        let Some(idx) = cur.index_of(h.voter) else { return };
        if self.handoff_votes.get(&h.orbit).map(|v| v.contains_key(&h.voter)).unwrap_or(false) {
            return;
        }
        let next_digest = committee_digest(&next.members);
        if h.digest != handoff_digest(h.orbit, &next_digest, &ticket_root) || !bls::verify(&cur.members[idx].pk, &h.digest, &h.sig) {
            return;
        }
        let votes = self.handoff_votes.entry(h.orbit).or_default();
        votes.insert(h.voter, h.sig);
        // Rebuilt as late signatures arrive, not frozen at the first quorum: every member
        // left out costs light clients a Merkle path, so the full certificate is the small one.
        if let Some(cert) = crate::light::build_handoff(h.orbit, &cur.members, next_digest, ticket_root, votes) {
            self.handoff_certs.insert(h.orbit, cert);
        }
    }

    fn draw_seats_for(&mut self, orbit: u64) {
        if !self.sealed_orbits.insert(orbit) {
            return;
        }
        let (Some(c), Some(beacon)) = (self.ledger.committee(orbit).cloned(), self.ledger.beacon(orbit)) else { return };
        let w = c.weight_of(self.id);
        if w == 0 {
            return;
        }
        let per = self.params.checkpoints_per_orbit();
        for cp in orbit * per..(orbit + 1) * per {
            if let Some((seal, secret)) = jury::draw_seat(&self.ident, &self.params, &beacon, orbit, cp, w, c.total) {
                self.pending_seals.push(seal);
                self.seats.insert(cp, secret);
            }
        }
    }

    fn submit_seals(&mut self, _orbit: u64, out: &mut Vec<Out>) {
        let seals = std::mem::take(&mut self.pending_seals);
        for seal in seals {
            let tx = Tx::Seal(seal);
            self.add_tx(tx.clone());
            out.push(Out::Broadcast(Msg::Tx(tx)));
        }
    }

    /// A job routed here is mined like any work: its multiply earns tickets, and the product
    /// from that same pass is what the server commits to.
    fn serve_job(&mut self, job_id: Hash) {
        if !self.served_jobs.insert(job_id) {
            return;
        }
        let Some(job) = self.ledger.jobs.get(&job_id).cloned() else { return };
        if job.status != JobStatus::Routed(self.id) {
            return;
        }
        let Some((_, beacon, target, _)) = self.mining_context() else { return };
        self.jobs_to_mine.push_back(JobWork { id: job_id, model: job.model, input_seed: job.input_seed, beacon, target });
    }

    /// The next routed job to mine, dropping any that are no longer waiting for this server.
    pub fn job_work(&mut self) -> Option<JobWork> {
        while let Some(w) = self.jobs_to_mine.front() {
            if self.ledger.jobs.get(&w.id).is_some_and(|j| j.status == JobStatus::Routed(self.id)) {
                return Some(w.clone());
            }
            self.jobs_to_mine.pop_front();
        }
        None
    }

    /// The miner finished a routed job: commit to its product by rows before any challenge
    /// exists, and submit the tickets the job's multiply won.
    pub fn job_mined(&mut self, now: u64, mined: MinedJob) -> Vec<Out> {
        self.now_ms = now;
        self.jobs_to_mine.retain(|w| w.id != mined.id);
        let Some(job) = self.ledger.jobs.get(&mined.id) else { return vec![] };
        if job.status != JobStatus::Routed(self.id) || self.job_outputs.contains_key(&mined.id) {
            return vec![];
        }
        let n = self.params.slice.n;
        let mut c = mined.product;
        if self.behavior == Behavior::WrongResult {
            c[n + 1] = c[n + 1].wrapping_add(1); // one wrong entry, in row 1
        }
        let tree = freivalds::commit_rows(&c, n);
        let c_root = tree.root();
        self.job_outputs.insert(mined.id, (c, tree));
        let sig = self.ident.key.sign(&job_commit_message(&mined.id, self.id, &c_root));
        let commit = Tx::JobCommit { job: mined.id, server: self.id, c_root, ticket: mined.commit_ticket, sig };
        let mut out = Vec::new();
        for tx in std::iter::once(commit).chain(mined.tickets) {
            out.extend(self.submit_tx(now, tx));
        }
        out
    }

    /// Answer a Freivalds challenge: the sketch z = B·r and y = A·z, and the audit rows.
    fn open_job(&mut self, job_id: Hash, out: &mut Vec<Out>) {
        let Some(job) = self.ledger.jobs.get(&job_id).cloned() else { return };
        let (Some(seed), Some((c, tree))) = (job.challenge, self.job_outputs.get(&job_id)) else { return };
        let n = self.params.slice.n;
        let r = freivalds::challenge_vector(&seed, n);
        let b = sample_matrix(n, job.input_seed);
        let a = model_weights(job.model, &self.params.slice);
        let z = freivalds::mat_vec(&b, &r, n);
        let y = freivalds::mat_vec(&a, &z, n);
        let rows: Vec<RowOpening> = freivalds::audit_rows(&seed, n, self.params.job_audit_rows)
            .into_iter()
            .map(|i| RowOpening { index: i as u32, row: c[i * n..(i + 1) * n].to_vec(), path: tree.path(i) })
            .collect();
        let sig = self.ident.key.sign(&job_open_message(&job_id, self.id, &z, &y, &rows));
        let tx = Tx::JobOpen { job: job_id, server: self.id, z, y, rows, sig };
        self.add_tx(tx.clone());
        out.push(Out::Broadcast(Msg::Tx(tx)));
    }

    /// The committed product of a job this node served (what its user would receive).
    pub fn job_output(&self, job: &Hash) -> Option<(&[i32], &pulsar_core::merkle::MerkleTree)> {
        self.job_outputs.get(job).map(|(c, t)| (c.as_slice(), t))
    }

    // ---------------------------------------------------------------- dark jury

    /// The block a checkpoint seals: the highest finalized block with view below the
    /// checkpoint's end. Known once finality passes that view.
    fn checkpoint_block(&self, cp: u64) -> Option<(View, Hash, u64)> {
        let end = (cp + 1) * self.params.checkpoint_views;
        if self.finalized_view() < end {
            return None;
        }
        self.chain.iter().rev().find(|c| c.0 < end).map(|c| (c.0, c.1, c.3))
    }

    fn jury_checkpoints(&mut self, out: &mut Vec<Out>) {
        while let Some((view, block, proposed)) = self.checkpoint_block(self.next_checkpoint) {
            let cp = self.next_checkpoint;
            self.metrics.checkpoints.push(CheckpointRecord { checkpoint: cp, block_view: view, block_proposed_ms: proposed, spin_final_ms: self.now_ms, dark_final_ms: None });
            if let Some(seat) = self.seats.remove(&cp) {
                let fake = jury::vote(&seat, &hash_of("fake checkpoint block", &[&cp.to_le_bytes()]));
                let votes = match self.behavior {
                    Behavior::JurorDoubleVote => vec![jury::vote(&seat, &block), fake],
                    Behavior::JurorFake => vec![fake],
                    _ => vec![jury::vote(&seat, &block)],
                };
                for v in votes {
                    out.push(Out::Broadcast(Msg::Jury(v.clone())));
                    self.on_jury(v, out);
                }
            }
            self.next_checkpoint += 1;
        }
    }

    fn on_jury(&mut self, v: JuryVote, out: &mut Vec<Out>) {
        // Seals land an orbit before their checkpoint, so a vote for an unknown seal comes
        // from a node we can't check against yet; it is dropped rather than queued, so junk
        // nullifiers can't squat on the queue. A lagging node may miss some jury votes.
        let Some(seal) = self.ledger.seals.get(&v.nullifier).cloned() else { return };
        let Some(seats) = jury::verify_vote(&v, &seal, &self.params) else { return };
        let seen = self.jury_seen.entry(v.checkpoint).or_default();
        if let Some(prev) = seen.get(&v.nullifier) {
            if prev.block != v.block {
                // One seat, two blocks: the two points unmask the juror on chain.
                let ev = Tx::Evidence(Evidence::JurorDoubleVote(prev.clone(), v.clone()));
                if self.mempool_seen.insert(tx_hash(&ev)) {
                    self.mempool.push_back(ev.clone());
                    self.metrics.evidence_sent += 1;
                    out.push(Out::Broadcast(Msg::Tx(ev)));
                }
            }
            return;
        }
        seen.insert(v.nullifier, v.clone());
        let tally = self.jury_tally.entry((v.checkpoint, v.block)).or_default();
        *tally += seats;
        if *tally >= jury::quorum(&self.params) && !self.dark_final.contains_key(&v.checkpoint) {
            self.dark_final.insert(v.checkpoint, v.block);
            let now = self.now_ms;
            if let Some(rec) = self.metrics.checkpoints.iter_mut().find(|r| r.checkpoint == v.checkpoint) {
                rec.dark_final_ms = Some(now);
            }
        }
    }

    // ---------------------------------------------------------------- mining & light-client views

    /// What a miner needs right now: (orbit, beacon, target, miner id).
    pub fn mining_context(&self) -> Option<(u64, Hash, u64, Hash)> {
        let o = self.params.orbit_of(self.view.max(1));
        Some((o, self.ledger.beacon(o)?, *self.ledger.targets.get(&o)?, self.ident.miner_id))
    }

    pub fn block(&self, h: &Hash) -> Option<&Block> {
        self.blocks.get(h)
    }
}
