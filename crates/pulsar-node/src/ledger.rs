//! Deterministic ledger: accounts, gravity, tickets, jobs, seals, slashing, orbit handoffs.
//!
//! Every node applies the same finalized blocks in the same order, so every derived value
//! (beacons, committees, ticket targets, job routes) agrees without extra messages.
//!
//! Orbit timing (the slow clock): when the first finalized block with a view in orbit k
//! arrives, the ledger fixes beacon(k+1) and target(k+1), and freezes committee(k+2) from
//! the state *before* that block. So tickets mined up to orbit k−1 decide who votes in
//! orbit k+2.
//!
//! Randomness: every block carries its proposer's VRF, and beacon(k+1) mixes the VRFs of
//! all finalized blocks of orbit k−1. Nobody knows it before the last of those blocks
//! exists, and that block's leader can only withhold it, not choose it. Committee(k+1) was
//! frozen before orbit k−1 began, so no block whose VRF feeds beacon(k+1) can also shape
//! the weights that beacon picks from.
//!
//! Leader reputation: the views between two consecutive finalized blocks were skipped
//! (Simplex extends only past nullified views), so the ledger knows whose leader slots
//! failed. Checkpoint k's leaders are drawn from the committee minus the validators benched
//! by misses before checkpoint k−1 (and the slashed), as in DiemBFT v4's leader reputation.
//! The one-checkpoint lag lets nodes agree on the bench; a node whose ledger lags uses the
//! newest bench it has, which costs at most a view, since the ledger never checks proposers.
//!
//! Routing runs on the checkpoint beat. A job posted in checkpoint c is routed at the start
//! of checkpoint c+2 or later by a running hash of block VRFs that by then holds at least
//! half a checkpoint of blocks proposed after the job: neither its poster nor the leader
//! that included it can predict its server. The last leader before a beat can withhold its
//! block (one extra draw), and a coalition leading every one of those blocks could predict
//! routes; a threshold beacon would close both.

use crate::params::{model_weights, ChainParams, Genesis};
use crate::types::*;
use crate::freivalds;
use pulsar_core::matrix::sample_matrix;
use pulsar_core::merkle::{leaf_hash, verify_path_exact, MerkleTree};
use pulsar_core::matrix::commit_b;
use pulsar_core::telescoped::{verify_corr, CorrTicket};
use pulsar_core::ticket::{fallback_ids, verify, Ticket};
use pulsar_crypto::bls::{self, PkBytes};
use pulsar_crypto::line::{id_commitment, message_x, unmask, verify_opening};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

#[derive(Clone, Debug)]
pub struct Grant {
    pub amount: u64,
    pub start: u64,
    pub span: u64,
}

impl Grant {
    /// Unvested part at `height`: linear decay from `amount` to 0 over `span` blocks.
    pub fn unvested(&self, height: u64) -> u64 {
        let age = height.saturating_sub(self.start);
        if age >= self.span {
            return 0;
        }
        ((self.amount as u128 * (self.span - age) as u128) / self.span as u128) as u64
    }
}

#[derive(Clone, Debug)]
pub struct ValidatorState {
    pub id: ValidatorId,
    pub pk: PkBytes,
    pub juror_commit: Hash,
    pub miner_id: Hash,
    pub grants: Vec<Grant>,
    pub slashed: bool,
    /// Whitelisted models this validator serves (sorted), the sequence number of its last
    /// declaration, and the checkpoint until which it is left out of routing after letting a
    /// routed job lapse.
    pub serves: Vec<u32>,
    pub serve_seq: u64,
    pub routing_bench_until: u64,
    /// Declarations waiting to take effect, in order: (checkpoint, models).
    pub pending_serves: Vec<(u64, Vec<u32>)>,
}

#[derive(Clone, Debug)]
pub struct AccountState {
    pub pk: PkBytes,
    pub balance: u64,
    pub nonce: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Committee {
    pub orbit: u64,
    pub members: Vec<Member>,
    pub total: u64,
}

impl Committee {
    pub fn quorum(&self) -> u64 {
        self.total * 2 / 3 + 1
    }

    pub fn index_of(&self, id: ValidatorId) -> Option<usize> {
        self.members.iter().position(|m| m.id == id)
    }

    pub fn weight_of(&self, id: ValidatorId) -> u64 {
        self.index_of(id).map(|i| self.members[i].weight).unwrap_or(0)
    }

    pub fn bitmap_weight(&self, bits: &[u8]) -> u64 {
        self.members.iter().enumerate().filter(|(i, _)| bitmap_get(bits, *i)).map(|(_, m)| m.weight).sum()
    }

    pub fn bitmap_pks(&self, bits: &[u8]) -> Vec<PkBytes> {
        self.members.iter().enumerate().filter(|(i, _)| bitmap_get(bits, *i)).map(|(_, m)| m.pk).collect()
    }

    /// Weighted pick by a 32-byte random value (leaders, job routing).
    pub fn pick(&self, rnd: &Hash) -> ValidatorId {
        pick_from(&self.members, self.total, rnd)
    }

    /// Weighted pick among the members `keep` accepts; None if it accepts nobody.
    pub fn pick_where(&self, rnd: &Hash, keep: impl Fn(ValidatorId) -> bool) -> Option<ValidatorId> {
        let active: Vec<Member> = self.members.iter().filter(|m| keep(m.id)).cloned().collect();
        let weight: u64 = active.iter().map(|m| m.weight).sum();
        (weight > 0).then(|| pick_from(&active, weight, rnd))
    }

    /// Weighted pick that skips `benched` members, unless they hold half the weight or more:
    /// misses that widespread point at the network, not at the leaders.
    pub fn pick_unbenched(&self, rnd: &Hash, benched: &[ValidatorId]) -> ValidatorId {
        let active: Vec<Member> = self.members.iter().filter(|m| !benched.contains(&m.id)).cloned().collect();
        let weight: u64 = active.iter().map(|m| m.weight).sum();
        if weight * 2 <= self.total {
            return self.pick(rnd);
        }
        pick_from(&active, weight, rnd)
    }
}

fn pick_from(members: &[Member], total: u64, rnd: &Hash) -> ValidatorId {
    let x = u128::from_le_bytes(rnd[..16].try_into().unwrap()) % total.max(1) as u128;
    let mut acc = 0u128;
    for m in members {
        acc += m.weight as u128;
        if x < acc {
            return m.id;
        }
    }
    members.last().map(|m| m.id).unwrap_or(0)
}

/// A job's life: routed to a server, which commits to C = A·B; challenged at a later beat;
/// opened with a Freivalds sketch; paid once the fraud window closes, unless a row of C
/// proved the sketch wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobStatus {
    Open,
    Routed(ValidatorId),
    Committed(ValidatorId),
    Challenged(ValidatorId),
    Opened(ValidatorId),
    Done,
    Refunded,
    Fraud,
}

#[derive(Clone, Debug)]
pub struct Job {
    pub id: Hash,
    pub poster: AccountId,
    pub model: u32,
    pub fee: u64,
    pub input_root: Hash,
    pub input_seed: u64,
    pub posted_checkpoint: u64,
    /// Block VRFs mixed into `vrf_chain` when the job landed (its own block's included).
    pub posted_vrf_count: u64,
    pub routed_checkpoint: u64,
    pub server: Option<ValidatorId>,
    pub status: JobStatus,
    /// The server's row root of C, when it landed (checkpoint and block VRFs, for the same
    /// unpredictability rule as routing), the challenge seed, the posted y = A·B·r, the
    /// locked bond, and the deadline of the current stage (a `vrf_count`).
    pub c_root: Option<Hash>,
    pub commit_checkpoint: u64,
    pub commit_vrf_count: u64,
    pub challenge: Option<Hash>,
    pub sketch_y: Vec<u64>,
    pub bond: u64,
    pub deadline: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LedgerEvent {
    OrbitStarted { orbit: u64, committee_size: usize, total_weight: u64, target: u64 },
    TicketAccepted { miner: ValidatorId, orbit: u64 },
    TicketRejected { miner: ValidatorId, reason: String },
    Slashed { validator: ValidatorId, burned: u64, reason: &'static str },
    JobRouted { job: Hash, poster: AccountId, server: ValidatorId },
    JobChallenged { job: Hash, server: ValidatorId },
    JobOpened { job: Hash, server: ValidatorId },
    JobSettled { job: Hash, server: ValidatorId, paid: u64, burned: u64, bonus: u64 },
    JobRefunded { job: Hash },
    /// The server's product was proven wrong (by a fraud proof or by its own audit rows),
    /// or it never opened its commitment: fee refunded, bond forfeited.
    JobFraud { job: Hash, server: ValidatorId, challenger: Option<AccountId> },
    JobForfeited { job: Hash, server: ValidatorId },
    TxRejected { reason: String },
}

/// A routed job's inputs, A (the model's weights) and B, row-major.
type JobInputs = Rc<(Vec<i8>, Vec<i8>)>;

/// A job between routing and settlement: its server may mine it and its inputs stay cached.
fn live(st: JobStatus) -> bool {
    matches!(st, JobStatus::Routed(_) | JobStatus::Committed(_) | JobStatus::Challenged(_) | JobStatus::Opened(_))
}

pub struct Ledger {
    pub params: ChainParams,
    pub validators: Vec<ValidatorState>,
    pub accounts: Vec<AccountState>,
    pub models: Vec<Hash>,
    pub height: u64,
    pub last_view: u64,
    /// Orbits up to and including this one have their beacon/committee/target fixed.
    pub known_orbit: u64,
    pub beacons: BTreeMap<u64, Hash>,
    /// Beacon VDFs by the orbit at whose start their output is used: the input for orbit k is
    /// fixed when orbit k−1 starts (from beacon(k−1) and orbit k−2's VRFs), and a node posts
    /// the output during orbit k−1.
    pub vdf_inputs: BTreeMap<u64, Hash>,
    pub vdf_outputs: BTreeMap<u64, [u8; 16]>,
    /// Beacons fixed from a posted VDF output, and from the fallback.
    pub beacons_by_vdf: u64,
    pub beacons_by_fallback: u64,
    /// Running hash of the VRF outputs of every finalized block, per orbit (beacons).
    pub vrf_mix: BTreeMap<u64, Hash>,
    /// Running hash of every finalized block's VRF output and how many it holds (routing).
    pub vrf_chain: Hash,
    pub vrf_count: u64,
    /// Next checkpoint whose routing beat hasn't run yet.
    pub next_beat: u64,
    /// Routed jobs by refund deadline (a `vrf_count`, i.e. a count of finalized blocks).
    pub job_deadlines: BTreeSet<(u64, Hash)>,
    pub committees: BTreeMap<u64, Committee>,
    /// Leader reputation: the last skipped view each validator was due to lead, its strikes
    /// (episodes of misses) since it last led a finalized block, and the validators benched
    /// from leading, per checkpoint (the newest few are kept).
    pub last_miss: Vec<Option<u64>>,
    pub strikes: Vec<u32>,
    pub benches: BTreeMap<u64, Vec<ValidatorId>>,
    pub next_bench: u64,
    pub targets: BTreeMap<u64, u64>,
    pub tickets_in_orbit: BTreeMap<u64, Vec<Hash>>,
    pub ticket_roots: BTreeMap<u64, Hash>,
    pub ticket_bytes: HashMap<Hash, Vec<u8>>,
    pub seen_tickets: HashSet<Hash>,
    pub jobs: BTreeMap<Hash, Job>,
    /// Inputs of live routed jobs, regenerated on their first correction ticket and kept while
    /// the job is live: every correction ticket of a job checks against them.
    job_inputs: RefCell<HashMap<Hash, JobInputs>>,
    pub seals: HashMap<Hash, Seal>,
    pub burned: u64,
    pub minted: u64,
}

impl Ledger {
    pub fn genesis(g: &Genesis) -> Self {
        let p = g.params.clone();
        let validators: Vec<ValidatorState> = g
            .validators
            .iter()
            .map(|v| ValidatorState {
                id: v.id,
                pk: v.pk,
                juror_commit: v.juror_commit,
                miner_id: v.miner_id,
                // Genesis gravity vests ten times slower than ticket rewards so the chain can
                // start before any tickets exist, yet still hands power to miners over time.
                grants: vec![Grant { amount: v.gravity, start: 0, span: p.vesting_blocks * 10 }],
                slashed: false,
                serves: (0..g.models.len() as u32).collect(),
                serve_seq: 0,
                routing_bench_until: 0,
                pending_serves: Vec::new(),
            })
            .collect();
        let accounts = g.accounts.iter().map(|a| AccountState { pk: a.pk, balance: a.balance, nonce: 0 }).collect();
        let mut l = Ledger {
            validators,
            accounts,
            models: g.models.clone(),
            height: 0,
            last_view: 0,
            known_orbit: 1,
            beacons: BTreeMap::new(),
            vdf_inputs: BTreeMap::new(),
            vdf_outputs: BTreeMap::new(),
            beacons_by_vdf: 0,
            beacons_by_fallback: 0,
            vrf_mix: BTreeMap::new(),
            vrf_chain: [0; 32],
            vrf_count: 0,
            next_beat: 0,
            job_deadlines: BTreeSet::new(),
            committees: BTreeMap::new(),
            last_miss: vec![None; g.validators.len()],
            strikes: vec![0; g.validators.len()],
            benches: BTreeMap::from([(0, vec![]), (1, vec![])]),
            next_bench: 2,
            targets: BTreeMap::new(),
            tickets_in_orbit: BTreeMap::new(),
            ticket_roots: BTreeMap::new(),
            ticket_bytes: HashMap::new(),
            seen_tickets: HashSet::new(),
            jobs: BTreeMap::new(),
            job_inputs: RefCell::new(HashMap::new()),
            seals: HashMap::new(),
            burned: 0,
            minted: 0,
            params: p,
        };
        let c0 = l.build_committee(0);
        l.beacons.insert(0, g.beacon);
        l.beacons.insert(1, hash_of("pulsar v0 beacon", &[&g.beacon, b"orbit 1"]));
        l.committees.insert(0, c0.clone());
        l.committees.insert(1, Committee { orbit: 1, ..c0.clone() });
        l.committees.insert(2, Committee { orbit: 2, ..c0 });
        l.targets.insert(0, l.params.initial_target);
        l.targets.insert(1, l.params.initial_target);
        l
    }

    pub fn gravity(&self, v: ValidatorId, height: u64) -> u64 {
        let val = &self.validators[v as usize];
        if val.slashed {
            return 0;
        }
        val.grants.iter().map(|g| g.unvested(height)).sum()
    }

    fn build_committee(&self, orbit: u64) -> Committee {
        let members: Vec<Member> = self
            .validators
            .iter()
            .map(|v| Member { id: v.id, pk: v.pk, weight: self.gravity(v.id, self.height) })
            .filter(|m| m.weight > 0)
            .collect();
        let total = members.iter().map(|m| m.weight).sum();
        Committee { orbit, members, total }
    }

    pub fn committee(&self, orbit: u64) -> Option<&Committee> {
        self.committees.get(&orbit)
    }

    pub fn beacon(&self, orbit: u64) -> Option<Hash> {
        self.beacons.get(&orbit).copied()
    }

    pub fn orbit_of(&self, view: u64) -> u64 {
        self.params.orbit_of(view)
    }

    /// Leader of `view`: a gravity-weighted pick from its orbit's committee, skipping the
    /// validators benched for its checkpoint (or the newest bench this ledger has).
    pub fn leader(&self, view: u64) -> Option<ValidatorId> {
        let o = self.orbit_of(view);
        let (c, b) = (self.committee(o)?, self.beacon(o)?);
        let rnd = hash_of("pulsar v0 leader", &[&b, &view.to_le_bytes()]);
        let k = self.params.checkpoint_of(view);
        let benched = self.benches.range(..=k).next_back().map(|(_, b)| b.as_slice()).unwrap_or(&[]);
        Some(c.pick_unbenched(&rnd, benched))
    }

    /// Record the views from the last finalized block up to `view`: each one strictly
    /// before `view` was skipped, so its leader missed. Benches are fixed as soon as every
    /// view before their cutoff is settled.
    fn settle_views(&mut self, view: u64, proposer: ValidatorId) {
        for w in self.last_view + 1..view {
            self.fix_benches(w);
            if let Some(l) = self.leader(w).map(|l| l as usize) {
                // Misses before the bench catches up (two checkpoints) are one episode: an
                // outage costs one strike, and only failing again after a return escalates.
                let cpv = self.params.checkpoint_views;
                if self.last_miss[l].is_none_or(|m| w >= m + 2 * cpv) {
                    self.strikes[l] = (self.strikes[l] + 1).min(6);
                }
                self.last_miss[l] = Some(w);
            }
        }
        self.fix_benches(view);
        // Leading a finalized block clears the record: repeat offenders only stay out longer.
        if let Some(s) = self.strikes.get_mut(proposer as usize) {
            *s = 0;
        }
    }

    /// Bench of checkpoint k: the slashed, and validators whose last missed slot falls in
    /// the `bench_checkpoints · 2^(strikes−1)` checkpoints before k−1. Fixed once views up to
    /// (k−1)·cpv are settled.
    fn fix_benches(&mut self, view: u64) {
        let cpv = self.params.checkpoint_views;
        while (self.next_bench - 1) * cpv <= view {
            let k = self.next_bench;
            let benched_at = |id: usize| {
                let span = self.params.bench_checkpoints << self.strikes[id].saturating_sub(1);
                self.last_miss[id].is_some_and(|m| m >= (k - 1).saturating_sub(span) * cpv)
            };
            let benched = self.validators.iter().filter(|v| v.slashed || benched_at(v.id as usize)).map(|v| v.id).collect();
            self.benches.insert(k, benched);
            self.next_bench += 1;
            while self.benches.len() > 16 {
                self.benches.pop_first();
            }
        }
    }

    pub fn apply_block(&mut self, block: &Block) -> Vec<LedgerEvent> {
        let mut events = Vec::new();
        let orbit = self.orbit_of(block.header.view);
        while self.known_orbit <= orbit {
            events.extend(self.start_orbit(self.known_orbit));
        }
        self.settle_views(block.header.view, block.header.proposer);
        // Beats run before this block's VRF is mixed in, so a beat sees only earlier blocks.
        let checkpoint = self.params.checkpoint_of(block.header.view);
        while self.next_beat <= checkpoint {
            events.extend(self.route_jobs(self.next_beat));
            events.extend(self.challenge_jobs(self.next_beat));
            self.next_beat += 1;
            let jobs = &self.jobs;
            self.job_inputs.get_mut().retain(|id, _| jobs.get(id).is_some_and(|j| live(j.status)));
        }
        // Added after the orbit starts so this block's VRF counts for its own orbit only.
        let vrf = bls::vrf_output(&block.header.beacon_vrf);
        let mix = self.vrf_mix.get(&orbit).copied().unwrap_or([0; 32]);
        self.vrf_mix.insert(orbit, hash_of("pulsar v0 vrf mix", &[&mix, &vrf]));
        self.vrf_chain = hash_of("pulsar v0 vrf chain", &[&self.vrf_chain, &vrf]);
        self.vrf_count += 1;
        // A VDF check costs every node tens of milliseconds, so a block gets at most one: a
        // leader can't make the network pay for a pile of bad outputs. Only a validly signed
        // post for an orbit still waiting uses it, so unsigned junk can't crowd out a real one.
        let mut vdf_checked = false;
        for tx in &block.txs {
            let result = match tx {
                Tx::Beacon { .. } if vdf_checked => Err("one beacon output per block".into()),
                Tx::Beacon { orbit, output, poster, sig } => self.check_beacon_poster(*orbit, output, *poster, sig).and_then(|_| {
                    vdf_checked = true;
                    self.post_beacon(*orbit, output)
                }),
                _ => self.apply_tx(tx, orbit, checkpoint),
            };
            match result {
                Ok(mut ev) => events.append(&mut ev),
                Err(reason) => events.push(LedgerEvent::TxRejected { reason }),
            }
        }
        // After this block's results, so a result and its deadline in one block still pays.
        events.extend(self.run_deadlines());
        self.height = block.header.height;
        self.last_view = block.header.view;
        events
    }

    /// First finalized block of orbit k seen: fix everything orbit k+1 needs.
    fn start_orbit(&mut self, k: u64) -> Vec<LedgerEvent> {
        let mut events = Vec::new();
        // VRFs are checked when a block is proposed and are unique, so no leader can grind
        // them, but the last leaders of an orbit could withhold blocks to choose between
        // mixes. So the mix goes through a VDF whose evaluation outlasts their decision: the
        // input fixed one orbit ago, its output posted during the orbit that just ended. The
        // beacon is fixed here, as early as before, so the chain never waits for the VDF; if
        // nobody posted an output for a whole orbit, a fallback keeps it live, with the
        // withholding bias back for that orbit.
        let entropy: [u8; 16] = match (self.vdf_inputs.remove(&k), self.vdf_outputs.remove(&k)) {
            (Some(_), Some(output)) => {
                self.beacons_by_vdf += 1;
                output
            }
            (Some(input), None) => {
                self.beacons_by_fallback += 1;
                hash_of("pulsar v1 beacon vdf fallback", &[&input])[..16].try_into().unwrap()
            }
            (None, _) => [0; 16], // orbit 1: no VRFs before genesis to draw from
        };
        let beacon_next = hash_of("pulsar v1 beacon", &[&self.beacons[&k], &entropy]);
        self.beacons.insert(k + 1, beacon_next);
        let mix = self.vrf_mix.get(&k.saturating_sub(1)).copied().unwrap_or([0; 32]);
        self.vdf_inputs.insert(k + 1, hash_of("pulsar v1 beacon vdf input", &[&self.beacons[&k], &mix]));
        // Frozen now, before any block of orbit k (whose VRFs feed beacon(k+2)) exists.
        let frozen = self.build_committee(k + 2);
        self.committees.insert(k + 2, frozen);
        let committee = &self.committees[&(k + 1)];
        let target = self.next_target(k);
        self.targets.insert(k + 1, target);
        events.push(LedgerEvent::OrbitStarted {
            orbit: k + 1,
            committee_size: committee.members.len(),
            total_weight: committee.total,
            target,
        });
        let closed = k.saturating_sub(1);
        let ids = self.tickets_in_orbit.get(&closed).cloned().unwrap_or_default();
        self.ticket_roots.insert(closed, ticket_root(&ids));
        self.known_orbit = k + 1;
        events
    }

    /// The beacon VDF still waiting for its output: (orbit it is due at, input).
    pub fn pending_beacon(&self) -> Option<(u64, Hash)> {
        self.vdf_inputs.iter().find(|(o, _)| !self.vdf_outputs.contains_key(o)).map(|(o, i)| (*o, *i))
    }

    /// A beacon post's cheap checks: the orbit still needs an output, and a validator signed
    /// the post.
    pub fn check_beacon_poster(&self, orbit: u64, output: &[u8; 16], poster: ValidatorId, sig: &[u8; 96]) -> Result<(), String> {
        if self.vdf_outputs.contains_key(&orbit) {
            return Err("beacon output already posted".into());
        }
        if !self.vdf_inputs.contains_key(&orbit) {
            return Err("no VDF input for this orbit".into());
        }
        let val = self.validators.get(poster as usize).ok_or("unknown poster")?;
        if !bls::verify(&val.pk, &beacon_post_message(orbit, output), sig) {
            return Err("bad beacon signature".into());
        }
        Ok(())
    }

    /// The costly check: one squaring per VDF step.
    pub fn check_beacon(&self, orbit: u64, output: &[u8; 16]) -> Result<(), String> {
        if self.vdf_outputs.contains_key(&orbit) {
            return Err("beacon output already posted".into());
        }
        let input = self.vdf_inputs.get(&orbit).ok_or("no VDF input for this orbit")?;
        if !pulsar_crypto::vdf::verify(input, self.params.vdf_steps, output) {
            return Err("wrong VDF output".into());
        }
        Ok(())
    }

    /// Record a beacon output whose post `apply_block` already checked.
    fn post_beacon(&mut self, orbit: u64, output: &[u8; 16]) -> Result<Vec<LedgerEvent>, String> {
        self.check_beacon(orbit, output)?;
        self.vdf_outputs.insert(orbit, *output);
        Ok(vec![])
    }

    /// Aim for `tickets_per_orbit`: scale the target by desired/actual of the last full
    /// orbit, at most 2× either way per step.
    fn next_target(&self, k: u64) -> u64 {
        let current = self.targets.get(&k).copied().unwrap_or(self.params.initial_target);
        let Some(done) = k.checked_sub(1) else { return current };
        let actual = self.tickets_in_orbit.get(&done).map(|v| v.len() as u64).unwrap_or(0);
        let factor = (self.params.tickets_per_orbit as f64 / actual.max(1) as f64).clamp(0.5, 2.0);
        ((current as f64) * factor).min(u64::MAX as f64) as u64
    }

    /// Block VRFs a job's routing hash must hold beyond the job's own block: half a
    /// checkpoint, so many leaders, not one, stand between a job and its server.
    fn min_route_vrfs(&self) -> u64 {
        (self.params.checkpoint_views / 2).max(1)
    }

    /// Routing beat of checkpoint `c`: jobs posted two or more checkpoints ago whose
    /// routing hash holds enough later block VRFs go to a gravity-weighted server of this
    /// orbit's committee. If views were skipped, routing waits instead of becoming
    /// predictable.
    fn route_jobs(&mut self, c: u64) -> Vec<LedgerEvent> {
        let mut events = Vec::new();
        let orbit = self.params.orbit_of(c * self.params.checkpoint_views);
        let (Some(beacon), Some(committee)) = (self.beacons.get(&orbit).copied(), self.committees.get(&orbit).cloned()) else { return events };
        let (chain, count, need) = (self.vrf_chain, self.vrf_count, self.min_route_vrfs());
        let deadline = count + self.params.job_timeout_blocks;
        for v in self.validators.iter_mut() {
            let due = v.pending_serves.iter().take_while(|(at, _)| *at <= c).count();
            if let Some((_, serves)) = v.pending_serves.drain(..due).next_back() {
                v.serves = serves;
            }
        }
        // Capability-aware: a job goes only to a committee member that declared its model and
        // isn't benched from routing; a job nobody can serve is refunded after the timeout.
        let eligible = |v: &ValidatorState, model: u32| !v.slashed && v.routing_bench_until <= c && v.serves.binary_search(&model).is_ok();
        let servers: Vec<(ValidatorId, Vec<u32>)> =
            self.validators.iter().map(|v| (v.id, (0..self.models.len() as u32).filter(|m| eligible(v, *m)).collect())).collect();
        let can_serve = |id: ValidatorId, model: u32| servers.get(id as usize).is_some_and(|(_, ms)| ms.contains(&model));
        let timeout = self.params.job_timeout_blocks;
        let mut refunds = Vec::new();
        for job in self.jobs.values_mut() {
            if job.status == JobStatus::Open && job.posted_checkpoint + 2 <= c && job.posted_vrf_count + need <= count {
                let rnd = hash_of("pulsar v0 route", &[&beacon, &chain, &job.id]);
                let Some(server) = committee.pick_where(&rnd, |id| can_serve(id, job.model)) else {
                    if count >= job.posted_vrf_count + timeout {
                        job.status = JobStatus::Refunded;
                        refunds.push((job.id, job.poster, job.fee));
                    }
                    continue;
                };
                job.status = JobStatus::Routed(server);
                job.server = Some(server);
                job.routed_checkpoint = c;
                job.deadline = deadline;
                self.job_deadlines.insert((deadline, job.id));
                events.push(LedgerEvent::JobRouted { job: job.id, poster: job.poster, server });
            }
        }
        for (job, poster, fee) in refunds {
            self.accounts[poster as usize].balance += fee;
            events.push(LedgerEvent::JobRefunded { job });
        }
        events
    }

    /// A server that let a routed job lapse (no commitment, or no opening) sits out of routing
    /// for `routing_bench_checkpoints`, so jobs stop landing on servers that don't serve.
    fn bench_from_routing(&mut self, server: ValidatorId) {
        let until = self.next_beat + self.params.routing_bench_checkpoints;
        if let Some(v) = self.validators.get_mut(server as usize) {
            v.routing_bench_until = v.routing_bench_until.max(until);
        }
    }

    /// A validator declares the whitelisted models it serves, replacing its previous list two
    /// checkpoints after inclusion. Taking effect at once would let the leader of the last
    /// block before a routing beat, who can compute that beat's randomness, add or drop
    /// models in the same block to steer which jobs it gets. Declarations queue rather than
    /// replace each other, so a later one can't cancel or postpone one already pending either:
    /// eligibility at beat c is fixed by declarations included before checkpoint c − 1.
    fn serve_models(&mut self, validator: ValidatorId, seq: u64, models: &[u32], sig: &[u8; 96], checkpoint: u64) -> Result<Vec<LedgerEvent>, String> {
        let n_models = self.models.len() as u32;
        let val = self.validators.get(validator as usize).ok_or("unknown validator")?;
        if seq != val.serve_seq + 1 {
            return Err("stale or out-of-order declaration".into());
        }
        if models.iter().any(|m| *m >= n_models) {
            return Err("model not whitelisted".into());
        }
        if !bls::verify(&val.pk, &serve_models_message(validator, seq, models), sig) {
            return Err("bad declaration signature".into());
        }
        let mut serves = models.to_vec();
        serves.sort_unstable();
        serves.dedup();
        let v = &mut self.validators[validator as usize];
        let at = checkpoint + 2;
        // Two declarations of one checkpoint take effect at the same beat: keep the later.
        if v.pending_serves.last().is_some_and(|(last, _)| *last == at) {
            v.pending_serves.pop();
        }
        v.pending_serves.push((at, serves));
        v.serve_seq = seq;
        Ok(vec![])
    }

    /// Challenge beat of checkpoint `c`: committed jobs get their Freivalds challenge under
    /// the routing rule (two checkpoints after the commit, and half a checkpoint of later
    /// block VRFs), so neither the server nor the leader that included the commit knows r
    /// while C can still change.
    fn challenge_jobs(&mut self, c: u64) -> Vec<LedgerEvent> {
        let mut events = Vec::new();
        let orbit = self.params.orbit_of(c * self.params.checkpoint_views);
        let Some(beacon) = self.beacons.get(&orbit).copied() else { return events };
        let (chain, count, need) = (self.vrf_chain, self.vrf_count, self.min_route_vrfs());
        let deadline = count + self.params.job_timeout_blocks;
        for job in self.jobs.values_mut() {
            let JobStatus::Committed(server) = job.status else { continue };
            if job.commit_checkpoint + 2 <= c && job.commit_vrf_count + need <= count {
                let c_root = job.c_root.unwrap_or_default();
                job.challenge = Some(hash_of("pulsar v1 job challenge", &[&beacon, &chain, &job.id, &c_root]));
                job.status = JobStatus::Challenged(server);
                job.deadline = deadline;
                self.job_deadlines.insert((deadline, job.id));
                events.push(LedgerEvent::JobChallenged { job: job.id, server });
            }
        }
        events
    }

    /// Stage deadlines, counted in finalized blocks: a routed job nobody committed to is
    /// refunded; a challenged job nobody opened is refunded and its bond forfeited; an opened
    /// job whose fraud window closed is paid. Entries left from earlier stages are skipped.
    fn run_deadlines(&mut self) -> Vec<LedgerEvent> {
        let mut events = Vec::new();
        while let Some(&(deadline, id)) = self.job_deadlines.first() {
            if deadline > self.vrf_count {
                break;
            }
            self.job_deadlines.pop_first();
            let Some(job) = self.jobs.get(&id).cloned() else { continue };
            if job.deadline != deadline {
                continue;
            }
            match job.status {
                JobStatus::Routed(server) => {
                    self.jobs.get_mut(&id).unwrap().status = JobStatus::Refunded;
                    self.accounts[job.poster as usize].balance += job.fee;
                    self.bench_from_routing(server);
                    events.push(LedgerEvent::JobRefunded { job: id });
                }
                JobStatus::Challenged(server) => {
                    self.jobs.get_mut(&id).unwrap().status = JobStatus::Refunded;
                    self.accounts[job.poster as usize].balance += job.fee;
                    self.burned += job.bond;
                    self.bench_from_routing(server);
                    events.push(LedgerEvent::JobForfeited { job: id, server });
                }
                JobStatus::Opened(server) => events.push(self.settle_job(&job, server)),
                _ => {}
            }
        }
        events
    }

    fn settle_job(&mut self, job: &Job, server: ValidatorId) -> LedgerEvent {
        let burned = (job.fee as f64 * self.params.fee_burn) as u64;
        let paid = job.fee - burned;
        let bonus = self.params.job_bonus;
        self.burned += burned;
        self.minted += bonus;
        // Design rule: usefulness pays liquid rewards, never gravity.
        self.accounts[server as usize].balance += paid + bonus + job.bond;
        self.jobs.get_mut(&job.id).unwrap().status = JobStatus::Done;
        LedgerEvent::JobSettled { job: job.id, server, paid, burned, bonus }
    }

    /// A proven wrong product: the poster is refunded, and when a fraud proof showed it, gets
    /// half the bond too; the rest is burned and the server loses its gravity. The bounty goes
    /// to the poster, not the submitter: a proof is public once broadcast, so anyone (the
    /// server, or the leader including it) could otherwise copy it and take the reward.
    /// Paying outside auditors would need commit-reveal.
    fn job_fraud_found(&mut self, job: &Job, server: ValidatorId, challenger: Option<AccountId>) -> Vec<LedgerEvent> {
        self.jobs.get_mut(&job.id).unwrap().status = JobStatus::Fraud;
        let bounty = challenger.map(|_| job.bond / 2).unwrap_or(0);
        self.accounts[job.poster as usize].balance += job.fee + bounty;
        self.burned += job.bond - bounty;
        let mut events = vec![LedgerEvent::JobFraud { job: job.id, server, challenger }];
        events.extend(self.slash(server, "wrong job result"));
        events
    }

    fn apply_tx(&mut self, tx: &Tx, orbit: u64, checkpoint: u64) -> Result<Vec<LedgerEvent>, String> {
        match tx {
            Tx::Transfer { from, to, amount, nonce, sig } => self.transfer(*from, *to, *amount, *nonce, sig),
            Tx::Ticket { miner, bytes } => Ok(vec![self.ticket(*miner, bytes, orbit, false)]),
            Tx::CorrTicket { miner, bytes } => Ok(vec![self.ticket(*miner, bytes, orbit, true)]),
            Tx::ServeModels { validator, seq, models, sig } => self.serve_models(*validator, *seq, models, sig, checkpoint),
            Tx::JobPost { poster, nonce, model, fee, input_root, input_seed, sig } => {
                self.job_post(*poster, *nonce, *model, *fee, input_root, *input_seed, sig, checkpoint)
            }
            Tx::JobCommit { job, server, c_root, ticket, sig } => self.job_commit(job, *server, c_root, ticket, sig, checkpoint),
            Tx::JobOpen { job, server, z, y, rows, sig } => self.job_open(job, *server, z, y, rows, sig),
            Tx::JobFraud { job, challenger, row, sig } => self.job_fraud(job, *challenger, row, sig),
            Tx::Seal(seal) => self.seal(seal, orbit),
            Tx::Evidence(ev) => self.evidence(ev),
            Tx::Beacon { orbit, output, poster, sig } => self.check_beacon_poster(*orbit, output, *poster, sig).and_then(|_| self.post_beacon(*orbit, output)),
        }
    }

    fn transfer(&mut self, from: AccountId, to: AccountId, amount: u64, nonce: u64, sig: &[u8; 96]) -> Result<Vec<LedgerEvent>, String> {
        let acct = self.accounts.get(from as usize).ok_or("unknown sender")?;
        if (to as usize) >= self.accounts.len() {
            return Err("unknown recipient".into());
        }
        if acct.nonce != nonce || acct.balance < amount {
            return Err("bad nonce or balance".into());
        }
        if !bls::verify(&acct.pk, &transfer_message(from, to, amount, nonce), sig) {
            return Err("bad transfer signature".into());
        }
        self.accounts[from as usize].balance -= amount;
        self.accounts[from as usize].nonce += 1;
        self.accounts[to as usize].balance += amount;
        Ok(vec![])
    }

    /// Everything that makes a ticket acceptable in `orbit`, without changing state. Nodes
    /// run it before admitting a ticket to their mempool, so unworked candidates are neither
    /// relayed nor included (they would make validators run the lottery for the sender).
    pub fn check_ticket(&self, miner: ValidatorId, bytes: &[u8], orbit: u64) -> Result<Hash, String> {
        let t = Ticket::from_bytes(bytes, &self.params.slice).ok_or("malformed")?;
        let target = self.ticket_context(miner, &t.miner, &t.beacon, orbit)?;
        if !self.inputs_bound(miner, &t) {
            return Err("inputs not bound to a job or the beacon".into());
        }
        let id = t.id();
        if self.seen_tickets.contains(&id) {
            return Err("duplicate".into());
        }
        verify(&t, &self.params.slice, target).map_err(|e| format!("{e:?}"))?;
        Ok(id)
    }

    /// The same for a correction-layer ticket (Construction T). These exist only for routed
    /// jobs, whose product is the useful output: the roots must name a live job routed to this
    /// miner, whose inputs are regenerated from its model and input seed (this MVP's stand-in
    /// for data availability).
    pub fn check_corr_ticket(&self, miner: ValidatorId, bytes: &[u8], orbit: u64) -> Result<Hash, String> {
        let p = self.params.slice;
        let t = CorrTicket::from_bytes(bytes).ok_or("malformed")?;
        let target = self.ticket_context(miner, &t.miner, &t.beacon, orbit)?;
        let job = self.routed_job(miner, &t.root_a, &t.root_b).ok_or("correction tickets need a job routed to this miner")?;
        if t.input_seed != job.input_seed {
            return Err("input seed is not the job's".into());
        }
        let id = t.id(&p);
        if self.seen_tickets.contains(&id) {
            return Err("duplicate".into());
        }
        let inputs = self.job_inputs.borrow_mut().entry(job.id).or_insert_with(|| Rc::new((model_weights(job.model, &p), sample_matrix(p.n, job.input_seed)))).clone();
        verify_corr(&t, &p, target, &inputs.0, &inputs.1).map_err(|e| format!("{e:?}"))?;
        Ok(id)
    }

    /// Checks shared by both kinds of ticket; returns the target of the ticket's beacon orbit.
    fn ticket_context(&self, miner: ValidatorId, miner_id: &Hash, beacon: &Hash, orbit: u64) -> Result<u64, String> {
        let val = self.validators.get(miner as usize).ok_or("unknown miner")?;
        if val.slashed {
            return Err("miner slashed".into());
        }
        if *miner_id != val.miner_id {
            return Err("ticket seed bound to another miner".into());
        }
        // Tickets may use this orbit's beacon or the previous one (in-flight at the boundary).
        let beacon_orbit = [orbit, orbit.saturating_sub(1)].into_iter().find(|o| self.beacons.get(o) == Some(beacon)).ok_or("stale or unknown beacon")?;
        Ok(self.targets.get(&beacon_orbit).copied().unwrap_or(self.params.initial_target))
    }

    /// Miners don't choose their inputs (research/useful-gap.md §5): a ticket's roots are a
    /// job routed to this miner (the model's weights and the posted input) or identifiers of
    /// the fallback inputs the beacon expands for this miner and nonce. A miner that knew its
    /// product could otherwise derive one layer's tickets from the others without computing it.
    fn inputs_bound(&self, miner: ValidatorId, t: &Ticket) -> bool {
        if t.nonce != 0 {
            return fallback_ids(&t.beacon, &t.miner, t.nonce) == (t.root_a, t.root_b);
        }
        self.routed_job(miner, &t.root_a, &t.root_b).is_some()
    }

    /// The live job routed to `miner` whose inputs these roots commit to.
    fn routed_job(&self, miner: ValidatorId, root_a: &Hash, root_b: &Hash) -> Option<&Job> {
        self.jobs.values().find(|j| j.server == Some(miner) && live(j.status) && self.models[j.model as usize] == *root_a && j.input_root == *root_b)
    }

    fn ticket(&mut self, miner: ValidatorId, bytes: &[u8], orbit: u64, corr: bool) -> LedgerEvent {
        let checked = if corr { self.check_corr_ticket(miner, bytes, orbit) } else { self.check_ticket(miner, bytes, orbit) };
        let id = match checked {
            Ok(id) => id,
            Err(reason) => return LedgerEvent::TicketRejected { miner, reason },
        };
        self.seen_tickets.insert(id);
        self.tickets_in_orbit.entry(orbit).or_default().push(id);
        self.ticket_bytes.insert(id, bytes.to_vec());
        let reward = self.params.ticket_reward;
        self.minted += reward;
        let start = self.height;
        let span = self.params.vesting_blocks;
        self.validators[miner as usize].grants.push(Grant { amount: reward, start, span });
        LedgerEvent::TicketAccepted { miner, orbit }
    }

    #[allow(clippy::too_many_arguments)]
    fn job_post(&mut self, poster: AccountId, nonce: u64, model: u32, fee: u64, input_root: &Hash, input_seed: u64, sig: &[u8; 96], checkpoint: u64) -> Result<Vec<LedgerEvent>, String> {
        let acct = self.accounts.get(poster as usize).ok_or("unknown poster")?;
        if (model as usize) >= self.models.len() {
            return Err("model not whitelisted".into());
        }
        if acct.nonce != nonce || acct.balance < fee || fee == 0 {
            return Err("bad nonce, balance or fee".into());
        }
        if !bls::verify(&acct.pk, &job_post_message(poster, nonce, model, fee, input_root, input_seed), sig) {
            return Err("bad job signature".into());
        }
        let id = job_id(poster, nonce, input_root);
        self.accounts[poster as usize].balance -= fee;
        self.accounts[poster as usize].nonce += 1;
        // The input must be the one its root commits to, or no server could serve the job and
        // a poster could get honest servers benched from routing for its lapse. Checking costs
        // one commitment, so a signed mismatch burns the fee instead of being free to send.
        if *input_root != commit_b(&sample_matrix(self.params.slice.n, input_seed), &self.params.slice).root() {
            self.burned += fee;
            return Ok(vec![LedgerEvent::TxRejected { reason: "job input doesn't match its root: fee burned".into() }]);
        }
        self.jobs.insert(
            id,
            Job {
                id,
                poster,
                model,
                fee,
                input_root: *input_root,
                input_seed,
                posted_checkpoint: checkpoint,
                posted_vrf_count: self.vrf_count,
                routed_checkpoint: 0,
                server: None,
                status: JobStatus::Open,
                c_root: None,
                commit_checkpoint: 0,
                commit_vrf_count: 0,
                challenge: None,
                sketch_y: Vec::new(),
                bond: 0,
                deadline: 0,
            },
        );
        Ok(vec![])
    }

    #[allow(clippy::too_many_arguments)]
    fn job_commit(&mut self, id: &Hash, server: ValidatorId, c_root: &Hash, ticket: &[u8], sig: &[u8; 96], checkpoint: u64) -> Result<Vec<LedgerEvent>, String> {
        let job = self.jobs.get(id).ok_or("unknown job")?.clone();
        if job.status != JobStatus::Routed(server) {
            return Err("job not routed to this server".into());
        }
        let val = self.validators.get(server as usize).ok_or("unknown server")?;
        if !bls::verify(&val.pk, &job_commit_message(id, server, c_root), sig) {
            return Err("bad commit signature".into());
        }
        let t = Ticket::from_bytes(ticket, &self.params.slice).ok_or("malformed job ticket")?;
        // Job binding: the slice multiplies the whitelisted model's committed weights by the
        // job's committed input, and was mined by the server.
        if t.root_a != self.models[job.model as usize] || t.root_b != job.input_root || t.miner != val.miner_id {
            return Err("ticket not bound to this job".into());
        }
        verify(&t, &self.params.slice, u64::MAX).map_err(|e| format!("job ticket invalid: {e:?}"))?;
        let bond = job.fee * self.params.job_bond_per_fee;
        let acct = &mut self.accounts[server as usize];
        if acct.balance < bond {
            return Err("server cannot cover the bond".into());
        }
        acct.balance -= bond;
        let (count, j) = (self.vrf_count, self.jobs.get_mut(id).unwrap());
        j.status = JobStatus::Committed(server);
        j.c_root = Some(*c_root);
        j.commit_checkpoint = checkpoint;
        j.commit_vrf_count = count;
        j.bond = bond;
        Ok(vec![])
    }

    /// The sketch is checked in full against the public inputs (MVP: A is the model's
    /// weights, B is regenerated from the job's seed), and the audit rows the challenge drew
    /// must match it. A signed opening that fails is fraud: the server's own words prove it.
    #[allow(clippy::too_many_arguments)]
    fn job_open(&mut self, id: &Hash, server: ValidatorId, z: &[u64], y: &[u64], rows: &[RowOpening], sig: &[u8; 96]) -> Result<Vec<LedgerEvent>, String> {
        let job = self.jobs.get(id).ok_or("unknown job")?.clone();
        if job.status != JobStatus::Challenged(server) {
            return Err("job not awaiting this server's sketch".into());
        }
        let val = self.validators.get(server as usize).ok_or("unknown server")?;
        if !bls::verify(&val.pk, &job_open_message(id, server, z, y, rows), sig) {
            return Err("bad open signature".into());
        }
        let n = self.params.slice.n;
        if z.len() != n || y.len() != n {
            return Ok(self.job_fraud_found(&job, server, None));
        }
        let (seed, c_root) = (job.challenge.unwrap_or_default(), job.c_root.unwrap_or_default());
        let r = freivalds::challenge_vector(&seed, n);
        let b = sample_matrix(n, job.input_seed);
        let a = crate::params::model_weights(job.model, &self.params.slice);
        let audit = freivalds::audit_rows(&seed, n, self.params.job_audit_rows);
        let sketch_ok = z == freivalds::mat_vec(&b, &r, n) && y == freivalds::mat_vec(&a, z, n);
        let rows_ok = sketch_ok
            && rows.len() == audit.len()
            && rows.iter().zip(&audit).all(|(o, &i)| o.index as usize == i && self.row_matches(o, &c_root, &r, y, n));
        if !rows_ok {
            return Ok(self.job_fraud_found(&job, server, None));
        }
        let deadline = self.vrf_count + self.params.fraud_window_blocks;
        let j = self.jobs.get_mut(id).unwrap();
        j.status = JobStatus::Opened(server);
        j.sketch_y = y.to_vec();
        j.deadline = deadline;
        self.job_deadlines.insert((deadline, *id));
        Ok(vec![LedgerEvent::JobOpened { job: *id, server }])
    }

    /// A committed row of C whose dot product with r is the claimed y_i.
    fn row_matches(&self, o: &RowOpening, c_root: &Hash, r: &[u64], y: &[u64], n: usize) -> bool {
        o.row.len() == n
            && verify_path_exact(c_root, &freivalds::row_leaf(&o.row), o.index as usize, &o.path, n)
            && y.get(o.index as usize).is_some_and(|&yi| freivalds::row_dot(&o.row, r) == yi)
    }

    fn job_fraud(&mut self, id: &Hash, challenger: AccountId, o: &RowOpening, sig: &[u8; 96]) -> Result<Vec<LedgerEvent>, String> {
        let job = self.jobs.get(id).ok_or("unknown job")?.clone();
        let JobStatus::Opened(server) = job.status else { return Err("job not in its fraud window".into()) };
        let acct = self.accounts.get(challenger as usize).ok_or("unknown challenger")?;
        if !bls::verify(&acct.pk, &job_fraud_message(id, challenger, o), sig) {
            return Err("bad fraud signature".into());
        }
        let n = self.params.slice.n;
        let c_root = job.c_root.unwrap_or_default();
        // The row must be the committed one; only then can a mismatch prove anything.
        if o.row.len() != n || (o.index as usize) >= n || !verify_path_exact(&c_root, &freivalds::row_leaf(&o.row), o.index as usize, &o.path, n) {
            return Err("row not under the server's commitment".into());
        }
        let r = freivalds::challenge_vector(&job.challenge.unwrap_or_default(), n);
        if job.sketch_y.get(o.index as usize).is_none_or(|&yi| freivalds::row_dot(&o.row, &r) == yi) {
            return Err("row agrees with the sketch".into());
        }
        Ok(self.job_fraud_found(&job, server, Some(challenger)))
    }

    fn seal(&mut self, seal: &Seal, orbit: u64) -> Result<Vec<LedgerEvent>, String> {
        if seal.orbit != orbit + 1 {
            return Err("seals must target the next orbit".into());
        }
        if seal.seats == 0 || self.seals.contains_key(&seal.nullifier) {
            return Err("empty or duplicate seal".into());
        }
        // Checked before storing so nobody can squat a nullifier with a junk seal.
        if !crate::jury::seal_attested(seal) {
            return Err("seal not attested".into());
        }
        self.seals.insert(seal.nullifier, seal.clone());
        Ok(vec![])
    }

    fn slash(&mut self, v: ValidatorId, reason: &'static str) -> Vec<LedgerEvent> {
        let burned = self.gravity(v, self.height);
        let val = &mut self.validators[v as usize];
        if val.slashed {
            return vec![];
        }
        val.slashed = true;
        self.burned += burned;
        // Committees are frozen two orbits ahead; drop the slashed validator from the ones
        // not yet in use, so the freeze doesn't lengthen how long it keeps its vote. This is
        // deterministic: a node only acts in orbit k+2 after finalizing every block of orbit
        // k, this one included. (The orbit in use and the next one keep it, as before.)
        for c in self.committees.range_mut(self.known_orbit + 1..).map(|(_, c)| c) {
            c.members.retain(|m| m.id != v);
            c.total = c.members.iter().map(|m| m.weight).sum();
        }
        vec![LedgerEvent::Slashed { validator: v, burned, reason }]
    }

    fn evidence(&mut self, ev: &Evidence) -> Result<Vec<LedgerEvent>, String> {
        match ev {
            Evidence::DoubleVote(a, b) => {
                let ok = a.voter == b.voter
                    && a.kind == b.kind
                    && a.kind != VoteKind::Nullify
                    && a.view == b.view
                    && a.block != b.block;
                let pk = self.validators.get(a.voter as usize).ok_or("unknown voter")?.pk;
                let signed = |v: &Vote| bls::verify(&pk, &vote_message(v.kind, v.view, &v.block), &v.sig);
                if !ok || !signed(a) || !signed(b) {
                    return Err("not an equivocation".into());
                }
                Ok(self.slash(a.voter, "consensus double vote"))
            }
            Evidence::JurorDoubleVote(a, b) => {
                if a.nullifier != b.nullifier || a.checkpoint != b.checkpoint || a.block == b.block {
                    return Err("not a juror double vote".into());
                }
                let seal = self.seals.get(&a.nullifier).ok_or("unknown seat")?;
                let (xa, xb) = (message_x(&jury_message(a.checkpoint, &a.block)), message_x(&jury_message(b.checkpoint, &b.block)));
                if !verify_opening(&seal.line, &xa, &a.opening) || !verify_opening(&seal.line, &xb, &b.opening) {
                    return Err("openings do not match the seat".into());
                }
                let id = unmask(&xa, &a.opening, &xb, &b.opening).ok_or("same point twice")?;
                let commit = id_commitment(&id);
                let v = self.validators.iter().find(|v| v.juror_commit == commit).map(|v| v.id).ok_or("unmasked id not registered")?;
                Ok(self.slash(v, "juror double vote (unmasked)"))
            }
        }
    }

    /// Merkle proof that ticket `id` is in orbit `orbit`'s ticket root (light-client sampling).
    pub fn ticket_proof(&self, orbit: u64, index: usize) -> Option<(Vec<u8>, Vec<Hash>)> {
        let ids = self.tickets_in_orbit.get(&orbit)?;
        let id = ids.get(index)?;
        let tree = MerkleTree::from_leaves(ids.iter().map(|i| leaf_hash(i)).collect());
        Some((self.ticket_bytes.get(id)?.clone(), tree.path(index)))
    }
}

pub fn ticket_root(ids: &[Hash]) -> Hash {
    if ids.is_empty() {
        return [0u8; 32];
    }
    MerkleTree::from_leaves(ids.iter().map(|i| leaf_hash(i)).collect()).root()
}
