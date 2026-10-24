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

use crate::params::{ChainParams, Genesis};
use crate::types::*;
use pulsar_core::merkle::{leaf_hash, MerkleTree};
use pulsar_core::ticket::{verify, Ticket};
use pulsar_crypto::bls::{self, PkBytes};
use pulsar_crypto::line::{id_commitment, message_x, unmask, verify_opening};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobStatus {
    Open,
    Routed(ValidatorId),
    Done,
    Refunded,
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
}

#[derive(Clone, Debug, PartialEq)]
pub enum LedgerEvent {
    OrbitStarted { orbit: u64, committee_size: usize, total_weight: u64, target: u64 },
    TicketAccepted { miner: ValidatorId, orbit: u64 },
    TicketRejected { miner: ValidatorId, reason: String },
    Slashed { validator: ValidatorId, burned: u64, reason: &'static str },
    JobRouted { job: Hash, poster: AccountId, server: ValidatorId },
    JobSettled { job: Hash, server: ValidatorId, paid: u64, burned: u64, bonus: u64 },
    JobRefunded { job: Hash },
    TxRejected { reason: String },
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
            self.next_beat += 1;
        }
        // Added after the orbit starts so this block's VRF counts for its own orbit only.
        let vrf = bls::vrf_output(&block.header.beacon_vrf);
        let mix = self.vrf_mix.get(&orbit).copied().unwrap_or([0; 32]);
        self.vrf_mix.insert(orbit, hash_of("pulsar v0 vrf mix", &[&mix, &vrf]));
        self.vrf_chain = hash_of("pulsar v0 vrf chain", &[&self.vrf_chain, &vrf]);
        self.vrf_count += 1;
        for tx in &block.txs {
            match self.apply_tx(tx, orbit, checkpoint) {
                Ok(mut ev) => events.append(&mut ev),
                Err(reason) => events.push(LedgerEvent::TxRejected { reason }),
            }
        }
        // After this block's results, so a result and its deadline in one block still pays.
        events.extend(self.refund_overdue());
        self.height = block.header.height;
        self.last_view = block.header.view;
        events
    }

    /// First finalized block of orbit k seen: fix everything orbit k+1 needs.
    fn start_orbit(&mut self, k: u64) -> Vec<LedgerEvent> {
        let mut events = Vec::new();
        // VRFs are checked when a block is proposed and are unique, so no leader can grind
        // this; the last leader of orbit k−1 can withhold its block, about one bit of bias
        // per orbit. A threshold beacon would remove that.
        let mix = self.vrf_mix.get(&k.saturating_sub(1)).copied().unwrap_or([0; 32]);
        let beacon_next = hash_of("pulsar v0 beacon", &[&self.beacons[&k], &mix]);
        self.beacons.insert(k + 1, beacon_next);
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
        for job in self.jobs.values_mut() {
            if job.status == JobStatus::Open && job.posted_checkpoint + 2 <= c && job.posted_vrf_count + need <= count {
                let server = committee.pick(&hash_of("pulsar v0 route", &[&beacon, &chain, &job.id]));
                job.status = JobStatus::Routed(server);
                job.server = Some(server);
                job.routed_checkpoint = c;
                self.job_deadlines.insert((deadline, job.id));
                events.push(LedgerEvent::JobRouted { job: job.id, poster: job.poster, server });
            }
        }
        events
    }

    /// Refund routed jobs whose server let `job_timeout_blocks` finalized blocks pass.
    fn refund_overdue(&mut self) -> Vec<LedgerEvent> {
        let mut events = Vec::new();
        while let Some(&(deadline, id)) = self.job_deadlines.first() {
            if deadline > self.vrf_count {
                break;
            }
            self.job_deadlines.pop_first();
            let Some(job) = self.jobs.get_mut(&id) else { continue };
            if matches!(job.status, JobStatus::Routed(_)) {
                job.status = JobStatus::Refunded;
                self.accounts[job.poster as usize].balance += job.fee;
                events.push(LedgerEvent::JobRefunded { job: id });
            }
        }
        events
    }

    fn apply_tx(&mut self, tx: &Tx, orbit: u64, checkpoint: u64) -> Result<Vec<LedgerEvent>, String> {
        match tx {
            Tx::Transfer { from, to, amount, nonce, sig } => self.transfer(*from, *to, *amount, *nonce, sig),
            Tx::Ticket { miner, bytes } => Ok(vec![self.ticket(*miner, bytes, orbit)]),
            Tx::JobPost { poster, nonce, model, fee, input_root, input_seed, sig } => {
                self.job_post(*poster, *nonce, *model, *fee, input_root, *input_seed, sig, checkpoint)
            }
            Tx::JobResult { job, server, output_root, ticket, sig } => self.job_result(job, *server, output_root, ticket, sig),
            Tx::Seal(seal) => self.seal(seal, orbit),
            Tx::Evidence(ev) => self.evidence(ev),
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

    fn ticket(&mut self, miner: ValidatorId, bytes: &[u8], orbit: u64) -> LedgerEvent {
        let reject = |reason: &str| LedgerEvent::TicketRejected { miner, reason: reason.into() };
        let Some(val) = self.validators.get(miner as usize) else { return reject("unknown miner") };
        if val.slashed {
            return reject("miner slashed");
        }
        let Some(t) = Ticket::from_bytes(bytes, &self.params.slice) else { return reject("malformed") };
        if t.miner != val.miner_id {
            return reject("ticket seed bound to another miner");
        }
        // Tickets may use this orbit's beacon or the previous one (in-flight at the boundary).
        let Some(beacon_orbit) = [orbit, orbit.saturating_sub(1)].into_iter().find(|o| self.beacons.get(o) == Some(&t.beacon)) else {
            return reject("stale or unknown beacon");
        };
        let id = t.id();
        if self.seen_tickets.contains(&id) {
            return reject("duplicate");
        }
        let target = self.targets.get(&beacon_orbit).copied().unwrap_or(self.params.initial_target);
        if let Err(e) = verify(&t, &self.params.slice, target) {
            return reject(&format!("{e:?}"));
        }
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
        self.jobs.insert(id, Job { id, poster, model, fee, input_root: *input_root, input_seed, posted_checkpoint: checkpoint, posted_vrf_count: self.vrf_count, routed_checkpoint: 0, server: None, status: JobStatus::Open });
        Ok(vec![])
    }

    fn job_result(&mut self, id: &Hash, server: ValidatorId, output_root: &Hash, ticket: &[u8], sig: &[u8; 96]) -> Result<Vec<LedgerEvent>, String> {
        let job = self.jobs.get(id).ok_or("unknown job")?.clone();
        if job.status != JobStatus::Routed(server) {
            return Err("job not routed to this server".into());
        }
        let val = self.validators.get(server as usize).ok_or("unknown server")?;
        if !bls::verify(&val.pk, &job_result_message(id, server, output_root), sig) {
            return Err("bad result signature".into());
        }
        let t = Ticket::from_bytes(ticket, &self.params.slice).ok_or("malformed job ticket")?;
        // Job binding (real): the slice multiplies the whitelisted model's committed weights
        // by the job's committed input, and was mined by the server.
        if t.root_a != self.models[job.model as usize] || t.root_b != job.input_root || t.miner != val.miner_id {
            return Err("ticket not bound to this job".into());
        }
        verify(&t, &self.params.slice, u64::MAX).map_err(|e| format!("job ticket invalid: {e:?}"))?;
        // STUB: a replay check (TOPLOC-style) would confirm B really is model activations
        // for the posted prompt. The MVP trusts the committed input.
        let burned = (job.fee as f64 * self.params.fee_burn) as u64;
        let paid = job.fee - burned;
        let bonus = self.params.job_bonus;
        self.burned += burned;
        self.minted += bonus;
        // Design rule: usefulness pays liquid rewards, never gravity.
        self.accounts[server as usize].balance += paid + bonus;
        self.jobs.get_mut(id).unwrap().status = JobStatus::Done;
        Ok(vec![LedgerEvent::JobSettled { job: *id, server, paid, burned, bonus }])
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
