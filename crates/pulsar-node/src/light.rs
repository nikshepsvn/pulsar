//! Light client ("starlight"): follows the chain by committee handoffs, never by work.
//!
//! - Present: each orbit, ≥ 2/3 of the current committee signs the next committee's digest
//!   (Merkle root of members, summed key, total weight) and the previous orbit's ticket
//!   root. The client keeps only digests: one pairing check per orbit, and a handoff whose
//!   whole committee signed has the same size at any committee size.
//! - Skipping: a client that was offline accepts a later committee if signers holding
//!   ≥ 1/3 of its *trusted* committee's weight signed it (Tendermint-style).
//! - Past: sample slice tickets from history and check them in ~0.2 ms each, so forging
//!   history needs real GPU work, not just old committee keys.

use crate::ledger::{ticket_root, Ledger};
use crate::params::{model_weights, ChainParams, Genesis};
use crate::types::*;
use pulsar_core::matrix::{commit_b, sample_matrix};
use pulsar_core::merkle::{leaf_hash, verify_path_exact, MerkleTree};
use pulsar_core::telescoped::{verify_corr, CorrTicket};
use pulsar_core::ticket::{verify, Ticket};
use pulsar_core::SliceParams;
use pulsar_crypto::bls::{self, PkBytes, SigBytes};
use std::collections::{BTreeMap, HashSet};

pub struct LightClient {
    pub params: ChainParams,
    /// The committee for `orbit` is trusted.
    pub orbit: u64,
    pub committee: CommitteeDigest,
    /// Every committee this client has verified, by orbit (for checking older blocks).
    pub history: BTreeMap<u64, CommitteeDigest>,
    /// Member lists fetched on demand for finality checks, each matched to its digest.
    lists: BTreeMap<u64, Vec<Member>>,
    pub ticket_roots: Vec<(u64, Hash)>,
    /// Keys with a proof of possession (genesis keys in this MVP). Skipping checks claimed
    /// committee lists against it, which is what keeps aggregate checks safe from rogue keys.
    pub registry: HashSet<PkBytes>,
    /// Whitelisted model roots from genesis: a job's correction ticket names its model by root.
    pub models: Vec<Hash>,
    pub bytes: u64,
}

/// Check that `cert` is signed by ≥ 2/3 of the committee behind `digest`. Signers are all
/// members not proven absent; their key is the committee key minus the absent keys, so
/// this costs one pairing check and one Merkle path per absent member, nothing per signer.
fn signed_by_two_thirds(digest: &CommitteeDigest, cert: &HandoffCert) -> Result<(), &'static str> {
    let mut seen = HashSet::new();
    let (mut absent_weight, mut absent_pks) = (0u64, Vec::new());
    for a in &cert.absent {
        if a.index >= digest.size || !seen.insert(a.index) {
            return Err("bad absent list");
        }
        if !verify_path_exact(&digest.root, &member_leaf(&a.member), a.index as usize, &a.path, digest.size as usize) {
            return Err("absent member is not in the committee");
        }
        absent_weight += a.member.weight;
        absent_pks.push(a.member.pk);
    }
    if digest.total.saturating_sub(absent_weight) < digest.total * 2 / 3 + 1 {
        return Err("handoff lacks 2/3 of the committee");
    }
    let signers = bls::subtract_pks(&digest.agg_pk, &absent_pks).ok_or("bad committee key")?;
    if !bls::verify(&signers, &handoff_digest(cert.orbit, &cert.next, &cert.ticket_root), &cert.agg) {
        return Err("bad handoff signature");
    }
    Ok(())
}

impl LightClient {
    pub fn from_genesis(g: &Genesis) -> Self {
        let members = Ledger::genesis(g).committee(1).expect("genesis committee").members.clone();
        let committee = committee_digest(&members);
        Self {
            params: g.params.clone(),
            orbit: 1,
            committee,
            history: BTreeMap::from([(1, committee)]),
            lists: BTreeMap::from([(1, members)]),
            ticket_roots: Vec::new(),
            registry: g.validators.iter().map(|v| v.pk).collect(),
            models: g.models.clone(),
            bytes: 0,
        }
    }

    fn accept(&mut self, cert: &HandoffCert) {
        self.ticket_roots.push((cert.orbit.saturating_sub(1), cert.ticket_root));
        self.committee = cert.next;
        self.orbit = cert.orbit + 1;
        self.history.insert(self.orbit, self.committee);
    }

    /// Move from committee(orbit) to committee(orbit+1).
    pub fn follow(&mut self, cert: &HandoffCert) -> Result<(), &'static str> {
        self.bytes += encode(cert).len() as u64;
        if cert.orbit != self.orbit {
            return Err("handoff for a different orbit");
        }
        signed_by_two_thirds(&self.committee, cert)?;
        self.accept(cert);
        Ok(())
    }

    /// Jump to committee(b+1) given handoff(b) and the (unverified) member list of
    /// committee(b). Safe if less than 1/3 of the *trusted* committee's weight is
    /// malicious: signers holding ≥ 1/3 of it must have signed. Needs both member lists,
    /// so it costs O(committee) bytes, but only once per skip.
    pub fn skip(&mut self, trusted: &[Member], claimed_prev: &[Member], cert: &HandoffCert) -> Result<(), &'static str> {
        self.bytes += (encode(cert).len() + encode(&trusted.to_vec()).len() + encode(&claimed_prev.to_vec()).len()) as u64;
        if cert.orbit < self.orbit {
            return Err("handoff older than the trusted committee (no rollback)");
        }
        if committee_digest(trusted) != self.committee {
            return Err("trusted member list does not match the trusted committee");
        }
        // Rogue-key defence: every key that goes into the aggregate must be registered.
        if !claimed_prev.iter().all(|m| self.registry.contains(&m.pk)) {
            return Err("committee list has an unregistered key");
        }
        signed_by_two_thirds(&committee_digest(claimed_prev), cert)?;
        let absent: HashSet<u32> = cert.absent.iter().map(|a| a.index).collect();
        let signers: HashSet<PkBytes> = claimed_prev.iter().enumerate().filter(|(i, _)| !absent.contains(&(*i as u32))).map(|(_, m)| m.pk).collect();
        let trusted_signed: u64 = trusted.iter().filter(|m| signers.contains(&m.pk)).map(|m| m.weight).sum();
        if trusted_signed < self.committee.total / 3 + 1 {
            return Err("too little of the trusted committee signed");
        }
        self.accept(cert);
        Ok(())
    }

    /// A block header is final if ≥ 2/3 of the committee for its orbit signed Finalize.
    /// Finality certificates name signers by bitmap, so this needs the orbit's member list,
    /// fetched once per orbit and matched to the verified digest.
    pub fn verify_finality(&mut self, header: &Header, cert: &Cert, members: &[Member]) -> bool {
        self.bytes += (encode(header).len() + encode(cert).len()) as u64;
        let orbit = self.params.orbit_of(header.view);
        let Some(digest) = self.history.get(&orbit).copied() else { return false };
        if !self.lists.contains_key(&orbit) {
            self.bytes += encode(&members.to_vec()).len() as u64;
            if committee_digest(members) != digest {
                return false;
            }
            self.lists.insert(orbit, members.to_vec());
        }
        let committee = &self.lists[&orbit];
        let signed: u64 = committee.iter().enumerate().filter(|(i, _)| bitmap_get(&cert.signers, *i)).map(|(_, m)| m.weight).sum();
        let pks: Vec<PkBytes> = committee.iter().enumerate().filter(|(i, _)| bitmap_get(&cert.signers, *i)).map(|(_, m)| m.pk).collect();
        cert.kind == VoteKind::Finalize
            && cert.block == header.hash()
            && cert.view == header.view
            && signed > digest.total * 2 / 3
            && bls::verify_aggregate(&pks, &vote_message(cert.kind, cert.view, &cert.block), &cert.agg)
    }

    /// A transaction is in a (verified) header if its Merkle path leads to the tx root.
    pub fn verify_inclusion(&mut self, header: &Header, tx: &Tx, index: usize, count: usize, path: &[Hash]) -> bool {
        self.bytes += (encode(tx).len() + 32 * path.len() + 8) as u64;
        verify_path_exact(&header.tx_root, &leaf_hash(&tx_hash(tx)), index, path, count)
    }

    /// Check one historical ticket against a ticket root this client has accepted.
    pub fn sample_ticket(&mut self, orbit: u64, bytes: &[u8], index: usize, count: usize, path: &[Hash]) -> bool {
        self.bytes += (bytes.len() + 32 * path.len() + 16) as u64;
        let Some((_, root)) = self.ticket_roots.iter().find(|(o, _)| *o == orbit) else { return false };
        let p = &self.params.slice;
        let Some(id) = ticket_id(bytes, p) else { return false };
        let valid = match Ticket::from_bytes(bytes, p) {
            Some(t) => verify(&t, p, u64::MAX).is_ok(),
            None => CorrTicket::from_bytes(bytes).is_some_and(|t| self.verify_job_corr(&t)),
        };
        verify_path_exact(root, &leaf_hash(&id), index, path, count) && valid
    }

    /// A job's correction ticket: its model must be whitelisted, and the input its seed
    /// regenerates must match its input root (the MVP's stand-in for fetching the input).
    fn verify_job_corr(&self, t: &CorrTicket) -> bool {
        let p = &self.params.slice;
        let Some(model) = self.models.iter().position(|m| *m == t.root_a) else { return false };
        let b = sample_matrix(p.n, t.input_seed);
        commit_b(&b, p).root() == t.root_b && verify_corr(t, p, u64::MAX, &model_weights(model as u32, p), &b).is_ok()
    }
}

/// Id of a stored ticket of either kind (a main slice or a correction layer). Each format checks
/// its exact length, so at most one parses.
pub fn ticket_id(bytes: &[u8], p: &SliceParams) -> Option<Hash> {
    Ticket::from_bytes(bytes, p).map(|t| t.id()).or_else(|| CorrTicket::from_bytes(bytes).map(|t| t.id(p)))
}

/// Server side: the handoff certificate for `orbit` from the votes collected so far, if
/// they hold a quorum. Every member that hasn't signed is listed with its Merkle path.
pub fn build_handoff(orbit: u64, cur: &[Member], next: CommitteeDigest, ticket_root: Hash, sigs: &BTreeMap<ValidatorId, SigBytes>) -> Option<HandoffCert> {
    let total: u64 = cur.iter().map(|m| m.weight).sum();
    let signed: u64 = cur.iter().filter(|m| sigs.contains_key(&m.id)).map(|m| m.weight).sum();
    if signed < total * 2 / 3 + 1 {
        return None;
    }
    let tree = committee_tree(cur);
    let absent = cur
        .iter()
        .enumerate()
        .filter(|(_, m)| !sigs.contains_key(&m.id))
        .map(|(i, m)| Absent { index: i as u32, member: m.clone(), path: tree.path(i) })
        .collect();
    let agg = bls::aggregate(&sigs.values().copied().collect::<Vec<_>>())?;
    Some(HandoffCert { orbit, next, ticket_root, absent, agg })
}

/// Merkle path for transaction `index` of a block (server side).
pub fn tx_proof(block: &Block, index: usize) -> Vec<Hash> {
    let ids: Vec<Hash> = block.txs.iter().map(tx_hash).collect();
    debug_assert_eq!(ticket_root(&ids), block.header.tx_root);
    MerkleTree::from_leaves(ids.iter().map(|i| leaf_hash(i)).collect()).path(index)
}
