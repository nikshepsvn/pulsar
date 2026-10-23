//! Light client ("starlight"): follows the chain by committee handoffs, never by work.
//!
//! - Present: each orbit, ≥ 2/3 of the current committee signs the next committee and the
//!   previous orbit's ticket root. One aggregate BLS check per orbit.
//! - Skipping: a client that was offline accepts a later committee if signers holding
//!   ≥ 1/3 of its *trusted* committee's weight signed it (Tendermint-style).
//! - Past: sample slice tickets from history and check them in ~0.2 ms each, so forging
//!   history needs real GPU work, not just old committee keys.

use crate::ledger::{ticket_root, Ledger};
use crate::params::{ChainParams, Genesis};
use crate::types::*;
use pulsar_core::merkle::{leaf_hash, verify_path_exact, MerkleTree};
use pulsar_core::ticket::{verify, Ticket};
use pulsar_crypto::bls;

pub struct LightClient {
    pub params: ChainParams,
    /// The committee for `orbit` is trusted.
    pub orbit: u64,
    pub committee: Vec<Member>,
    /// Every committee this client has verified, by orbit (for checking older blocks).
    pub history: std::collections::BTreeMap<u64, Vec<Member>>,
    pub ticket_roots: Vec<(u64, Hash)>,
    /// Keys allowed in any committee. Every key here has a proof of possession (genesis
    /// keys in this MVP), which is what makes aggregate checks safe from rogue-key forgery.
    pub registry: std::collections::HashSet<pulsar_crypto::bls::PkBytes>,
    pub bytes: u64,
}

fn weight(members: &[Member]) -> u64 {
    members.iter().map(|m| m.weight).sum()
}

fn signer_pks(members: &[Member], bits: &[u8]) -> Vec<pulsar_crypto::bls::PkBytes> {
    members.iter().enumerate().filter(|(i, _)| bitmap_get(bits, *i)).map(|(_, m)| m.pk).collect()
}

impl LightClient {
    pub fn from_genesis(g: &Genesis) -> Self {
        let committee = Ledger::genesis(g).committee(1).expect("genesis committee").members.clone();
        let history = std::collections::BTreeMap::from([(1, committee.clone())]);
        let registry = g.validators.iter().map(|v| v.pk).collect();
        Self { params: g.params.clone(), orbit: 1, committee, history, ticket_roots: Vec::new(), registry, bytes: 0 }
    }

    fn registered(&self, members: &[Member]) -> bool {
        members.iter().all(|m| self.registry.contains(&m.pk))
    }

    /// Move from committee(orbit) to committee(orbit+1).
    pub fn follow(&mut self, cert: &HandoffCert) -> Result<(), &'static str> {
        self.bytes += encode(cert).len() as u64;
        if cert.orbit != self.orbit {
            return Err("handoff for a different orbit");
        }
        if !self.registered(&cert.next) {
            return Err("next committee has an unregistered key");
        }
        let signed: u64 = self.committee.iter().enumerate().filter(|(i, _)| bitmap_get(&cert.signers, *i)).map(|(_, m)| m.weight).sum();
        if signed < weight(&self.committee) * 2 / 3 + 1 {
            return Err("handoff lacks 2/3 of the committee");
        }
        let digest = handoff_digest(cert.orbit, &committee_root(&cert.next), &cert.ticket_root);
        if !bls::verify_aggregate(&signer_pks(&self.committee, &cert.signers), &digest, &cert.agg) {
            return Err("bad handoff signature");
        }
        self.ticket_roots.push((cert.orbit.saturating_sub(1), cert.ticket_root));
        self.committee = cert.next.clone();
        self.orbit += 1;
        self.history.insert(self.orbit, self.committee.clone());
        Ok(())
    }

    /// Jump to committee(b) given the (unverified) committee(b−1) list and handoff(b−1).
    /// Safe if less than 1/3 of the *trusted* committee's weight is malicious.
    pub fn skip(&mut self, claimed_prev: &[Member], cert: &HandoffCert) -> Result<(), &'static str> {
        self.bytes += encode(cert).len() as u64 + encode(&claimed_prev.to_vec()).len() as u64;
        if cert.orbit < self.orbit {
            return Err("handoff older than the trusted committee (no rollback)");
        }
        // Rogue-key defence: every key that goes into the aggregate must be registered.
        if !self.registered(claimed_prev) || !self.registered(&cert.next) {
            return Err("committee list has an unregistered key");
        }
        let digest = handoff_digest(cert.orbit, &committee_root(&cert.next), &cert.ticket_root);
        let signers = signer_pks(claimed_prev, &cert.signers);
        if !bls::verify_aggregate(&signers, &digest, &cert.agg) {
            return Err("bad handoff signature");
        }
        let trusted_signed: u64 = self.committee.iter().filter(|m| signers.contains(&m.pk)).map(|m| m.weight).sum();
        if trusted_signed < weight(&self.committee) / 3 + 1 {
            return Err("too little of the trusted committee signed");
        }
        self.ticket_roots.push((cert.orbit.saturating_sub(1), cert.ticket_root));
        self.committee = cert.next.clone();
        self.orbit = cert.orbit + 1;
        self.history.insert(self.orbit, self.committee.clone());
        Ok(())
    }

    /// A block header is final if ≥ 2/3 of the committee for its orbit signed Finalize.
    pub fn verify_finality(&mut self, header: &Header, cert: &Cert) -> bool {
        self.bytes += (encode(header).len() + encode(cert).len()) as u64;
        let Some(committee) = self.history.get(&self.params.orbit_of(header.view)) else { return false };
        let signed: u64 = committee.iter().enumerate().filter(|(i, _)| bitmap_get(&cert.signers, *i)).map(|(_, m)| m.weight).sum();
        cert.kind == VoteKind::Finalize
            && cert.block == header.hash()
            && cert.view == header.view
            && signed > weight(committee) * 2 / 3
            && bls::verify_aggregate(&signer_pks(committee, &cert.signers), &vote_message(cert.kind, cert.view, &cert.block), &cert.agg)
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
        let Some(t) = Ticket::from_bytes(bytes, &self.params.slice) else { return false };
        verify_path_exact(root, &leaf_hash(&t.id()), index, path, count) && verify(&t, &self.params.slice, u64::MAX).is_ok()
    }
}

/// Merkle path for transaction `index` of a block (server side).
pub fn tx_proof(block: &Block, index: usize) -> Vec<Hash> {
    let ids: Vec<Hash> = block.txs.iter().map(tx_hash).collect();
    debug_assert_eq!(ticket_root(&ids), block.header.tx_root);
    MerkleTree::from_leaves(ids.iter().map(|i| leaf_hash(i)).collect()).path(index)
}
