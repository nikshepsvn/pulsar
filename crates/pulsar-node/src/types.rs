//! Wire and ledger types.

use pulsar_crypto::bls::{PkBytes, SigBytes};
use pulsar_crypto::line::{LineCommit, Opening};
use serde::{Deserialize, Serialize};
use serde_big_array::BigArray;

pub type Hash = [u8; 32];
pub type ValidatorId = u16;
pub type AccountId = u32;
pub type View = u64;

pub fn hash_of(domain: &str, parts: &[&[u8]]) -> Hash {
    pulsar_core::hash::hash_parts(domain, parts)
}

pub fn encode<T: Serialize>(v: &T) -> Vec<u8> {
    bincode::serialize(v).expect("in-memory serialization cannot fail")
}

pub fn decode<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> Option<T> {
    bincode::deserialize(bytes).ok()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Header {
    pub height: u64,
    pub view: View,
    pub parent: Hash,
    pub parent_view: View,
    pub proposer: ValidatorId,
    pub tx_root: Hash,
    pub time_ms: u64,
    /// The proposer's VRF on (orbit beacon, view). A BLS signature is unique per key and
    /// message, so a proposer can withhold its contribution but can't grind it.
    #[serde(with = "BigArray")]
    pub beacon_vrf: SigBytes,
}

pub fn beacon_vrf_message(orbit: u64, view: View, beacon: &Hash) -> Vec<u8> {
    let mut m = b"pulsar v0 beacon contribution".to_vec();
    m.extend_from_slice(&orbit.to_le_bytes());
    m.extend_from_slice(&view.to_le_bytes());
    m.extend_from_slice(beacon);
    m
}

impl Header {
    pub fn hash(&self) -> Hash {
        hash_of("pulsar v0 header", &[&encode(self)])
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Block {
    pub header: Header,
    pub txs: Vec<Tx>,
}

pub fn tx_hash(tx: &Tx) -> Hash {
    hash_of("pulsar v0 tx", &[&encode(tx)])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoteKind {
    Notarize,
    Nullify,
    Finalize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vote {
    pub kind: VoteKind,
    pub view: View,
    /// Block hash for notarize/finalize; zero for nullify.
    pub block: Hash,
    pub voter: ValidatorId,
    #[serde(with = "BigArray")]
    pub sig: SigBytes,
}

pub fn vote_message(kind: VoteKind, view: View, block: &Hash) -> Vec<u8> {
    let tag: u8 = match kind {
        VoteKind::Notarize => 1,
        VoteKind::Nullify => 2,
        VoteKind::Finalize => 3,
    };
    let mut m = b"pulsar v0 vote".to_vec();
    m.push(tag);
    m.extend_from_slice(&view.to_le_bytes());
    m.extend_from_slice(block);
    m
}

/// Aggregate of votes from a committee subset (bitmap over committee positions).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cert {
    pub kind: VoteKind,
    pub view: View,
    pub block: Hash,
    pub signers: Vec<u8>,
    #[serde(with = "BigArray")]
    pub agg: SigBytes,
}

/// A sealed, anonymous jury seat for one future checkpoint (hidden until used).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Seal {
    pub orbit: u64,
    pub nullifier: Hash,
    pub line: LineCommit,
    pub seats: u32,
    /// H(checkpoint ‖ salt): hides which checkpoint the seat is for until the vote.
    pub checkpoint_commit: Hash,
    /// STUB: a trusted attester's signature over (orbit, nullifier, line, seats,
    /// checkpoint_commit) stands in for a zero-knowledge proof that the seat was won by some
    /// gravity account. It verifies when the seal is posted, so seals can't be squatted.
    #[serde(with = "BigArray")]
    pub attestation: SigBytes,
}

pub fn checkpoint_commit(checkpoint: u64, salt: &Hash) -> Hash {
    hash_of("pulsar v0 seal checkpoint", &[&checkpoint.to_le_bytes(), salt])
}

pub fn seal_message(orbit: u64, checkpoint_commit: &Hash, nullifier: &Hash, line: &LineCommit, seats: u32) -> Vec<u8> {
    let mut m = b"pulsar v0 seal attestation".to_vec();
    m.extend_from_slice(&orbit.to_le_bytes());
    m.extend_from_slice(checkpoint_commit);
    m.extend_from_slice(nullifier);
    m.extend_from_slice(&line.c_id);
    m.extend_from_slice(&line.c_a);
    m.extend_from_slice(&seats.to_le_bytes());
    m
}

/// A juror's one-time vote: one point on its hidden line, bound to (checkpoint, block).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JuryVote {
    pub checkpoint: u64,
    /// Opens the seal's checkpoint commitment.
    pub checkpoint_salt: Hash,
    pub block: Hash,
    pub nullifier: Hash,
    pub opening: Opening,
}

pub fn jury_message(checkpoint: u64, block: &Hash) -> Vec<u8> {
    let mut m = b"pulsar v0 jury vote".to_vec();
    m.extend_from_slice(&checkpoint.to_le_bytes());
    m.extend_from_slice(block);
    m
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Evidence {
    /// Two signed consensus votes of the same kind and view for different blocks.
    DoubleVote(Vote, Vote),
    /// Two jury votes from one seat on different blocks: unmasks the juror.
    JurorDoubleVote(JuryVote, JuryVote),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tx {
    Transfer {
        from: AccountId,
        to: AccountId,
        amount: u64,
        nonce: u64,
        #[serde(with = "BigArray")]
        sig: SigBytes,
    },
    /// A winning slice ticket mined by validator `miner`.
    Ticket { miner: ValidatorId, bytes: Vec<u8> },
    /// A winning slice of a routed job's correction layer (Construction T): the job's noise
    /// correction is mined work too.
    CorrTicket { miner: ValidatorId, bytes: Vec<u8> },
    /// The VDF output that fixes an orbit's beacon, posted and signed by a validator. The
    /// signature only rate-limits the costly check (one try per validator and orbit); the
    /// output is valid whoever posts it.
    Beacon {
        orbit: u64,
        output: [u8; 16],
        poster: ValidatorId,
        #[serde(with = "BigArray")]
        sig: SigBytes,
    },
    /// A validator's declaration of the whitelisted models it serves (replaces the last one).
    ServeModels {
        validator: ValidatorId,
        seq: u64,
        models: Vec<u32>,
        #[serde(with = "BigArray")]
        sig: SigBytes,
    },
    /// A paid inference job. The fee is locked; routing picks the server later.
    JobPost {
        poster: AccountId,
        nonce: u64,
        model: u32,
        fee: u64,
        input_root: Hash,
        /// MVP convenience: inputs are public and regenerated from this seed by the server.
        input_seed: u64,
        #[serde(with = "BigArray")]
        sig: SigBytes,
    },
    /// The routed server's Merkle root over the rows of C = A·B, with one job-bound slice
    /// ticket. It locks the server's bond and fixes C before any challenge exists.
    JobCommit {
        job: Hash,
        server: ValidatorId,
        c_root: Hash,
        ticket: Vec<u8>,
        #[serde(with = "BigArray")]
        sig: SigBytes,
    },
    /// The server's Freivalds sketch for the drawn challenge r: z = B·r and y = A·z over
    /// F_p, plus the audit rows of C the challenge picked, with their Merkle paths.
    JobOpen {
        job: Hash,
        server: ValidatorId,
        z: Vec<u64>,
        y: Vec<u64>,
        rows: Vec<RowOpening>,
        #[serde(with = "BigArray")]
        sig: SigBytes,
    },
    /// Fraud proof: one committed row of C with C_i·r ≠ y_i. Anyone holding C can post it.
    JobFraud {
        job: Hash,
        challenger: AccountId,
        row: RowOpening,
        #[serde(with = "BigArray")]
        sig: SigBytes,
    },
    Seal(Seal),
    Evidence(Evidence),
}

pub fn transfer_message(from: AccountId, to: AccountId, amount: u64, nonce: u64) -> Vec<u8> {
    let mut m = b"pulsar v0 transfer".to_vec();
    for v in [from as u64, to as u64, amount, nonce] {
        m.extend_from_slice(&v.to_le_bytes());
    }
    m
}

pub fn job_post_message(poster: AccountId, nonce: u64, model: u32, fee: u64, input_root: &Hash, input_seed: u64) -> Vec<u8> {
    let mut m = b"pulsar v0 job post".to_vec();
    for v in [poster as u64, nonce, model as u64, fee, input_seed] {
        m.extend_from_slice(&v.to_le_bytes());
    }
    m.extend_from_slice(input_root);
    m
}

pub fn job_id(poster: AccountId, nonce: u64, input_root: &Hash) -> Hash {
    hash_of("pulsar v0 job id", &[&poster.to_le_bytes(), &nonce.to_le_bytes(), input_root])
}

/// One row of a job's product, with its path under the server's row root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowOpening {
    pub index: u32,
    pub row: Vec<i32>,
    pub path: Vec<Hash>,
}

pub fn beacon_post_message(orbit: u64, output: &[u8; 16]) -> Vec<u8> {
    let mut m = b"pulsar v1 beacon output".to_vec();
    m.extend_from_slice(&orbit.to_le_bytes());
    m.extend_from_slice(output);
    m
}

pub fn serve_models_message(validator: ValidatorId, seq: u64, models: &[u32]) -> Vec<u8> {
    let mut m = b"pulsar v1 serve models".to_vec();
    m.extend_from_slice(&validator.to_le_bytes());
    m.extend_from_slice(&seq.to_le_bytes());
    models.iter().for_each(|x| m.extend_from_slice(&x.to_le_bytes()));
    m
}

pub fn job_commit_message(job: &Hash, server: ValidatorId, c_root: &Hash) -> Vec<u8> {
    let mut m = b"pulsar v1 job commit".to_vec();
    m.extend_from_slice(job);
    m.extend_from_slice(&server.to_le_bytes());
    m.extend_from_slice(c_root);
    m
}

pub fn job_open_message(job: &Hash, server: ValidatorId, z: &[u64], y: &[u64], rows: &[RowOpening]) -> Vec<u8> {
    let mut m = b"pulsar v1 job open".to_vec();
    m.extend_from_slice(job);
    m.extend_from_slice(&server.to_le_bytes());
    m.extend_from_slice(&hash_of("pulsar v1 job sketch", &[&encode(&(z, y, rows))]));
    m
}

pub fn job_fraud_message(job: &Hash, challenger: AccountId, row: &RowOpening) -> Vec<u8> {
    let mut m = b"pulsar v1 job fraud".to_vec();
    m.extend_from_slice(job);
    m.extend_from_slice(&challenger.to_le_bytes());
    m.extend_from_slice(&hash_of("pulsar v1 fraud row", &[&encode(row)]));
    m
}

/// A committee member's signature handing orbit `orbit` over to committee(orbit+1), also
/// vouching for the root of tickets accepted in the previous orbit (for light-client sampling).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffVote {
    pub orbit: u64,
    pub digest: Hash,
    pub voter: ValidatorId,
    #[serde(with = "BigArray")]
    pub sig: SigBytes,
}

pub fn handoff_digest(orbit: u64, next: &CommitteeDigest, ticket_root: &Hash) -> Hash {
    hash_of("pulsar v0 handoff", &[&orbit.to_le_bytes(), &next.hash(), ticket_root])
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Member {
    pub id: ValidatorId,
    #[serde(with = "BigArray")]
    pub pk: PkBytes,
    pub weight: u64,
}

/// A committee as a light client holds it: constant size, whatever the committee's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitteeDigest {
    /// Merkle root over the members, in committee order.
    pub root: Hash,
    /// Sum of every member's key.
    #[serde(with = "BigArray")]
    pub agg_pk: PkBytes,
    pub total: u64,
    pub size: u32,
}

impl CommitteeDigest {
    pub fn hash(&self) -> Hash {
        hash_of("pulsar v0 committee digest", &[&encode(self)])
    }
}

pub fn member_leaf(m: &Member) -> Hash {
    pulsar_core::merkle::leaf_hash(&encode(m))
}

pub fn committee_tree(members: &[Member]) -> pulsar_core::merkle::MerkleTree {
    pulsar_core::merkle::MerkleTree::from_leaves(members.iter().map(member_leaf).collect())
}

pub fn committee_digest(members: &[Member]) -> CommitteeDigest {
    let pks: Vec<PkBytes> = members.iter().map(|m| m.pk).collect();
    CommitteeDigest {
        root: committee_tree(members).root(),
        agg_pk: pulsar_crypto::bls::aggregate_pks(&pks).unwrap_or([0; 48]),
        total: members.iter().map(|m| m.weight).sum(),
        size: members.len() as u32,
    }
}

/// A member of the signing committee that did not sign, with its Merkle path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Absent {
    pub index: u32,
    pub member: Member,
    pub path: Vec<Hash>,
}

/// What a light client needs to move from committee(orbit) to committee(orbit+1). Signers
/// are everyone not listed as absent, so with full participation it has a fixed size.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffCert {
    pub orbit: u64,
    pub next: CommitteeDigest,
    pub ticket_root: Hash,
    pub absent: Vec<Absent>,
    #[serde(with = "BigArray")]
    pub agg: SigBytes,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Msg {
    Propose { block: Block, #[serde(with = "BigArray")] sig: SigBytes },
    Vote(Vote),
    Cert(Cert),
    Tx(Tx),
    Jury(JuryVote),
    Handoff(HandoffVote),
    /// Ask peers for a block seen in a certificate but never received.
    BlockRequest { hash: Hash, from: ValidatorId },
}

pub fn bitmap_set(bits: &mut [u8], i: usize) {
    bits[i / 8] |= 1 << (i % 8);
}

pub fn bitmap_get(bits: &[u8], i: usize) -> bool {
    bits.get(i / 8).map(|b| b & (1 << (i % 8)) != 0).unwrap_or(false)
}
