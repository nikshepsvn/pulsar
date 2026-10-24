//! Slice tickets: what a miner publishes and what anyone can check in about a millisecond.
//!
//! A ticket opens the two raw input blocks it used (A: t×r, B: r×t) against the miner's
//! Merkle commitments. The verifier regenerates only the noise those blocks need, redoes
//! one t×t×r product, folds it and checks the hash against the target.

use crate::hash::{hash_parts, Hash32};
use crate::matrix::{a_block, a_leaf_index, as_bytes, b_block, b_leaf_index, commit_a, commit_b};
use crate::merkle::{leaf_hash, verify_path_exact, MerkleTree};
use crate::noise::{a_prime_block, apply_noise_a, apply_noise_b, b_prime_block, full_noise, NoiseFactors};
use crate::params::SliceParams;
use crate::slice::{fold, score, slice_product, ticket_hash};
use serde::{Deserialize, Serialize};

/// Seed binding the noise to the epoch beacon, the miner and its committed inputs.
/// Tying it to the epoch (not the block) is what keeps new blocks from resetting work.
pub fn derive_seed(beacon: &Hash32, miner: &Hash32, root_a: &Hash32, root_b: &Hash32) -> Hash32 {
    hash_parts("pulsar v0 slice seed", &[beacon, miner, root_a, root_b])
}

/// Inputs of fallback mining, in [−64, 63]: no miner chooses them, so no miner knows its
/// product before computing it, and none can derive a layer from a known product.
pub fn fallback_inputs(beacon: &Hash32, miner: &Hash32, nonce: u64, n: usize) -> (Vec<i8>, Vec<i8>) {
    let key = hash_parts("pulsar v1 fallback inputs", &[beacon, miner, &nonce.to_le_bytes()]);
    let expand = |label: &[u8]| -> Vec<i8> {
        (0..n)
            .flat_map(|row| {
                let mut bytes = vec![0u8; n];
                crate::hash::xof(&key, label, row as u64, &mut bytes);
                bytes.into_iter().map(|b| (b & 127) as i8 - 64)
            })
            .collect()
    };
    (expand(b"A"), expand(b"B"))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ticket {
    pub beacon: Hash32,
    pub miner: Hash32,
    pub root_a: Hash32,
    pub root_b: Hash32,
    pub i: u32,
    pub j: u32,
    pub l: u32,
    /// Fallback mining: the nonce whose beacon-derived inputs the roots commit to (0 for a
    /// job's inputs). Lets the ledger check that the miner did not choose its inputs.
    pub nonce: u64,
    /// The slice's fold, as the miner computed it. The ticket hash is checked on this claim
    /// first, and verification then requires the product to fold to exactly it: a miner who
    /// skipped the multiply would have to guess 64 bits, instead of letting validators run the
    /// lottery on unworked candidates.
    pub fold: (u32, u32),
    pub a_block: Vec<i8>,
    pub b_block: Vec<i8>,
    pub a_path: Vec<Hash32>,
    pub b_path: Vec<Hash32>,
}

/// Raw inputs are 7-bit signed. Keeping them in range is what lets A+E and B+F fit an i8,
/// so out-of-range entries are rejected rather than wrapped.
pub const INPUT_MIN: i8 = -64;
pub const INPUT_MAX: i8 = 63;

pub fn inputs_in_range(block: &[i8]) -> bool {
    block.iter().all(|v| (INPUT_MIN..=INPUT_MAX).contains(v))
}

#[derive(Debug, PartialEq, Eq)]
pub enum VerifyError {
    BadShape,
    InputOutOfRange,
    IndexOutOfRange,
    BadOpeningA,
    BadOpeningB,
    AboveTarget(u64),
    WrongFold,
}

impl Ticket {
    pub fn seed(&self) -> Hash32 {
        derive_seed(&self.beacon, &self.miner, &self.root_a, &self.root_b)
    }

    /// Identifier used to reject duplicate tickets.
    pub fn id(&self) -> Hash32 {
        hash_parts(
            "pulsar v0 ticket id",
            &[&self.seed(), &self.i.to_le_bytes(), &self.j.to_le_bytes(), &self.l.to_le_bytes()],
        )
    }

    /// Wire encoding: four hashes, three indices, the two fold lanes, the nonce, two blocks, two
    /// paths with length bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        for h in [&self.beacon, &self.miner, &self.root_a, &self.root_b] {
            out.extend_from_slice(h);
        }
        for v in [self.i, self.j, self.l, self.fold.0, self.fold.1] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.nonce.to_le_bytes());
        out.extend_from_slice(as_bytes(&self.a_block));
        out.extend_from_slice(as_bytes(&self.b_block));
        for path in [&self.a_path, &self.b_path] {
            out.push(path.len() as u8);
            path.iter().for_each(|h| out.extend_from_slice(h));
        }
        out
    }

    pub fn encoded_len(&self) -> usize {
        4 * 32 + 28 + self.a_block.len() + self.b_block.len() + 2 + 32 * (self.a_path.len() + self.b_path.len())
    }

    pub fn from_bytes(bytes: &[u8], p: &SliceParams) -> Option<Self> {
        let mut cur = bytes;
        let mut take = |n: usize| -> Option<&[u8]> {
            if cur.len() < n {
                return None;
            }
            let (head, tail) = cur.split_at(n);
            cur = tail;
            Some(head)
        };
        let h = |b: &[u8]| -> Hash32 { b.try_into().unwrap() };
        let beacon = h(take(32)?);
        let miner = h(take(32)?);
        let root_a = h(take(32)?);
        let root_b = h(take(32)?);
        let u = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let (i, j, l) = (u(take(4)?), u(take(4)?), u(take(4)?));
        let fold = (u(take(4)?), u(take(4)?));
        let nonce = u64::from_le_bytes(take(8)?.try_into().unwrap());
        let to_i8 = |b: &[u8]| b.iter().map(|&x| x as i8).collect::<Vec<i8>>();
        let a_block = to_i8(take(p.t * p.r)?);
        let b_block = to_i8(take(p.r * p.t)?);
        let mut paths = Vec::new();
        for _ in 0..2 {
            let len = take(1)?[0] as usize;
            paths.push((0..len).map(|_| take(32).map(h)).collect::<Option<Vec<Hash32>>>()?);
        }
        let b_path = paths.pop()?;
        let a_path = paths.pop()?;
        if !cur.is_empty() {
            return None; // trailing bytes: reject so one ticket has one encoding
        }
        Some(Self { beacon, miner, root_a, root_b, i, j, l, nonce, fold, a_block, b_block, a_path, b_path })
    }
}

/// Full check of one ticket. Returns its lottery score.
pub fn verify(t: &Ticket, p: &SliceParams, target: u64) -> Result<u64, VerifyError> {
    if t.a_block.len() != p.t * p.r || t.b_block.len() != p.r * p.t {
        return Err(VerifyError::BadShape);
    }
    if !inputs_in_range(&t.a_block) || !inputs_in_range(&t.b_block) {
        return Err(VerifyError::InputOutOfRange);
    }
    let (i, j, l) = (t.i as usize, t.j as usize, t.l as usize);
    if i >= p.row_blocks() || j >= p.row_blocks() || l >= p.chunks() {
        return Err(VerifyError::IndexOutOfRange);
    }
    // The lottery is decided by the claimed fold, before any work: a losing claim costs a
    // verifier one hash.
    let seed = t.seed();
    let s = score(&ticket_hash(&seed, t.i, t.j, t.l, t.fold));
    if s >= target {
        return Err(VerifyError::AboveTarget(s));
    }
    let leaves = p.row_blocks() * p.chunks();
    if !verify_path_exact(&t.root_a, &leaf_hash(as_bytes(&t.a_block)), a_leaf_index(p, i, l), &t.a_path, leaves) {
        return Err(VerifyError::BadOpeningA);
    }
    if !verify_path_exact(&t.root_b, &leaf_hash(as_bytes(&t.b_block)), b_leaf_index(p, l, j), &t.b_path, leaves) {
        return Err(VerifyError::BadOpeningB);
    }
    let ap = a_prime_block(&t.a_block, &seed, p, i, l);
    let bp = b_prime_block(&t.b_block, &seed, p, l, j);
    if fold(&slice_product(&ap, &bp, p.t, p.r)) != t.fold {
        return Err(VerifyError::WrongFold);
    }
    Ok(s)
}

/// Everything a miner holds for one multiply job.
pub struct MinerJob {
    pub params: SliceParams,
    pub beacon: Hash32,
    pub miner: Hash32,
    pub a: Vec<i8>,
    pub b: Vec<i8>,
    pub tree_a: MerkleTree,
    pub tree_b: MerkleTree,
    pub seed: Hash32,
    pub noise: NoiseFactors,
    /// Nonce of beacon-derived fallback inputs (0 when the inputs are a job's).
    pub nonce: u64,
}

impl MinerJob {
    pub fn new(params: SliceParams, beacon: Hash32, miner: Hash32, a: Vec<i8>, b: Vec<i8>) -> Self {
        assert!(inputs_in_range(&a) && inputs_in_range(&b), "miner inputs must lie in [-64, 63]");
        let tree_a = commit_a(&a, &params);
        let tree_b = commit_b(&b, &params);
        let seed = derive_seed(&beacon, &miner, &tree_a.root(), &tree_b.root());
        let noise = full_noise(&seed, &params);
        Self { params, beacon, miner, a, b, tree_a, tree_b, seed, noise, nonce: 0 }
    }

    /// A fallback mining job: inputs expanded from the beacon, the miner and a nonce, so the
    /// miner neither chooses them nor knows their product (research/useful-gap.md §5).
    pub fn fallback(params: SliceParams, beacon: Hash32, miner: Hash32, nonce: u64) -> Self {
        let (a, b) = fallback_inputs(&beacon, &miner, nonce, params.n);
        Self { nonce, ..Self::new(params, beacon, miner, a, b) }
    }

    pub fn noisy_inputs(&self) -> (Vec<i8>, Vec<i8>) {
        (apply_noise_a(&self.a, &self.noise, &self.params), apply_noise_b(&self.b, &self.noise, &self.params))
    }

    pub fn ticket(&self, i: u32, j: u32, l: u32) -> Ticket {
        let p = &self.params;
        let (iu, ju, lu) = (i as usize, j as usize, l as usize);
        let (a_blk, b_blk) = (a_block(&self.a, p, iu, lu), b_block(&self.b, p, lu, ju));
        let ap = a_prime_block(&a_blk, &self.seed, p, iu, lu);
        let bp = b_prime_block(&b_blk, &self.seed, p, lu, ju);
        Ticket {
            beacon: self.beacon,
            miner: self.miner,
            root_a: self.tree_a.root(),
            root_b: self.tree_b.root(),
            i,
            j,
            l,
            nonce: self.nonce,
            fold: fold(&slice_product(&ap, &bp, p.t, p.r)),
            a_block: a_blk,
            b_block: b_blk,
            a_path: self.tree_a.path(a_leaf_index(p, iu, lu)),
            b_path: self.tree_b.path(b_leaf_index(p, lu, ju)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::sample_matrix;
    use crate::params::NoiseKind;

    fn small_job() -> MinerJob {
        let p = SliceParams { n: 512, t: 64, r: 128, s: 129, noise: NoiseKind::PermPath };
        MinerJob::new(p, [1; 32], [2; 32], sample_matrix(512, 1), sample_matrix(512, 2))
    }

    #[test]
    fn honest_ticket_verifies_and_roundtrips() {
        let job = small_job();
        let t = job.ticket(3, 5, 2);
        let s = verify(&t, &job.params, u64::MAX).expect("valid ticket");
        let bytes = t.to_bytes();
        assert_eq!(bytes.len(), t.encoded_len());
        let back = Ticket::from_bytes(&bytes, &job.params).unwrap();
        assert_eq!(back, t);
        assert_eq!(verify(&back, &job.params, u64::MAX), Ok(s));
    }

    #[test]
    fn a_ticket_must_carry_the_fold_of_its_product() {
        // A miner that skips the multiply has to claim a fold. Grinding one whose hash wins
        // costs a few hashes, but the product won't fold to it.
        let job = small_job();
        let honest = job.ticket(2, 3, 1);
        let target = u64::MAX / 16;
        let claim = |wins: bool| (0u32..).map(|k| (k, 7)).find(|f| (score(&ticket_hash(&honest.seed(), 2, 3, 1, *f)) < target) == wins).unwrap();
        let forged = Ticket { fold: claim(true), ..honest.clone() };
        assert_ne!(forged.fold, honest.fold);
        assert_eq!(verify(&forged, &job.params, target), Err(VerifyError::WrongFold));
        // A losing claim is turned away by one hash, before any multiplying.
        let losing = Ticket { fold: claim(false), ..honest };
        assert!(matches!(verify(&losing, &job.params, target), Err(VerifyError::AboveTarget(_))));
    }

    #[test]
    fn tampering_is_caught() {
        let job = small_job();
        let mut t = job.ticket(1, 1, 1);
        t.a_block[0] = t.a_block[0].wrapping_add(1);
        assert_eq!(verify(&t, &job.params, u64::MAX), Err(VerifyError::BadOpeningA));
        let mut t = job.ticket(1, 1, 1);
        t.l = 2;
        assert!(matches!(verify(&t, &job.params, u64::MAX), Err(VerifyError::BadOpeningA | VerifyError::BadOpeningB)));
        let mut t = job.ticket(1, 1, 1);
        t.beacon[0] ^= 1;
        let honest = verify(&job.ticket(1, 1, 1), &job.params, u64::MAX).unwrap();
        assert_ne!(verify(&t, &job.params, u64::MAX).ok(), Some(honest));
    }

    #[test]
    fn rejects_out_of_range_inputs_bad_paths_and_trailing_bytes() {
        let job = small_job();
        let mut t = job.ticket(1, 2, 1);
        t.a_block[5] = -100;
        assert_eq!(verify(&t, &job.params, u64::MAX), Err(VerifyError::InputOutOfRange));
        let mut t = job.ticket(1, 2, 1);
        t.b_path.pop();
        assert_eq!(verify(&t, &job.params, u64::MAX), Err(VerifyError::BadOpeningB));
        let t = job.ticket(1, 2, 1);
        let mut bytes = t.to_bytes();
        bytes.push(0);
        assert!(Ticket::from_bytes(&bytes, &job.params).is_none());
    }

    #[test]
    fn verifier_score_matches_full_product_score() {
        let job = small_job();
        let p = job.params;
        let (ap, bp) = job.noisy_inputs();
        let (i, j, l) = (4usize, 6usize, 3usize);
        let ab = a_block(&ap, &p, i, l);
        let bb = b_block(&bp, &p, l, j);
        let direct = score(&ticket_hash(&job.seed, i as u32, j as u32, l as u32, fold(&slice_product(&ab, &bb, p.t, p.r))));
        let via_ticket = verify(&job.ticket(i as u32, j as u32, l as u32), &p, u64::MAX).unwrap();
        assert_eq!(direct, via_ticket);
    }
}
