//! Dark jury: gravity-weighted secret seats, one-point votes, unmasking on double votes.
//!
//! Real: the VRF lottery (BLS), Pedersen line commitments, opening checks and unmasking.
//! STUB: the zero-knowledge proof that a seal hides a winning seat. A trusted attester
//! checks the private witness and signs instead (see `attest`).

use crate::params::{attester, ChainParams, Identity};
use crate::types::*;
use pulsar_crypto::bls::{self, PkBytes, SigBytes};
use pulsar_crypto::line::{id_commitment, message_x, verify_opening, LineSecret};

pub struct SeatSecret {
    pub orbit: u64,
    pub checkpoint: u64,
    pub salt: Hash,
    pub nullifier: Hash,
    pub line: LineSecret,
    pub seats: u32,
}

fn lottery_message(beacon: &Hash, orbit: u64, checkpoint: u64) -> Vec<u8> {
    let mut m = b"pulsar v0 jury lottery".to_vec();
    m.extend_from_slice(beacon);
    m.extend_from_slice(&orbit.to_le_bytes());
    m.extend_from_slice(&checkpoint.to_le_bytes());
    m
}

/// Seats won: a Poisson draw with mean λ·w/W, sampled by inverse CDF from the VRF output.
/// The total over all accounts is then Poisson(λ), the model in the whitepaper's analysis.
pub fn seats_from_vrf(vrf: &[u8; 32], weight: u64, total: u64, lambda: f64) -> u32 {
    let mean = lambda * weight as f64 / total.max(1) as f64;
    let u = u64::from_le_bytes(vrf[..8].try_into().unwrap()) as f64 / u64::MAX as f64;
    let (mut k, mut p) = (0u32, (-mean).exp());
    let mut cdf = p;
    while u > cdf && k < 10_000 {
        k += 1;
        p *= mean / k as f64;
        cdf += p;
    }
    k
}

pub fn nullifier(secret_bytes: &[u8; 32], orbit: u64, checkpoint: u64) -> Hash {
    hash_of("pulsar v0 jury nullifier", &[secret_bytes, &orbit.to_le_bytes(), &checkpoint.to_le_bytes()])
}

fn seat_key(orbit: u64, checkpoint: u64) -> Vec<u8> {
    [orbit.to_le_bytes(), checkpoint.to_le_bytes()].concat()
}

/// What the attester sees (the ZK witness): never published.
pub struct SeatWitness<'a> {
    pub validator_pk: &'a PkBytes,
    pub juror_commit: &'a Hash,
    pub juror_secret: &'a pulsar_crypto::Scalar,
    pub vrf_proof: SigBytes,
    pub beacon: Hash,
    pub weight: u64,
    pub total: u64,
}

/// STUB for a zk-SNARK. Checks the witness exactly as the circuit would (VRF proof under the
/// account key, seat count from the VRF output and committee weight, identity commitment,
/// nullifier and line commitment derived from the same secret) and signs if all hold.
#[allow(clippy::too_many_arguments)]
pub fn attest(w: &SeatWitness, params: &ChainParams, orbit: u64, checkpoint: u64, salt: &Hash, seal_line: &pulsar_crypto::line::LineCommit, seal_nullifier: &Hash, seats: u32) -> Option<SigBytes> {
    let out = bls::verify_vrf(w.validator_pk, &lottery_message(&w.beacon, orbit, checkpoint), &w.vrf_proof)?;
    let ok = seats > 0
        && params.orbit_of(checkpoint * params.checkpoint_views) == orbit
        && seats == seats_from_vrf(&out, w.weight, w.total, params.jury_lambda)
        && id_commitment(w.juror_secret) == *w.juror_commit
        && nullifier(w.juror_secret.as_bytes(), orbit, checkpoint) == *seal_nullifier
        && LineSecret::new(*w.juror_secret, &seat_key(orbit, checkpoint), &blind_seed(w.juror_secret, orbit, checkpoint)).commit() == *seal_line;
    ok.then(|| attester().sign(&seal_message(orbit, &checkpoint_commit(checkpoint, salt), seal_nullifier, seal_line, seats)))
}

/// Check a posted seal's attestation (no checkpoint needed: it is committed, not revealed).
pub fn seal_attested(seal: &Seal) -> bool {
    bls::verify(&attester().pk, &seal_message(seal.orbit, &seal.checkpoint_commit, &seal.nullifier, &seal.line, seal.seats), &seal.attestation)
}

fn blind_seed(secret: &pulsar_crypto::Scalar, orbit: u64, checkpoint: u64) -> Vec<u8> {
    hash_of("pulsar v0 jury blind seed", &[secret.as_bytes(), &orbit.to_le_bytes(), &checkpoint.to_le_bytes()]).to_vec()
}

/// Run the lottery for one checkpoint and, if seats are won, build the seal and secret.
pub fn draw_seat(ident: &Identity, params: &ChainParams, beacon: &Hash, orbit: u64, checkpoint: u64, weight: u64, total: u64) -> Option<(Seal, SeatSecret)> {
    let (out, proof) = ident.key.vrf(&lottery_message(beacon, orbit, checkpoint));
    let seats = seats_from_vrf(&out, weight, total, params.jury_lambda);
    if seats == 0 {
        return None;
    }
    let secret = ident.juror_secret;
    let line = LineSecret::new(secret, &seat_key(orbit, checkpoint), &blind_seed(&secret, orbit, checkpoint));
    let commit = line.commit();
    let null = nullifier(secret.as_bytes(), orbit, checkpoint);
    let salt = hash_of("pulsar v0 seal salt", &[&blind_seed(&secret, orbit, checkpoint)]);
    let witness = SeatWitness { validator_pk: &ident.key.pk, juror_commit: &ident.juror_commit, juror_secret: &secret, vrf_proof: proof, beacon: *beacon, weight, total };
    let attestation = attest(&witness, params, orbit, checkpoint, &salt, &commit, &null, seats)?;
    Some((
        Seal { orbit, nullifier: null, line: commit, seats, checkpoint_commit: checkpoint_commit(checkpoint, &salt), attestation },
        SeatSecret { orbit, checkpoint, salt, nullifier: null, line, seats },
    ))
}

pub fn vote(seat: &SeatSecret, block: &Hash) -> JuryVote {
    let x = message_x(&jury_message(seat.checkpoint, block));
    JuryVote { checkpoint: seat.checkpoint, checkpoint_salt: seat.salt, block: *block, nullifier: seat.nullifier, opening: seat.line.open(&x) }
}

/// Seats this vote carries, if its line opening checks out against `seal`. The seal must
/// come from the ledger, which checked its attestation once when it was posted.
pub fn verify_vote(v: &JuryVote, seal: &Seal, params: &ChainParams) -> Option<u32> {
    let in_orbit = v.checkpoint.checked_mul(params.checkpoint_views).map(|cv| params.orbit_of(cv) == seal.orbit).unwrap_or(false);
    if !in_orbit || checkpoint_commit(v.checkpoint, &v.checkpoint_salt) != seal.checkpoint_commit {
        return None;
    }
    let x = message_x(&jury_message(v.checkpoint, &v.block));
    verify_opening(&seal.line, &x, &v.opening).then_some(seal.seats)
}

pub fn quorum(params: &ChainParams) -> u32 {
    (params.jury_lambda * params.jury_quorum_frac).ceil() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::identity;

    #[test]
    fn seat_votes_verify_and_cannot_be_forged_for_other_checkpoints() {
        let params = ChainParams { jury_lambda: 50.0, ..ChainParams::devnet() };
        let ident = identity(3);
        let beacon = [7u8; 32];
        let orbit = 2;
        let cp = orbit * params.checkpoints_per_orbit() + 1;
        let (seal, secret) = (0..20)
            .find_map(|i| draw_seat(&ident, &params, &beacon, orbit, cp + i % 3, 100, 100))
            .expect("with λ = 50 and all the weight, a seat is certain");
        let v = vote(&secret, &[1u8; 32]);
        assert_eq!(verify_vote(&v, &seal, &params), Some(seal.seats));
        assert!(seal_attested(&seal));
        let mut moved = v.clone();
        moved.checkpoint += 1;
        assert_eq!(verify_vote(&moved, &seal, &params), None);
        let mut squat = seal.clone();
        squat.line.c_a = [3u8; 32];
        assert!(!seal_attested(&squat), "a copied nullifier with a different line is not attested");
        let mut swapped = v.clone();
        swapped.block = [2u8; 32];
        assert_eq!(verify_vote(&swapped, &seal, &params), None, "opening is bound to the block");
    }

    #[test]
    fn attester_refuses_a_seat_the_vrf_did_not_award() {
        let params = ChainParams::devnet();
        let ident = identity(1);
        let (out, proof) = ident.key.vrf(&lottery_message(&[9u8; 32], 1, 10));
        let won = seats_from_vrf(&out, 1, 1_000_000, params.jury_lambda);
        assert_eq!(won, 0, "a tiny weight almost never wins");
        let secret = ident.juror_secret;
        let line = LineSecret::new(secret, &seat_key(1, 10), &blind_seed(&secret, 1, 10)).commit();
        let null = nullifier(secret.as_bytes(), 1, 10);
        let w = SeatWitness { validator_pk: &ident.key.pk, juror_commit: &ident.juror_commit, juror_secret: &secret, vrf_proof: proof, beacon: [9u8; 32], weight: 1, total: 1_000_000 };
        assert!(attest(&w, &params, 1, 10, &[0u8; 32], &line, &null, 3).is_none());
    }

    #[test]
    fn poisson_seats_have_the_right_mean() {
        let total: u64 = (0..4000u32)
            .map(|i| seats_from_vrf(&hash_of("t", &[&i.to_le_bytes()]), 1, 4, 24.0) as u64)
            .sum();
        let mean = total as f64 / 4000.0;
        assert!((mean - 6.0).abs() < 0.3, "mean {mean}");
    }
}
