//! Hidden lines for the dark jury: a juror reveals one point per vote; two points expose it.
//!
//! A seat holds a secret line y = id + a·x over the Ristretto scalar field, where `id` is the
//! juror account's secret identity and a = H(id ‖ checkpoint). The seal publishes Pedersen
//! commitments C_id = id·G + ρ·H and C_a = a·G + σ·H. A vote on message m reveals the point
//! x = H(m), y = id + a·x and the blinding τ = ρ + σ·x; anyone checks
//!     C_id + x·C_a == y·G + τ·H.
//! One point leaves `id` hidden (one equation, two unknowns). A second vote on a different
//! message gives a second point, so anyone can solve for `id`: the rate-limiting-nullifier
//! (RLN) trick, here making anonymous consensus votes accountable.

use curve25519_dalek::constants::RISTRETTO_BASEPOINT_POINT as G;
use curve25519_dalek::ristretto::{CompressedRistretto, RistrettoPoint};
use curve25519_dalek::scalar::Scalar;
use serde::{Deserialize, Serialize};

pub type ScalarBytes = [u8; 32];
pub type PointBytes = [u8; 32];

fn wide(domain: &str, parts: &[&[u8]]) -> [u8; 64] {
    let mut h = blake3::Hasher::new_derive_key(domain);
    parts.iter().for_each(|p| {
        h.update(p);
    });
    let mut out = [0u8; 64];
    h.finalize_xof().fill(&mut out);
    out
}

pub fn hash_to_scalar(domain: &str, parts: &[&[u8]]) -> Scalar {
    Scalar::from_bytes_mod_order_wide(&wide(domain, parts))
}

/// Second Pedersen generator with no known discrete log relative to G.
fn h_gen() -> RistrettoPoint {
    RistrettoPoint::from_uniform_bytes(&wide("pulsar v0 pedersen generator H", &[]))
}

fn point(bytes: &PointBytes) -> Option<RistrettoPoint> {
    CompressedRistretto(*bytes).decompress()
}

fn scalar(bytes: &ScalarBytes) -> Option<Scalar> {
    Option::from(Scalar::from_canonical_bytes(*bytes))
}

/// Public commitment to a juror's identity, stored in the account registry.
pub fn id_commitment(id: &Scalar) -> [u8; 32] {
    *blake3::Hasher::new_derive_key("pulsar v0 juror id commitment").update(id.as_bytes()).finalize().as_bytes()
}

/// Message point x for a vote.
pub fn message_x(msg: &[u8]) -> Scalar {
    hash_to_scalar("pulsar v0 jury message", &[msg])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineCommit {
    pub c_id: PointBytes,
    pub c_a: PointBytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Opening {
    pub y: ScalarBytes,
    pub tau: ScalarBytes,
}

pub struct LineSecret {
    id: Scalar,
    a: Scalar,
    rho: Scalar,
    sigma: Scalar,
}

impl LineSecret {
    /// `seat_key` binds the slope to one seat (checkpoint); `blind_seed` is private randomness.
    pub fn new(id: Scalar, seat_key: &[u8], blind_seed: &[u8]) -> Self {
        let a = hash_to_scalar("pulsar v0 jury slope", &[id.as_bytes(), seat_key]);
        let rho = hash_to_scalar("pulsar v0 jury blind rho", &[blind_seed, seat_key]);
        let sigma = hash_to_scalar("pulsar v0 jury blind sigma", &[blind_seed, seat_key]);
        Self { id, a, rho, sigma }
    }

    pub fn commit(&self) -> LineCommit {
        let h = h_gen();
        LineCommit {
            c_id: (self.id * G + self.rho * h).compress().to_bytes(),
            c_a: (self.a * G + self.sigma * h).compress().to_bytes(),
        }
    }

    pub fn open(&self, x: &Scalar) -> Opening {
        Opening { y: (self.id + self.a * x).to_bytes(), tau: (self.rho + self.sigma * x).to_bytes() }
    }
}

pub fn verify_opening(commit: &LineCommit, x: &Scalar, o: &Opening) -> bool {
    let (Some(c_id), Some(c_a), Some(y), Some(tau)) = (point(&commit.c_id), point(&commit.c_a), scalar(&o.y), scalar(&o.tau)) else {
        return false;
    };
    c_id + x * c_a == y * G + tau * h_gen()
}

/// Recover the identity secret from two openings of the same line at different points.
pub fn unmask(x1: &Scalar, o1: &Opening, x2: &Scalar, o2: &Opening) -> Option<Scalar> {
    if x1 == x2 {
        return None;
    }
    let (y1, y2) = (scalar(&o1.y)?, scalar(&o2.y)?);
    let slope = (y2 - y1) * (x2 - x1).invert();
    Some(y1 - slope * x1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_point_verifies_two_points_unmask() {
        let id = hash_to_scalar("test id", &[b"validator 4"]);
        let line = LineSecret::new(id, b"checkpoint 77", b"private blind");
        let c = line.commit();
        let (x1, x2) = (message_x(b"block A"), message_x(b"block B"));
        let (o1, o2) = (line.open(&x1), line.open(&x2));
        assert!(verify_opening(&c, &x1, &o1));
        assert!(verify_opening(&c, &x2, &o2));
        assert!(!verify_opening(&c, &x2, &o1), "an opening is bound to its message");
        let recovered = unmask(&x1, &o1, &x2, &o2).unwrap();
        assert_eq!(id_commitment(&recovered), id_commitment(&id));
        assert!(unmask(&x1, &o1, &x1, &o1).is_none());
    }

    #[test]
    fn forged_opening_fails() {
        let line = LineSecret::new(hash_to_scalar("id", &[b"v1"]), b"c1", b"b1");
        let c = line.commit();
        let x = message_x(b"m");
        let mut o = line.open(&x);
        o.y = (scalar(&o.y).unwrap() + Scalar::ONE).to_bytes();
        assert!(!verify_opening(&c, &x, &o));
    }
}
