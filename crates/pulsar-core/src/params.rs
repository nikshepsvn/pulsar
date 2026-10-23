//! Slice-ticket parameters.
//!
//! A miner multiplies (A+E)·(B+F) for n×n integer matrices. The product is cut into
//! slices: one t×t output block computed over one r-wide chunk of the inner dimension.
//! Each slice is one lottery ticket. Noise E = E_L·E_R and F = F_L·F_R has rank s.

use serde::{Deserialize, Serialize};

/// How the sparse inner noise factors (E_R and F_L) are laid out.
///
/// Every column of E_R (and row of F_L) has exactly one +1 and one −1, so noise entries
/// stay within [−63, 63] and A+E fits in an i8. Where the ±1 land decides the rank of the
/// noise restricted to one chunk, which is what an all-zero-input attacker exploits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NoiseKind {
    /// Each column picks its two rows independently at random (Pearl-like layout, our
    /// reimplementation). Within a chunk only ~s(1−e^(−2r/s)) distinct rows get touched.
    RandomSparse,
    /// Rows come from one random permutation per chunk, the −1 shifted by one around a
    /// cycle. Needs s ≥ r. The difference-of-permutations matrix has rank r−1.
    PermCycle,
    /// Like PermCycle but along a path over r+1 rows, so the chunk noise has full rank r.
    /// Needs s ≥ r+1.
    PermPath,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceParams {
    /// Square matrix size (m = k = n).
    pub n: usize,
    /// Output block edge (slice is t×t).
    pub t: usize,
    /// Inner chunk depth of one slice.
    pub r: usize,
    /// Noise rank (rows of E_R / columns of F_L).
    pub s: usize,
    pub noise: NoiseKind,
}

impl SliceParams {
    /// The design point after M0 (see docs/m0-verdict.md).
    pub const fn default_design() -> Self {
        Self { n: 4096, t: 64, r: 256, s: 257, noise: NoiseKind::PermPath }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n == 0 || self.t == 0 || self.r == 0 || self.s < 2 {
            return Err("all dimensions must be positive and s ≥ 2".into());
        }
        if self.n % self.t != 0 || self.n % self.r != 0 {
            return Err(format!("n={} must be divisible by t={} and r={}", self.n, self.t, self.r));
        }
        if self.s > u16::MAX as usize {
            return Err("s must fit in u16".into());
        }
        match self.noise {
            NoiseKind::PermCycle if self.s < self.r => Err("PermCycle needs s ≥ r".into()),
            NoiseKind::PermPath if self.s < self.r + 1 => Err("PermPath needs s ≥ r+1".into()),
            _ => Ok(()),
        }
    }

    pub fn row_blocks(&self) -> usize {
        self.n / self.t
    }

    pub fn chunks(&self) -> usize {
        self.n / self.r
    }

    pub fn slices_per_gemm(&self) -> usize {
        self.row_blocks() * self.row_blocks() * self.chunks()
    }

    /// Multiply-adds in one slice: the honest cost of one lottery ticket.
    pub fn macs_per_slice(&self) -> u64 {
        (self.t * self.t * self.r) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_design_is_valid() {
        let p = SliceParams::default_design();
        assert!(p.validate().is_ok());
        assert_eq!(p.slices_per_gemm(), 64 * 64 * 16);
        assert_eq!(p.macs_per_slice(), 64 * 64 * 256);
    }

    #[test]
    fn rejects_bad_shapes() {
        let mut p = SliceParams::default_design();
        p.s = 200;
        assert!(p.validate().is_err());
        p = SliceParams { n: 100, ..SliceParams::default_design() };
        assert!(p.validate().is_err());
    }
}
