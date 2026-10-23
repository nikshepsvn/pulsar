//! One slice: P = A'_{iℓ} · B'_{ℓj}, a t×t product over one r-wide chunk, then a
//! nonlinear fold and a ticket hash.
//!
//! The fold sums a scrambled copy of every entry. It must be nonlinear in each entry:
//! a linear sketch like Σ P or P·w factors as (1ᵀA')(B'1) and skips the multiply (M0
//! attack A). The scramble is murmur3's fmix32, a research-grade choice, not a vetted
//! primitive; the security argument only needs it to have no algebraic shortcut.

use crate::hash::Hash32;

pub const FOLD_KEY_A: u32 = 0x9E37_79B9;
pub const FOLD_KEY_B: u32 = 0x85EB_CA77;

#[inline]
pub fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// Two-lane multiset fold of the slice entries.
pub fn fold(entries: &[i32]) -> (u32, u32) {
    entries.iter().fold((0u32, 0u32), |(fa, fb), &v| {
        let x = v as u32;
        (fa.wrapping_add(fmix32(x ^ FOLD_KEY_A)), fb.wrapping_add(fmix32(x ^ FOLD_KEY_B)))
    })
}

/// t×t i32 product of a t×r and an r×t i8 block. B is transposed first so the inner loop
/// is a contiguous i8 dot product the compiler vectorizes.
pub fn slice_product(a_prime: &[i8], b_prime: &[i8], t: usize, r: usize) -> Vec<i32> {
    let bt: Vec<i8> = (0..t).flat_map(|y| (0..r).map(move |c| b_prime[c * t + y])).collect();
    let mut out = vec![0i32; t * t];
    for x in 0..t {
        let arow = &a_prime[x * r..(x + 1) * r];
        for y in 0..t {
            out[x * t + y] = dot_i8(arow, &bt[y * r..(y + 1) * r]);
        }
    }
    out
}

#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    // Exact in i32: |sum| ≤ r·127², far below 2³¹. A plain iterator lets LLVM vectorize it.
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// The ticket hash input: seed ‖ i ‖ j ‖ ℓ ‖ fold_a ‖ fold_b, 52 bytes, one BLAKE3 block.
pub fn ticket_message(seed: &Hash32, i: u32, j: u32, l: u32, fold: (u32, u32)) -> [u8; 52] {
    let mut m = [0u8; 52];
    m[..32].copy_from_slice(seed);
    m[32..36].copy_from_slice(&i.to_le_bytes());
    m[36..40].copy_from_slice(&j.to_le_bytes());
    m[40..44].copy_from_slice(&l.to_le_bytes());
    m[44..48].copy_from_slice(&fold.0.to_le_bytes());
    m[48..52].copy_from_slice(&fold.1.to_le_bytes());
    m
}

/// Plain (unkeyed) BLAKE3 so the GPU can compute the identical value with one compression.
pub fn ticket_hash(seed: &Hash32, i: u32, j: u32, l: u32, fold: (u32, u32)) -> Hash32 {
    *blake3::hash(&ticket_message(seed, i, j, l, fold)).as_bytes()
}

/// Lottery score: the first 8 bytes of the ticket hash. A ticket wins when score < target.
pub fn score(hash: &Hash32) -> u64 {
    u64::from_le_bytes(hash[..8].try_into().unwrap())
}

/// Target such that each slice wins with probability ≈ 1/expected_slices_per_win.
pub fn target_for_rate(expected_slices_per_win: f64) -> u64 {
    (u64::MAX as f64 / expected_slices_per_win.max(1.0)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_matches_naive() {
        let (t, r) = (4, 6);
        let a: Vec<i8> = (0..t * r).map(|i| (i as i8) - 10).collect();
        let b: Vec<i8> = (0..r * t).map(|i| 5 - (i as i8)).collect();
        let p = slice_product(&a, &b, t, r);
        for x in 0..t {
            for y in 0..t {
                let want: i32 = (0..r).map(|c| a[x * r + c] as i32 * b[c * t + y] as i32).sum();
                assert_eq!(p[x * t + y], want);
            }
        }
    }

    #[test]
    fn fold_is_order_independent_and_sensitive() {
        let v = vec![1, -5, 1_000_000, 42];
        let mut w = v.clone();
        w.reverse();
        assert_eq!(fold(&v), fold(&w));
        let mut u = v.clone();
        u[2] += 1;
        assert_ne!(fold(&v), fold(&u));
    }

    #[test]
    fn ticket_message_is_one_blake3_block() {
        assert_eq!(ticket_message(&[0; 32], 1, 2, 3, (4, 5)).len(), 52);
    }
}
