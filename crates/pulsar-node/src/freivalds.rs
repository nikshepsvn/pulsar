//! Row-claim Freivalds checks for routed matrix jobs (research/verified-jobs.md).
//!
//! The server commits to the rows of C = A·B before a challenge vector r exists. Once r is
//! drawn from later block VRFs it posts the sketch z = B·r and y = A·z over F_p. If C ≠ A·B,
//! then C·r ≠ y except with probability about 1/p, and every failing equation C_i·r ≠ y_i
//! touches one committed row, so one row and its Merkle path prove fraud: no bisection game.

use crate::types::{hash_of, Hash};
use pulsar_core::hash::xof;
use pulsar_core::merkle::{leaf_hash, MerkleTree};

/// The Mersenne prime 2^61 − 1. Entries of C are i32, so a nonzero difference stays nonzero.
pub const P: u64 = (1 << 61) - 1;

fn reduce(x: i128) -> u64 {
    x.rem_euclid(P as i128) as u64
}

/// The challenge vector: n field elements expanded from the challenge seed.
pub fn challenge_vector(seed: &Hash, n: usize) -> Vec<u64> {
    (0..n as u64)
        .map(|k| {
            let mut out = [0u8; 8];
            xof(seed, b"pulsar v1 freivalds r", k, &mut out);
            u64::from_le_bytes(out) & P
        })
        .map(|x| if x == P { 0 } else { x })
        .collect()
}

/// The useful product C = A·B of two row-major n×n int8 matrices, exact in i32.
pub fn product(a: &[i8], b: &[i8], n: usize) -> Vec<i32> {
    let mut c = vec![0i32; n * n];
    for i in 0..n {
        let row = &mut c[i * n..(i + 1) * n];
        for (k, &x) in a[i * n..(i + 1) * n].iter().enumerate() {
            let x = x as i32;
            row.iter_mut().zip(&b[k * n..(k + 1) * n]).for_each(|(acc, &y)| *acc += x * y as i32);
        }
    }
    c
}

/// Leaf of one row of C: its n entries as little-endian i32.
pub fn row_leaf(row: &[i32]) -> Hash {
    let bytes: Vec<u8> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
    leaf_hash(&bytes)
}

pub fn commit_rows(c: &[i32], n: usize) -> MerkleTree {
    MerkleTree::from_leaves(c.chunks(n).map(row_leaf).collect())
}

/// m·v over F_p for an int8 matrix m (the sketches z = B·r and y = A·z).
pub fn mat_vec(m: &[i8], v: &[u64], n: usize) -> Vec<u64> {
    m.chunks(n).map(|row| reduce(row.iter().zip(v).map(|(&x, &y)| x as i128 * y as i128).sum())).collect()
}

/// One row of C against r over F_p: the claimed y_i must equal this.
pub fn row_dot(row: &[i32], r: &[u64]) -> u64 {
    reduce(row.iter().zip(r).map(|(&x, &y)| x as i128 * y as i128).sum())
}

/// Rows the server must open with its sketch, drawn from the challenge seed: an audit the
/// chain runs itself. One bad row among n is caught with probability about q/n; full
/// detection needs someone holding C (the user) to post a fraud proof.
pub fn audit_rows(seed: &Hash, n: usize, q: usize) -> Vec<usize> {
    (0..q as u64)
        .map(|k| {
            let h = hash_of("pulsar v1 job audit row", &[seed, &k.to_le_bytes()]);
            (u64::from_le_bytes(h[..8].try_into().unwrap()) % n as u64) as usize
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_core::matrix::sample_matrix;

    #[test]
    fn a_wrong_entry_breaks_its_row_and_only_its_row() {
        let n = 32;
        let (a, b) = (sample_matrix(n, 1), sample_matrix(n, 2));
        let mut c = product(&a, &b, n);
        let r = challenge_vector(&[7; 32], n);
        let y = mat_vec(&a, &mat_vec(&b, &r, n), n);
        assert!((0..n).all(|i| row_dot(&c[i * n..(i + 1) * n], &r) == y[i]), "the honest product passes");
        c[5 * n + 9] += 1;
        let failing: Vec<usize> = (0..n).filter(|&i| row_dot(&c[i * n..(i + 1) * n], &r) != y[i]).collect();
        assert_eq!(failing, vec![5]);
    }
}
