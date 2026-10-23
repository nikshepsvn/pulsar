//! Row-major i8 matrices, block extraction and block commitments.
//!
//! A is committed in t×r blocks (row block i, chunk ℓ) and B in r×t blocks (chunk ℓ,
//! column block j), exactly the pieces one slice ticket needs to open.

use crate::hash::Hash32;
use crate::merkle::{leaf_hash, MerkleTree};
use crate::params::SliceParams;
use rayon::prelude::*;

/// t×r block of A at row block `bi`, chunk `l`.
pub fn a_block(a: &[i8], p: &SliceParams, bi: usize, l: usize) -> Vec<i8> {
    (0..p.t)
        .flat_map(|x| {
            let start = (bi * p.t + x) * p.n + l * p.r;
            a[start..start + p.r].iter().copied()
        })
        .collect()
}

/// r×t block of B at chunk `l`, column block `bj`.
pub fn b_block(b: &[i8], p: &SliceParams, l: usize, bj: usize) -> Vec<i8> {
    (0..p.r)
        .flat_map(|c| {
            let start = (l * p.r + c) * p.n + bj * p.t;
            b[start..start + p.t].iter().copied()
        })
        .collect()
}

pub fn a_leaf_index(p: &SliceParams, bi: usize, l: usize) -> usize {
    bi * p.chunks() + l
}

pub fn b_leaf_index(p: &SliceParams, l: usize, bj: usize) -> usize {
    l * p.row_blocks() + bj
}

pub fn as_bytes(v: &[i8]) -> &[u8] {
    // i8 and u8 share size and alignment; this is a plain reinterpretation.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) }
}

pub fn commit_a(a: &[i8], p: &SliceParams) -> MerkleTree {
    let leaves: Vec<Hash32> = (0..p.row_blocks() * p.chunks())
        .into_par_iter()
        .map(|idx| {
            let (bi, l) = (idx / p.chunks(), idx % p.chunks());
            leaf_hash(as_bytes(&a_block(a, p, bi, l)))
        })
        .collect();
    MerkleTree::from_leaves(leaves)
}

pub fn commit_b(b: &[i8], p: &SliceParams) -> MerkleTree {
    let leaves: Vec<Hash32> = (0..p.chunks() * p.row_blocks())
        .into_par_iter()
        .map(|idx| {
            let (l, bj) = (idx / p.row_blocks(), idx % p.row_blocks());
            leaf_hash(as_bytes(&b_block(b, p, l, bj)))
        })
        .collect();
    MerkleTree::from_leaves(leaves)
}

/// Deterministic test matrix with entries in [−64, 63] (the 7-bit input range).
pub fn sample_matrix(n: usize, seed: u64) -> Vec<i8> {
    let key = crate::hash::hash_parts("pulsar v0 sample matrix", &[&seed.to_le_bytes()]);
    (0..n)
        .into_par_iter()
        .flat_map_iter(|row| {
            let mut bytes = vec![0u8; n];
            crate::hash::xof(&key, b"row", row as u64, &mut bytes);
            bytes.into_iter().map(|b| (b & 127) as i8 - 64)
        })
        .collect()
}
