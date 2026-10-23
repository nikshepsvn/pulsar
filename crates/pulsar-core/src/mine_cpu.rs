//! Reference CPU miner: scores every slice of a job. Slow, used to cross-check the GPU.

use crate::matrix::{a_block, b_block};
use crate::params::SliceParams;
use crate::slice::{fold, score, slice_product, ticket_hash};
use crate::hash::Hash32;
use rayon::prelude::*;

/// Score of slice (i, j, l) computed from the full noisy inputs.
pub fn slice_score(ap: &[i8], bp: &[i8], seed: &Hash32, p: &SliceParams, i: usize, j: usize, l: usize) -> u64 {
    let entries = slice_product(&a_block(ap, p, i, l), &b_block(bp, p, l, j), p.t, p.r);
    score(&ticket_hash(seed, i as u32, j as u32, l as u32, fold(&entries)))
}

/// Scores laid out as [i][j][l], matching the GPU miner's output order.
pub fn all_scores(ap: &[i8], bp: &[i8], seed: &Hash32, p: &SliceParams) -> Vec<u64> {
    let (nb, nc) = (p.row_blocks(), p.chunks());
    (0..nb * nb * nc)
        .into_par_iter()
        .map(|idx| {
            let (i, rest) = (idx / (nb * nc), idx % (nb * nc));
            let (j, l) = (rest / nc, rest % nc);
            slice_score(ap, bp, seed, p, i, j, l)
        })
        .collect()
}
