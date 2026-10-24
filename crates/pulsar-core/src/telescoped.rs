//! Construction T (research/useful-gap.md §4): the noise correction becomes two more
//! ticketed layers of the same multiply, so the useful product is the accumulator itself
//! and every multiply-add of a job can win.
//!
//!   Ã = [A′ | −X₁ | −E_L],   B̃ = [B′ ; F_R ; W₂],
//!   X₁ = A·F_L + E_L·Π,      W₂ = E_R·B′ − Π·F_R,      so Ã·B̃ = A′B′ − A·F − E·B′ = A·B.
//!
//! Π comes from a second seed fixed by commitments to X_A = A·F_L and Y_B = E_R·B′. The
//! miner can't pick X_A to cancel the E_L·Π term, because Π doesn't exist until X_A does.
//!
//! This is the CPU reference: it defines the layers and their scores so the GPU kernel and a
//! future verifier can be checked against it. Tickets for correction layers use layer
//! indices n/r (layer X) and n/r + 1 (layer Y) and hash under the second seed.

use crate::hash::{hash_parts, Hash32};
use crate::merkle::{leaf_hash, MerkleTree};
use crate::noise::{permutation, NoiseFactors};
use crate::params::SliceParams;
use crate::slice::{fold, score, ticket_hash};
use crate::ticket::MinerJob;
use rayon::prelude::*;

/// The correction layers of one job, all as exact integers.
pub struct Telescoped {
    /// X_A = A·F_L, row-major n×s, and Y_B = E_R·B′, row-major s×n (both fit an i16).
    pub xa: Vec<i32>,
    pub yb: Vec<i32>,
    pub root_x: Hash32,
    pub root_y: Hash32,
    pub seed2: Hash32,
    /// Π as a permutation: (E_L·Π)[x][q] = E_L[x][pi[q]].
    pub pi: Vec<u16>,
    /// X₁ (n×s) and W₂ (s×n), the correction layers' left and right operands.
    pub x1: Vec<i32>,
    pub w2: Vec<i32>,
}

/// X_A = A·F_L: column q gathers the A columns whose F_L row has its +1 or −1 at q.
fn x_a(a: &[i8], nf: &NoiseFactors, p: &SliceParams) -> Vec<i32> {
    let (n, s) = (p.n, p.s);
    a.par_chunks_exact(n)
        .flat_map_iter(|row| {
            let mut out = vec![0i32; s];
            for (c, &v) in row.iter().enumerate() {
                out[nf.f_plus[c] as usize] += v as i32;
                out[nf.f_minus[c] as usize] -= v as i32;
            }
            out
        })
        .collect()
}

/// Y_B = E_R·B′: row q gathers the B′ rows whose E_R column has its +1 or −1 at q.
fn y_b(bp: &[i8], nf: &NoiseFactors, p: &SliceParams) -> Vec<i32> {
    let (n, s) = (p.n, p.s);
    let mut out = vec![0i32; s * n];
    for (c, row) in bp.chunks_exact(n).enumerate() {
        let (qp, qm) = (nf.e_plus[c] as usize, nf.e_minus[c] as usize);
        for (y, &v) in row.iter().enumerate() {
            out[qp * n + y] += v as i32;
            out[qm * n + y] -= v as i32;
        }
    }
    out
}

fn i16_bytes(values: impl Iterator<Item = i32>) -> Vec<u8> {
    values.flat_map(|v| (v as i16).to_le_bytes()).collect()
}

/// Merkle roots over the t×s row blocks of X_A and the s×t column blocks of Y_B.
pub fn commit_gathers(xa: &[i32], yb: &[i32], p: &SliceParams) -> (Hash32, Hash32) {
    let (n, s, t) = (p.n, p.s, p.t);
    let xl = (0..n / t).map(|i| leaf_hash(&i16_bytes(xa[i * t * s..(i + 1) * t * s].iter().copied()))).collect();
    let yl = (0..n / t)
        .map(|j| leaf_hash(&i16_bytes((0..s).flat_map(|q| yb[q * n + j * t..q * n + (j + 1) * t].iter().copied()))))
        .collect();
    (MerkleTree::from_leaves(xl).root(), MerkleTree::from_leaves(yl).root())
}

pub fn derive_seed2(seed: &Hash32, root_x: &Hash32, root_y: &Hash32) -> Hash32 {
    hash_parts("pulsar v1 telescoped seed", &[seed, root_x, root_y])
}

/// Π from the second seed, as a permutation of the s noise indices.
pub fn pi_permutation(seed2: &Hash32, s: usize) -> Vec<u16> {
    permutation(seed2, b"PI", 0, s)
}

/// Build the correction layers for `job`.
pub fn telescope(job: &MinerJob) -> Telescoped {
    let (p, nf) = (&job.params, &job.noise);
    let (n, s) = (p.n, p.s);
    let (_, bp) = job.noisy_inputs();
    let xa = x_a(&job.a, nf, p);
    let yb = y_b(&bp, nf, p);
    let (root_x, root_y) = commit_gathers(&xa, &yb, p);
    let seed2 = derive_seed2(&job.seed, &root_x, &root_y);
    let pi = pi_permutation(&seed2, s);
    let mut inv = vec![0usize; s];
    pi.iter().enumerate().for_each(|(q, &k)| inv[k as usize] = q);
    let x1 = (0..n * s).map(|e| xa[e] + nf.el[(e / s) * s + pi[e % s] as usize] as i32).collect();
    // (Π·F_R)[k][y] = F_R[π⁻¹(k)][y]; F_R is stored transposed (fr_t[y·s + q] = F_R[q][y]).
    let w2 = (0..s * n).map(|e| yb[e] - nf.fr_t[(e % n) * s + inv[e / n]] as i32).collect();
    Telescoped { xa, yb, root_x, root_y, seed2, pi, x1, w2 }
}

/// Layer X of output block (i, j): −X₁[rows of i]·F_R[:, columns of j], t×t.
pub fn layer_x(tel: &Telescoped, nf: &NoiseFactors, p: &SliceParams, i: usize, j: usize) -> Vec<i32> {
    let (t, s) = (p.t, p.s);
    let mut out = vec![0i32; t * t];
    for x in 0..t {
        let row = &tel.x1[(i * t + x) * s..(i * t + x + 1) * s];
        for y in 0..t {
            let col = &nf.fr_t[(j * t + y) * s..(j * t + y + 1) * s];
            out[x * t + y] = -row.iter().zip(col).map(|(&a, &b)| a * b as i32).sum::<i32>();
        }
    }
    out
}

/// Layer Y of output block (i, j): −E_L[rows of i]·W₂[:, columns of j], t×t.
pub fn layer_y(tel: &Telescoped, nf: &NoiseFactors, p: &SliceParams, i: usize, j: usize) -> Vec<i32> {
    let (t, s, n) = (p.t, p.s, p.n);
    let mut out = vec![0i32; t * t];
    for x in 0..t {
        let el = &nf.el[(i * t + x) * s..(i * t + x + 1) * s];
        for y in 0..t {
            out[x * t + y] = -(0..s).map(|q| el[q] as i32 * tel.w2[q * n + j * t + y]).sum::<i32>();
        }
    }
    out
}

/// Scores of the two correction layers of every block, laid out [i][j][layer].
pub fn correction_scores(job: &MinerJob, tel: &Telescoped) -> Vec<u64> {
    let p = &job.params;
    let (nb, base) = (p.row_blocks(), p.chunks() as u32);
    (0..nb * nb * 2)
        .into_par_iter()
        .map(|idx| {
            let (i, j, layer) = (idx / (nb * 2), (idx / 2) % nb, idx % 2);
            let entries = if layer == 0 { layer_x(tel, &job.noise, p, i, j) } else { layer_y(tel, &job.noise, p, i, j) };
            score(&ticket_hash(&tel.seed2, i as u32, j as u32, base + layer as u32, fold(&entries)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{a_block, b_block, sample_matrix};
    use crate::params::NoiseKind;
    use crate::slice::slice_product;

    fn params() -> SliceParams {
        // s a multiple of 32 so the GPU's correction layers tile evenly; s ≥ r+1 for PermPath.
        SliceParams { n: 512, t: 64, r: 128, s: 160, noise: NoiseKind::PermPath }
    }

    /// Every layer of block (i, j): the main chunks, then layers X and Y.
    fn layers(job: &MinerJob, tel: &Telescoped, i: usize, j: usize) -> Vec<Vec<i32>> {
        let p = &job.params;
        let (ap, bp) = job.noisy_inputs();
        let mut out: Vec<Vec<i32>> =
            (0..p.chunks()).map(|l| slice_product(&a_block(&ap, p, i, l), &b_block(&bp, p, l, j), p.t, p.r)).collect();
        out.push(layer_x(tel, &job.noise, p, i, j));
        out.push(layer_y(tel, &job.noise, p, i, j));
        out
    }

    fn useful_block(a: &[i8], b: &[i8], p: &SliceParams, i: usize, j: usize) -> Vec<i32> {
        let (n, t) = (p.n, p.t);
        (0..t * t)
            .map(|e| (0..n).map(|k| a[(i * t + e / t) * n + k] as i32 * b[k * n + j * t + e % t] as i32).sum())
            .collect()
    }

    fn sum(layers: &[Vec<i32>]) -> Vec<i32> {
        (0..layers[0].len()).map(|e| layers.iter().map(|l| l[e]).sum()).collect()
    }

    #[test]
    fn the_layers_sum_to_the_useful_product_exactly() {
        let p = params();
        let cases = [(sample_matrix(p.n, 1), sample_matrix(p.n, 2)), (vec![-64; p.n * p.n], vec![63; p.n * p.n])];
        for (a, b) in cases {
            let job = MinerJob::new(p, [3; 32], [4; 32], a.clone(), b.clone());
            let tel = telescope(&job);
            assert!(tel.x1.iter().all(|v| v.abs() < i16::MAX as i32) && tel.w2.iter().all(|v| v.abs() < i16::MAX as i32));
            for (i, j) in [(0, 0), (3, 5), (7, 7)] {
                assert_eq!(sum(&layers(&job, &tel, i, j)), useful_block(&a, &b, &p, i, j), "block ({i}, {j})");
            }
        }
    }

    #[test]
    fn a_miner_that_knows_its_product_can_derive_one_layer() {
        // The floor of research/useful-gap.md Theorem 1: with A = 0 the product is 0, so the
        // last layer is minus the sum of the others. T's gap is that one layer, no more.
        let p = params();
        let job = MinerJob::new(p, [3; 32], [4; 32], vec![0; p.n * p.n], sample_matrix(p.n, 2));
        let tel = telescope(&job);
        let mut all = layers(&job, &tel, 2, 6);
        let last = all.pop().unwrap();
        assert_eq!(sum(&all).iter().map(|v| -v).collect::<Vec<_>>(), last);
    }

    #[test]
    fn the_permutation_depends_on_the_committed_gathers() {
        let p = params();
        let job = MinerJob::new(p, [3; 32], [4; 32], sample_matrix(p.n, 1), sample_matrix(p.n, 2));
        let tel = telescope(&job);
        let other = derive_seed2(&job.seed, &[0; 32], &tel.root_y);
        assert_ne!(tel.seed2, other);
        assert_ne!(tel.pi, permutation(&other, b"PI", 0, p.s));
        let scores = correction_scores(&job, &tel);
        assert_eq!(scores.len(), p.row_blocks() * p.row_blocks() * 2);
    }
}
