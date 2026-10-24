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
use crate::merkle::{leaf_hash, verify_path_exact, MerkleTree};
use crate::noise::{el_row, fr_col, permutation, NoiseFactors};
use crate::params::SliceParams;
use crate::slice::{fold, score, ticket_hash};
use crate::ticket::{derive_seed, MinerJob, VerifyError};
use rayon::prelude::*;

/// The correction layers of one job, all as exact integers.
pub struct Telescoped {
    /// X_A = A·F_L, row-major n×s, and Y_B = E_R·B′, row-major s×n (both fit an i16).
    pub xa: Vec<i32>,
    pub yb: Vec<i32>,
    pub root_x: Hash32,
    pub root_y: Hash32,
    pub tree_x: MerkleTree,
    pub tree_y: MerkleTree,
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

/// Row block i of X_A (t×s) and column block j of Y_B (s×t): the leaves a correction ticket
/// opens.
fn x_leaf(xa: &[i32], p: &SliceParams, i: usize) -> Vec<i32> {
    xa[i * p.t * p.s..(i + 1) * p.t * p.s].to_vec()
}

fn y_leaf(yb: &[i32], p: &SliceParams, j: usize) -> Vec<i32> {
    (0..p.s).flat_map(|q| yb[q * p.n + j * p.t..q * p.n + (j + 1) * p.t].iter().copied()).collect()
}

fn gather_trees(xa: &[i32], yb: &[i32], p: &SliceParams) -> (MerkleTree, MerkleTree) {
    let blocks = p.n / p.t;
    let xl = (0..blocks).map(|i| leaf_hash(&i16_bytes(x_leaf(xa, p, i).into_iter()))).collect();
    let yl = (0..blocks).map(|j| leaf_hash(&i16_bytes(y_leaf(yb, p, j).into_iter()))).collect();
    (MerkleTree::from_leaves(xl), MerkleTree::from_leaves(yl))
}

/// Merkle roots over the t×s row blocks of X_A and the s×t column blocks of Y_B.
pub fn commit_gathers(xa: &[i32], yb: &[i32], p: &SliceParams) -> (Hash32, Hash32) {
    let (tx, ty) = gather_trees(xa, yb, p);
    (tx.root(), ty.root())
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
    let (tree_x, tree_y) = gather_trees(&xa, &yb, p);
    let (root_x, root_y) = (tree_x.root(), tree_y.root());
    let seed2 = derive_seed2(&job.seed, &root_x, &root_y);
    let pi = pi_permutation(&seed2, s);
    let mut inv = vec![0usize; s];
    pi.iter().enumerate().for_each(|(q, &k)| inv[k as usize] = q);
    let x1 = (0..n * s).map(|e| xa[e] + nf.el[(e / s) * s + pi[e % s] as usize] as i32).collect();
    // (Π·F_R)[k][y] = F_R[π⁻¹(k)][y]; F_R is stored transposed (fr_t[y·s + q] = F_R[q][y]).
    let w2 = (0..s * n).map(|e| yb[e] - nf.fr_t[(e % n) * s + inv[e / n]] as i32).collect();
    Telescoped { xa, yb, root_x, root_y, tree_x, tree_y, seed2, pi, x1, w2 }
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

/// A winning slice of a correction layer: the committed gather block it needs, opened against
/// its root, plus the claimed fold. The verifier regenerates the noise (E_L rows, F_R columns,
/// Π from the second seed), recomputes the t×t layer product and checks the claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorrTicket {
    pub beacon: Hash32,
    pub miner: Hash32,
    pub root_a: Hash32,
    pub root_b: Hash32,
    pub root_x: Hash32,
    pub root_y: Hash32,
    pub nonce: u64,
    pub i: u32,
    pub j: u32,
    /// 0: layer X (opens row block i of X_A); 1: layer Y (opens column block j of Y_B).
    pub layer: u8,
    pub fold: (u32, u32),
    pub block: Vec<i16>,
    pub path: Vec<Hash32>,
}

/// Largest |X_A| and |Y_B| an honest miner produces: a column of F_L (row of E_R) has at most
/// two nonzeros per chunk. Rejecting larger values keeps every product exact in i32.
pub fn gather_bounds(p: &SliceParams) -> (i32, i32) {
    let deg = (2 * p.n / p.r) as i32;
    (64 * deg, 127 * deg)
}

/// Correction layers are s deep, main chunks r: a slice wins with probability proportional to
/// its depth, so every multiply-add has the same chance.
pub fn layer_target(target: u64, p: &SliceParams) -> u64 {
    (target as u128 * p.s as u128 / p.r as u128).min(u64::MAX as u128) as u64
}

impl CorrTicket {
    pub fn seed(&self) -> Hash32 {
        derive_seed(&self.beacon, &self.miner, &self.root_a, &self.root_b)
    }

    /// Shares the main tickets' id space: (seed, i, j, chunk index), with layer indices after
    /// the main chunks, so re-rolling the gathers can't win the same slice twice.
    pub fn id(&self, p: &SliceParams) -> Hash32 {
        let l = (p.chunks() + self.layer as usize) as u32;
        hash_parts("pulsar v0 ticket id", &[&self.seed(), &self.i.to_le_bytes(), &self.j.to_le_bytes(), &l.to_le_bytes()])
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for h in [&self.beacon, &self.miner, &self.root_a, &self.root_b, &self.root_x, &self.root_y] {
            out.extend_from_slice(h);
        }
        out.extend_from_slice(&self.nonce.to_le_bytes());
        for v in [self.i, self.j] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(self.layer);
        out.extend_from_slice(&self.fold.0.to_le_bytes());
        out.extend_from_slice(&self.fold.1.to_le_bytes());
        self.block.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        out.push(self.path.len() as u8);
        self.path.iter().for_each(|h| out.extend_from_slice(h));
        out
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
        let roots: Vec<Hash32> = (0..6).map(|_| take(32).map(h)).collect::<Option<_>>()?;
        let nonce = u64::from_le_bytes(take(8)?.try_into().unwrap());
        let u = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        let (i, j) = (u(take(4)?), u(take(4)?));
        let layer = take(1)?[0];
        let fold = (u(take(4)?), u(take(4)?));
        let block = take(2 * p.t * p.s)?.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let len = take(1)?[0] as usize;
        let path = (0..len).map(|_| take(32).map(h)).collect::<Option<Vec<_>>>()?;
        if !cur.is_empty() {
            return None;
        }
        let [beacon, miner, root_a, root_b, root_x, root_y] = roots.try_into().ok()?;
        Some(Self { beacon, miner, root_a, root_b, root_x, root_y, nonce, i, j, layer, fold, block, path })
    }
}

/// Full check of one correction ticket against the main target (scaled by depth here).
pub fn verify_corr(t: &CorrTicket, p: &SliceParams, target: u64) -> Result<u64, VerifyError> {
    let (n, tt, s) = (p.n, p.t, p.s);
    let blocks = p.row_blocks();
    if t.layer > 1 || t.block.len() != tt * s {
        return Err(VerifyError::BadShape);
    }
    if t.i as usize >= blocks || t.j as usize >= blocks {
        return Err(VerifyError::IndexOutOfRange);
    }
    let bound = if t.layer == 0 { gather_bounds(p).0 } else { gather_bounds(p).1 };
    if t.block.iter().any(|v| (*v as i32).abs() > bound) {
        return Err(VerifyError::InputOutOfRange);
    }
    let (seed, layer_index) = (t.seed(), (p.chunks() + t.layer as usize) as u32);
    let seed2 = derive_seed2(&seed, &t.root_x, &t.root_y);
    let s_claim = score(&ticket_hash(&seed2, t.i, t.j, layer_index, t.fold));
    if s_claim >= layer_target(target, p) {
        return Err(VerifyError::AboveTarget(s_claim));
    }
    let leaf = leaf_hash(&i16_bytes(t.block.iter().map(|v| *v as i32)));
    let (root, index) = if t.layer == 0 { (&t.root_x, t.i) } else { (&t.root_y, t.j) };
    if !verify_path_exact(root, &leaf, index as usize, &t.path, n / tt) {
        return Err(if t.layer == 0 { VerifyError::BadOpeningA } else { VerifyError::BadOpeningB });
    }
    let pi = pi_permutation(&seed2, s);
    let el: Vec<Vec<i8>> = (0..tt).map(|x| el_row(&seed, s, t.i as usize * tt + x)).collect();
    let fr: Vec<Vec<i8>> = (0..tt).map(|y| fr_col(&seed, s, t.j as usize * tt + y)).collect();
    let mut entries = vec![0i32; tt * tt];
    if t.layer == 0 {
        // −X₁·F_R with X₁ = X_A + E_L·Π.
        for x in 0..tt {
            let x1: Vec<i32> = (0..s).map(|q| t.block[x * s + q] as i32 + el[x][pi[q] as usize] as i32).collect();
            for y in 0..tt {
                entries[x * tt + y] = -x1.iter().zip(&fr[y]).map(|(&a, &b)| a * b as i32).sum::<i32>();
            }
        }
    } else {
        // −E_L·W₂ with W₂ = Y_B − Π·F_R, (Π·F_R)[k][y] = F_R[π⁻¹(k)][y].
        let mut inv = vec![0usize; s];
        pi.iter().enumerate().for_each(|(q, &k)| inv[k as usize] = q);
        let w2: Vec<Vec<i32>> = (0..tt).map(|y| (0..s).map(|k| t.block[k * tt + y] as i32 - fr[y][inv[k]] as i32).collect()).collect();
        for x in 0..tt {
            for y in 0..tt {
                entries[x * tt + y] = -el[x].iter().zip(&w2[y]).map(|(&a, &b)| a as i32 * b).sum::<i32>();
            }
        }
    }
    if fold(&entries) != t.fold {
        return Err(VerifyError::WrongFold);
    }
    Ok(s_claim)
}

impl MinerJob {
    /// The correction ticket for slice (i, j) of `layer` (0 = X, 1 = Y).
    pub fn corr_ticket(&self, tel: &Telescoped, i: u32, j: u32, layer: u8) -> CorrTicket {
        let p = &self.params;
        let (iu, ju) = (i as usize, j as usize);
        let (block, path, entries) = if layer == 0 {
            (x_leaf(&tel.xa, p, iu), tel.tree_x.path(iu), layer_x(tel, &self.noise, p, iu, ju))
        } else {
            (y_leaf(&tel.yb, p, ju), tel.tree_y.path(ju), layer_y(tel, &self.noise, p, iu, ju))
        };
        CorrTicket {
            beacon: self.beacon,
            miner: self.miner,
            root_a: self.tree_a.root(),
            root_b: self.tree_b.root(),
            root_x: tel.root_x,
            root_y: tel.root_y,
            nonce: self.nonce,
            i,
            j,
            layer,
            fold: fold(&entries),
            block: block.into_iter().map(|v| v as i16).collect(),
            path,
        }
    }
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

    #[test]
    fn correction_tickets_verify_round_trip_and_match_the_reference_scores() {
        let p = params();
        let job = MinerJob::fallback(p, [3; 32], [4; 32], 7);
        let tel = telescope(&job);
        let scores = correction_scores(&job, &tel);
        let nb = p.row_blocks();
        for (i, j, layer) in [(0u32, 0u32, 0u8), (3, 5, 1), (7, 2, 0), (6, 6, 1)] {
            let t = job.corr_ticket(&tel, i, j, layer);
            let back = CorrTicket::from_bytes(&t.to_bytes(), &p).expect("round trip");
            assert_eq!(back, t);
            let s = verify_corr(&back, &p, u64::MAX).expect("honest ticket verifies");
            assert_eq!(s, scores[(i as usize * nb + j as usize) * 2 + layer as usize]);
        }
    }

    #[test]
    fn forged_correction_tickets_are_rejected() {
        let p = params();
        let job = MinerJob::fallback(p, [3; 32], [4; 32], 7);
        let tel = telescope(&job);
        let honest = job.corr_ticket(&tel, 2, 3, 1);
        // A claimed fold the product doesn't give.
        let forged = CorrTicket { fold: (honest.fold.0 ^ 1, honest.fold.1), ..honest.clone() };
        assert_eq!(verify_corr(&forged, &p, u64::MAX), Err(VerifyError::WrongFold));
        // A block that isn't the committed one.
        let mut tampered = honest.clone();
        tampered.block[5] += 1;
        assert_eq!(verify_corr(&tampered, &p, u64::MAX), Err(VerifyError::BadOpeningB));
        // Values no honest gather produces (they would break i32 exactness).
        let mut wide = honest;
        wide.block[0] = i16::MAX;
        assert_eq!(verify_corr(&wide, &p, u64::MAX), Err(VerifyError::InputOutOfRange));
    }

    #[test]
    fn fallback_inputs_are_fixed_by_beacon_miner_and_nonce() {
        use crate::ticket::fallback_inputs;
        let (a, b) = fallback_inputs(&[1; 32], &[2; 32], 9, 128);
        assert_eq!((a.clone(), b.clone()), fallback_inputs(&[1; 32], &[2; 32], 9, 128));
        assert!(a.iter().chain(&b).all(|v| (-64..=63).contains(v)));
        assert_ne!(a, fallback_inputs(&[1; 32], &[2; 32], 10, 128).0);
        assert_ne!(a, fallback_inputs(&[1; 32], &[3; 32], 9, 128).0);
        assert_eq!(layer_target(1 << 40, &params()), (1u64 << 40) * 160 / 128);
    }
}
