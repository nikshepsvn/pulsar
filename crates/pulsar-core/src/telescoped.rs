//! Construction T (research/useful-gap.md §4): the noise correction becomes more ticketed
//! layers of the same multiply, so the useful product is the accumulator itself and every
//! multiply-add of a job can win.
//!
//!   Ã = [A′ | −X₁ | −E_L],   B̃ = [B′ ; F_R ; W₂],
//!   X₁ = A·F_L + E_L·Π,      W₂ = E_R·B′ − Π·F_R,      so Ã·B̃ = A′B′ − A·F − E·B′ = A·B.
//!
//! X₁ and W₂ are about 12 bits wide, so each is split into signed base-128 limbs and the
//! correction is four int8 layers: hi(X₁)·F_R, lo(X₁)·F_R, E_L·hi(W₂), E_L·lo(W₂), weighted
//! 128, 1, 128, 1. Each layer's sum is then exact in float32 on its own, so a GPU runs it like a
//! main chunk, without the wide per-layer accumulator that measured as register pressure
//! (docs/results/ab_correction_registers.json).
//!
//! Correction tickets exist only for routed jobs: the job's product is the useful output, so
//! its correction is useful work too, while on beacon-derived fallback inputs it would only be
//! more tickets, cheaper than main chunks on narrow-multiplier hardware (the limbs are 3-7 bits
//! wide). A job's inputs are bound before the seed exists, so X_A = A·F_L and Y_B = E_R·B′ are
//! fixed by it and Π can come from the seed: a miner can't pick X_A to cancel the E_L·Π term.
//! The verifier takes the job's inputs and recomputes the rows of X₁ or columns of W₂ it needs.
//!
//! Tickets for correction layer k use index n/r + k and hash under the second seed.

use crate::hash::{hash_parts, Hash32};
use crate::noise::{el_row, er_chunk, fl_chunk, fr_col, permutation, ChunkMap, NoiseFactors};
use crate::params::SliceParams;
use crate::slice::{fold, score, ticket_hash};
use crate::ticket::{derive_seed, MinerJob, VerifyError};
use rayon::prelude::*;

/// The correction layers of one job, all as exact integers.
pub struct Telescoped {
    /// X_A = A·F_L, row-major n×s, and Y_B = E_R·B′, row-major s×n (both fit an i16).
    pub xa: Vec<i32>,
    pub yb: Vec<i32>,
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

/// The correction layers' seed: their tickets hash under it, and Π derives from it.
pub fn derive_seed2(seed: &Hash32) -> Hash32 {
    hash_parts("pulsar v1 telescoped seed", &[seed])
}

/// Π from the second seed, as a permutation of the s noise indices.
pub fn pi_permutation(seed2: &Hash32, s: usize) -> Vec<u16> {
    permutation(seed2, b"PI", 0, s)
}

fn inverse(pi: &[u16]) -> Vec<usize> {
    let mut inv = vec![0usize; pi.len()];
    pi.iter().enumerate().for_each(|(q, &k)| inv[k as usize] = q);
    inv
}

/// Build the correction layers for `job`.
pub fn telescope(job: &MinerJob) -> Telescoped {
    let (p, nf) = (&job.params, &job.noise);
    let (n, s) = (p.n, p.s);
    let (_, bp) = job.noisy_inputs();
    let xa = x_a(&job.a, nf, p);
    let yb = y_b(&bp, nf, p);
    let seed2 = derive_seed2(&job.seed);
    let pi = pi_permutation(&seed2, s);
    let inv = inverse(&pi);
    let x1 = (0..n * s).map(|e| xa[e] + nf.el[(e / s) * s + pi[e % s] as usize] as i32).collect();
    // (Π·F_R)[k][y] = F_R[π⁻¹(k)][y]; F_R is stored transposed (fr_t[y·s + q] = F_R[q][y]).
    let w2 = (0..s * n).map(|e| yb[e] - nf.fr_t[(e % n) * s + inv[e / n]] as i32).collect();
    Telescoped { xa, yb, seed2, pi, x1, w2 }
}

/// −Σ_q rows[x][q]·cols[y][q] for every (x, y): both layers are this product.
fn neg_product<L: Copy + Into<i32>, R: Copy + Into<i32>>(rows: &[Vec<L>], cols: &[Vec<R>]) -> Vec<i32> {
    rows.iter()
        .flat_map(|r| cols.iter().map(move |c| -r.iter().zip(c).map(|(&a, &b)| a.into() * b.into()).sum::<i32>()))
        .collect()
}

/// Correction layers per output block, all of depth s.
pub const LAYERS: u8 = 4;

/// Signed base-128 limbs, v = 128·hi + lo with lo in [−64, 63]. For every input in range and
/// n ≤ 16384, |hi| ≤ 127, so both limbs are int8.
pub fn limbs(v: i32) -> (i32, i32) {
    let lo = (v + 64).rem_euclid(128) - 64;
    ((v - lo) / 128, lo)
}

fn limb(v: i32, layer: u8) -> i32 {
    let (hi, lo) = limbs(v);
    if layer.is_multiple_of(2) { hi } else { lo }
}

/// Weight of a layer's product in A·B: 128 for a high limb, 1 for a low one.
pub fn layer_scale(layer: u8) -> i32 {
    if layer.is_multiple_of(2) { 128 } else { 1 }
}

/// Layer `layer` of output block (i, j), t×t: −limb(X₁)·F_R for layers 0 and 1,
/// −E_L·limb(W₂) for layers 2 and 3.
pub fn layer_product(tel: &Telescoped, nf: &NoiseFactors, p: &SliceParams, i: usize, j: usize, layer: u8) -> Vec<i32> {
    let (t, s, n) = (p.t, p.s, p.n);
    if layer < 2 {
        let rows: Vec<Vec<i32>> = (0..t).map(|x| tel.x1[(i * t + x) * s..(i * t + x + 1) * s].iter().map(|&v| limb(v, layer)).collect()).collect();
        let cols: Vec<Vec<i8>> = (0..t).map(|y| nf.fr_t[(j * t + y) * s..(j * t + y + 1) * s].to_vec()).collect();
        neg_product(&rows, &cols)
    } else {
        let rows: Vec<Vec<i8>> = (0..t).map(|x| nf.el[(i * t + x) * s..(i * t + x + 1) * s].to_vec()).collect();
        let cols: Vec<Vec<i32>> = (0..t).map(|y| (0..s).map(|q| limb(tel.w2[q * n + j * t + y], layer)).collect()).collect();
        neg_product(&rows, &cols)
    }
}

/// Scores of every correction layer of every block, laid out [i][j][layer].
pub fn correction_scores(job: &MinerJob, tel: &Telescoped) -> Vec<u64> {
    let p = &job.params;
    let (nb, base, nl) = (p.row_blocks(), p.chunks() as u32, LAYERS as usize);
    (0..nb * nb * nl)
        .into_par_iter()
        .map(|idx| {
            let (i, j, layer) = (idx / (nb * nl), (idx / nl) % nb, (idx % nl) as u8);
            let entries = layer_product(tel, &job.noise, p, i, j, layer);
            score(&ticket_hash(&tel.seed2, i as u32, j as u32, base + layer as u32, fold(&entries)))
        })
        .collect()
}

/// Correction layers are s deep, main chunks r: a slice wins with probability proportional to
/// its depth, so every multiply-add has the same chance.
pub fn layer_target(target: u64, p: &SliceParams) -> u64 {
    (target as u128 * p.s as u128 / p.r as u128).min(u64::MAX as u128) as u64
}

/// A winning slice of a correction layer of a routed job, 153 bytes: the job's input roots, its
/// input seed (inputs regenerate from it in this MVP; a deployment would read them from data
/// availability) and the claimed fold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorrTicket {
    pub beacon: Hash32,
    pub miner: Hash32,
    pub root_a: Hash32,
    pub root_b: Hash32,
    pub input_seed: u64,
    pub i: u32,
    pub j: u32,
    /// 0 and 1: high and low limbs of X₁ against F_R; 2 and 3: E_L against W₂'s limbs.
    pub layer: u8,
    pub fold: (u32, u32),
}

pub const CORR_TICKET_LEN: usize = 153;

impl CorrTicket {
    pub fn seed(&self) -> Hash32 {
        derive_seed(&self.beacon, &self.miner, &self.root_a, &self.root_b)
    }

    /// Shares the main tickets' id space: (seed, i, j, chunk index), with layer indices after
    /// the main chunks.
    pub fn id(&self, p: &SliceParams) -> Hash32 {
        let l = (p.chunks() + self.layer as usize) as u32;
        hash_parts("pulsar v0 ticket id", &[&self.seed(), &self.i.to_le_bytes(), &self.j.to_le_bytes(), &l.to_le_bytes()])
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(CORR_TICKET_LEN);
        for h in [&self.beacon, &self.miner, &self.root_a, &self.root_b] {
            out.extend_from_slice(h);
        }
        out.extend_from_slice(&self.input_seed.to_le_bytes());
        for v in [self.i, self.j] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(self.layer);
        out.extend_from_slice(&self.fold.0.to_le_bytes());
        out.extend_from_slice(&self.fold.1.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != CORR_TICKET_LEN {
            return None;
        }
        let h = |at: usize| -> Hash32 { bytes[at..at + 32].try_into().unwrap() };
        let u = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        Some(Self {
            beacon: h(0),
            miner: h(32),
            root_a: h(64),
            root_b: h(96),
            input_seed: u64::from_le_bytes(bytes[128..136].try_into().unwrap()),
            i: u(136),
            j: u(140),
            layer: bytes[144],
            fold: (u(145), u(149)),
        })
    }
}

/// The +1 and −1 positions of a sparse factor (E_R columns or F_L rows) over all n indices.
fn sparse_maps(seed: &Hash32, p: &SliceParams, chunk_map: fn(&Hash32, &SliceParams, usize) -> ChunkMap) -> (Vec<usize>, Vec<usize>) {
    let maps: Vec<ChunkMap> = (0..p.chunks()).map(|l| chunk_map(seed, p, l)).collect();
    let flat = |pick: fn(&ChunkMap) -> &Vec<u16>| maps.iter().flat_map(|m| pick(m).iter().map(|&v| v as usize)).collect();
    (flat(|m| &m.plus), flat(|m| &m.minus))
}

/// Rows x of X₁ for row block i: rows of A gathered by F_L, plus E_L·Π.
fn regen_x1_rows(a: &[i8], i: usize, p: &SliceParams, seed: &Hash32, el: &[Vec<i8>], pi: &[u16]) -> Vec<Vec<i32>> {
    let (fp, fm) = sparse_maps(seed, p, fl_chunk);
    (0..p.t)
        .map(|x| {
            let mut xa = vec![0i32; p.s];
            for (c, &v) in a[(i * p.t + x) * p.n..(i * p.t + x + 1) * p.n].iter().enumerate() {
                xa[fp[c]] += v as i32;
                xa[fm[c]] -= v as i32;
            }
            (0..p.s).map(|q| xa[q] + el[x][pi[q] as usize] as i32).collect()
        })
        .collect()
}

/// Columns y of W₂ for column block j: columns of B plus F noise (B′), gathered by E_R, minus
/// Π·F_R.
fn regen_w2_cols(b: &[i8], j: usize, p: &SliceParams, seed: &Hash32, fr: &[Vec<i8>], pi: &[u16]) -> Vec<Vec<i32>> {
    let ((fp, fm), (ep, em)) = (sparse_maps(seed, p, fl_chunk), sparse_maps(seed, p, er_chunk));
    let inv = inverse(pi);
    (0..p.t)
        .map(|y| {
            let mut yb = vec![0i32; p.s];
            for c in 0..p.n {
                let bp = b[c * p.n + j * p.t + y] as i32 + fr[y][fp[c]] as i32 - fr[y][fm[c]] as i32;
                yb[ep[c]] += bp;
                yb[em[c]] -= bp;
            }
            (0..p.s).map(|k| yb[k] - fr[y][inv[k]] as i32).collect()
        })
        .collect()
}

/// Full check of one correction ticket against the main target (scaled by depth here). `a` and
/// `b` are the job's inputs, row-major n×n; the caller vouches that they are the ones the
/// ticket's roots commit to (the ledger takes them from the routed job the roots name).
pub fn verify_corr(t: &CorrTicket, p: &SliceParams, target: u64, a: &[i8], b: &[i8]) -> Result<u64, VerifyError> {
    if t.layer >= LAYERS || a.len() != p.n * p.n || b.len() != p.n * p.n {
        return Err(VerifyError::BadShape);
    }
    if t.i as usize >= p.row_blocks() || t.j as usize >= p.row_blocks() {
        return Err(VerifyError::IndexOutOfRange);
    }
    let seed = t.seed();
    let seed2 = derive_seed2(&seed);
    let claimed = score(&ticket_hash(&seed2, t.i, t.j, (p.chunks() + t.layer as usize) as u32, t.fold));
    if claimed >= layer_target(target, p) {
        return Err(VerifyError::AboveTarget(claimed));
    }
    let pi = pi_permutation(&seed2, p.s);
    let el: Vec<Vec<i8>> = (0..p.t).map(|x| el_row(&seed, p.s, t.i as usize * p.t + x)).collect();
    let fr: Vec<Vec<i8>> = (0..p.t).map(|y| fr_col(&seed, p.s, t.j as usize * p.t + y)).collect();
    let to_limbs = |vs: Vec<Vec<i32>>| -> Vec<Vec<i32>> { vs.into_iter().map(|v| v.into_iter().map(|x| limb(x, t.layer)).collect()).collect() };
    let entries = if t.layer < 2 {
        neg_product(&to_limbs(regen_x1_rows(a, t.i as usize, p, &seed, &el, &pi)), &fr)
    } else {
        neg_product(&el, &to_limbs(regen_w2_cols(b, t.j as usize, p, &seed, &fr, &pi)))
    };
    if fold(&entries) != t.fold {
        return Err(VerifyError::WrongFold);
    }
    Ok(claimed)
}

impl MinerJob {
    /// The correction ticket for slice (i, j) of `layer`. Routed jobs only (committed inputs);
    /// `input_seed` is the job's, so a verifier can regenerate the input.
    pub fn corr_ticket(&self, tel: &Telescoped, i: u32, j: u32, layer: u8, input_seed: u64) -> CorrTicket {
        assert!(self.nonce == 0, "correction tickets are for routed jobs, not fallback inputs");
        let entries = layer_product(tel, &self.noise, &self.params, i as usize, j as usize, layer);
        CorrTicket { beacon: self.beacon, miner: self.miner, root_a: self.root_a, root_b: self.root_b, input_seed, i, j, layer, fold: fold(&entries) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{a_block, b_block, sample_matrix};
    use crate::params::NoiseKind;
    use crate::slice::slice_product;
    use crate::ticket::{fallback_inputs, verify, Ticket};

    fn params() -> SliceParams {
        // s a multiple of 32 so the GPU's correction layers tile evenly; s ≥ r+1 for PermPath.
        SliceParams { n: 512, t: 64, r: 128, s: 160, noise: NoiseKind::PermPath }
    }

    /// Every layer of block (i, j) with its weight in A·B: the main chunks, then the
    /// correction layers.
    fn layers(job: &MinerJob, tel: &Telescoped, i: usize, j: usize) -> Vec<(i32, Vec<i32>)> {
        let p = &job.params;
        let (ap, bp) = job.noisy_inputs();
        let mut out: Vec<(i32, Vec<i32>)> =
            (0..p.chunks()).map(|l| (1, slice_product(&a_block(&ap, p, i, l), &b_block(&bp, p, l, j), p.t, p.r))).collect();
        out.extend((0..LAYERS).map(|k| (layer_scale(k), layer_product(tel, &job.noise, p, i, j, k))));
        out
    }

    fn useful_block(a: &[i8], b: &[i8], p: &SliceParams, i: usize, j: usize) -> Vec<i32> {
        let (n, t) = (p.n, p.t);
        (0..t * t)
            .map(|e| (0..n).map(|k| a[(i * t + e / t) * n + k] as i32 * b[k * n + j * t + e % t] as i32).sum())
            .collect()
    }

    fn sum(layers: &[(i32, Vec<i32>)]) -> Vec<i32> {
        (0..layers[0].1.len()).map(|e| layers.iter().map(|(w, l)| w * l[e]).sum()).collect()
    }

    #[test]
    fn the_layers_sum_to_the_useful_product_exactly() {
        let p = params();
        let cases = [(sample_matrix(p.n, 1), sample_matrix(p.n, 2)), (vec![-64; p.n * p.n], vec![63; p.n * p.n])];
        for (a, b) in cases {
            let job = MinerJob::new(p, [3; 32], [4; 32], a.clone(), b.clone());
            let tel = telescope(&job);
            // Limbs are int8, and each layer's partial sums stay exact in float32.
            let int8 = |v: &i32| { let (hi, lo) = limbs(*v); (-128..=127).contains(&hi) && (-64..=63).contains(&lo) };
            assert!(tel.x1.iter().all(int8) && tel.w2.iter().all(int8));
            for k in 0..LAYERS {
                assert!(layer_product(&tel, &job.noise, &p, 3, 5, k).iter().all(|v| v.abs() < 1 << 24));
            }
            for (i, j) in [(0, 0), (3, 5), (7, 7)] {
                assert_eq!(sum(&layers(&job, &tel, i, j)), useful_block(&a, &b, &p, i, j), "block ({i}, {j})");
            }
        }
    }

    #[test]
    fn a_miner_that_knows_its_product_can_derive_one_layer() {
        // The floor of research/useful-gap.md Theorem 1: with A = 0 the product is 0, so the
        // last layer is minus the sum of the others. That is why the ledger binds inputs.
        let p = params();
        let job = MinerJob::new(p, [3; 32], [4; 32], vec![0; p.n * p.n], sample_matrix(p.n, 2));
        let tel = telescope(&job);
        let mut all = layers(&job, &tel, 2, 6);
        let (weight, last) = all.pop().unwrap();
        assert_eq!(weight, 1);
        assert_eq!(sum(&all).iter().map(|v| -v).collect::<Vec<_>>(), last);
    }

    fn routed_job(p: SliceParams) -> MinerJob {
        MinerJob::new(p, [3; 32], [4; 32], sample_matrix(p.n, 1), sample_matrix(p.n, 2))
    }

    #[test]
    fn correction_tickets_verify_round_trip_and_match_the_reference_scores() {
        let p = params();
        let job = routed_job(p);
        let tel = telescope(&job);
        let scores = correction_scores(&job, &tel);
        assert_eq!(scores.len(), p.row_blocks() * p.row_blocks() * LAYERS as usize);
        let nb = p.row_blocks();
        for (i, j, layer) in [(0u32, 0u32, 0u8), (3, 5, 1), (7, 2, 2), (6, 6, 3)] {
            let t = job.corr_ticket(&tel, i, j, layer, 2);
            let bytes = t.to_bytes();
            assert_eq!(bytes.len(), CORR_TICKET_LEN);
            let back = CorrTicket::from_bytes(&bytes).expect("round trip");
            assert_eq!(back, t);
            let s = verify_corr(&back, &p, u64::MAX, &job.a, &job.b).expect("honest ticket verifies");
            assert_eq!(s, scores[(i as usize * nb + j as usize) * LAYERS as usize + layer as usize]);
        }
    }

    #[test]
    fn forged_correction_tickets_are_rejected() {
        let p = params();
        let job = routed_job(p);
        let tel = telescope(&job);
        let honest = job.corr_ticket(&tel, 2, 3, 1, 2);
        let check = |t: &CorrTicket| verify_corr(t, &p, u64::MAX, &job.a, &job.b);
        // A claimed fold the product doesn't give.
        assert_eq!(check(&CorrTicket { fold: (honest.fold.0 ^ 1, honest.fold.1), ..honest.clone() }), Err(VerifyError::WrongFold));
        // The same fold claimed against other inputs.
        let other = sample_matrix(p.n, 3);
        assert_eq!(verify_corr(&honest, &p, u64::MAX, &other, &job.b), Err(VerifyError::WrongFold));
        // A layer that doesn't exist, and inputs of the wrong size.
        assert_eq!(check(&CorrTicket { layer: LAYERS, ..honest.clone() }), Err(VerifyError::BadShape));
        assert_eq!(verify_corr(&honest, &p, u64::MAX, &job.a[1..], &job.b), Err(VerifyError::BadShape));
        assert_eq!(CorrTicket::from_bytes(&[0; CORR_TICKET_LEN + 1]), None);
    }

    #[test]
    fn fallback_inputs_are_fixed_by_beacon_miner_and_nonce() {
        let (a, b) = fallback_inputs(&[1; 32], &[2; 32], 9, 128);
        assert_eq!((a.clone(), b.clone()), fallback_inputs(&[1; 32], &[2; 32], 9, 128));
        assert!(a.iter().chain(&b).all(|v| (-64..=63).contains(v)));
        assert_ne!(a, fallback_inputs(&[1; 32], &[2; 32], 10, 128).0);
        assert_ne!(a, fallback_inputs(&[1; 32], &[3; 32], 9, 128).0);
        // A seek into the stream gives the same bytes as reading up to them.
        let key = crate::ticket::fallback_key(&[1; 32], &[2; 32], 9);
        let row = crate::ticket::fallback_a_row(&key, 5, 0, 128);
        assert_eq!(crate::ticket::fallback_a_row(&key, 5, 70, 41), row[70..111]);
        assert_eq!(&a[5 * 128..6 * 128], &row[..]);
        assert_eq!(layer_target(1 << 40, &params()), (1u64 << 40) * 160 / 128);
        // Limbs round-trip, low limbs stay in [−64, 63].
        for v in [-16288, -8224, -129, -65, -64, -1, 0, 63, 64, 127, 128, 2080, 16288] {
            let (hi, lo) = limbs(v);
            assert_eq!(128 * hi + lo, v);
            assert!((-64..=63).contains(&lo) && (-127..=127).contains(&hi));
        }
    }

    #[test]
    fn fallback_main_tickets_are_small_and_regenerated() {
        let p = params();
        let job = MinerJob::fallback(p, [3; 32], [4; 32], 7);
        let t = job.ticket(4, 1, 2);
        let bytes = t.to_bytes();
        assert_eq!(bytes.len(), 156, "no blocks or paths");
        let back = Ticket::from_bytes(&bytes, &p).unwrap();
        let (ap, bp) = job.noisy_inputs();
        assert_eq!(verify(&back, &p, u64::MAX), Ok(crate::mine_cpu::slice_score(&ap, &bp, &job.seed, &p, 4, 1, 2)));
        // Claiming another miner's fallback inputs fails: the ids don't match.
        let stolen = Ticket { miner: [5; 32], ..back };
        assert_eq!(verify(&stolen, &p, u64::MAX), Err(VerifyError::BadOpeningA));
    }
}
