//! Low-rank noise E = E_L·E_R (on A) and F = F_L·F_R (on B), derived from the seed.
//!
//! Outer factors E_L (n×s) and F_R (s×n) are dense with entries in [−32, 31]. Inner factors
//! E_R (s×n) and F_L (n×s) are sparse: one +1 and one −1 per column (resp. row), so every
//! noise entry is a difference of two dense entries and lies in [−63, 63].
//!
//! Keeping the *outer* factors dense matters: if the factor next to the output were sparse,
//! an all-zero-input miner could compute slices from tiny factored pieces (see M0 attack D).

use crate::hash::{u32_stream, xof, Hash32};
use crate::params::{NoiseKind, SliceParams};
use rayon::prelude::*;

/// Positions of the +1 and −1 for each of the r columns (E_R) or rows (F_L) in a chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkMap {
    pub plus: Vec<u16>,
    pub minus: Vec<u16>,
}

fn noise_value(byte: u8) -> i8 {
    (byte & 63) as i8 - 32
}

fn dense_vector(seed: &Hash32, label: &[u8], index: usize, s: usize) -> Vec<i8> {
    let mut bytes = vec![0u8; s];
    xof(seed, label, index as u64, &mut bytes);
    bytes.into_iter().map(noise_value).collect()
}

/// Row x of E_L.
pub fn el_row(seed: &Hash32, s: usize, x: usize) -> Vec<i8> {
    dense_vector(seed, b"EL", x, s)
}

/// Column y of F_R.
pub fn fr_col(seed: &Hash32, s: usize, y: usize) -> Vec<i8> {
    dense_vector(seed, b"FR", y, s)
}

pub(crate) fn permutation(seed: &Hash32, label: &[u8], index: usize, s: usize) -> Vec<u16> {
    let rnd = u32_stream(seed, label, index as u64, s);
    let mut perm: Vec<u16> = (0..s as u16).collect();
    for i in (1..s).rev() {
        let j = (rnd[i] as usize) % (i + 1);
        perm.swap(i, j);
    }
    perm
}

fn random_sparse_map(seed: &Hash32, label: &[u8], p: &SliceParams, chunk: usize) -> ChunkMap {
    let (plus, minus) = (0..p.r)
        .map(|c| {
            let global = chunk * p.r + c;
            let v = u32_stream(seed, label, global as u64, 2);
            let a = (v[0] as usize % p.s) as u16;
            let mut b = (v[1] as usize % p.s) as u16;
            if a == b {
                b = ((b as usize + 1) % p.s) as u16;
            }
            (a, b)
        })
        .unzip();
    ChunkMap { plus, minus }
}

fn chunk_map(seed: &Hash32, labels: (&[u8], &[u8]), p: &SliceParams, chunk: usize) -> ChunkMap {
    let (perm_label, rand_label) = labels;
    match p.noise {
        NoiseKind::RandomSparse => random_sparse_map(seed, rand_label, p, chunk),
        NoiseKind::PermCycle => {
            let perm = permutation(seed, perm_label, chunk, p.s);
            ChunkMap {
                plus: (0..p.r).map(|c| perm[c]).collect(),
                minus: (0..p.r).map(|c| perm[(c + 1) % p.r]).collect(),
            }
        }
        NoiseKind::PermPath => {
            let perm = permutation(seed, perm_label, chunk, p.s);
            ChunkMap {
                plus: (0..p.r).map(|c| perm[c]).collect(),
                minus: (0..p.r).map(|c| perm[c + 1]).collect(),
            }
        }
    }
}

/// E_R columns for chunk `chunk` (which rows of E_L feed each column of A's noise).
pub fn er_chunk(seed: &Hash32, p: &SliceParams, chunk: usize) -> ChunkMap {
    chunk_map(seed, (b"PE", b"RE"), p, chunk)
}

/// F_L rows for chunk `chunk` (which rows of F_R feed each row of B's noise).
pub fn fl_chunk(seed: &Hash32, p: &SliceParams, chunk: usize) -> ChunkMap {
    chunk_map(seed, (b"PF", b"RF"), p, chunk)
}

/// All noise factors for a full multiply, as the miner needs them.
pub struct NoiseFactors {
    /// E_L, row-major n×s.
    pub el: Vec<i8>,
    /// F_R transposed: column y of F_R is `fr_t[y*s..(y+1)*s]`.
    pub fr_t: Vec<i8>,
    /// For each column c of A: rows of E_L added (+) and subtracted (−).
    pub e_plus: Vec<u16>,
    pub e_minus: Vec<u16>,
    /// For each row c of B: rows of F_R added (+) and subtracted (−).
    pub f_plus: Vec<u16>,
    pub f_minus: Vec<u16>,
}

pub fn full_noise(seed: &Hash32, p: &SliceParams) -> NoiseFactors {
    let el: Vec<i8> = (0..p.n).into_par_iter().flat_map_iter(|x| el_row(seed, p.s, x)).collect();
    let fr_t: Vec<i8> = (0..p.n).into_par_iter().flat_map_iter(|y| fr_col(seed, p.s, y)).collect();
    let e_maps: Vec<ChunkMap> = (0..p.chunks()).into_par_iter().map(|l| er_chunk(seed, p, l)).collect();
    let f_maps: Vec<ChunkMap> = (0..p.chunks()).into_par_iter().map(|l| fl_chunk(seed, p, l)).collect();
    let flatten = |maps: &[ChunkMap], pick: fn(&ChunkMap) -> &Vec<u16>| -> Vec<u16> {
        maps.iter().flat_map(|m| pick(m).iter().copied()).collect()
    };
    NoiseFactors {
        el,
        fr_t,
        e_plus: flatten(&e_maps, |m| &m.plus),
        e_minus: flatten(&e_maps, |m| &m.minus),
        f_plus: flatten(&f_maps, |m| &m.plus),
        f_minus: flatten(&f_maps, |m| &m.minus),
    }
}

/// A' = A + E for a full row-major n×n matrix.
pub fn apply_noise_a(a: &[i8], nf: &NoiseFactors, p: &SliceParams) -> Vec<i8> {
    let (n, s) = (p.n, p.s);
    a.par_chunks_exact(n)
        .enumerate()
        .flat_map_iter(|(x, row)| {
            let el = &nf.el[x * s..(x + 1) * s];
            row.iter().enumerate().map(move |(c, &v)| {
                v + el[nf.e_plus[c] as usize] - el[nf.e_minus[c] as usize]
            })
        })
        .collect()
}

/// B' = B + F for a full row-major n×n matrix.
pub fn apply_noise_b(b: &[i8], nf: &NoiseFactors, p: &SliceParams) -> Vec<i8> {
    let (n, s) = (p.n, p.s);
    b.par_chunks_exact(n)
        .enumerate()
        .flat_map_iter(|(c, row)| {
            let (fp, fm) = (nf.f_plus[c] as usize, nf.f_minus[c] as usize);
            row.iter().enumerate().map(move |(y, &v)| {
                let col = &nf.fr_t[y * s..(y + 1) * s];
                v + col[fp] - col[fm]
            })
        })
        .collect()
}

/// A' block (t×r) for row block `bi`, chunk `l`, from the raw A block. Verifier path.
pub fn a_prime_block(a_block: &[i8], seed: &Hash32, p: &SliceParams, bi: usize, l: usize) -> Vec<i8> {
    let map = er_chunk(seed, p, l);
    (0..p.t)
        .flat_map(|x| {
            let el = el_row(seed, p.s, bi * p.t + x);
            let row = &a_block[x * p.r..(x + 1) * p.r];
            row.iter()
                .enumerate()
                .map(|(c, &v)| v + el[map.plus[c] as usize] - el[map.minus[c] as usize])
                .collect::<Vec<i8>>()
        })
        .collect()
}

/// B' block (r×t) for chunk `l`, column block `bj`, from the raw B block. Verifier path.
pub fn b_prime_block(b_block: &[i8], seed: &Hash32, p: &SliceParams, l: usize, bj: usize) -> Vec<i8> {
    let map = fl_chunk(seed, p, l);
    let cols: Vec<Vec<i8>> = (0..p.t).map(|y| fr_col(seed, p.s, bj * p.t + y)).collect();
    (0..p.r)
        .flat_map(|c| {
            let (fp, fm) = (map.plus[c] as usize, map.minus[c] as usize);
            let row = &b_block[c * p.t..(c + 1) * p.t];
            row.iter()
                .enumerate()
                .map(|(y, &v)| v + cols[y][fp] - cols[y][fm])
                .collect::<Vec<i8>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(noise: NoiseKind, s: usize) -> SliceParams {
        SliceParams { n: 512, t: 64, r: 128, s, noise }
    }

    #[test]
    fn noise_stays_in_i8_range_and_maps_are_valid() {
        let seed = [7u8; 32];
        for (kind, s) in [(NoiseKind::RandomSparse, 128), (NoiseKind::PermCycle, 128), (NoiseKind::PermPath, 129)] {
            let p = params(kind, s);
            p.validate().unwrap();
            for l in 0..p.chunks() {
                let m = er_chunk(&seed, &p, l);
                assert!(m.plus.iter().zip(&m.minus).all(|(a, b)| a != b && (*a as usize) < s && (*b as usize) < s));
            }
            let row = el_row(&seed, s, 3);
            assert!(row.iter().all(|v| (-32..=31).contains(v)));
        }
    }

    #[test]
    fn block_path_matches_full_path() {
        let seed = [9u8; 32];
        let p = params(NoiseKind::PermPath, 129);
        let a: Vec<i8> = (0..p.n * p.n).map(|i| ((i * 31 + 7) % 128) as i8 - 64).collect();
        let b: Vec<i8> = (0..p.n * p.n).map(|i| ((i * 17 + 3) % 128) as i8 - 64).collect();
        let nf = full_noise(&seed, &p);
        let ap = apply_noise_a(&a, &nf, &p);
        let bp = apply_noise_b(&b, &nf, &p);
        let (bi, l, bj) = (2, 3, 5);
        let a_block: Vec<i8> = (0..p.t)
            .flat_map(|x| a[(bi * p.t + x) * p.n + l * p.r..(bi * p.t + x) * p.n + (l + 1) * p.r].to_vec())
            .collect();
        let b_block: Vec<i8> = (0..p.r)
            .flat_map(|c| b[(l * p.r + c) * p.n + bj * p.t..(l * p.r + c) * p.n + (bj + 1) * p.t].to_vec())
            .collect();
        let want_a: Vec<i8> = (0..p.t)
            .flat_map(|x| ap[(bi * p.t + x) * p.n + l * p.r..(bi * p.t + x) * p.n + (l + 1) * p.r].to_vec())
            .collect();
        let want_b: Vec<i8> = (0..p.r)
            .flat_map(|c| bp[(l * p.r + c) * p.n + bj * p.t..(l * p.r + c) * p.n + (bj + 1) * p.t].to_vec())
            .collect();
        assert_eq!(a_prime_block(&a_block, &seed, &p, bi, l), want_a);
        assert_eq!(b_prime_block(&b_block, &seed, &p, l, bj), want_b);
    }
}
