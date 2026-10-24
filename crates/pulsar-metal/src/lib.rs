//! Metal host code for the slice-ticket miner.

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, FunctionConstantValues, MTLDataType,
    MTLResourceOptions, MTLSize,
};
use pulsar_core::ticket::MinerJob;
use pulsar_core::SliceParams;
use std::ffi::c_void;
use std::time::{Duration, Instant};

const SHADER: &str = include_str!("../shaders/slice.metal");
const THREADS: u64 = 128;
const BLOCK: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
struct Dims {
    n: u32,
    t: u32,
    r: u32,
    s: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fuse {
    k: u32,
    flush: u32,
    /// 0: one unticketed correction. Otherwise s: the depth of each ticketed limb layer of
    /// Construction T.
    layer: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Rect {
    m: u32,
    k: u32,
    n: u32,
    sp: u32,
}

pub struct GpuMiner {
    device: Device,
    queue: CommandQueue,
    noise_a: ComputePipelineState,
    noise_b: ComputePipelineState,
    mine: ComputePipelineState,
    /// `mine` specialized for Construction T (function constant TELESCOPED).
    mine_tele: ComputePipelineState,
    gemm: ComputePipelineState,
    gather_right: ComputePipelineState,
    gather_left: ComputePipelineState,
    widen_left: ComputePipelineState,
    widen_right: ComputePipelineState,
    pi_left: ComputePipelineState,
    pi_right: ComputePipelineState,
    limbs_left: ComputePipelineState,
    limbs_right: ComputePipelineState,
}

/// Output of mining one job on the GPU.
pub struct GpuRun {
    /// Scores laid out [i][j][l], same order as `pulsar_core::mine_cpu::all_scores`.
    pub scores: Vec<u64>,
    /// A'·B' (or A·B after noise removal) as exact i32 when requested.
    pub product: Option<Vec<i32>>,
    pub noise_time: Duration,
    /// Scoring every slice, and for the useful product also subtracting L·R in the same
    /// kernel before the one write of C.
    pub mine_time: Duration,
    /// Building the correction factors L and R on the GPU (zero unless the useful product
    /// was asked for).
    pub correction_prep_time: Duration,
    /// Part of `correction_prep_time` spent on the CPU: inverse index lists, and for the
    /// telescoped modes also committing X_A and Y_B to draw the second seed and Π.
    pub correction_cpu_time: Duration,
    /// Telescoped modes: scores of the correction layers, laid out [i][j][layer], and the
    /// second seed they hash under.
    pub correction_scores: Vec<u64>,
    pub seed2: Option<[u8; 32]>,
}

/// What the miner should produce besides tickets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Output {
    /// Tickets only: pure mining, no useful result kept.
    TicketsOnly,
    /// Tickets and the noisy product A'·B'.
    NoisyProduct,
    /// Tickets and the useful product A·B (noise removed).
    UsefulProduct,
    /// Construction T: the correction is four more ticketed int8 limb layers and A·B is the
    /// accumulator. Needs s to be a multiple of 32.
    Telescoped,
    /// Construction T without the last correction layer: what a miner that already knows its
    /// product (A = 0) does, deriving that layer for free. Timing only.
    TelescopedSkipLast,
}

fn dims(p: &SliceParams) -> Dims {
    Dims { n: p.n as u32, t: p.t as u32, r: p.r as u32, s: p.s as u32 }
}

/// CSR inverse of a ±1 sparse factor: for each noise row q, the signed indices (c+1 for
/// the +1 entry, −(c+1) for the −1 entry) of the columns or rows that touch it.
fn inverse_lists(plus: &[u16], minus: &[u16], rows: usize) -> (Vec<u32>, Vec<i32>) {
    let mut buckets: Vec<Vec<i32>> = vec![Vec::new(); rows];
    for (c, (&p, &m)) in plus.iter().zip(minus).enumerate() {
        buckets[p as usize].push(c as i32 + 1);
        buckets[m as usize].push(-(c as i32 + 1));
    }
    let off = std::iter::once(0u32)
        .chain(buckets.iter().scan(0u32, |acc, b| {
            *acc += b.len() as u32;
            Some(*acc)
        }))
        .collect();
    (off, buckets.concat())
}

fn round_up(v: usize, m: usize) -> usize {
    v.div_ceil(m) * m
}

impl GpuMiner {
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        let library = device.new_library_with_source(SHADER, &CompileOptions::new())?;
        let specialized = |name: &str, telescoped: bool| -> Result<ComputePipelineState, String> {
            let constants = FunctionConstantValues::new();
            constants.set_constant_value_at_index(&telescoped as *const bool as *const c_void, MTLDataType::Bool, 0);
            let f = library.get_function(name, Some(constants))?;
            device.new_compute_pipeline_state_with_function(&f)
        };
        let pipeline = |name: &str| specialized(name, false);
        Ok(Self {
            noise_a: pipeline("apply_noise_a")?,
            noise_b: pipeline("apply_noise_b")?,
            mine: pipeline("mine")?,
            mine_tele: specialized("mine", true)?,
            gemm: pipeline("gemm")?,
            gather_right: pipeline("gather_right")?,
            gather_left: pipeline("gather_left")?,
            widen_left: pipeline("widen_left")?,
            widen_right: pipeline("widen_right")?,
            pi_left: pipeline("pi_left")?,
            pi_right: pipeline("pi_right")?,
            limbs_left: pipeline("limbs_left")?,
            limbs_right: pipeline("limbs_right")?,
            queue: device.new_command_queue(),
            device,
        })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    fn buffer_from<T>(&self, data: &[T]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const c_void,
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn buffer(&self, bytes: usize) -> Buffer {
        self.device.new_buffer(bytes.max(4) as u64, MTLResourceOptions::StorageModeShared)
    }

    fn check(p: &SliceParams) -> Result<(), String> {
        p.validate()?;
        if p.t != BLOCK || p.r % 32 != 0 || p.r > 256 {
            return Err(format!("GPU kernel needs t = 64, r a multiple of 32 and r ≤ 256 (exact f32), got {p:?}"));
        }
        Ok(())
    }

    /// Run `encode` in one command buffer and wait; returns wall time.
    fn run(&self, encode: impl FnOnce(&metal::ComputeCommandEncoderRef)) -> Duration {
        let t0 = Instant::now();
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        encode(enc);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        t0.elapsed()
    }

    /// Apply noise and score every slice of `job`, producing `output` alongside.
    pub fn mine_job(&self, job: &MinerJob, output: Output) -> Result<GpuRun, String> {
        let p = &job.params;
        Self::check(p)?;
        let n = p.n;
        let d = dims(p);
        let a = self.buffer_from(&job.a);
        let b = self.buffer_from(&job.b);
        let el = self.buffer_from(&job.noise.el);
        let fr = self.buffer_from(&job.noise.fr_t);
        let (ep, em) = (self.buffer_from(&job.noise.e_plus), self.buffer_from(&job.noise.e_minus));
        let (fp, fm) = (self.buffer_from(&job.noise.f_plus), self.buffer_from(&job.noise.f_minus));
        let ap = self.buffer(n * n);
        let bp = self.buffer(n * n);
        let slices = p.slices_per_gemm();
        let scores = self.buffer(slices * 8);
        let want_product = output != Output::TicketsOnly;
        let product = self.buffer(if want_product { n * n * 4 } else { 4 });
        let seed_words: Vec<u32> =
            job.seed.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let write_c: u32 = want_product as u32;

        let noise_time = self.run(|enc| {
            let grid = MTLSize::new(n as u64 / 16, n as u64 / 16, 1);
            for (pso, src, fac, plus, minus, dst) in
                [(&self.noise_a, &a, &el, &ep, &em, &ap), (&self.noise_b, &b, &fr, &fp, &fm, &bp)]
            {
                enc.set_compute_pipeline_state(pso);
                for (idx, buf) in [src, fac, plus, minus, dst].into_iter().enumerate() {
                    enc.set_buffer(idx as u64, Some(buf), 0);
                }
                enc.set_bytes(5, std::mem::size_of::<Dims>() as u64, &d as *const Dims as *const c_void);
                enc.dispatch_thread_groups(grid, MTLSize::new(16, 16, 1));
            }
        });

        let telescoped = matches!(output, Output::Telescoped | Output::TelescopedSkipLast);
        let (correction, correction_prep_time, correction_cpu_time, seed2) = if output == Output::UsefulProduct || telescoped {
            let (l, r, mut fuse, prep, cpu, seed2) = self.correction(job, &a, &bp, telescoped)?;
            if output == Output::TelescopedSkipLast {
                fuse.k -= fuse.layer;
            }
            (Some((l, r, fuse)), prep, cpu, seed2)
        } else {
            (None, Duration::ZERO, Duration::ZERO, None)
        };
        let seed2_words: Vec<u32> = seed2.unwrap_or([0; 32]).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let nb = n / BLOCK;
        let nl = pulsar_core::telescoped::LAYERS as usize;
        let cscores = self.buffer(if telescoped { nb * nb * nl * 8 } else { 8 });
        let unused = self.buffer(16);
        let off = Fuse { k: 0, flush: 1, layer: 0 };
        // Telescoped, the correction comes as int8 limbs and binds where the specialized kernel
        // reads it; the int16 slots then get the placeholder, and the other way round.
        let (l_buf, r_buf, l8_buf, r8_buf, fuse) = match &correction {
            Some((l, r, f)) if telescoped => (&unused, &unused, l, r, *f),
            Some((l, r, f)) => (l, r, &unused, &unused, *f),
            None => (&unused, &unused, &unused, &unused, off),
        };

        let mine_time = self.run(|enc| {
            enc.set_compute_pipeline_state(if telescoped { &self.mine_tele } else { &self.mine });
            enc.set_buffer(0, Some(&ap), 0);
            enc.set_buffer(1, Some(&bp), 0);
            enc.set_buffer(2, Some(&scores), 0);
            enc.set_buffer(3, Some(&product), 0);
            enc.set_bytes(4, std::mem::size_of::<Dims>() as u64, &d as *const Dims as *const c_void);
            enc.set_bytes(5, 32, seed_words.as_ptr() as *const c_void);
            enc.set_bytes(6, 4, &write_c as *const u32 as *const c_void);
            enc.set_buffer(7, Some(l_buf), 0);
            enc.set_buffer(8, Some(r_buf), 0);
            enc.set_bytes(9, std::mem::size_of::<Fuse>() as u64, &fuse as *const Fuse as *const c_void);
            enc.set_bytes(10, 32, seed2_words.as_ptr() as *const c_void);
            enc.set_buffer(11, Some(&cscores), 0);
            enc.set_buffer(12, Some(l8_buf), 0);
            enc.set_buffer(13, Some(r8_buf), 0);
            let nb = (n / BLOCK) as u64;
            enc.dispatch_thread_groups(MTLSize::new(nb, nb, 1), MTLSize::new(THREADS, 1, 1));
        });

        let score_words = unsafe { std::slice::from_raw_parts(scores.contents() as *const u32, slices * 2) };
        let scores_out = score_words.chunks_exact(2).map(|w| (w[0] as u64) | ((w[1] as u64) << 32)).collect();
        let product_out = want_product.then(|| unsafe {
            std::slice::from_raw_parts(product.contents() as *const i32, n * n).to_vec()
        });
        let correction_scores = if output == Output::Telescoped {
            let w = unsafe { std::slice::from_raw_parts(cscores.contents() as *const u32, nb * nb * nl * 2) };
            w.chunks_exact(2).map(|w| (w[0] as u64) | ((w[1] as u64) << 32)).collect()
        } else {
            Vec::new()
        };
        Ok(GpuRun { scores: scores_out, product: product_out, noise_time, mine_time, correction_prep_time, correction_cpu_time, correction_scores, seed2 })
    }

    /// Build L = [A·F_L | E_L] (n × k) and R = [F_R ; E_R·B'] (k × n) on the GPU, so that
    /// A·B = A'·B' − L·R, with k = 2s rounded up to 32. Also picks how many 32-wide K steps
    /// the kernel may sum in float before moving to int32, from this job's actual bounds,
    /// so the correction is exact for any input in range, not just typical ones.
    #[allow(clippy::type_complexity)]
    fn correction(&self, job: &MinerJob, a: &Buffer, bp: &Buffer, telescoped: bool) -> Result<(Buffer, Buffer, Fuse, Duration, Duration, Option<[u8; 32]>), String> {
        let p = &job.params;
        let (n, s) = (p.n, p.s);
        if telescoped && s % 32 != 0 {
            return Err(format!("telescoped layers need s a multiple of 32, got {s}"));
        }
        let k = round_up(2 * s, 32);
        let t0 = Instant::now();
        let (f_off, f_idx) = inverse_lists(&job.noise.f_plus, &job.noise.f_minus, s);
        let (e_off, e_idx) = inverse_lists(&job.noise.e_plus, &job.noise.e_minus, s);
        let widest = |off: &[u32]| off.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0) as u64;
        // |A| ≤ 64 and |B'| ≤ 128 (i8), dense noise factors |·| ≤ 32; telescoped, Π adds one
        // more noise entry (≤ 32) to every X₁ and W₂ entry.
        let pi_term = if telescoped { 32 } else { 0 };
        let max_term = 32 * (64 * widest(&f_off) + pi_term).max(128 * widest(&e_off) + pi_term);
        let flush = ((1u64 << 24) / (max_term.max(1) * 32)) as u32;
        // L and R hold int16: |A·F_L| ≤ 64·deg and |E_R·B'| ≤ 128·deg, plus Π's one entry.
        let widest_operand = (64 * widest(&f_off)).max(128 * widest(&e_off)) + pi_term;
        if widest_operand > i16::MAX as u64 {
            return Err(format!("correction operands up to {widest_operand} don't fit int16"));
        }
        // Telescoped, the limbs must be int8 and each layer exact in float32 on its own: a high
        // limb is at most (|v| + 64) / 128, and it meets noise entries of at most 32.
        let high = (widest_operand + 64) / 128;
        if telescoped && (high > 127 || 32 * high.max(64) * s as u64 >= 1 << 24) {
            return Err(format!("correction operands up to {widest_operand} don't split into exact int8 limbs"));
        }
        if flush == 0 {
            return Err(format!("correction terms up to {max_term} can't be summed exactly in float32"));
        }
        // Inputs are bound before the seed exists, so Π comes from the seed alone and the
        // whole correction runs in one command buffer, with no readback.
        let seed2 = telescoped.then(|| pulsar_core::telescoped::derive_seed2(&job.seed));
        let pi = seed2.map(|s2| pulsar_core::telescoped::pi_permutation(&s2, s)).unwrap_or_default();
        let mut inv = vec![0u16; pi.len()];
        pi.iter().enumerate().for_each(|(q, &v)| inv[v as usize] = q as u16);
        let cpu_time = t0.elapsed();
        let (f_off_b, f_idx_b) = (self.buffer_from(&f_off), self.buffer_from(&f_idx));
        let (e_off_b, e_idx_b) = (self.buffer_from(&e_off), self.buffer_from(&e_idx));
        let (el_b, frt_b) = (self.buffer_from(&job.noise.el), self.buffer_from(&job.noise.fr_t));
        let pi_bufs = telescoped.then(|| (self.buffer_from(&pi), self.buffer_from(&inv)));
        let l = self.buffer(n * k * 2);
        let r = self.buffer(k * n * 2);
        let limbs = telescoped.then(|| (self.buffer(n * 4 * s), self.buffer(4 * s * n)));
        let rect = Rect { m: n as u32, k: s as u32, n: n as u32, sp: k as u32 };
        let rect_ptr = &rect as *const Rect as *const c_void;
        let rect_len = std::mem::size_of::<Rect>() as u64;
        self.run(|enc| {
            enc.set_compute_pipeline_state(&self.gather_right);
            for (idx, buf) in [a, &f_off_b, &f_idx_b, &l].into_iter().enumerate() {
                enc.set_buffer(idx as u64, Some(buf), 0);
            }
            enc.set_bytes(4, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new((s as u64).div_ceil(32), n as u64 / 8, 1), MTLSize::new(32, 8, 1));
            enc.set_compute_pipeline_state(&self.gather_left);
            for (idx, buf) in [bp, &e_off_b, &e_idx_b].into_iter().enumerate() {
                enc.set_buffer(idx as u64, Some(buf), 0);
            }
            enc.set_buffer(3, Some(&r), (s * n * 2) as u64);
            enc.set_bytes(4, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new(n as u64 / 64, (s as u64).div_ceil(4), 1), MTLSize::new(64, 4, 1));
            enc.set_compute_pipeline_state(&self.widen_left);
            enc.set_buffer(0, Some(&el_b), 0);
            enc.set_buffer(1, Some(&l), 0);
            enc.set_bytes(2, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new(((k - s) as u64).div_ceil(32), n as u64 / 8, 1), MTLSize::new(32, 8, 1));
            enc.set_compute_pipeline_state(&self.widen_right);
            enc.set_buffer(0, Some(&frt_b), 0);
            enc.set_buffer(1, Some(&r), 0);
            enc.set_bytes(2, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new(n as u64 / 64, (k as u64).div_ceil(4), 1), MTLSize::new(64, 4, 1));
            let Some((pi_b, inv_b)) = &pi_bufs else { return };
            enc.set_compute_pipeline_state(&self.pi_left);
            for (idx, buf) in [&el_b, pi_b, &l].into_iter().enumerate() {
                enc.set_buffer(idx as u64, Some(buf), 0);
            }
            enc.set_bytes(3, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new((s as u64).div_ceil(32), n as u64 / 8, 1), MTLSize::new(32, 8, 1));
            enc.set_compute_pipeline_state(&self.pi_right);
            for (idx, buf) in [&frt_b, inv_b, &r].into_iter().enumerate() {
                enc.set_buffer(idx as u64, Some(buf), 0);
            }
            enc.set_bytes(3, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new(n as u64 / 64, (s as u64).div_ceil(4), 1), MTLSize::new(64, 4, 1));
            let Some((l8, r8)) = &limbs else { return };
            enc.set_compute_pipeline_state(&self.limbs_left);
            enc.set_buffer(0, Some(&l), 0);
            enc.set_buffer(1, Some(l8), 0);
            enc.set_bytes(2, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new((s as u64).div_ceil(32), n as u64 / 8, 1), MTLSize::new(32, 8, 1));
            enc.set_compute_pipeline_state(&self.limbs_right);
            enc.set_buffer(0, Some(&r), 0);
            enc.set_buffer(1, Some(r8), 0);
            enc.set_bytes(2, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new(n as u64 / 64, (s as u64).div_ceil(4), 1), MTLSize::new(64, 4, 1));
        });
        match limbs {
            Some((l8, r8)) => Ok((l8, r8, Fuse { k: 4 * s as u32, flush, layer: s as u32 }, t0.elapsed(), cpu_time, seed2)),
            None => Ok((l, r, Fuse { k: k as u32, flush, layer: 0 }, t0.elapsed(), cpu_time, seed2)),
        }
    }

    /// Plain float32 GEMM of two i8 matrices with the same tiling: the useful-work baseline.
    pub fn gemm_time(&self, a: &[i8], b: &[i8], n: usize) -> Result<Duration, String> {
        if n % BLOCK != 0 {
            return Err("n must be a multiple of 64".into());
        }
        let d = Dims { n: n as u32, t: 64, r: 32, s: 2 };
        let (ab, bb, cb) = (self.buffer_from(a), self.buffer_from(b), self.buffer(n * n * 4));
        Ok(self.run(|enc| {
            enc.set_compute_pipeline_state(&self.gemm);
            enc.set_buffer(0, Some(&ab), 0);
            enc.set_buffer(1, Some(&bb), 0);
            enc.set_buffer(2, Some(&cb), 0);
            enc.set_bytes(3, std::mem::size_of::<Dims>() as u64, &d as *const Dims as *const c_void);
            let nb = (n / BLOCK) as u64;
            enc.dispatch_thread_groups(MTLSize::new(nb, nb, 1), MTLSize::new(THREADS, 1, 1));
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_core::matrix::sample_matrix;
    use pulsar_core::mine_cpu::all_scores;
    use pulsar_core::NoiseKind;

    fn job() -> MinerJob {
        let p = SliceParams { n: 512, t: 64, r: 256, s: 257, noise: NoiseKind::PermPath };
        MinerJob::new(p, [3; 32], [4; 32], sample_matrix(512, 11), sample_matrix(512, 12))
    }

    #[test]
    fn gpu_scores_and_noisy_product_match_cpu_exactly() {
        let miner = GpuMiner::new().expect("metal device");
        let job = job();
        let run = miner.mine_job(&job, Output::NoisyProduct).unwrap();
        let (ap, bp) = job.noisy_inputs();
        assert_eq!(run.scores, all_scores(&ap, &bp, &job.seed, &job.params));
        let product = run.product.unwrap();
        for (x, y) in [(0usize, 0usize), (17, 300), (511, 511), (256, 3), (100, 64)] {
            let want: i32 = (0..512).map(|k| ap[x * 512 + k] as i32 * bp[k * 512 + y] as i32).sum();
            assert_eq!(product[x * 512 + y], want, "product mismatch at ({x},{y})");
        }
    }

    #[test]
    fn extreme_inputs_still_give_the_exact_useful_product() {
        // Constant extremes push every correction term toward its bound, where float32
        // sums would round without the int32 flushes.
        let miner = GpuMiner::new().expect("metal device");
        let p = SliceParams { n: 1024, t: 64, r: 256, s: 257, noise: NoiseKind::PermPath };
        let (a, b) = (vec![-64i8; 1024 * 1024], vec![63i8; 1024 * 1024]);
        let job = MinerJob::new(p, [7; 32], [8; 32], a, b);
        let ab = miner.mine_job(&job, Output::UsefulProduct).unwrap().product.unwrap();
        assert!(ab.iter().all(|v| *v == -64 * 63 * 1024), "every entry of A·B is −64·63·n");
    }

    #[test]
    fn noise_removal_recovers_the_useful_product_exactly() {
        let miner = GpuMiner::new().expect("metal device");
        let job = job();
        let run = miner.mine_job(&job, Output::UsefulProduct).unwrap();
        let ab = run.product.unwrap();
        for x in 0..512 {
            for y in [0usize, 1, 63, 64, 200, 511] {
                let want: i32 = (0..512).map(|k| job.a[x * 512 + k] as i32 * job.b[k * 512 + y] as i32).sum();
                assert_eq!(ab[x * 512 + y], want, "A·B mismatch at ({x},{y})");
            }
        }
    }

    #[test]
    fn telescoped_layers_match_the_cpu_reference_and_sum_to_a_b() {
        // Construction T: every multiply-add is ticketed, and A·B is the accumulator.
        let miner = GpuMiner::new().expect("metal device");
        let p = SliceParams { n: 512, t: 64, r: 128, s: 160, noise: NoiseKind::PermPath };
        for (a, b) in [(sample_matrix(512, 1), sample_matrix(512, 2)), (vec![-64i8; 512 * 512], vec![63i8; 512 * 512])] {
            let job = MinerJob::new(p, [7; 32], [8; 32], a.clone(), b.clone());
            let run = miner.mine_job(&job, Output::Telescoped).unwrap();
            let tel = pulsar_core::telescoped::telescope(&job);
            assert_eq!(run.seed2, Some(tel.seed2), "second seed from the main seed");
            assert_eq!(run.correction_scores, pulsar_core::telescoped::correction_scores(&job, &tel));
            let (ap, bp) = job.noisy_inputs();
            assert_eq!(run.scores, all_scores(&ap, &bp, &job.seed, &p));
            let ab = run.product.unwrap();
            for x in [0usize, 63, 64, 300, 511] {
                for y in [0usize, 1, 64, 200, 511] {
                    let want: i32 = (0..512).map(|k| a[x * 512 + k] as i32 * b[k * 512 + y] as i32).sum();
                    assert_eq!(ab[x * 512 + y], want, "A·B mismatch at ({x},{y})");
                }
            }
        }
    }
}
