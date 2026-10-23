//! Metal host code for the slice-ticket miner.

use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize,
};
use pulsar_core::ticket::MinerJob;
use pulsar_core::SliceParams;
use rayon::prelude::*;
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
    gemm: ComputePipelineState,
    gather_right: ComputePipelineState,
    gather_left: ComputePipelineState,
    gemm_sub: ComputePipelineState,
}

/// Output of mining one job on the GPU.
pub struct GpuRun {
    /// Scores laid out [i][j][l], same order as `pulsar_core::mine_cpu::all_scores`.
    pub scores: Vec<u64>,
    /// A'·B' (or A·B after noise removal) as exact i32 when requested.
    pub product: Option<Vec<i32>>,
    pub noise_time: Duration,
    pub mine_time: Duration,
    /// Time to turn A'·B' back into A·B (zero unless noise removal ran).
    pub removal_time: Duration,
    /// Part of `removal_time` spent on the CPU laying out the dense factors as floats.
    pub removal_cpu_time: Duration,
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
        let pipeline = |name: &str| -> Result<ComputePipelineState, String> {
            let f = library.get_function(name, None)?;
            device.new_compute_pipeline_state_with_function(&f)
        };
        Ok(Self {
            noise_a: pipeline("apply_noise_a")?,
            noise_b: pipeline("apply_noise_b")?,
            mine: pipeline("mine")?,
            gemm: pipeline("gemm")?,
            gather_right: pipeline("gather_right")?,
            gather_left: pipeline("gather_left")?,
            gemm_sub: pipeline("gemm_sub")?,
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

        let mine_time = self.run(|enc| {
            enc.set_compute_pipeline_state(&self.mine);
            enc.set_buffer(0, Some(&ap), 0);
            enc.set_buffer(1, Some(&bp), 0);
            enc.set_buffer(2, Some(&scores), 0);
            enc.set_buffer(3, Some(&product), 0);
            enc.set_bytes(4, std::mem::size_of::<Dims>() as u64, &d as *const Dims as *const c_void);
            enc.set_bytes(5, 32, seed_words.as_ptr() as *const c_void);
            enc.set_bytes(6, 4, &write_c as *const u32 as *const c_void);
            let nb = (n / BLOCK) as u64;
            enc.dispatch_thread_groups(MTLSize::new(nb, nb, 1), MTLSize::new(THREADS, 1, 1));
        });

        let (removal_time, removal_cpu_time) = if output == Output::UsefulProduct {
            self.remove_noise(job, &a, &bp, &product)
        } else {
            (Duration::ZERO, Duration::ZERO)
        };

        let score_words = unsafe { std::slice::from_raw_parts(scores.contents() as *const u32, slices * 2) };
        let scores_out = score_words.chunks_exact(2).map(|w| (w[0] as u64) | ((w[1] as u64) << 32)).collect();
        let product_out = want_product.then(|| unsafe {
            std::slice::from_raw_parts(product.contents() as *const i32, n * n).to_vec()
        });
        Ok(GpuRun { scores: scores_out, product: product_out, noise_time, mine_time, removal_time, removal_cpu_time })
    }

    /// product (A'·B') ← product − (A·F_L)·F_R − E_L·(E_R·B'), leaving A·B.
    /// Includes the CPU time to lay the dense noise factors out as padded floats.
    fn remove_noise(&self, job: &MinerJob, a: &Buffer, bp: &Buffer, product: &Buffer) -> (Duration, Duration) {
        let p = &job.params;
        let (n, s) = (p.n, p.s);
        let sp = round_up(s, 32);
        let t0 = Instant::now();
        let el_f: Vec<f32> = (0..n)
            .into_par_iter()
            .flat_map_iter(|x| (0..sp).map(move |q| if q < s { job.noise.el[x * s + q] as f32 } else { 0.0 }))
            .collect();
        let fr_f: Vec<f32> = (0..sp)
            .into_par_iter()
            .flat_map_iter(|q| (0..n).map(move |y| if q < s { job.noise.fr_t[y * s + q] as f32 } else { 0.0 }))
            .collect();
        let (f_off, f_idx) = inverse_lists(&job.noise.f_plus, &job.noise.f_minus, sp);
        let (e_off, e_idx) = inverse_lists(&job.noise.e_plus, &job.noise.e_minus, sp);
        let cpu_time = t0.elapsed();
        let (f_off_b, f_idx_b) = (self.buffer_from(&f_off), self.buffer_from(&f_idx));
        let (e_off_b, e_idx_b) = (self.buffer_from(&e_off), self.buffer_from(&e_idx));
        let (el_b, fr_b) = (self.buffer_from(&el_f), self.buffer_from(&fr_f));
        let a_fl = self.buffer(n * sp * 4);
        let er_bp = self.buffer(sp * n * 4);
        let rect = Rect { m: n as u32, k: sp as u32, n: n as u32, sp: sp as u32 };
        let rect_ptr = &rect as *const Rect as *const c_void;
        let rect_len = std::mem::size_of::<Rect>() as u64;
        self.run(|enc| {
            enc.set_compute_pipeline_state(&self.gather_right);
            for (idx, buf) in [a, &f_off_b, &f_idx_b, &a_fl].into_iter().enumerate() {
                enc.set_buffer(idx as u64, Some(buf), 0);
            }
            enc.set_bytes(4, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new(sp as u64 / 32, n as u64 / 8, 1), MTLSize::new(32, 8, 1));
            enc.set_compute_pipeline_state(&self.gather_left);
            for (idx, buf) in [bp, &e_off_b, &e_idx_b, &er_bp].into_iter().enumerate() {
                enc.set_buffer(idx as u64, Some(buf), 0);
            }
            enc.set_bytes(4, rect_len, rect_ptr);
            enc.dispatch_thread_groups(MTLSize::new(n as u64 / 64, sp as u64 / 4, 1), MTLSize::new(64, 4, 1));
            let nb = (n / BLOCK) as u64;
            for (x, y) in [(&a_fl, &fr_b), (&el_b, &er_bp)] {
                enc.set_compute_pipeline_state(&self.gemm_sub);
                enc.set_buffer(0, Some(x), 0);
                enc.set_buffer(1, Some(y), 0);
                enc.set_buffer(2, Some(product), 0);
                enc.set_bytes(3, rect_len, rect_ptr);
                enc.dispatch_thread_groups(MTLSize::new(nb, nb, 1), MTLSize::new(THREADS, 1, 1));
            }
        });
        (t0.elapsed(), cpu_time)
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
}
