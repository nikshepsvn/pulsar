// Pulsar slice-ticket kernels for Apple GPUs.
//
// Inputs are i8 in [-127, 126]. A chunk product sums r <= 256 terms of at most 127^2, so
// every per-chunk partial stays below 2^23 and is exact in float32. That lets us use the
// float simdgroup matrix units for integer work without rounding.

#include <metal_stdlib>
using namespace metal;

struct Dims { uint n; uint t; uint r; uint s; };

// Accumulator arrays must stay in registers; dynamic indexing would spill them.
#define UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint BM = 64;
constant constexpr uint BN = 64;
constant constexpr uint BK = 32;
constant constexpr uint AS_STRIDE = BK + 4;   // padding keeps float4 stores aligned and spreads banks
constant constexpr uint BS_STRIDE = BN + 4;
constant constexpr uint THREADS = 128;
constant constexpr uint FOLD_KEY_A = 0x9E3779B9u;
constant constexpr uint FOLD_KEY_B = 0x85EBCA77u;

kernel void apply_noise_a(device const char* A [[buffer(0)]],
                          device const char* EL [[buffer(1)]],
                          device const ushort* ep [[buffer(2)]],
                          device const ushort* em [[buffer(3)]],
                          device char* Ap [[buffer(4)]],
                          constant Dims& d [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, x = gid.y;
    if (c >= d.n || x >= d.n) return;
    device const char* el = EL + x * d.s;
    int v = int(A[x * d.n + c]) + int(el[ep[c]]) - int(el[em[c]]);
    Ap[x * d.n + c] = char(v);
}

kernel void apply_noise_b(device const char* B [[buffer(0)]],
                          device const char* FRT [[buffer(1)]],
                          device const ushort* fp [[buffer(2)]],
                          device const ushort* fm [[buffer(3)]],
                          device char* Bp [[buffer(4)]],
                          constant Dims& d [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.x, c = gid.y;
    if (y >= d.n || c >= d.n) return;
    device const char* col = FRT + y * d.s;
    int v = int(B[c * d.n + y]) + int(col[fp[c]]) - int(col[fm[c]]);
    Bp[c * d.n + y] = char(v);
}

static inline uint fmix32(uint h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

// ---- BLAKE3, single 64-byte block, used as the ticket hash ----
constant uint IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                       0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
constant uchar MSG_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

static inline uint rotr(uint x, uint n) { return (x >> n) | (x << (32u - n)); }

static inline void g(thread uint* v, uint a, uint b, uint c, uint d, uint mx, uint my) {
    v[a] = v[a] + v[b] + mx; v[d] = rotr(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];      v[b] = rotr(v[b] ^ v[c], 12);
    v[a] = v[a] + v[b] + my; v[d] = rotr(v[d] ^ v[a], 8);
    v[c] = v[c] + v[d];      v[b] = rotr(v[b] ^ v[c], 7);
}

// First 8 bytes of BLAKE3(message) for a message of block_len <= 64 bytes in m[16].
static inline uint2 blake3_one_block(thread uint* m, uint block_len) {
    uint v[16] = {IV[0], IV[1], IV[2], IV[3], IV[4], IV[5], IV[6], IV[7],
                  IV[0], IV[1], IV[2], IV[3], 0u, 0u, block_len, 11u}; // CHUNK_START|CHUNK_END|ROOT
    for (int round = 0; round < 7; round++) {
        g(v, 0, 4, 8, 12, m[0], m[1]);   g(v, 1, 5, 9, 13, m[2], m[3]);
        g(v, 2, 6, 10, 14, m[4], m[5]);  g(v, 3, 7, 11, 15, m[6], m[7]);
        g(v, 0, 5, 10, 15, m[8], m[9]);  g(v, 1, 6, 11, 12, m[10], m[11]);
        g(v, 2, 7, 8, 13, m[12], m[13]); g(v, 3, 4, 9, 14, m[14], m[15]);
        if (round < 6) {
            uint tmp[16];
            for (int i = 0; i < 16; i++) tmp[i] = m[MSG_PERM[i]];
            for (int i = 0; i < 16; i++) m[i] = tmp[i];
        }
    }
    return uint2(v[0] ^ v[8], v[1] ^ v[9]);
}

// Lane -> (row, col) of the two elements a thread holds in an 8x8 simdgroup matrix.
static inline uint2 frag_coord(uint lane) {
    uint qid = lane / 4;
    uint row = (qid & 4) + ((lane / 2) % 4);
    uint col = (qid & 2) * 2 + (lane % 2) * 2;
    return uint2(row, col);
}

static inline void load_tiles(device const char* Ap, device const char* Bp, threadgroup float* As,
                              threadgroup float* Bs, uint n, uint bi, uint bj, uint k0, uint tid) {
    // A tile: 64 rows x 32 cols = 512 char4; B tile: 32 rows x 64 cols = 512 char4.
    for (uint e = tid; e < (BM * BK) / 4; e += THREADS) {
        uint rr = e / (BK / 4), cc = (e % (BK / 4)) * 4;
        char4 v = *(device const char4*)(Ap + (bi * BM + rr) * n + k0 + cc);
        *(threadgroup float4*)(As + rr * AS_STRIDE + cc) = float4(v);
    }
    for (uint e = tid; e < (BK * BN) / 4; e += THREADS) {
        uint rr = e / (BN / 4), cc = (e % (BN / 4)) * 4;
        char4 v = *(device const char4*)(Bp + (k0 + rr) * n + bj * BN + cc);
        *(threadgroup float4*)(Bs + rr * BS_STRIDE + cc) = float4(v);
    }
}

// Noise correction fused into `mine`: L = [A.F_L | E_L] (n x k) and R = [F_R ; E_R.B']
// (k x n), so A.B = A'.B' - L.R. `flush` is how many 32-wide K steps may accumulate in
// float before moving to int32: chosen on the host so every partial stays within 2^24.
// k: correction depth (0 = none). flush: 32-wide steps summed in float before int32.
// layer: the width s of each Construction T layer (0 when not telescoped).
struct Fuse { uint k; uint flush; uint layer; };

// Construction T (pulsar_core::telescoped): the correction is int8 limb layers of depth s,
// L8 = [hi(X1) | lo(X1) | E_L | E_L] (n x 4s) and R8 = [F_R ; F_R ; hi(W2) ; lo(W2)] (4s x n),
// weighted 128, 1, 128, 1. Specialized as its own pipeline: register allocation covers every
// path in a kernel, so the unticketed path's wide accumulator would otherwise cost occupancy.
constant bool TELESCOPED [[function_constant(0)]];

// One threadgroup = one 64x64 output block; it walks every chunk l, scoring each slice,
// and (optionally) keeps exact int32 totals so the noisy or the useful product comes out.
kernel void mine(device const char* Ap [[buffer(0)]],
                 device const char* Bp [[buffer(1)]],
                 device uint2* scores [[buffer(2)]],
                 device int* C [[buffer(3)]],
                 constant Dims& d [[buffer(4)]],
                 constant uint* seedw [[buffer(5)]],
                 constant uint& write_c [[buffer(6)]],
                 device const short* L [[buffer(7)]],
                 device const short* R [[buffer(8)]],
                 constant Fuse& fuse [[buffer(9)]],
                 constant uint* seed2w [[buffer(10)]],
                 device uint2* cscores [[buffer(11)]],
                 device const char* L8 [[buffer(12)]],
                 device const char* R8 [[buffer(13)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float As[BM * AS_STRIDE];
    threadgroup float Bs[BK * BS_STRIDE];
    threadgroup uint red[4][2];

    uint bi = tg.y, bj = tg.x;
    uint nb = d.n / BM, nc = d.n / d.r;
    uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;

    int tot[4][4][2];
    UNROLL for (uint x = 0; x < 4; x++) UNROLL for (uint y = 0; y < 4; y++) { tot[x][y][0] = 0; tot[x][y][1] = 0; }

    for (uint l = 0; l < nc; l++) {
        simdgroup_float8x8 acc[4][4];
        UNROLL for (uint x = 0; x < 4; x++) UNROLL for (uint y = 0; y < 4; y++)
            acc[x][y] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = l * d.r; k0 < (l + 1) * d.r; k0 += BK) {
            load_tiles(Ap, Bp, As, Bs, d.n, bi, bj, k0, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a[4], b[4];
                UNROLL for (uint x = 0; x < 4; x++) simdgroup_load(a[x], As + (sr + x * 8) * AS_STRIDE + kk, AS_STRIDE);
                UNROLL for (uint y = 0; y < 4; y++) simdgroup_load(b[y], Bs + kk * BS_STRIDE + sc + y * 8, BS_STRIDE);
                UNROLL for (uint x = 0; x < 4; x++)
                    UNROLL for (uint y = 0; y < 4; y++)
                        simdgroup_multiply_accumulate(acc[x][y], a[x], b[y], acc[x][y]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint fa = 0, fb = 0;
        UNROLL for (uint x = 0; x < 4; x++) {
            UNROLL for (uint y = 0; y < 4; y++) {
                thread auto& e = acc[x][y].thread_elements();
                UNROLL for (uint q = 0; q < 2; q++) {
                    int v = int(e[q]);
                    fa += fmix32(uint(v) ^ FOLD_KEY_A);
                    fb += fmix32(uint(v) ^ FOLD_KEY_B);
                    tot[x][y][q] += v;
                }
            }
        }
        fa = simd_sum(fa);
        fb = simd_sum(fb);
        if (lane == 0) { red[sg][0] = fa; red[sg][1] = fb; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint m[16];
            UNROLL for (uint w = 0; w < 8; w++) m[w] = seedw[w];
            m[8] = bi; m[9] = bj; m[10] = l;
            m[11] = red[0][0] + red[1][0] + red[2][0] + red[3][0];
            m[12] = red[0][1] + red[1][1] + red[2][1] + red[3][1];
            m[13] = 0u; m[14] = 0u; m[15] = 0u;
            scores[(bi * nb + bj) * nc + l] = blake3_one_block(m, 52u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (TELESCOPED && write_c != 0u) {
        // Each limb layer is summed exactly in float on its own, folded and hashed under the
        // second seed like a chunk, then weighted into the totals.
        uint layers = fuse.k / fuse.layer;
        for (uint layer = 0; layer < layers; layer++) {
            simdgroup_float8x8 acc[4][4];
            UNROLL for (uint x = 0; x < 4; x++) UNROLL for (uint y = 0; y < 4; y++)
                acc[x][y] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = layer * fuse.layer; k0 < (layer + 1) * fuse.layer; k0 += BK) {
                for (uint e = tid; e < (BM * BK) / 4; e += THREADS) {
                    uint rr = e / (BK / 4), cc = (e % (BK / 4)) * 4;
                    *(threadgroup float4*)(As + rr * AS_STRIDE + cc) = float4(*(device const char4*)(L8 + (bi * BM + rr) * fuse.k + k0 + cc));
                }
                for (uint e = tid; e < (BK * BN) / 4; e += THREADS) {
                    uint rr = e / (BN / 4), cc = (e % (BN / 4)) * 4;
                    *(threadgroup float4*)(Bs + rr * BS_STRIDE + cc) = float4(*(device const char4*)(R8 + (k0 + rr) * d.n + bj * BN + cc));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                UNROLL for (uint kk = 0; kk < BK; kk += 8) {
                    simdgroup_float8x8 a[4], b[4];
                    UNROLL for (uint x = 0; x < 4; x++) simdgroup_load(a[x], As + (sr + x * 8) * AS_STRIDE + kk, AS_STRIDE);
                    UNROLL for (uint y = 0; y < 4; y++) simdgroup_load(b[y], Bs + kk * BS_STRIDE + sc + y * 8, BS_STRIDE);
                    UNROLL for (uint x = 0; x < 4; x++)
                        UNROLL for (uint y = 0; y < 4; y++)
                            simdgroup_multiply_accumulate(acc[x][y], a[x], b[y], acc[x][y]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // The layer's product is −(L8·R8 over its columns).
            int scale = layer % 2 == 0 ? 128 : 1;
            uint fa = 0, fb = 0;
            UNROLL for (uint x = 0; x < 4; x++) {
                UNROLL for (uint y = 0; y < 4; y++) {
                    thread auto& e = acc[x][y].thread_elements();
                    UNROLL for (uint q = 0; q < 2; q++) {
                        int v = int(e[q]);
                        fa += fmix32(uint(-v) ^ FOLD_KEY_A);
                        fb += fmix32(uint(-v) ^ FOLD_KEY_B);
                        tot[x][y][q] -= scale * v;
                    }
                }
            }
            fa = simd_sum(fa);
            fb = simd_sum(fb);
            if (lane == 0) { red[sg][0] = fa; red[sg][1] = fb; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint m[16];
                UNROLL for (uint w = 0; w < 8; w++) m[w] = seed2w[w];
                m[8] = bi; m[9] = bj; m[10] = nc + layer;
                m[11] = red[0][0] + red[1][0] + red[2][0] + red[3][0];
                m[12] = red[0][1] + red[1][1] + red[2][1] + red[3][1];
                m[13] = 0u; m[14] = 0u; m[15] = 0u;
                cscores[(bi * nb + bj) * 4 + layer] = blake3_one_block(m, 52u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (!TELESCOPED && write_c != 0u && fuse.k != 0u) {
        // Useful product: subtract L.R for this block before the one write of C, flushing
        // float partials into int32 every `flush` steps so every sum stays exact.
        simdgroup_float8x8 acc[4][4];
        UNROLL for (uint x = 0; x < 4; x++) UNROLL for (uint y = 0; y < 4; y++)
            acc[x][y] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint steps = 0;
        for (uint k0 = 0; k0 < fuse.k; k0 += BK) {
            for (uint e = tid; e < (BM * BK) / 4; e += THREADS) {
                uint rr = e / (BK / 4), cc = (e % (BK / 4)) * 4;
                *(threadgroup float4*)(As + rr * AS_STRIDE + cc) = float4(*(device const short4*)(L + (bi * BM + rr) * fuse.k + k0 + cc));
            }
            for (uint e = tid; e < (BK * BN) / 4; e += THREADS) {
                uint rr = e / (BN / 4), cc = (e % (BN / 4)) * 4;
                *(threadgroup float4*)(Bs + rr * BS_STRIDE + cc) = float4(*(device const short4*)(R + (k0 + rr) * d.n + bj * BN + cc));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a[4], b[4];
                UNROLL for (uint x = 0; x < 4; x++) simdgroup_load(a[x], As + (sr + x * 8) * AS_STRIDE + kk, AS_STRIDE);
                UNROLL for (uint y = 0; y < 4; y++) simdgroup_load(b[y], Bs + kk * BS_STRIDE + sc + y * 8, BS_STRIDE);
                UNROLL for (uint x = 0; x < 4; x++)
                    UNROLL for (uint y = 0; y < 4; y++)
                        simdgroup_multiply_accumulate(acc[x][y], a[x], b[y], acc[x][y]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            steps++;
            if (steps == fuse.flush || k0 + BK >= fuse.k) {
                UNROLL for (uint x = 0; x < 4; x++) {
                    UNROLL for (uint y = 0; y < 4; y++) {
                        thread auto& e = acc[x][y].thread_elements();
                        tot[x][y][0] -= int(e[0]);
                        tot[x][y][1] -= int(e[1]);
                        acc[x][y] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }
                }
                steps = 0;
            }
        }
    }

    // Stage the block in the (now idle) tile memory, rows 0-31 in As and 32-63 in Bs, then write
    // it with coalesced 16-byte stores instead of each lane's scattered pairs. In an interleaved
    // A/B this made the useful pipeline about 1% faster; the product's remaining cost did not
    // change, so it is not the write pattern (docs/results/ab_correction_registers.json).
    if (write_c != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup int* stage = sg < 2 ? (threadgroup int*)As : (threadgroup int*)Bs;
        uint2 fc = frag_coord(lane);
        UNROLL for (uint x = 0; x < 4; x++) {
            UNROLL for (uint y = 0; y < 4; y++) {
                uint at = (x * 8 + fc.x) * BN + sc + y * 8 + fc.y;
                stage[at] = tot[x][y][0];
                stage[at + 1] = tot[x][y][1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < (BM * BN) / 4; e += THREADS) {
            uint rr = e / (BN / 4), cc = (e % (BN / 4)) * 4;
            threadgroup int* rows = rr < BM / 2 ? (threadgroup int*)As : (threadgroup int*)Bs;
            *(device int4*)(C + (bi * BM + rr) * d.n + bj * BN + cc) = *(threadgroup int4*)(rows + (rr % (BM / 2)) * BN + cc);
        }
    }
}

// Baseline: the same tiling as `mine` with no chunk resets, folds or hashes.
// This is what a plain float32 GEMM of the useful product costs on this kernel design.
kernel void gemm(device const char* Ap [[buffer(0)]],
                 device const char* Bp [[buffer(1)]],
                 device float* C [[buffer(2)]],
                 constant Dims& d [[buffer(3)]],
                 uint2 tg [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[BM * AS_STRIDE];
    threadgroup float Bs[BK * BS_STRIDE];
    uint bi = tg.y, bj = tg.x;
    uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    UNROLL for (uint x = 0; x < 4; x++) UNROLL for (uint y = 0; y < 4; y++)
        acc[x][y] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < d.n; k0 += BK) {
        load_tiles(Ap, Bp, As, Bs, d.n, bi, bj, k0, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            UNROLL for (uint x = 0; x < 4; x++) simdgroup_load(a[x], As + (sr + x * 8) * AS_STRIDE + kk, AS_STRIDE);
            UNROLL for (uint y = 0; y < 4; y++) simdgroup_load(b[y], Bs + kk * BS_STRIDE + sc + y * 8, BS_STRIDE);
            UNROLL for (uint x = 0; x < 4; x++)
                UNROLL for (uint y = 0; y < 4; y++)
                    simdgroup_multiply_accumulate(acc[x][y], a[x], b[y], acc[x][y]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    UNROLL for (uint x = 0; x < 4; x++)
        UNROLL for (uint y = 0; y < 4; y++)
            simdgroup_store(acc[x][y], C + (bi * BM + sr + x * 8) * d.n + bj * BN + sc + y * 8, d.n);
}

// ---- Noise correction factors: A.B = A'.B' - L.R, L = [A.F_L | E_L], R = [F_R ; E_R.B'] ----
// The sparse products are cheap gathers (each column/row of a sparse factor has one +1 and
// one -1); the dense factors are widened to float. Built on the GPU, consumed by `mine`.

struct Rect { uint m; uint k; uint n; uint sp; };

// Inverse index lists (CSR): for noise row q, entries off[q]..off[q+1] hold c+1 (added)
// or -(c+1) (subtracted). Gathering beats scattering: reads hit one cached row or column.

// L[x][q] for q < s: (A . F_L)[x][q]; d.sp is L's row stride, d.k is s.
kernel void gather_right(device const char* A [[buffer(0)]],
                         device const uint* off [[buffer(1)]],
                         device const int* idx [[buffer(2)]],
                         device short* out [[buffer(3)]],
                         constant Rect& d [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint q = gid.x, x = gid.y;
    if (q >= d.k || x >= d.m) return;
    float acc = 0.0f;
    for (uint e = off[q]; e < off[q + 1]; e++) {
        int v = idx[e];
        float a = float(A[x * d.n + uint(abs(v) - 1)]);
        acc += v > 0 ? a : -a;
    }
    out[x * d.sp + q] = short(acc);
}

// R[s + q][y] for q < s: (E_R . B')[q][y]; `out` is bound at row s of R.
kernel void gather_left(device const char* Bp [[buffer(0)]],
                        device const uint* off [[buffer(1)]],
                        device const int* idx [[buffer(2)]],
                        device short* out [[buffer(3)]],
                        constant Rect& d [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.x, q = gid.y;
    if (y >= d.n || q >= d.k) return;
    float acc = 0.0f;
    for (uint e = off[q]; e < off[q + 1]; e++) {
        int v = idx[e];
        float b = float(Bp[uint(abs(v) - 1) * d.n + y]);
        acc += v > 0 ? b : -b;
    }
    out[q * d.n + y] = short(acc);
}

// L[x][s + q] = E_L[x][q] for q < s, and zero padding up to the row stride d.sp.
kernel void widen_left(device const char* EL [[buffer(0)]],
                       device short* L [[buffer(1)]],
                       constant Rect& d [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint q = gid.x, x = gid.y;
    if (x >= d.m || d.k + q >= d.sp) return;
    L[x * d.sp + d.k + q] = q < d.k ? short(EL[x * d.k + q]) : short(0);
}

// R[q][y] = F_R[q][y] for q < s (F_R is stored transposed), and zero rows from 2s to d.sp.
kernel void widen_right(device const char* FRT [[buffer(0)]],
                        device short* R [[buffer(1)]],
                        constant Rect& d [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.x, q = gid.y;
    if (y >= d.n || q >= d.sp) return;
    if (q < d.k) R[q * d.n + y] = short(FRT[y * d.k + q]);
    else if (q >= 2 * d.k) R[q * d.n + y] = short(0);
}

// Construction T: X1 = A.F_L + E_L.Pi, so L[x][q] += E_L[x][pi[q]] for q < s.
kernel void pi_left(device const char* EL [[buffer(0)]],
                    device const ushort* pi [[buffer(1)]],
                    device short* L [[buffer(2)]],
                    constant Rect& d [[buffer(3)]],
                    uint2 gid [[thread_position_in_grid]]) {
    uint q = gid.x, x = gid.y;
    if (x >= d.m || q >= d.k) return;
    L[x * d.sp + q] += short(EL[x * d.k + pi[q]]);
}

// W2 = E_R.B' - Pi.F_R, so R[s + q][y] -= F_R[inv[q]][y] for q < s (F_R stored transposed).
kernel void pi_right(device const char* FRT [[buffer(0)]],
                     device const ushort* inv [[buffer(1)]],
                     device short* R [[buffer(2)]],
                     constant Rect& d [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.x, q = gid.y;
    if (y >= d.n || q >= d.k) return;
    R[(d.k + q) * d.n + y] -= short(FRT[y * d.k + inv[q]]);
}

// Construction T limbs from the int16 layers: v = 128·hi + lo with lo in [-64, 63].
// L8 = [hi(X1) | lo(X1) | E_L | E_L] (n x 4s) from L = [X1 | E_L] (row stride d.sp).
kernel void limbs_left(device const short* L [[buffer(0)]],
                       device char* L8 [[buffer(1)]],
                       constant Rect& d [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint q = gid.x, x = gid.y;
    if (x >= d.m || q >= d.k) return;
    int v = L[x * d.sp + q];
    int lo = ((v + 64) & 127) - 64;
    uint row = x * 4 * d.k;
    L8[row + q] = char((v - lo) >> 7);
    L8[row + d.k + q] = char(lo);
    char el = char(L[x * d.sp + d.k + q]);
    L8[row + 2 * d.k + q] = el;
    L8[row + 3 * d.k + q] = el;
}

// R8 = [F_R ; F_R ; hi(W2) ; lo(W2)] (4s x n) from R = [F_R ; W2].
kernel void limbs_right(device const short* R [[buffer(0)]],
                        device char* R8 [[buffer(1)]],
                        constant Rect& d [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.x, q = gid.y;
    if (y >= d.n || q >= d.k) return;
    char f = char(R[q * d.n + y]);
    R8[q * d.n + y] = f;
    R8[(d.k + q) * d.n + y] = f;
    int v = R[(d.k + q) * d.n + y];
    int lo = ((v + 64) & 127) - 64;
    R8[(2 * d.k + q) * d.n + y] = char((v - lo) >> 7);
    R8[(3 * d.k + q) * d.n + y] = char(lo);
}
