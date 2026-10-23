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

// One threadgroup = one 64x64 output block; it walks every chunk l, scoring each slice,
// and (optionally) keeps exact int32 totals so the useful product comes out too.
kernel void mine(device const char* Ap [[buffer(0)]],
                 device const char* Bp [[buffer(1)]],
                 device uint2* scores [[buffer(2)]],
                 device int* C [[buffer(3)]],
                 constant Dims& d [[buffer(4)]],
                 constant uint* seedw [[buffer(5)]],
                 constant uint& write_c [[buffer(6)]],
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

    if (write_c != 0u) {
        uint2 fc = frag_coord(lane);
        UNROLL for (uint x = 0; x < 4; x++) {
            UNROLL for (uint y = 0; y < 4; y++) {
                uint row = bi * BM + sr + x * 8 + fc.x;
                uint col = bj * BN + sc + y * 8 + fc.y;
                C[row * d.n + col] = tot[x][y][0];
                C[row * d.n + col + 1] = tot[x][y][1];
            }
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

// ---- Noise removal: AB = A'B' - (A F_L) F_R - E_L (E_R B') ----
// The two sparse products are cheap scatter-adds (each column/row of the sparse factor has
// one +1 and one -1); the two dense ones are n x s x n GEMMs, the s/n part of the overhead.

struct Rect { uint m; uint k; uint n; uint sp; };

// Inverse index lists (CSR): for noise row q, entries off[q]..off[q+1] hold c+1 (added)
// or -(c+1) (subtracted). Gathering beats scattering: reads hit one cached row or column.

// out (n x sp, float) = A (n x n, i8) . F_L, one thread per output entry (x, q).
kernel void gather_right(device const char* A [[buffer(0)]],
                         device const uint* off [[buffer(1)]],
                         device const int* idx [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant Rect& d [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint q = gid.x, x = gid.y;
    if (q >= d.sp || x >= d.m) return;
    float acc = 0.0f;
    for (uint e = off[q]; e < off[q + 1]; e++) {
        int v = idx[e];
        float a = float(A[x * d.n + uint(abs(v) - 1)]);
        acc += v > 0 ? a : -a;
    }
    out[x * d.sp + q] = acc;
}

// out (sp x n, float) = E_R . B' (n x n, i8), one thread per output entry (q, y).
kernel void gather_left(device const char* Bp [[buffer(0)]],
                        device const uint* off [[buffer(1)]],
                        device const int* idx [[buffer(2)]],
                        device float* out [[buffer(3)]],
                        constant Rect& d [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint y = gid.x, q = gid.y;
    if (y >= d.n || q >= d.sp) return;
    float acc = 0.0f;
    for (uint e = off[q]; e < off[q + 1]; e++) {
        int v = idx[e];
        float b = float(Bp[uint(abs(v) - 1) * d.n + y]);
        acc += v > 0 ? b : -b;
    }
    out[q * d.n + y] = acc;
}

// C (m x n, i32) -= X (m x k, f32) . Y (k x n, f32). k must be a multiple of 32.
kernel void gemm_sub(device const float* X [[buffer(0)]],
                     device const float* Y [[buffer(1)]],
                     device int* C [[buffer(2)]],
                     constant Rect& d [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float As[BM * AS_STRIDE];
    threadgroup float Bs[BK * BS_STRIDE];
    uint bi = tg.y, bj = tg.x;
    uint sr = (sg / 2) * 32, sc = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    UNROLL for (uint x = 0; x < 4; x++) UNROLL for (uint y = 0; y < 4; y++)
        acc[x][y] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < d.k; k0 += BK) {
        for (uint e = tid; e < (BM * BK) / 4; e += THREADS) {
            uint rr = e / (BK / 4), cc = (e % (BK / 4)) * 4;
            *(threadgroup float4*)(As + rr * AS_STRIDE + cc) = *(device const float4*)(X + (bi * BM + rr) * d.k + k0 + cc);
        }
        for (uint e = tid; e < (BK * BN) / 4; e += THREADS) {
            uint rr = e / (BN / 4), cc = (e % (BN / 4)) * 4;
            *(threadgroup float4*)(Bs + rr * BS_STRIDE + cc) = *(device const float4*)(Y + (k0 + rr) * d.n + bj * BN + cc);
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
    uint2 fc = frag_coord(lane);
    UNROLL for (uint x = 0; x < 4; x++) {
        UNROLL for (uint y = 0; y < 4; y++) {
            thread auto& e = acc[x][y].thread_elements();
            uint row = bi * BM + sr + x * 8 + fc.x;
            uint col = bj * BN + sc + y * 8 + fc.y;
            C[row * d.n + col] -= int(e[0]);
            C[row * d.n + col + 1] -= int(e[1]);
        }
    }
}
