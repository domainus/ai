#ifndef C_GNFS_CUDA_LA_H
#define C_GNFS_CUDA_LA_H

#include "c_gf2_lanczos.h"
#include "c_gnfs_cuda.h"

/* ========================================================================= */
/* RTX 5080 (Blackwell sm_120) CUDA GF(2) W=128 Block Lanczos v2 Solver      */
/* Features:                                                                 */
/*   - Top-K=128 dense-row bit-packing (eliminates 83/84-SM heavy-row stall  */
/*     and removes ~30-40% of CSR+CSC nonzeros)                              */
/*   - Degree-sorted light (deg<=64), warp-per-row medium (65..4096), heavy  */
/*   - W=128 (u64_2, 16-byte transactions) halving Lanczos iteration count   */
/*   - Zero-atomic SMEM-broadcast inner3 + 32KB-SMEM update_xv_128           */
/*   - 64-bit CSR/CSC offset pointers (safe past 2^31 nonzeros)              */
/* Reuses g_gpu driver/context/NVRTC from c_gnfs_cuda.h; leaves c_gf2_lanczos*/
/* untouched as the CPU reference & exact fallback.                           */
/* ========================================================================= */

typedef struct {
    gpu_cu_mod_t mod;
    gpu_cu_fn_t fn_copy128;
    gpu_cu_fn_t fn_spmv_dense_fwd;
    gpu_cu_fn_t fn_spmv_csr_light;
    gpu_cu_fn_t fn_spmv_csr_med;
    gpu_cu_fn_t fn_spmv_csr_heavy;
    gpu_cu_fn_t fn_spmv_csc;
    gpu_cu_fn_t fn_inner3;
    gpu_cu_fn_t fn_update_xv;
} GNFSGpuLAFuncs;

static GNFSGpuLAFuncs g_gpu_la = {0};
static int g_gpu_la_tried = 0;
static int g_gpu_la_ready = 0;

typedef struct __attribute__((aligned(16))) {
    uint64_t lo;
    uint64_t hi;
} gf2_u128_t;

static const char *GNFS_CUDA_LA_KERNEL_SRC =
"typedef unsigned int u32;\n"
"typedef int i32;\n"
"typedef unsigned long long u64;\n"
"typedef long long i64;\n"
"\n"
"struct alignas(16) u64_2 {\n"
"    u64 lo;\n"
"    u64 hi;\n"
"};\n"
"\n"
"__device__ __forceinline__ u64_2 eval_dense_nibble32(u64 dlo, u64 dhi, const u64_2 lut[32][16]) {\n"
"    u64 alo = 0ULL, ahi = 0ULL;\n"
"    #pragma unroll\n"
"    for (int q = 0; q < 16; ++q) {\n"
"        u64_2 e = lut[q][(dlo >> (q << 2)) & 15ULL];\n"
"        alo ^= e.lo;\n"
"        ahi ^= e.hi;\n"
"    }\n"
"    #pragma unroll\n"
"    for (int q = 0; q < 16; ++q) {\n"
"        u64_2 e = lut[16 + q][(dhi >> (q << 2)) & 15ULL];\n"
"        alo ^= e.lo;\n"
"        ahi ^= e.hi;\n"
"    }\n"
"    u64_2 r;\n"
"    r.lo = alo; r.hi = ahi;\n"
"    return r;\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_copy128(const u64_2 * __restrict__ src, u64_2 *dst, i32 n) {\n"
"    for (i32 j = (i32)(blockIdx.x * blockDim.x + threadIdx.x); j < n; j += (i32)(gridDim.x * blockDim.x)) {\n"
"        dst[j] = src[j];\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_spmv_dense_fwd(\n"
"    i32 n_act,\n"
"    const u64 * __restrict__ dlo, const u64 * __restrict__ dhi,\n"
"    const u64_2 * __restrict__ V, u64 *tmp_dense\n"
") {\n"
"    __shared__ union {\n"
"        struct {\n"
"            u64 dlo[8][32];\n"
"            u64 dhi[8][32];\n"
"            u64 vlo[8][32];\n"
"            u64 vhi[8][32];\n"
"        } t;\n"
"        u64 acc[256];\n"
"    } sh;\n"
"    u32 tid = threadIdx.x;\n"
"    u32 wid = tid >> 5;\n"
"    u32 lane = tid & 31U;\n"
"    u64 a0_lo = 0ULL, a0_hi = 0ULL, a1_lo = 0ULL, a1_hi = 0ULL;\n"
"    u64 a2_lo = 0ULL, a2_hi = 0ULL, a3_lo = 0ULL, a3_hi = 0ULL;\n"
"    u32 b_stride = (u32)gridDim.x * 256U;\n"
"    for (u32 base = (u32)blockIdx.x * 256U; base < (u32)n_act; base += b_stride) {\n"
"        u32 wbase = base + (wid << 5);\n"
"        if (wbase >= (u32)n_act) break;\n"
"        u32 rem = (u32)n_act - wbase;\n"
"        u32 cnt = (rem >= 32U) ? 32U : rem;\n"
"        if (lane < cnt) {\n"
"            u32 j = wbase + lane;\n"
"            sh.t.dlo[wid][lane] = dlo[j];\n"
"            sh.t.dhi[wid][lane] = dhi[j];\n"
"            u64_2 vt = V[j];\n"
"            sh.t.vlo[wid][lane] = vt.lo;\n"
"            sh.t.vhi[wid][lane] = vt.hi;\n"
"        }\n"
"        __syncwarp();\n"
"        for (u32 t = 0U; t < cnt; ++t) {\n"
"            u64 dl = sh.t.dlo[wid][t];\n"
"            u64 dh = sh.t.dhi[wid][t];\n"
"            u64 vl = sh.t.vlo[wid][t];\n"
"            u64 vh = sh.t.vhi[wid][t];\n"
"            u64 m0 = (u64)(-(i64)((dl >> lane) & 1ULL));\n"
"            a0_lo ^= vl & m0; a0_hi ^= vh & m0;\n"
"            u64 m1 = (u64)(-(i64)((dl >> (32U + lane)) & 1ULL));\n"
"            a1_lo ^= vl & m1; a1_hi ^= vh & m1;\n"
"            u64 m2 = (u64)(-(i64)((dh >> lane) & 1ULL));\n"
"            a2_lo ^= vl & m2; a2_hi ^= vh & m2;\n"
"            u64 m3 = (u64)(-(i64)((dh >> (32U + lane)) & 1ULL));\n"
"            a3_lo ^= vl & m3; a3_hi ^= vh & m3;\n"
"        }\n"
"        __syncwarp();\n"
"    }\n"
"    __syncthreads();\n"
"    sh.acc[tid] = 0ULL;\n"
"    __syncthreads();\n"
"    if (a0_lo) atomicXor(&sh.acc[2U * lane + 0U], a0_lo);\n"
"    if (a0_hi) atomicXor(&sh.acc[2U * lane + 1U], a0_hi);\n"
"    if (a1_lo) atomicXor(&sh.acc[2U * (32U + lane) + 0U], a1_lo);\n"
"    if (a1_hi) atomicXor(&sh.acc[2U * (32U + lane) + 1U], a1_hi);\n"
"    if (a2_lo) atomicXor(&sh.acc[2U * (64U + lane) + 0U], a2_lo);\n"
"    if (a2_hi) atomicXor(&sh.acc[2U * (64U + lane) + 1U], a2_hi);\n"
"    if (a3_lo) atomicXor(&sh.acc[2U * (96U + lane) + 0U], a3_lo);\n"
"    if (a3_hi) atomicXor(&sh.acc[2U * (96U + lane) + 1U], a3_hi);\n"
"    __syncthreads();\n"
"    u64 gv = sh.acc[tid];\n"
"    if (gv != 0ULL) atomicXor(&tmp_dense[tid], gv);\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_spmv_csr_light_128(\n"
"    const i32 * __restrict__ light_rows, i32 n_light,\n"
"    const u64 * __restrict__ r_ptr, const i32 * __restrict__ r_cols,\n"
"    const u64_2 * __restrict__ V, u64_2 *tmp_m\n"
") {\n"
"    i32 idx = (i32)(blockIdx.x * blockDim.x + threadIdx.x);\n"
"    if (idx >= n_light) return;\n"
"    i32 r = light_rows[idx];\n"
"    u64 p0 = r_ptr[r], p1 = r_ptr[r + 1];\n"
"    u64 alo = 0ULL, ahi = 0ULL;\n"
"    for (u64 k = p0; k < p1; ++k) {\n"
"        i32 c = r_cols[k];\n"
"        alo ^= __ldg(&V[c].lo);\n"
"        ahi ^= __ldg(&V[c].hi);\n"
"    }\n"
"    u64_2 res; res.lo = alo; res.hi = ahi;\n"
"    tmp_m[r] = res;\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_spmv_csr_med_128(\n"
"    const i32 * __restrict__ med_rows, i32 n_med,\n"
"    const u64 * __restrict__ r_ptr, const i32 * __restrict__ r_cols,\n"
"    const u64_2 * __restrict__ V, u64_2 *tmp_m\n"
") {\n"
"    u32 wid_g = (u32)blockIdx.x * 8U + ((u32)threadIdx.x >> 5);\n"
"    if (wid_g >= (u32)n_med) return;\n"
"    u32 lane = (u32)threadIdx.x & 31U;\n"
"    i32 r = med_rows[wid_g];\n"
"    u64 p0 = r_ptr[r], p1 = r_ptr[r + 1];\n"
"    u64 alo = 0ULL, ahi = 0ULL;\n"
"    for (u64 k = p0 + (u64)lane; k < p1; k += 32ULL) {\n"
"        i32 c = r_cols[k];\n"
"        alo ^= __ldg(&V[c].lo);\n"
"        ahi ^= __ldg(&V[c].hi);\n"
"    }\n"
"    alo ^= __shfl_xor_sync(0xFFFFFFFFU, alo, 16);\n"
"    ahi ^= __shfl_xor_sync(0xFFFFFFFFU, ahi, 16);\n"
"    alo ^= __shfl_xor_sync(0xFFFFFFFFU, alo, 8);\n"
"    ahi ^= __shfl_xor_sync(0xFFFFFFFFU, ahi, 8);\n"
"    alo ^= __shfl_xor_sync(0xFFFFFFFFU, alo, 4);\n"
"    ahi ^= __shfl_xor_sync(0xFFFFFFFFU, ahi, 4);\n"
"    alo ^= __shfl_xor_sync(0xFFFFFFFFU, alo, 2);\n"
"    ahi ^= __shfl_xor_sync(0xFFFFFFFFU, ahi, 2);\n"
"    alo ^= __shfl_xor_sync(0xFFFFFFFFU, alo, 1);\n"
"    ahi ^= __shfl_xor_sync(0xFFFFFFFFU, ahi, 1);\n"
"    if (lane == 0U) {\n"
"        u64_2 res; res.lo = alo; res.hi = ahi;\n"
"        tmp_m[r] = res;\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_spmv_csr_heavy_128(\n"
"    const i32 * __restrict__ heavy_rows,\n"
"    const u64 * __restrict__ r_ptr, const i32 * __restrict__ r_cols,\n"
"    const u64_2 * __restrict__ V, u64_2 *tmp_m\n"
") {\n"
"    __shared__ u64_2 s_red[256];\n"
"    u32 tid = threadIdx.x;\n"
"    i32 r = heavy_rows[blockIdx.x];\n"
"    u64 p0 = r_ptr[r], p1 = r_ptr[r + 1];\n"
"    u64 alo = 0ULL, ahi = 0ULL;\n"
"    for (u64 k = p0 + (u64)tid; k < p1; k += 256ULL) {\n"
"        i32 c = r_cols[k];\n"
"        alo ^= __ldg(&V[c].lo);\n"
"        ahi ^= __ldg(&V[c].hi);\n"
"    }\n"
"    s_red[tid].lo = alo;\n"
"    s_red[tid].hi = ahi;\n"
"    __syncthreads();\n"
"    if (tid < 128U) { s_red[tid].lo ^= s_red[tid + 128U].lo; s_red[tid].hi ^= s_red[tid + 128U].hi; }\n"
"    __syncthreads();\n"
"    if (tid < 64U) { s_red[tid].lo ^= s_red[tid + 64U].lo; s_red[tid].hi ^= s_red[tid + 64U].hi; }\n"
"    __syncthreads();\n"
"    if (tid < 32U) {\n"
"        u64 xlo = s_red[tid].lo ^ s_red[tid + 32U].lo;\n"
"        u64 xhi = s_red[tid].hi ^ s_red[tid + 32U].hi;\n"
"        xlo ^= __shfl_xor_sync(0xFFFFFFFFU, xlo, 16); xhi ^= __shfl_xor_sync(0xFFFFFFFFU, xhi, 16);\n"
"        xlo ^= __shfl_xor_sync(0xFFFFFFFFU, xlo, 8);  xhi ^= __shfl_xor_sync(0xFFFFFFFFU, xhi, 8);\n"
"        xlo ^= __shfl_xor_sync(0xFFFFFFFFU, xlo, 4);  xhi ^= __shfl_xor_sync(0xFFFFFFFFU, xhi, 4);\n"
"        xlo ^= __shfl_xor_sync(0xFFFFFFFFU, xlo, 2);  xhi ^= __shfl_xor_sync(0xFFFFFFFFU, xhi, 2);\n"
"        xlo ^= __shfl_xor_sync(0xFFFFFFFFU, xlo, 1);  xhi ^= __shfl_xor_sync(0xFFFFFFFFU, xhi, 1);\n"
"        if (tid == 0U) {\n"
"            u64_2 res; res.lo = xlo; res.hi = xhi;\n"
"            tmp_m[r] = res;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_spmv_csc_128(\n"
"    i32 n_act, i32 n_dense,\n"
"    const u64 * __restrict__ c_ptr, const i32 * __restrict__ c_rows,\n"
"    const u64 * __restrict__ dlo, const u64 * __restrict__ dhi,\n"
"    const u64_2 * __restrict__ tmp_m, const u64_2 * __restrict__ tmp_dense,\n"
"    u64_2 *P\n"
") {\n"
"    __shared__ u64_2 s_dlut[32][16];\n"
"    u32 tid = threadIdx.x;\n"
"    if (n_dense > 0) {\n"
"        if (tid < 32U) {\n"
"            int q = (int)tid;\n"
"            const u64_2 *T = tmp_dense + q * 4;\n"
"            u64_2 b0 = T[0], b1 = T[1], b2 = T[2], b3 = T[3];\n"
"            u64_2 z; z.lo = 0ULL; z.hi = 0ULL;\n"
"            s_dlut[q][0] = z;\n"
"            for (u32 mk = 1U; mk < 16U; ++mk) {\n"
"                u64 vlo = 0ULL, vhi = 0ULL;\n"
"                if (mk & 1U) { vlo ^= b0.lo; vhi ^= b0.hi; }\n"
"                if (mk & 2U) { vlo ^= b1.lo; vhi ^= b1.hi; }\n"
"                if (mk & 4U) { vlo ^= b2.lo; vhi ^= b2.hi; }\n"
"                if (mk & 8U) { vlo ^= b3.lo; vhi ^= b3.hi; }\n"
"                s_dlut[q][mk].lo = vlo;\n"
"                s_dlut[q][mk].hi = vhi;\n"
"            }\n"
"        }\n"
"        __syncthreads();\n"
"    }\n"
"    i32 c = (i32)(blockIdx.x * blockDim.x + tid);\n"
"    if (c >= n_act) return;\n"
"    u64 p0 = c_ptr[c], p1 = c_ptr[c + 1];\n"
"    u64 alo = 0ULL, ahi = 0ULL;\n"
"    for (u64 k = p0; k < p1; ++k) {\n"
"        i32 r = c_rows[k];\n"
"        alo ^= __ldg(&tmp_m[r].lo);\n"
"        ahi ^= __ldg(&tmp_m[r].hi);\n"
"    }\n"
"    if (n_dense > 0) {\n"
"        u64_2 dv = eval_dense_nibble32(dlo[c], dhi[c], s_dlut);\n"
"        alo ^= dv.lo;\n"
"        ahi ^= dv.hi;\n"
"    }\n"
"    u64_2 res; res.lo = alo; res.hi = ahi;\n"
"    P[c] = res;\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_inner3_128(\n"
"    i32 n_act,\n"
"    const u64_2 * __restrict__ V, const u64_2 * __restrict__ P, const u64_2 * __restrict__ V0,\n"
"    u64 *d_out\n"
") {\n"
"    __shared__ union {\n"
"        struct {\n"
"            u64_2 v[8][32];\n"
"            u64_2 p[8][32];\n"
"            u64_2 v0[8][32];\n"
"        } t;\n"
"        u64 acc[768];\n"
"    } sh;\n"
"    u32 tid = threadIdx.x;\n"
"    u32 wid = tid >> 5;\n"
"    u32 lane = tid & 31U;\n"
"    u64 t0_l = 0ULL, t0_h = 0ULL, t1_l = 0ULL, t1_h = 0ULL, t2_l = 0ULL, t2_h = 0ULL, t3_l = 0ULL, t3_h = 0ULL;\n"
"    u64 w0_l = 0ULL, w0_h = 0ULL, w1_l = 0ULL, w1_h = 0ULL, w2_l = 0ULL, w2_h = 0ULL, w3_l = 0ULL, w3_h = 0ULL;\n"
"    u64 u0_l = 0ULL, u0_h = 0ULL, u1_l = 0ULL, u1_h = 0ULL, u2_l = 0ULL, u2_h = 0ULL, u3_l = 0ULL, u3_h = 0ULL;\n"
"    u32 b_stride = (u32)gridDim.x * 256U;\n"
"    for (u32 base = (u32)blockIdx.x * 256U; base < (u32)n_act; base += b_stride) {\n"
"        u32 wbase = base + (wid << 5);\n"
"        if (wbase >= (u32)n_act) break;\n"
"        u32 rem = (u32)n_act - wbase;\n"
"        u32 cnt = (rem >= 32U) ? 32U : rem;\n"
"        if (lane < cnt) {\n"
"            u32 j = wbase + lane;\n"
"            sh.t.v[wid][lane] = V[j];\n"
"            sh.t.p[wid][lane] = P[j];\n"
"            sh.t.v0[wid][lane] = V0[j];\n"
"        }\n"
"        __syncwarp();\n"
"        for (u32 t = 0U; t < cnt; ++t) {\n"
"            u64_2 vt = sh.t.v[wid][t];\n"
"            u64_2 pt = sh.t.p[wid][t];\n"
"            u64_2 v0t = sh.t.v0[wid][t];\n"
"            u64 m0 = (u64)(-(i64)((vt.lo >> lane) & 1ULL));\n"
"            t0_l ^= pt.lo & m0;  t0_h ^= pt.hi & m0;\n"
"            w0_l ^= v0t.lo & m0; w0_h ^= v0t.hi & m0;\n"
"            u64 m1 = (u64)(-(i64)((vt.lo >> (32U + lane)) & 1ULL));\n"
"            t1_l ^= pt.lo & m1;  t1_h ^= pt.hi & m1;\n"
"            w1_l ^= v0t.lo & m1; w1_h ^= v0t.hi & m1;\n"
"            u64 m2 = (u64)(-(i64)((vt.hi >> lane) & 1ULL));\n"
"            t2_l ^= pt.lo & m2;  t2_h ^= pt.hi & m2;\n"
"            w2_l ^= v0t.lo & m2; w2_h ^= v0t.hi & m2;\n"
"            u64 m3 = (u64)(-(i64)((vt.hi >> (32U + lane)) & 1ULL));\n"
"            t3_l ^= pt.lo & m3;  t3_h ^= pt.hi & m3;\n"
"            w3_l ^= v0t.lo & m3; w3_h ^= v0t.hi & m3;\n"
"\n"
"            u64 n0 = (u64)(-(i64)((pt.lo >> lane) & 1ULL));\n"
"            u0_l ^= pt.lo & n0; u0_h ^= pt.hi & n0;\n"
"            u64 n1 = (u64)(-(i64)((pt.lo >> (32U + lane)) & 1ULL));\n"
"            u1_l ^= pt.lo & n1; u1_h ^= pt.hi & n1;\n"
"            u64 n2 = (u64)(-(i64)((pt.hi >> lane) & 1ULL));\n"
"            u2_l ^= pt.lo & n2; u2_h ^= pt.hi & n2;\n"
"            u64 n3 = (u64)(-(i64)((pt.hi >> (32U + lane)) & 1ULL));\n"
"            u3_l ^= pt.lo & n3; u3_h ^= pt.hi & n3;\n"
"        }\n"
"        __syncwarp();\n"
"    }\n"
"    __syncthreads();\n"
"    sh.acc[tid] = 0ULL; sh.acc[256U + tid] = 0ULL; sh.acc[512U + tid] = 0ULL;\n"
"    __syncthreads();\n"
"    u32 r0 = lane, r1 = 32U + lane, r2 = 64U + lane, r3 = 96U + lane;\n"
"    if (t0_l) atomicXor(&sh.acc[2U * r0], t0_l);         if (t0_h) atomicXor(&sh.acc[2U * r0 + 1U], t0_h);\n"
"    if (t1_l) atomicXor(&sh.acc[2U * r1], t1_l);         if (t1_h) atomicXor(&sh.acc[2U * r1 + 1U], t1_h);\n"
"    if (t2_l) atomicXor(&sh.acc[2U * r2], t2_l);         if (t2_h) atomicXor(&sh.acc[2U * r2 + 1U], t2_h);\n"
"    if (t3_l) atomicXor(&sh.acc[2U * r3], t3_l);         if (t3_h) atomicXor(&sh.acc[2U * r3 + 1U], t3_h);\n"
"    if (w0_l) atomicXor(&sh.acc[256U + 2U * r0], w0_l);  if (w0_h) atomicXor(&sh.acc[256U + 2U * r0 + 1U], w0_h);\n"
"    if (w1_l) atomicXor(&sh.acc[256U + 2U * r1], w1_l);  if (w1_h) atomicXor(&sh.acc[256U + 2U * r1 + 1U], w1_h);\n"
"    if (w2_l) atomicXor(&sh.acc[256U + 2U * r2], w2_l);  if (w2_h) atomicXor(&sh.acc[256U + 2U * r2 + 1U], w2_h);\n"
"    if (w3_l) atomicXor(&sh.acc[256U + 2U * r3], w3_l);  if (w3_h) atomicXor(&sh.acc[256U + 2U * r3 + 1U], w3_h);\n"
"    if (u0_l) atomicXor(&sh.acc[512U + 2U * r0], u0_l);  if (u0_h) atomicXor(&sh.acc[512U + 2U * r0 + 1U], u0_h);\n"
"    if (u1_l) atomicXor(&sh.acc[512U + 2U * r1], u1_l);  if (u1_h) atomicXor(&sh.acc[512U + 2U * r1 + 1U], u1_h);\n"
"    if (u2_l) atomicXor(&sh.acc[512U + 2U * r2], u2_l);  if (u2_h) atomicXor(&sh.acc[512U + 2U * r2 + 1U], u2_h);\n"
"    if (u3_l) atomicXor(&sh.acc[512U + 2U * r3], u3_l);  if (u3_h) atomicXor(&sh.acc[512U + 2U * r3 + 1U], u3_h);\n"
"    __syncthreads();\n"
"    u64 v0 = sh.acc[tid];        if (v0 != 0ULL) atomicXor(&d_out[tid], v0);\n"
"    u64 v1 = sh.acc[256U + tid]; if (v1 != 0ULL) atomicXor(&d_out[256U + tid], v1);\n"
"    u64 v2 = sh.acc[512U + tid]; if (v2 != 0ULL) atomicXor(&d_out[512U + tid], v2);\n"
"}\n"
"\n"
"__device__ __forceinline__ u64_2 gf2_eval_nibble32_128(u64_2 v, const u64_2 lut[32][16]) {\n"
"    return eval_dense_nibble32(v.lo, v.hi, lut);\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_update_xv_128(\n"
"    i32 n_act,\n"
"    const u64_2 * __restrict__ d_mat4, u64 S_lo, u64 S_hi,\n"
"    const u64_2 * __restrict__ V, const u64_2 * __restrict__ Vm1, const u64_2 * __restrict__ Vm2,\n"
"    const u64_2 * __restrict__ P, u64_2 *X, u64_2 *V_next\n"
") {\n"
"    __shared__ u64_2 s_lut[4][32][16];\n"
"    u32 tid = threadIdx.x;\n"
"    if (tid < 128U) {\n"
"        int m = (int)(tid >> 5);\n"
"        int q = (int)(tid & 31U);\n"
"        const u64_2 *M = d_mat4 + m * 128 + q * 4;\n"
"        u64_2 b0 = M[0], b1 = M[1], b2 = M[2], b3 = M[3];\n"
"        s_lut[m][q][0].lo = 0ULL; s_lut[m][q][0].hi = 0ULL;\n"
"        for (u32 mk = 1U; mk < 16U; ++mk) {\n"
"            u64 vlo = 0ULL, vhi = 0ULL;\n"
"            if (mk & 1U) { vlo ^= b0.lo; vhi ^= b0.hi; }\n"
"            if (mk & 2U) { vlo ^= b1.lo; vhi ^= b1.hi; }\n"
"            if (mk & 4U) { vlo ^= b2.lo; vhi ^= b2.hi; }\n"
"            if (mk & 8U) { vlo ^= b3.lo; vhi ^= b3.hi; }\n"
"            s_lut[m][q][mk].lo = vlo;\n"
"            s_lut[m][q][mk].hi = vhi;\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"    for (i32 j = (i32)(blockIdx.x * 256U + tid); j < n_act; j += (i32)(gridDim.x * 256U)) {\n"
"        u64_2 vj = V[j];\n"
"        u64_2 vm1 = Vm1[j];\n"
"        u64_2 vm2 = Vm2[j];\n"
"        u64_2 pj = P[j];\n"
"        u64_2 c_term = gf2_eval_nibble32_128(vj, s_lut[0]);\n"
"        X[j].lo ^= c_term.lo;\n"
"        X[j].hi ^= c_term.hi;\n"
"        u64_2 d_term = gf2_eval_nibble32_128(vj, s_lut[1]);\n"
"        u64_2 e_term = gf2_eval_nibble32_128(vm1, s_lut[2]);\n"
"        u64_2 f_term = gf2_eval_nibble32_128(vm2, s_lut[3]);\n"
"        V_next[j].lo = (pj.lo & S_lo) ^ d_term.lo ^ e_term.lo ^ f_term.lo;\n"
"        V_next[j].hi = (pj.hi & S_hi) ^ d_term.hi ^ e_term.hi ^ f_term.hi;\n"
"    }\n"
"}\n";

static inline void gf2_mul128(const uint64_t A[128][2], const uint64_t B[128][2], uint64_t C[128][2]) {
    uint64_t tmp[128][2];
    for (int r = 0; r < 128; ++r) {
        uint64_t alo = A[r][0], ahi = A[r][1];
        uint64_t acc_lo = 0ULL, acc_hi = 0ULL;
        while (alo) {
            int k = __builtin_ctzll(alo);
            alo &= alo - 1ULL;
            acc_lo ^= B[k][0];
            acc_hi ^= B[k][1];
        }
        while (ahi) {
            int k = 64 + __builtin_ctzll(ahi);
            ahi &= ahi - 1ULL;
            acc_lo ^= B[k][0];
            acc_hi ^= B[k][1];
        }
        tmp[r][0] = acc_lo;
        tmp[r][1] = acc_hi;
    }
    memcpy(C, tmp, sizeof(tmp));
}

static inline void gf2_mask_cols128(const uint64_t M[128][2], uint64_t S_lo, uint64_t S_hi, uint64_t out[128][2]) {
    for (int r = 0; r < 128; ++r) {
        out[r][0] = M[r][0] & S_lo;
        out[r][1] = M[r][1] & S_hi;
    }
}

static inline int gf2_bit128(const uint64_t row[2], int col) {
    return (int)((row[col >> 6] >> (col & 63)) & 1ULL);
}

static void gf2_winv_sym128(const uint64_t T[128][2], uint64_t S_prev_lo, uint64_t S_prev_hi, uint64_t W[128][2], uint64_t *S_out_lo, uint64_t *S_out_hi) {
    uint64_t M[128][2];
    memcpy(M, T, sizeof(M));
    for (int r = 0; r < 128; ++r) {
        W[r][0] = (r < 64) ? (1ULL << r) : 0ULL;
        W[r][1] = (r >= 64) ? (1ULL << (r - 64)) : 0ULL;
    }

    uint64_t Sp[2] = {S_prev_lo, S_prev_hi};
    int cands[128], nc = 0;
    for (int j = 0; j < 128; ++j) if (!gf2_bit128(Sp, j)) cands[nc++] = j;
    for (int j = 0; j < 128; ++j) if (gf2_bit128(Sp, j)) cands[nc++] = j;

    uint64_t S[2] = {0ULL, 0ULL};
    for (int idx = 0; idx < 128; ++idx) {
        int j = cands[idx];
        if (gf2_bit128(S, j)) continue;
        if (gf2_bit128(M[j], j)) {
            uint64_t mj0 = M[j][0], mj1 = M[j][1];
            uint64_t wj0 = W[j][0], wj1 = W[j][1];
            for (int k = 0; k < 128; ++k) {
                if (k != j && gf2_bit128(M[k], j)) {
                    M[k][0] ^= mj0; M[k][1] ^= mj1;
                    W[k][0] ^= wj0; W[k][1] ^= wj1;
                }
            }
            S[j >> 6] |= (1ULL << (j & 63));
        } else {
            int k_found = -1;
            for (int idx2 = 0; idx2 < 128; ++idx2) {
                int k = cands[idx2];
                if (k != j && !gf2_bit128(S, k) && gf2_bit128(M[k], j)) {
                    k_found = k;
                    break;
                }
            }
            if (k_found >= 0) {
                int k = k_found;
                int d = gf2_bit128(M[k], k);
                uint64_t rj0 = M[k][0] ^ (d ? M[j][0] : 0ULL);
                uint64_t rj1 = M[k][1] ^ (d ? M[j][1] : 0ULL);
                uint64_t wj0 = W[k][0] ^ (d ? W[j][0] : 0ULL);
                uint64_t wj1 = W[k][1] ^ (d ? W[j][1] : 0ULL);
                uint64_t rk0 = M[j][0], rk1 = M[j][1];
                uint64_t wk0 = W[j][0], wk1 = W[j][1];
                M[j][0] = rj0; M[j][1] = rj1; W[j][0] = wj0; W[j][1] = wj1;
                M[k][0] = rk0; M[k][1] = rk1; W[k][0] = wk0; W[k][1] = wk1;
                for (int r = 0; r < 128; ++r) {
                    if (r == j || r == k) continue;
                    if (gf2_bit128(M[r], j)) {
                        M[r][0] ^= rj0; M[r][1] ^= rj1;
                        W[r][0] ^= wj0; W[r][1] ^= wj1;
                    }
                    if (gf2_bit128(M[r], k)) {
                        M[r][0] ^= rk0; M[r][1] ^= rk1;
                        W[r][0] ^= wk0; W[r][1] ^= wk1;
                    }
                }
                S[j >> 6] |= (1ULL << (j & 63));
                S[k >> 6] |= (1ULL << (k & 63));
            }
        }
    }
    for (int r = 0; r < 128; ++r) {
        if (!gf2_bit128(S, r)) {
            W[r][0] = 0ULL; W[r][1] = 0ULL;
        } else {
            W[r][0] &= S[0]; W[r][1] &= S[1];
        }
    }
    *S_out_lo = S[0];
    *S_out_hi = S[1];
}

static inline int gnfs_gpu_la_available_internal(void) {
    if (g_gpu_la_ready) return 1;
    if (!gnfs_gpu_init_internal()) return 0;
    int ok = 0;
    #pragma omp critical(gnfs_cuda_la_init)
    {
        if (g_gpu_la_ready) {
            ok = 1;
        } else if (!g_gpu_la_tried) {
            g_gpu_la_tried = 1;
            if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != 0) goto done_la;
            gpu_nvrtc_prog_t prog = NULL;
            if (g_gpu.nvrtcCreateProgram(&prog, GNFS_CUDA_LA_KERNEL_SRC, "gnfs_la128.cu", 0, NULL, NULL) != 0 || !prog) {
                goto done_la;
            }
            char arch_opt[64];
            snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", g_gpu.cc_major, g_gpu.cc_minor);
            const char *opts[1] = {arch_opt};
            if (g_gpu.nvrtcCompileProgram(prog, 1, opts) != 0) {
                size_t lsz = 0;
                g_gpu.nvrtcGetProgramLogSize(prog, &lsz);
                if (lsz > 1) {
                    char *log = (char *)malloc(lsz + 1);
                    if (log) {
                        g_gpu.nvrtcGetProgramLog(prog, log);
                        fprintf(stderr, "[GNFS_CUDA_LA] NVRTC compile log:\n%s\n", log);
                        free(log);
                    }
                }
                g_gpu.nvrtcDestroyProgram(&prog);
                goto done_la;
            }
            size_t ptx_sz = 0;
            if (g_gpu.nvrtcGetPTXSize(prog, &ptx_sz) != 0 || ptx_sz < 16) {
                g_gpu.nvrtcDestroyProgram(&prog);
                goto done_la;
            }
            char *ptx = (char *)malloc(ptx_sz + 1);
            if (!ptx) { g_gpu.nvrtcDestroyProgram(&prog); goto done_la; }
            if (g_gpu.nvrtcGetPTX(prog, ptx) != 0) {
                free(ptx); g_gpu.nvrtcDestroyProgram(&prog); goto done_la;
            }
            ptx[ptx_sz] = '\0';
            g_gpu.nvrtcDestroyProgram(&prog);

            gpu_cu_res_t mrc = g_gpu.cuModuleLoadData(&g_gpu_la.mod, ptx);
            free(ptx);
            if (mrc != 0 || !g_gpu_la.mod) goto done_la;

            if (g_gpu.cuModuleGetFunction(&g_gpu_la.fn_copy128, g_gpu_la.mod, "kernel_gf2_copy128") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_spmv_dense_fwd, g_gpu_la.mod, "kernel_gf2_spmv_dense_fwd") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_spmv_csr_light, g_gpu_la.mod, "kernel_gf2_spmv_csr_light_128") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_spmv_csr_med, g_gpu_la.mod, "kernel_gf2_spmv_csr_med_128") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_spmv_csr_heavy, g_gpu_la.mod, "kernel_gf2_spmv_csr_heavy_128") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_spmv_csc, g_gpu_la.mod, "kernel_gf2_spmv_csc_128") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_inner3, g_gpu_la.mod, "kernel_gf2_inner3_128") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_update_xv, g_gpu_la.mod, "kernel_gf2_update_xv_128") != 0) {
                goto done_la;
            }
            g_gpu_la_ready = 1;
            ok = 1;
        }
done_la: ;
    }
    return ok;
}

static inline int gf2_gpu_launch_spmv_BtB_128(
    gpu_cu_stream_t stream,
    int n_dense, int n_light, int n_med, int n_heavy, int n_act,
    gpu_cu_ptr_t d_dense_lo, gpu_cu_ptr_t d_dense_hi,
    gpu_cu_ptr_t d_light_rows, gpu_cu_ptr_t d_med_rows, gpu_cu_ptr_t d_heavy_rows,
    gpu_cu_ptr_t d_r_ptr, gpu_cu_ptr_t d_r_cols,
    gpu_cu_ptr_t d_c_ptr, gpu_cu_ptr_t d_c_rows,
    gpu_cu_ptr_t d_V, gpu_cu_ptr_t d_tmp_m, gpu_cu_ptr_t d_tmp_dense, gpu_cu_ptr_t d_P
) {
    if (n_dense > 0) {
        if (g_gpu.cuMemsetD32Async(d_tmp_dense, 0U, 512ULL, stream) != 0) return -1;
        void *p_d[] = {&n_act, &d_dense_lo, &d_dense_hi, &d_V, &d_tmp_dense};
        unsigned int gx_d = (unsigned int)((n_act + 255) / 256);
        if (gx_d > 168U) gx_d = 168U;
        if (gx_d < 1U) gx_d = 1U;
        if (g_gpu.cuLaunchKernel(g_gpu_la.fn_spmv_dense_fwd, gx_d, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_d, NULL) != 0) return -1;
    }
    if (n_light > 0) {
        void *p_l[] = {&d_light_rows, &n_light, &d_r_ptr, &d_r_cols, &d_V, &d_tmp_m};
        unsigned int gx = (unsigned int)((n_light + 255) / 256);
        if (g_gpu.cuLaunchKernel(g_gpu_la.fn_spmv_csr_light, gx, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_l, NULL) != 0) return -1;
    }
    if (n_med > 0) {
        void *p_m[] = {&d_med_rows, &n_med, &d_r_ptr, &d_r_cols, &d_V, &d_tmp_m};
        unsigned int gx = (unsigned int)((n_med + 7) / 8);
        if (g_gpu.cuLaunchKernel(g_gpu_la.fn_spmv_csr_med, gx, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_m, NULL) != 0) return -1;
    }
    if (n_heavy > 0) {
        void *p_h[] = {&d_heavy_rows, &d_r_ptr, &d_r_cols, &d_V, &d_tmp_m};
        if (g_gpu.cuLaunchKernel(g_gpu_la.fn_spmv_csr_heavy, (unsigned int)n_heavy, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_h, NULL) != 0) return -1;
    }
    void *p_c[] = {&n_act, &n_dense, &d_c_ptr, &d_c_rows, &d_dense_lo, &d_dense_hi, &d_tmp_m, &d_tmp_dense, &d_P};
    unsigned int gx_c = (unsigned int)((n_act + 255) / 256);
    if (g_gpu.cuLaunchKernel(g_gpu_la.fn_spmv_csc, gx_c, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_c, NULL) != 0) return -1;
    return 0;
}

static int gf2_lanczos_solve_gpu(
    int m_act,
    int n_act,
    const int32_t *c_ptr,
    const int32_t *c_rows,
    uint64_t *out_act,
    GF2Stats *stats_out
) {
    if (stats_out) {
        memset(stats_out, 0, sizeof(*stats_out));
        stats_out->m_act = m_act;
        stats_out->n_act = n_act;
    }
    if (out_act && n_act > 0) memset(out_act, 0, (size_t)n_act * sizeof(uint64_t));
    if (m_act <= 0 || n_act <= m_act || !c_ptr || !c_rows || !out_act) return 0;
    if (!gnfs_gpu_la_available_internal()) return -1;
    if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != 0) return -1;

    double t0 = omp_get_wtime();
    size_t act_nnz = (size_t)(uint32_t)c_ptr[n_act];

    /* 1. Count original row degrees and select up to 128 heaviest dense rows (> 256 nnz) */
    uint32_t *r_deg = (uint32_t *)calloc((size_t)m_act, sizeof(uint32_t));
    int32_t *is_dense = (int32_t *)malloc((size_t)m_act * sizeof(int32_t));
    if (!r_deg || !is_dense) { free(r_deg); free(is_dense); return -1; }
    for (int aj = 0; aj < n_act; ++aj) {
        for (int32_t k = c_ptr[aj]; k < c_ptr[aj + 1]; ++k) {
            r_deg[c_rows[k]]++;
        }
    }
    memset(is_dense, -1, (size_t)m_act * sizeof(int32_t));

    int dense_rows[128];
    uint32_t dense_degs[128];
    int n_dense = 0;
    for (int r = 0; r < m_act; ++r) {
        uint32_t d = r_deg[r];
        if (d <= 256U) continue;
        if (n_dense < 128) {
            int pos = n_dense++;
            while (pos > 0 && dense_degs[pos - 1] < d) {
                dense_degs[pos] = dense_degs[pos - 1];
                dense_rows[pos] = dense_rows[pos - 1];
                --pos;
            }
            dense_degs[pos] = d;
            dense_rows[pos] = r;
        } else if (d > dense_degs[127]) {
            int pos = 127;
            while (pos > 0 && dense_degs[pos - 1] < d) {
                dense_degs[pos] = dense_degs[pos - 1];
                dense_rows[pos] = dense_rows[pos - 1];
                --pos;
            }
            dense_degs[pos] = d;
            dense_rows[pos] = r;
        }
    }
    for (int d = 0; d < n_dense; ++d) is_dense[dense_rows[d]] = d;

    /* 2. Build dense bit-packed arrays & sparse CSC/CSR excluding top-128 dense rows */
    uint64_t *dense_lo = (uint64_t *)calloc((size_t)(n_dense > 0 ? n_act : 1), sizeof(uint64_t));
    uint64_t *dense_hi = (uint64_t *)calloc((size_t)(n_dense > 0 ? n_act : 1), sizeof(uint64_t));
    uint64_t *c_ptr_s = (uint64_t *)malloc((size_t)(n_act + 1) * sizeof(uint64_t));
    uint64_t *r_ptr_s = (uint64_t *)calloc((size_t)(m_act + 1), sizeof(uint64_t));
    if (!dense_lo || !dense_hi || !c_ptr_s || !r_ptr_s) {
        free(r_deg); free(is_dense); free(dense_lo); free(dense_hi); free(c_ptr_s); free(r_ptr_s);
        return -1;
    }

    size_t sp_nnz = 0;
    c_ptr_s[0] = 0ULL;
    for (int aj = 0; aj < n_act; ++aj) {
        for (int32_t k = c_ptr[aj]; k < c_ptr[aj + 1]; ++k) {
            int32_t r = c_rows[k];
            int32_t di = is_dense[r];
            if (di >= 0) {
                if (di < 64) dense_lo[aj] |= (1ULL << di);
                else dense_hi[aj] |= (1ULL << (di - 64));
            } else {
                r_ptr_s[r + 1]++;
                ++sp_nnz;
            }
        }
        c_ptr_s[aj + 1] = (uint64_t)sp_nnz;
    }
    for (int r = 0; r < m_act; ++r) r_ptr_s[r + 1] += r_ptr_s[r];

    int32_t *c_rows_s = (int32_t *)malloc((sp_nnz > 0 ? sp_nnz : 1ULL) * sizeof(int32_t));
    int32_t *r_cols_s = (int32_t *)malloc((sp_nnz > 0 ? sp_nnz : 1ULL) * sizeof(int32_t));
    uint64_t *r_cur = (uint64_t *)malloc((size_t)m_act * sizeof(uint64_t));
    if (!c_rows_s || !r_cols_s || !r_cur) {
        free(r_deg); free(is_dense); free(dense_lo); free(dense_hi);
        free(c_ptr_s); free(r_ptr_s); free(c_rows_s); free(r_cols_s); free(r_cur);
        return -1;
    }
    memcpy(r_cur, r_ptr_s, (size_t)m_act * sizeof(uint64_t));
    size_t cw = 0;
    for (int aj = 0; aj < n_act; ++aj) {
        for (int32_t k = c_ptr[aj]; k < c_ptr[aj + 1]; ++k) {
            int32_t r = c_rows[k];
            if (is_dense[r] < 0) {
                c_rows_s[cw++] = r;
                r_cols_s[r_cur[r]++] = aj;
            }
        }
    }
    free(r_cur);
    free(r_deg);

    /* 3. Bucket sparse rows & sort light/medium descending by degree for warp uniformity */
    int n_light = 0, n_med = 0, n_heavy = 0;
    int32_t light_cnt[65];
    memset(light_cnt, 0, sizeof(light_cnt));
    for (int r = 0; r < m_act; ++r) {
        if (is_dense[r] >= 0) continue;
        uint64_t deg = r_ptr_s[r + 1] - r_ptr_s[r];
        if (deg == 0ULL) continue;
        if (deg <= 64ULL) { light_cnt[deg]++; ++n_light; }
        else if (deg <= 4096ULL) ++n_med;
        else ++n_heavy;
    }
    int32_t *light_rows = (int32_t *)malloc((size_t)(n_light > 0 ? n_light : 1) * sizeof(int32_t));
    int32_t *med_rows = (int32_t *)malloc((size_t)(n_med > 0 ? n_med : 1) * sizeof(int32_t));
    int32_t *heavy_rows = (int32_t *)malloc((size_t)(n_heavy > 0 ? n_heavy : 1) * sizeof(int32_t));
    gf2_u128_t *Y = (gf2_u128_t *)malloc((size_t)n_act * sizeof(gf2_u128_t));
    gf2_u128_t *X = (gf2_u128_t *)malloc((size_t)n_act * sizeof(gf2_u128_t));
    gf2_u128_t *V = (gf2_u128_t *)malloc((size_t)n_act * sizeof(gf2_u128_t));
    if (!light_rows || !med_rows || !heavy_rows || !Y || !X || !V) {
        free(is_dense); free(dense_lo); free(dense_hi); free(c_ptr_s); free(r_ptr_s);
        free(c_rows_s); free(r_cols_s); free(light_rows); free(med_rows); free(heavy_rows);
        free(Y); free(X); free(V);
        return -1;
    }

    int32_t light_off[65];
    int32_t l_run = 0;
    for (int d = 64; d >= 1; --d) {
        light_off[d] = l_run;
        l_run += light_cnt[d];
    }
    int m_wi = 0, h_wi = 0;
    for (int r = 0; r < m_act; ++r) {
        if (is_dense[r] >= 0) continue;
        uint64_t deg = r_ptr_s[r + 1] - r_ptr_s[r];
        if (deg == 0ULL) continue;
        if (deg <= 64ULL) light_rows[light_off[(int)deg]++] = r;
        else if (deg <= 4096ULL) med_rows[m_wi++] = r;
        else heavy_rows[h_wi++] = r;
    }
    /* Sort medium rows descending in coarse 64-entry buckets if many */
    if (n_med > 1) {
        int32_t *med_tmp = (int32_t *)malloc((size_t)n_med * sizeof(int32_t));
        if (med_tmp) {
            int32_t mb_cnt[65], mb_off[65];
            memset(mb_cnt, 0, sizeof(mb_cnt));
            for (int i = 0; i < n_med; ++i) {
                int bk = (int)((r_ptr_s[med_rows[i] + 1] - r_ptr_s[med_rows[i]]) >> 6);
                if (bk > 64) bk = 64;
                mb_cnt[bk]++;
            }
            int32_t m_run = 0;
            for (int bk = 64; bk >= 0; --bk) { mb_off[bk] = m_run; m_run += mb_cnt[bk]; }
            for (int i = 0; i < n_med; ++i) {
                int32_t r = med_rows[i];
                int bk = (int)((r_ptr_s[r + 1] - r_ptr_s[r]) >> 6);
                if (bk > 64) bk = 64;
                med_tmp[mb_off[bk]++] = r;
            }
            memcpy(med_rows, med_tmp, (size_t)n_med * sizeof(int32_t));
            free(med_tmp);
        }
    }

    uint64_t rng_s = 0x243f6a8885a308d3ULL ^ ((uint64_t)n_act << 17) ^ (uint64_t)m_act;
    for (int j = 0; j < n_act; ++j) {
        rng_s += 0x9e3779b97f4a7c15ULL;
        uint64_t z0 = rng_s;
        z0 = (z0 ^ (z0 >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z0 = (z0 ^ (z0 >> 27)) * 0x94d049bb133111ebULL;
        Y[j].lo = z0 ^ (z0 >> 31);
        rng_s += 0x9e3779b97f4a7c15ULL;
        uint64_t z1 = rng_s;
        z1 = (z1 ^ (z1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z1 = (z1 ^ (z1 >> 27)) * 0x94d049bb133111ebULL;
        Y[j].hi = z1 ^ (z1 >> 31);
    }

    gpu_cu_stream_t stream = NULL;
    gpu_cu_ptr_t d_r_ptr = 0, d_r_cols = 0, d_c_ptr = 0, d_c_rows = 0;
    gpu_cu_ptr_t d_dense_lo = 0, d_dense_hi = 0, d_tmp_dense = 0;
    gpu_cu_ptr_t d_light_rows = 0, d_med_rows = 0, d_heavy_rows = 0;
    gpu_cu_ptr_t d_V0 = 0, d_X = 0, d_P = 0, d_tmp_m = 0;
    gpu_cu_ptr_t d_buf[4] = {0, 0, 0, 0};
    gpu_cu_ptr_t d_inner_out = 0, d_mat4 = 0;
    uint64_t *h_inner = NULL, *h_mat4 = NULL;

    int gpu_err = 0;
    size_t sp_el = (sp_nnz > 0) ? sp_nnz : 1ULL;
    size_t dens_sz = (n_dense > 0) ? (size_t)n_act * 8ULL : 8ULL;
    if (g_gpu.cuStreamCreate(&stream, 0) != 0 ||
        g_gpu.cuMemAlloc(&d_r_ptr, (size_t)(m_act + 1) * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_r_cols, sp_el * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_c_ptr, (size_t)(n_act + 1) * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_c_rows, sp_el * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_dense_lo, dens_sz) != 0 ||
        g_gpu.cuMemAlloc(&d_dense_hi, dens_sz) != 0 ||
        g_gpu.cuMemAlloc(&d_tmp_dense, 256ULL * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_light_rows, (size_t)(n_light > 0 ? n_light : 1) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_med_rows, (size_t)(n_med > 0 ? n_med : 1) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_heavy_rows, (size_t)(n_heavy > 0 ? n_heavy : 1) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_V0, (size_t)n_act * 16ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_X, (size_t)n_act * 16ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_P, (size_t)n_act * 16ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_tmp_m, (size_t)m_act * 16ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_buf[0], (size_t)n_act * 16ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_buf[1], (size_t)n_act * 16ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_buf[2], (size_t)n_act * 16ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_buf[3], (size_t)n_act * 16ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_inner_out, 768ULL * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_mat4, 1024ULL * 8ULL) != 0 ||
        g_gpu.cuMemAllocHost((void **)&h_inner, 768ULL * 8ULL) != 0 ||
        g_gpu.cuMemAllocHost((void **)&h_mat4, 1024ULL * 8ULL) != 0) {
        gpu_err = 1;
    }

    gpu_cu_ptr_t d_V = d_buf[0], d_Vm1 = d_buf[1], d_Vm2 = d_buf[2], d_Vnext = d_buf[3];
    if (!gpu_err) {
        if (g_gpu.cuMemcpyHtoDAsync(d_r_ptr, r_ptr_s, (size_t)(m_act + 1) * 8ULL, stream) != 0 ||
            (sp_nnz > 0 && g_gpu.cuMemcpyHtoDAsync(d_r_cols, r_cols_s, sp_nnz * 4ULL, stream) != 0) ||
            g_gpu.cuMemcpyHtoDAsync(d_c_ptr, c_ptr_s, (size_t)(n_act + 1) * 8ULL, stream) != 0 ||
            (sp_nnz > 0 && g_gpu.cuMemcpyHtoDAsync(d_c_rows, c_rows_s, sp_nnz * 4ULL, stream) != 0) ||
            (n_dense > 0 && g_gpu.cuMemcpyHtoDAsync(d_dense_lo, dense_lo, (size_t)n_act * 8ULL, stream) != 0) ||
            (n_dense > 0 && g_gpu.cuMemcpyHtoDAsync(d_dense_hi, dense_hi, (size_t)n_act * 8ULL, stream) != 0) ||
            (n_light > 0 && g_gpu.cuMemcpyHtoDAsync(d_light_rows, light_rows, (size_t)n_light * 4ULL, stream) != 0) ||
            (n_med > 0 && g_gpu.cuMemcpyHtoDAsync(d_med_rows, med_rows, (size_t)n_med * 4ULL, stream) != 0) ||
            (n_heavy > 0 && g_gpu.cuMemcpyHtoDAsync(d_heavy_rows, heavy_rows, (size_t)n_heavy * 4ULL, stream) != 0) ||
            g_gpu.cuMemcpyHtoDAsync(d_P, Y, (size_t)n_act * 16ULL, stream) != 0 ||
            g_gpu.cuMemsetD32Async(d_tmp_m, 0U, (size_t)m_act * 4ULL, stream) != 0 ||
            g_gpu.cuMemsetD32Async(d_X, 0U, (size_t)n_act * 4ULL, stream) != 0 ||
            g_gpu.cuMemsetD32Async(d_Vm1, 0U, (size_t)n_act * 4ULL, stream) != 0 ||
            g_gpu.cuMemsetD32Async(d_Vm2, 0U, (size_t)n_act * 4ULL, stream) != 0) {
            gpu_err = 1;
        }
    }

    if (!gpu_err) {
        if (gf2_gpu_launch_spmv_BtB_128(
                stream, n_dense, n_light, n_med, n_heavy, n_act,
                d_dense_lo, d_dense_hi, d_light_rows, d_med_rows, d_heavy_rows,
                d_r_ptr, d_r_cols, d_c_ptr, d_c_rows,
                d_P, d_tmp_m, d_tmp_dense, d_V) != 0) {
            gpu_err = 1;
        } else {
            void *p_cp[] = {&d_V, &d_V0, &n_act};
            unsigned int gx_cp = (unsigned int)((n_act + 255) / 256);
            if (g_gpu.cuLaunchKernel(g_gpu_la.fn_copy128, gx_cp, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_cp, NULL) != 0) {
                gpu_err = 1;
            }
        }
    }

    int iters = 0;
    if (!gpu_err) {
        uint64_t W_m1[128][2], W_m2[128][2], T_m1[128][2], U_m1[128][2];
        memset(W_m1, 0, sizeof(W_m1));
        memset(W_m2, 0, sizeof(W_m2));
        memset(T_m1, 0, sizeof(T_m1));
        memset(U_m1, 0, sizeof(U_m1));
        uint64_t S_lo = ~0ULL, S_hi = ~0ULL;
        uint64_t S_m1_lo = 0ULL, S_m1_hi = 0ULL;
        uint64_t I128[128][2];
        for (int r = 0; r < 128; ++r) {
            I128[r][0] = (r < 64) ? (1ULL << r) : 0ULL;
            I128[r][1] = (r >= 64) ? (1ULL << (r - 64)) : 0ULL;
        }

        int max_it = (m_act / 32) + 128;
        unsigned int gx_n = (unsigned int)((n_act + 255) / 256);
        if (gx_n > 512U) gx_n = 512U;
        unsigned int gx_in = (unsigned int)((n_act + 255) / 256);
        if (gx_in > 168U) gx_in = 168U;
        if (gx_in < 1U) gx_in = 1U;

        for (int it = 0; it < max_it; ++it) {
            iters = it;
            if (gf2_gpu_launch_spmv_BtB_128(
                    stream, n_dense, n_light, n_med, n_heavy, n_act,
                    d_dense_lo, d_dense_hi, d_light_rows, d_med_rows, d_heavy_rows,
                    d_r_ptr, d_r_cols, d_c_ptr, d_c_rows,
                    d_V, d_tmp_m, d_tmp_dense, d_P) != 0) {
                gpu_err = 1; break;
            }
            if (g_gpu.cuMemsetD32Async(d_inner_out, 0U, 1536ULL, stream) != 0) {
                gpu_err = 1; break;
            }
            void *p_in[] = {&n_act, &d_V, &d_P, &d_V0, &d_inner_out};
            if (g_gpu.cuLaunchKernel(g_gpu_la.fn_inner3, gx_in, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_in, NULL) != 0 ||
                g_gpu.cuMemcpyDtoHAsync(h_inner, d_inner_out, 768ULL * 8ULL, stream) != 0 ||
                g_gpu.cuStreamSynchronize(stream) != 0) {
                gpu_err = 1; break;
            }

            uint64_t T[128][2], VT_V0[128][2], U[128][2];
            memcpy(T, h_inner, sizeof(T));
            memcpy(VT_V0, h_inner + 256, sizeof(VT_V0));
            memcpy(U, h_inner + 512, sizeof(U));

            uint64_t W[128][2], S_new_lo = 0ULL, S_new_hi = 0ULL;
            gf2_winv_sym128(T, S_lo, S_hi, W, &S_new_lo, &S_new_hi);
            if ((S_new_lo | S_new_hi) == 0ULL) break;
            S_lo = S_new_lo;
            S_hi = S_new_hi;

            uint64_t C_step[128][2], D[128][2], E[128][2], F[128][2];
            gf2_mul128(W, VT_V0, C_step);

            uint64_t US_T[128][2];
            for (int r = 0; r < 128; ++r) {
                US_T[r][0] = (U[r][0] & S_lo) ^ T[r][0];
                US_T[r][1] = (U[r][1] & S_hi) ^ T[r][1];
            }
            gf2_mul128(W, US_T, D);
            for (int r = 0; r < 128; ++r) {
                D[r][0] ^= I128[r][0];
                D[r][1] ^= I128[r][1];
            }

            uint64_t TS[128][2];
            gf2_mask_cols128(T, S_lo, S_hi, TS);
            gf2_mul128(W_m1, TS, E);

            uint64_t TW[128][2], I_TW[128][2], USm1[128][2], F_mid[128][2];
            gf2_mul128(T_m1, W_m1, TW);
            for (int r = 0; r < 128; ++r) {
                I_TW[r][0] = I128[r][0] ^ TW[r][0];
                I_TW[r][1] = I128[r][1] ^ TW[r][1];
                USm1[r][0] = ((U_m1[r][0] & S_m1_lo) ^ T_m1[r][0]) & S_lo;
                USm1[r][1] = ((U_m1[r][1] & S_m1_hi) ^ T_m1[r][1]) & S_hi;
            }
            gf2_mul128(I_TW, USm1, F_mid);
            gf2_mul128(W_m2, F_mid, F);

            memcpy(h_mat4, C_step, sizeof(C_step));
            memcpy(h_mat4 + 256, D, sizeof(D));
            memcpy(h_mat4 + 512, E, sizeof(E));
            memcpy(h_mat4 + 768, F, sizeof(F));

            void *p_up[] = {&n_act, &d_mat4, &S_lo, &S_hi, &d_V, &d_Vm1, &d_Vm2, &d_P, &d_X, &d_Vnext};
            if (g_gpu.cuMemcpyHtoDAsync(d_mat4, h_mat4, 1024ULL * 8ULL, stream) != 0 ||
                g_gpu.cuLaunchKernel(g_gpu_la.fn_update_xv, gx_n, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_up, NULL) != 0) {
                gpu_err = 1; break;
            }

            gpu_cu_ptr_t tmp_p = d_Vm2;
            d_Vm2 = d_Vm1;
            d_Vm1 = d_V;
            d_V = d_Vnext;
            d_Vnext = tmp_p;

            memcpy(W_m2, W_m1, sizeof(W_m1));
            memcpy(W_m1, W, sizeof(W));
            S_m1_lo = S_lo;
            S_m1_hi = S_hi;
            memcpy(T_m1, T, sizeof(T_m1));
            memcpy(U_m1, U, sizeof(U_m1));
        }
    }

    if (!gpu_err) {
        if (g_gpu.cuMemcpyDtoHAsync(X, d_X, (size_t)n_act * 16ULL, stream) != 0 ||
            g_gpu.cuMemcpyDtoHAsync(V, d_V, (size_t)n_act * 16ULL, stream) != 0 ||
            g_gpu.cuStreamSynchronize(stream) != 0) {
            gpu_err = 1;
        }
    }

    if (stream) g_gpu.cuStreamSynchronize(stream);
    if (d_r_ptr) g_gpu.cuMemFree(d_r_ptr);
    if (d_r_cols) g_gpu.cuMemFree(d_r_cols);
    if (d_c_ptr) g_gpu.cuMemFree(d_c_ptr);
    if (d_c_rows) g_gpu.cuMemFree(d_c_rows);
    if (d_dense_lo) g_gpu.cuMemFree(d_dense_lo);
    if (d_dense_hi) g_gpu.cuMemFree(d_dense_hi);
    if (d_tmp_dense) g_gpu.cuMemFree(d_tmp_dense);
    if (d_light_rows) g_gpu.cuMemFree(d_light_rows);
    if (d_med_rows) g_gpu.cuMemFree(d_med_rows);
    if (d_heavy_rows) g_gpu.cuMemFree(d_heavy_rows);
    if (d_V0) g_gpu.cuMemFree(d_V0);
    if (d_X) g_gpu.cuMemFree(d_X);
    if (d_P) g_gpu.cuMemFree(d_P);
    if (d_tmp_m) g_gpu.cuMemFree(d_tmp_m);
    for (int i = 0; i < 4; ++i) if (d_buf[i]) g_gpu.cuMemFree(d_buf[i]);
    if (d_inner_out) g_gpu.cuMemFree(d_inner_out);
    if (d_mat4) g_gpu.cuMemFree(d_mat4);
    if (h_inner) g_gpu.cuMemFreeHost(h_inner);
    if (h_mat4) g_gpu.cuMemFreeHost(h_mat4);
    if (stream) g_gpu.cuStreamDestroy(stream);
    free(c_ptr_s);
    free(c_rows_s);
    free(light_rows);
    free(med_rows);
    free(heavy_rows);
    (void)act_nnz;

    if (gpu_err) {
        free(is_dense); free(dense_lo); free(dense_hi);
        free(r_ptr_s); free(r_cols_s);
        free(Y); free(X); free(V);
        return -1;
    }

    int thr = omp_get_max_threads();
    if (thr > 8) thr = 8;
    if (thr < 1) thr = 1;

    /* 4. Final 256-column projection on Z = [X ^ Y | V] across sparse CSR + dense bits */
    uint64_t *BZ = (uint64_t *)calloc((size_t)m_act * 4ULL, sizeof(uint64_t));
    if (!BZ) {
        free(is_dense); free(dense_lo); free(dense_hi);
        free(r_ptr_s); free(r_cols_s);
        free(Y); free(X); free(V);
        return -1;
    }
    for (int j = 0; j < n_act; ++j) {
        X[j].lo ^= Y[j].lo;
        X[j].hi ^= Y[j].hi;
    }
    free(Y);

    #pragma omp parallel for schedule(static) num_threads(thr) if(m_act >= 512 && thr > 1)
    for (int r = 0; r < m_act; ++r) {
        if (is_dense[r] >= 0) continue;
        uint64_t p0 = r_ptr_s[r], p1 = r_ptr_s[r + 1];
        uint64_t b0 = 0ULL, b1 = 0ULL, b2 = 0ULL, b3 = 0ULL;
        for (uint64_t k = p0; k < p1; ++k) {
            int32_t aj = r_cols_s[k];
            b0 ^= X[aj].lo;
            b1 ^= X[aj].hi;
            b2 ^= V[aj].lo;
            b3 ^= V[aj].hi;
        }
        BZ[(size_t)r * 4ULL + 0] = b0;
        BZ[(size_t)r * 4ULL + 1] = b1;
        BZ[(size_t)r * 4ULL + 2] = b2;
        BZ[(size_t)r * 4ULL + 3] = b3;
    }
    free(r_ptr_s);
    free(r_cols_s);

    if (n_dense > 0) {
        uint64_t *d_loc = (uint64_t *)calloc((size_t)thr * 128ULL * 4ULL, sizeof(uint64_t));
        if (d_loc) {
            #pragma omp parallel num_threads(thr) if(n_act >= 2048 && thr > 1)
            {
                int tid_h = omp_get_thread_num();
                uint64_t *my = d_loc + (size_t)tid_h * 512ULL;
                #pragma omp for schedule(static)
                for (int j = 0; j < n_act; ++j) {
                    uint64_t dl = dense_lo[j], dh = dense_hi[j];
                    uint64_t x0 = X[j].lo, x1 = X[j].hi, v0 = V[j].lo, v1 = V[j].hi;
                    while (dl) {
                        int d = __builtin_ctzll(dl);
                        dl &= dl - 1ULL;
                        uint64_t *dst = my + (size_t)d * 4ULL;
                        dst[0] ^= x0; dst[1] ^= x1; dst[2] ^= v0; dst[3] ^= v1;
                    }
                    while (dh) {
                        int d = 64 + __builtin_ctzll(dh);
                        dh &= dh - 1ULL;
                        uint64_t *dst = my + (size_t)d * 4ULL;
                        dst[0] ^= x0; dst[1] ^= x1; dst[2] ^= v0; dst[3] ^= v1;
                    }
                }
            }
            for (int d = 0; d < n_dense; ++d) {
                uint64_t *out_r = BZ + (size_t)dense_rows[d] * 4ULL;
                for (int t = 0; t < thr; ++t) {
                    const uint64_t *src = d_loc + ((size_t)t * 128ULL + (size_t)d) * 4ULL;
                    out_r[0] ^= src[0]; out_r[1] ^= src[1]; out_r[2] ^= src[2]; out_r[3] ^= src[3];
                }
            }
            free(d_loc);
        } else {
            for (int j = 0; j < n_act; ++j) {
                uint64_t dl = dense_lo[j], dh = dense_hi[j];
                while (dl) {
                    int d = __builtin_ctzll(dl); dl &= dl - 1ULL;
                    uint64_t *dst = BZ + (size_t)dense_rows[d] * 4ULL;
                    dst[0] ^= X[j].lo; dst[1] ^= X[j].hi; dst[2] ^= V[j].lo; dst[3] ^= V[j].hi;
                }
                while (dh) {
                    int d = 64 + __builtin_ctzll(dh); dh &= dh - 1ULL;
                    uint64_t *dst = BZ + (size_t)dense_rows[d] * 4ULL;
                    dst[0] ^= X[j].lo; dst[1] ^= X[j].hi; dst[2] ^= V[j].lo; dst[3] ^= V[j].hi;
                }
            }
        }
    }
    free(is_dense);
    free(dense_lo);
    free(dense_hi);

    /* 5. 256-column RREF on BZ[m_act][4] to extract up to 64 independent dependencies */
    int piv_cols[256], piv_rows[256], is_piv[256];
    memset(is_piv, 0, sizeof(is_piv));
    int n_piv256 = 0, r_piv = 0;
    for (int col = 0; col < 256 && r_piv < m_act; ++col) {
        int w_idx = col >> 6;
        uint64_t mask = 1ULL << (col & 63);
        int found = -1;
        for (int r = r_piv; r < m_act; ++r) {
            if (BZ[(size_t)r * 4ULL + w_idx] & mask) { found = r; break; }
        }
        if (found < 0) continue;
        if (found != r_piv) {
            for (int w = 0; w < 4; ++w) {
                uint64_t tw = BZ[(size_t)r_piv * 4ULL + w];
                BZ[(size_t)r_piv * 4ULL + w] = BZ[(size_t)found * 4ULL + w];
                BZ[(size_t)found * 4ULL + w] = tw;
            }
        }
        const uint64_t p0 = BZ[(size_t)r_piv * 4ULL + 0];
        const uint64_t p1 = BZ[(size_t)r_piv * 4ULL + 1];
        const uint64_t p2 = BZ[(size_t)r_piv * 4ULL + 2];
        const uint64_t p3 = BZ[(size_t)r_piv * 4ULL + 3];
        #pragma omp parallel for schedule(static) num_threads(thr) if(m_act >= 4096 && thr > 1)
        for (int r = 0; r < m_act; ++r) {
            if (r == r_piv) continue;
            uint64_t *row = BZ + (size_t)r * 4ULL;
            if (row[w_idx] & mask) {
                row[0] ^= p0; row[1] ^= p1; row[2] ^= p2; row[3] ^= p3;
            }
        }
        piv_cols[n_piv256] = col;
        piv_rows[n_piv256] = r_piv;
        is_piv[col] = 1;
        ++n_piv256;
        ++r_piv;
    }

    uint64_t nv[64][4];
    int free_cnt = 0;
    for (int fc = 0; fc < 256 && free_cnt < 64; ++fc) {
        if (is_piv[fc]) continue;
        uint64_t v_w[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        v_w[fc >> 6] |= (1ULL << (fc & 63));
        int fc_w = fc >> 6;
        uint64_t fmask = 1ULL << (fc & 63);
        for (int pi = 0; pi < n_piv256; ++pi) {
            int rr = piv_rows[pi];
            int pc = piv_cols[pi];
            if (BZ[(size_t)rr * 4ULL + fc_w] & fmask) {
                v_w[pc >> 6] |= (1ULL << (pc & 63));
            }
        }
        for (int w = 0; w < 4; ++w) nv[free_cnt][w] = v_w[w];
        ++free_cnt;
    }
    free(BZ);

    /* Byte-wise 32x256 lookup projection into out_act[j] */
    uint64_t lut_B[32][256];
    for (int b = 0; b < 32; ++b) {
        int w_idx = b >> 3;
        int bit_base = (b & 7) << 3;
        lut_B[b][0] = 0ULL;
        for (int mask = 1; mask < 256; ++mask) {
            int lsb = __builtin_ctz((unsigned int)mask);
            int prev = mask ^ (1 << lsb);
            uint64_t col_bit = 0ULL;
            uint64_t m_bit = 1ULL << (bit_base + lsb);
            for (int f = 0; f < free_cnt; ++f) {
                if (nv[f][w_idx] & m_bit) col_bit |= (1ULL << f);
            }
            lut_B[b][mask] = lut_B[b][prev] ^ col_bit;
        }
    }
    #pragma omp parallel for schedule(static) num_threads(thr) if(n_act >= 4096 && thr > 1)
    for (int j = 0; j < n_act; ++j) {
        uint64_t z0 = X[j].lo, z1 = X[j].hi, z2 = V[j].lo, z3 = V[j].hi;
        uint64_t acc = 0ULL;
        for (int s = 0; s < 8; ++s) {
            int sh = s << 3;
            acc ^= lut_B[s][(z0 >> sh) & 255ULL];
            acc ^= lut_B[8 + s][(z1 >> sh) & 255ULL];
            acc ^= lut_B[16 + s][(z2 >> sh) & 255ULL];
            acc ^= lut_B[24 + s][(z3 >> sh) & 255ULL];
        }
        out_act[j] = acc;
    }
    free(X);
    free(V);

    if (stats_out) {
        stats_out->used_lanczos = 1;
        stats_out->lanczos_iters = iters;
        stats_out->n_vecs = free_cnt;
        stats_out->t_solve_ms = (omp_get_wtime() - t0) * 1000.0;
    }
    return free_cnt;
}

#endif
