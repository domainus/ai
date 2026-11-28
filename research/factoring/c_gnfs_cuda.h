#ifndef C_GNFS_CUDA_H
#define C_GNFS_CUDA_H

#include <dirent.h>
#include <dlfcn.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* Native RTX 5080 (Blackwell compute_120) CUDA Driver + NVRTC SQ Siever     */
/* Zero nvcc / zero PyTorch dependency — loads libcuda.so.1 & libnvrtc.so.13 */
/* ========================================================================= */

#define GPU_REG_SIZE        16384
#define GPU_CAP_BKT         16384
#define GPU_MAX_ALW         64
#define GPU_MAX_DIVJ        64
#define GPU_CAP_HITS        24
#define GPU_MAX_REG_SURV    512
#define GPU_MAX_BATCH_SURV  262144

typedef struct {
    int64_t u0, v0, u1, v1;
    uint64_t q;
    double log2_q;
} GPUSQDesc;

typedef struct {
    double dc[6];
    double fudge;
    int32_t dcoeffs_shift;
    int32_t deg;
    int32_t split_idx;
    int32_t bk_e;
} GPUSideConst;

typedef struct {
    double dc[6];
    double fudge;
    int32_t dcoeffs_shift;
    int32_t deg;
    int32_t split_idx;
    int32_t bk_e;
    const uint32_t *sieve_p;
    const uint32_t *sieve_r;
    const uint64_t *sieve_mu64;
    const uint8_t *sieve_logp;
} GNFSGpuSideInput;

typedef struct {
    int32_t sq_local;
    int32_t reg;
    uint16_t pos;
    uint8_t cnt0;
    uint8_t cnt1;
    uint8_t ovf0;
    uint8_t ovf1;
    uint8_t _pad[2];
    int32_t hits0[GPU_CAP_HITS];
    int32_t hits1[GPU_CAP_HITS];
} GPUSurvivor;

/* Minimal CUDA Driver & NVRTC typedefs (avoid compile-time header dependency) */
typedef int gpu_cu_res_t;
typedef int gpu_cu_dev_t;
typedef void *gpu_cu_ctx_t;
typedef void *gpu_cu_mod_t;
typedef void *gpu_cu_fn_t;
typedef void *gpu_cu_stream_t;
typedef uint64_t gpu_cu_ptr_t;
typedef void *gpu_nvrtc_prog_t;
typedef int gpu_nvrtc_res_t;

typedef struct {
    void *cu_lib;
    void *nvrtc_lib;
    gpu_cu_dev_t dev;
    gpu_cu_ctx_t ctx;
    gpu_cu_mod_t mod;
    gpu_cu_fn_t fn_setup;
    gpu_cu_fn_t fn_sieve;
    int cc_major;
    int cc_minor;

    gpu_cu_res_t (*cuInit)(unsigned int);
    gpu_cu_res_t (*cuDeviceGet)(gpu_cu_dev_t *, int);
    gpu_cu_res_t (*cuDeviceGetCount)(int *);
    gpu_cu_res_t (*cuDeviceGetAttribute)(int *, int, gpu_cu_dev_t);
    gpu_cu_res_t (*cuDevicePrimaryCtxRetain)(gpu_cu_ctx_t *, gpu_cu_dev_t);
    gpu_cu_res_t (*cuCtxSetCurrent)(gpu_cu_ctx_t);
    gpu_cu_res_t (*cuModuleLoadData)(gpu_cu_mod_t *, const void *);
    gpu_cu_res_t (*cuModuleGetFunction)(gpu_cu_fn_t *, gpu_cu_mod_t, const char *);
    gpu_cu_res_t (*cuStreamCreate)(gpu_cu_stream_t *, unsigned int);
    gpu_cu_res_t (*cuStreamDestroy)(gpu_cu_stream_t);
    gpu_cu_res_t (*cuStreamSynchronize)(gpu_cu_stream_t);
    gpu_cu_res_t (*cuMemAlloc)(gpu_cu_ptr_t *, size_t);
    gpu_cu_res_t (*cuMemFree)(gpu_cu_ptr_t);
    gpu_cu_res_t (*cuMemAllocHost)(void **, size_t);
    gpu_cu_res_t (*cuMemFreeHost)(void *);
    gpu_cu_res_t (*cuMemcpyHtoDAsync)(gpu_cu_ptr_t, const void *, size_t, gpu_cu_stream_t);
    gpu_cu_res_t (*cuMemcpyDtoHAsync)(void *, gpu_cu_ptr_t, size_t, gpu_cu_stream_t);
    gpu_cu_res_t (*cuMemsetD32Async)(gpu_cu_ptr_t, unsigned int, size_t, gpu_cu_stream_t);
    gpu_cu_res_t (*cuMemsetD8Async)(gpu_cu_ptr_t, unsigned char, size_t, gpu_cu_stream_t);
    gpu_cu_res_t (*cuLaunchKernel)(
        gpu_cu_fn_t, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, gpu_cu_stream_t, void **, void **
    );
    gpu_cu_res_t (*cuMemGetInfo)(size_t *, size_t *);

    gpu_nvrtc_res_t (*nvrtcCreateProgram)(
        gpu_nvrtc_prog_t *, const char *, const char *, int, const char * const *, const char * const *
    );
    gpu_nvrtc_res_t (*nvrtcDestroyProgram)(gpu_nvrtc_prog_t *);
    gpu_nvrtc_res_t (*nvrtcCompileProgram)(gpu_nvrtc_prog_t, int, const char * const *);
    gpu_nvrtc_res_t (*nvrtcGetPTXSize)(gpu_nvrtc_prog_t, size_t *);
    gpu_nvrtc_res_t (*nvrtcGetPTX)(gpu_nvrtc_prog_t, char *);
    gpu_nvrtc_res_t (*nvrtcGetProgramLogSize)(gpu_nvrtc_prog_t, size_t *);
    gpu_nvrtc_res_t (*nvrtcGetProgramLog)(gpu_nvrtc_prog_t, char *);
} GNFSGpuDriver;

static GNFSGpuDriver g_gpu = {0};
static int g_gpu_tried = 0;
static int g_gpu_ready = 0;
static char g_nvrtc_path[1024] = "libnvrtc.so.13";
static char g_gpu_err[1536] = "";

static const char *GNFS_CUDA_KERNEL_SRC =
"typedef unsigned char u8;\n"
"typedef unsigned short u16;\n"
"typedef unsigned int u32;\n"
"typedef int i32;\n"
"typedef unsigned long long u64;\n"
"typedef long long i64;\n"
"#define REG_SIZE 16384\n"
"#define CAP_BKT 16384\n"
"#define MAX_ALW 64\n"
"#define MAX_DIVJ 64\n"
"#define CAP_HITS 24\n"
"#define MAX_REG_SURV 512\n"
"#define MAX_BATCH_SURV 262144U\n"
"struct SQDesc { i64 u0, v0, u1, v1; u64 q; double log2_q; };\n"
"struct SideConst { double dc[6]; double fudge; i32 dcoeffs_shift; i32 deg; i32 split_idx; i32 bk_e; };\n"
"struct GPUSurv { i32 sq_local; i32 reg; u16 pos; u8 cnt0; u8 cnt1; u8 ovf0; u8 ovf1; u8 _pad[2]; i32 hits0[CAP_HITS]; i32 hits1[CAP_HITS]; };\n"
"\n"
"__device__ __forceinline__ u32 barrett_mod_s64(i64 val, u32 p, u64 mu) {\n"
"    u64 u = (val >= 0) ? (u64)val : (u64)(-val);\n"
"    u64 q = __umul64hi(u, mu);\n"
"    u64 r = u - q * (u64)p;\n"
"    if (r >= (u64)p) r -= (u64)p;\n"
"    if (val < 0 && r != 0ULL) r = (u64)p - r;\n"
"    return (u32)r;\n"
"}\n"
"\n"
"__device__ __forceinline__ u32 invmod_u32(u32 a, u32 p) {\n"
"    i32 t = 0, newt = 1;\n"
"    i32 r = (i32)p, newr = (i32)(a % p);\n"
"    while (newr != 0) {\n"
"        i32 q = r / newr;\n"
"        i32 tt = t - q * newt; t = newt; newt = tt;\n"
"        i32 tr = r - q * newr; r = newr; newr = tr;\n"
"    }\n"
"    if (t < 0) t += (i32)p;\n"
"    return (u32)t;\n"
"}\n"
"\n"
"__device__ __forceinline__ void fk_basis(i32 p, i32 rh, i32 W, i32 *a0o, i32 *b0o, i32 *a1o, i32 *b1o) {\n"
"    i32 x = p, y = p - rh, b0 = 0, b1 = 1;\n"
"    while (x >= W && y >= W) {\n"
"        if (x >= y) { i32 q = x / y; x -= q * y; b0 += q * b1; }\n"
"        else        { i32 q = y / x; y -= q * x; b1 += q * b0; }\n"
"    }\n"
"    if (x >= W) { i32 k = (x - W) / y + 1; x -= k * y; b0 += k * b1; }\n"
"    else if (y >= W) { i32 k = (y - W) / x + 1; y -= k * x; b1 += k * b0; }\n"
"    *a0o = x; *b0o = b0; *a1o = -y; *b1o = b1;\n"
"}\n"
"\n"
"__device__ __forceinline__ void push_bkt(i32 sq, i32 reg, u32 hi_k, u32 pos, i32 n_reg, u32 *bkt, u32 *bkt_cnt, u8 *bkt_ovf) {\n"
"    u32 idx = (u32)(sq * n_reg + reg);\n"
"    u32 slot = atomicAdd(&bkt_cnt[idx], 1U);\n"
"    if (slot < (u32)CAP_BKT) {\n"
"        bkt[(u64)idx * (u64)CAP_BKT + (u64)slot] = hi_k | pos;\n"
"    } else {\n"
"        bkt_ovf[idx] = 1U;\n"
"    }\n"
"}\n"
"\n"
"__device__ __forceinline__ void setup_side_ideal(\n"
"    i32 sq, i32 k, u32 p32, u32 r32, u64 mu,\n"
"    i64 u0, i64 v0, i64 u1, i64 v1,\n"
"    i32 split_idx, i32 W, i32 I_q, i32 J_q, i32 logW, i32 c_lim, i32 n_reg,\n"
"    i32 *t1_rho, i32 *t1_off,\n"
"    i32 *t1_alw, i32 *t1_divj, i32 *t2_alw, i32 *t2_divj,\n"
"    u32 *meta_cnt, u8 *meta_ovf, u32 mbase,\n"
"    u32 *bkt, u32 *bkt_cnt, u8 *bkt_ovf\n"
") {\n"
"    u32 Ap, Bp;\n"
"    if (r32 == p32) {\n"
"        Ap = barrett_mod_s64(v0, p32, mu);\n"
"        Bp = barrett_mod_s64(v1, p32, mu);\n"
"    } else {\n"
"        Ap = barrett_mod_s64(u0 - (i64)r32 * v0, p32, mu);\n"
"        Bp = barrett_mod_s64(u1 - (i64)r32 * v1, p32, mu);\n"
"    }\n"
"    if (k < split_idx) {\n"
"        i32 tidx = sq * split_idx + k;\n"
"        if (Ap == 0U) {\n"
"            if (Bp == 0U) {\n"
"                t1_rho[tidx] = -2; t1_off[tidx] = 0;\n"
"                u32 pos = atomicAdd(&meta_cnt[mbase + 0U], 1U);\n"
"                if (pos < (u32)MAX_ALW) t1_alw[(u64)sq * (u64)MAX_ALW + pos] = k;\n"
"                else meta_ovf[mbase + 0U] = 1U;\n"
"            } else {\n"
"                t1_rho[tidx] = -3; t1_off[tidx] = -1;\n"
"                if (p32 <= (u32)J_q) {\n"
"                    u32 pos = atomicAdd(&meta_cnt[mbase + 1U], 1U);\n"
"                    if (pos < (u32)MAX_DIVJ) t1_divj[(u64)sq * (u64)MAX_DIVJ + pos] = k;\n"
"                    else meta_ovf[mbase + 1U] = 1U;\n"
"                }\n"
"            }\n"
"            return;\n"
"        }\n"
"        u32 negB = (Bp == 0U) ? 0U : (p32 - Bp);\n"
"        u32 invA = invmod_u32(Ap, p32);\n"
"        u32 rh = (u32)(((u64)negB * (u64)invA) % (u64)p32);\n"
"        u32 st = barrett_mod_s64((i64)rh + (i64)I_q, p32, mu);\n"
"        t1_rho[tidx] = (i32)rh;\n"
"        t1_off[tidx] = (i32)st;\n"
"        return;\n"
"    }\n"
"    if (Ap == 0U) {\n"
"        if (Bp == 0U) {\n"
"            u32 pos = atomicAdd(&meta_cnt[mbase + 2U], 1U);\n"
"            if (pos < (u32)MAX_ALW) t2_alw[(u64)sq * (u64)MAX_ALW + pos] = k;\n"
"            else meta_ovf[mbase + 2U] = 1U;\n"
"        } else if (p32 <= (u32)J_q) {\n"
"            u32 pos = atomicAdd(&meta_cnt[mbase + 3U], 1U);\n"
"            if (pos < (u32)MAX_DIVJ) t2_divj[(u64)sq * (u64)MAX_DIVJ + pos] = k;\n"
"            else meta_ovf[mbase + 3U] = 1U;\n"
"        }\n"
"        return;\n"
"    }\n"
"    u32 negB = (Bp == 0U) ? 0U : (p32 - Bp);\n"
"    u32 invA = invmod_u32(Ap, p32);\n"
"    i32 rh = (i32)(((u64)negB * (u64)invA) % (u64)p32);\n"
"    u32 hi_k = ((u32)k) << 14;\n"
"    if (rh == 0) {\n"
"        i32 c = I_q;\n"
"        for (i32 j = 1; j <= J_q; ++j, c += W) {\n"
"            push_bkt(sq, c >> 14, hi_k, (u32)c & 0x3FFFU, n_reg, bkt, bkt_cnt, bkt_ovf);\n"
"        }\n"
"        return;\n"
"    }\n"
"    i32 a0, b0, a1, b1;\n"
"    fk_basis((i32)p32, rh, W, &a0, &b0, &a1, &b1);\n"
"    i32 b0c = (b0 > J_q + 2) ? (J_q + 2) : b0;\n"
"    i32 b1c = (b1 > J_q + 2) ? (J_q + 2) : b1;\n"
"    i32 limA = W - a0, limB = -a1;\n"
"    i32 s0 = (b0c << logW) + a0;\n"
"    i32 s1 = (b1c << logW) + a1;\n"
"    i32 s2 = s0 + s1;\n"
"    i32 wm1 = W - 1;\n"
"    i32 c = I_q - W;\n"
"    i32 x = I_q;\n"
"    while (1) {\n"
"        i32 sc = (x < limA) ? s0 : ((x >= limB) ? s1 : s2);\n"
"        c += sc;\n"
"        if (c >= c_lim) break;\n"
"        x = c & wm1;\n"
"        push_bkt(sq, c >> 14, hi_k, (u32)c & 0x3FFFU, n_reg, bkt, bkt_cnt, bkt_ovf);\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_sq_setup(\n"
"    const SQDesc * __restrict__ sqs,\n"
"    SideConst s0, SideConst s1,\n"
"    i32 W, i32 I_q, i32 J_q, i32 logW, i32 c_lim, i32 n_reg,\n"
"    const u32 * __restrict__ p0, const u32 * __restrict__ r0, const u64 * __restrict__ mu0,\n"
"    const u32 * __restrict__ p1, const u32 * __restrict__ r1, const u64 * __restrict__ mu1,\n"
"    i32 *t1_rho0, i32 *t1_off0, i32 *t1_rho1, i32 *t1_off1,\n"
"    i32 *t1_alw0, i32 *t1_divj0, i32 *t2_alw0, i32 *t2_divj0,\n"
"    i32 *t1_alw1, i32 *t1_divj1, i32 *t2_alw1, i32 *t2_divj1,\n"
"    u32 *meta_cnt, u8 *meta_ovf,\n"
"    u32 *bkt0, u32 *bkt0_cnt, u8 *bkt0_ovf,\n"
"    u32 *bkt1, u32 *bkt1_cnt, u8 *bkt1_ovf\n"
") {\n"
"    i32 sq = (i32)blockIdx.x;\n"
"    i32 k = (i32)(blockIdx.y * blockDim.x + threadIdx.x);\n"
"    SQDesc d = sqs[sq];\n"
"    u32 mbase = (u32)sq * 8U;\n"
"    if (k < s0.bk_e) {\n"
"        setup_side_ideal(\n"
"            sq, k, p0[k], r0[k], mu0[k], d.u0, d.v0, d.u1, d.v1,\n"
"            s0.split_idx, W, I_q, J_q, logW, c_lim, n_reg,\n"
"            t1_rho0, t1_off0, t1_alw0, t1_divj0, t2_alw0, t2_divj0,\n"
"            meta_cnt, meta_ovf, mbase, bkt0, bkt0_cnt, bkt0_ovf\n"
"        );\n"
"    }\n"
"    if (k < s1.bk_e) {\n"
"        setup_side_ideal(\n"
"            sq, k, p1[k], r1[k], mu1[k], d.u0, d.v0, d.u1, d.v1,\n"
"            s1.split_idx, W, I_q, J_q, logW, c_lim, n_reg,\n"
"            t1_rho1, t1_off1, t1_alw1, t1_divj1, t2_alw1, t2_divj1,\n"
"            meta_cnt, meta_ovf, mbase + 4U, bkt1, bkt1_cnt, bkt1_ovf\n"
"        );\n"
"    }\n"
"}\n"
"\n"
"__device__ __forceinline__ double est_max_log2_homog(const SideConst *sd, i64 a0, i64 a1, i64 b0, i64 b1) {\n"
"    i64 as[3] = {a0, (a0 + a1) >> 1, a1};\n"
"    i64 bs[3] = {b0, (b0 + b1) >> 1, b1};\n"
"    double mx = 1.0;\n"
"    i32 deg = sd->deg;\n"
"    for (int i = 0; i < 3; ++i) {\n"
"        double ad = (double)as[i], bd = (double)bs[i];\n"
"        double aad = fabs(ad), abd = fabs(bd);\n"
"        double sc = (aad > abd) ? aad : abd;\n"
"        if (sc < 1.0) continue;\n"
"        double inv_sc = 1.0 / sc;\n"
"        double u = ad * inv_sc, w = bd * inv_sc;\n"
"        double wp = 1.0, val = sd->dc[deg];\n"
"        for (int k = deg - 1; k >= 0; --k) {\n"
"            wp *= w;\n"
"            val = val * u + sd->dc[k] * wp;\n"
"        }\n"
"        double av = fabs(val);\n"
"        if (av > 1e-300) {\n"
"            double l2 = (double)sd->dcoeffs_shift + (double)deg * log2(sc) + log2(av);\n"
"            if (l2 > mx) mx = l2;\n"
"        }\n"
"    }\n"
"    return mx;\n"
"}\n"
"\n"
"__device__ __forceinline__ void accumulate_side_region(\n"
"    u32 tid, i32 sq, i32 reg, i32 j0, i32 rows, i32 reg_cells, u32 n_segs,\n"
"    i32 W, i32 I_q, i32 logW, i32 n_reg,\n"
"    SQDesc sq_d, const SideConst *sd, double q_sub,\n"
"    const u32 * __restrict__ sp_p, const u8 * __restrict__ sp_lp,\n"
"    const i32 * __restrict__ t1_rho, const i32 * __restrict__ t1_off,\n"
"    const i32 * __restrict__ t1_alw, const i32 * __restrict__ t1_divj,\n"
"    const i32 * __restrict__ t2_alw, const i32 * __restrict__ t2_divj,\n"
"    const u32 * __restrict__ meta_cnt, u32 mbase,\n"
"    const u32 * __restrict__ bkt, const u32 * __restrict__ bkt_cnt,\n"
"    u32 *s_side, u16 *s_row_base, u8 *s_th\n"
") {\n"
"    if ((i32)tid < rows) {\n"
"        u32 n_t1a = meta_cnt[mbase + 0U]; if (n_t1a > (u32)MAX_ALW) n_t1a = (u32)MAX_ALW;\n"
"        u32 n_t1d = meta_cnt[mbase + 1U]; if (n_t1d > (u32)MAX_DIVJ) n_t1d = (u32)MAX_DIVJ;\n"
"        u32 n_t2a = meta_cnt[mbase + 2U]; if (n_t2a > (u32)MAX_ALW) n_t2a = (u32)MAX_ALW;\n"
"        u32 n_t2d = meta_cnt[mbase + 3U]; if (n_t2d > (u32)MAX_DIVJ) n_t2d = (u32)MAX_DIVJ;\n"
"        u32 row_j = (u32)(j0 + (i32)tid);\n"
"        u32 sum = 0U;\n"
"        for (u32 hi = 0U; hi < n_t1a; ++hi) sum += (u32)sp_lp[t1_alw[(u64)sq * MAX_ALW + hi]];\n"
"        for (u32 hi = 0U; hi < n_t2a; ++hi) sum += (u32)sp_lp[t2_alw[(u64)sq * MAX_ALW + hi]];\n"
"        for (u32 hi = 0U; hi < n_t1d; ++hi) {\n"
"            i32 k = t1_divj[(u64)sq * MAX_DIVJ + hi];\n"
"            if ((row_j % sp_p[k]) == 0U) sum += (u32)sp_lp[k];\n"
"        }\n"
"        for (u32 hi = 0U; hi < n_t2d; ++hi) {\n"
"            i32 k = t2_divj[(u64)sq * MAX_DIVJ + hi];\n"
"            if ((row_j % sp_p[k]) == 0U) sum += (u32)sp_lp[k];\n"
"        }\n"
"        s_row_base[tid] = (u16)(sum > 65000U ? 65000U : sum);\n"
"    }\n"
"    if (tid < n_segs) {\n"
"        u32 ppos = tid << 8;\n"
"        i32 jr = (i32)(ppos >> logW);\n"
"        i32 sx = (i32)(ppos & (u32)(W - 1));\n"
"        i64 j = (i64)(j0 + jr);\n"
"        i64 iL = (i64)sx - (i64)I_q;\n"
"        i64 iR = iL + 255LL;\n"
"        i64 aL = sq_d.u0 * iL + sq_d.u1 * j, bL = sq_d.v0 * iL + sq_d.v1 * j;\n"
"        i64 aR = sq_d.u0 * iR + sq_d.u1 * j, bR = sq_d.v0 * iR + sq_d.v1 * j;\n"
"        double ml = est_max_log2_homog(sd, aL, aR, bL, bR) - q_sub;\n"
"        i32 th = (i32)llround(ml - sd->fudge);\n"
"        if (th < 1) th = 1; if (th > 120) th = 120;\n"
"        s_th[tid] = (u8)th;\n"
"    }\n"
"    __syncthreads();\n"
"    u32 half_cells = (u32)reg_cells >> 1;\n"
"    i32 sh_w_m1 = logW - 1;\n"
"    for (u32 wi = tid; wi < half_cells; wi += 256U) {\n"
"        i32 jr = (i32)(wi >> sh_w_m1);\n"
"        u32 bv = (u32)s_row_base[jr];\n"
"        s_side[wi] = bv | (bv << 16);\n"
"    }\n"
"    __syncthreads();\n"
"    i32 sp_i = sd->split_idx;\n"
"    for (i32 k = (i32)tid; k < sp_i; k += 256) {\n"
"        i32 tidx = sq * sp_i + k;\n"
"        i32 rh = t1_rho[tidx];\n"
"        if (rh < 0) continue;\n"
"        u32 p = sp_p[k];\n"
"        u8 lp = sp_lp[k];\n"
"        u32 off = (u32)(((u64)(u32)t1_off[tidx] + (u64)(u32)(j0 - 1) * (u64)(u32)rh) % (u64)p);\n"
"        for (i32 jr = 0; jr < rows; ++jr) {\n"
"            u32 rbase = (u32)jr << logW;\n"
"            for (u32 x = off; x < (u32)W; x += p) {\n"
"                u32 pp = rbase + x;\n"
"                atomicAdd(&s_side[pp >> 1], ((u32)lp) << ((pp & 1U) << 4));\n"
"            }\n"
"            off += (u32)rh;\n"
"            if (off >= p) off -= p;\n"
"        }\n"
"    }\n"
"    u32 sq_reg = (u32)(sq * n_reg + reg);\n"
"    u32 bcnt = bkt_cnt[sq_reg];\n"
"    if (bcnt > (u32)CAP_BKT) bcnt = (u32)CAP_BKT;\n"
"    const u32 *bp = bkt + (u64)sq_reg * (u64)CAP_BKT;\n"
"    for (u32 bi = tid; bi < bcnt; bi += 256U) {\n"
"        u32 e = bp[bi];\n"
"        u32 pp = e & 0x3FFFU;\n"
"        if (pp < (u32)reg_cells) {\n"
"            u8 lp = sp_lp[e >> 14];\n"
"            atomicAdd(&s_side[pp >> 1], ((u32)lp) << ((pp & 1U) << 4));\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_sieve_region(\n"
"    const SQDesc * __restrict__ sqs,\n"
"    SideConst s0, SideConst s1,\n"
"    i32 W, i32 I_q, i32 J_q, i32 logW, i32 rows_gpu, i32 n_reg,\n"
"    const u32 * __restrict__ p0, const u8 * __restrict__ lp0,\n"
"    const u32 * __restrict__ p1, const u8 * __restrict__ lp1,\n"
"    const i32 * __restrict__ t1_rho0, const i32 * __restrict__ t1_off0,\n"
"    const i32 * __restrict__ t1_rho1, const i32 * __restrict__ t1_off1,\n"
"    const i32 * __restrict__ t1_alw0, const i32 * __restrict__ t1_divj0,\n"
"    const i32 * __restrict__ t2_alw0, const i32 * __restrict__ t2_divj0,\n"
"    const i32 * __restrict__ t1_alw1, const i32 * __restrict__ t1_divj1,\n"
"    const i32 * __restrict__ t2_alw1, const i32 * __restrict__ t2_divj1,\n"
"    const u32 * __restrict__ meta_cnt, const u8 * __restrict__ meta_ovf,\n"
"    const u32 * __restrict__ bkt0, const u32 * __restrict__ bkt0_cnt, const u8 * __restrict__ bkt0_ovf,\n"
"    const u32 * __restrict__ bkt1, const u32 * __restrict__ bkt1_cnt, const u8 * __restrict__ bkt1_ovf,\n"
"    GPUSurv *d_surv, u32 *d_surv_cnt\n"
") {\n"
"    i32 sq = (i32)blockIdx.x;\n"
"    i32 reg = (i32)blockIdx.y;\n"
"    i32 j0 = reg * rows_gpu + 1;\n"
"    i32 rows = J_q - j0 + 1;\n"
"    if (rows <= 0) return;\n"
"    if (rows > rows_gpu) rows = rows_gpu;\n"
"    i32 reg_cells = rows << logW;\n"
"    u32 n_segs = (u32)reg_cells >> 8;\n"
"    u32 n_words = (u32)reg_cells >> 5;\n"
"    u32 tid = (u32)threadIdx.x;\n"
"    SQDesc sq_d = sqs[sq];\n"
"    u32 mbase = (u32)sq * 8U;\n"
"\n"
"    __shared__ u32 s_side[8192];\n"
"    __shared__ u32 s_mask[512];\n"
"    __shared__ u16 s_surv_pos[MAX_REG_SURV];\n"
"    __shared__ u32 s_c01[MAX_REG_SURV];\n"
"    __shared__ u16 s_row_base[16];\n"
"    __shared__ u8  s_th[64];\n"
"    __shared__ u32 s_any;\n"
"    __shared__ u32 s_surv_cnt;\n"
"    __shared__ u32 s_gbase;\n"
"\n"
"    if (tid == 0U) s_any = 0U;\n"
"    accumulate_side_region(\n"
"        tid, sq, reg, j0, rows, reg_cells, n_segs, W, I_q, logW, n_reg,\n"
"        sq_d, &s0, 0.0, p0, lp0, t1_rho0, t1_off0,\n"
"        t1_alw0, t1_divj0, t2_alw0, t2_divj0, meta_cnt, mbase,\n"
"        bkt0, bkt0_cnt, s_side, s_row_base, s_th\n"
"    );\n"
"    for (u32 idx = tid; idx < n_words; idx += 256U) {\n"
"        u32 th = (u32)s_th[idx >> 3];\n"
"        u32 m = 0U;\n"
"        u32 sbase = idx << 4;\n"
"        for (u32 w = 0U; w < 16U; ++w) {\n"
"            u32 pk = s_side[sbase + w];\n"
"            if ((pk & 0xFFFFU) >= th) m |= (1U << (2U * w));\n"
"            if ((pk >> 16) >= th)    m |= (1U << (2U * w + 1U));\n"
"        }\n"
"        s_mask[idx] = m;\n"
"        if (m != 0U) s_any = 1U;\n"
"    }\n"
"    __syncthreads();\n"
"    if (s_any == 0U) return;\n"
"\n"
"    if (tid == 0U) s_surv_cnt = 0U;\n"
"    accumulate_side_region(\n"
"        tid, sq, reg, j0, rows, reg_cells, n_segs, W, I_q, logW, n_reg,\n"
"        sq_d, &s1, sq_d.log2_q, p1, lp1, t1_rho1, t1_off1,\n"
"        t1_alw1, t1_divj1, t2_alw1, t2_divj1, meta_cnt, mbase + 4U,\n"
"        bkt1, bkt1_cnt, s_side, s_row_base, s_th\n"
"    );\n"
"    for (u32 idx = tid; idx < n_words; idx += 256U) {\n"
"        u32 m0 = s_mask[idx];\n"
"        if (m0 == 0U) continue;\n"
"        u32 th = (u32)s_th[idx >> 3];\n"
"        u32 jm = 0U, mm = m0;\n"
"        while (mm != 0U) {\n"
"            u32 b = (u32)__ffs((int)mm) - 1U;\n"
"            mm &= mm - 1U;\n"
"            u32 pp = (idx << 5) + b;\n"
"            u32 pk = s_side[pp >> 1];\n"
"            u32 v = (pp & 1U) ? (pk >> 16) : (pk & 0xFFFFU);\n"
"            if (v >= th) jm |= (1U << b);\n"
"        }\n"
"        s_mask[idx] = jm;\n"
"        u32 tmp = jm;\n"
"        while (tmp != 0U) {\n"
"            u32 b = (u32)__ffs((int)tmp) - 1U;\n"
"            tmp &= tmp - 1U;\n"
"            u32 slot = atomicAdd(&s_surv_cnt, 1U);\n"
"            if (slot < (u32)MAX_REG_SURV) s_surv_pos[slot] = (u16)((idx << 5) + b);\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"    u32 raw_surv = s_surv_cnt;\n"
"    if (raw_surv == 0U) return;\n"
"    u32 n_surv = (raw_surv > (u32)MAX_REG_SURV) ? (u32)MAX_REG_SURV : raw_surv;\n"
"    if (tid == 0U) s_gbase = atomicAdd(d_surv_cnt, n_surv);\n"
"    __syncthreads();\n"
"    u32 gbase = s_gbase;\n"
"    if (gbase >= MAX_BATCH_SURV) return;\n"
"    u32 avail = MAX_BATCH_SURV - gbase;\n"
"    if (n_surv > avail) n_surv = avail;\n"
"    if (raw_surv > n_surv) {\n"
"        for (u32 idx = tid; idx < n_words; idx += 256U) s_mask[idx] = 0U;\n"
"        __syncthreads();\n"
"        for (u32 si = tid; si < n_surv; si += 256U) {\n"
"            u32 pp = (u32)s_surv_pos[si];\n"
"            atomicOr(&s_mask[pp >> 5], 1U << (pp & 31U));\n"
"        }\n"
"        __syncthreads();\n"
"    }\n"
"\n"
"    u16 *s_pos_to_surv = (u16 *)s_side;\n"
"    u32 sq_reg = (u32)(sq * n_reg + reg);\n"
"    u8 base_ovf0 = (u8)(bkt0_ovf[sq_reg] | meta_ovf[mbase + 2U] | meta_ovf[mbase + 3U]);\n"
"    u8 base_ovf1 = (u8)(bkt1_ovf[sq_reg] | meta_ovf[mbase + 6U] | meta_ovf[mbase + 7U]);\n"
"    GPUSurv *out = d_surv + gbase;\n"
"    for (u32 si = tid; si < n_surv; si += 256U) {\n"
"        u16 pp = s_surv_pos[si];\n"
"        s_pos_to_surv[pp] = (u16)si;\n"
"        s_c01[si] = 0U;\n"
"        out[si].sq_local = sq;\n"
"        out[si].reg = reg;\n"
"        out[si].pos = pp;\n"
"        out[si].ovf0 = base_ovf0;\n"
"        out[si].ovf1 = base_ovf1;\n"
"    }\n"
"    __syncthreads();\n"
"\n"
"    u32 b0cnt = bkt0_cnt[sq_reg]; if (b0cnt > (u32)CAP_BKT) b0cnt = (u32)CAP_BKT;\n"
"    const u32 *bp0 = bkt0 + (u64)sq_reg * (u64)CAP_BKT;\n"
"    for (u32 bi = tid; bi < b0cnt; bi += 256U) {\n"
"        u32 e = bp0[bi];\n"
"        u32 pp = e & 0x3FFFU;\n"
"        if (pp < (u32)reg_cells && ((s_mask[pp >> 5] >> (pp & 31U)) & 1U)) {\n"
"            u16 si = s_pos_to_surv[pp];\n"
"            u32 old = atomicAdd(&s_c01[si], 1U);\n"
"            u32 c0 = old & 0xFFFFU;\n"
"            if (c0 < (u32)CAP_HITS) out[si].hits0[c0] = (i32)(e >> 14);\n"
"        }\n"
"    }\n"
"    u32 b1cnt = bkt1_cnt[sq_reg]; if (b1cnt > (u32)CAP_BKT) b1cnt = (u32)CAP_BKT;\n"
"    const u32 *bp1 = bkt1 + (u64)sq_reg * (u64)CAP_BKT;\n"
"    for (u32 bi = tid; bi < b1cnt; bi += 256U) {\n"
"        u32 e = bp1[bi];\n"
"        u32 pp = e & 0x3FFFU;\n"
"        if (pp < (u32)reg_cells && ((s_mask[pp >> 5] >> (pp & 31U)) & 1U)) {\n"
"            u16 si = s_pos_to_surv[pp];\n"
"            u32 old = atomicAdd(&s_c01[si], 65536U);\n"
"            u32 c1 = old >> 16;\n"
"            if (c1 < (u32)CAP_HITS) out[si].hits1[c1] = (i32)(e >> 14);\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"    for (u32 si = tid; si < n_surv; si += 256U) {\n"
"        u32 c01 = s_c01[si];\n"
"        u32 c0 = c01 & 0xFFFFU;\n"
"        u32 c1 = c01 >> 16;\n"
"        if (c0 > (u32)CAP_HITS) { out[si].ovf0 = 1U; c0 = (u32)CAP_HITS; }\n"
"        if (c1 > (u32)CAP_HITS) { out[si].ovf1 = 1U; c1 = (u32)CAP_HITS; }\n"
"        out[si].cnt0 = (u8)c0;\n"
"        out[si].cnt1 = (u8)c1;\n"
"    }\n"
"}\n";

static inline void gnfs_cuda_set_nvrtc_path_internal(const char *path) {
    if (!path || !path[0]) return;
    #pragma omp critical(gnfs_cuda_init)
    {
        snprintf(g_nvrtc_path, sizeof(g_nvrtc_path), "%s", path);
        if (!g_gpu_ready) g_gpu_tried = 0;
    }
}

static inline int gnfs_gpu_init_internal(void) {
    if (g_gpu_ready) return 1;
    int ok = 0;
    #pragma omp critical(gnfs_cuda_init)
    {
        if (g_gpu_ready) {
            ok = 1;
        } else if (!g_gpu_tried) {
            g_gpu_tried = 1;
            g_gpu.cu_lib = dlopen("libcuda.so.1", RTLD_LAZY);
            if (!g_gpu.cu_lib) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "dlopen libcuda.so.1 failed");
                goto done_init;
            }
            {
                const char *sl = strrchr(g_nvrtc_path, '/');
                if (sl && sl > g_nvrtc_path) {
                    char dirbuf[1024];
                    size_t dlen = (size_t)(sl - g_nvrtc_path);
                    if (dlen < sizeof(dirbuf)) {
                        memcpy(dirbuf, g_nvrtc_path, dlen);
                        dirbuf[dlen] = '\0';
                        DIR *dp = opendir(dirbuf);
                        if (dp) {
                            struct dirent *de;
                            while ((de = readdir(dp)) != NULL) {
                                if (strncmp(de->d_name, "libnvrtc-builtins.so", 20) == 0) {
                                    char bpath[1536];
                                    snprintf(bpath, sizeof(bpath), "%s/%s", dirbuf, de->d_name);
                                    (void)dlopen(bpath, RTLD_NOW | RTLD_GLOBAL);
                                }
                            }
                            closedir(dp);
                        }
                    }
                }
            }
            g_gpu.nvrtc_lib = dlopen(g_nvrtc_path, RTLD_NOW | RTLD_GLOBAL);
            if (!g_gpu.nvrtc_lib && strcmp(g_nvrtc_path, "libnvrtc.so.13") != 0) {
                g_gpu.nvrtc_lib = dlopen("libnvrtc.so.13", RTLD_NOW | RTLD_GLOBAL);
            }
            if (!g_gpu.nvrtc_lib) g_gpu.nvrtc_lib = dlopen("libnvrtc.so.12", RTLD_NOW | RTLD_GLOBAL);
            if (!g_gpu.nvrtc_lib) g_gpu.nvrtc_lib = dlopen("libnvrtc.so", RTLD_NOW | RTLD_GLOBAL);
            if (!g_gpu.nvrtc_lib) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "dlopen %s failed", g_nvrtc_path);
                goto done_init;
            }

            #define GPU_LOAD_SYM(obj, fn) do { *(void **)(&(obj)) = dlsym(g_gpu.cu_lib, #fn); if (!(obj)) { snprintf(g_gpu_err, sizeof(g_gpu_err), "dlsym %s", #fn); goto done_init; } } while (0)
            #define GPU_LOAD_SYM_ALIAS(obj, pri, alt) do { *(void **)(&(obj)) = dlsym(g_gpu.cu_lib, pri); if (!(obj)) *(void **)(&(obj)) = dlsym(g_gpu.cu_lib, alt); if (!(obj)) { snprintf(g_gpu_err, sizeof(g_gpu_err), "dlsym %s", pri); goto done_init; } } while (0)
            #define NVRTC_LOAD_SYM(obj, fn) do { *(void **)(&(obj)) = dlsym(g_gpu.nvrtc_lib, #fn); if (!(obj)) { snprintf(g_gpu_err, sizeof(g_gpu_err), "dlsym %s", #fn); goto done_init; } } while (0)

            GPU_LOAD_SYM(g_gpu.cuInit, cuInit);
            GPU_LOAD_SYM(g_gpu.cuDeviceGet, cuDeviceGet);
            GPU_LOAD_SYM(g_gpu.cuDeviceGetCount, cuDeviceGetCount);
            GPU_LOAD_SYM(g_gpu.cuDeviceGetAttribute, cuDeviceGetAttribute);
            GPU_LOAD_SYM(g_gpu.cuDevicePrimaryCtxRetain, cuDevicePrimaryCtxRetain);
            GPU_LOAD_SYM(g_gpu.cuCtxSetCurrent, cuCtxSetCurrent);
            GPU_LOAD_SYM(g_gpu.cuModuleLoadData, cuModuleLoadData);
            GPU_LOAD_SYM(g_gpu.cuModuleGetFunction, cuModuleGetFunction);
            GPU_LOAD_SYM(g_gpu.cuStreamCreate, cuStreamCreate);
            GPU_LOAD_SYM_ALIAS(g_gpu.cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
            GPU_LOAD_SYM(g_gpu.cuStreamSynchronize, cuStreamSynchronize);
            GPU_LOAD_SYM_ALIAS(g_gpu.cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc");
            GPU_LOAD_SYM_ALIAS(g_gpu.cuMemFree, "cuMemFree_v2", "cuMemFree");
            GPU_LOAD_SYM_ALIAS(g_gpu.cuMemAllocHost, "cuMemAllocHost_v2", "cuMemAllocHost");
            GPU_LOAD_SYM(g_gpu.cuMemFreeHost, cuMemFreeHost);
            GPU_LOAD_SYM_ALIAS(g_gpu.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
            GPU_LOAD_SYM_ALIAS(g_gpu.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
            GPU_LOAD_SYM(g_gpu.cuMemsetD32Async, cuMemsetD32Async);
            GPU_LOAD_SYM(g_gpu.cuMemsetD8Async, cuMemsetD8Async);
            GPU_LOAD_SYM(g_gpu.cuLaunchKernel, cuLaunchKernel);
            GPU_LOAD_SYM_ALIAS(g_gpu.cuMemGetInfo, "cuMemGetInfo_v2", "cuMemGetInfo");

            NVRTC_LOAD_SYM(g_gpu.nvrtcCreateProgram, nvrtcCreateProgram);
            NVRTC_LOAD_SYM(g_gpu.nvrtcDestroyProgram, nvrtcDestroyProgram);
            NVRTC_LOAD_SYM(g_gpu.nvrtcCompileProgram, nvrtcCompileProgram);
            NVRTC_LOAD_SYM(g_gpu.nvrtcGetPTXSize, nvrtcGetPTXSize);
            NVRTC_LOAD_SYM(g_gpu.nvrtcGetPTX, nvrtcGetPTX);
            NVRTC_LOAD_SYM(g_gpu.nvrtcGetProgramLogSize, nvrtcGetProgramLogSize);
            NVRTC_LOAD_SYM(g_gpu.nvrtcGetProgramLog, nvrtcGetProgramLog);

            #undef GPU_LOAD_SYM
            #undef GPU_LOAD_SYM_ALIAS
            #undef NVRTC_LOAD_SYM

            if (g_gpu.cuInit(0) != 0) { snprintf(g_gpu_err, sizeof(g_gpu_err), "cuInit failed"); goto done_init; }
            int cnt = 0;
            if (g_gpu.cuDeviceGetCount(&cnt) != 0 || cnt <= 0) { snprintf(g_gpu_err, sizeof(g_gpu_err), "no CUDA device"); goto done_init; }
            if (g_gpu.cuDeviceGet(&g_gpu.dev, 0) != 0) { snprintf(g_gpu_err, sizeof(g_gpu_err), "cuDeviceGet failed"); goto done_init; }
            if (g_gpu.cuDevicePrimaryCtxRetain(&g_gpu.ctx, g_gpu.dev) != 0 || !g_gpu.ctx) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "cuDevicePrimaryCtxRetain failed"); goto done_init;
            }
            if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != 0) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "cuCtxSetCurrent failed"); goto done_init;
            }
            if (g_gpu.cuDeviceGetAttribute(&g_gpu.cc_major, 75, g_gpu.dev) != 0 ||
                g_gpu.cuDeviceGetAttribute(&g_gpu.cc_minor, 76, g_gpu.dev) != 0) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "cuDeviceGetAttribute cc failed"); goto done_init;
            }

            gpu_nvrtc_prog_t prog = NULL;
            if (g_gpu.nvrtcCreateProgram(&prog, GNFS_CUDA_KERNEL_SRC, "gnfs_sq.cu", 0, NULL, NULL) != 0 || !prog) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "nvrtcCreateProgram failed"); goto done_init;
            }
            char arch_opt[64];
            snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", g_gpu.cc_major, g_gpu.cc_minor);
            const char *opts[1] = {arch_opt};
            gpu_nvrtc_res_t cres = g_gpu.nvrtcCompileProgram(prog, 1, opts);
            if (cres != 0) {
                size_t lsz = 0;
                g_gpu.nvrtcGetProgramLogSize(prog, &lsz);
                if (lsz > 1) {
                    char *log = (char *)malloc(lsz + 1);
                    if (log) {
                        g_gpu.nvrtcGetProgramLog(prog, log);
                        fprintf(stderr, "[GNFS_CUDA] NVRTC compile log:\n%s\n", log);
                        free(log);
                    }
                }
                g_gpu.nvrtcDestroyProgram(&prog);
                snprintf(g_gpu_err, sizeof(g_gpu_err), "nvrtcCompileProgram rc=%d", cres);
                goto done_init;
            }
            size_t ptx_sz = 0;
            if (g_gpu.nvrtcGetPTXSize(prog, &ptx_sz) != 0 || ptx_sz < 16) {
                g_gpu.nvrtcDestroyProgram(&prog);
                goto done_init;
            }
            char *ptx = (char *)malloc(ptx_sz + 1);
            if (!ptx) { g_gpu.nvrtcDestroyProgram(&prog); goto done_init; }
            if (g_gpu.nvrtcGetPTX(prog, ptx) != 0) {
                free(ptx); g_gpu.nvrtcDestroyProgram(&prog); goto done_init;
            }
            ptx[ptx_sz] = '\0';
            g_gpu.nvrtcDestroyProgram(&prog);

            gpu_cu_res_t mrc = g_gpu.cuModuleLoadData(&g_gpu.mod, ptx);
            free(ptx);
            if (mrc != 0 || !g_gpu.mod) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "cuModuleLoadData rc=%d", mrc); goto done_init;
            }
            if (g_gpu.cuModuleGetFunction(&g_gpu.fn_setup, g_gpu.mod, "kernel_sq_setup") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu.fn_sieve, g_gpu.mod, "kernel_sieve_region") != 0) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "cuModuleGetFunction failed"); goto done_init;
            }
            g_gpu_ready = 1;
            ok = 1;
        }
done_init: ;
    }
    return ok;
}

typedef struct {
    gpu_cu_stream_t stream;
    gpu_cu_ptr_t d_sqs;
    gpu_cu_ptr_t d_t1_rho0, d_t1_off0, d_t1_rho1, d_t1_off1;
    gpu_cu_ptr_t d_t1_alw0, d_t1_divj0, d_t2_alw0, d_t2_divj0;
    gpu_cu_ptr_t d_t1_alw1, d_t1_divj1, d_t2_alw1, d_t2_divj1;
    gpu_cu_ptr_t d_meta_cnt, d_meta_ovf;
    gpu_cu_ptr_t d_bkt0, d_bkt0_cnt, d_bkt0_ovf;
    gpu_cu_ptr_t d_bkt1, d_bkt1_cnt, d_bkt1_ovf;
    gpu_cu_ptr_t d_surv, d_surv_cnt;

    GPUSQDesc *h_sqs;
    uint32_t *h_meta_cnt;
    uint8_t *h_meta_ovf;
    int32_t *h_t2_alw0, *h_t2_divj0, *h_t2_alw1, *h_t2_divj1;
    GPUSurvivor *h_surv;
    uint32_t *h_surv_cnt;
    int n_launched;
} GNFSGpuStreamSlot;

typedef struct {
    int B_sq;
    int32_t W, I_q, J_q, logW, c_lim, rows_gpu, n_reg;
    GPUSideConst s0, s1;
    gpu_cu_ptr_t d_p0, d_r0, d_mu0, d_lp0;
    gpu_cu_ptr_t d_p1, d_r1, d_mu1, d_lp1;
    GNFSGpuStreamSlot slots[2];
} GNFSGpuCtx;

static inline void gnfs_gpu_free_slot(GNFSGpuStreamSlot *sl) {
    if (!sl) return;
    if (sl->stream) g_gpu.cuStreamSynchronize(sl->stream);
    if (sl->d_sqs) g_gpu.cuMemFree(sl->d_sqs);
    if (sl->d_t1_rho0) g_gpu.cuMemFree(sl->d_t1_rho0);
    if (sl->d_t1_off0) g_gpu.cuMemFree(sl->d_t1_off0);
    if (sl->d_t1_rho1) g_gpu.cuMemFree(sl->d_t1_rho1);
    if (sl->d_t1_off1) g_gpu.cuMemFree(sl->d_t1_off1);
    if (sl->d_t1_alw0) g_gpu.cuMemFree(sl->d_t1_alw0);
    if (sl->d_t1_divj0) g_gpu.cuMemFree(sl->d_t1_divj0);
    if (sl->d_t2_alw0) g_gpu.cuMemFree(sl->d_t2_alw0);
    if (sl->d_t2_divj0) g_gpu.cuMemFree(sl->d_t2_divj0);
    if (sl->d_t1_alw1) g_gpu.cuMemFree(sl->d_t1_alw1);
    if (sl->d_t1_divj1) g_gpu.cuMemFree(sl->d_t1_divj1);
    if (sl->d_t2_alw1) g_gpu.cuMemFree(sl->d_t2_alw1);
    if (sl->d_t2_divj1) g_gpu.cuMemFree(sl->d_t2_divj1);
    if (sl->d_meta_cnt) g_gpu.cuMemFree(sl->d_meta_cnt);
    if (sl->d_meta_ovf) g_gpu.cuMemFree(sl->d_meta_ovf);
    if (sl->d_bkt0) g_gpu.cuMemFree(sl->d_bkt0);
    if (sl->d_bkt0_cnt) g_gpu.cuMemFree(sl->d_bkt0_cnt);
    if (sl->d_bkt0_ovf) g_gpu.cuMemFree(sl->d_bkt0_ovf);
    if (sl->d_bkt1) g_gpu.cuMemFree(sl->d_bkt1);
    if (sl->d_bkt1_cnt) g_gpu.cuMemFree(sl->d_bkt1_cnt);
    if (sl->d_bkt1_ovf) g_gpu.cuMemFree(sl->d_bkt1_ovf);
    if (sl->d_surv) g_gpu.cuMemFree(sl->d_surv);
    if (sl->d_surv_cnt) g_gpu.cuMemFree(sl->d_surv_cnt);
    if (sl->h_sqs) g_gpu.cuMemFreeHost(sl->h_sqs);
    if (sl->h_meta_cnt) g_gpu.cuMemFreeHost(sl->h_meta_cnt);
    if (sl->h_meta_ovf) g_gpu.cuMemFreeHost(sl->h_meta_ovf);
    if (sl->h_t2_alw0) g_gpu.cuMemFreeHost(sl->h_t2_alw0);
    if (sl->h_t2_divj0) g_gpu.cuMemFreeHost(sl->h_t2_divj0);
    if (sl->h_t2_alw1) g_gpu.cuMemFreeHost(sl->h_t2_alw1);
    if (sl->h_t2_divj1) g_gpu.cuMemFreeHost(sl->h_t2_divj1);
    if (sl->h_surv) g_gpu.cuMemFreeHost(sl->h_surv);
    if (sl->h_surv_cnt) g_gpu.cuMemFreeHost(sl->h_surv_cnt);
    if (sl->stream) g_gpu.cuStreamDestroy(sl->stream);
    memset(sl, 0, sizeof(*sl));
}

static inline void gnfs_gpu_destroy_ctx(GNFSGpuCtx *ctx) {
    if (!ctx) return;
    if (g_gpu_ready) g_gpu.cuCtxSetCurrent(g_gpu.ctx);
    gnfs_gpu_free_slot(&ctx->slots[0]);
    gnfs_gpu_free_slot(&ctx->slots[1]);
    if (ctx->d_p0) g_gpu.cuMemFree(ctx->d_p0);
    if (ctx->d_r0) g_gpu.cuMemFree(ctx->d_r0);
    if (ctx->d_mu0) g_gpu.cuMemFree(ctx->d_mu0);
    if (ctx->d_lp0) g_gpu.cuMemFree(ctx->d_lp0);
    if (ctx->d_p1) g_gpu.cuMemFree(ctx->d_p1);
    if (ctx->d_r1) g_gpu.cuMemFree(ctx->d_r1);
    if (ctx->d_mu1) g_gpu.cuMemFree(ctx->d_mu1);
    if (ctx->d_lp1) g_gpu.cuMemFree(ctx->d_lp1);
    free(ctx);
}

static inline GNFSGpuCtx *gnfs_gpu_create_ctx(
    int B_sq_req,
    int32_t W,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    const GNFSGpuSideInput *side0,
    const GNFSGpuSideInput *side1
) {
    if (!gnfs_gpu_init_internal()) return NULL;
    if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != 0) return NULL;
    if (W < 256 || W > GPU_REG_SIZE || (W & (W - 1)) != 0) return NULL;
    if (side0->bk_e > 262144 || side1->bk_e > 262144) return NULL;

    int32_t rows_gpu = GPU_REG_SIZE >> logW;
    int32_t n_reg = (J_q + rows_gpu - 1) / rows_gpu;
    if (n_reg <= 0 || rows_gpu <= 0) return NULL;

    size_t vram_free = 0, vram_tot = 0;
    if (g_gpu.cuMemGetInfo(&vram_free, &vram_tot) != 0) vram_free = (size_t)4ULL << 30;
    size_t budget = (size_t)2900ULL << 20;
    if ((vram_free * 7ULL) / 10ULL < budget) budget = (vram_free * 7ULL) / 10ULL;

    int B_sq = B_sq_req;
    size_t fixed_surv = 2ULL * (size_t)GPU_MAX_BATCH_SURV * sizeof(GPUSurvivor);
    size_t per_sq_2x = 2ULL * (
        2ULL * (size_t)n_reg * GPU_CAP_BKT * sizeof(uint32_t) +
        (size_t)(side0->split_idx + side1->split_idx) * 2ULL * sizeof(int32_t) +
        8ULL * GPU_MAX_ALW * sizeof(int32_t) + 512ULL
    );
    while (B_sq > 8 && (fixed_surv + (size_t)B_sq * per_sq_2x) > budget) {
        B_sq >>= 1;
    }
    if (B_sq < 4) B_sq = 4;

    GNFSGpuCtx *ctx = (GNFSGpuCtx *)calloc(1, sizeof(GNFSGpuCtx));
    if (!ctx) return NULL;
    ctx->B_sq = B_sq;
    ctx->W = W;
    ctx->I_q = I_q;
    ctx->J_q = J_q;
    ctx->logW = logW;
    ctx->c_lim = J_q << logW;
    ctx->rows_gpu = rows_gpu;
    ctx->n_reg = n_reg;

    for (int i = 0; i < 6; ++i) {
        ctx->s0.dc[i] = side0->dc[i];
        ctx->s1.dc[i] = side1->dc[i];
    }
    ctx->s0.fudge = side0->fudge; ctx->s0.dcoeffs_shift = side0->dcoeffs_shift;
    ctx->s0.deg = side0->deg; ctx->s0.split_idx = side0->split_idx; ctx->s0.bk_e = side0->bk_e;
    ctx->s1.fudge = side1->fudge; ctx->s1.dcoeffs_shift = side1->dcoeffs_shift;
    ctx->s1.deg = side1->deg; ctx->s1.split_idx = side1->split_idx; ctx->s1.bk_e = side1->bk_e;

    size_t b0 = (size_t)(side0->bk_e > 0 ? side0->bk_e : 1);
    size_t b1 = (size_t)(side1->bk_e > 0 ? side1->bk_e : 1);
    if (g_gpu.cuMemAlloc(&ctx->d_p0, b0 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_r0, b0 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_mu0, b0 * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_lp0, b0) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_p1, b1 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_r1, b1 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_mu1, b1 * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_lp1, b1) != 0) {
        gnfs_gpu_destroy_ctx(ctx);
        return NULL;
    }

    for (int i = 0; i < 2; ++i) {
        GNFSGpuStreamSlot *sl = &ctx->slots[i];
        if (g_gpu.cuStreamCreate(&sl->stream, 0) != 0) { gnfs_gpu_destroy_ctx(ctx); return NULL; }
        size_t sp0 = (size_t)B_sq * (size_t)(side0->split_idx > 0 ? side0->split_idx : 1);
        size_t sp1 = (size_t)B_sq * (size_t)(side1->split_idx > 0 ? side1->split_idx : 1);
        size_t bkt_elems = (size_t)B_sq * (size_t)n_reg * (size_t)GPU_CAP_BKT;
        size_t sq_reg_tot = (size_t)B_sq * (size_t)n_reg;
        size_t alw_elems = (size_t)B_sq * (size_t)GPU_MAX_ALW;
        size_t divj_elems = (size_t)B_sq * (size_t)GPU_MAX_DIVJ;

        if (g_gpu.cuMemAlloc(&sl->d_sqs, (size_t)B_sq * sizeof(GPUSQDesc)) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t1_rho0, sp0 * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t1_off0, sp0 * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t1_rho1, sp1 * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t1_off1, sp1 * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t1_alw0, alw_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t1_divj0, divj_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t2_alw0, alw_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t2_divj0, divj_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t1_alw1, alw_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t1_divj1, divj_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t2_alw1, alw_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_t2_divj1, divj_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_meta_cnt, (size_t)B_sq * 8ULL * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_meta_ovf, (size_t)B_sq * 8ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt0, bkt_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt0_cnt, sq_reg_tot * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt0_ovf, sq_reg_tot) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt1, bkt_elems * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt1_cnt, sq_reg_tot * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt1_ovf, sq_reg_tot) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_surv, (size_t)GPU_MAX_BATCH_SURV * sizeof(GPUSurvivor)) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_surv_cnt, 4ULL) != 0) {
            gnfs_gpu_destroy_ctx(ctx);
            return NULL;
        }
        if (g_gpu.cuMemAllocHost((void **)&sl->h_sqs, (size_t)B_sq * sizeof(GPUSQDesc)) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_meta_cnt, (size_t)B_sq * 8ULL * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_meta_ovf, (size_t)B_sq * 8ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_t2_alw0, alw_elems * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_t2_divj0, divj_elems * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_t2_alw1, alw_elems * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_t2_divj1, divj_elems * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_surv, (size_t)GPU_MAX_BATCH_SURV * sizeof(GPUSurvivor)) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_surv_cnt, 4ULL) != 0) {
            gnfs_gpu_destroy_ctx(ctx);
            return NULL;
        }
    }

    gpu_cu_stream_t st0 = ctx->slots[0].stream;
    if (side0->bk_e > 0) {
        g_gpu.cuMemcpyHtoDAsync(ctx->d_p0, side0->sieve_p, (size_t)side0->bk_e * 4ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_r0, side0->sieve_r, (size_t)side0->bk_e * 4ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_mu0, side0->sieve_mu64, (size_t)side0->bk_e * 8ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_lp0, side0->sieve_logp, (size_t)side0->bk_e, st0);
    }
    if (side1->bk_e > 0) {
        g_gpu.cuMemcpyHtoDAsync(ctx->d_p1, side1->sieve_p, (size_t)side1->bk_e * 4ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_r1, side1->sieve_r, (size_t)side1->bk_e * 4ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_mu1, side1->sieve_mu64, (size_t)side1->bk_e * 8ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_lp1, side1->sieve_logp, (size_t)side1->bk_e, st0);
    }
    if (g_gpu.cuStreamSynchronize(st0) != 0) {
        gnfs_gpu_destroy_ctx(ctx);
        return NULL;
    }
    return ctx;
}

static inline int gnfs_gpu_launch_batch(
    GNFSGpuCtx *ctx,
    int slot_idx,
    const GPUSQDesc *host_sqs,
    int n_sq_batch
) {
    if (!ctx || n_sq_batch <= 0 || n_sq_batch > ctx->B_sq) return -1;
    if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != 0) return -1;
    GNFSGpuStreamSlot *sl = &ctx->slots[slot_idx];
    sl->n_launched = n_sq_batch;
    memcpy(sl->h_sqs, host_sqs, (size_t)n_sq_batch * sizeof(GPUSQDesc));

    size_t sq_reg = (size_t)n_sq_batch * (size_t)ctx->n_reg;
    if (g_gpu.cuMemcpyHtoDAsync(sl->d_sqs, sl->h_sqs, (size_t)n_sq_batch * sizeof(GPUSQDesc), sl->stream) != 0 ||
        g_gpu.cuMemsetD32Async(sl->d_bkt0_cnt, 0U, sq_reg, sl->stream) != 0 ||
        g_gpu.cuMemsetD32Async(sl->d_bkt1_cnt, 0U, sq_reg, sl->stream) != 0 ||
        g_gpu.cuMemsetD8Async(sl->d_bkt0_ovf, 0U, sq_reg, sl->stream) != 0 ||
        g_gpu.cuMemsetD8Async(sl->d_bkt1_ovf, 0U, sq_reg, sl->stream) != 0 ||
        g_gpu.cuMemsetD32Async(sl->d_meta_cnt, 0U, (size_t)n_sq_batch * 8ULL, sl->stream) != 0 ||
        g_gpu.cuMemsetD8Async(sl->d_meta_ovf, 0U, (size_t)n_sq_batch * 8ULL, sl->stream) != 0 ||
        g_gpu.cuMemsetD32Async(sl->d_surv_cnt, 0U, 1ULL, sl->stream) != 0) {
        return -1;
    }

    int max_bk = (ctx->s0.bk_e > ctx->s1.bk_e) ? ctx->s0.bk_e : ctx->s1.bk_e;
    if (max_bk < 1) max_bk = 1;
    unsigned int gy_setup = (unsigned int)((max_bk + 255) / 256);

    void *p_setup[] = {
        &sl->d_sqs, &ctx->s0, &ctx->s1,
        &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->c_lim, &ctx->n_reg,
        &ctx->d_p0, &ctx->d_r0, &ctx->d_mu0, &ctx->d_p1, &ctx->d_r1, &ctx->d_mu1,
        &sl->d_t1_rho0, &sl->d_t1_off0, &sl->d_t1_rho1, &sl->d_t1_off1,
        &sl->d_t1_alw0, &sl->d_t1_divj0, &sl->d_t2_alw0, &sl->d_t2_divj0,
        &sl->d_t1_alw1, &sl->d_t1_divj1, &sl->d_t2_alw1, &sl->d_t2_divj1,
        &sl->d_meta_cnt, &sl->d_meta_ovf,
        &sl->d_bkt0, &sl->d_bkt0_cnt, &sl->d_bkt0_ovf,
        &sl->d_bkt1, &sl->d_bkt1_cnt, &sl->d_bkt1_ovf
    };
    if (g_gpu.cuLaunchKernel(
            g_gpu.fn_setup, (unsigned int)n_sq_batch, gy_setup, 1U,
            256U, 1U, 1U, 0U, sl->stream, p_setup, NULL) != 0) {
        return -1;
    }

    void *p_sieve[] = {
        &sl->d_sqs, &ctx->s0, &ctx->s1,
        &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->rows_gpu, &ctx->n_reg,
        &ctx->d_p0, &ctx->d_lp0, &ctx->d_p1, &ctx->d_lp1,
        &sl->d_t1_rho0, &sl->d_t1_off0, &sl->d_t1_rho1, &sl->d_t1_off1,
        &sl->d_t1_alw0, &sl->d_t1_divj0, &sl->d_t2_alw0, &sl->d_t2_divj0,
        &sl->d_t1_alw1, &sl->d_t1_divj1, &sl->d_t2_alw1, &sl->d_t2_divj1,
        &sl->d_meta_cnt, &sl->d_meta_ovf,
        &sl->d_bkt0, &sl->d_bkt0_cnt, &sl->d_bkt0_ovf,
        &sl->d_bkt1, &sl->d_bkt1_cnt, &sl->d_bkt1_ovf,
        &sl->d_surv, &sl->d_surv_cnt
    };
    if (g_gpu.cuLaunchKernel(
            g_gpu.fn_sieve, (unsigned int)n_sq_batch, (unsigned int)ctx->n_reg, 1U,
            256U, 1U, 1U, 0U, sl->stream, p_sieve, NULL) != 0) {
        return -1;
    }

    if (g_gpu.cuMemcpyDtoHAsync(sl->h_surv_cnt, sl->d_surv_cnt, 4ULL, sl->stream) != 0 ||
        g_gpu.cuMemcpyDtoHAsync(sl->h_meta_cnt, sl->d_meta_cnt, (size_t)n_sq_batch * 8ULL * 4ULL, sl->stream) != 0 ||
        g_gpu.cuMemcpyDtoHAsync(sl->h_meta_ovf, sl->d_meta_ovf, (size_t)n_sq_batch * 8ULL, sl->stream) != 0 ||
        g_gpu.cuMemcpyDtoHAsync(sl->h_t2_alw0, sl->d_t2_alw0, (size_t)n_sq_batch * GPU_MAX_ALW * 4ULL, sl->stream) != 0 ||
        g_gpu.cuMemcpyDtoHAsync(sl->h_t2_divj0, sl->d_t2_divj0, (size_t)n_sq_batch * GPU_MAX_DIVJ * 4ULL, sl->stream) != 0 ||
        g_gpu.cuMemcpyDtoHAsync(sl->h_t2_alw1, sl->d_t2_alw1, (size_t)n_sq_batch * GPU_MAX_ALW * 4ULL, sl->stream) != 0 ||
        g_gpu.cuMemcpyDtoHAsync(sl->h_t2_divj1, sl->d_t2_divj1, (size_t)n_sq_batch * GPU_MAX_DIVJ * 4ULL, sl->stream) != 0) {
        return -1;
    }
    return 0;
}

static inline int gnfs_gpu_sync_slot_hdr(GNFSGpuCtx *ctx, int slot_idx, uint32_t *n_surv_out) {
    if (!ctx) return -1;
    if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != 0) return -1;
    GNFSGpuStreamSlot *sl = &ctx->slots[slot_idx];
    if (g_gpu.cuStreamSynchronize(sl->stream) != 0) return -1;
    uint32_t n = *sl->h_surv_cnt;
    if (n > (uint32_t)GPU_MAX_BATCH_SURV) n = (uint32_t)GPU_MAX_BATCH_SURV;
    if (n > 0U) {
        if (g_gpu.cuMemcpyDtoHAsync(sl->h_surv, sl->d_surv, (size_t)n * sizeof(GPUSurvivor), sl->stream) != 0 ||
            g_gpu.cuStreamSynchronize(sl->stream) != 0) {
            return -1;
        }
    }
    *n_surv_out = n;
    return 0;
}

#endif
