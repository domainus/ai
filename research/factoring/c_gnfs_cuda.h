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
#define GPU_MAX_ALW         64
#define GPU_MAX_DIVJ        64
#define GPU_CAP_HITS        24
#define GPU_MAX_REG_SURV    255
#define GPU_MAX_RAW_SURV    1048576
#define GPU_MAX_HOST_SURV   262144
#define GPU_MAX_SMALL_FB    64

typedef struct {
    int64_t u0, v0, u1, v1;
    uint64_t q;
    uint64_t q_mu;
    double log2_q;
} GPUSQDesc;

typedef struct {
    double dc[6];
    double fudge;
    uint64_t c0_lo, c0_hi, c1_lo, c1_hi;
    uint64_t coeff_lo[6];
    uint64_t coeff_mid[6];
    uint64_t coeff_hi[6];
    uint64_t B_bound, lp1_bound, lp2_bound;
    int32_t dcoeffs_shift, deg, split_idx, bk_e, sp_small;
    int32_t c0_neg, c1_neg, can_eval_128_gpu, use_2lp, all_fb_in_bkt, n_small;
    int32_t can_eval_256_gpu;
    int32_t coeff_neg[6];
    int32_t coeff_bits[6];
    uint32_t small_p[GPU_MAX_SMALL_FB];
    uint32_t small_r[GPU_MAX_SMALL_FB];
    uint64_t small_mu[GPU_MAX_SMALL_FB];
    float fc[6];
    float fc_shift;
    float _fpad;
    int32_t lp_base;
    int32_t lp_use_lut;
    int32_t lp_cut[8];
    int32_t sp_w;
    int32_t _sp_pad;
} GPUSideConst;

typedef struct {
    double dc[6];
    double fudge;
    uint64_t c0_lo, c0_hi, c1_lo, c1_hi;
    uint64_t coeff_lo[6];
    uint64_t coeff_mid[6];
    uint64_t coeff_hi[6];
    uint64_t B_bound, lp1_bound, lp2_bound;
    int32_t dcoeffs_shift, deg, split_idx, bk_e, sp_small;
    int32_t c0_neg, c1_neg, can_eval_128_gpu, use_2lp, all_fb_in_bkt, n_small;
    int32_t can_eval_256_gpu;
    int32_t coeff_neg[6];
    int32_t coeff_bits[6];
    uint32_t small_p[GPU_MAX_SMALL_FB];
    uint32_t small_r[GPU_MAX_SMALL_FB];
    uint64_t small_mu[GPU_MAX_SMALL_FB];
    float fc[6];
    float fc_shift;
    float _fpad;
    int32_t lp_base;
    int32_t lp_use_lut;
    int32_t lp_cut[8];
    int32_t sp_w;
    int32_t _sp_pad;
    const uint32_t *sieve_p;
    const uint32_t *sieve_r;
    const uint64_t *sieve_mu64;
    const uint8_t *sieve_logp;
    const uint32_t *sieve_inv32;
    const uint32_t *sieve_maxq32;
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
typedef void *gpu_cu_event_t;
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
    gpu_cu_fn_t fn_filter_s0;
    gpu_cu_fn_t fn_filter_s1;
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
    gpu_cu_res_t (*cuEventCreate)(gpu_cu_event_t *, unsigned int);
    gpu_cu_res_t (*cuEventDestroy)(gpu_cu_event_t);
    gpu_cu_res_t (*cuEventRecord)(gpu_cu_event_t, gpu_cu_stream_t);
    gpu_cu_res_t (*cuEventElapsedTime)(float *, gpu_cu_event_t, gpu_cu_event_t);
    gpu_cu_res_t (*cuFuncSetAttribute)(gpu_cu_fn_t, int, int);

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
"#define MAX_ALW 64\n"
"#define MAX_DIVJ 64\n"
"#define CAP_HITS 24\n"
"#define MAX_REG_SURV 255\n"
"#define MAX_RAW_SURV 1048576U\n"
"#define MAX_HOST_SURV 262144U\n"
"#define MAX_SMALL_FB 64\n"
"struct SQDesc { i64 u0, v0, u1, v1; u64 q; u64 q_mu; double log2_q; };\n"
"struct SideConst {\n"
"    double dc[6]; double fudge;\n"
"    u64 c0_lo, c0_hi, c1_lo, c1_hi;\n"
"    u64 coeff_lo[6]; u64 coeff_mid[6]; u64 coeff_hi[6];\n"
"    u64 B_bound, lp1_bound, lp2_bound;\n"
"    i32 dcoeffs_shift, deg, split_idx, bk_e, sp_small;\n"
"    i32 c0_neg, c1_neg, can_eval_128_gpu, use_2lp, all_fb_in_bkt, n_small;\n"
"    i32 can_eval_256_gpu;\n"
"    i32 coeff_neg[6]; i32 coeff_bits[6];\n"
"    u32 small_p[MAX_SMALL_FB];\n"
"    u32 small_r[MAX_SMALL_FB];\n"
"    u64 small_mu[MAX_SMALL_FB];\n"
"    float fc[6]; float fc_shift; float _fpad;\n"
"    i32 lp_base; i32 lp_use_lut; i32 lp_cut[8];\n"
"    i32 sp_w; i32 _sp_pad;\n"
"};\n"
"struct GPUSurv { i32 sq_local; i32 reg; u16 pos; u8 cnt0; u8 cnt1; u8 ovf0; u8 ovf1; u8 _pad[2]; i32 hits0[CAP_HITS]; i32 hits1[CAP_HITS]; };\n"
"\n"
"__device__ __forceinline__ u32 barrett_mod_u64(u64 val, u32 p, u64 mu) {\n"
"    u64 q = __umul64hi(val, mu);\n"
"    u64 r = val - q * (u64)p;\n"
"    if (r >= (u64)p) r -= (u64)p;\n"
"    return (u32)r;\n"
"}\n"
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
"__device__ __forceinline__ i32 fast_div_pos_i32(i32 a, i32 b) {\n"
"    if ((a | b) < 16777216) {\n"
"        i32 q = (i32)__fdiv_rz((float)a, (float)b);\n"
"        if (q * b > a) --q;\n"
"        else if ((q + 1) * b <= a) ++q;\n"
"        return q;\n"
"    }\n"
"    return a / b;\n"
"}\n"
"\n"
"__device__ __forceinline__ u32 invmod_u32(u32 a, u32 p) {\n"
"    i32 t = 0, newt = 1;\n"
"    i32 r = (i32)p, newr = (i32)a;\n"
"    while (newr != 0) {\n"
"        i32 q;\n"
"        if (r < (newr << 2)) {\n"
"            if (r < (newr << 1)) q = 1;\n"
"            else q = (r < 3 * newr) ? 2 : 3;\n"
"        } else {\n"
"            q = fast_div_pos_i32(r, newr);\n"
"        }\n"
"        i32 tt = t - q * newt; t = newt; newt = tt;\n"
"        i32 tr = r - q * newr; r = newr; newr = tr;\n"
"    }\n"
"    if (t < 0) t += (i32)p;\n"
"    return (u32)t;\n"
"}\n"
"\n"
"__device__ __forceinline__ u32 gpu_gcd32(u32 a, u32 b) {\n"
"    if (a == 0U) return b;\n"
"    if (b == 0U) return a;\n"
"    u32 sh = (u32)__ffs((int)(a | b)) - 1U;\n"
"    a >>= ((u32)__ffs((int)a) - 1U);\n"
"    do {\n"
"        b >>= ((u32)__ffs((int)b) - 1U);\n"
"        if (a > b) { u32 t = a; a = b; b = t; }\n"
"        b -= a;\n"
"    } while (b != 0U);\n"
"    return a << sh;\n"
"}\n"
"\n"
"__device__ __forceinline__ u64 gpu_gcd64(u64 a, u64 b) {\n"
"    if (a == 0ULL) return b;\n"
"    if (b == 0ULL) return a;\n"
"    u32 sh = (u32)__ffsll((i64)(a | b)) - 1U;\n"
"    a >>= ((u32)__ffsll((i64)a) - 1U);\n"
"    do {\n"
"        b >>= ((u32)__ffsll((i64)b) - 1U);\n"
"        if (a > b) { u64 t = a; a = b; b = t; }\n"
"        b -= a;\n"
"    } while (b != 0ULL);\n"
"    return a << sh;\n"
"}\n"
"\n"
"__device__ __forceinline__ void fk_basis(i32 p, i32 rh, i32 W, i32 *a0o, i32 *b0o, i32 *a1o, i32 *b1o) {\n"
"    i32 x = p, y = p - rh, b0 = 0, b1 = 1;\n"
"    while (x >= W && y >= W) {\n"
"        if (x >= y) {\n"
"            if (x < (y << 2)) {\n"
"                if (x < (y << 1)) { x -= y; b0 += b1; }\n"
"                else if (x < 3 * y) { x -= (y << 1); b0 += (b1 << 1); }\n"
"                else { x -= 3 * y; b0 += 3 * b1; }\n"
"            } else { i32 q = fast_div_pos_i32(x, y); x -= q * y; b0 += q * b1; }\n"
"        } else {\n"
"            if (y < (x << 2)) {\n"
"                if (y < (x << 1)) { y -= x; b1 += b0; }\n"
"                else if (y < 3 * x) { y -= (x << 1); b1 += (b0 << 1); }\n"
"                else { y -= 3 * x; b1 += 3 * b0; }\n"
"            } else { i32 q = fast_div_pos_i32(y, x); y -= q * x; b1 += q * b0; }\n"
"        }\n"
"    }\n"
"    if (x >= W) { i32 k = fast_div_pos_i32(x - W, y) + 1; x -= k * y; b0 += k * b1; }\n"
"    else if (y >= W) { i32 k = fast_div_pos_i32(y - W, x) + 1; y -= k * x; b1 += k * b0; }\n"
"    *a0o = x; *b0o = b0; *a1o = -y; *b1o = b1;\n"
"}\n"
"\n"
"__device__ __forceinline__ void push_bkt(i32 sq, i32 reg, u32 hi_k, u32 pos, i32 n_reg, i32 cap_bkt, u32 *bkt, u32 *bkt_cnt, u8 *bkt_ovf) {\n"
"    u32 idx = (u32)(sq * n_reg + reg);\n"
"    u32 slot = atomicAdd(&bkt_cnt[idx], 1U);\n"
"    if (slot < (u32)cap_bkt) {\n"
"        bkt[(u64)idx * (u64)cap_bkt + (u64)slot] = hi_k | pos;\n"
"    } else {\n"
"        bkt_ovf[idx] = 1U;\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_sq_setup_side(\n"
"    const SQDesc * __restrict__ sqs,\n"
"    i32 split_idx, i32 k_start, i32 k_end, i32 k_bkt_base, i32 n_sq_batch, u32 mbase_off,\n"
"    i32 W, i32 I_q, i32 J_q, i32 logW, i32 c_lim, i32 n_reg, i32 cap_bkt,\n"
"    const u32 * __restrict__ pp, const u32 * __restrict__ rr, const u64 * __restrict__ mmu,\n"
"    i32 *t1_rho, i32 *t1_off,\n"
"    i32 *t1_alw, i32 *t1_divj, i32 *t2_alw, i32 *t2_divj,\n"
"    u32 *meta_cnt, u8 *meta_ovf,\n"
"    u32 *bkt, u32 *bkt_cnt, u8 *bkt_ovf\n"
") {\n"
"    __shared__ u32 s_cnt[1024];\n"
"    __shared__ u32 s_gbase[1024];\n"
"    __shared__ i32 s_rh[8][256];\n"
"    __shared__ SQDesc s_sqs[8];\n"
"    u32 tid = (u32)threadIdx.x;\n"
"    i32 sq0 = (i32)blockIdx.y * 8;\n"
"    i32 cnt = n_sq_batch - sq0;\n"
"    if (cnt > 8) cnt = 8;\n"
"    if (cnt <= 0) return;\n"
"    if (tid < (u32)cnt) s_sqs[tid] = sqs[sq0 + (i32)tid];\n"
"    __syncthreads();\n"
"    i32 block_k0 = k_start + (i32)(blockIdx.x * 256U);\n"
"    i32 k = block_k0 + (i32)tid;\n"
"    u32 hi_k = ((u32)(k - k_bkt_base)) << 14;\n"
"    i32 wm1 = W - 1;\n"
"    u32 p32 = 0U;\n"
"    if (k < k_end) {\n"
"        p32 = pp[k];\n"
"        u32 r32 = rr[k];\n"
"        u64 mu = mmu[k];\n"
"        u32 Ap_arr[8], Bp_arr[8], pref[8];\n"
"        u32 prod = 1U;\n"
"        #pragma unroll\n"
"        for (int m = 0; m < 8; ++m) {\n"
"            if (m < cnt) {\n"
"                SQDesc d = s_sqs[m];\n"
"                u32 Ap, Bp;\n"
"                if (r32 == p32) {\n"
"                    Ap = barrett_mod_s64(d.v0, p32, mu);\n"
"                    Bp = barrett_mod_s64(d.v1, p32, mu);\n"
"                } else {\n"
"                    Ap = barrett_mod_s64(d.u0 - (i64)r32 * d.v0, p32, mu);\n"
"                    Bp = barrett_mod_s64(d.u1 - (i64)r32 * d.v1, p32, mu);\n"
"                }\n"
"                Ap_arr[m] = Ap;\n"
"                Bp_arr[m] = Bp;\n"
"                pref[m] = prod;\n"
"                if (Ap != 0U) prod = barrett_mod_u64((u64)prod * (u64)Ap, p32, mu);\n"
"            }\n"
"        }\n"
"        u32 inv_p = (prod == 1U) ? 1U : invmod_u32(prod, p32);\n"
"        #pragma unroll\n"
"        for (int m = 7; m >= 0; --m) {\n"
"            if (m < cnt) {\n"
"                u32 Ap = Ap_arr[m];\n"
"                u32 Bp = Bp_arr[m];\n"
"                i32 sq = sq0 + m;\n"
"                u32 mbase = (u32)sq * 8U + mbase_off;\n"
"                if (k < split_idx) {\n"
"                    i32 tidx = sq * split_idx + k;\n"
"                    if (Ap == 0U) {\n"
"                        if (Bp == 0U) {\n"
"                            t1_rho[tidx] = -2; t1_off[tidx] = 0;\n"
"                            u32 pos = atomicAdd(&meta_cnt[mbase + 0U], 1U);\n"
"                            if (pos < (u32)MAX_ALW) t1_alw[(u64)sq * (u64)MAX_ALW + pos] = k;\n"
"                            else meta_ovf[mbase + 0U] = 1U;\n"
"                        } else {\n"
"                            t1_rho[tidx] = -3; t1_off[tidx] = -1;\n"
"                            if (p32 <= (u32)J_q) {\n"
"                                u32 pos = atomicAdd(&meta_cnt[mbase + 1U], 1U);\n"
"                                if (pos < (u32)MAX_DIVJ) t1_divj[(u64)sq * (u64)MAX_DIVJ + pos] = k;\n"
"                                else meta_ovf[mbase + 1U] = 1U;\n"
"                            }\n"
"                        }\n"
"                    } else {\n"
"                        u32 invA = barrett_mod_u64((u64)inv_p * (u64)pref[m], p32, mu);\n"
"                        inv_p = barrett_mod_u64((u64)inv_p * (u64)Ap, p32, mu);\n"
"                        u32 negB = (Bp == 0U) ? 0U : (p32 - Bp);\n"
"                        u32 rh = barrett_mod_u64((u64)negB * (u64)invA, p32, mu);\n"
"                        u32 st = barrett_mod_u64((u64)rh + (u64)I_q, p32, mu);\n"
"                        t1_rho[tidx] = (i32)rh;\n"
"                        t1_off[tidx] = (i32)st;\n"
"                    }\n"
"                    s_rh[m][tid] = -1;\n"
"                } else {\n"
"                    if (Ap == 0U) {\n"
"                        if (Bp == 0U) {\n"
"                            u32 pos = atomicAdd(&meta_cnt[mbase + 2U], 1U);\n"
"                            if (pos < (u32)MAX_ALW) t2_alw[(u64)sq * (u64)MAX_ALW + pos] = k;\n"
"                            else meta_ovf[mbase + 2U] = 1U;\n"
"                        } else if (p32 <= (u32)J_q) {\n"
"                            u32 pos = atomicAdd(&meta_cnt[mbase + 3U], 1U);\n"
"                            if (pos < (u32)MAX_DIVJ) t2_divj[(u64)sq * (u64)MAX_DIVJ + pos] = k;\n"
"                            else meta_ovf[mbase + 3U] = 1U;\n"
"                        }\n"
"                        s_rh[m][tid] = -1;\n"
"                    } else {\n"
"                        u32 invA = barrett_mod_u64((u64)inv_p * (u64)pref[m], p32, mu);\n"
"                        inv_p = barrett_mod_u64((u64)inv_p * (u64)Ap, p32, mu);\n"
"                        u32 negB = (Bp == 0U) ? 0U : (p32 - Bp);\n"
"                        s_rh[m][tid] = (i32)barrett_mod_u64((u64)negB * (u64)invA, p32, mu);\n"
"                    }\n"
"                }\n"
"            }\n"
"        }\n"
"    } else {\n"
"        #pragma unroll\n"
"        for (int m = 0; m < 8; ++m) s_rh[m][tid] = -1;\n"
"    }\n"
"    if (block_k0 + 255 < split_idx) return;\n"
"    for (int m = 0; m < cnt; ++m) {\n"
"        i32 sq = sq0 + m;\n"
"        i32 rh = s_rh[m][tid];\n"
"        int fk_mode = 0;\n"
"        i32 limA = 0, limB = 0, s0 = 0, s1 = 0, s2 = 0;\n"
"        if (rh == 0) {\n"
"            fk_mode = 1;\n"
"        } else if (rh > 0) {\n"
"            i32 a0, b0, a1, b1;\n"
"            fk_basis((i32)p32, rh, W, &a0, &b0, &a1, &b1);\n"
"            i32 b0c = (b0 > J_q + 2) ? (J_q + 2) : b0;\n"
"            i32 b1c = (b1 > J_q + 2) ? (J_q + 2) : b1;\n"
"            limA = W - a0; limB = -a1;\n"
"            s0 = (b0c << logW) + a0;\n"
"            s1 = (b1c << logW) + a1;\n"
"            s2 = s0 + s1;\n"
"            fk_mode = 2;\n"
"        }\n"
"        if (n_reg <= 1024) {\n"
"            u32 base_reg = (u32)(sq * n_reg);\n"
"            for (u32 ri = tid; ri < (u32)n_reg; ri += 256U) s_cnt[ri] = 0U;\n"
"            __syncthreads();\n"
"            if (fk_mode == 1) {\n"
"                i32 c = I_q;\n"
"                for (i32 j = 1; j <= J_q; ++j, c += W) {\n"
"                    atomicAdd(&s_cnt[(u32)(c >> 14)], 1U);\n"
"                }\n"
"            } else if (fk_mode == 2) {\n"
"                i32 c = I_q - W, x = I_q;\n"
"                while (1) {\n"
"                    i32 sc = (x < limA) ? s0 : ((x >= limB) ? s1 : s2);\n"
"                    c += sc;\n"
"                    if (c >= c_lim) break;\n"
"                    x = c & wm1;\n"
"                    atomicAdd(&s_cnt[(u32)(c >> 14)], 1U);\n"
"                }\n"
"            }\n"
"            __syncthreads();\n"
"            for (u32 ri = tid; ri < (u32)n_reg; ri += 256U) {\n"
"                u32 b_cnt = s_cnt[ri];\n"
"                u32 gb = 0U;\n"
"                if (b_cnt > 0U) {\n"
"                    gb = atomicAdd(&bkt_cnt[base_reg + ri], b_cnt);\n"
"                    if (gb + b_cnt > (u32)cap_bkt) bkt_ovf[base_reg + ri] = 1U;\n"
"                }\n"
"                s_gbase[ri] = gb;\n"
"            }\n"
"            __syncthreads();\n"
"            if (fk_mode == 1) {\n"
"                i32 c = I_q;\n"
"                for (i32 j = 1; j <= J_q; ++j, c += W) {\n"
"                    u32 rg = (u32)(c >> 14);\n"
"                    u32 slot = atomicAdd(&s_gbase[rg], 1U);\n"
"                    if (slot < (u32)cap_bkt) bkt[(u64)(base_reg + rg) * (u64)cap_bkt + (u64)slot] = hi_k | ((u32)c & 0x3FFFU);\n"
"                }\n"
"            } else if (fk_mode == 2) {\n"
"                i32 c = I_q - W, x = I_q;\n"
"                while (1) {\n"
"                    i32 sc = (x < limA) ? s0 : ((x >= limB) ? s1 : s2);\n"
"                    c += sc;\n"
"                    if (c >= c_lim) break;\n"
"                    x = c & wm1;\n"
"                    u32 rg = (u32)(c >> 14);\n"
"                    u32 slot = atomicAdd(&s_gbase[rg], 1U);\n"
"                    if (slot < (u32)cap_bkt) bkt[(u64)(base_reg + rg) * (u64)cap_bkt + (u64)slot] = hi_k | ((u32)c & 0x3FFFU);\n"
"                }\n"
"            }\n"
"            __syncthreads();\n"
"        } else {\n"
"            if (fk_mode == 1) {\n"
"                i32 c = I_q;\n"
"                for (i32 j = 1; j <= J_q; ++j, c += W) {\n"
"                    push_bkt(sq, c >> 14, hi_k, (u32)c & 0x3FFFU, n_reg, cap_bkt, bkt, bkt_cnt, bkt_ovf);\n"
"                }\n"
"            } else if (fk_mode == 2) {\n"
"                i32 c = I_q - W, x = I_q;\n"
"                while (1) {\n"
"                    i32 sc = (x < limA) ? s0 : ((x >= limB) ? s1 : s2);\n"
"                    c += sc;\n"
"                    if (c >= c_lim) break;\n"
"                    x = c & wm1;\n"
"                    push_bkt(sq, c >> 14, hi_k, (u32)c & 0x3FFFU, n_reg, cap_bkt, bkt, bkt_cnt, bkt_ovf);\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__device__ __forceinline__ float est_max_log2_homog(const SideConst *sd, i64 a0, i64 a1, i64 b0, i64 b1) {\n"
"    i64 as[3] = {a0, (a0 + a1) >> 1, a1};\n"
"    i64 bs[3] = {b0, (b0 + b1) >> 1, b1};\n"
"    float mx = 1.0f;\n"
"    i32 deg = sd->deg;\n"
"    for (int i = 0; i < 3; ++i) {\n"
"        float ad = (float)as[i], bd = (float)bs[i];\n"
"        float aad = fabsf(ad), abd = fabsf(bd);\n"
"        float sc = (aad > abd) ? aad : abd;\n"
"        if (sc < 1.0f) continue;\n"
"        float inv_sc = __frcp_rn(sc);\n"
"        float u = ad * inv_sc, w = bd * inv_sc;\n"
"        float wp = 1.0f, val = sd->fc[deg];\n"
"        for (int k = deg - 1; k >= 0; --k) {\n"
"            wp *= w;\n"
"            val = fmaf(val, u, sd->fc[k] * wp);\n"
"        }\n"
"        float av = fabsf(val);\n"
"        if (av > 1e-30f) {\n"
"            float l2 = sd->fc_shift + (float)deg * __log2f(sc) + __log2f(av);\n"
"            if (l2 > mx) mx = l2;\n"
"        }\n"
"    }\n"
"    return mx;\n"
"}\n"
"\n"
"__device__ __noinline__ void accumulate_side_region(\n"
"    u32 tid, i32 sq, i32 reg, i32 j0, i32 rows, i32 reg_cells, u32 n_segs,\n"
"    i32 W, i32 I_q, i32 logW, i32 n_reg, i32 cap_bkt_s0, i32 cap_bkt_s1,\n"
"    SQDesc sq_d, const SideConst *sd, float q_sub,\n"
"    const u32 * __restrict__ sp_p, const u64 * __restrict__ sp_mu, const u8 * __restrict__ sp_lp,\n"
"    const i32 * __restrict__ t1_rho, const i32 * __restrict__ t1_off,\n"
"    const i32 * __restrict__ t1_alw, const i32 * __restrict__ t1_divj,\n"
"    const i32 * __restrict__ t2_alw, const i32 * __restrict__ t2_divj,\n"
"    const u32 * __restrict__ meta_cnt, u32 mbase,\n"
"    const u32 * __restrict__ bkt, const u32 * __restrict__ bkt_cnt,\n"
"    const u32 * __restrict__ bkt_s1, const u32 * __restrict__ bkt_s1_cnt,\n"
"    u32 *s_side, u8 *s_row_base, u8 *s_th\n"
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
"        s_row_base[tid] = (u8)(sum > 128U ? 128U : sum);\n"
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
"        float ml = est_max_log2_homog(sd, aL, aR, bL, bR) - q_sub;\n"
"        i32 th = __float2int_rn(ml - (float)sd->fudge);\n"
"        if (th < 1) th = 1; if (th > 120) th = 120;\n"
"        s_th[tid] = (u8)th;\n"
"    }\n"
"    __syncthreads();\n"
"    u32 q_cells = (u32)reg_cells >> 2;\n"
"    i32 sh_w_m2 = logW - 2;\n"
"    for (u32 wi = tid; wi < q_cells; wi += 256U) {\n"
"        i32 jr = (i32)(wi >> sh_w_m2);\n"
"        s_side[wi] = (u32)s_row_base[jr] * 0x01010101U;\n"
"    }\n"
"    __syncthreads();\n"
"    i32 sp_i = sd->split_idx;\n"
"    i32 sp_sm = sd->sp_small;\n"
"    if (sp_sm > sp_i) sp_sm = sp_i;\n"
"    i32 sp_w = sd->sp_w;\n"
"    if (sp_w < sp_sm) sp_w = sp_sm;\n"
"    if (sp_w > sp_i) sp_w = sp_i;\n"
"    u32 warp_id = tid >> 5;\n"
"    u32 lane = tid & 31U;\n"
"    for (i32 k = (i32)warp_id; k < sp_sm; k += 8) {\n"
"        i32 tidx = sq * sp_i + k;\n"
"        i32 rh = t1_rho[tidx];\n"
"        if (rh < 0) continue;\n"
"        u32 p = sp_p[k];\n"
"        u32 lpv = (u32)sp_lp[k];\n"
"        u64 v = (u64)(u32)t1_off[tidx] + (u64)(u32)(j0 - 1) * (u64)(u32)rh;\n"
"        u32 off = barrett_mod_u64(v, p, sp_mu[k]);\n"
"        u32 p32 = p << 5;\n"
"        u32 lp_off = lane * p;\n"
"        for (i32 jr = 0; jr < rows; ++jr) {\n"
"            u32 rbase = (u32)jr << logW;\n"
"            u32 x0 = off + lp_off;\n"
"            for (u32 x = x0; x < (u32)W; x += p32) {\n"
"                u32 pp = rbase + x;\n"
"                atomicAdd(&s_side[pp >> 2], lpv << ((pp & 3U) << 3));\n"
"            }\n"
"            off += (u32)rh;\n"
"            if (off >= p) off -= p;\n"
"        }\n"
"    }\n"
"    for (i32 k = sp_sm + (i32)tid; k < sp_w; k += 256) {\n"
"        i32 tidx = sq * sp_i + k;\n"
"        i32 rh = t1_rho[tidx];\n"
"        if (rh < 0) continue;\n"
"        u32 p = sp_p[k];\n"
"        u32 lpv = (u32)sp_lp[k];\n"
"        u64 v = (u64)(u32)t1_off[tidx] + (u64)(u32)(j0 - 1) * (u64)(u32)rh;\n"
"        u32 off = barrett_mod_u64(v, p, sp_mu[k]);\n"
"        for (i32 jr = 0; jr < rows; ++jr) {\n"
"            u32 rbase = (u32)jr << logW;\n"
"            for (u32 x = off; x < (u32)W; x += p) {\n"
"                u32 pp = rbase + x;\n"
"                atomicAdd(&s_side[pp >> 2], lpv << ((pp & 3U) << 3));\n"
"            }\n"
"            off += (u32)rh;\n"
"            if (off >= p) off -= p;\n"
"        }\n"
"    }\n"
"    for (i32 k = sp_w + (i32)tid; k < sp_i; k += 256) {\n"
"        i32 tidx = sq * sp_i + k;\n"
"        i32 rh = t1_rho[tidx];\n"
"        if (rh < 0) continue;\n"
"        u32 p = sp_p[k];\n"
"        u32 lpv = (u32)sp_lp[k];\n"
"        u64 v = (u64)(u32)t1_off[tidx] + (u64)(u32)(j0 - 1) * (u64)(u32)rh;\n"
"        u32 off = barrett_mod_u64(v, p, sp_mu[k]);\n"
"        for (i32 jr = 0; jr < rows; ++jr) {\n"
"            if (off < (u32)W) {\n"
"                u32 pp = ((u32)jr << logW) + off;\n"
"                atomicAdd(&s_side[pp >> 2], lpv << ((pp & 3U) << 3));\n"
"            }\n"
"            off += (u32)rh;\n"
"            if (off >= p) off -= p;\n"
"        }\n"
"    }\n"
"    u32 sq_reg = (u32)(sq * n_reg + reg);\n"
"    u32 bcnt = bkt_cnt[sq_reg];\n"
"    if (bcnt > (u32)cap_bkt_s0) bcnt = (u32)cap_bkt_s0;\n"
"    const u32 *bp = bkt + (u64)sq_reg * (u64)cap_bkt_s0;\n"
"    i32 lp_base = sd->lp_base;\n"
"    i32 lp_use_lut = sd->lp_use_lut;\n"
"    i32 c0 = sd->lp_cut[0], c1 = sd->lp_cut[1], c2 = sd->lp_cut[2], c3 = sd->lp_cut[3];\n"
"    i32 c4 = sd->lp_cut[4], c5 = sd->lp_cut[5], c6 = sd->lp_cut[6], c7 = sd->lp_cut[7];\n"
"    for (u32 bi = tid; bi < bcnt; bi += 256U) {\n"
"        u32 e = bp[bi];\n"
"        u32 pp = e & 0x3FFFU;\n"
"        if (pp < (u32)reg_cells) {\n"
"            u32 k = e >> 14;\n"
"            u32 lp;\n"
"            if (lp_use_lut) {\n"
"                i32 ki = (i32)k;\n"
"                lp = (u32)(lp_base + (ki >= c0) + (ki >= c1) + (ki >= c2) + (ki >= c3)\n"
"                                   + (ki >= c4) + (ki >= c5) + (ki >= c6) + (ki >= c7));\n"
"            } else {\n"
"                lp = (u32)sp_lp[k];\n"
"            }\n"
"            atomicAdd(&s_side[pp >> 2], lp << ((pp & 3U) << 3));\n"
"        }\n"
"    }\n"
"    if (cap_bkt_s1 > 0) {\n"
"        u32 bcnt_s1 = bkt_s1_cnt[sq_reg];\n"
"        if (bcnt_s1 > (u32)cap_bkt_s1) bcnt_s1 = (u32)cap_bkt_s1;\n"
"        const u32 *bp_s1 = bkt_s1 + (u64)sq_reg * (u64)cap_bkt_s1;\n"
"        for (u32 bi = tid; bi < bcnt_s1; bi += 256U) {\n"
"            u32 e = bp_s1[bi];\n"
"            u32 pp = e & 0x3FFFU;\n"
"            if (pp < (u32)reg_cells) {\n"
"                u32 k = (e >> 14) + 262144U;\n"
"                u32 lp;\n"
"                if (lp_use_lut) {\n"
"                    i32 ki = (i32)k;\n"
"                    lp = (u32)(lp_base + (ki >= c0) + (ki >= c1) + (ki >= c2) + (ki >= c3)\n"
"                                       + (ki >= c4) + (ki >= c5) + (ki >= c6) + (ki >= c7));\n"
"                } else {\n"
"                    lp = (u32)sp_lp[k];\n"
"                }\n"
"                atomicAdd(&s_side[pp >> 2], lp << ((pp & 3U) << 3));\n"
"            }\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_sieve_region(\n"
"    const SQDesc * __restrict__ sqs,\n"
"    SideConst s0, SideConst s1,\n"
"    i32 W, i32 I_q, i32 J_q, i32 logW, i32 rows_gpu, i32 n_reg,\n"
"    i32 cap_bkt0_s0, i32 cap_bkt0_s1, i32 cap_bkt1_s0, i32 cap_bkt1_s1,\n"
"    const u32 * __restrict__ p0, const u64 * __restrict__ mu0, const u8 * __restrict__ lp0,\n"
"    const u32 * __restrict__ p1, const u64 * __restrict__ mu1, const u8 * __restrict__ lp1,\n"
"    const i32 * __restrict__ t1_rho0, const i32 * __restrict__ t1_off0,\n"
"    const i32 * __restrict__ t1_rho1, const i32 * __restrict__ t1_off1,\n"
"    const i32 * __restrict__ t1_alw0, const i32 * __restrict__ t1_divj0,\n"
"    const i32 * __restrict__ t2_alw0, const i32 * __restrict__ t2_divj0,\n"
"    const i32 * __restrict__ t1_alw1, const i32 * __restrict__ t1_divj1,\n"
"    const i32 * __restrict__ t2_alw1, const i32 * __restrict__ t2_divj1,\n"
"    const u32 * __restrict__ meta_cnt, const u8 * __restrict__ meta_ovf,\n"
"    const u32 * __restrict__ bkt0, const u32 * __restrict__ bkt0_cnt, const u8 * __restrict__ bkt0_ovf,\n"
"    const u32 * __restrict__ bkt0_s1, const u32 * __restrict__ bkt0_s1_cnt, const u8 * __restrict__ bkt0_s1_ovf,\n"
"    const u32 * __restrict__ bkt1, const u32 * __restrict__ bkt1_cnt, const u8 * __restrict__ bkt1_ovf,\n"
"    const u32 * __restrict__ bkt1_s1, const u32 * __restrict__ bkt1_s1_cnt, const u8 * __restrict__ bkt1_s1_ovf,\n"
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
"    __shared__ u32 s_side[4096];\n"
"    __shared__ u32 s_mask[512];\n"
"    __shared__ u16 s_surv_pos[256];\n"
"    __shared__ u32 s_c01[256];\n"
"    __shared__ u8  s_row_base[64];\n"
"    __shared__ u8  s_th[64];\n"
"    __shared__ u32 s_any;\n"
"    __shared__ u32 s_surv_cnt;\n"
"    __shared__ u32 s_gbase;\n"
"\n"
"    if (tid == 0U) s_any = 0U;\n"
"    accumulate_side_region(\n"
"        tid, sq, reg, j0, rows, reg_cells, n_segs, W, I_q, logW, n_reg, cap_bkt1_s0, cap_bkt1_s1,\n"
"        sq_d, &s1, (float)sq_d.log2_q, p1, mu1, lp1, t1_rho1, t1_off1,\n"
"        t1_alw1, t1_divj1, t2_alw1, t2_divj1, meta_cnt, mbase + 4U,\n"
"        bkt1, bkt1_cnt, bkt1_s1, bkt1_s1_cnt, s_side, s_row_base, s_th\n"
"    );\n"
"    for (u32 idx = tid; idx < n_words; idx += 256U) {\n"
"        u32 th = (u32)s_th[idx >> 3];\n"
"        u32 m = 0U;\n"
"        u32 sbase = idx << 3;\n"
"        for (u32 w = 0U; w < 8U; ++w) {\n"
"            u32 pk = s_side[sbase + w];\n"
"            if ((pk & 0xFFU) >= th)          m |= (1U << (4U * w));\n"
"            if (((pk >> 8) & 0xFFU) >= th)   m |= (1U << (4U * w + 1U));\n"
"            if (((pk >> 16) & 0xFFU) >= th)  m |= (1U << (4U * w + 2U));\n"
"            if ((pk >> 24) >= th)            m |= (1U << (4U * w + 3U));\n"
"        }\n"
"        s_mask[idx] = m;\n"
"        if (m != 0U) s_any = 1U;\n"
"    }\n"
"    __syncthreads();\n"
"    if (s_any == 0U) return;\n"
"\n"
"    if (tid == 0U) s_surv_cnt = 0U;\n"
"    accumulate_side_region(\n"
"        tid, sq, reg, j0, rows, reg_cells, n_segs, W, I_q, logW, n_reg, cap_bkt0_s0, cap_bkt0_s1,\n"
"        sq_d, &s0, 0.0f, p0, mu0, lp0, t1_rho0, t1_off0,\n"
"        t1_alw0, t1_divj0, t2_alw0, t2_divj0, meta_cnt, mbase,\n"
"        bkt0, bkt0_cnt, bkt0_s1, bkt0_s1_cnt, s_side, s_row_base, s_th\n"
"    );\n"
"    u32 wm1_u = (u32)(W - 1);\n"
"    for (u32 idx = tid; idx < n_words; idx += 256U) {\n"
"        u32 m1 = s_mask[idx];\n"
"        if (m1 == 0U) continue;\n"
"        u32 th = (u32)s_th[idx >> 3];\n"
"        u32 jm = 0U, mm = m1;\n"
"        while (mm != 0U) {\n"
"            u32 b = (u32)__ffs((int)mm) - 1U;\n"
"            mm &= mm - 1U;\n"
"            u32 pp = (idx << 5) + b;\n"
"            u32 pk = s_side[pp >> 2];\n"
"            u32 v = (pk >> ((pp & 3U) << 3)) & 0xFFU;\n"
"            if (v >= th) {\n"
"                u32 jr_u = pp >> logW;\n"
"                u32 x_u = pp & wm1_u;\n"
"                u32 i_abs = (x_u >= (u32)I_q) ? (x_u - (u32)I_q) : ((u32)I_q - x_u);\n"
"                u32 j_val = (u32)(j0 + (i32)jr_u);\n"
"                if ((i_abs == 0U && j_val != 1U) || (((i_abs | j_val) & 1U) == 0U)) continue;\n"
"                if (gpu_gcd32(i_abs, j_val) == 1U) jm |= (1U << b);\n"
"            }\n"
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
"    if (gbase >= MAX_RAW_SURV) return;\n"
"    u32 avail = MAX_RAW_SURV - gbase;\n"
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
"    u8 *s_pos_to_surv = (u8 *)s_side;\n"
"    u32 sq_reg = (u32)(sq * n_reg + reg);\n"
"    u8 base_ovf0 = (u8)(bkt0_ovf[sq_reg] | (cap_bkt0_s1 > 0 ? bkt0_s1_ovf[sq_reg] : 0U) | meta_ovf[mbase + 2U] | meta_ovf[mbase + 3U]);\n"
"    u8 base_ovf1 = (u8)(bkt1_ovf[sq_reg] | (cap_bkt1_s1 > 0 ? bkt1_s1_ovf[sq_reg] : 0U) | meta_ovf[mbase + 6U] | meta_ovf[mbase + 7U]);\n"
"    GPUSurv *out = d_surv + gbase;\n"
"    for (u32 si = tid; si < n_surv; si += 256U) {\n"
"        u16 pp = s_surv_pos[si];\n"
"        s_pos_to_surv[pp] = (u8)si;\n"
"        s_c01[si] = 0U;\n"
"        out[si].sq_local = sq;\n"
"        out[si].reg = reg;\n"
"        out[si].pos = pp;\n"
"        out[si].ovf0 = base_ovf0;\n"
"        out[si].ovf1 = base_ovf1;\n"
"    }\n"
"    __syncthreads();\n"
"\n"
"    u32 b0cnt = bkt0_cnt[sq_reg]; if (b0cnt > (u32)cap_bkt0_s0) b0cnt = (u32)cap_bkt0_s0;\n"
"    const u32 *bp0 = bkt0 + (u64)sq_reg * (u64)cap_bkt0_s0;\n"
"    for (u32 bi = tid; bi < b0cnt; bi += 256U) {\n"
"        u32 e = bp0[bi];\n"
"        u32 pp = e & 0x3FFFU;\n"
"        if (pp < (u32)reg_cells && ((s_mask[pp >> 5] >> (pp & 31U)) & 1U)) {\n"
"            u32 si = (u32)s_pos_to_surv[pp];\n"
"            u32 old = atomicAdd(&s_c01[si], 1U);\n"
"            u32 c0 = old & 0xFFFFU;\n"
"            if (c0 < (u32)CAP_HITS) out[si].hits0[c0] = (i32)(e >> 14);\n"
"        }\n"
"    }\n"
"    if (cap_bkt0_s1 > 0) {\n"
"        u32 b0cnt1 = bkt0_s1_cnt[sq_reg]; if (b0cnt1 > (u32)cap_bkt0_s1) b0cnt1 = (u32)cap_bkt0_s1;\n"
"        const u32 *bp0_s1 = bkt0_s1 + (u64)sq_reg * (u64)cap_bkt0_s1;\n"
"        for (u32 bi = tid; bi < b0cnt1; bi += 256U) {\n"
"            u32 e = bp0_s1[bi];\n"
"            u32 pp = e & 0x3FFFU;\n"
"            if (pp < (u32)reg_cells && ((s_mask[pp >> 5] >> (pp & 31U)) & 1U)) {\n"
"                u32 si = (u32)s_pos_to_surv[pp];\n"
"                u32 old = atomicAdd(&s_c01[si], 1U);\n"
"                u32 c0 = old & 0xFFFFU;\n"
"                if (c0 < (u32)CAP_HITS) out[si].hits0[c0] = (i32)((e >> 14) + 262144U);\n"
"            }\n"
"        }\n"
"    }\n"
"    u32 b1cnt = bkt1_cnt[sq_reg]; if (b1cnt > (u32)cap_bkt1_s0) b1cnt = (u32)cap_bkt1_s0;\n"
"    const u32 *bp1 = bkt1 + (u64)sq_reg * (u64)cap_bkt1_s0;\n"
"    for (u32 bi = tid; bi < b1cnt; bi += 256U) {\n"
"        u32 e = bp1[bi];\n"
"        u32 pp = e & 0x3FFFU;\n"
"        if (pp < (u32)reg_cells && ((s_mask[pp >> 5] >> (pp & 31U)) & 1U)) {\n"
"            u32 si = (u32)s_pos_to_surv[pp];\n"
"            u32 old = atomicAdd(&s_c01[si], 65536U);\n"
"            u32 c1 = old >> 16;\n"
"            if (c1 < (u32)CAP_HITS) out[si].hits1[c1] = (i32)(e >> 14);\n"
"        }\n"
"    }\n"
"    if (cap_bkt1_s1 > 0) {\n"
"        u32 b1cnt1 = bkt1_s1_cnt[sq_reg]; if (b1cnt1 > (u32)cap_bkt1_s1) b1cnt1 = (u32)cap_bkt1_s1;\n"
"        const u32 *bp1_s1 = bkt1_s1 + (u64)sq_reg * (u64)cap_bkt1_s1;\n"
"        for (u32 bi = tid; bi < b1cnt1; bi += 256U) {\n"
"            u32 e = bp1_s1[bi];\n"
"            u32 pp = e & 0x3FFFU;\n"
"            if (pp < (u32)reg_cells && ((s_mask[pp >> 5] >> (pp & 31U)) & 1U)) {\n"
"                u32 si = (u32)s_pos_to_surv[pp];\n"
"                u32 old = atomicAdd(&s_c01[si], 65536U);\n"
"                u32 c1 = old >> 16;\n"
"                if (c1 < (u32)CAP_HITS) out[si].hits1[c1] = (i32)((e >> 14) + 262144U);\n"
"            }\n"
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
"}\n"
"\n"
"__device__ __forceinline__ u64 gpu_mont_ninv64(u64 n) {\n"
"    u64 inv = n;\n"
"    for (int i = 0; i < 5; ++i) inv *= 2ULL - n * inv;\n"
"    return ~inv + 1ULL;\n"
"}\n"
"\n"
"__device__ __forceinline__ u64 gpu_mont_mul64(u64 a, u64 b, u64 n, u64 ninv) {\n"
"    u64 lo = a * b;\n"
"    u64 hi = __umul64hi(a, b);\n"
"    u64 m = lo * ninv;\n"
"    u64 mn_lo = m * n;\n"
"    u64 mn_hi = __umul64hi(m, n);\n"
"    u64 carry = (lo + mn_lo < lo) ? 1ULL : 0ULL;\n"
"    u64 res = hi + mn_hi + carry;\n"
"    return (res >= n) ? (res - n) : res;\n"
"}\n"
"\n"
"__device__ __forceinline__ int gpu_mr64(u64 n) {\n"
"    if (n < 2ULL) return 0;\n"
"    const u32 sp[12] = {2U, 3U, 5U, 7U, 11U, 13U, 17U, 19U, 23U, 29U, 31U, 37U};\n"
"    for (int i = 0; i < 12; ++i) {\n"
"        if (n == (u64)sp[i]) return 1;\n"
"        if ((n % (u64)sp[i]) == 0ULL) return 0;\n"
"    }\n"
"    if (n >= (1ULL << 62)) return 0;\n"
"    u64 d = n - 1ULL;\n"
"    int s = __ffsll((i64)d) - 1;\n"
"    d >>= s;\n"
"    u64 ninv = gpu_mont_ninv64(n);\n"
"    u64 R1 = (0ULL - n) % n;\n"
"    u64 nR = n - R1;\n"
"    u64 R2 = R1;\n"
"    for (int i = 0; i < 64; ++i) { R2 <<= 1; if (R2 >= n) R2 -= n; }\n"
"    const u64 b32[3] = {2ULL, 7ULL, 61ULL};\n"
"    const u64 b64[7] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};\n"
"    int nb = (n < 4759123141ULL) ? 3 : 7;\n"
"    for (int i = 0; i < nb; ++i) {\n"
"        u64 a = (n < 4759123141ULL) ? b32[i] : b64[i];\n"
"        u64 ar = a % n;\n"
"        if (ar == 0ULL) continue;\n"
"        u64 cur = gpu_mont_mul64(ar, R2, n, ninv);\n"
"        u64 x = R1;\n"
"        u64 e = d;\n"
"        while (e > 0ULL) {\n"
"            if (e & 1ULL) x = gpu_mont_mul64(x, cur, n, ninv);\n"
"            e >>= 1ULL;\n"
"            if (e > 0ULL) cur = gpu_mont_mul64(cur, cur, n, ninv);\n"
"        }\n"
"        if (x == R1 || x == nR) continue;\n"
"        int wit = 1;\n"
"        for (int r = 1; r < s; ++r) {\n"
"            x = gpu_mont_mul64(x, x, n, ninv);\n"
"            if (x == nR) { wit = 0; break; }\n"
"        }\n"
"        if (wit) return 0;\n"
"    }\n"
"    return 1;\n"
"}\n"
"\n"
"__device__ __forceinline__ u64 gpu_strip_u64_mu(u64 l, u32 p, u64 mu) {\n"
"    if (l == 0ULL) return 0ULL;\n"
"    if (p == 2U) return l >> ((u32)__ffsll((i64)l) - 1U);\n"
"    u64 p64 = (u64)p;\n"
"    for (;;) {\n"
"        u64 q = __umul64hi(l, mu);\n"
"        u64 r = l - q * p64;\n"
"        if (r >= p64) { q++; r -= p64; }\n"
"        if (r != 0ULL) break;\n"
"        l = q;\n"
"    }\n"
"    return l;\n"
"}\n"
"\n"
"__device__ __forceinline__ void gpu_strip_u128_p_mu(u64 *lo, u64 *hi, u32 p, u64 mu) {\n"
"    if (p == 2U) {\n"
"        while ((*hi | *lo) != 0ULL && ((*lo & 1ULL) == 0ULL)) {\n"
"            if (*lo == 0ULL) { *lo = *hi; *hi = 0ULL; }\n"
"            else {\n"
"                u32 tz = (u32)__ffsll((i64)(*lo)) - 1U;\n"
"                *lo = (*lo >> tz) | (*hi << (64U - tz));\n"
"                *hi >>= tz;\n"
"            }\n"
"        }\n"
"        return;\n"
"    }\n"
"    u64 p64 = (u64)p;\n"
"    while (*hi != 0ULL) {\n"
"        u64 l = *lo, h = *hi;\n"
"        u64 qh = __umul64hi(h, mu);\n"
"        u64 rh = h - qh * p64;\n"
"        if (rh >= p64) { qh++; rh -= p64; }\n"
"        u64 top = (rh << 32) | (l >> 32);\n"
"        u64 qm = __umul64hi(top, mu);\n"
"        u64 rm = top - qm * p64;\n"
"        if (rm >= p64) { qm++; rm -= p64; }\n"
"        u64 bot = (rm << 32) | (l & 0xFFFFFFFFULL);\n"
"        u64 ql = __umul64hi(bot, mu);\n"
"        u64 rem = bot - ql * p64;\n"
"        if (rem >= p64) { ql++; rem -= p64; }\n"
"        if (rem != 0ULL) return;\n"
"        *hi = qh;\n"
"        *lo = (qm << 32) | ql;\n"
"    }\n"
"    *lo = gpu_strip_u64_mu(*lo, p, mu);\n"
"}\n"
"\n"
"__device__ __forceinline__ void gpu_strip_u192_p_mu(u64 *lo, u64 *mid, u64 *hi, u32 p, u64 mu) {\n"
"    if (*hi == 0ULL) {\n"
"        gpu_strip_u128_p_mu(lo, mid, p, mu);\n"
"        return;\n"
"    }\n"
"    if (p == 2U) {\n"
"        while ((*hi | *mid | *lo) != 0ULL && ((*lo & 1ULL) == 0ULL)) {\n"
"            if (*lo == 0ULL) { *lo = *mid; *mid = *hi; *hi = 0ULL; }\n"
"            else {\n"
"                u32 tz = (u32)__ffsll((i64)(*lo)) - 1U;\n"
"                u32 rsh = 64U - tz;\n"
"                *lo = (*lo >> tz) | (*mid << rsh);\n"
"                *mid = (*mid >> tz) | (*hi << rsh);\n"
"                *hi >>= tz;\n"
"            }\n"
"        }\n"
"        return;\n"
"    }\n"
"    u64 p64 = (u64)p;\n"
"    while (*hi != 0ULL) {\n"
"        u64 w[3] = {*lo, *mid, *hi};\n"
"        u64 q_out[3] = {0ULL, 0ULL, 0ULL};\n"
"        u64 rem = 0ULL;\n"
"        for (int k = 2; k >= 0; --k) {\n"
"            u64 v = w[k];\n"
"            if (rem == 0ULL && v == 0ULL) { q_out[k] = 0ULL; continue; }\n"
"            u64 hi32 = (rem << 32) | (v >> 32);\n"
"            u64 qh = __umul64hi(hi32, mu);\n"
"            u64 rh = hi32 - qh * p64;\n"
"            if (rh >= p64) { qh++; rh -= p64; }\n"
"            u64 lo32 = (rh << 32) | (v & 0xFFFFFFFFULL);\n"
"            u64 ql = __umul64hi(lo32, mu);\n"
"            u64 rl = lo32 - ql * p64;\n"
"            if (rl >= p64) { ql++; rl -= p64; }\n"
"            rem = rl;\n"
"            q_out[k] = (qh << 32) | ql;\n"
"        }\n"
"        if (rem != 0ULL) return;\n"
"        *lo = q_out[0]; *mid = q_out[1]; *hi = q_out[2];\n"
"    }\n"
"    gpu_strip_u128_p_mu(lo, mid, p, mu);\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_filter_side0(\n"
"    const GPUSurv * __restrict__ d_raw, const u32 * __restrict__ d_raw_cnt,\n"
"    const SQDesc * __restrict__ sqs, SideConst s0,\n"
"    i32 W, i32 I_q, i32 J_q, i32 logW, i32 rows_gpu,\n"
"    const u32 * __restrict__ p0, const u64 * __restrict__ mu0, const u32 * __restrict__ inv0, const u32 * __restrict__ maxq0,\n"
"    const i32 * __restrict__ t1_rho0, const i32 * __restrict__ t1_off0,\n"
"    const i32 * __restrict__ t2_alw0, const i32 * __restrict__ t2_divj0,\n"
"    const u32 * __restrict__ meta_cnt,\n"
"    GPUSurv *d_filt, u32 *d_filt_cnt\n"
") {\n"
"    u32 n_raw = *d_raw_cnt;\n"
"    if (n_raw > MAX_RAW_SURV) n_raw = MAX_RAW_SURV;\n"
"    if (n_raw == 0U) return;\n"
"    u32 lane = (u32)threadIdx.x & 31U;\n"
"    u32 sub_lane = lane & 3U;\n"
"    u32 sub_base = lane & ~3U;\n"
"    u32 grp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;\n"
"    u32 n_grps = (gridDim.x * blockDim.x) >> 2;\n"
"    i32 sp_i = s0.split_idx;\n"
"    u32 n_iters = (n_raw + n_grps - 1U) / n_grps;\n"
"    for (u32 it = 0U; it < n_iters; ++it) {\n"
"        u32 si = grp_g + it * n_grps;\n"
"        int active = (si < n_raw) ? 1 : 0;\n"
"        const GPUSurv *svp = active ? &d_raw[si] : 0;\n"
"        i32 sq = 0;\n"
"        u32 x = 0U, j_m1 = 0U, uj = 0U;\n"
"        u64 lo = 0ULL, mid = 0ULL, hi = 0ULL;\n"
"        u32 emit_dst = 0xFFFFFFFFU;\n"
"        int run_t1 = 0;\n"
"        if (active && sub_lane == 0U) {\n"
"            sq = svp->sq_local;\n"
"            SQDesc d = sqs[sq];\n"
"            u16 pos16 = svp->pos;\n"
"            u32 jr_r = (u32)(pos16 >> logW);\n"
"            x = (u32)(pos16 & (u16)(W - 1));\n"
"            i64 j = (i64)(svp->reg * rows_gpu + 1 + (i32)jr_r);\n"
"            if (j >= 1 && j <= (i64)J_q) {\n"
"                i64 iv = (i64)x - (i64)I_q;\n"
"                i64 a = d.u0 * iv + d.u1 * j;\n"
"                i64 b = d.v0 * iv + d.v1 * j;\n"
"                if (b < 0) { a = -a; b = -b; }\n"
"                if (a != 0 && b != 0) {\n"
"                    u64 aa = (u64)(a > 0 ? a : -a);\n"
"                    u64 bb = (u64)b;\n"
"                    if (((aa | bb) & 1ULL) != 0ULL && gpu_gcd64(aa, bb) == 1ULL) {\n"
"                        if (svp->ovf0 != 0U || !s0.all_fb_in_bkt || !s0.can_eval_128_gpu || ((aa | bb) >> 60) != 0ULL) {\n"
"                            emit_dst = atomicAdd(d_filt_cnt, 1U);\n"
"                        } else {\n"
"                            u64 p00_lo = s0.c1_lo * aa, p00_hi = __umul64hi(s0.c1_lo, aa);\n"
"                            u64 p10_lo = s0.c1_hi * aa, p10_hi = __umul64hi(s0.c1_hi, aa);\n"
"                            u64 m1_lo = p00_lo;\n"
"                            u64 m1_mid = p00_hi + p10_lo;\n"
"                            u64 m1_hi = p10_hi + ((m1_mid < p00_hi) ? 1ULL : 0ULL);\n"
"                            int neg1 = s0.c1_neg ^ (a < 0);\n"
"                            u64 q00_lo = s0.c0_lo * bb, q00_hi = __umul64hi(s0.c0_lo, bb);\n"
"                            u64 q10_lo = s0.c0_hi * bb, q10_hi = __umul64hi(s0.c0_hi, bb);\n"
"                            u64 m2_lo = q00_lo;\n"
"                            u64 m2_mid = q00_hi + q10_lo;\n"
"                            u64 m2_hi = q10_hi + ((m2_mid < q00_hi) ? 1ULL : 0ULL);\n"
"                            int neg2 = s0.c0_neg;\n"
"                            if (neg1 == neg2) {\n"
"                                lo = m1_lo + m2_lo;\n"
"                                u64 c1 = (lo < m1_lo) ? 1ULL : 0ULL;\n"
"                                u64 sm = m1_mid + m2_mid;\n"
"                                u64 c2a = (sm < m1_mid) ? 1ULL : 0ULL;\n"
"                                mid = sm + c1;\n"
"                                u64 c2b = (mid < sm) ? 1ULL : 0ULL;\n"
"                                hi = m1_hi + m2_hi + c2a + c2b;\n"
"                            } else if (m1_hi > m2_hi || (m1_hi == m2_hi && (m1_mid > m2_mid || (m1_mid == m2_mid && m1_lo >= m2_lo)))) {\n"
"                                lo = m1_lo - m2_lo;\n"
"                                u64 bw1 = (m1_lo < m2_lo) ? 1ULL : 0ULL;\n"
"                                u64 dm = m1_mid - m2_mid;\n"
"                                u64 bw2a = (m1_mid < m2_mid) ? 1ULL : 0ULL;\n"
"                                mid = dm - bw1;\n"
"                                u64 bw2b = (dm < bw1) ? 1ULL : 0ULL;\n"
"                                hi = m1_hi - m2_hi - bw2a - bw2b;\n"
"                            } else {\n"
"                                lo = m2_lo - m1_lo;\n"
"                                u64 bw1 = (m2_lo < m1_lo) ? 1ULL : 0ULL;\n"
"                                u64 dm = m2_mid - m1_mid;\n"
"                                u64 bw2a = (m2_mid < m1_mid) ? 1ULL : 0ULL;\n"
"                                mid = dm - bw1;\n"
"                                u64 bw2b = (dm < bw1) ? 1ULL : 0ULL;\n"
"                                hi = m2_hi - m1_hi - bw2a - bw2b;\n"
"                            }\n"
"                            if ((hi | mid | lo) != 0ULL) {\n"
"                                u32 mbase = (u32)sq * 8U;\n"
"                                u32 n_t2a = meta_cnt[mbase + 2U]; if (n_t2a > (u32)MAX_ALW) n_t2a = (u32)MAX_ALW;\n"
"                                u32 n_t2d = meta_cnt[mbase + 3U]; if (n_t2d > (u32)MAX_DIVJ) n_t2d = (u32)MAX_DIVJ;\n"
"                                for (u32 h = 0U; h < n_t2a && !((hi | mid) == 0ULL && lo == 1ULL); ++h) {\n"
"                                    i32 idx = t2_alw0[(u64)sq * MAX_ALW + h];\n"
"                                    gpu_strip_u192_p_mu(&lo, &mid, &hi, p0[idx], mu0[idx]);\n"
"                                }\n"
"                                for (u32 h = 0U; h < n_t2d && !((hi | mid) == 0ULL && lo == 1ULL); ++h) {\n"
"                                    i32 idx = t2_divj0[(u64)sq * MAX_DIVJ + h];\n"
"                                    u32 p = p0[idx];\n"
"                                    if ((u32)((u32)j * inv0[idx]) <= maxq0[idx]) gpu_strip_u192_p_mu(&lo, &mid, &hi, p, mu0[idx]);\n"
"                                }\n"
"                                u8 c0 = svp->cnt0;\n"
"                                for (u8 h = 0U; h < c0 && !((hi | mid) == 0ULL && lo == 1ULL); ++h) {\n"
"                                    i32 idx = svp->hits0[h];\n"
"                                    gpu_strip_u192_p_mu(&lo, &mid, &hi, p0[idx], mu0[idx]);\n"
"                                }\n"
"                                for (i32 i = 0; i < s0.n_small && !((hi | mid) == 0ULL && lo == 1ULL); ++i) {\n"
"                                    u32 p = s0.small_p[i], r = s0.small_r[i];\n"
"                                    u64 smu = s0.small_mu[i];\n"
"                                    u32 bm = barrett_mod_u64(bb, p, smu);\n"
"                                    if (r == p) { if (bm != 0U) continue; }\n"
"                                    else {\n"
"                                        u32 am = barrett_mod_s64(a, p, smu);\n"
"                                        if (am != barrett_mod_u64((u64)r * (u64)bm, p, smu)) continue;\n"
"                                    }\n"
"                                    gpu_strip_u192_p_mu(&lo, &mid, &hi, p, smu);\n"
"                                }\n"
"                                j_m1 = (u32)(j - 1LL);\n"
"                                uj = (u32)j;\n"
"                                run_t1 = 1;\n"
"                            }\n"
"                        }\n"
"                    }\n"
"                }\n"
"            }\n"
"        }\n"
"        run_t1 = __shfl_sync(0xFFFFFFFFU, run_t1, (int)sub_base);\n"
"        sq = __shfl_sync(0xFFFFFFFFU, sq, (int)sub_base);\n"
"        x = __shfl_sync(0xFFFFFFFFU, x, (int)sub_base);\n"
"        j_m1 = __shfl_sync(0xFFFFFFFFU, j_m1, (int)sub_base);\n"
"        uj = __shfl_sync(0xFFFFFFFFU, uj, (int)sub_base);\n"
"        const i32 *rho_sq = t1_rho0 + (u64)sq * (u64)sp_i;\n"
"        const i32 *off_sq = t1_off0 + (u64)sq * (u64)sp_i;\n"
"        int sub_run = run_t1;\n"
"        for (i32 kb = 0; kb < sp_i; kb += 4) {\n"
"            if (sub_run && sub_lane == 0U && (hi | mid) == 0ULL) {\n"
"                if (lo == 1ULL) sub_run = 0;\n"
"                else {\n"
"                    u64 pk = (u64)p0[kb];\n"
"                    if (lo > s0.B_bound && lo < pk * pk) sub_run = 0;\n"
"                }\n"
"            }\n"
"            sub_run = __shfl_sync(0xFFFFFFFFU, sub_run, (int)sub_base);\n"
"            if (__all_sync(0xFFFFFFFFU, sub_run == 0)) break;\n"
"            i32 k = kb + (i32)sub_lane;\n"
"            int hit = 0;\n"
"            if (sub_run && k < sp_i) {\n"
"                i32 rh = rho_sq[k];\n"
"                if (rh >= 0) {\n"
"                    u32 p = p0[k];\n"
"                    u32 u = x + (u32)J_q * p - (u32)off_sq[k] - j_m1 * (u32)rh;\n"
"                    hit = ((u32)(u * inv0[k]) <= maxq0[k]);\n"
"                } else if (rh == -3) {\n"
"                    hit = ((u32)(uj * inv0[k]) <= maxq0[k]);\n"
"                } else if (rh == -2) {\n"
"                    hit = 1;\n"
"                }\n"
"            }\n"
"            u32 wmask = __ballot_sync(0xFFFFFFFFU, hit);\n"
"            if (sub_run && sub_lane == 0U) {\n"
"                u32 sm = (wmask >> sub_base) & 0xFU;\n"
"                while (sm != 0U && !((hi | mid) == 0ULL && lo == 1ULL)) {\n"
"                    u32 b = (u32)__ffs((int)sm) - 1U;\n"
"                    sm &= sm - 1U;\n"
"                    i32 kh = kb + (i32)b;\n"
"                    if ((hi | mid) == 0ULL) lo = gpu_strip_u64_mu(lo, p0[kh], mu0[kh]);\n"
"                    else if (hi == 0ULL) gpu_strip_u128_p_mu(&lo, &mid, p0[kh], mu0[kh]);\n"
"                    else gpu_strip_u192_p_mu(&lo, &mid, &hi, p0[kh], mu0[kh]);\n"
"                }\n"
"            }\n"
"        }\n"
"        if (run_t1 && sub_lane == 0U) {\n"
"            int emit = 0;\n"
"            if ((hi | mid) == 0ULL && lo <= s0.lp2_bound) {\n"
"                if (lo <= s0.lp1_bound) {\n"
"                    emit = 1;\n"
"                } else if (s0.use_2lp) {\n"
"                    u64 b2 = s0.B_bound * s0.B_bound;\n"
"                    if (lo >= b2 && !gpu_mr64(lo)) emit = 1;\n"
"                }\n"
"            }\n"
"            if (emit) emit_dst = atomicAdd(d_filt_cnt, 1U);\n"
"        }\n"
"        emit_dst = __shfl_sync(0xFFFFFFFFU, emit_dst, (int)sub_base);\n"
"        if (emit_dst < MAX_HOST_SURV) {\n"
"            const u32 *src_w = (const u32 *)svp;\n"
"            u32 *dst_w = (u32 *)&d_filt[emit_dst];\n"
"            for (u32 wi = sub_lane; wi < (u32)(sizeof(GPUSurv) / 4U); wi += 4U) dst_w[wi] = src_w[wi];\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"struct u384 { u64 w[6]; };\n"
"\n"
"__device__ __forceinline__ int u384_is_zero(u384 v) {\n"
"    return (v.w[0] | v.w[1] | v.w[2] | v.w[3] | v.w[4] | v.w[5]) == 0ULL;\n"
"}\n"
"\n"
"__device__ __forceinline__ int u384_is_one(u384 v) {\n"
"    return v.w[5] == 0ULL && v.w[4] == 0ULL && v.w[3] == 0ULL && v.w[2] == 0ULL && v.w[1] == 0ULL && v.w[0] == 1ULL;\n"
"}\n"
"\n"
"__device__ __forceinline__ u384 u384_mul_u64(u384 x, u64 m) {\n"
"    u384 r;\n"
"    u64 carry = 0ULL;\n"
"    for (int k = 0; k < 6; ++k) {\n"
"        u64 l = x.w[k] * m;\n"
"        u64 h = __umul64hi(x.w[k], m);\n"
"        u64 s = l + carry;\n"
"        u64 c1 = (s < l) ? 1ULL : 0ULL;\n"
"        r.w[k] = s;\n"
"        carry = h + c1;\n"
"    }\n"
"    return r;\n"
"}\n"
"\n"
"__device__ __forceinline__ void u384_add_signed(u384 *acc, int *acc_neg, u384 term, int term_neg) {\n"
"    if (u384_is_zero(term)) return;\n"
"    if (u384_is_zero(*acc)) { *acc = term; *acc_neg = term_neg; return; }\n"
"    if (*acc_neg == term_neg) {\n"
"        u64 c = 0ULL;\n"
"        for (int k = 0; k < 6; ++k) {\n"
"            u64 s1 = acc->w[k] + term.w[k];\n"
"            u64 c1 = (s1 < acc->w[k]) ? 1ULL : 0ULL;\n"
"            u64 s2 = s1 + c;\n"
"            u64 c2 = (s2 < s1) ? 1ULL : 0ULL;\n"
"            acc->w[k] = s2;\n"
"            c = c1 + c2;\n"
"        }\n"
"        return;\n"
"    }\n"
"    int cmp = 0;\n"
"    for (int k = 5; k >= 0; --k) {\n"
"        if (acc->w[k] != term.w[k]) { cmp = (acc->w[k] > term.w[k]) ? 1 : -1; break; }\n"
"    }\n"
"    if (cmp == 0) {\n"
"        acc->w[0] = acc->w[1] = acc->w[2] = acc->w[3] = acc->w[4] = acc->w[5] = 0ULL;\n"
"        *acc_neg = 0;\n"
"        return;\n"
"    }\n"
"    u384 big = (cmp > 0) ? *acc : term;\n"
"    u384 sml = (cmp > 0) ? term : *acc;\n"
"    if (cmp < 0) *acc_neg = term_neg;\n"
"    u64 bw = 0ULL;\n"
"    for (int k = 0; k < 6; ++k) {\n"
"        u64 d1 = big.w[k] - sml.w[k];\n"
"        u64 b1 = (big.w[k] < sml.w[k]) ? 1ULL : 0ULL;\n"
"        u64 d2 = d1 - bw;\n"
"        u64 b2 = (d1 < bw) ? 1ULL : 0ULL;\n"
"        acc->w[k] = d2;\n"
"        bw = b1 + b2;\n"
"    }\n"
"}\n"
"\n"
"__device__ __forceinline__ u32 gpu_divmod_u384_u32_mu(u384 *v, u32 p, u64 mu) {\n"
"    u64 p64 = (u64)p;\n"
"    u64 rem = 0ULL;\n"
"    for (int k = 5; k >= 0; --k) {\n"
"        u64 w = v->w[k];\n"
"        if (rem == 0ULL && w == 0ULL) { v->w[k] = 0ULL; continue; }\n"
"        u64 hi32 = (rem << 32) | (w >> 32);\n"
"        u64 qh = __umul64hi(hi32, mu);\n"
"        u64 rh = hi32 - qh * p64;\n"
"        if (rh >= p64) { qh++; rh -= p64; }\n"
"        u64 lo32 = (rh << 32) | (w & 0xFFFFFFFFULL);\n"
"        u64 ql = __umul64hi(lo32, mu);\n"
"        u64 rl = lo32 - ql * p64;\n"
"        if (rl >= p64) { ql++; rl -= p64; }\n"
"        rem = rl;\n"
"        v->w[k] = (qh << 32) | ql;\n"
"    }\n"
"    return (u32)rem;\n"
"}\n"
"\n"
"__device__ __forceinline__ void gpu_strip_u384_p_mu(u384 *v, u32 p, u64 mu) {\n"
"    if (p == 2U) {\n"
"        while (!u384_is_zero(*v) && ((v->w[0] & 1ULL) == 0ULL)) {\n"
"            if (v->w[0] == 0ULL) {\n"
"                v->w[0] = v->w[1]; v->w[1] = v->w[2]; v->w[2] = v->w[3];\n"
"                v->w[3] = v->w[4]; v->w[4] = v->w[5]; v->w[5] = 0ULL;\n"
"            } else {\n"
"                u32 tz = (u32)__ffsll((i64)(v->w[0])) - 1U;\n"
"                u32 rsh = 64U - tz;\n"
"                v->w[0] = (v->w[0] >> tz) | (v->w[1] << rsh);\n"
"                v->w[1] = (v->w[1] >> tz) | (v->w[2] << rsh);\n"
"                v->w[2] = (v->w[2] >> tz) | (v->w[3] << rsh);\n"
"                v->w[3] = (v->w[3] >> tz) | (v->w[4] << rsh);\n"
"                v->w[4] = (v->w[4] >> tz) | (v->w[5] << rsh);\n"
"                v->w[5] >>= tz;\n"
"            }\n"
"        }\n"
"        return;\n"
"    }\n"
"    while ((v->w[5] | v->w[4] | v->w[3] | v->w[2]) != 0ULL) {\n"
"        u384 t = *v;\n"
"        if (gpu_divmod_u384_u32_mu(&t, p, mu) != 0U) return;\n"
"        *v = t;\n"
"    }\n"
"    gpu_strip_u128_p_mu(&v->w[0], &v->w[1], p, mu);\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_filter_side1(\n"
"    const GPUSurv * __restrict__ d_in, const u32 * __restrict__ d_in_cnt,\n"
"    const SQDesc * __restrict__ sqs, SideConst s1,\n"
"    i32 W, i32 I_q, i32 J_q, i32 logW, i32 rows_gpu,\n"
"    const u32 * __restrict__ p1, const u64 * __restrict__ mu1, const u32 * __restrict__ inv1, const u32 * __restrict__ maxq1,\n"
"    const i32 * __restrict__ t1_rho1, const i32 * __restrict__ t1_off1,\n"
"    const i32 * __restrict__ t2_alw1, const i32 * __restrict__ t2_divj1,\n"
"    const u32 * __restrict__ meta_cnt,\n"
"    GPUSurv *d_out, u32 *d_out_cnt\n"
") {\n"
"    u32 n_in = *d_in_cnt;\n"
"    if (n_in > MAX_HOST_SURV) n_in = MAX_HOST_SURV;\n"
"    u32 lane = (u32)threadIdx.x & 31U;\n"
"    u32 warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    u32 n_warps = (gridDim.x * blockDim.x) >> 5;\n"
"    i32 sp_i = s1.split_idx;\n"
"    for (u32 si = warp_g; si < n_in; si += n_warps) {\n"
"        const GPUSurv *svp = &d_in[si];\n"
"        i32 sq = svp->sq_local;\n"
"        SQDesc d = sqs[sq];\n"
"        u16 pos16 = svp->pos;\n"
"        u32 jr_r = (u32)(pos16 >> logW);\n"
"        u32 x = (u32)(pos16 & (u16)(W - 1));\n"
"        i64 j = (i64)(svp->reg * rows_gpu + 1 + (i32)jr_r);\n"
"        if (j < 1 || j > (i64)J_q) continue;\n"
"        i64 iv = (i64)x - (i64)I_q;\n"
"        i64 a = d.u0 * iv + d.u1 * j;\n"
"        i64 b = d.v0 * iv + d.v1 * j;\n"
"        if (b < 0) { a = -a; b = -b; }\n"
"        if (a == 0 || b == 0) continue;\n"
"        u64 aa = (u64)(a > 0 ? a : -a);\n"
"        u64 bb = (u64)b;\n"
"        int a_bits = 64 - __clzll(aa);\n"
"        int b_bits = 64 - __clzll(bb);\n"
"\n"
"        int need_fallback = (svp->ovf1 != 0U || !s1.all_fb_in_bkt || !s1.can_eval_256_gpu || d.q >= (1ULL << 32)) ? 1 : 0;\n"
"        if (!need_fallback) {\n"
"            for (int k = 0; k <= s1.deg; ++k) {\n"
"                if ((s1.coeff_lo[k] | s1.coeff_mid[k] | s1.coeff_hi[k]) != 0ULL) {\n"
"                    int tb = s1.coeff_bits[k] + k * a_bits + (s1.deg - k) * b_bits;\n"
"                    if (tb > 378) { need_fallback = 1; break; }\n"
"                }\n"
"            }\n"
"        }\n"
"        u32 emit_dst = 0xFFFFFFFFU;\n"
"        if (need_fallback) {\n"
"            if (lane == 0U) emit_dst = atomicAdd(d_out_cnt, 1U);\n"
"        } else {\n"
"            u384 acc = {{0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL}};\n"
"            int dead = 0;\n"
"            if (lane == 0U) {\n"
"                int acc_neg = 0;\n"
"                for (int k = 0; k <= s1.deg; ++k) {\n"
"                    if ((s1.coeff_lo[k] | s1.coeff_mid[k] | s1.coeff_hi[k]) == 0ULL) continue;\n"
"                    u384 term = {{s1.coeff_lo[k], s1.coeff_mid[k], s1.coeff_hi[k], 0ULL, 0ULL, 0ULL}};\n"
"                    for (int e = 0; e < k; ++e) term = u384_mul_u64(term, aa);\n"
"                    for (int e = 0; e < s1.deg - k; ++e) term = u384_mul_u64(term, bb);\n"
"                    int t_neg = s1.coeff_neg[k] ^ ((a < 0 && (k & 1)) ? 1 : 0);\n"
"                    u384_add_signed(&acc, &acc_neg, term, t_neg);\n"
"                }\n"
"                if (u384_is_zero(acc)) {\n"
"                    dead = 1;\n"
"                } else if (d.q > 1ULL) {\n"
"                    u384 qt = acc;\n"
"                    if (gpu_divmod_u384_u32_mu(&qt, (u32)d.q, d.q_mu) != 0U) dead = 1;\n"
"                    else {\n"
"                        acc = qt;\n"
"                        gpu_strip_u384_p_mu(&acc, (u32)d.q, d.q_mu);\n"
"                    }\n"
"                }\n"
"                if (!dead) {\n"
"                    u32 mbase = (u32)sq * 8U;\n"
"                    u32 n_t2a = meta_cnt[mbase + 6U]; if (n_t2a > (u32)MAX_ALW) n_t2a = (u32)MAX_ALW;\n"
"                    u32 n_t2d = meta_cnt[mbase + 7U]; if (n_t2d > (u32)MAX_DIVJ) n_t2d = (u32)MAX_DIVJ;\n"
"                    for (u32 h = 0U; h < n_t2a && !u384_is_one(acc); ++h) {\n"
"                        i32 idx = t2_alw1[(u64)sq * MAX_ALW + h];\n"
"                        gpu_strip_u384_p_mu(&acc, p1[idx], mu1[idx]);\n"
"                    }\n"
"                    for (u32 h = 0U; h < n_t2d && !u384_is_one(acc); ++h) {\n"
"                        i32 idx = t2_divj1[(u64)sq * MAX_DIVJ + h];\n"
"                        u32 p = p1[idx];\n"
"                        if ((u32)((u32)j * inv1[idx]) <= maxq1[idx]) gpu_strip_u384_p_mu(&acc, p, mu1[idx]);\n"
"                    }\n"
"                    u8 c1 = svp->cnt1;\n"
"                    for (u8 h = 0U; h < c1 && !u384_is_one(acc); ++h) {\n"
"                        i32 idx = svp->hits1[h];\n"
"                        gpu_strip_u384_p_mu(&acc, p1[idx], mu1[idx]);\n"
"                    }\n"
"                    for (i32 i = 0; i < s1.n_small && !u384_is_one(acc); ++i) {\n"
"                        u32 p = s1.small_p[i], r = s1.small_r[i];\n"
"                        u64 smu = s1.small_mu[i];\n"
"                        u32 bm = barrett_mod_u64(bb, p, smu);\n"
"                        if (r == p) { if (bm != 0U) continue; }\n"
"                        else {\n"
"                            u32 am = barrett_mod_s64(a, p, smu);\n"
"                            if (am != barrett_mod_u64((u64)r * (u64)bm, p, smu)) continue;\n"
"                        }\n"
"                        gpu_strip_u384_p_mu(&acc, p, smu);\n"
"                    }\n"
"                }\n"
"            }\n"
"            if (__shfl_sync(0xFFFFFFFFU, dead, 0)) continue;\n"
"\n"
"            u32 j_m1 = (u32)(j - 1LL);\n"
"            u32 uj = (u32)j;\n"
"            const i32 *rho_sq = t1_rho1 + (u64)sq * (u64)sp_i;\n"
"            const i32 *off_sq = t1_off1 + (u64)sq * (u64)sp_i;\n"
"            for (i32 kb = 0; kb < sp_i; kb += 32) {\n"
"                int stop_t1 = 0;\n"
"                if (lane == 0U && (acc.w[5] | acc.w[4] | acc.w[3] | acc.w[2] | acc.w[1]) == 0ULL) {\n"
"                    u64 lo = acc.w[0];\n"
"                    if (lo == 1ULL) stop_t1 = 1;\n"
"                    else {\n"
"                        u64 pk = (u64)p1[kb];\n"
"                        if (lo > s1.B_bound && lo < pk * pk) stop_t1 = 1;\n"
"                    }\n"
"                }\n"
"                if (__shfl_sync(0xFFFFFFFFU, stop_t1, 0)) break;\n"
"                i32 k = kb + (i32)lane;\n"
"                int hit = 0;\n"
"                if (k < sp_i) {\n"
"                    i32 rh = rho_sq[k];\n"
"                    if (rh >= 0) {\n"
"                        u32 p = p1[k];\n"
"                        u32 u = x + (u32)J_q * p - (u32)off_sq[k] - j_m1 * (u32)rh;\n"
"                        hit = ((u32)(u * inv1[k]) <= maxq1[k]);\n"
"                    } else if (rh == -3) {\n"
"                        hit = ((u32)(uj * inv1[k]) <= maxq1[k]);\n"
"                    } else if (rh == -2) {\n"
"                        hit = 1;\n"
"                    }\n"
"                }\n"
"                u32 mask = __ballot_sync(0xFFFFFFFFU, hit);\n"
"                if (lane == 0U) {\n"
"                    while (mask != 0U && !u384_is_one(acc)) {\n"
"                        u32 b = (u32)__ffs((int)mask) - 1U;\n"
"                        mask &= mask - 1U;\n"
"                        i32 kh = kb + (i32)b;\n"
"                        if ((acc.w[5] | acc.w[4] | acc.w[3] | acc.w[2] | acc.w[1]) == 0ULL) {\n"
"                            acc.w[0] = gpu_strip_u64_mu(acc.w[0], p1[kh], mu1[kh]);\n"
"                        } else {\n"
"                            gpu_strip_u384_p_mu(&acc, p1[kh], mu1[kh]);\n"
"                        }\n"
"                    }\n"
"                }\n"
"            }\n"
"            if (lane == 0U) {\n"
"                int emit = 0;\n"
"                if ((acc.w[5] | acc.w[4] | acc.w[3] | acc.w[2] | acc.w[1]) == 0ULL && acc.w[0] <= s1.lp2_bound) {\n"
"                    u64 rem = acc.w[0];\n"
"                    if (rem == 1ULL) {\n"
"                        emit = 1;\n"
"                    } else if (rem <= s1.B_bound) {\n"
"                        emit = 0;\n"
"                    } else {\n"
"                        u64 b2 = s1.B_bound * s1.B_bound;\n"
"                        if (rem <= s1.lp1_bound) {\n"
"                            if (rem < b2 || gpu_mr64(rem)) {\n"
"                                emit = (rem != d.q) ? 1 : 0;\n"
"                            } else if (s1.use_2lp) {\n"
"                                emit = 1;\n"
"                            }\n"
"                        } else if (s1.use_2lp && rem >= b2 && !gpu_mr64(rem)) {\n"
"                            emit = 1;\n"
"                        }\n"
"                    }\n"
"                }\n"
"                if (emit) emit_dst = atomicAdd(d_out_cnt, 1U);\n"
"            }\n"
"        }\n"
"        emit_dst = __shfl_sync(0xFFFFFFFFU, emit_dst, 0);\n"
"        if (emit_dst < MAX_HOST_SURV) {\n"
"            const u32 *src_w = (const u32 *)svp;\n"
"            u32 *dst_w = (u32 *)&d_out[emit_dst];\n"
"            for (u32 wi = lane; wi < (u32)(sizeof(GPUSurv) / 4U); wi += 32U) dst_w[wi] = src_w[wi];\n"
"        }\n"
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
            GPU_LOAD_SYM(g_gpu.cuEventCreate, cuEventCreate);
            GPU_LOAD_SYM_ALIAS(g_gpu.cuEventDestroy, "cuEventDestroy_v2", "cuEventDestroy");
            GPU_LOAD_SYM(g_gpu.cuEventRecord, cuEventRecord);
            GPU_LOAD_SYM(g_gpu.cuEventElapsedTime, cuEventElapsedTime);
            *(void **)(&g_gpu.cuFuncSetAttribute) = dlsym(g_gpu.cu_lib, "cuFuncSetAttribute");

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
            if (g_gpu.cuModuleGetFunction(&g_gpu.fn_setup, g_gpu.mod, "kernel_sq_setup_side") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu.fn_sieve, g_gpu.mod, "kernel_sieve_region") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu.fn_filter_s0, g_gpu.mod, "kernel_filter_side0") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu.fn_filter_s1, g_gpu.mod, "kernel_filter_side1") != 0) {
                snprintf(g_gpu_err, sizeof(g_gpu_err), "cuModuleGetFunction failed"); goto done_init;
            }
            if (g_gpu.cuFuncSetAttribute) {
                /* 9 = CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100 = max SMEM (100KB -> 2 blocks/SM on Blackwell) */
                (void)g_gpu.cuFuncSetAttribute(g_gpu.fn_sieve, 9, 100);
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
    gpu_cu_event_t ev[5];
    gpu_cu_ptr_t d_sqs;
    gpu_cu_ptr_t d_t1_rho0, d_t1_off0, d_t1_rho1, d_t1_off1;
    gpu_cu_ptr_t d_t1_alw0, d_t1_divj0, d_t2_alw0, d_t2_divj0;
    gpu_cu_ptr_t d_t1_alw1, d_t1_divj1, d_t2_alw1, d_t2_divj1;
    gpu_cu_ptr_t d_meta_cnt, d_meta_ovf;
    gpu_cu_ptr_t d_bkt0, d_bkt0_cnt, d_bkt0_ovf;
    gpu_cu_ptr_t d_bkt0_s1, d_bkt0_s1_cnt, d_bkt0_s1_ovf;
    gpu_cu_ptr_t d_bkt1, d_bkt1_cnt, d_bkt1_ovf;
    gpu_cu_ptr_t d_bkt1_s1, d_bkt1_s1_cnt, d_bkt1_s1_ovf;
    gpu_cu_ptr_t d_surv, d_surv_cnt;
    gpu_cu_ptr_t d_surv_filt, d_surv_filt_cnt;

    GPUSQDesc *h_sqs;
    uint32_t *h_meta_cnt;
    uint8_t *h_meta_ovf;
    int32_t *h_t2_alw0, *h_t2_divj0, *h_t2_alw1, *h_t2_divj1;
    GPUSurvivor *h_surv;
    uint32_t *h_surv_cnt;
    int n_launched;
    int used_filt_buf;
} GNFSGpuStreamSlot;

typedef struct {
    int B_sq;
    int32_t W, I_q, J_q, logW, c_lim, rows_gpu, n_reg;
    int32_t cap_bkt0_s0, cap_bkt0_s1, cap_bkt1_s0, cap_bkt1_s1;
    int enable_prof;
    double k_setup_ms, k_sieve_ms, k_filt0_ms, k_filt1_ms;
    uint64_t bkt0_ovf_cnt, bkt1_ovf_cnt;
    GPUSideConst s0, s1;
    gpu_cu_ptr_t d_p0, d_r0, d_mu0, d_lp0, d_inv0, d_maxq0;
    gpu_cu_ptr_t d_p1, d_r1, d_mu1, d_lp1, d_inv1, d_maxq1;
    GNFSGpuStreamSlot slots[2];
} GNFSGpuCtx;

static inline void gnfs_gpu_free_slot(GNFSGpuStreamSlot *sl) {
    if (!sl) return;
    if (sl->stream) g_gpu.cuStreamSynchronize(sl->stream);
    for (int e = 0; e < 5; ++e) {
        if (sl->ev[e]) g_gpu.cuEventDestroy(sl->ev[e]);
    }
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
    if (sl->d_bkt0_s1) g_gpu.cuMemFree(sl->d_bkt0_s1);
    if (sl->d_bkt0_s1_cnt) g_gpu.cuMemFree(sl->d_bkt0_s1_cnt);
    if (sl->d_bkt0_s1_ovf) g_gpu.cuMemFree(sl->d_bkt0_s1_ovf);
    if (sl->d_bkt1) g_gpu.cuMemFree(sl->d_bkt1);
    if (sl->d_bkt1_cnt) g_gpu.cuMemFree(sl->d_bkt1_cnt);
    if (sl->d_bkt1_ovf) g_gpu.cuMemFree(sl->d_bkt1_ovf);
    if (sl->d_bkt1_s1) g_gpu.cuMemFree(sl->d_bkt1_s1);
    if (sl->d_bkt1_s1_cnt) g_gpu.cuMemFree(sl->d_bkt1_s1_cnt);
    if (sl->d_bkt1_s1_ovf) g_gpu.cuMemFree(sl->d_bkt1_s1_ovf);
    if (sl->d_surv) g_gpu.cuMemFree(sl->d_surv);
    if (sl->d_surv_cnt) g_gpu.cuMemFree(sl->d_surv_cnt);
    if (sl->d_surv_filt) g_gpu.cuMemFree(sl->d_surv_filt);
    if (sl->d_surv_filt_cnt) g_gpu.cuMemFree(sl->d_surv_filt_cnt);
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
    if (ctx->d_inv0) g_gpu.cuMemFree(ctx->d_inv0);
    if (ctx->d_maxq0) g_gpu.cuMemFree(ctx->d_maxq0);
    if (ctx->d_p1) g_gpu.cuMemFree(ctx->d_p1);
    if (ctx->d_r1) g_gpu.cuMemFree(ctx->d_r1);
    if (ctx->d_mu1) g_gpu.cuMemFree(ctx->d_mu1);
    if (ctx->d_lp1) g_gpu.cuMemFree(ctx->d_lp1);
    if (ctx->d_inv1) g_gpu.cuMemFree(ctx->d_inv1);
    if (ctx->d_maxq1) g_gpu.cuMemFree(ctx->d_maxq1);
    free(ctx);
}

static inline void gnfs_gpu_fill_side_const(GPUSideConst *dst, const GNFSGpuSideInput *src) {
    memset(dst, 0, sizeof(*dst));
    for (int i = 0; i < 6; ++i) {
        dst->dc[i] = src->dc[i];
        dst->fc[i] = src->fc[i];
        dst->coeff_lo[i] = src->coeff_lo[i];
        dst->coeff_mid[i] = src->coeff_mid[i];
        dst->coeff_hi[i] = src->coeff_hi[i];
        dst->coeff_neg[i] = src->coeff_neg[i];
        dst->coeff_bits[i] = src->coeff_bits[i];
    }
    dst->fc_shift = src->fc_shift;
    dst->_fpad = src->_fpad;
    dst->lp_base = src->lp_base;
    dst->lp_use_lut = src->lp_use_lut;
    for (int i = 0; i < 8; ++i) dst->lp_cut[i] = src->lp_cut[i];
    dst->sp_w = src->sp_w;
    dst->_sp_pad = src->_sp_pad;
    dst->fudge = src->fudge;
    dst->c0_lo = src->c0_lo;
    dst->c0_hi = src->c0_hi;
    dst->c1_lo = src->c1_lo;
    dst->c1_hi = src->c1_hi;
    dst->B_bound = src->B_bound;
    dst->lp1_bound = src->lp1_bound;
    dst->lp2_bound = src->lp2_bound;
    dst->dcoeffs_shift = src->dcoeffs_shift;
    dst->deg = src->deg;
    dst->split_idx = src->split_idx;
    dst->bk_e = src->bk_e;
    dst->sp_small = src->sp_small;
    dst->c0_neg = src->c0_neg;
    dst->c1_neg = src->c1_neg;
    dst->can_eval_128_gpu = src->can_eval_128_gpu;
    dst->can_eval_256_gpu = src->can_eval_256_gpu;
    dst->use_2lp = src->use_2lp;
    dst->all_fb_in_bkt = src->all_fb_in_bkt;
    dst->n_small = (src->n_small > GPU_MAX_SMALL_FB) ? GPU_MAX_SMALL_FB : src->n_small;
    for (int i = 0; i < dst->n_small; ++i) {
        dst->small_p[i] = src->small_p[i];
        dst->small_r[i] = src->small_r[i];
        dst->small_mu[i] = src->small_mu[i];
    }
}

static inline int32_t gnfs_gpu_calc_cap_bkt(const uint32_t *sieve_p, int k_start, int k_end) {
    if (!sieve_p || k_start >= k_end) return 0;
    double sum_inv = 0.0;
    for (int k = k_start; k < k_end; ++k) {
        uint32_t p = sieve_p[k];
        if (p > 0U) sum_inv += 1.0 / (double)p;
    }
    double expected = (double)GPU_REG_SIZE * sum_inv;
    double cap_d = expected * 1.18 + 7.0 * sqrt(expected > 1.0 ? expected : 1.0) + 384.0;
    int32_t cap = ((int32_t)ceil(cap_d) + 255) & ~255;
    if (cap < 512) cap = 512;
    return cap;
}

static inline GNFSGpuCtx *gnfs_gpu_create_ctx(
    int B_sq_req,
    int32_t W,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    const GNFSGpuSideInput *side0,
    const GNFSGpuSideInput *side1,
    int enable_prof
) {
    if (!gnfs_gpu_init_internal()) return NULL;
    if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != 0) return NULL;
    if (W < 256 || W > GPU_REG_SIZE || (W & (W - 1)) != 0) return NULL;
    if (side0->bk_e > 524288 || side1->bk_e > 524288) return NULL;

    int32_t rows_gpu = GPU_REG_SIZE >> logW;
    int32_t n_reg = (J_q + rows_gpu - 1) / rows_gpu;
    if (n_reg <= 0 || rows_gpu <= 0) return NULL;

    int bk0_s0 = (side0->bk_e < 262144) ? side0->bk_e : 262144;
    int bk1_s0 = (side1->bk_e < 262144) ? side1->bk_e : 262144;
    int32_t cap_bkt0_s0 = (bk0_s0 > side0->split_idx) ? gnfs_gpu_calc_cap_bkt(side0->sieve_p, side0->split_idx, bk0_s0) : 64;
    int32_t cap_bkt0_s1 = (side0->bk_e > 262144) ? gnfs_gpu_calc_cap_bkt(side0->sieve_p, 262144, side0->bk_e) : 0;
    int32_t cap_bkt1_s0 = (bk1_s0 > side1->split_idx) ? gnfs_gpu_calc_cap_bkt(side1->sieve_p, side1->split_idx, bk1_s0) : 64;
    int32_t cap_bkt1_s1 = (side1->bk_e > 262144) ? gnfs_gpu_calc_cap_bkt(side1->sieve_p, 262144, side1->bk_e) : 0;

    size_t vram_free = 0, vram_tot = 0;
    if (g_gpu.cuMemGetInfo(&vram_free, &vram_tot) != 0) vram_free = (size_t)4ULL << 30;
    size_t budget = (size_t)11200ULL << 20;
    if ((vram_free * 82ULL) / 100ULL < budget) budget = (vram_free * 82ULL) / 100ULL;

    size_t b0 = (size_t)(side0->bk_e > 0 ? side0->bk_e : 1);
    size_t b1 = (size_t)(side1->bk_e > 0 ? side1->bk_e : 1);

    int B_sq = B_sq_req;
    size_t fixed_surv = 2ULL * ((size_t)GPU_MAX_RAW_SURV + (size_t)GPU_MAX_HOST_SURV) * sizeof(GPUSurvivor)
                      + (b0 + b1) * 25ULL;
    size_t bkt_per_sq_words = (size_t)n_reg * (size_t)(cap_bkt0_s0 + cap_bkt0_s1 + cap_bkt1_s0 + cap_bkt1_s1);
    int n_bkt_slices = 2 + (cap_bkt0_s1 > 0 ? 1 : 0) + (cap_bkt1_s1 > 0 ? 1 : 0);
    size_t per_sq_2x = 2ULL * (
        bkt_per_sq_words * sizeof(uint32_t) +
        (size_t)n_bkt_slices * (size_t)n_reg * 5ULL +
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
    ctx->cap_bkt0_s0 = cap_bkt0_s0;
    ctx->cap_bkt0_s1 = cap_bkt0_s1;
    ctx->cap_bkt1_s0 = cap_bkt1_s0;
    ctx->cap_bkt1_s1 = cap_bkt1_s1;
    ctx->enable_prof = enable_prof ? 1 : 0;

    gnfs_gpu_fill_side_const(&ctx->s0, side0);
    gnfs_gpu_fill_side_const(&ctx->s1, side1);
    if (!side0->sieve_inv32 || !side0->sieve_maxq32 || side0->n_small > GPU_MAX_SMALL_FB) {
        ctx->s0.can_eval_128_gpu = 0;
    }
    if (!side1->sieve_inv32 || !side1->sieve_maxq32 || side1->n_small > GPU_MAX_SMALL_FB) {
        ctx->s1.can_eval_256_gpu = 0;
    }

    if (g_gpu.cuMemAlloc(&ctx->d_p0, b0 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_r0, b0 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_mu0, b0 * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_lp0, b0) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_inv0, b0 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_maxq0, b0 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_p1, b1 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_r1, b1 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_mu1, b1 * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_lp1, b1) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_inv1, b1 * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&ctx->d_maxq1, b1 * 4ULL) != 0) {
        gnfs_gpu_destroy_ctx(ctx);
        return NULL;
    }

    for (int i = 0; i < 2; ++i) {
        GNFSGpuStreamSlot *sl = &ctx->slots[i];
        if (g_gpu.cuStreamCreate(&sl->stream, 0) != 0) { gnfs_gpu_destroy_ctx(ctx); return NULL; }
        if (ctx->enable_prof) {
            for (int e = 0; e < 5; ++e) {
                if (g_gpu.cuEventCreate(&sl->ev[e], 0U) != 0) { gnfs_gpu_destroy_ctx(ctx); return NULL; }
            }
        }
        size_t sp0 = (size_t)B_sq * (size_t)(side0->split_idx > 0 ? side0->split_idx : 1);
        size_t sp1 = (size_t)B_sq * (size_t)(side1->split_idx > 0 ? side1->split_idx : 1);
        size_t sq_reg_tot = (size_t)B_sq * (size_t)n_reg;
        size_t bkt0_elems_s0 = sq_reg_tot * (size_t)cap_bkt0_s0;
        size_t bkt1_elems_s0 = sq_reg_tot * (size_t)cap_bkt1_s0;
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
            g_gpu.cuMemAlloc(&sl->d_bkt0, bkt0_elems_s0 * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt0_cnt, sq_reg_tot * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt0_ovf, sq_reg_tot) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt1, bkt1_elems_s0 * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt1_cnt, sq_reg_tot * 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_bkt1_ovf, sq_reg_tot) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_surv, (size_t)GPU_MAX_RAW_SURV * sizeof(GPUSurvivor)) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_surv_cnt, 4ULL) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_surv_filt, (size_t)GPU_MAX_HOST_SURV * sizeof(GPUSurvivor)) != 0 ||
            g_gpu.cuMemAlloc(&sl->d_surv_filt_cnt, 4ULL) != 0) {
            gnfs_gpu_destroy_ctx(ctx);
            return NULL;
        }
        if (cap_bkt0_s1 > 0) {
            size_t bkt0_elems_s1 = sq_reg_tot * (size_t)cap_bkt0_s1;
            if (g_gpu.cuMemAlloc(&sl->d_bkt0_s1, bkt0_elems_s1 * 4ULL) != 0 ||
                g_gpu.cuMemAlloc(&sl->d_bkt0_s1_cnt, sq_reg_tot * 4ULL) != 0 ||
                g_gpu.cuMemAlloc(&sl->d_bkt0_s1_ovf, sq_reg_tot) != 0) {
                gnfs_gpu_destroy_ctx(ctx);
                return NULL;
            }
        }
        if (cap_bkt1_s1 > 0) {
            size_t bkt1_elems_s1 = sq_reg_tot * (size_t)cap_bkt1_s1;
            if (g_gpu.cuMemAlloc(&sl->d_bkt1_s1, bkt1_elems_s1 * 4ULL) != 0 ||
                g_gpu.cuMemAlloc(&sl->d_bkt1_s1_cnt, sq_reg_tot * 4ULL) != 0 ||
                g_gpu.cuMemAlloc(&sl->d_bkt1_s1_ovf, sq_reg_tot) != 0) {
                gnfs_gpu_destroy_ctx(ctx);
                return NULL;
            }
        }
        if (g_gpu.cuMemAllocHost((void **)&sl->h_sqs, (size_t)B_sq * sizeof(GPUSQDesc)) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_meta_cnt, (size_t)B_sq * 8ULL * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_meta_ovf, (size_t)B_sq * 8ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_t2_alw0, alw_elems * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_t2_divj0, divj_elems * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_t2_alw1, alw_elems * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_t2_divj1, divj_elems * 4ULL) != 0 ||
            g_gpu.cuMemAllocHost((void **)&sl->h_surv, (size_t)GPU_MAX_HOST_SURV * sizeof(GPUSurvivor)) != 0 ||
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
        if (side0->sieve_inv32 && side0->sieve_maxq32) {
            g_gpu.cuMemcpyHtoDAsync(ctx->d_inv0, side0->sieve_inv32, (size_t)side0->bk_e * 4ULL, st0);
            g_gpu.cuMemcpyHtoDAsync(ctx->d_maxq0, side0->sieve_maxq32, (size_t)side0->bk_e * 4ULL, st0);
        }
    }
    if (side1->bk_e > 0) {
        g_gpu.cuMemcpyHtoDAsync(ctx->d_p1, side1->sieve_p, (size_t)side1->bk_e * 4ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_r1, side1->sieve_r, (size_t)side1->bk_e * 4ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_mu1, side1->sieve_mu64, (size_t)side1->bk_e * 8ULL, st0);
        g_gpu.cuMemcpyHtoDAsync(ctx->d_lp1, side1->sieve_logp, (size_t)side1->bk_e, st0);
        if (side1->sieve_inv32 && side1->sieve_maxq32) {
            g_gpu.cuMemcpyHtoDAsync(ctx->d_inv1, side1->sieve_inv32, (size_t)side1->bk_e * 4ULL, st0);
            g_gpu.cuMemcpyHtoDAsync(ctx->d_maxq1, side1->sieve_maxq32, (size_t)side1->bk_e * 4ULL, st0);
        }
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
    int n_sq_batch,
    int run_filter
) {
    if (!ctx || n_sq_batch <= 0 || n_sq_batch > ctx->B_sq) return -1;
    if (g_gpu.cuCtxSetCurrent(g_gpu.ctx) != 0) return -1;
    GNFSGpuStreamSlot *sl = &ctx->slots[slot_idx];
    sl->n_launched = n_sq_batch;
    int do_filt0 = (run_filter >= 1 && ctx->s0.can_eval_128_gpu) ? 1 : 0;
    int do_filt1 = (do_filt0 && run_filter >= 2 && ctx->s1.can_eval_256_gpu) ? 1 : 0;
    sl->used_filt_buf = do_filt1 ? 2 : (do_filt0 ? 1 : 0);
    memcpy(sl->h_sqs, host_sqs, (size_t)n_sq_batch * sizeof(GPUSQDesc));

    size_t sq_reg = (size_t)n_sq_batch * (size_t)ctx->n_reg;
    if (g_gpu.cuMemcpyHtoDAsync(sl->d_sqs, sl->h_sqs, (size_t)n_sq_batch * sizeof(GPUSQDesc), sl->stream) != 0 ||
        g_gpu.cuMemsetD32Async(sl->d_bkt0_cnt, 0U, sq_reg, sl->stream) != 0 ||
        g_gpu.cuMemsetD32Async(sl->d_bkt1_cnt, 0U, sq_reg, sl->stream) != 0 ||
        g_gpu.cuMemsetD8Async(sl->d_bkt0_ovf, 0U, sq_reg, sl->stream) != 0 ||
        g_gpu.cuMemsetD8Async(sl->d_bkt1_ovf, 0U, sq_reg, sl->stream) != 0 ||
        (ctx->cap_bkt0_s1 > 0 && (
            g_gpu.cuMemsetD32Async(sl->d_bkt0_s1_cnt, 0U, sq_reg, sl->stream) != 0 ||
            g_gpu.cuMemsetD8Async(sl->d_bkt0_s1_ovf, 0U, sq_reg, sl->stream) != 0)) ||
        (ctx->cap_bkt1_s1 > 0 && (
            g_gpu.cuMemsetD32Async(sl->d_bkt1_s1_cnt, 0U, sq_reg, sl->stream) != 0 ||
            g_gpu.cuMemsetD8Async(sl->d_bkt1_s1_ovf, 0U, sq_reg, sl->stream) != 0)) ||
        g_gpu.cuMemsetD32Async(sl->d_meta_cnt, 0U, (size_t)n_sq_batch * 8ULL, sl->stream) != 0 ||
        g_gpu.cuMemsetD8Async(sl->d_meta_ovf, 0U, (size_t)n_sq_batch * 8ULL, sl->stream) != 0 ||
        g_gpu.cuMemsetD32Async(sl->d_surv_cnt, 0U, 1ULL, sl->stream) != 0 ||
        (do_filt0 && g_gpu.cuMemsetD32Async(sl->d_surv_filt_cnt, 0U, 1ULL, sl->stream) != 0)) {
        return -1;
    }

    if (ctx->enable_prof && g_gpu.cuEventRecord(sl->ev[0], sl->stream) != 0) return -1;
    int32_t n_sq_i32 = (int32_t)n_sq_batch;
    unsigned int gy_setup = (unsigned int)((n_sq_batch + 7) / 8);
    if (ctx->s0.bk_e > 0) {
        uint32_t moff0 = 0U;
        int32_t k0_s0_start = 0;
        int32_t k0_s0_end = (ctx->s0.bk_e < 262144) ? ctx->s0.bk_e : 262144;
        int32_t k0_s0_base = 0;
        unsigned int gx0 = (unsigned int)((k0_s0_end - k0_s0_start + 255) / 256);
        void *p_setup0[] = {
            &sl->d_sqs,
            &ctx->s0.split_idx, &k0_s0_start, &k0_s0_end, &k0_s0_base, &n_sq_i32, &moff0,
            &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->c_lim, &ctx->n_reg, &ctx->cap_bkt0_s0,
            &ctx->d_p0, &ctx->d_r0, &ctx->d_mu0,
            &sl->d_t1_rho0, &sl->d_t1_off0,
            &sl->d_t1_alw0, &sl->d_t1_divj0, &sl->d_t2_alw0, &sl->d_t2_divj0,
            &sl->d_meta_cnt, &sl->d_meta_ovf,
            &sl->d_bkt0, &sl->d_bkt0_cnt, &sl->d_bkt0_ovf
        };
        if (g_gpu.cuLaunchKernel(
                g_gpu.fn_setup, gx0, gy_setup, 1U,
                256U, 1U, 1U, 0U, sl->stream, p_setup0, NULL) != 0) {
            return -1;
        }
        if (ctx->cap_bkt0_s1 > 0 && ctx->s0.bk_e > 262144) {
            int32_t k0_s1_start = 262144;
            int32_t k0_s1_end = ctx->s0.bk_e;
            int32_t k0_s1_base = 262144;
            unsigned int gx0_s1 = (unsigned int)((k0_s1_end - k0_s1_start + 255) / 256);
            void *p_setup0_s1[] = {
                &sl->d_sqs,
                &ctx->s0.split_idx, &k0_s1_start, &k0_s1_end, &k0_s1_base, &n_sq_i32, &moff0,
                &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->c_lim, &ctx->n_reg, &ctx->cap_bkt0_s1,
                &ctx->d_p0, &ctx->d_r0, &ctx->d_mu0,
                &sl->d_t1_rho0, &sl->d_t1_off0,
                &sl->d_t1_alw0, &sl->d_t1_divj0, &sl->d_t2_alw0, &sl->d_t2_divj0,
                &sl->d_meta_cnt, &sl->d_meta_ovf,
                &sl->d_bkt0_s1, &sl->d_bkt0_s1_cnt, &sl->d_bkt0_s1_ovf
            };
            if (g_gpu.cuLaunchKernel(
                    g_gpu.fn_setup, gx0_s1, gy_setup, 1U,
                    256U, 1U, 1U, 0U, sl->stream, p_setup0_s1, NULL) != 0) {
                return -1;
            }
        }
    }
    if (ctx->s1.bk_e > 0) {
        uint32_t moff1 = 4U;
        int32_t k1_s0_start = 0;
        int32_t k1_s0_end = (ctx->s1.bk_e < 262144) ? ctx->s1.bk_e : 262144;
        int32_t k1_s0_base = 0;
        unsigned int gx1 = (unsigned int)((k1_s0_end - k1_s0_start + 255) / 256);
        void *p_setup1[] = {
            &sl->d_sqs,
            &ctx->s1.split_idx, &k1_s0_start, &k1_s0_end, &k1_s0_base, &n_sq_i32, &moff1,
            &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->c_lim, &ctx->n_reg, &ctx->cap_bkt1_s0,
            &ctx->d_p1, &ctx->d_r1, &ctx->d_mu1,
            &sl->d_t1_rho1, &sl->d_t1_off1,
            &sl->d_t1_alw1, &sl->d_t1_divj1, &sl->d_t2_alw1, &sl->d_t2_divj1,
            &sl->d_meta_cnt, &sl->d_meta_ovf,
            &sl->d_bkt1, &sl->d_bkt1_cnt, &sl->d_bkt1_ovf
        };
        if (g_gpu.cuLaunchKernel(
                g_gpu.fn_setup, gx1, gy_setup, 1U,
                256U, 1U, 1U, 0U, sl->stream, p_setup1, NULL) != 0) {
            return -1;
        }
        if (ctx->cap_bkt1_s1 > 0 && ctx->s1.bk_e > 262144) {
            int32_t k1_s1_start = 262144;
            int32_t k1_s1_end = ctx->s1.bk_e;
            int32_t k1_s1_base = 262144;
            unsigned int gx1_s1 = (unsigned int)((k1_s1_end - k1_s1_start + 255) / 256);
            void *p_setup1_s1[] = {
                &sl->d_sqs,
                &ctx->s1.split_idx, &k1_s1_start, &k1_s1_end, &k1_s1_base, &n_sq_i32, &moff1,
                &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->c_lim, &ctx->n_reg, &ctx->cap_bkt1_s1,
                &ctx->d_p1, &ctx->d_r1, &ctx->d_mu1,
                &sl->d_t1_rho1, &sl->d_t1_off1,
                &sl->d_t1_alw1, &sl->d_t1_divj1, &sl->d_t2_alw1, &sl->d_t2_divj1,
                &sl->d_meta_cnt, &sl->d_meta_ovf,
                &sl->d_bkt1_s1, &sl->d_bkt1_s1_cnt, &sl->d_bkt1_s1_ovf
            };
            if (g_gpu.cuLaunchKernel(
                    g_gpu.fn_setup, gx1_s1, gy_setup, 1U,
                    256U, 1U, 1U, 0U, sl->stream, p_setup1_s1, NULL) != 0) {
                return -1;
            }
        }
    }
    if (ctx->enable_prof && g_gpu.cuEventRecord(sl->ev[1], sl->stream) != 0) return -1;

    void *p_sieve[] = {
        &sl->d_sqs, &ctx->s0, &ctx->s1,
        &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->rows_gpu, &ctx->n_reg,
        &ctx->cap_bkt0_s0, &ctx->cap_bkt0_s1, &ctx->cap_bkt1_s0, &ctx->cap_bkt1_s1,
        &ctx->d_p0, &ctx->d_mu0, &ctx->d_lp0, &ctx->d_p1, &ctx->d_mu1, &ctx->d_lp1,
        &sl->d_t1_rho0, &sl->d_t1_off0, &sl->d_t1_rho1, &sl->d_t1_off1,
        &sl->d_t1_alw0, &sl->d_t1_divj0, &sl->d_t2_alw0, &sl->d_t2_divj0,
        &sl->d_t1_alw1, &sl->d_t1_divj1, &sl->d_t2_alw1, &sl->d_t2_divj1,
        &sl->d_meta_cnt, &sl->d_meta_ovf,
        &sl->d_bkt0, &sl->d_bkt0_cnt, &sl->d_bkt0_ovf,
        &sl->d_bkt0_s1, &sl->d_bkt0_s1_cnt, &sl->d_bkt0_s1_ovf,
        &sl->d_bkt1, &sl->d_bkt1_cnt, &sl->d_bkt1_ovf,
        &sl->d_bkt1_s1, &sl->d_bkt1_s1_cnt, &sl->d_bkt1_s1_ovf,
        &sl->d_surv, &sl->d_surv_cnt
    };
    if (g_gpu.cuLaunchKernel(
            g_gpu.fn_sieve, (unsigned int)n_sq_batch, (unsigned int)ctx->n_reg, 1U,
            256U, 1U, 1U, 0U, sl->stream, p_sieve, NULL) != 0) {
        return -1;
    }
    if (ctx->enable_prof && g_gpu.cuEventRecord(sl->ev[2], sl->stream) != 0) return -1;

    if (do_filt0) {
        void *p_filt0[] = {
            &sl->d_surv, &sl->d_surv_cnt,
            &sl->d_sqs, &ctx->s0,
            &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->rows_gpu,
            &ctx->d_p0, &ctx->d_mu0, &ctx->d_inv0, &ctx->d_maxq0,
            &sl->d_t1_rho0, &sl->d_t1_off0,
            &sl->d_t2_alw0, &sl->d_t2_divj0,
            &sl->d_meta_cnt,
            &sl->d_surv_filt, &sl->d_surv_filt_cnt
        };
        if (g_gpu.cuLaunchKernel(
                g_gpu.fn_filter_s0, 512U, 1U, 1U,
                256U, 1U, 1U, 0U, sl->stream, p_filt0, NULL) != 0) {
            return -1;
        }
    }
    if (ctx->enable_prof && g_gpu.cuEventRecord(sl->ev[3], sl->stream) != 0) return -1;

    if (do_filt1) {
        if (g_gpu.cuMemsetD32Async(sl->d_surv_cnt, 0U, 1ULL, sl->stream) != 0) {
            return -1;
        }
        void *p_filt1[] = {
            &sl->d_surv_filt, &sl->d_surv_filt_cnt,
            &sl->d_sqs, &ctx->s1,
            &ctx->W, &ctx->I_q, &ctx->J_q, &ctx->logW, &ctx->rows_gpu,
            &ctx->d_p1, &ctx->d_mu1, &ctx->d_inv1, &ctx->d_maxq1,
            &sl->d_t1_rho1, &sl->d_t1_off1,
            &sl->d_t2_alw1, &sl->d_t2_divj1,
            &sl->d_meta_cnt,
            &sl->d_surv, &sl->d_surv_cnt
        };
        if (g_gpu.cuLaunchKernel(
                g_gpu.fn_filter_s1, 512U, 1U, 1U,
                128U, 1U, 1U, 0U, sl->stream, p_filt1, NULL) != 0) {
            return -1;
        }
    }
    if (ctx->enable_prof && g_gpu.cuEventRecord(sl->ev[4], sl->stream) != 0) return -1;

    gpu_cu_ptr_t d_cnt_ptr = (sl->used_filt_buf == 1) ? sl->d_surv_filt_cnt : sl->d_surv_cnt;
    if (g_gpu.cuMemcpyDtoHAsync(sl->h_surv_cnt, d_cnt_ptr, 4ULL, sl->stream) != 0 ||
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
    if (ctx->enable_prof) {
        float dt = 0.0f;
        if (g_gpu.cuEventElapsedTime(&dt, sl->ev[0], sl->ev[1]) == 0) ctx->k_setup_ms += (double)dt;
        if (g_gpu.cuEventElapsedTime(&dt, sl->ev[1], sl->ev[2]) == 0) ctx->k_sieve_ms += (double)dt;
        if (sl->used_filt_buf >= 1 && g_gpu.cuEventElapsedTime(&dt, sl->ev[2], sl->ev[3]) == 0) ctx->k_filt0_ms += (double)dt;
        if (sl->used_filt_buf >= 2 && g_gpu.cuEventElapsedTime(&dt, sl->ev[3], sl->ev[4]) == 0) ctx->k_filt1_ms += (double)dt;
    }
    uint32_t n = *sl->h_surv_cnt;
    if (n > (uint32_t)GPU_MAX_HOST_SURV) n = (uint32_t)GPU_MAX_HOST_SURV;
    if (n > 0U) {
        gpu_cu_ptr_t src = (sl->used_filt_buf == 1) ? sl->d_surv_filt : sl->d_surv;
        if (g_gpu.cuMemcpyDtoHAsync(sl->h_surv, src, (size_t)n * sizeof(GPUSurvivor), sl->stream) != 0 ||
            g_gpu.cuStreamSynchronize(sl->stream) != 0) {
            return -1;
        }
    }
    *n_surv_out = n;
    return 0;
}

#endif
