#ifndef C_GNFS_CUDA_LA_H
#define C_GNFS_CUDA_LA_H

#include "c_gf2_lanczos.h"
#include "c_gnfs_cuda.h"

/* ========================================================================= */
/* RTX 5080 (Blackwell sm_120) CUDA GF(2) Block Lanczos Solver               */
/* Reuses g_gpu driver/context/NVRTC from c_gnfs_cuda.h; leaves c_gf2_lanczos */
/* untouched as the CPU reference & exact fallback.                           */
/* ========================================================================= */

typedef struct {
    gpu_cu_mod_t mod;
    gpu_cu_fn_t fn_copy64;
    gpu_cu_fn_t fn_spmv_csr_light;
    gpu_cu_fn_t fn_spmv_csr_heavy;
    gpu_cu_fn_t fn_spmv_csc;
    gpu_cu_fn_t fn_inner3;
    gpu_cu_fn_t fn_update_xv;
} GNFSGpuLAFuncs;

static GNFSGpuLAFuncs g_gpu_la = {0};
static int g_gpu_la_tried = 0;
static int g_gpu_la_ready = 0;

static const char *GNFS_CUDA_LA_KERNEL_SRC =
"typedef unsigned int u32;\n"
"typedef int i32;\n"
"typedef unsigned long long u64;\n"
"typedef long long i64;\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_copy64(const u64 * __restrict__ src, u64 *dst, i32 n) {\n"
"    for (i32 j = (i32)(blockIdx.x * blockDim.x + threadIdx.x); j < n; j += (i32)(gridDim.x * blockDim.x)) {\n"
"        dst[j] = src[j];\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_spmv_csr_light(\n"
"    const i32 * __restrict__ light_rows, i32 n_light,\n"
"    const i32 * __restrict__ r_ptr, const i32 * __restrict__ r_cols,\n"
"    const u64 * __restrict__ V, u64 *tmp_m\n"
") {\n"
"    i32 idx = (i32)(blockIdx.x * blockDim.x + threadIdx.x);\n"
"    if (idx >= n_light) return;\n"
"    i32 r = light_rows[idx];\n"
"    i32 p0 = r_ptr[r], p1 = r_ptr[r + 1];\n"
"    u64 acc = 0ULL;\n"
"    for (i32 k = p0; k < p1; ++k) {\n"
"        acc ^= __ldg(&V[r_cols[k]]);\n"
"    }\n"
"    tmp_m[r] = acc;\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_spmv_csr_heavy(\n"
"    const i32 * __restrict__ heavy_rows,\n"
"    const i32 * __restrict__ r_ptr, const i32 * __restrict__ r_cols,\n"
"    const u64 * __restrict__ V, u64 *tmp_m\n"
") {\n"
"    __shared__ u64 s_red[256];\n"
"    u32 tid = threadIdx.x;\n"
"    i32 r = heavy_rows[blockIdx.x];\n"
"    i32 p0 = r_ptr[r], p1 = r_ptr[r + 1];\n"
"    u64 acc = 0ULL;\n"
"    for (i32 k = p0 + (i32)tid; k < p1; k += 256) {\n"
"        acc ^= __ldg(&V[r_cols[k]]);\n"
"    }\n"
"    s_red[tid] = acc;\n"
"    __syncthreads();\n"
"    if (tid < 128U) s_red[tid] ^= s_red[tid + 128U];\n"
"    __syncthreads();\n"
"    if (tid < 64U) s_red[tid] ^= s_red[tid + 64U];\n"
"    __syncthreads();\n"
"    if (tid < 32U) {\n"
"        u64 x = s_red[tid] ^ s_red[tid + 32U];\n"
"        x ^= __shfl_xor_sync(0xFFFFFFFFU, x, 16);\n"
"        x ^= __shfl_xor_sync(0xFFFFFFFFU, x, 8);\n"
"        x ^= __shfl_xor_sync(0xFFFFFFFFU, x, 4);\n"
"        x ^= __shfl_xor_sync(0xFFFFFFFFU, x, 2);\n"
"        x ^= __shfl_xor_sync(0xFFFFFFFFU, x, 1);\n"
"        if (tid == 0U) tmp_m[r] = x;\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_spmv_csc(\n"
"    i32 n_act,\n"
"    const i32 * __restrict__ c_ptr, const i32 * __restrict__ c_rows,\n"
"    const u64 * __restrict__ tmp_m, u64 *P\n"
") {\n"
"    i32 c = (i32)(blockIdx.x * blockDim.x + threadIdx.x);\n"
"    if (c >= n_act) return;\n"
"    i32 p0 = c_ptr[c], p1 = c_ptr[c + 1];\n"
"    u64 acc = 0ULL;\n"
"    for (i32 k = p0; k < p1; ++k) {\n"
"        acc ^= __ldg(&tmp_m[c_rows[k]]);\n"
"    }\n"
"    P[c] = acc;\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_inner3(\n"
"    i32 n_act,\n"
"    const u64 * __restrict__ V, const u64 * __restrict__ P, const u64 * __restrict__ V0,\n"
"    u64 *d_out\n"
") {\n"
"    __shared__ u64 s_w[8][192];\n"
"    u32 tid = threadIdx.x;\n"
"    for (u32 u = tid; u < 8U * 192U; u += 256U) {\n"
"        ((u64 *)s_w)[u] = 0ULL;\n"
"    }\n"
"    __syncthreads();\n"
"    u32 wid = tid >> 5;\n"
"    for (i32 j = (i32)(blockIdx.x * 256U + tid); j < n_act; j += (i32)(gridDim.x * 256U)) {\n"
"        u64 vj = V[j], pj = P[j], v0j = V0[j];\n"
"        u64 p_orig = pj;\n"
"        while (vj != 0ULL) {\n"
"            int b = __ffsll((i64)vj) - 1;\n"
"            vj &= vj - 1ULL;\n"
"            atomicXor(&s_w[wid][b], p_orig);\n"
"            atomicXor(&s_w[wid][64 + b], v0j);\n"
"        }\n"
"        while (pj != 0ULL) {\n"
"            int b = __ffsll((i64)pj) - 1;\n"
"            pj &= pj - 1ULL;\n"
"            atomicXor(&s_w[wid][128 + b], p_orig);\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"    if (tid < 192U) {\n"
"        u64 sum = 0ULL;\n"
"        for (int w = 0; w < 8; ++w) sum ^= s_w[w][tid];\n"
"        if (sum != 0ULL) atomicXor(&d_out[tid], sum);\n"
"    }\n"
"}\n"
"\n"
"__device__ __forceinline__ u64 gf2_eval_nibble4(u64 v, const u64 lut[16][16]) {\n"
"    u64 acc = 0ULL;\n"
"    #pragma unroll\n"
"    for (int q = 0; q < 16; ++q) {\n"
"        acc ^= lut[q][(v >> (q << 2)) & 15ULL];\n"
"    }\n"
"    return acc;\n"
"}\n"
"\n"
"extern \"C\" __global__ void kernel_gf2_update_xv(\n"
"    i32 n_act,\n"
"    const u64 * __restrict__ d_mat4, u64 S,\n"
"    const u64 * __restrict__ V, const u64 * __restrict__ Vm1, const u64 * __restrict__ Vm2,\n"
"    const u64 * __restrict__ P, u64 *X, u64 *V_next\n"
") {\n"
"    __shared__ u64 s_lut[4][16][16];\n"
"    u32 tid = threadIdx.x;\n"
"    if (tid < 64U) {\n"
"        int m = (int)(tid >> 4);\n"
"        int q = (int)(tid & 15U);\n"
"        const u64 *M = d_mat4 + m * 64 + q * 4;\n"
"        s_lut[m][q][0] = 0ULL;\n"
"        u64 b0 = M[0], b1 = M[1], b2 = M[2], b3 = M[3];\n"
"        for (u32 mk = 1U; mk < 16U; ++mk) {\n"
"            u64 v = 0ULL;\n"
"            if (mk & 1U) v ^= b0;\n"
"            if (mk & 2U) v ^= b1;\n"
"            if (mk & 4U) v ^= b2;\n"
"            if (mk & 8U) v ^= b3;\n"
"            s_lut[m][q][mk] = v;\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"    for (i32 j = (i32)(blockIdx.x * 256U + tid); j < n_act; j += (i32)(gridDim.x * 256U)) {\n"
"        u64 vj = V[j];\n"
"        u64 vm1 = Vm1[j];\n"
"        u64 vm2 = Vm2[j];\n"
"        X[j] ^= gf2_eval_nibble4(vj, s_lut[0]);\n"
"        V_next[j] = (P[j] & S)\n"
"                  ^ gf2_eval_nibble4(vj, s_lut[1])\n"
"                  ^ gf2_eval_nibble4(vm1, s_lut[2])\n"
"                  ^ gf2_eval_nibble4(vm2, s_lut[3]);\n"
"    }\n"
"}\n";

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
            if (g_gpu.nvrtcCreateProgram(&prog, GNFS_CUDA_LA_KERNEL_SRC, "gnfs_la.cu", 0, NULL, NULL) != 0 || !prog) {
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

            if (g_gpu.cuModuleGetFunction(&g_gpu_la.fn_copy64, g_gpu_la.mod, "kernel_gf2_copy64") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_spmv_csr_light, g_gpu_la.mod, "kernel_gf2_spmv_csr_light") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_spmv_csr_heavy, g_gpu_la.mod, "kernel_gf2_spmv_csr_heavy") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_spmv_csc, g_gpu_la.mod, "kernel_gf2_spmv_csc") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_inner3, g_gpu_la.mod, "kernel_gf2_inner3") != 0 ||
                g_gpu.cuModuleGetFunction(&g_gpu_la.fn_update_xv, g_gpu_la.mod, "kernel_gf2_update_xv") != 0) {
                goto done_la;
            }
            g_gpu_la_ready = 1;
            ok = 1;
        }
done_la: ;
    }
    return ok;
}

static inline int gf2_gpu_launch_spmv_BtB(
    gpu_cu_stream_t stream,
    int n_light, int n_heavy, int n_act,
    gpu_cu_ptr_t d_light_rows, gpu_cu_ptr_t d_heavy_rows,
    gpu_cu_ptr_t d_r_ptr, gpu_cu_ptr_t d_r_cols,
    gpu_cu_ptr_t d_c_ptr, gpu_cu_ptr_t d_c_rows,
    gpu_cu_ptr_t d_V, gpu_cu_ptr_t d_tmp_m, gpu_cu_ptr_t d_P
) {
    if (n_light > 0) {
        void *p_l[] = {&d_light_rows, &n_light, &d_r_ptr, &d_r_cols, &d_V, &d_tmp_m};
        unsigned int gx = (unsigned int)((n_light + 255) / 256);
        if (g_gpu.cuLaunchKernel(g_gpu_la.fn_spmv_csr_light, gx, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_l, NULL) != 0) return -1;
    }
    if (n_heavy > 0) {
        void *p_h[] = {&d_heavy_rows, &d_r_ptr, &d_r_cols, &d_V, &d_tmp_m};
        if (g_gpu.cuLaunchKernel(g_gpu_la.fn_spmv_csr_heavy, (unsigned int)n_heavy, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_h, NULL) != 0) return -1;
    }
    void *p_c[] = {&n_act, &d_c_ptr, &d_c_rows, &d_tmp_m, &d_P};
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
    size_t act_nnz = (size_t)c_ptr[n_act];
    int32_t *r_ptr = (int32_t *)calloc((size_t)(m_act + 1), sizeof(int32_t));
    int32_t *r_cols = (int32_t *)malloc((act_nnz > 0 ? act_nnz : 1ULL) * sizeof(int32_t));
    int32_t *r_cur = (int32_t *)malloc((size_t)m_act * sizeof(int32_t));
    int32_t *light_rows = (int32_t *)malloc((size_t)m_act * sizeof(int32_t));
    int32_t *heavy_rows = (int32_t *)malloc((size_t)m_act * sizeof(int32_t));
    uint64_t *Y = (uint64_t *)malloc((size_t)n_act * sizeof(uint64_t));
    uint64_t *X = (uint64_t *)malloc((size_t)n_act * sizeof(uint64_t));
    uint64_t *V = (uint64_t *)malloc((size_t)n_act * sizeof(uint64_t));
    uint64_t *BZ_lo = (uint64_t *)calloc((size_t)m_act, sizeof(uint64_t));
    uint64_t *BZ_hi = (uint64_t *)calloc((size_t)m_act, sizeof(uint64_t));

    if (!r_ptr || !r_cols || !r_cur || !light_rows || !heavy_rows || !Y || !X || !V || !BZ_lo || !BZ_hi) {
        free(r_ptr); free(r_cols); free(r_cur); free(light_rows); free(heavy_rows);
        free(Y); free(X); free(V); free(BZ_lo); free(BZ_hi);
        return -1;
    }

    for (size_t k = 0; k < act_nnz; ++k) r_ptr[c_rows[k] + 1]++;
    for (int r = 0; r < m_act; ++r) r_ptr[r + 1] += r_ptr[r];
    memcpy(r_cur, r_ptr, (size_t)m_act * sizeof(int32_t));
    for (int aj = 0; aj < n_act; ++aj) {
        for (int32_t k = c_ptr[aj]; k < c_ptr[aj + 1]; ++k) {
            r_cols[r_cur[c_rows[k]]++] = aj;
        }
    }
    free(r_cur);

    int n_light = 0, n_heavy = 0;
    for (int r = 0; r < m_act; ++r) {
        if (r_ptr[r + 1] - r_ptr[r] <= 256) light_rows[n_light++] = r;
        else heavy_rows[n_heavy++] = r;
    }

    uint64_t rng_s = 0x243f6a8885a308d3ULL ^ ((uint64_t)n_act << 17) ^ (uint64_t)m_act;
    for (int j = 0; j < n_act; ++j) {
        rng_s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = rng_s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        Y[j] = z ^ (z >> 31);
    }

    gpu_cu_stream_t stream = NULL;
    gpu_cu_ptr_t d_r_ptr = 0, d_r_cols = 0, d_c_ptr = 0, d_c_rows = 0;
    gpu_cu_ptr_t d_light_rows = 0, d_heavy_rows = 0;
    gpu_cu_ptr_t d_V0 = 0, d_X = 0, d_P = 0, d_tmp_m = 0;
    gpu_cu_ptr_t d_buf[4] = {0, 0, 0, 0};
    gpu_cu_ptr_t d_inner_out = 0, d_mat4 = 0;
    uint64_t *h_inner = NULL, *h_mat4 = NULL;

    int gpu_err = 0;
    if (g_gpu.cuStreamCreate(&stream, 0) != 0 ||
        g_gpu.cuMemAlloc(&d_r_ptr, (size_t)(m_act + 1) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_r_cols, (act_nnz > 0 ? act_nnz : 1ULL) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_c_ptr, (size_t)(n_act + 1) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_c_rows, (act_nnz > 0 ? act_nnz : 1ULL) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_light_rows, (size_t)(n_light > 0 ? n_light : 1) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_heavy_rows, (size_t)(n_heavy > 0 ? n_heavy : 1) * 4ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_V0, (size_t)n_act * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_X, (size_t)n_act * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_P, (size_t)n_act * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_tmp_m, (size_t)m_act * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_buf[0], (size_t)n_act * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_buf[1], (size_t)n_act * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_buf[2], (size_t)n_act * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_buf[3], (size_t)n_act * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_inner_out, 192ULL * 8ULL) != 0 ||
        g_gpu.cuMemAlloc(&d_mat4, 256ULL * 8ULL) != 0 ||
        g_gpu.cuMemAllocHost((void **)&h_inner, 192ULL * 8ULL) != 0 ||
        g_gpu.cuMemAllocHost((void **)&h_mat4, 256ULL * 8ULL) != 0) {
        gpu_err = 1;
    }

    gpu_cu_ptr_t d_V = d_buf[0], d_Vm1 = d_buf[1], d_Vm2 = d_buf[2], d_Vnext = d_buf[3];
    if (!gpu_err) {
        if (g_gpu.cuMemcpyHtoDAsync(d_r_ptr, r_ptr, (size_t)(m_act + 1) * 4ULL, stream) != 0 ||
            g_gpu.cuMemcpyHtoDAsync(d_r_cols, r_cols, (act_nnz > 0 ? act_nnz : 1ULL) * 4ULL, stream) != 0 ||
            g_gpu.cuMemcpyHtoDAsync(d_c_ptr, c_ptr, (size_t)(n_act + 1) * 4ULL, stream) != 0 ||
            g_gpu.cuMemcpyHtoDAsync(d_c_rows, c_rows, (act_nnz > 0 ? act_nnz : 1ULL) * 4ULL, stream) != 0 ||
            (n_light > 0 && g_gpu.cuMemcpyHtoDAsync(d_light_rows, light_rows, (size_t)n_light * 4ULL, stream) != 0) ||
            (n_heavy > 0 && g_gpu.cuMemcpyHtoDAsync(d_heavy_rows, heavy_rows, (size_t)n_heavy * 4ULL, stream) != 0) ||
            g_gpu.cuMemcpyHtoDAsync(d_P, Y, (size_t)n_act * 8ULL, stream) != 0 ||
            g_gpu.cuMemsetD32Async(d_X, 0U, (size_t)n_act * 2ULL, stream) != 0 ||
            g_gpu.cuMemsetD32Async(d_Vm1, 0U, (size_t)n_act * 2ULL, stream) != 0 ||
            g_gpu.cuMemsetD32Async(d_Vm2, 0U, (size_t)n_act * 2ULL, stream) != 0) {
            gpu_err = 1;
        }
    }

    /* Initial V = V0 = B^T * B * Y (d_P initially holds Y) */
    if (!gpu_err) {
        if (gf2_gpu_launch_spmv_BtB(
                stream, n_light, n_heavy, n_act,
                d_light_rows, d_heavy_rows, d_r_ptr, d_r_cols, d_c_ptr, d_c_rows,
                d_P, d_tmp_m, d_V) != 0) {
            gpu_err = 1;
        } else {
            void *p_cp[] = {&d_V, &d_V0, &n_act};
            unsigned int gx_cp = (unsigned int)((n_act + 255) / 256);
            if (g_gpu.cuLaunchKernel(g_gpu_la.fn_copy64, gx_cp, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_cp, NULL) != 0) {
                gpu_err = 1;
            }
        }
    }

    int iters = 0;
    if (!gpu_err) {
        uint64_t W_m1[64], W_m2[64], T_m1[64], U_m1[64];
        memset(W_m1, 0, sizeof(W_m1));
        memset(W_m2, 0, sizeof(W_m2));
        memset(T_m1, 0, sizeof(T_m1));
        memset(U_m1, 0, sizeof(U_m1));
        uint64_t S = ~0ULL;
        uint64_t S_m1 = 0ULL;
        uint64_t I64[64];
        for (int r = 0; r < 64; ++r) I64[r] = 1ULL << r;

        int max_it = (m_act / 32) + 128;
        unsigned int gx_n = (unsigned int)((n_act + 255) / 256);
        if (gx_n > 512U) gx_n = 512U;

        for (int it = 0; it < max_it; ++it) {
            iters = it;
            if (gf2_gpu_launch_spmv_BtB(
                    stream, n_light, n_heavy, n_act,
                    d_light_rows, d_heavy_rows, d_r_ptr, d_r_cols, d_c_ptr, d_c_rows,
                    d_V, d_tmp_m, d_P) != 0) {
                gpu_err = 1; break;
            }
            if (g_gpu.cuMemsetD32Async(d_inner_out, 0U, 384ULL, stream) != 0) {
                gpu_err = 1; break;
            }
            void *p_in[] = {&n_act, &d_V, &d_P, &d_V0, &d_inner_out};
            if (g_gpu.cuLaunchKernel(g_gpu_la.fn_inner3, 168U, 1U, 1U, 256U, 1U, 1U, 0U, stream, p_in, NULL) != 0 ||
                g_gpu.cuMemcpyDtoHAsync(h_inner, d_inner_out, 192ULL * 8ULL, stream) != 0 ||
                g_gpu.cuStreamSynchronize(stream) != 0) {
                gpu_err = 1; break;
            }

            const uint64_t *T = h_inner;
            const uint64_t *VT_V0 = h_inner + 64;
            const uint64_t *U = h_inner + 128;

            uint64_t W[64];
            uint64_t S_new = gf2_winv_sym(T, S, W);
            if (S_new == 0ULL) break;
            S = S_new;

            uint64_t *C_step = h_mat4;
            uint64_t *D = h_mat4 + 64;
            uint64_t *E = h_mat4 + 128;
            uint64_t *F = h_mat4 + 192;

            gf2_mul64(W, VT_V0, C_step);

            uint64_t US_T[64];
            for (int r = 0; r < 64; ++r) US_T[r] = (U[r] & S) ^ T[r];
            gf2_mul64(W, US_T, D);
            for (int r = 0; r < 64; ++r) D[r] ^= I64[r];

            uint64_t TS[64];
            gf2_mask_cols64(T, S, TS);
            gf2_mul64(W_m1, TS, E);

            uint64_t TW[64], I_TW[64], USm1[64], F_mid[64];
            gf2_mul64(T_m1, W_m1, TW);
            for (int r = 0; r < 64; ++r) I_TW[r] = I64[r] ^ TW[r];
            for (int r = 0; r < 64; ++r) USm1[r] = ((U_m1[r] & S_m1) ^ T_m1[r]) & S;
            gf2_mul64(I_TW, USm1, F_mid);
            gf2_mul64(W_m2, F_mid, F);

            void *p_up[] = {&n_act, &d_mat4, &S, &d_V, &d_Vm1, &d_Vm2, &d_P, &d_X, &d_Vnext};
            if (g_gpu.cuMemcpyHtoDAsync(d_mat4, h_mat4, 256ULL * 8ULL, stream) != 0 ||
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
            S_m1 = S;
            memcpy(T_m1, T, sizeof(T_m1));
            memcpy(U_m1, U, sizeof(U_m1));
        }
    }

    if (!gpu_err) {
        if (g_gpu.cuMemcpyDtoHAsync(X, d_X, (size_t)n_act * 8ULL, stream) != 0 ||
            g_gpu.cuMemcpyDtoHAsync(V, d_V, (size_t)n_act * 8ULL, stream) != 0 ||
            g_gpu.cuStreamSynchronize(stream) != 0) {
            gpu_err = 1;
        }
    }

    if (stream) g_gpu.cuStreamSynchronize(stream);
    if (d_r_ptr) g_gpu.cuMemFree(d_r_ptr);
    if (d_r_cols) g_gpu.cuMemFree(d_r_cols);
    if (d_c_ptr) g_gpu.cuMemFree(d_c_ptr);
    if (d_c_rows) g_gpu.cuMemFree(d_c_rows);
    if (d_light_rows) g_gpu.cuMemFree(d_light_rows);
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
    free(light_rows);
    free(heavy_rows);

    if (gpu_err) {
        free(r_ptr); free(r_cols);
        free(Y); free(X); free(V); free(BZ_lo); free(BZ_hi);
        return -1;
    }

    int thr = omp_get_max_threads();
    if (thr > 8) thr = 8;
    if (thr < 1) thr = 1;

    /* Final 128-column projection on Z = [X ^ Y | V] via host CSR BZ = B * Z */
    for (int j = 0; j < n_act; ++j) X[j] ^= Y[j];
    #pragma omp parallel for schedule(static) num_threads(thr) if(m_act >= 512 && thr > 1)
    for (int r = 0; r < m_act; ++r) {
        int32_t p0 = r_ptr[r];
        int32_t p1 = r_ptr[r + 1];
        uint64_t lo = 0ULL, hi = 0ULL;
        for (int32_t k = p0; k < p1; ++k) {
            int32_t aj = r_cols[k];
            lo ^= X[aj];
            hi ^= V[aj];
        }
        BZ_lo[r] = lo;
        BZ_hi[r] = hi;
    }
    free(r_ptr);
    free(r_cols);
    free(Y);

    int piv_cols[128], piv_rows[128], is_piv[128];
    memset(is_piv, 0, sizeof(is_piv));
    int n_piv128 = 0, r_piv = 0;
    for (int col = 0; col < 128 && r_piv < m_act; ++col) {
        int w_hi = (col >= 64);
        uint64_t mask = 1ULL << (col & 63);
        int found = -1;
        for (int r = r_piv; r < m_act; ++r) {
            uint64_t wd = w_hi ? BZ_hi[r] : BZ_lo[r];
            if (wd & mask) { found = r; break; }
        }
        if (found < 0) continue;
        if (found != r_piv) {
            uint64_t tl = BZ_lo[r_piv]; BZ_lo[r_piv] = BZ_lo[found]; BZ_lo[found] = tl;
            uint64_t th = BZ_hi[r_piv]; BZ_hi[r_piv] = BZ_hi[found]; BZ_hi[found] = th;
        }
        uint64_t pl = BZ_lo[r_piv];
        uint64_t ph = BZ_hi[r_piv];
        for (int r = 0; r < m_act; ++r) {
            if (r == r_piv) continue;
            uint64_t wd = w_hi ? BZ_hi[r] : BZ_lo[r];
            if (wd & mask) {
                BZ_lo[r] ^= pl;
                BZ_hi[r] ^= ph;
            }
        }
        piv_cols[n_piv128] = col;
        piv_rows[n_piv128] = r_piv;
        is_piv[col] = 1;
        ++n_piv128;
        ++r_piv;
    }

    uint64_t nv_lo[64], nv_hi[64];
    int free_cnt = 0;
    for (int fc = 0; fc < 128 && free_cnt < 64; ++fc) {
        if (is_piv[fc]) continue;
        uint64_t lo = (fc < 64) ? (1ULL << fc) : 0ULL;
        uint64_t hi = (fc >= 64) ? (1ULL << (fc - 64)) : 0ULL;
        int fc_hi = (fc >= 64);
        uint64_t fmask = 1ULL << (fc & 63);
        for (int pi = 0; pi < n_piv128; ++pi) {
            int rr = piv_rows[pi];
            int pc = piv_cols[pi];
            uint64_t wd = fc_hi ? BZ_hi[rr] : BZ_lo[rr];
            if (wd & fmask) {
                if (pc < 64) lo |= (1ULL << pc);
                else hi |= (1ULL << (pc - 64));
            }
        }
        nv_lo[free_cnt] = lo;
        nv_hi[free_cnt] = hi;
        ++free_cnt;
    }
    free(BZ_lo);
    free(BZ_hi);

    uint64_t lut_L[8][256], lut_H[8][256];
    for (int b = 0; b < 8; ++b) {
        lut_L[b][0] = 0ULL;
        lut_H[b][0] = 0ULL;
        for (int mask = 1; mask < 256; ++mask) {
            int lsb = __builtin_ctz((unsigned int)mask);
            int prev = mask ^ (1 << lsb);
            uint64_t col_lo_bit = 0ULL, col_hi_bit = 0ULL;
            int bit_lo = b * 8 + lsb;
            uint64_t m_lo = 1ULL << (bit_lo & 63);
            for (int f = 0; f < free_cnt; ++f) {
                if (nv_lo[f] & m_lo) col_lo_bit |= (1ULL << f);
                if (nv_hi[f] & m_lo) col_hi_bit |= (1ULL << f);
            }
            lut_L[b][mask] = lut_L[b][prev] ^ col_lo_bit;
            lut_H[b][mask] = lut_H[b][prev] ^ col_hi_bit;
        }
    }
    #pragma omp parallel for schedule(static) num_threads(thr) if(n_act >= 4096 && thr > 1)
    for (int j = 0; j < n_act; ++j) {
        uint64_t xj = X[j], vj = V[j], acc = 0ULL;
        for (int b = 0; b < 8; ++b) {
            int sh = b * 8;
            acc ^= lut_L[b][(xj >> sh) & 255ULL];
            acc ^= lut_H[b][(vj >> sh) & 255ULL];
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

