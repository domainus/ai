#ifndef C_GF2_LANCZOS_H
#define C_GF2_LANCZOS_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>

/*
 * Shared C99 + OpenMP Sparse GF(2) Solver:
 *   1) Exact mod-2 normalization of CSC columns
 *   2) Iterative Sparse SGE: O(1)-lookup rxor singleton pruning + bounded weight-2 merging
 *   3) Fast Dense Gauss (when m_act < 2048 && n_act < 1800) OR
 *      64-bit Montgomery Block Lanczos on A = B^T B + exact 128-col final projection
 *   4) Merge-tree expansion + exact original-matrix B*x == 0 verification
 *
 * Matrix convention: B has size n_rows x n_cols stored as CSC:
 *   column j in [0, n_cols) has row indices col_rows[col_ptr[j] .. col_ptr[j+1] - 1].
 * Finds up to 64 linearly independent non-zero vectors x in F_2^{n_cols} with B * x == 0.
 * Output `out_vecs[j]` holds bit k (0 <= k < n_vecs) = entry j of nullspace vector k.
 */

typedef struct {
    int n_rows_orig;
    int n_cols_orig;
    int m_act;
    int n_act;
    int n_merges;
    int n_vecs;
    int used_lanczos;
    int lanczos_iters;
    double t_sge_ms;
    double t_solve_ms;
} GF2Stats;

static inline int gf2_cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a;
    int32_t y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

static inline void gf2_mul64(const uint64_t A[64], const uint64_t B[64], uint64_t C[64]) {
    uint64_t tmp[64];
    for (int r = 0; r < 64; ++r) {
        uint64_t a = A[r];
        uint64_t acc = 0ULL;
        while (a) {
            int k = __builtin_ctzll(a);
            a &= a - 1ULL;
            acc ^= B[k];
        }
        tmp[r] = acc;
    }
    memcpy(C, tmp, 64 * sizeof(uint64_t));
}

static void gf2_mask_cols64(const uint64_t M[64], uint64_t S, uint64_t out[64]) {
    for (int r = 0; r < 64; ++r) out[r] = M[r] & S;
}

static uint64_t gf2_winv_sym(const uint64_t T[64], uint64_t S_prev, uint64_t W[64]) {
    uint64_t M[64];
    memcpy(M, T, 64 * sizeof(uint64_t));
    for (int r = 0; r < 64; ++r) W[r] = 1ULL << r;

    int cands[64];
    int nc = 0;
    for (int j = 0; j < 64; ++j) {
        if (((S_prev >> j) & 1ULL) == 0ULL) cands[nc++] = j;
    }
    for (int j = 0; j < 64; ++j) {
        if (((S_prev >> j) & 1ULL) != 0ULL) cands[nc++] = j;
    }

    uint64_t S = 0ULL;
    for (int idx = 0; idx < 64; ++idx) {
        int j = cands[idx];
        if ((S >> j) & 1ULL) continue;
        if ((M[j] >> j) & 1ULL) {
            uint64_t mj = M[j];
            uint64_t wj = W[j];
            for (int k = 0; k < 64; ++k) {
                if (k != j && ((M[k] >> j) & 1ULL)) {
                    M[k] ^= mj;
                    W[k] ^= wj;
                }
            }
            S |= (1ULL << j);
        } else {
            int k_found = -1;
            for (int idx2 = 0; idx2 < 64; ++idx2) {
                int k = cands[idx2];
                if (k != j && (((S >> k) & 1ULL) == 0ULL) && ((M[k] >> j) & 1ULL)) {
                    k_found = k;
                    break;
                }
            }
            if (k_found >= 0) {
                int k = k_found;
                int d = (int)((M[k] >> k) & 1ULL);
                uint64_t rj_m = M[k] ^ (d ? M[j] : 0ULL);
                uint64_t wj_w = W[k] ^ (d ? W[j] : 0ULL);
                uint64_t rk_m = M[j];
                uint64_t wk_w = W[j];
                M[j] = rj_m; W[j] = wj_w;
                M[k] = rk_m; W[k] = wk_w;
                for (int r = 0; r < 64; ++r) {
                    if (r == j || r == k) continue;
                    if ((M[r] >> j) & 1ULL) {
                        M[r] ^= rj_m;
                        W[r] ^= wj_w;
                    }
                    if ((M[r] >> k) & 1ULL) {
                        M[r] ^= rk_m;
                        W[r] ^= wk_w;
                    }
                }
                S |= (1ULL << j) | (1ULL << k);
            }
        }
    }
    for (int r = 0; r < 64; ++r) {
        if (((S >> r) & 1ULL) == 0ULL) W[r] = 0ULL;
        else W[r] &= S;
    }
    return S;
}

static void gf2_inner64_omp(const uint64_t *U, const uint64_t *V, int n, int thr, uint64_t C[64]) {
    memset(C, 0, 64 * sizeof(uint64_t));
    if (n <= 0) return;
    uint64_t *loc = (uint64_t *)calloc((size_t)thr * 64ULL, sizeof(uint64_t));
    if (!loc) {
        for (int j = 0; j < n; ++j) {
            uint64_t u = U[j];
            uint64_t v = V[j];
            while (u) {
                int b = __builtin_ctzll(u);
                u &= u - 1ULL;
                C[b] ^= v;
            }
        }
        return;
    }
    #pragma omp parallel num_threads(thr) if(n >= 1024 && thr > 1)
    {
        int tid = omp_get_thread_num();
        uint64_t *myC = &loc[(size_t)tid * 64ULL];
        #pragma omp for schedule(static)
        for (int j = 0; j < n; ++j) {
            uint64_t u = U[j];
            uint64_t v = V[j];
            while (u) {
                int b = __builtin_ctzll(u);
                u &= u - 1ULL;
                myC[b] ^= v;
            }
        }
    }
    for (int t = 0; t < thr; ++t) {
        const uint64_t *tC = &loc[(size_t)t * 64ULL];
        for (int r = 0; r < 64; ++r) C[r] ^= tC[r];
    }
    free(loc);
}

static void gf2_spmv_BtB_omp(
    int m_act,
    int n_act,
    const int32_t *row_ptr,
    const int32_t *row_cols,
    const int32_t *col_ptr,
    const int32_t *col_rows,
    const uint64_t *V,
    uint64_t *tmp_m,
    uint64_t *out_n,
    int thr
) {
    #pragma omp parallel for schedule(static) num_threads(thr) if(m_act >= 512 && thr > 1)
    for (int r = 0; r < m_act; ++r) {
        int32_t p0 = row_ptr[r];
        int32_t p1 = row_ptr[r + 1];
        uint64_t acc = 0ULL;
        for (int32_t k = p0; k < p1; ++k) {
            acc ^= V[row_cols[k]];
        }
        tmp_m[r] = acc;
    }
    #pragma omp parallel for schedule(static) num_threads(thr) if(n_act >= 512 && thr > 1)
    for (int c = 0; c < n_act; ++c) {
        int32_t p0 = col_ptr[c];
        int32_t p1 = col_ptr[c + 1];
        uint64_t acc = 0ULL;
        for (int32_t k = p0; k < p1; ++k) {
            acc ^= tmp_m[col_rows[k]];
        }
        out_n[c] = acc;
    }
}

/* Dense fallback for small active matrices (n_act < 1800 && m_act < 2048). Returns #vecs <= 64. */
static int gf2_dense_gauss_solve(
    int m_act,
    int n_act,
    const int32_t *c_ptr,
    const int32_t *c_rows,
    uint64_t *out_act
) {
    memset(out_act, 0, (size_t)n_act * sizeof(uint64_t));
    if (n_act < 1) return 0;
    size_t m_words = (m_act > 0) ? (size_t)((m_act + 63) / 64) : 1;
    size_t c_words = (size_t)((n_act + 63) / 64);
    uint64_t *M = (uint64_t *)calloc((size_t)n_act * m_words, sizeof(uint64_t));
    uint64_t *C = (uint64_t *)calloc((size_t)n_act * c_words, sizeof(uint64_t));
    if (!M || !C) {
        free(M); free(C);
        return -1;
    }
    for (int j = 0; j < n_act; ++j) {
        uint64_t *mr = &M[(size_t)j * m_words];
        for (int32_t k = c_ptr[j]; k < c_ptr[j + 1]; ++k) {
            int r = c_rows[k];
            mr[r >> 6] |= (1ULL << (r & 63));
        }
        C[(size_t)j * c_words + (size_t)(j >> 6)] |= (1ULL << (j & 63));
    }

    int n_piv = 0;
    for (int r = 0; r < m_act && n_piv < n_act; ++r) {
        size_t w = (size_t)(r >> 6);
        uint64_t mask = 1ULL << (r & 63);
        int piv = -1;
        for (int j = n_piv; j < n_act; ++j) {
            if (M[(size_t)j * m_words + w] & mask) {
                piv = j;
                break;
            }
        }
        if (piv < 0) continue;
        if (piv != n_piv) {
            uint64_t *m1 = &M[(size_t)n_piv * m_words];
            uint64_t *m2 = &M[(size_t)piv * m_words];
            for (size_t u = w; u < m_words; ++u) {
                uint64_t t = m1[u]; m1[u] = m2[u]; m2[u] = t;
            }
            uint64_t *c1 = &C[(size_t)n_piv * c_words];
            uint64_t *c2 = &C[(size_t)piv * c_words];
            for (size_t u = 0; u < c_words; ++u) {
                uint64_t t = c1[u]; c1[u] = c2[u]; c2[u] = t;
            }
        }
        const uint64_t *mpiv = &M[(size_t)n_piv * m_words];
        const uint64_t *cpiv = &C[(size_t)n_piv * c_words];
        for (int j = n_piv + 1; j < n_act; ++j) {
            if (M[(size_t)j * m_words + w] & mask) {
                uint64_t *mr = &M[(size_t)j * m_words];
                uint64_t *cr = &C[(size_t)j * c_words];
                for (size_t u = w; u < m_words; ++u) mr[u] ^= mpiv[u];
                for (size_t u = 0; u < c_words; ++u) cr[u] ^= cpiv[u];
            }
        }
        ++n_piv;
    }

    int nv = n_act - n_piv;
    if (nv > 64) nv = 64;
    for (int k = 0; k < nv; ++k) {
        const uint64_t *cr = &C[(size_t)(n_piv + k) * c_words];
        uint64_t bitk = 1ULL << k;
        for (size_t cw = 0; cw < c_words; ++cw) {
            uint64_t wd = cr[cw];
            while (wd) {
                int b = __builtin_ctzll(wd);
                wd &= wd - 1ULL;
                int j = (int)(cw * 64ULL + (size_t)b);
                if (j < n_act) out_act[j] |= bitk;
            }
        }
    }

    free(M);
    free(C);
    return nv;
}

typedef struct {
    int32_t parent;
    int32_t child;
} GF2Merge;

typedef struct {
    int32_t *rows;
    int32_t len;
    int32_t cap;
} GF2ColBuf;

/*
 * Main entry point: solves B * x == 0 over GF(2).
 * Returns number of valid independent non-zero kernel vectors (0..64), or < 0 on OOM/error.
 */
static int gf2_lanczos_solve(
    int n_rows,
    int n_cols,
    const int32_t *col_ptr,
    const int32_t *col_rows,
    int n_threads,
    uint64_t *out_vecs,
    GF2Stats *stats_out
) {
    GF2Stats st;
    memset(&st, 0, sizeof(st));
    st.n_rows_orig = n_rows;
    st.n_cols_orig = n_cols;

    if (out_vecs && n_cols > 0) memset(out_vecs, 0, (size_t)n_cols * sizeof(uint64_t));
    if (n_rows <= 0 || n_cols <= 0 || !col_ptr || !col_rows || !out_vecs) {
        if (stats_out) *stats_out = st;
        return 0;
    }

    double t_sge0 = omp_get_wtime();

    int thr = n_threads;
    if (thr <= 0) thr = omp_get_max_threads();
    if (thr > 8) thr = 8;
    if (thr < 1) thr = 1;

    /* 1. Copy & mod-2 normalize each column (sorted unique row indices) */
    GF2ColBuf *cols = (GF2ColBuf *)calloc((size_t)n_cols, sizeof(GF2ColBuf));
    int32_t *c_active = (int32_t *)malloc((size_t)n_cols * sizeof(int32_t));
    int32_t *rdeg = (int32_t *)calloc((size_t)n_rows, sizeof(int32_t));
    int32_t *rxor = (int32_t *)calloc((size_t)n_rows, sizeof(int32_t));
    if (!cols || !c_active || !rdeg || !rxor) {
        free(cols); free(c_active); free(rdeg); free(rxor);
        return -1;
    }

    int alloc_err = 0;
    int32_t *zero_cols = (int32_t *)malloc(64 * sizeof(int32_t));
    int n_zero_cols = 0;

    for (int j = 0; j < n_cols; ++j) {
        int32_t p0 = col_ptr[j];
        int32_t p1 = col_ptr[j + 1];
        int32_t raw_len = p1 - p0;
        if (raw_len > 0) {
            int32_t *buf = (int32_t *)malloc((size_t)raw_len * sizeof(int32_t));
            if (!buf) { alloc_err = 1; break; }
            int32_t valid = 0;
            for (int32_t k = p0; k < p1; ++k) {
                int32_t r = col_rows[k];
                if (r >= 0 && r < n_rows) buf[valid++] = r;
            }
            if (valid > 1) qsort(buf, (size_t)valid, sizeof(int32_t), gf2_cmp_i32);
            /* Mod-2 cancel pairs */
            int32_t ulen = 0;
            for (int32_t k = 0; k < valid; ) {
                int32_t r = buf[k];
                int32_t k2 = k + 1;
                while (k2 < valid && buf[k2] == r) ++k2;
                if ((k2 - k) & 1) buf[ulen++] = r;
                k = k2;
            }
            if (ulen > 0) {
                cols[j].rows = buf;
                cols[j].len = ulen;
                cols[j].cap = raw_len;
                c_active[j] = 1;
                for (int32_t k = 0; k < ulen; ++k) {
                    int32_t r = buf[k];
                    rdeg[r]++;
                    rxor[r] ^= j;
                }
            } else {
                free(buf);
                c_active[j] = 0;
                if (n_zero_cols < 64) zero_cols[n_zero_cols++] = j;
            }
        } else {
            c_active[j] = 0;
            if (n_zero_cols < 64) zero_cols[n_zero_cols++] = j;
        }
    }

    if (alloc_err) {
        for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
        free(cols); free(c_active); free(rdeg); free(rxor); free(zero_cols);
        return -1;
    }

    /* 2. SGE: O(1) singleton pruning + bounded weight-2 merge passes */
    int32_t *s_queue = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    int32_t *w2_c1 = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    int32_t *w2_c2 = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    int32_t *w2_rows = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    GF2Merge *merges = (GF2Merge *)malloc((size_t)n_cols * sizeof(GF2Merge));
    int32_t *sym_tmp = (int32_t *)malloc(256 * sizeof(int32_t));
    int sym_cap = 256;
    int n_merges = 0;

    if (!s_queue || !w2_c1 || !w2_c2 || !w2_rows || !merges || !sym_tmp) {
        for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
        free(cols); free(c_active); free(rdeg); free(rxor); free(zero_cols);
        free(s_queue); free(w2_c1); free(w2_c2); free(w2_rows); free(merges); free(sym_tmp);
        return -1;
    }

    int sq_head = 0, sq_tail = 0;
    for (int r = 0; r < n_rows; ++r) {
        if (rdeg[r] == 1) s_queue[sq_tail++] = r;
    }

    for (int pass = 0; pass < 8; ++pass) {
        /* Singleton cascade */
        while (sq_head < sq_tail) {
            int32_t r0 = s_queue[sq_head++];
            if (rdeg[r0] != 1) continue;
            int32_t c = rxor[r0];
            if (c < 0 || c >= n_cols || !c_active[c]) continue;
            c_active[c] = 0;
            for (int32_t k = 0; k < cols[c].len; ++k) {
                int32_t rr = cols[c].rows[k];
                rdeg[rr]--;
                rxor[rr] ^= c;
                if (rdeg[rr] == 1) s_queue[sq_tail++] = rr;
            }
            free(cols[c].rows);
            cols[c].rows = NULL;
            cols[c].len = 0;
        }
        sq_head = 0; sq_tail = 0;

        /* Identify weight-2 rows via single O(nnz) scan */
        int n_w2 = 0;
        for (int j = 0; j < n_cols; ++j) {
            if (!c_active[j]) continue;
            for (int32_t k = 0; k < cols[j].len; ++k) {
                int32_t r = cols[j].rows[k];
                if (rdeg[r] == 2) {
                    w2_c1[r] = -1;
                    w2_c2[r] = -1;
                }
            }
        }
        for (int j = 0; j < n_cols; ++j) {
            if (!c_active[j]) continue;
            for (int32_t k = 0; k < cols[j].len; ++k) {
                int32_t r = cols[j].rows[k];
                if (rdeg[r] == 2) {
                    if (w2_c1[r] < 0) {
                        w2_c1[r] = j;
                    } else if (w2_c2[r] < 0 && w2_c1[r] != j) {
                        w2_c2[r] = j;
                        w2_rows[n_w2++] = r;
                    }
                }
            }
        }
        if (n_w2 == 0) break;

        int merged_this_pass = 0;
        const int max_merge_wt = 72;
        for (int wi = 0; wi < n_w2; ++wi) {
            int32_t r = w2_rows[wi];
            if (rdeg[r] != 2) continue;
            int32_t c1 = w2_c1[r];
            int32_t c2 = w2_c2[r];
            if (!c_active[c1] || !c_active[c2] || c1 == c2) continue;
            if (cols[c1].len + cols[c2].len > max_merge_wt) continue;
            /* Keep c1 active, merge c2 into c1 (x[c1] == x[c2]) */
            int32_t dst = c1, src = c2;
            if (cols[src].len < cols[dst].len) {
                dst = c1; src = c2;
            }
            int32_t need = cols[dst].len + cols[src].len;
            if (need > sym_cap) {
                sym_cap = need * 2;
                int32_t *nt = (int32_t *)realloc(sym_tmp, (size_t)sym_cap * sizeof(int32_t));
                if (!nt) { alloc_err = 1; break; }
                sym_tmp = nt;
            }
            /* Unregister dst & src */
            for (int32_t k = 0; k < cols[dst].len; ++k) {
                int32_t rr = cols[dst].rows[k];
                rdeg[rr]--; rxor[rr] ^= dst;
            }
            for (int32_t k = 0; k < cols[src].len; ++k) {
                int32_t rr = cols[src].rows[k];
                rdeg[rr]--; rxor[rr] ^= src;
            }
            /* Symmetric difference of sorted arrays */
            int32_t i1 = 0, i2 = 0, out_l = 0;
            while (i1 < cols[dst].len && i2 < cols[src].len) {
                int32_t a = cols[dst].rows[i1];
                int32_t b = cols[src].rows[i2];
                if (a < b) { sym_tmp[out_l++] = a; ++i1; }
                else if (b < a) { sym_tmp[out_l++] = b; ++i2; }
                else { ++i1; ++i2; }
            }
            while (i1 < cols[dst].len) sym_tmp[out_l++] = cols[dst].rows[i1++];
            while (i2 < cols[src].len) sym_tmp[out_l++] = cols[src].rows[i2++];

            merges[n_merges].parent = dst;
            merges[n_merges].child = src;
            ++n_merges;
            ++merged_this_pass;

            c_active[src] = 0;
            free(cols[src].rows);
            cols[src].rows = NULL;
            cols[src].len = 0;

            if (out_l == 0) {
                /* Exact zero-column dependency! */
                c_active[dst] = 0;
                free(cols[dst].rows);
                cols[dst].rows = NULL;
                cols[dst].len = 0;
                if (n_zero_cols < 64) zero_cols[n_zero_cols++] = dst;
            } else {
                if (out_l > cols[dst].cap) {
                    int32_t ncap = out_l * 2;
                    int32_t *nb = (int32_t *)realloc(cols[dst].rows, (size_t)ncap * sizeof(int32_t));
                    if (!nb) { alloc_err = 1; break; }
                    cols[dst].rows = nb;
                    cols[dst].cap = ncap;
                }
                memcpy(cols[dst].rows, sym_tmp, (size_t)out_l * sizeof(int32_t));
                cols[dst].len = out_l;
                for (int32_t k = 0; k < out_l; ++k) {
                    int32_t rr = sym_tmp[k];
                    rdeg[rr]++;
                    rxor[rr] ^= dst;
                    if (rdeg[rr] == 1) s_queue[sq_tail++] = rr;
                }
            }
        }
        if (alloc_err) break;
        if (!merged_this_pass && sq_head >= sq_tail) break;
    }

    free(sym_tmp);
    free(s_queue); free(w2_c1); free(w2_c2); free(w2_rows);
    free(rxor);

    if (alloc_err) {
        for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
        free(cols); free(c_active); free(rdeg); free(zero_cols); free(merges);
        return -1;
    }

    /* 3. Compress active rows & active columns */
    int32_t *row_map = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    int32_t *act_col_to_orig = (int32_t *)malloc((size_t)n_cols * sizeof(int32_t));
    if (!row_map || !act_col_to_orig) {
        for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
        free(cols); free(c_active); free(rdeg); free(zero_cols); free(merges);
        free(row_map); free(act_col_to_orig);
        return -1;
    }

    int m_act = 0;
    for (int r = 0; r < n_rows; ++r) {
        if (rdeg[r] > 0) row_map[r] = m_act++;
        else row_map[r] = -1;
    }
    free(rdeg);

    int n_act = 0;
    size_t act_nnz = 0;
    for (int j = 0; j < n_cols; ++j) {
        if (c_active[j] && cols[j].len > 0) {
            act_col_to_orig[n_act++] = j;
            act_nnz += (size_t)cols[j].len;
        }
    }
    free(c_active);

    st.m_act = m_act;
    st.n_act = n_act;
    st.n_merges = n_merges;
    double t_sge1 = omp_get_wtime();
    st.t_sge_ms = (t_sge1 - t_sge0) * 1000.0;

    uint64_t *out_act = n_act > 0 ? (uint64_t *)calloc((size_t)n_act, sizeof(uint64_t)) : NULL;
    int nv_act = 0;

    if (n_act > 0 && out_act) {
        int32_t *c_ptr = (int32_t *)malloc((size_t)(n_act + 1) * sizeof(int32_t));
        int32_t *c_rows = (int32_t *)malloc((act_nnz > 0 ? act_nnz : 1) * sizeof(int32_t));
        if (!c_ptr || !c_rows) {
            alloc_err = 1;
        } else {
            size_t pos = 0;
            for (int aj = 0; aj < n_act; ++aj) {
                c_ptr[aj] = (int32_t)pos;
                int oj = act_col_to_orig[aj];
                for (int32_t k = 0; k < cols[oj].len; ++k) {
                    c_rows[pos++] = row_map[cols[oj].rows[k]];
                }
            }
            c_ptr[n_act] = (int32_t)pos;
        }

        /* Free SGE column arrays now */
        for (int j = 0; j < n_cols; ++j) {
            free(cols[j].rows);
            cols[j].rows = NULL;
        }
        free(cols);
        free(row_map);

        if (!alloc_err) {
            if (n_act < 1800 && m_act < 2048) {
                st.used_lanczos = 0;
                nv_act = gf2_dense_gauss_solve(m_act, n_act, c_ptr, c_rows, out_act);
                if (nv_act < 0) alloc_err = 1;
            } else {
                st.used_lanczos = 1;
                /* Build CSR by row for race-free OpenMP SpMV */
                int32_t *r_ptr = (int32_t *)calloc((size_t)(m_act + 1), sizeof(int32_t));
                int32_t *r_cols = (int32_t *)malloc((act_nnz > 0 ? act_nnz : 1) * sizeof(int32_t));
                int32_t *r_cur = (int32_t *)malloc((size_t)(m_act > 0 ? m_act : 1) * sizeof(int32_t));
                if (!r_ptr || !r_cols || !r_cur) {
                    alloc_err = 1;
                } else {
                    for (size_t k = 0; k < act_nnz; ++k) r_ptr[c_rows[k] + 1]++;
                    for (int r = 0; r < m_act; ++r) r_ptr[r + 1] += r_ptr[r];
                    memcpy(r_cur, r_ptr, (size_t)m_act * sizeof(int32_t));
                    for (int aj = 0; aj < n_act; ++aj) {
                        for (int32_t k = c_ptr[aj]; k < c_ptr[aj + 1]; ++k) {
                            int32_t rr = c_rows[k];
                            r_cols[r_cur[rr]++] = aj;
                        }
                    }
                    free(r_cur);
                    r_cur = NULL;

                    /* Allocate Montgomery Block Lanczos workspaces */
                    uint64_t *Y = (uint64_t *)malloc((size_t)n_act * sizeof(uint64_t));
                    uint64_t *V = (uint64_t *)malloc((size_t)n_act * sizeof(uint64_t));
                    uint64_t *V0 = (uint64_t *)malloc((size_t)n_act * sizeof(uint64_t));
                    uint64_t *X = (uint64_t *)calloc((size_t)n_act, sizeof(uint64_t));
                    uint64_t *V_m1 = (uint64_t *)calloc((size_t)n_act, sizeof(uint64_t));
                    uint64_t *V_m2 = (uint64_t *)calloc((size_t)n_act, sizeof(uint64_t));
                    uint64_t *P = (uint64_t *)malloc((size_t)n_act * sizeof(uint64_t));
                    uint64_t *V_next = (uint64_t *)malloc((size_t)n_act * sizeof(uint64_t));
                    uint64_t *tmp_m = (uint64_t *)malloc((size_t)(m_act > 0 ? m_act : 1) * sizeof(uint64_t));

                    if (!Y || !V || !V0 || !X || !V_m1 || !V_m2 || !P || !V_next || !tmp_m) {
                        alloc_err = 1;
                    } else {
                        /* Deterministic splitmix64 initialization of Y */
                        uint64_t rng_s = 0x243f6a8885a308d3ULL ^ ((uint64_t)n_act << 17) ^ (uint64_t)m_act;
                        for (int j = 0; j < n_act; ++j) {
                            rng_s += 0x9e3779b97f4a7c15ULL;
                            uint64_t z = rng_s;
                            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                            Y[j] = z ^ (z >> 31);
                        }

                        gf2_spmv_BtB_omp(m_act, n_act, r_ptr, r_cols, c_ptr, c_rows, Y, tmp_m, V, thr);
                        memcpy(V0, V, (size_t)n_act * sizeof(uint64_t));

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
                        int iters = 0;
                        for (int it = 0; it < max_it; ++it) {
                            iters = it;
                            gf2_spmv_BtB_omp(m_act, n_act, r_ptr, r_cols, c_ptr, c_rows, V, tmp_m, P, thr);

                            uint64_t T[64], W[64], U[64], VT_V0[64], C_step[64];
                            gf2_inner64_omp(V, P, n_act, thr, T);
                            uint64_t S_new = gf2_winv_sym(T, S, W);
                            if (S_new == 0ULL) break;
                            S = S_new;

                            gf2_inner64_omp(P, P, n_act, thr, U);
                            gf2_inner64_omp(V, V0, n_act, thr, VT_V0);
                            gf2_mul64(W, VT_V0, C_step);

                            /* Accumulate X ^= V * C_step via 8-bit lookup table */
                            uint64_t lut_C[8][256];
                            for (int b = 0; b < 8; ++b) {
                                lut_C[b][0] = 0ULL;
                                for (int mask = 1; mask < 256; ++mask) {
                                    int lsb = __builtin_ctz((unsigned int)mask);
                                    lut_C[b][mask] = lut_C[b][mask ^ (1 << lsb)] ^ C_step[b * 8 + lsb];
                                }
                            }
                            #pragma omp parallel for schedule(static) num_threads(thr) if(n_act >= 1024 && thr > 1)
                            for (int j = 0; j < n_act; ++j) {
                                uint64_t v = V[j];
                                uint64_t acc = 0ULL;
                                for (int b = 0; b < 8; ++b) {
                                    acc ^= lut_C[b][(v >> (b * 8)) & 255ULL];
                                }
                                X[j] ^= acc;
                            }

                            /* D = I ^ W * (U * diag(S) ^ T) */
                            uint64_t US_T[64], D[64], E[64], F[64];
                            for (int r = 0; r < 64; ++r) US_T[r] = (U[r] & S) ^ T[r];
                            gf2_mul64(W, US_T, D);
                            for (int r = 0; r < 64; ++r) D[r] ^= I64[r];

                            /* E = W_{i-1} * (T * diag(S)) */
                            uint64_t TS[64];
                            gf2_mask_cols64(T, S, TS);
                            gf2_mul64(W_m1, TS, E);

                            /* F = W_{i-2} * (I ^ T_{i-1}*W_{i-1}) * ((U_{i-1}*diag(S_{i-1}) ^ T_{i-1}) * diag(S)) */
                            uint64_t TW[64], I_TW[64], USm1[64], F_mid[64];
                            gf2_mul64(T_m1, W_m1, TW);
                            for (int r = 0; r < 64; ++r) I_TW[r] = I64[r] ^ TW[r];
                            for (int r = 0; r < 64; ++r) USm1[r] = ((U_m1[r] & S_m1) ^ T_m1[r]) & S;
                            gf2_mul64(I_TW, USm1, F_mid);
                            gf2_mul64(W_m2, F_mid, F);

                            uint64_t lut_D[8][256], lut_E[8][256], lut_F[8][256];
                            for (int b = 0; b < 8; ++b) {
                                lut_D[b][0] = 0ULL; lut_E[b][0] = 0ULL; lut_F[b][0] = 0ULL;
                                for (int mask = 1; mask < 256; ++mask) {
                                    int lsb = __builtin_ctz((unsigned int)mask);
                                    int prev = mask ^ (1 << lsb);
                                    lut_D[b][mask] = lut_D[b][prev] ^ D[b * 8 + lsb];
                                    lut_E[b][mask] = lut_E[b][prev] ^ E[b * 8 + lsb];
                                    lut_F[b][mask] = lut_F[b][prev] ^ F[b * 8 + lsb];
                                }
                            }
                            #pragma omp parallel for schedule(static) num_threads(thr) if(n_act >= 1024 && thr > 1)
                            for (int j = 0; j < n_act; ++j) {
                                uint64_t vj = V[j];
                                uint64_t vm1 = V_m1[j];
                                uint64_t vm2 = V_m2[j];
                                uint64_t acc = P[j] & S;
                                for (int b = 0; b < 8; ++b) {
                                    int sh = b * 8;
                                    acc ^= lut_D[b][(vj >> sh) & 255ULL];
                                    acc ^= lut_E[b][(vm1 >> sh) & 255ULL];
                                    acc ^= lut_F[b][(vm2 >> sh) & 255ULL];
                                }
                                V_next[j] = acc;
                            }

                            /* Rotate buffers via pointer swap */
                            uint64_t *tmp_ptr = V_m2;
                            V_m2 = V_m1;
                            V_m1 = V;
                            V = V_next;
                            V_next = tmp_ptr;

                            memcpy(W_m2, W_m1, sizeof(W_m1));
                            memcpy(W_m1, W, sizeof(W));
                            S_m1 = S;
                            memcpy(T_m1, T, sizeof(T));
                            memcpy(U_m1, U, sizeof(U));
                        }
                        st.lanczos_iters = iters;

                        /* Form Z = [X ^ Y | V] (128 columns) and compute BZ = B * Z (m_act rows x 2 uint64 words) */
                        uint64_t *BZ_lo = (uint64_t *)calloc((size_t)(m_act > 0 ? m_act : 1), sizeof(uint64_t));
                        uint64_t *BZ_hi = (uint64_t *)calloc((size_t)(m_act > 0 ? m_act : 1), sizeof(uint64_t));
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

                        /* Gauss-Jordan on m_act x 128 matrix [BZ_lo | BZ_hi] */
                        int piv_cols[128];
                        int piv_rows[128];
                        int is_piv[128];
                        memset(is_piv, 0, sizeof(is_piv));
                        int n_piv128 = 0;
                        int r_piv = 0;
                        for (int col = 0; col < 128 && r_piv < m_act; ++col) {
                            int w_hi = col >= 64;
                            uint64_t mask = 1ULL << (col & 63);
                            int found = -1;
                            for (int r = r_piv; r < m_act; ++r) {
                                uint64_t wd = w_hi ? BZ_hi[r] : BZ_lo[r];
                                if (wd & mask) {
                                    found = r;
                                    break;
                                }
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

                        /* Extract up to 64 right-nullspace basis vectors of BZ -> transform Z * nv */
                        uint64_t nv_lo[64], nv_hi[64];
                        int free_cnt = 0;
                        for (int fc = 0; fc < 128 && free_cnt < 64; ++fc) {
                            if (is_piv[fc]) continue;
                            uint64_t lo = (fc < 64) ? (1ULL << fc) : 0ULL;
                            uint64_t hi = (fc >= 64) ? (1ULL << (fc - 64)) : 0ULL;
                            int fc_hi = fc >= 64;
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

                        /* Multiply Z (columns = X[j], V[j]) by nv_mat (cols = free_cnt bits) */
                        uint64_t lut_L[8][256], lut_H[8][256];
                        for (int b = 0; b < 8; ++b) {
                            lut_L[b][0] = 0ULL;
                            lut_H[b][0] = 0ULL;
                            for (int mask = 1; mask < 256; ++mask) {
                                int lsb = __builtin_ctz((unsigned int)mask);
                                int prev = mask ^ (1 << lsb);
                                /* Transposed dot: entry (row k, out_bit f) */
                                uint64_t col_lo_bit = 0ULL, col_hi_bit = 0ULL;
                                int bit_lo = b * 8 + lsb;
                                int bit_hi = 64 + bit_lo;
                                uint64_t m_lo = 1ULL << (bit_lo & 63);
                                for (int f = 0; f < free_cnt; ++f) {
                                    if (nv_lo[f] & m_lo) col_lo_bit |= (1ULL << f);
                                    if (nv_hi[f] & m_lo) col_hi_bit |= (1ULL << f);
                                }
                                (void)bit_hi;
                                lut_L[b][mask] = lut_L[b][prev] ^ col_lo_bit;
                                lut_H[b][mask] = lut_H[b][prev] ^ col_hi_bit;
                            }
                        }
                        for (int j = 0; j < n_act; ++j) {
                            uint64_t xj = X[j];
                            uint64_t vj = V[j];
                            uint64_t acc = 0ULL;
                            for (int b = 0; b < 8; ++b) {
                                int sh = b * 8;
                                acc ^= lut_L[b][(xj >> sh) & 255ULL];
                                acc ^= lut_H[b][(vj >> sh) & 255ULL];
                            }
                            out_act[j] = acc;
                        }
                        nv_act = free_cnt;
                        free(BZ_lo); free(BZ_hi);
                    }
                    free(Y); free(V); free(V0); free(X);
                    free(V_m1); free(V_m2); free(P); free(V_next); free(tmp_m);
                }
                free(r_ptr); free(r_cols); free(r_cur);
            }
        }
        free(c_ptr); free(c_rows);
    } else {
        for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
        free(cols);
        free(row_map);
    }

    if (alloc_err) {
        free(out_act);
        free(act_col_to_orig);
        free(zero_cols);
        free(merges);
        return -1;
    }

    /* 4. Map active vectors + direct SGE zero-cols into out_vecs and unwind SGE merge tree */
    for (int aj = 0; aj < n_act; ++aj) {
        out_vecs[act_col_to_orig[aj]] = out_act[aj];
    }
    free(out_act);
    free(act_col_to_orig);

    int next_bit = nv_act;
    for (int zi = 0; zi < n_zero_cols && next_bit < 64; ++zi) {
        out_vecs[zero_cols[zi]] |= (1ULL << next_bit);
        ++next_bit;
    }
    free(zero_cols);

    for (int mi = n_merges - 1; mi >= 0; --mi) {
        out_vecs[merges[mi].child] ^= out_vecs[merges[mi].parent];
    }
    free(merges);

    /* 5. Exact original-matrix verification & compaction of strictly valid non-zero kernel bits */
    uint64_t *chk = (uint64_t *)calloc((size_t)n_rows, sizeof(uint64_t));
    if (!chk) return -1;
    uint64_t nonzero_mask = 0ULL;
    for (int j = 0; j < n_cols; ++j) {
        uint64_t xv = out_vecs[j];
        if (!xv) continue;
        nonzero_mask |= xv;
        for (int32_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
            int32_t r = col_rows[k];
            if (r >= 0 && r < n_rows) chk[r] ^= xv;
        }
    }
    uint64_t bad_mask = 0ULL;
    for (int r = 0; r < n_rows; ++r) bad_mask |= chk[r];
    free(chk);

    uint64_t good_mask = nonzero_mask & (~bad_mask);
    int out_n = __builtin_popcountll(good_mask);
    if (good_mask != ((out_n == 64) ? ~0ULL : ((1ULL << out_n) - 1ULL))) {
        int map_bits[64];
        int wi = 0;
        for (int b = 0; b < 64; ++b) {
            if ((good_mask >> b) & 1ULL) map_bits[wi++] = b;
        }
        for (int j = 0; j < n_cols; ++j) {
            uint64_t xv = out_vecs[j] & good_mask;
            if (!xv) {
                out_vecs[j] = 0ULL;
                continue;
            }
            uint64_t nv = 0ULL;
            for (int k = 0; k < wi; ++k) {
                if ((xv >> map_bits[k]) & 1ULL) nv |= (1ULL << k);
            }
            out_vecs[j] = nv;
        }
    } else {
        for (int j = 0; j < n_cols; ++j) out_vecs[j] &= good_mask;
    }

    st.n_vecs = out_n;
    st.t_solve_ms = (omp_get_wtime() - t_sge1) * 1000.0;
    if (stats_out) *stats_out = st;
    return out_n;
}

#endif /* C_GF2_LANCZOS_H */
