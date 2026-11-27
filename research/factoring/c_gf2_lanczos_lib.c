#include "c_gf2_lanczos.h"

int gf2_solve_csc_c(
    int n_rows,
    int n_cols,
    const int32_t *col_ptr,
    const int32_t *col_rows,
    int n_threads,
    uint64_t *out_vecs,
    double *stats_out
) {
    GF2Stats st;
    int nv = gf2_lanczos_solve(n_rows, n_cols, col_ptr, col_rows, n_threads, out_vecs, &st);
    if (stats_out) {
        stats_out[0] = (double)st.m_act;
        stats_out[1] = (double)st.n_act;
        stats_out[2] = (double)st.n_merges;
        stats_out[3] = (double)st.n_vecs;
        stats_out[4] = (double)st.used_lanczos;
        stats_out[5] = (double)st.lanczos_iters;
        stats_out[6] = st.t_sge_ms;
        stats_out[7] = st.t_solve_ms;
    }
    return nv;
}

/* Native dense Gauss timing harness on active submatrix (or full matrix up to 12k) for head-to-head scaling comparison. */
double gf2_bench_dense_gauss_c(
    int n_rows,
    int n_cols,
    const int32_t *col_ptr,
    const int32_t *col_rows
) {
    double t0 = omp_get_wtime();
    size_t m_words = (n_rows > 0) ? (size_t)((n_rows + 63) / 64) : 1;
    uint64_t *M = (uint64_t *)calloc((size_t)n_cols * m_words, sizeof(uint64_t));
    if (!M) return -1.0;
    for (int j = 0; j < n_cols; ++j) {
        uint64_t *mr = &M[(size_t)j * m_words];
        for (int32_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
            int r = col_rows[k];
            if (r >= 0 && r < n_rows) mr[r >> 6] ^= (1ULL << (r & 63));
        }
    }
    int n_piv = 0;
    for (int r = 0; r < n_rows && n_piv < n_cols; ++r) {
        size_t w = (size_t)(r >> 6);
        uint64_t mask = 1ULL << (r & 63);
        int piv = -1;
        for (int j = n_piv; j < n_cols; ++j) {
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
        }
        const uint64_t *mpiv = &M[(size_t)n_piv * m_words];
        for (int j = n_piv + 1; j < n_cols; ++j) {
            if (M[(size_t)j * m_words + w] & mask) {
                uint64_t *mr = &M[(size_t)j * m_words];
                for (size_t u = w; u < m_words; ++u) mr[u] ^= mpiv[u];
            }
        }
        ++n_piv;
    }
    free(M);
    return (omp_get_wtime() - t0) * 1000.0;
}
