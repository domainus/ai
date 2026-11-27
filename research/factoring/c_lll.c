#define _GNU_SOURCE
#include <gmp.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Fast exact integer vector, cancellation, and Batch-U helpers              */
/* ------------------------------------------------------------------------- */

static inline void vec_submul_z(int n_cols, mpz_t *dst, const mpz_t *src, const mpz_t q_z) {
    if (mpz_cmp_ui(q_z, 1) == 0) {
        for (int c = 0; c < n_cols; ++c) {
            if (mpz_sgn(src[c]) != 0) mpz_sub(dst[c], dst[c], src[c]);
        }
        return;
    }
    if (mpz_cmp_si(q_z, -1) == 0) {
        for (int c = 0; c < n_cols; ++c) {
            if (mpz_sgn(src[c]) != 0) mpz_add(dst[c], dst[c], src[c]);
        }
        return;
    }
    if (mpz_fits_slong_p(q_z)) {
        long qs = mpz_get_si(q_z);
        if (qs > 0) {
            unsigned long qu = (unsigned long)qs;
            for (int c = 0; c < n_cols; ++c) {
                if (mpz_sgn(src[c]) != 0) mpz_submul_ui(dst[c], src[c], qu);
            }
        } else if (qs < 0) {
            unsigned long qu = (unsigned long)(-qs);
            for (int c = 0; c < n_cols; ++c) {
                if (mpz_sgn(src[c]) != 0) mpz_addmul_ui(dst[c], src[c], qu);
            }
        }
        return;
    }
    for (int c = 0; c < n_cols; ++c) {
        if (mpz_sgn(src[c]) != 0) mpz_submul(dst[c], q_z, src[c]);
    }
}

static inline void vec_submul_si(int n_cols, mpz_t *dst, const mpz_t *src, long long qs) {
    if (qs == 1) {
        for (int c = 0; c < n_cols; ++c) {
            if (mpz_sgn(src[c]) != 0) mpz_sub(dst[c], dst[c], src[c]);
        }
    } else if (qs == -1) {
        for (int c = 0; c < n_cols; ++c) {
            if (mpz_sgn(src[c]) != 0) mpz_add(dst[c], dst[c], src[c]);
        }
    } else if (qs > 0) {
        unsigned long qu = (unsigned long)qs;
        for (int c = 0; c < n_cols; ++c) {
            if (mpz_sgn(src[c]) != 0) mpz_submul_ui(dst[c], src[c], qu);
        }
    } else if (qs < 0) {
        unsigned long qu = (unsigned long)(-qs);
        for (int c = 0; c < n_cols; ++c) {
            if (mpz_sgn(src[c]) != 0) mpz_addmul_ui(dst[c], src[c], qu);
        }
    }
}

static size_t row_max_bits(int n_cols, const mpz_t *row) {
    size_t rb = 0;
    for (int c = 0; c < n_cols; ++c) {
        if (mpz_sgn(row[c]) != 0) {
            size_t b = mpz_sizeinbase(row[c], 2);
            if (b > rb) rb = b;
        }
    }
    return rb;
}

static size_t max_entry_bits(int upto, int n_cols, const mpz_t *B) {
    size_t max_b = 0;
    for (int i = 0; i <= upto; ++i) {
        size_t rb = row_max_bits(n_cols, &B[i * n_cols]);
        if (rb > max_b) max_b = rb;
    }
    return max_b;
}

static size_t sub_spread(int upto, int n_cols, const mpz_t *B) {
    size_t min_b = (size_t)-1;
    size_t max_b = 0;
    for (int i = 0; i <= upto; ++i) {
        size_t rb = row_max_bits(n_cols, &B[i * n_cols]);
        if (rb > 0) {
            if (rb < min_b) min_b = rb;
            if (rb > max_b) max_b = rb;
        }
    }
    if (min_b == (size_t)-1 || max_b <= min_b) return 0;
    return max_b - min_b;
}

static inline long double mpz_to_ld64(const mpz_t z) {
    int s = mpz_sgn(z);
    if (s == 0) return 0.0L;
    if (mpz_fits_slong_p(z)) return (long double)mpz_get_si(z);
#if GMP_LIMB_BITS == 64
    mp_size_t sz = (mp_size_t)mpz_size(z);
    if (sz == 1) {
        uint64_t l0 = (uint64_t)mpz_getlimbn(z, 0);
        return (s < 0) ? -(long double)l0 : (long double)l0;
    }
    uint64_t hi = (uint64_t)mpz_getlimbn(z, sz - 1);
    uint64_t lo = (uint64_t)mpz_getlimbn(z, sz - 2);
    int sh = (hi != 0) ? __builtin_clzll(hi) : 0;
    uint64_t top64 = (sh == 0) ? hi : ((hi << sh) | (lo >> (64 - sh)));
    int exp2 = (int)((sz - 1) * 64 - sh);
    long double mag = ldexpl((long double)top64, exp2);
    return (s < 0) ? -mag : mag;
#else
    mp_exp_t e = 0;
    double hi = mpz_get_d_2exp(&e, z);
    return ldexpl((long double)hi, (int)e);
#endif
}

static inline mp_bitcnt_t round_up_256(mp_bitcnt_t x) {
    return ((x + 255U) / 256U) * 256U;
}

static long long ll_gcd(long long a, long long b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        long long t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* Flush accumulated int64_t transform U[0..upto] into exact B[0..upto], then reset U to I */
static void flush_U(
    int upto,
    int active_rows,
    int n_cols,
    mpz_t *B,
    mpz_t *B_tmp,
    int64_t *U,
    int64_t *U_max,
    int *U_dirty,
    int *u_any
) {
    if (!(*u_any)) return;
    if (upto >= active_rows) upto = active_rows - 1;
    for (int i = 0; i <= upto; ++i) {
        if (!U_dirty[i]) continue;
        mpz_t *dst = &B_tmp[i * n_cols];
        for (int c = 0; c < n_cols; ++c) mpz_set_ui(dst[c], 0);
        const int64_t *ui = &U[i * active_rows];
        for (int t = 0; t <= upto; ++t) {
            int64_t coeff = ui[t];
            if (coeff == 0) continue;
            const mpz_t *src = &B[t * n_cols];
            if (coeff == 1) {
                for (int c = 0; c < n_cols; ++c) {
                    if (mpz_sgn(src[c]) != 0) mpz_add(dst[c], dst[c], src[c]);
                }
            } else if (coeff == -1) {
                for (int c = 0; c < n_cols; ++c) {
                    if (mpz_sgn(src[c]) != 0) mpz_sub(dst[c], dst[c], src[c]);
                }
            } else if (coeff > 0) {
                unsigned long u = (unsigned long)coeff;
                for (int c = 0; c < n_cols; ++c) {
                    if (mpz_sgn(src[c]) != 0) mpz_addmul_ui(dst[c], src[c], u);
                }
            } else {
                unsigned long u = (unsigned long)(-coeff);
                for (int c = 0; c < n_cols; ++c) {
                    if (mpz_sgn(src[c]) != 0) mpz_submul_ui(dst[c], src[c], u);
                }
            }
        }
    }
    for (int i = 0; i <= upto; ++i) {
        if (!U_dirty[i]) continue;
        for (int c = 0; c < n_cols; ++c) mpz_swap(B[i * n_cols + c], B_tmp[i * n_cols + c]);
        memset(&U[i * active_rows], 0, (size_t)(upto + 1) * sizeof(int64_t));
        U[i * active_rows + i] = 1;
        U_max[i] = 1;
        U_dirty[i] = 0;
    }
    *u_any = 0;
}

/* ------------------------------------------------------------------------- */
/* Self-verifying 80-bit hardware long double + Live-Ortho + Batch-U pass    */
/* Returns 0 on verified completion, 1 if caller should run exact mpf,       */
/* -2 on out-of-memory.                                                      */
/* ------------------------------------------------------------------------- */

static int ld_lll_fast_pass(
    int active_rows,
    int n_cols,
    mpz_t *B,
    double delta,
    double eta,
    int ref_swaps,
    long max_swaps
) {
    if (active_rows <= 1) return 0;

    size_t tc = (size_t)active_rows * (size_t)n_cols;
    size_t tm = (size_t)active_rows * (size_t)active_rows;

    long double *ortho = (long double *)calloc(tc, sizeof(long double));
    long double *mu = (long double *)calloc(tm, sizeof(long double));
    long double *nsq = (long double *)calloc((size_t)active_rows, sizeof(long double));
    long double *v = (long double *)calloc((size_t)n_cols, sizeof(long double));
    int64_t *U = (int64_t *)calloc(tm, sizeof(int64_t));
    int64_t *U_max = (int64_t *)malloc((size_t)active_rows * sizeof(int64_t));
    int *U_dirty = (int *)calloc((size_t)active_rows, sizeof(int));
    mpz_t *B_tmp = (mpz_t *)malloc(tc * sizeof(mpz_t));
    if (!ortho || !mu || !nsq || !v || !U || !U_max || !U_dirty || !B_tmp) {
        free(ortho); free(mu); free(nsq); free(v);
        free(U); free(U_max); free(U_dirty); free(B_tmp);
        return -2;
    }

    for (size_t i = 0; i < tc; ++i) mpz_init(B_tmp[i]);
    for (int i = 0; i < active_rows; ++i) {
        U[i * active_rows + i] = 1;
        U_max[i] = 1;
    }

    int u_any = 0;
    const int64_t U_LIM = (1LL << 50);
    const int64_t Q_DIRECT_LIM = (1LL << 45);

    #define LD_FLUSH(upto) do {                                                     \
        if (u_any) flush_U((upto), active_rows, n_cols, B, B_tmp, U, U_max, U_dirty, &u_any); \
    } while (0)

    #define LD_GS_ROW(ii) do {                                                      \
        for (int _c = 0; _c < n_cols; ++_c) v[_c] = mpz_to_ld64(B[(ii) * n_cols + _c]); \
        for (int _pass = 0; _pass < 2; ++_pass) {                                   \
            for (int _j = 0; _j < (ii); ++_j) {                                     \
                long double _nj = nsq[_j];                                          \
                if (_nj > 0.0L) {                                                   \
                    long double _dot = 0.0L;                                        \
                    const long double *_oj = &ortho[_j * n_cols];                   \
                    for (int _c = 0; _c < n_cols; ++_c) _dot += v[_c] * _oj[_c];    \
                    long double _m = _dot / _nj;                                    \
                    if (_pass == 0) mu[(ii) * active_rows + _j] = _m;               \
                    else mu[(ii) * active_rows + _j] += _m;                         \
                    if (_m != 0.0L) {                                               \
                        for (int _c = 0; _c < n_cols; ++_c) v[_c] -= _m * _oj[_c];  \
                    }                                                               \
                } else if (_pass == 0) {                                            \
                    mu[(ii) * active_rows + _j] = 0.0L;                             \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        long double _n2 = 0.0L;                                                     \
        for (int _c = 0; _c < n_cols; ++_c) {                                       \
            ortho[(ii) * n_cols + _c] = v[_c];                                      \
            _n2 += v[_c] * v[_c];                                                   \
        }                                                                           \
        nsq[ii] = _n2;                                                              \
    } while (0)

    LD_GS_ROW(0);
    int k = 1;
    int max_k = 0;
    int sw_ref = 0;
    int fail = (!(nsq[0] > 0.0L) || !isfinite(nsq[0])) ? 1 : 0;
    long sw = 0;
    long double df = (long double)delta;
    long double etaf = (long double)eta;

    while (!fail && k < active_rows) {
        if (k > max_k) {
            LD_FLUSH(max_k);
            LD_GS_ROW(k);
            if (!isfinite(nsq[k]) || !(nsq[k] > 0.0L)) {
                fail = 1;
                break;
            }
            max_k = k;
        }

        for (int pass = 0; pass < 32; ++pass) {
            int changed = 0;
            int big = 0;
            for (int j = k - 1; j >= 0; --j) {
                long double m = mu[k * active_rows + j];
                if (fabsl(m) > etaf) {
                    if (!isfinite(m) || fabsl(m) > 1e13L) {
                        fail = 1;
                        break;
                    }
                    long long q = llroundl(m);
                    if (q != 0) {
                        long long aq = (q >= 0) ? q : -q;
                        if (aq > (1LL << 22)) big = 1;
                        if (aq >= Q_DIRECT_LIM) {
                            LD_FLUSH(max_k);
                            vec_submul_si(n_cols, &B[k * n_cols], &B[j * n_cols], q);
                        } else {
                            __int128 nm = (__int128)U_max[k] + (__int128)aq * (__int128)U_max[j];
                            if (nm >= U_LIM) LD_FLUSH(max_k);
                            int64_t *uk = &U[k * active_rows];
                            const int64_t *uj = &U[j * active_rows];
                            int64_t rm = 0;
                            if (q == 1) {
                                for (int c = 0; c <= max_k; ++c) {
                                    int64_t val = uk[c] - uj[c];
                                    uk[c] = val;
                                    int64_t av = (val >= 0) ? val : -val;
                                    if (av > rm) rm = av;
                                }
                            } else if (q == -1) {
                                for (int c = 0; c <= max_k; ++c) {
                                    int64_t val = uk[c] + uj[c];
                                    uk[c] = val;
                                    int64_t av = (val >= 0) ? val : -val;
                                    if (av > rm) rm = av;
                                }
                            } else {
                                for (int c = 0; c <= max_k; ++c) {
                                    int64_t val = uk[c] - q * uj[c];
                                    uk[c] = val;
                                    int64_t av = (val >= 0) ? val : -val;
                                    if (av > rm) rm = av;
                                }
                            }
                            U_max[k] = rm;
                            U_dirty[k] = 1;
                            u_any = 1;
                        }
                        long double qld = (long double)q;
                        mu[k * active_rows + j] -= qld;
                        for (int i = 0; i < j; ++i) {
                            mu[k * active_rows + i] -= qld * mu[j * active_rows + i];
                        }
                        changed = 1;
                    }
                }
            }
            if (fail || !changed) break;
            if (big) {
                LD_FLUSH(max_k);
                LD_GS_ROW(k);
                if (!isfinite(nsq[k]) || !(nsq[k] > 0.0L)) {
                    fail = 1;
                    break;
                }
            }
        }
        if (fail) break;

        if (!(nsq[k - 1] > 0.0L) || !isfinite(nsq[k - 1]) || !isfinite(nsq[k])) {
            fail = 1;
            break;
        }

        long double mkk1 = mu[k * active_rows + (k - 1)];
        long double rhs = (df - mkk1 * mkk1) * nsq[k - 1];
        if (nsq[k] >= rhs) {
            ++k;
        } else {
            long double mu0 = mkk1;
            long double b1 = nsq[k - 1];
            long double b2 = nsq[k];
            long double bnk1 = b2 + mu0 * mu0 * b1;

            int64_t *u1 = &U[(k - 1) * active_rows];
            int64_t *u2 = &U[k * active_rows];
            for (int c = 0; c <= max_k; ++c) {
                int64_t t = u1[c];
                u1[c] = u2[c];
                u2[c] = t;
            }
            int64_t tm = U_max[k - 1];
            U_max[k - 1] = U_max[k];
            U_max[k] = tm;
            U_dirty[k - 1] = 1;
            U_dirty[k] = 1;
            u_any = 1;

            if (!(bnk1 > 0.0L) || !(b2 > 0.0L) || !(b1 > 0.0L) || !isfinite(bnk1)) {
                fail = 1;
                break;
            }
            long double tf = (mu0 * b1) / bnk1;
            long double bnk = (b2 * b1) / bnk1;
            long double sr = b2 / bnk1;

            long double *o1 = &ortho[(k - 1) * n_cols];
            long double *o2 = &ortho[k * n_cols];
            for (int c = 0; c < n_cols; ++c) {
                long double c1 = o2[c] + mu0 * o1[c];
                long double c2 = sr * o1[c] - tf * o2[c];
                o1[c] = c1;
                o2[c] = c2;
            }
            nsq[k - 1] = bnk1;
            nsq[k] = bnk;
            for (int j = 0; j < k - 1; ++j) {
                long double t = mu[(k - 1) * active_rows + j];
                mu[(k - 1) * active_rows + j] = mu[k * active_rows + j];
                mu[k * active_rows + j] = t;
            }
            mu[k * active_rows + (k - 1)] = tf;
            for (int i = k + 1; i <= max_k; ++i) {
                long double t1 = mu[i * active_rows + (k - 1)];
                long double t2 = mu[i * active_rows + k];
                long double c2 = t1 - mu0 * t2;
                long double c1 = t2 + tf * c2;
                mu[i * active_rows + (k - 1)] = c1;
                mu[i * active_rows + k] = c2;
            }
            if (ref_swaps > 0 && ++sw_ref >= ref_swaps) {
                LD_FLUSH(max_k);
                for (int r = 0; r <= max_k; ++r) {
                    LD_GS_ROW(r);
                    if (!isfinite(nsq[r]) || !(nsq[r] > 0.0L)) {
                        fail = 1;
                        break;
                    }
                }
                sw_ref = 0;
            }
            ++sw;
            if (max_swaps > 0 && sw >= max_swaps) {
                fail = 1;
                break;
            }
            k = (k > 1) ? (k - 1) : 1;
        }
    }

    LD_FLUSH(active_rows - 1);

    /* Final verification via clean 2-pass MGS & exact cancellation bound */
    if (!fail) {
        long double max_cancel_ld = 0.0L;
        for (int r = 0; r < active_rows; ++r) {
            LD_GS_ROW(r);
            if (!isfinite(nsq[r]) || !(nsq[r] > 0.0L)) {
                fail = 1;
                break;
            }
            size_t rb = row_max_bits(n_cols, &B[r * n_cols]);
            if (rb > 0) {
                long double cancel = (long double)rb - 0.5L * log2l(nsq[r]);
                if (cancel > max_cancel_ld) max_cancel_ld = cancel;
            }
            for (int j = 0; j < r; ++j) {
                if (fabsl(mu[r * active_rows + j]) > etaf + 0.005L) {
                    fail = 1;
                    break;
                }
            }
            if (fail) break;
        }
        if (!fail && max_cancel_ld > 42.0L) {
            fail = 1;
        }
    }

    #undef LD_GS_ROW
    #undef LD_FLUSH
    for (size_t i = 0; i < tc; ++i) mpz_clear(B_tmp[i]);
    free(ortho); free(mu); free(nsq); free(v);
    free(U); free(U_max); free(U_dirty); free(B_tmp);
    return fail ? 1 : 0;
}

/* ------------------------------------------------------------------------- */
/* Lazy-Ortho MGS LLL + Batch-U + True-Cancel Shrink + Optional Live-Ortho   */
/* ------------------------------------------------------------------------- */

static int lazy_ortho_lll_pass(
    int active_rows,
    int n_cols,
    mpz_t *B,
    double delta,
    double eta,
    mp_bitcnt_t init_prec,
    int ref_swaps,
    int grow_prec,
    long max_swaps,
    int use_batch_u,
    int live_ortho
) {
    if (active_rows <= 1) return 0;

    mp_bitcnt_t prec = (init_prec < 256U) ? 256U : init_prec;
    size_t tc = (size_t)active_rows * (size_t)n_cols;
    size_t tm = (size_t)active_rows * (size_t)active_rows;

    mpf_t *ortho = (mpf_t *)malloc(tc * sizeof(mpf_t));
    mpf_t *mu = (mpf_t *)malloc(tm * sizeof(mpf_t));
    mpf_t *nsq = (mpf_t *)malloc((size_t)active_rows * sizeof(mpf_t));
    mpf_t *v = (mpf_t *)malloc((size_t)n_cols * sizeof(mpf_t));
    int64_t *U = use_batch_u ? (int64_t *)calloc(tm, sizeof(int64_t)) : NULL;
    int64_t *U_max = use_batch_u ? (int64_t *)malloc((size_t)active_rows * sizeof(int64_t)) : NULL;
    int *U_dirty = use_batch_u ? (int *)calloc((size_t)active_rows, sizeof(int)) : NULL;
    mpz_t *B_tmp = use_batch_u ? (mpz_t *)malloc(tc * sizeof(mpz_t)) : NULL;

    if (!ortho || !mu || !nsq || !v || (use_batch_u && (!U || !U_max || !U_dirty || !B_tmp))) {
        free(ortho); free(mu); free(nsq); free(v);
        free(U); free(U_max); free(U_dirty); free(B_tmp);
        return -2;
    }

    for (size_t i = 0; i < tc; ++i) mpf_init2(ortho[i], prec);
    for (size_t i = 0; i < tm; ++i) mpf_init2(mu[i], prec);
    for (int i = 0; i < active_rows; ++i) mpf_init2(nsq[i], prec);
    for (int c = 0; c < n_cols; ++c) mpf_init2(v[c], prec);
    if (use_batch_u) {
        for (size_t i = 0; i < tc; ++i) mpz_init(B_tmp[i]);
        for (int i = 0; i < active_rows; ++i) {
            U[i * active_rows + i] = 1;
            U_max[i] = 1;
        }
    }

    mpf_t dot, prod, half, etaf, tmp, qf, df, rhs, mu2, mu0, b1, b2, bnk1, bnk, tf, t1, t2, c1, c2, s_rat;
    mpf_init2(dot, prec); mpf_init2(prod, prec); mpf_init2(half, prec); mpf_init2(etaf, prec);
    mpf_init2(tmp, prec); mpf_init2(qf, prec); mpf_init2(df, prec); mpf_init2(rhs, prec);
    mpf_init2(mu2, prec); mpf_init2(mu0, prec); mpf_init2(b1, prec); mpf_init2(b2, prec);
    mpf_init2(bnk1, prec); mpf_init2(bnk, prec); mpf_init2(tf, prec); mpf_init2(t1, prec);
    mpf_init2(t2, prec); mpf_init2(c1, prec); mpf_init2(c2, prec); mpf_init2(s_rat, prec);
    mpf_set_d(half, 0.5);
    mpf_set_d(etaf, eta);
    mpf_set_d(df, delta);

    mpz_t q_z;
    mpz_init(q_z);

    int u_any = 0;
    const int64_t U_LIM = (1LL << 50);
    const int64_t Q_DIRECT_LIM = (1LL << 45);

    #define DO_FLUSH(upto) do {                                                     \
        if (use_batch_u && u_any) {                                                 \
            flush_U((upto), active_rows, n_cols, B, B_tmp, U, U_max, U_dirty, &u_any); \
        }                                                                           \
    } while (0)

    #define SET_ALL_PREC(newp) do {                                                 \
        prec = (newp);                                                              \
        for (size_t _z = 0; _z < tc; ++_z) mpf_set_prec(ortho[_z], prec);           \
        for (size_t _z = 0; _z < tm; ++_z) mpf_set_prec(mu[_z], prec);              \
        for (int _z = 0; _z < active_rows; ++_z) mpf_set_prec(nsq[_z], prec);       \
        for (int _z = 0; _z < n_cols; ++_z) mpf_set_prec(v[_z], prec);              \
        mpf_set_prec(dot, prec); mpf_set_prec(prod, prec); mpf_set_prec(half, prec); \
        mpf_set_prec(etaf, prec); mpf_set_prec(tmp, prec); mpf_set_prec(qf, prec);  \
        mpf_set_prec(df, prec); mpf_set_prec(rhs, prec); mpf_set_prec(mu2, prec);   \
        mpf_set_prec(mu0, prec); mpf_set_prec(b1, prec); mpf_set_prec(b2, prec);    \
        mpf_set_prec(bnk1, prec); mpf_set_prec(bnk, prec); mpf_set_prec(tf, prec);  \
        mpf_set_prec(t1, prec); mpf_set_prec(t2, prec); mpf_set_prec(c1, prec);     \
        mpf_set_prec(c2, prec); mpf_set_prec(s_rat, prec);                          \
        mpf_set_d(half, 0.5); mpf_set_d(etaf, eta); mpf_set_d(df, delta);           \
    } while (0)

    #define GS_ROW(ii) do {                                                         \
        for (int _c = 0; _c < n_cols; ++_c) mpf_set_z(v[_c], B[(ii) * n_cols + _c]); \
        for (int _j = 0; _j < (ii); ++_j) {                                         \
            if (mpf_sgn(nsq[_j]) > 0) {                                             \
                mpf_set_ui(dot, 0);                                                 \
                const mpf_t *_oj = &ortho[_j * n_cols];                             \
                for (int _c = 0; _c < n_cols; ++_c) {                               \
                    if (mpf_sgn(v[_c]) != 0 && mpf_sgn(_oj[_c]) != 0) {             \
                        mpf_mul(prod, v[_c], _oj[_c]);                              \
                        mpf_add(dot, dot, prod);                                    \
                    }                                                               \
                }                                                                   \
                mpf_div(mu[(ii) * active_rows + _j], dot, nsq[_j]);                 \
                mpf_set(prod, mu[(ii) * active_rows + _j]);                         \
                if (mpf_sgn(prod) != 0) {                                           \
                    for (int _c = 0; _c < n_cols; ++_c) {                           \
                        if (mpf_sgn(_oj[_c]) != 0) {                                \
                            mpf_mul(dot, prod, _oj[_c]);                            \
                            mpf_sub(v[_c], v[_c], dot);                             \
                        }                                                           \
                    }                                                               \
                }                                                                   \
            } else {                                                                \
                mpf_set_ui(mu[(ii) * active_rows + _j], 0);                         \
            }                                                                       \
        }                                                                           \
        mpf_set_ui(dot, 0);                                                         \
        for (int _c = 0; _c < n_cols; ++_c) {                                       \
            mpf_set(ortho[(ii) * n_cols + _c], v[_c]);                              \
            if (mpf_sgn(v[_c]) != 0) {                                              \
                mpf_mul(prod, v[_c], v[_c]);                                        \
                mpf_add(dot, dot, prod);                                            \
            }                                                                       \
        }                                                                           \
        mpf_set(nsq[ii], dot);                                                      \
    } while (0)

    #define REBUILD_ORTHO(upto) do {                                                \
        int _lim = ((upto) > max_k) ? (upto) : max_k;                               \
        DO_FLUSH(_lim);                                                             \
        for (int _r = 0; _r <= (upto); ++_r) { GS_ROW(_r); }                        \
        ortho_dirty = 0;                                                            \
        sw_ref = 0;                                                                 \
    } while (0)

    int ortho_dirty = 0;
    GS_ROW(0);
    int k = 1;
    int max_k = 0;
    int sw_ref = 0;
    long sw = 0;
    int rc = 0;

    while (k < active_rows) {
        if (k > max_k) {
            if (grow_prec) {
                DO_FLUSH(max_k);
                size_t sp = sub_spread(k, n_cols, B);
                mp_bitcnt_t need = round_up_256((mp_bitcnt_t)(sp + 256U));
                if (need < 384U) need = 384U;
                if (need > prec) {
                    SET_ALL_PREC(need);
                    ortho_dirty = 1;
                }
            }
            if (ortho_dirty) {
                REBUILD_ORTHO(k);
            } else {
                DO_FLUSH(max_k);
                GS_ROW(k);
            }
            max_k = k;
        }

        size_t bigq = (size_t)(prec / 4U);
        if (bigq < 32U) bigq = 32U;

        for (int pass = 0; pass < 32; ++pass) {
            int changed = 0;
            int big = 0;
            for (int j = k - 1; j >= 0; --j) {
                mp_exp_t mu_exp = 0;
                double mu_m = mpf_get_d_2exp(&mu_exp, mu[k * active_rows + j]);
                if (mu_m == 0.0 || mu_exp <= -1) {
                    continue;
                }
                if (mu_exp <= 30) {
                    double mu_d = ldexp(mu_m, (int)mu_exp);
                    double amu = fabs(mu_d);
                    if (amu <= eta - 1e-4) {
                        continue;
                    }
                    if (amu > eta + 1e-4) {
                        long long q = llround(mu_d);
                        if (q != 0) {
                            long long aq = (q >= 0) ? q : -q;
                            if ((size_t)(64 - __builtin_clzll((unsigned long long)aq)) > bigq) big = 1;
                            if (use_batch_u) {
                                __int128 nm = (__int128)U_max[k] + (__int128)aq * (__int128)U_max[j];
                                if (nm >= U_LIM) DO_FLUSH(max_k);
                                int64_t *uk = &U[k * active_rows];
                                const int64_t *uj = &U[j * active_rows];
                                int64_t rm = 0;
                                if (q == 1) {
                                    for (int c = 0; c <= max_k; ++c) {
                                        int64_t val = uk[c] - uj[c];
                                        uk[c] = val;
                                        int64_t av = (val >= 0) ? val : -val;
                                        if (av > rm) rm = av;
                                    }
                                } else if (q == -1) {
                                    for (int c = 0; c <= max_k; ++c) {
                                        int64_t val = uk[c] + uj[c];
                                        uk[c] = val;
                                        int64_t av = (val >= 0) ? val : -val;
                                        if (av > rm) rm = av;
                                    }
                                } else {
                                    for (int c = 0; c <= max_k; ++c) {
                                        int64_t val = uk[c] - q * uj[c];
                                        uk[c] = val;
                                        int64_t av = (val >= 0) ? val : -val;
                                        if (av > rm) rm = av;
                                    }
                                }
                                U_max[k] = rm;
                                U_dirty[k] = 1;
                                u_any = 1;
                            } else {
                                vec_submul_si(n_cols, &B[k * n_cols], &B[j * n_cols], q);
                            }
                            if (q == 1) {
                                mpf_sub_ui(mu[k * active_rows + j], mu[k * active_rows + j], 1);
                                for (int i = 0; i < j; ++i) {
                                    mpf_sub(mu[k * active_rows + i], mu[k * active_rows + i], mu[j * active_rows + i]);
                                }
                            } else if (q == -1) {
                                mpf_add_ui(mu[k * active_rows + j], mu[k * active_rows + j], 1);
                                for (int i = 0; i < j; ++i) {
                                    mpf_add(mu[k * active_rows + i], mu[k * active_rows + i], mu[j * active_rows + i]);
                                }
                            } else {
                                mpf_set_si(qf, (long)q);
                                mpf_sub(mu[k * active_rows + j], mu[k * active_rows + j], qf);
                                for (int i = 0; i < j; ++i) {
                                    mpf_mul(prod, qf, mu[j * active_rows + i]);
                                    mpf_sub(mu[k * active_rows + i], mu[k * active_rows + i], prod);
                                }
                            }
                            changed = 1;
                        }
                        continue;
                    }
                }

                mpf_abs(tmp, mu[k * active_rows + j]);
                if (mpf_cmp(tmp, etaf) > 0) {
                    if (mpf_sgn(mu[k * active_rows + j]) >= 0) {
                        mpf_add(tmp, mu[k * active_rows + j], half);
                    } else {
                        mpf_sub(tmp, mu[k * active_rows + j], half);
                    }
                    mpf_trunc(tmp, tmp);
                    mpz_set_f(q_z, tmp);
                    if (mpz_sgn(q_z) != 0) {
                        if (mpz_sizeinbase(q_z, 2) > bigq) big = 1;
                        if (use_batch_u && mpz_fits_slong_p(q_z)) {
                            long long q = mpz_get_si(q_z);
                            long long aq = (q >= 0) ? q : -q;
                            if (aq >= Q_DIRECT_LIM) {
                                DO_FLUSH(max_k);
                                vec_submul_z(n_cols, &B[k * n_cols], &B[j * n_cols], q_z);
                            } else {
                                __int128 nm = (__int128)U_max[k] + (__int128)aq * (__int128)U_max[j];
                                if (nm >= U_LIM) DO_FLUSH(max_k);
                                int64_t *uk = &U[k * active_rows];
                                const int64_t *uj = &U[j * active_rows];
                                int64_t rm = 0;
                                for (int c = 0; c <= max_k; ++c) {
                                    int64_t val = uk[c] - q * uj[c];
                                    uk[c] = val;
                                    int64_t av = (val >= 0) ? val : -val;
                                    if (av > rm) rm = av;
                                }
                                U_max[k] = rm;
                                U_dirty[k] = 1;
                                u_any = 1;
                            }
                        } else {
                            DO_FLUSH(max_k);
                            vec_submul_z(n_cols, &B[k * n_cols], &B[j * n_cols], q_z);
                        }
                        if (mpz_cmp_ui(q_z, 1) == 0) {
                            mpf_sub_ui(mu[k * active_rows + j], mu[k * active_rows + j], 1);
                            for (int i = 0; i < j; ++i) {
                                mpf_sub(mu[k * active_rows + i], mu[k * active_rows + i], mu[j * active_rows + i]);
                            }
                        } else if (mpz_cmp_si(q_z, -1) == 0) {
                            mpf_add_ui(mu[k * active_rows + j], mu[k * active_rows + j], 1);
                            for (int i = 0; i < j; ++i) {
                                mpf_add(mu[k * active_rows + i], mu[k * active_rows + i], mu[j * active_rows + i]);
                            }
                        } else {
                            mpf_set_z(qf, q_z);
                            mpf_sub(mu[k * active_rows + j], mu[k * active_rows + j], qf);
                            for (int i = 0; i < j; ++i) {
                                mpf_mul(prod, qf, mu[j * active_rows + i]);
                                mpf_sub(mu[k * active_rows + i], mu[k * active_rows + i], prod);
                            }
                        }
                        changed = 1;
                    }
                }
            }
            if (!changed) break;
            if (big) {
                if (ortho_dirty) {
                    REBUILD_ORTHO(max_k);
                } else {
                    DO_FLUSH(max_k);
                    GS_ROW(k);
                }
            }
        }

        if (mpf_sgn(nsq[k - 1]) <= 0 || mpf_sgn(nsq[k]) < 0) {
            if (ortho_dirty || sw_ref > 0) {
                REBUILD_ORTHO(max_k);
            }
            if (mpf_sgn(nsq[k - 1]) <= 0) {
                ++k;
                continue;
            }
        }

        mpf_mul(mu2, mu[k * active_rows + (k - 1)], mu[k * active_rows + (k - 1)]);
        mpf_sub(rhs, df, mu2);
        mpf_mul(rhs, rhs, nsq[k - 1]);
        if (mpf_cmp(nsq[k], rhs) >= 0) {
            ++k;
        } else {
            mpf_set(mu0, mu[k * active_rows + (k - 1)]);
            mpf_set(b1, nsq[k - 1]);
            mpf_set(b2, nsq[k]);
            mpf_mul(tmp, mu0, mu0);
            mpf_mul(tmp, tmp, b1);
            mpf_add(bnk1, b2, tmp);
            if (use_batch_u) {
                int64_t *u1 = &U[(k - 1) * active_rows];
                int64_t *u2 = &U[k * active_rows];
                for (int c = 0; c <= max_k; ++c) {
                    int64_t t = u1[c];
                    u1[c] = u2[c];
                    u2[c] = t;
                }
                int64_t tm2 = U_max[k - 1];
                U_max[k - 1] = U_max[k];
                U_max[k] = tm2;
                U_dirty[k - 1] = 1;
                U_dirty[k] = 1;
                u_any = 1;
            } else {
                for (int c = 0; c < n_cols; ++c) {
                    mpz_swap(B[k * n_cols + c], B[(k - 1) * n_cols + c]);
                }
            }
            if (mpf_sgn(bnk1) <= 0 || mpf_sgn(b2) <= 0 || mpf_sgn(b1) <= 0) {
                REBUILD_ORTHO(max_k);
            } else {
                mpf_mul(tmp, mu0, b1);
                mpf_div(tf, tmp, bnk1);
                mpf_mul(tmp, b2, b1);
                mpf_div(bnk, tmp, bnk1);
                if (live_ortho) {
                    mpf_div(s_rat, b2, bnk1);
                    mpf_t *o1 = &ortho[(k - 1) * n_cols];
                    mpf_t *o2 = &ortho[k * n_cols];
                    for (int c = 0; c < n_cols; ++c) {
                        mpf_mul(t1, mu0, o1[c]);
                        mpf_add(c1, o2[c], t1);
                        mpf_mul(t1, s_rat, o1[c]);
                        mpf_mul(t2, tf, o2[c]);
                        mpf_sub(c2, t1, t2);
                        mpf_set(o1[c], c1);
                        mpf_set(o2[c], c2);
                    }
                } else {
                    ortho_dirty = 1;
                }
                mpf_set(nsq[k - 1], bnk1);
                mpf_set(nsq[k], bnk);
                for (int j = 0; j < k - 1; ++j) {
                    mpf_swap(mu[(k - 1) * active_rows + j], mu[k * active_rows + j]);
                }
                mpf_set(mu[k * active_rows + (k - 1)], tf);
                for (int i = k + 1; i <= max_k; ++i) {
                    mpf_t *m1 = &mu[i * active_rows + (k - 1)];
                    mpf_t *m2 = &mu[i * active_rows + k];
                    if (mpf_sgn(*m2) == 0) {
                        if (mpf_sgn(*m1) == 0) continue;
                        mpf_swap(*m1, *m2);
                        mpf_mul(*m1, tf, *m2);
                    } else {
                        mpf_set(t2, *m2);
                        mpf_mul(prod, mu0, t2);
                        mpf_sub(*m2, *m1, prod);
                        mpf_mul(prod, tf, *m2);
                        mpf_add(*m1, t2, prod);
                    }
                }
                if (ref_swaps > 0 && ++sw_ref >= ref_swaps) {
                    REBUILD_ORTHO(max_k);
                }
            }
            ++sw;
            if (max_swaps > 0 && sw >= max_swaps) {
                rc = -1;
                break;
            }
            k = (k > 1) ? (k - 1) : 1;
        }
    }

    DO_FLUSH(active_rows - 1);

    #undef GS_ROW
    #undef REBUILD_ORTHO
    #undef DO_FLUSH
    #undef SET_ALL_PREC

    mpz_clear(q_z);
    mpf_clear(dot); mpf_clear(prod); mpf_clear(half); mpf_clear(etaf);
    mpf_clear(tmp); mpf_clear(qf); mpf_clear(df); mpf_clear(rhs);
    mpf_clear(mu2); mpf_clear(mu0); mpf_clear(b1); mpf_clear(b2);
    mpf_clear(bnk1); mpf_clear(bnk); mpf_clear(tf); mpf_clear(t1);
    mpf_clear(t2); mpf_clear(c1); mpf_clear(c2); mpf_clear(s_rat);
    for (size_t i = 0; i < tc; ++i) mpf_clear(ortho[i]);
    for (size_t i = 0; i < tm; ++i) mpf_clear(mu[i]);
    for (int i = 0; i < active_rows; ++i) mpf_clear(nsq[i]);
    for (int c = 0; c < n_cols; ++c) mpf_clear(v[c]);
    if (use_batch_u) {
        for (size_t i = 0; i < tc; ++i) mpz_clear(B_tmp[i]);
        free(U); free(U_max); free(U_dirty); free(B_tmp);
    }
    free(ortho); free(mu); free(nsq); free(v);
    return rc;
}

static int gmp_lll_driver(int active_rows, int n_cols, mpz_t *B, double delta, int mpf_prec_bits) {
    if (active_rows <= 1) return 0;

    size_t sp0 = sub_spread(active_rows - 1, n_cols, B);
    size_t mb0 = max_entry_bits(active_rows - 1, n_cols, B);

    if (mpf_prec_bits == 0 && sp0 <= 44U && mb0 <= 7500U && active_rows >= 4) {
        int ld_rc = ld_lll_fast_pass(active_rows, n_cols, B, delta, 0.501, 4096, 400000L);
        if (ld_rc == 0 || ld_rc == -2) return ld_rc;
        sp0 = sub_spread(active_rows - 1, n_cols, B);
    }

    if (mpf_prec_bits > 0 && (mp_bitcnt_t)mpf_prec_bits >= (mp_bitcnt_t)(sp0 + 256U)) {
        int rc = lazy_ortho_lll_pass(active_rows, n_cols, B, delta, 0.501, (mp_bitcnt_t)mpf_prec_bits, 8192, 0, 0L, 1, 1);
        return (rc == -2) ? -2 : 0;
    }

    if (delta > 0.70) {
        int rc1 = lazy_ortho_lll_pass(active_rows, n_cols, B, 0.55, 0.51, 512U, 8192, 1, 0L, 1, 0);
        if (rc1 == -2) return -2;
        size_t sp1 = sub_spread(active_rows - 1, n_cols, B);
        mp_bitcnt_t p2 = round_up_256((mp_bitcnt_t)(sp1 + 256U + (size_t)(4 * active_rows)));
        if (p2 < 384U) p2 = 384U;
        if (mpf_prec_bits > 0 && (mp_bitcnt_t)mpf_prec_bits > p2) {
            p2 = (mp_bitcnt_t)mpf_prec_bits;
        }
        int rc2 = lazy_ortho_lll_pass(active_rows, n_cols, B, delta, 0.501, p2, 8192, 0, 0L, 1, 1);
        return (rc2 == -2) ? -2 : 0;
    }

    mp_bitcnt_t p_init = (mpf_prec_bits > 256) ? (mp_bitcnt_t)mpf_prec_bits : 512U;
    int rc = lazy_ortho_lll_pass(active_rows, n_cols, B, delta, 0.501, p_init, 8192, 1, 0L, 1, 0);
    return (rc == -2) ? -2 : 0;
}

int gmp_lll_reduce(
    int n_rows,
    int n_cols,
    const char **in_hex,
    char **out_hex,
    double delta,
    int mpf_prec_bits
) {
    if (n_rows <= 0 || n_cols <= 0 || !in_hex || !out_hex) {
        return -1;
    }

    size_t total_cells = (size_t)n_rows * (size_t)n_cols;
    mpz_t *B = (mpz_t *)malloc(total_cells * sizeof(mpz_t));
    if (!B) return -2;

    for (size_t i = 0; i < total_cells; ++i) mpz_init(B[i]);
    for (size_t i = 0; i < total_cells; ++i) {
        if (mpz_set_str(B[i], in_hex[i], 16) != 0) {
            for (size_t k = 0; k < total_cells; ++k) mpz_clear(B[k]);
            free(B);
            return -3;
        }
    }

    int drv = gmp_lll_driver(n_rows, n_cols, B, delta, mpf_prec_bits);
    if (drv != 0) {
        for (size_t k = 0; k < total_cells; ++k) mpz_clear(B[k]);
        free(B);
        return drv;
    }

    for (size_t i = 0; i < total_cells; ++i) {
        out_hex[i] = mpz_get_str(NULL, 16, B[i]);
    }
    for (size_t i = 0; i < total_cells; ++i) mpz_clear(B[i]);
    free(B);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* BKZ-beta via MGS (no exact Gram matrix) + Pruned Schnorr-Euchner          */
/* ------------------------------------------------------------------------- */

static int compute_full_mgs_range(
    int start_row,
    int end_row,
    int n_rows,
    int n_cols,
    const mpz_t *B,
    mpf_t *ortho,
    mpf_t *mu,
    mpf_t *nsq,
    mpf_t *v,
    mpf_t dot,
    mpf_t prod
) {
    for (int i = start_row; i <= end_row; ++i) {
        for (int c = 0; c < n_cols; ++c) mpf_set_z(v[c], B[i * n_cols + c]);
        for (int j = 0; j < i; ++j) {
            if (mpf_sgn(nsq[j]) > 0) {
                mpf_set_ui(dot, 0);
                const mpf_t *oj = &ortho[j * n_cols];
                for (int c = 0; c < n_cols; ++c) {
                    if (mpf_sgn(v[c]) != 0 && mpf_sgn(oj[c]) != 0) {
                        mpf_mul(prod, v[c], oj[c]);
                        mpf_add(dot, dot, prod);
                    }
                }
                mpf_div(mu[i * n_rows + j], dot, nsq[j]);
                mpf_set(prod, mu[i * n_rows + j]);
                if (mpf_sgn(prod) != 0) {
                    for (int c = 0; c < n_cols; ++c) {
                        if (mpf_sgn(oj[c]) != 0) {
                            mpf_mul(dot, prod, oj[c]);
                            mpf_sub(v[c], v[c], dot);
                        }
                    }
                }
            } else {
                mpf_set_ui(mu[i * n_rows + j], 0);
            }
        }
        mpf_set_ui(dot, 0);
        for (int c = 0; c < n_cols; ++c) {
            mpf_set(ortho[i * n_cols + c], v[c]);
            if (mpf_sgn(v[c]) != 0) {
                mpf_mul(prod, v[c], v[c]);
                mpf_add(dot, dot, prod);
            }
        }
        mpf_set(nsq[i], dot);
    }
    return 0;
}

static int se_enumerate_block_mgs(
    int z,
    int ell,
    int n_rows,
    const mpf_t *mu,
    const mpf_t *nsq,
    mpf_t ratio_tmp,
    int *best_c
) {
    int beta_cur = ell - z + 1;
    if (beta_cur < 2 || beta_cur > 32) return 0;
    if (mpf_sgn(nsq[z]) <= 0) return 0;

    long double B_rel[32];
    long double mu_blk[32][32];
    memset(mu_blk, 0, sizeof(mu_blk));

    B_rel[0] = 1.0L;
    mu_blk[0][0] = 1.0L;
    for (int t = 1; t < beta_cur; ++t) {
        if (mpf_sgn(nsq[z + t]) <= 0) return 0;
        mpf_div(ratio_tmp, nsq[z + t], nsq[z]);
        double r_d = mpf_get_d(ratio_tmp);
        if (!(r_d > 0.0) || !isfinite(r_d)) return 0;
        B_rel[t] = (long double)r_d;
        mu_blk[t][t] = 1.0L;
        for (int u = 0; u < t; ++u) {
            double mu_d = mpf_get_d(mu[(z + t) * n_rows + (z + u)]);
            if (!isfinite(mu_d)) return 0;
            mu_blk[t][u] = (long double)mu_d;
        }
    }

    long double prune_frac[32];
    for (int t = 0; t < beta_cur; ++t) {
        if (beta_cur >= 16) {
            long double pf = 1.08L * (long double)(beta_cur - t) / (long double)beta_cur;
            prune_frac[t] = (pf < 1.0L) ? pf : 1.0L;
        } else {
            prune_frac[t] = 1.0L;
        }
    }

    long double bound = 0.999999L * B_rel[0];
    int coeff[32] = {0};
    int w_step[32] = {0};
    long double center[32] = {0};
    long double rho[33] = {0};

    coeff[0] = 1;
    int t = 0;
    int last_nz = 0;
    int found = 0;
    long nodes = 0;
    const long max_nodes = 250000L;

    while (nodes < max_nodes) {
        ++nodes;
        long double diff = (long double)coeff[t] - center[t];
        long double new_rho = rho[t + 1] + B_rel[t] * diff * diff;
        if (new_rho < bound * prune_frac[t]) {
            rho[t] = new_rho;
            if (t == 0) {
                if (!(last_nz == 0 && (coeff[0] == 1 || coeff[0] == -1))) {
                    bound = new_rho;
                    for (int i = 0; i < beta_cur; ++i) best_c[i] = coeff[i];
                    found = 1;
                }
            } else {
                --t;
                long double c_t = 0.0L;
                for (int i = t + 1; i <= last_nz; ++i) {
                    c_t -= (long double)coeff[i] * mu_blk[i][t];
                }
                center[t] = c_t;
                int v0 = (int)llroundl(c_t);
                coeff[t] = v0;
                w_step[t] = ((long double)v0 <= c_t) ? 1 : -1;
                continue;
            }
        }
        ++t;
        if (t >= beta_cur) break;
        if (t > last_nz) {
            last_nz = t;
            coeff[t] = 1;
        } else if (t == last_nz) {
            coeff[t] += 1;
        } else {
            coeff[t] += w_step[t];
            w_step[t] = (w_step[t] > 0) ? -(w_step[t] + 1) : (-w_step[t] + 1);
        }
    }
    return found;
}

int gmp_bkz_reduce(
    int n_rows,
    int n_cols,
    const char **in_hex,
    char **out_hex,
    int beta,
    int max_tours,
    double delta,
    int mpf_prec_bits
) {
    if (n_rows <= 0 || n_cols <= 0 || !in_hex || !out_hex) {
        return -1;
    }
    if (beta < 2) beta = 2;
    if (beta > 32) beta = 32;
    if (max_tours < 1) max_tours = 1;

    size_t total_cells = (size_t)n_rows * (size_t)n_cols;
    size_t total_mu = (size_t)n_rows * (size_t)n_rows;

    mpz_t *B = (mpz_t *)malloc(total_cells * sizeof(mpz_t));
    if (!B) return -2;
    for (size_t i = 0; i < total_cells; ++i) mpz_init(B[i]);
    for (size_t i = 0; i < total_cells; ++i) {
        if (mpz_set_str(B[i], in_hex[i], 16) != 0) {
            for (size_t k = 0; k < total_cells; ++k) mpz_clear(B[k]);
            free(B);
            return -3;
        }
    }

    int drv = gmp_lll_driver(n_rows, n_cols, B, delta, mpf_prec_bits);
    if (drv != 0) {
        for (size_t k = 0; k < total_cells; ++k) mpz_clear(B[k]);
        free(B);
        return drv;
    }

    if (n_rows > 2) {
        size_t sp_init = sub_spread(n_rows - 1, n_cols, B);
        mp_bitcnt_t mgs_prec = (mp_bitcnt_t)(sp_init + 256U + (size_t)(4 * n_rows));
        if (mgs_prec < 384U) mgs_prec = 384U;
        if (mpf_prec_bits > 0 && (mp_bitcnt_t)mpf_prec_bits > mgs_prec) {
            mgs_prec = (mp_bitcnt_t)mpf_prec_bits;
        }

        mpf_t *ortho = (mpf_t *)malloc(total_cells * sizeof(mpf_t));
        mpf_t *mu = (mpf_t *)malloc(total_mu * sizeof(mpf_t));
        mpf_t *nsq = (mpf_t *)malloc((size_t)n_rows * sizeof(mpf_t));
        mpf_t *v = (mpf_t *)malloc((size_t)n_cols * sizeof(mpf_t));
        if (!ortho || !mu || !nsq || !v) {
            free(ortho); free(mu); free(nsq); free(v);
            for (size_t k = 0; k < total_cells; ++k) mpz_clear(B[k]);
            free(B);
            return -2;
        }
        for (size_t i = 0; i < total_cells; ++i) mpf_init2(ortho[i], mgs_prec);
        for (size_t i = 0; i < total_mu; ++i) mpf_init2(mu[i], mgs_prec);
        for (int i = 0; i < n_rows; ++i) mpf_init2(nsq[i], mgs_prec);
        for (int c = 0; c < n_cols; ++c) mpf_init2(v[c], mgs_prec);

        mpf_t dot, prod, ratio_tmp;
        mpf_init2(dot, mgs_prec);
        mpf_init2(prod, mgs_prec);
        mpf_init2(ratio_tmp, mgs_prec);

        mpz_t tmp_z;
        mpz_init(tmp_z);
        int best_c[32];

        for (int tour = 0; tour < max_tours; ++tour) {
            int changed = 0;
            size_t sp_tour = sub_spread(n_rows - 1, n_cols, B);
            mp_bitcnt_t need_p = (mp_bitcnt_t)(sp_tour + 256U + (size_t)(4 * n_rows));
            if (need_p < 384U) need_p = 384U;
            if (need_p > mgs_prec) {
                mgs_prec = need_p;
                for (size_t i = 0; i < total_cells; ++i) mpf_set_prec(ortho[i], mgs_prec);
                for (size_t i = 0; i < total_mu; ++i) mpf_set_prec(mu[i], mgs_prec);
                for (int i = 0; i < n_rows; ++i) mpf_set_prec(nsq[i], mgs_prec);
                for (int c = 0; c < n_cols; ++c) mpf_set_prec(v[c], mgs_prec);
                mpf_set_prec(dot, mgs_prec);
                mpf_set_prec(prod, mgs_prec);
                mpf_set_prec(ratio_tmp, mgs_prec);
            }

            int gs_valid_upto = -1;
            for (int z = 0; z < n_rows - 1; ++z) {
                int ell = z + beta - 1;
                if (ell >= n_rows) ell = n_rows - 1;
                int beta_cur = ell - z + 1;
                if (beta_cur < 2) continue;

                if (gs_valid_upto < ell) {
                    compute_full_mgs_range(gs_valid_upto + 1, ell, n_rows, n_cols, B, ortho, mu, nsq, v, dot, prod);
                    gs_valid_upto = ell;
                }

                if (!se_enumerate_block_mgs(z, ell, n_rows, mu, nsq, ratio_tmp, best_c)) {
                    continue;
                }

                long long g_c = 0;
                for (int t = 0; t < beta_cur; ++t) g_c = ll_gcd(g_c, best_c[t]);
                if (g_c <= 0) continue;
                for (int t = 0; t < beta_cur; ++t) best_c[t] = (int)(best_c[t] / g_c);

                int has_upper = 0;
                for (int t = 1; t < beta_cur; ++t) {
                    if (best_c[t] != 0) {
                        has_upper = 1;
                        break;
                    }
                }
                if (!has_upper) continue;

                long long cc[32];
                for (int t = 0; t < beta_cur; ++t) cc[t] = (long long)best_c[t];

                for (;;) {
                    int nz = 0;
                    int piv = -1;
                    long long min_abs = 0;
                    for (int t = 0; t < beta_cur; ++t) {
                        if (cc[t] != 0) {
                            ++nz;
                            long long a = (cc[t] >= 0) ? cc[t] : -cc[t];
                            if (piv < 0 || a < min_abs) {
                                piv = t;
                                min_abs = a;
                            }
                        }
                    }
                    if (nz <= 1 || piv < 0) break;

                    long long b_piv = cc[piv];
                    long long abs_b = (b_piv >= 0) ? b_piv : -b_piv;
                    for (int t = 0; t < beta_cur; ++t) {
                        if (t == piv || cc[t] == 0) continue;
                        long long a = cc[t];
                        long long q = (a >= 0)
                            ? ((a + abs_b / 2) / abs_b)
                            : (-((-a + abs_b / 2) / abs_b));
                        if (b_piv < 0) q = -q;
                        if (q == 0) continue;
                        cc[t] -= q * b_piv;
                        if (q > 0) {
                            mpz_set_ui(tmp_z, (unsigned long)q);
                            for (int c = 0; c < n_cols; ++c) {
                                mpz_addmul(B[(z + piv) * n_cols + c], tmp_z, B[(z + t) * n_cols + c]);
                            }
                        } else {
                            mpz_set_ui(tmp_z, (unsigned long)(-q));
                            for (int c = 0; c < n_cols; ++c) {
                                mpz_submul(B[(z + piv) * n_cols + c], tmp_z, B[(z + t) * n_cols + c]);
                            }
                        }
                    }
                }

                int piv_final = -1;
                for (int t = 0; t < beta_cur; ++t) {
                    if (cc[t] != 0) {
                        piv_final = t;
                        break;
                    }
                }
                if (piv_final < 0) continue;
                if (cc[piv_final] < 0) {
                    for (int c = 0; c < n_cols; ++c) {
                        mpz_neg(B[(z + piv_final) * n_cols + c], B[(z + piv_final) * n_cols + c]);
                    }
                }
                if (piv_final != 0) {
                    for (int c = 0; c < n_cols; ++c) {
                        mpz_swap(B[z * n_cols + c], B[(z + piv_final) * n_cols + c]);
                    }
                }

                int m_red = (ell + 2 <= n_rows) ? (ell + 2) : n_rows;
                if (m_red > 1) {
                    size_t sp_loc = sub_spread(m_red - 1, n_cols, B);
                    size_t mb_loc = max_entry_bits(m_red - 1, n_cols, B);
                    int ld_ok = 1;
                    if (mpf_prec_bits == 0 && sp_loc <= 44U && mb_loc <= 7500U && m_red >= 4) {
                        ld_ok = ld_lll_fast_pass(m_red, n_cols, B, delta, 0.501, 4096, 200000L);
                    }
                    mp_bitcnt_t p_loc = (mp_bitcnt_t)(sp_loc + 256U + (size_t)(4 * m_red));
                    if (p_loc < 384U) p_loc = 384U;
                    if (mpf_prec_bits > 0 && (mp_bitcnt_t)mpf_prec_bits > p_loc) {
                        p_loc = (mp_bitcnt_t)mpf_prec_bits;
                    }
                    if (ld_ok != 0) {
                        sp_loc = sub_spread(m_red - 1, n_cols, B);
                        p_loc = (mp_bitcnt_t)(sp_loc + 256U + (size_t)(4 * m_red));
                        if (p_loc < 384U) p_loc = 384U;
                        if (mpf_prec_bits > 0 && (mp_bitcnt_t)mpf_prec_bits > p_loc) {
                            p_loc = (mp_bitcnt_t)mpf_prec_bits;
                        }
                        lazy_ortho_lll_pass(m_red, n_cols, B, delta, 0.501, p_loc, 8192, 0, 0L, 1, 1);
                    }
                    if (p_loc > mgs_prec) {
                        mgs_prec = p_loc;
                        for (size_t i = 0; i < total_cells; ++i) mpf_set_prec(ortho[i], mgs_prec);
                        for (size_t i = 0; i < total_mu; ++i) mpf_set_prec(mu[i], mgs_prec);
                        for (int i = 0; i < n_rows; ++i) mpf_set_prec(nsq[i], mgs_prec);
                        for (int c = 0; c < n_cols; ++c) mpf_set_prec(v[c], mgs_prec);
                        mpf_set_prec(dot, mgs_prec);
                        mpf_set_prec(prod, mgs_prec);
                        mpf_set_prec(ratio_tmp, mgs_prec);
                    }
                    compute_full_mgs_range(0, m_red - 1, n_rows, n_cols, B, ortho, mu, nsq, v, dot, prod);
                    gs_valid_upto = m_red - 1;
                }
                changed = 1;
            }

            if (changed) {
                size_t sp_end = sub_spread(n_rows - 1, n_cols, B);
                size_t mb_end = max_entry_bits(n_rows - 1, n_cols, B);
                int ld_ok = 1;
                if (mpf_prec_bits == 0 && sp_end <= 44U && mb_end <= 7500U && n_rows >= 4) {
                    ld_ok = ld_lll_fast_pass(n_rows, n_cols, B, delta, 0.501, 4096, 200000L);
                }
                if (ld_ok != 0) {
                    sp_end = sub_spread(n_rows - 1, n_cols, B);
                    mp_bitcnt_t p_end = (mp_bitcnt_t)(sp_end + 256U + (size_t)(4 * n_rows));
                    if (p_end < 384U) p_end = 384U;
                    if (mpf_prec_bits > 0 && (mp_bitcnt_t)mpf_prec_bits > p_end) {
                        p_end = (mp_bitcnt_t)mpf_prec_bits;
                    }
                    lazy_ortho_lll_pass(n_rows, n_cols, B, delta, 0.501, p_end, 8192, 0, 0L, 1, 1);
                }
            } else {
                break;
            }
        }

        mpz_clear(tmp_z);
        mpf_clear(dot); mpf_clear(prod); mpf_clear(ratio_tmp);
        for (size_t i = 0; i < total_cells; ++i) mpf_clear(ortho[i]);
        for (size_t i = 0; i < total_mu; ++i) mpf_clear(mu[i]);
        for (int i = 0; i < n_rows; ++i) mpf_clear(nsq[i]);
        for (int c = 0; c < n_cols; ++c) mpf_clear(v[c]);
        free(ortho); free(mu); free(nsq); free(v);
    }

    for (size_t i = 0; i < total_cells; ++i) {
        out_hex[i] = mpz_get_str(NULL, 16, B[i]);
    }
    for (size_t i = 0; i < total_cells; ++i) mpz_clear(B[i]);
    free(B);
    return 0;
}

void gmp_lll_free_strings(int count, char **arr) {
    if (!arr) return;
    void (*free_fn)(void *, size_t);
    mp_get_memory_functions(NULL, NULL, &free_fn);
    for (int i = 0; i < count; ++i) {
        if (arr[i]) {
            free_fn(arr[i], strlen(arr[i]) + 1);
            arr[i] = NULL;
        }
    }
}
