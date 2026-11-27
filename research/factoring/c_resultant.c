#include <gmp.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t add_mod(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

static inline uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t p) {
    return (a >= b) ? (a - b) : (p - b + a);
}

static inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t p) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % p);
}

static uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t p) {
    uint64_t res = 1ULL % p;
    base %= p;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base, p);
        base = mul_mod(base, base, p);
        exp >>= 1;
    }
    return res;
}

static uint64_t inv_mod_u64(uint64_t a, uint64_t p) {
    int64_t t = 0, newt = 1;
    uint64_t r = p, newr = a % p;
    while (newr != 0) {
        uint64_t q = r / newr;
        int64_t tmp_t = t - (int64_t)q * newt;
        t = newt;
        newt = tmp_t;
        uint64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (t < 0) t += (int64_t)p;
    return (uint64_t)t;
}

static int is_prime_u64(uint64_t n) {
    if (n < 2ULL) return 0;
    static const uint64_t bases[7] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    if (n == 2ULL || n == 3ULL || n == 5ULL) return 1;
    if ((n & 1ULL) == 0ULL || n % 3ULL == 0ULL || n % 5ULL == 0ULL) return 0;

    uint64_t d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) {
        d >>= 1;
        ++s;
    }
    for (int i = 0; i < 7; ++i) {
        uint64_t a = bases[i] % n;
        if (a == 0ULL) continue;
        uint64_t x = pow_mod(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        int comp = 1;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1ULL) {
                comp = 0;
                break;
            }
        }
        if (comp) return 0;
    }
    return 1;
}

static uint64_t eval_poly_mod(const uint64_t *coeffs, int deg, uint64_t x, uint64_t p) {
    uint64_t acc = 0ULL;
    for (int i = deg; i >= 0; --i) {
        acc = add_mod(mul_mod(acc, x, p), coeffs[i], p);
    }
    return acc;
}

static uint64_t poly_res_mod(
    const uint64_t *f_in,
    int df,
    const uint64_t *g_in,
    int dg,
    uint64_t p,
    uint64_t *buf_f,
    uint64_t *buf_g
) {
    while (df >= 0 && f_in[df] == 0ULL) --df;
    while (dg >= 0 && g_in[dg] == 0ULL) --dg;
    if (df < 0 || dg < 0) return 0ULL;
    if (df == 0 && dg == 0) return 1ULL;
    if (df == 0) return pow_mod(f_in[0], (uint64_t)dg, p);
    if (dg == 0) return pow_mod(g_in[0], (uint64_t)df, p);

    memcpy(buf_f, f_in, (size_t)(df + 1) * sizeof(uint64_t));
    memcpy(buf_g, g_in, (size_t)(dg + 1) * sizeof(uint64_t));
    uint64_t *F = buf_f;
    uint64_t *G = buf_g;

    uint64_t res = 1ULL;
    while (df > 0 && dg > 0) {
        if (df < dg) {
            uint64_t *tmp = F; F = G; G = tmp;
            int td = df; df = dg; dg = td;
            if ((df & 1) && (dg & 1)) {
                res = (res == 0ULL) ? 0ULL : (p - res);
            }
        }
        uint64_t inv_lcg = inv_mod_u64(G[dg], p);
        for (int k = df; k >= dg; --k) {
            uint64_t fk = F[k];
            if (fk == 0ULL) continue;
            uint64_t q = mul_mod(fk, inv_lcg, p);
            F[k] = 0ULL;
            for (int j = 0; j < dg; ++j) {
                uint64_t gj = G[j];
                if (gj != 0ULL) {
                    F[k - dg + j] = sub_mod(F[k - dg + j], mul_mod(q, gj, p), p);
                }
            }
        }
        int dr = dg - 1;
        while (dr >= 0 && F[dr] == 0ULL) --dr;
        if (dr < 0) return 0ULL;

        if ((df & 1) && (dg & 1)) {
            res = (res == 0ULL) ? 0ULL : (p - res);
        }
        res = mul_mod(res, pow_mod(G[dg], (uint64_t)(df - dr), p), p);

        uint64_t *tmp = F; F = G; G = tmp;
        df = dg;
        dg = dr;
    }

    if (dg == 0) {
        res = mul_mod(res, pow_mod(G[0], (uint64_t)df, p), p);
    } else if (df == 0) {
        res = mul_mod(res, pow_mod(F[0], (uint64_t)dg, p), p);
    }
    return res;
}

int gmp_bivar_resultant_y(
    int dxA_in,
    int dyA_in,
    const char **A_hex,
    int dxB_in,
    int dyB_in,
    const char **B_hex,
    int *out_deg_x,
    char ***out_hex_ptr
) {
    if (!out_deg_x || !out_hex_ptr) return -1;
    *out_deg_x = -1;
    *out_hex_ptr = NULL;
    if (dxA_in < 0 || dyA_in < 0 || dxB_in < 0 || dyB_in < 0 || !A_hex || !B_hex) {
        return 0;
    }

    int strideA = dxA_in + 1;
    int strideB = dxB_in + 1;
    size_t sizeA = (size_t)(dyA_in + 1) * (size_t)strideA;
    size_t sizeB = (size_t)(dyB_in + 1) * (size_t)strideB;

    mpz_t *A = (mpz_t *)malloc(sizeA * sizeof(mpz_t));
    mpz_t *B = (mpz_t *)malloc(sizeB * sizeof(mpz_t));
    if (!A || !B) {
        free(A); free(B);
        return -2;
    }
    for (size_t i = 0; i < sizeA; ++i) mpz_init(A[i]);
    for (size_t i = 0; i < sizeB; ++i) mpz_init(B[i]);

    for (size_t i = 0; i < sizeA; ++i) {
        if (mpz_set_str(A[i], A_hex[i], 16) != 0) {
            for (size_t k = 0; k < sizeA; ++k) mpz_clear(A[k]);
            for (size_t k = 0; k < sizeB; ++k) mpz_clear(B[k]);
            free(A); free(B);
            return -3;
        }
    }
    for (size_t i = 0; i < sizeB; ++i) {
        if (mpz_set_str(B[i], B_hex[i], 16) != 0) {
            for (size_t k = 0; k < sizeA; ++k) mpz_clear(A[k]);
            for (size_t k = 0; k < sizeB; ++k) mpz_clear(B[k]);
            free(A); free(B);
            return -3;
        }
    }

    int dyA = dyA_in;
    while (dyA >= 0) {
        int nz = 0;
        for (int ix = 0; ix < strideA; ++ix) {
            if (mpz_sgn(A[dyA * strideA + ix]) != 0) { nz = 1; break; }
        }
        if (nz) break;
        --dyA;
    }
    int dyB = dyB_in;
    while (dyB >= 0) {
        int nz = 0;
        for (int ix = 0; ix < strideB; ++ix) {
            if (mpz_sgn(B[dyB * strideB + ix]) != 0) { nz = 1; break; }
        }
        if (nz) break;
        --dyB;
    }

    if (dyA < 0 || dyB < 0) {
        for (size_t k = 0; k < sizeA; ++k) mpz_clear(A[k]);
        for (size_t k = 0; k < sizeB; ++k) mpz_clear(B[k]);
        free(A); free(B);
        *out_deg_x = -1;
        *out_hex_ptr = NULL;
        return 0;
    }

    if (dyA == 0 && dyB == 0) {
        char **out = (char **)malloc(sizeof(char *));
        if (!out) {
            for (size_t k = 0; k < sizeA; ++k) mpz_clear(A[k]);
            for (size_t k = 0; k < sizeB; ++k) mpz_clear(B[k]);
            free(A); free(B);
            return -2;
        }
        mpz_t one;
        mpz_init_set_ui(one, 1);
        out[0] = mpz_get_str(NULL, 16, one);
        mpz_clear(one);
        for (size_t k = 0; k < sizeA; ++k) mpz_clear(A[k]);
        for (size_t k = 0; k < sizeB; ++k) mpz_clear(B[k]);
        free(A); free(B);
        *out_deg_x = 0;
        *out_hex_ptr = out;
        return 0;
    }

    int dxA = 0;
    size_t max_bits_A = 1;
    for (int iy = 0; iy <= dyA; ++iy) {
        for (int ix = 0; ix < strideA; ++ix) {
            mpz_srcptr z = A[iy * strideA + ix];
            if (mpz_sgn(z) != 0) {
                if (ix > dxA) dxA = ix;
                size_t nb = mpz_sizeinbase(z, 2);
                if (nb > max_bits_A) max_bits_A = nb;
            }
        }
    }
    int dxB = 0;
    size_t max_bits_B = 1;
    for (int iy = 0; iy <= dyB; ++iy) {
        for (int ix = 0; ix < strideB; ++ix) {
            mpz_srcptr z = B[iy * strideB + ix];
            if (mpz_sgn(z) != 0) {
                if (ix > dxB) dxB = ix;
                size_t nb = mpz_sizeinbase(z, 2);
                if (nb > max_bits_B) max_bits_B = nb;
            }
        }
    }

    int Dx = dyA * dxB + dyB * dxA;
    int n_pts = Dx + 1;

    /* Provable Cauchy + Hadamard upper bound on bit-length of any R(x) coefficient */
    double b_bound_d =
        (double)dyB * ((double)max_bits_A + log2((double)dxA + 1.0) + 0.5 * log2((double)dyA + 1.0))
      + (double)dyA * ((double)max_bits_B + log2((double)dxB + 1.0) + 0.5 * log2((double)dyB + 1.0))
      + 192.0;
    int target_bits = (int)ceil(b_bound_d);
    int max_primes = (target_bits / 58) + 16;

    uint64_t *primes = (uint64_t *)malloc((size_t)max_primes * sizeof(uint64_t));
    uint64_t *rems = (uint64_t *)malloc((size_t)max_primes * (size_t)n_pts * sizeof(uint64_t));
    uint64_t *A_mod = (uint64_t *)malloc((size_t)(dyA + 1) * (size_t)(dxA + 1) * sizeof(uint64_t));
    uint64_t *B_mod = (uint64_t *)malloc((size_t)(dyB + 1) * (size_t)(dxB + 1) * sizeof(uint64_t));
    uint64_t *a_eval = (uint64_t *)malloc((size_t)(dyA + 1) * sizeof(uint64_t));
    uint64_t *b_eval = (uint64_t *)malloc((size_t)(dyB + 1) * sizeof(uint64_t));
    uint64_t *buf_f = (uint64_t *)malloc((size_t)(dyA + dyB + 2) * sizeof(uint64_t));
    uint64_t *buf_g = (uint64_t *)malloc((size_t)(dyA + dyB + 2) * sizeof(uint64_t));
    uint64_t *xs = (uint64_t *)malloc((size_t)n_pts * sizeof(uint64_t));
    uint64_t *dd = (uint64_t *)malloc((size_t)n_pts * sizeof(uint64_t));
    uint64_t *C_mod = (uint64_t *)malloc((size_t)n_pts * sizeof(uint64_t));

    if (!primes || !rems || !A_mod || !B_mod || !a_eval || !b_eval ||
        !buf_f || !buf_g || !xs || !dd || !C_mod) {
        free(primes); free(rems); free(A_mod); free(B_mod);
        free(a_eval); free(b_eval); free(buf_f); free(buf_g);
        free(xs); free(dd); free(C_mod);
        for (size_t k = 0; k < sizeA; ++k) mpz_clear(A[k]);
        for (size_t k = 0; k < sizeB; ++k) mpz_clear(B[k]);
        free(A); free(B);
        return -2;
    }

    int n_primes = 0;
    double acc_bits = 0.0;
    uint64_t p_cand = (1ULL << 61) - 1ULL;
    while (acc_bits < (double)target_bits && p_cand > (1ULL << 58)) {
        if (!is_prime_u64(p_cand)) {
            p_cand -= 2ULL;
            continue;
        }
        uint64_t p = p_cand;
        p_cand -= 2ULL;

        int lcA_nz = 0;
        for (int ix = 0; ix <= dxA; ++ix) {
            uint64_t v = mpz_fdiv_ui(A[dyA * strideA + ix], p);
            A_mod[dyA * (dxA + 1) + ix] = v;
            if (v != 0ULL) lcA_nz = 1;
        }
        if (!lcA_nz) continue;

        int lcB_nz = 0;
        for (int ix = 0; ix <= dxB; ++ix) {
            uint64_t v = mpz_fdiv_ui(B[dyB * strideB + ix], p);
            B_mod[dyB * (dxB + 1) + ix] = v;
            if (v != 0ULL) lcB_nz = 1;
        }
        if (!lcB_nz) continue;

        for (int iy = 0; iy < dyA; ++iy) {
            for (int ix = 0; ix <= dxA; ++ix) {
                A_mod[iy * (dxA + 1) + ix] = mpz_fdiv_ui(A[iy * strideA + ix], p);
            }
        }
        for (int iy = 0; iy < dyB; ++iy) {
            for (int ix = 0; ix <= dxB; ++ix) {
                B_mod[iy * (dxB + 1) + ix] = mpz_fdiv_ui(B[iy * strideB + ix], p);
            }
        }

        const uint64_t *lcA_row = &A_mod[dyA * (dxA + 1)];
        const uint64_t *lcB_row = &B_mod[dyB * (dxB + 1)];

        int got = 0;
        uint64_t x_val = 0ULL;
        while (got < n_pts && x_val < p) {
            uint64_t la = eval_poly_mod(lcA_row, dxA, x_val, p);
            if (la != 0ULL) {
                uint64_t lb = eval_poly_mod(lcB_row, dxB, x_val, p);
                if (lb != 0ULL) {
                    xs[got] = x_val;
                    a_eval[dyA] = la;
                    for (int iy = 0; iy < dyA; ++iy) {
                        a_eval[iy] = eval_poly_mod(&A_mod[iy * (dxA + 1)], dxA, x_val, p);
                    }
                    b_eval[dyB] = lb;
                    for (int iy = 0; iy < dyB; ++iy) {
                        b_eval[iy] = eval_poly_mod(&B_mod[iy * (dxB + 1)], dxB, x_val, p);
                    }
                    dd[got] = poly_res_mod(a_eval, dyA, b_eval, dyB, p, buf_f, buf_g);
                    ++got;
                }
            }
            ++x_val;
        }
        if (got < n_pts) continue;

        for (int j = 1; j < n_pts; ++j) {
            for (int i = n_pts - 1; i >= j; --i) {
                uint64_t num = sub_mod(dd[i], dd[i - 1], p);
                uint64_t den = sub_mod(xs[i], xs[i - j], p);
                dd[i] = mul_mod(num, inv_mod_u64(den, p), p);
            }
        }
        memset(C_mod, 0, (size_t)n_pts * sizeof(uint64_t));
        C_mod[0] = dd[n_pts - 1];
        for (int k = n_pts - 2; k >= 0; --k) {
            for (int i = n_pts - 1 - k; i >= 1; --i) {
                C_mod[i] = sub_mod(C_mod[i - 1], mul_mod(C_mod[i], xs[k], p), p);
            }
            C_mod[0] = sub_mod(dd[k], mul_mod(C_mod[0], xs[k], p), p);
        }

        if (n_primes >= max_primes) {
            max_primes *= 2;
            primes = (uint64_t *)realloc(primes, (size_t)max_primes * sizeof(uint64_t));
            rems = (uint64_t *)realloc(rems, (size_t)max_primes * (size_t)n_pts * sizeof(uint64_t));
        }
        primes[n_primes] = p;
        memcpy(&rems[(size_t)n_primes * (size_t)n_pts], C_mod, (size_t)n_pts * sizeof(uint64_t));
        ++n_primes;
        acc_bits += log2((double)p);
    }

    mpz_t *R = (mpz_t *)malloc((size_t)n_pts * sizeof(mpz_t));
    mpz_t M, half_M;
    mpz_init_set_ui(M, primes[0]);
    mpz_init(half_M);
    for (int j = 0; j < n_pts; ++j) {
        mpz_init_set_ui(R[j], rems[j]);
    }

    for (int k = 1; k < n_primes; ++k) {
        uint64_t p = primes[k];
        uint64_t m_mod_p = mpz_fdiv_ui(M, p);
        uint64_t inv = inv_mod_u64(m_mod_p, p);
        const uint64_t *rem_k = &rems[(size_t)k * (size_t)n_pts];
        for (int j = 0; j < n_pts; ++j) {
            uint64_t r_mod_p = mpz_fdiv_ui(R[j], p);
            uint64_t diff = sub_mod(rem_k[j], r_mod_p, p);
            uint64_t t = mul_mod(diff, inv, p);
            if (t != 0ULL) {
                mpz_addmul_ui(R[j], M, t);
            }
        }
        mpz_mul_ui(M, M, p);
    }

    mpz_fdiv_q_2exp(half_M, M, 1);
    for (int j = 0; j < n_pts; ++j) {
        if (mpz_cmp(R[j], half_M) > 0) {
            mpz_sub(R[j], R[j], M);
        }
    }

    int deg_true = Dx;
    while (deg_true >= 0 && mpz_sgn(R[deg_true]) == 0) --deg_true;
    if (deg_true >= 0) {
        char **out = (char **)malloc((size_t)(deg_true + 1) * sizeof(char *));
        if (!out) {
            mpz_clear(M); mpz_clear(half_M);
            for (int j = 0; j < n_pts; ++j) mpz_clear(R[j]);
            free(R);
            free(primes); free(rems); free(A_mod); free(B_mod);
            free(a_eval); free(b_eval); free(buf_f); free(buf_g);
            free(xs); free(dd); free(C_mod);
            for (size_t k = 0; k < sizeA; ++k) mpz_clear(A[k]);
            for (size_t k = 0; k < sizeB; ++k) mpz_clear(B[k]);
            free(A); free(B);
            return -2;
        }
        for (int j = 0; j <= deg_true; ++j) {
            out[j] = mpz_get_str(NULL, 16, R[j]);
        }
        *out_deg_x = deg_true;
        *out_hex_ptr = out;
    } else {
        *out_deg_x = -1;
        *out_hex_ptr = NULL;
    }

    mpz_clear(M); mpz_clear(half_M);
    for (int j = 0; j < n_pts; ++j) mpz_clear(R[j]);
    free(R);
    free(primes); free(rems); free(A_mod); free(B_mod);
    free(a_eval); free(b_eval); free(buf_f); free(buf_g);
    free(xs); free(dd); free(C_mod);
    for (size_t k = 0; k < sizeA; ++k) mpz_clear(A[k]);
    for (size_t k = 0; k < sizeB; ++k) mpz_clear(B[k]);
    free(A); free(B);
    return 0;
}

void gmp_resultant_free(int count, char **arr) {
    if (!arr) return;
    void (*free_fn)(void *, size_t);
    mp_get_memory_functions(NULL, NULL, &free_fn);
    for (int i = 0; i < count; ++i) {
        if (arr[i]) {
            free_fn(arr[i], strlen(arr[i]) + 1);
            arr[i] = NULL;
        }
    }
    free(arr);
}
