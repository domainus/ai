/*
 * C99 + GMP + OpenMP Non-Monic Kleinjung & Wide-Monic GNFS Polynomial Selection
 * Combines:
 *   Pool A: Kleinjung (2006) l1 = p1*p2 & Kleinjung (2008) l1 = p1*p2*p3 search
 *   Pool B: Wide 23-smooth a_d monic search (l1 = 1)
 *   Stage 2: 2D/3D projective root-sieve f(x) + (w*x^2 + u*x + v)*(l1*x - l0) + Murphy-alpha + Murphy-E
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <gmp.h>
#include <omp.h>

#define PS_MAX_DEG 5
#define PS_MAX_COEFF 6
#define PS_MAX_PRIMES_ALPHA 100
#define PS_DICKMAN_STEPS 1400
#define PS_DICKMAN_STEP 0.01

typedef struct {
    int deg;
    mpz_t c[PS_MAX_COEFF];
    mpz_t l0;
    uint64_t l1;
    double skew;
    double alpha;
    double murphy_e;
    double ln_sum_approx;
} PSCand;

typedef struct {
    double score;
    uint32_t ad;
    uint64_t l1;
    int64_t e_or_rcrt;
    int is_e_direct;
} NMHit;

typedef struct {
    double score;
    uint32_t ad;
    mpz_t m;
} MonHit;

typedef struct {
    double e_val;
    int cand_idx;
    int u;
    int v;
    int w;
} RotHit;

static double g_rho_tab[PS_DICKMAN_STEPS + 1];
static double g_cos128[128];
static double g_sin128[128];
static int g_rho_init = 0;

static void ps_init_rho(void) {
    if (g_rho_init) return;
    #pragma omp critical(ps_rho_once)
    {
        if (!g_rho_init) {
            int i1 = 100, i2 = 200;
            for (int i = 0; i <= i1; ++i) g_rho_tab[i] = 1.0;
            for (int i = i1 + 1; i <= i2; ++i) g_rho_tab[i] = 1.0 - log((double)i * PS_DICKMAN_STEP);
            for (int i = i2 + 1; i <= PS_DICKMAN_STEPS; ++i) {
                double u = (double)i * PS_DICKMAN_STEP;
                double s = 0.5 * g_rho_tab[i - i1];
                for (int j = i - i1 + 1; j < i; ++j) s += g_rho_tab[j];
                g_rho_tab[i] = (s * PS_DICKMAN_STEP) / (u - 0.5 * PS_DICKMAN_STEP);
            }
            for (int k = 0; k < 128; ++k) {
                double th = ((double)k + 0.5) * M_PI / 128.0;
                g_cos128[k] = cos(th);
                g_sin128[k] = sin(th);
            }
            g_rho_init = 1;
        }
    }
}

static inline double ps_dickman_rho(double u) {
    if (u <= 1.0) return 1.0;
    if (u <= 2.0) return 1.0 - log(u);
    double pos = u / PS_DICKMAN_STEP;
    int idx = (int)pos;
    if (idx >= PS_DICKMAN_STEPS) return g_rho_tab[PS_DICKMAN_STEPS];
    double frac = pos - (double)idx;
    return g_rho_tab[idx] * (1.0 - frac) + g_rho_tab[idx + 1] * frac;
}

static uint64_t ps_mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)m);
}

static uint64_t ps_powmod64(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1ULL;
    a %= m;
    while (e) {
        if (e & 1ULL) r = ps_mulmod64(r, a, m);
        a = ps_mulmod64(a, a, m);
        e >>= 1;
    }
    return r;
}

static uint64_t ps_invmod64(uint64_t a, uint64_t m) {
    int64_t t = 0, nt = 1, r = (int64_t)m, nr = (int64_t)(a % m);
    while (nr != 0) {
        int64_t q = r / nr;
        int64_t tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    if (r != 1) return 0ULL;
    if (t < 0) t += (int64_t)m;
    return (uint64_t)t;
}

static uint64_t ps_tonelli(uint64_t n, uint64_t p) {
    n %= p;
    if (n == 0ULL) return 0ULL;
    if ((p & 3ULL) == 3ULL) return ps_powmod64(n, (p + 1ULL) >> 2, p);
    uint64_t q = p - 1ULL;
    int s = __builtin_ctzll(q);
    q >>= s;
    uint64_t z = 2ULL;
    while (ps_powmod64(z, (p - 1ULL) >> 1, p) != p - 1ULL) ++z;
    int m = s;
    uint64_t c = ps_powmod64(z, q, p);
    uint64_t t = ps_powmod64(n, q, p);
    uint64_t r = ps_powmod64(n, (q + 1ULL) >> 1, p);
    while (t != 1ULL) {
        int i = 1;
        uint64_t tt = ps_mulmod64(t, t, p);
        while (tt != 1ULL) { tt = ps_mulmod64(tt, tt, p); ++i; }
        uint64_t b = c;
        for (int j = 0; j < m - i - 1; ++j) b = ps_mulmod64(b, b, p);
        m = i;
        c = ps_mulmod64(b, b, p);
        t = ps_mulmod64(t, c, p);
        r = ps_mulmod64(r, b, p);
    }
    return r;
}

/* Solve a_5 * x^5 == N (mod p^2) for p == 1 (mod 5); returns count 0 or 5. */
static int ps_roots5_mod_p2(uint32_t ad, const mpz_t N, uint64_t p, uint64_t out_r[5]) {
    if (p < 11ULL || (p % 5ULL) != 1ULL || (ad % p) == 0ULL) return 0;
    uint64_t np = mpz_fdiv_ui(N, (unsigned long)p);
    uint64_t adp = (uint64_t)ad % p;
    uint64_t rhs = ps_mulmod64(np, ps_invmod64(adp, p), p);
    if (rhs == 0ULL) return 0;
    uint64_t exp5 = (p - 1ULL) / 5ULL;
    if (ps_powmod64(rhs, exp5, p) != 1ULL) return 0;

    /* Find primitive root modulo p -> cyclic 5th-root base z and Adleman-Manders-Miller 5-th root */
    uint64_t s = exp5;
    int e = 1;
    while ((s % 5ULL) == 0ULL) { s /= 5ULL; ++e; }
    uint64_t g = 2ULL;
    while (ps_powmod64(g, exp5, p) == 1ULL) ++g;
    uint64_t z5 = ps_powmod64(g, exp5, p);

    uint64_t r0 = 0ULL;
    if (e == 1) {
        uint64_t inv5 = ps_invmod64(5ULL % s, s);
        if (inv5 == 0ULL) return 0;
        r0 = ps_powmod64(rhs, inv5, p);
    } else {
        /* x_0 via generalized Tonelli mod p for 5^e || (p-1) */
        uint64_t qinv5 = 0ULL;
        for (uint64_t k = 1ULL; k <= 4ULL; ++k) {
            if (((k * s + 1ULL) % 5ULL) == 0ULL) { qinv5 = (k * s + 1ULL) / 5ULL; break; }
        }
        if (qinv5 == 0ULL) return 0;
        uint64_t a = rhs;
        uint64_t b = ps_powmod64(a, s, p);
        uint64_t r = ps_powmod64(a, qinv5, p);
        /* Adjust: (r^5 / a) has order dividing 5^(e-1) */
        uint64_t y = ps_powmod64(g, s, p);
        int m_ord = e;
        uint64_t t = ps_mulmod64(ps_powmod64(r, 5ULL, p), ps_invmod64(a, p), p);
        while (t != 1ULL) {
            int i = 0;
            uint64_t tt = t;
            while (tt != 1ULL && i < m_ord) { tt = ps_powmod64(tt, 5ULL, p); ++i; }
            if (i >= m_ord) return 0;
            uint64_t bs = y;
            for (int j = 0; j < m_ord - i - 1; ++j) bs = ps_powmod64(bs, 5ULL, p);
            /* Find d in 1..4 such that t * y5^(d * 5^(m_ord-i-1)) has smaller order */
            uint64_t w = ps_powmod64(t, 1ULL, p);
            uint64_t y5_step = ps_powmod64(bs, 5ULL, p);
            /* Wait: test bs^d directly so (r * bs^d)^5 / a reduces order */
            int found_d = 0;
            uint64_t target_pow = 1ULL;
            for (int j = 0; j < i - 1; ++j) target_pow *= 5ULL;
            (void)w; (void)y5_step;
            uint64_t cur_bs = bs;
            for (int d = 1; d < 5; ++d) {
                uint64_t cand_t = ps_mulmod64(t, ps_powmod64(cur_bs, 5ULL, p), p);
                if (ps_powmod64(cand_t, target_pow, p) == 1ULL) {
                    r = ps_mulmod64(r, cur_bs, p);
                    t = cand_t;
                    found_d = 1;
                    break;
                }
                cur_bs = ps_mulmod64(cur_bs, bs, p);
            }
            if (!found_d) return 0;
            y = ps_powmod64(bs, 5ULL, p);
            m_ord = i;
        }
        (void)b;
        r0 = r;
    }

    uint64_t p2 = p * p;
    uint64_t np2 = mpz_fdiv_ui(N, (unsigned long)p2);
    uint64_t ad_p2 = (uint64_t)ad % p2;
    uint64_t zeta = z5;
    uint64_t r = r0;
    int cnt = 0;
    for (int j = 0; j < 5; ++j) {
        uint64_t r2 = ps_mulmod64(r, r, p2);
        uint64_t r5 = ps_mulmod64(ps_mulmod64(r2, r2, p2), r, p2);
        uint64_t lhs = ps_mulmod64(ad_p2, r5, p2);
        uint64_t fval = (lhs >= np2) ? (lhs - np2) : (p2 - (np2 - lhs));
        uint64_t rp = r % p;
        uint64_t df = ps_mulmod64((5ULL * adp) % p, ps_mulmod64(ps_mulmod64(rp, rp, p), ps_mulmod64(rp, rp, p), p), p);
        if (df != 0ULL) {
            uint64_t tk = ps_mulmod64(fval / p, ps_invmod64(df, p), p);
            out_r[cnt++] = (r >= tk * p) ? (r - tk * p) : (p2 + r - tk * p);
        }
        r = ps_mulmod64(r, zeta, p);
    }
    return cnt;
}

static int ps_roots4_mod_p2(uint32_t ad, const mpz_t N, uint64_t p, uint64_t out_r[4]) {
    if (p < 5ULL || (p & 3ULL) != 1ULL || (ad % p) == 0ULL) return 0;
    uint64_t np = mpz_fdiv_ui(N, (unsigned long)p);
    uint64_t adp = (uint64_t)ad % p;
    uint64_t inv_ad = ps_invmod64(adp, p);
    uint64_t rhs = ps_mulmod64(np, inv_ad, p);
    if (rhs == 0ULL || ps_powmod64(rhs, (p - 1ULL) >> 2, p) != 1ULL) return 0;
    uint64_t s1 = ps_tonelli(rhs, p);
    uint64_t p2 = p * p;
    uint64_t np2 = mpz_fdiv_ui(N, (unsigned long)p2);
    uint64_t ad_p2 = (uint64_t)ad % p2;
    uint64_t ys[2] = {s1, p - s1};
    int nys = (s1 == p - s1) ? 1 : 2;
    int cnt = 0;
    for (int yi = 0; yi < nys; ++yi) {
        uint64_t y = ys[yi];
        if (ps_powmod64(y, (p - 1ULL) >> 1, p) != 1ULL) continue;
        uint64_t r0 = ps_tonelli(y, p);
        uint64_t rs[2] = {r0, p - r0};
        int nrs = (r0 == p - r0) ? 1 : 2;
        for (int ri = 0; ri < nrs; ++ri) {
            uint64_t r = rs[ri];
            uint64_t r2 = ps_mulmod64(r, r, p2);
            uint64_t r4 = ps_mulmod64(r2, r2, p2);
            uint64_t lhs = ps_mulmod64(ad_p2, r4, p2);
            uint64_t fval = (lhs >= np2) ? (lhs - np2) : (p2 - (np2 - lhs));
            uint64_t rp = r % p;
            uint64_t df = ps_mulmod64((4ULL * adp) % p, ps_mulmod64(rp, ps_mulmod64(rp, rp, p), p), p);
            if (df == 0ULL) continue;
            uint64_t t = ps_mulmod64(fval / p, ps_invmod64(df, p), p);
            out_r[cnt++] = (r >= t * p) ? (r - t * p) : (p2 + r - t * p);
        }
    }
    return cnt;
}

static void ps_scale_poly(const mpz_t *coeffs, int deg, double *log_sc, double *sc_out) {
    size_t max_b = 1;
    for (int i = 0; i <= deg; ++i) {
        size_t nb = mpz_sizeinbase(coeffs[i], 2);
        if (nb > max_b) max_b = nb;
    }
    if (max_b <= 900) {
        double mabs = 1.0;
        for (int i = 0; i <= deg; ++i) {
            double v = fabs(mpz_get_d(coeffs[i]));
            if (v > mabs) mabs = v;
        }
        *log_sc = log(mabs);
        for (int i = 0; i <= deg; ++i) sc_out[i] = mpz_get_d(coeffs[i]) / mabs;
        return;
    }
    size_t shift = max_b - 400;
    double mabs = 0.0;
    mpz_t tmp;
    mpz_init(tmp);
    for (int i = 0; i <= deg; ++i) {
        mpz_tdiv_q_2exp(tmp, coeffs[i], (mp_bitcnt_t)shift);
        sc_out[i] = mpz_get_d(tmp);
        double a = fabs(sc_out[i]);
        if (a > mabs) mabs = a;
    }
    mpz_clear(tmp);
    if (mabs <= 0.0) mabs = 1.0;
    *log_sc = log(mabs) + (double)shift * log(2.0);
    for (int i = 0; i <= deg; ++i) sc_out[i] /= mabs;
}

static double ps_murphy_e_scaled(
    double lsc_g, const double sg[2],
    double lsc_f, const double sf[PS_MAX_COEFF], int deg,
    double skew, double b0, double b1, double area, double q_avg, double alpha_f
) {
    if (skew <= 0.0 || b0 <= 2.0 || b1 <= 2.0 || area <= 0.0 || q_avg <= 1.0) return 0.0;
    double R = sqrt(area * q_avg);
    double inv_lnb0 = 1.0 / log(b0);
    double inv_lnb1 = 1.0 / log(b1);
    double ln_q = log(q_avg);
    double sx = sqrt(skew), sy = 1.0 / sx;
    const double c_bin = 3.14159265358979323846 / (2.0 * 2.71828182845904523536 * 128.0);
    double tot = 0.0;
    for (int k = 0; k < 128; ++k) {
        double ct = g_cos128[k], st = g_sin128[k];
        double x = R * sx * ct, y = R * sy * st;
        double dx = -R * sx * st, dy = R * sy * ct;
        double xp[PS_MAX_COEFF], yp[PS_MAX_COEFF];
        xp[0] = 1.0; yp[0] = 1.0;
        for (int i = 1; i <= deg; ++i) { xp[i] = xp[i - 1] * x; yp[i] = yp[i - 1] * y; }
        double vf = 0.0, dfx = 0.0, dfy = 0.0;
        for (int i = 0; i <= deg; ++i) {
            double ci = sf[i];
            vf += ci * xp[i] * yp[deg - i];
            if (i > 0) dfx += (double)i * ci * xp[i - 1] * yp[deg - i];
            if (i < deg) dfy += (double)(deg - i) * ci * xp[i] * yp[deg - 1 - i];
        }
        double dvf = dfx * dx + dfy * dy;
        double vf_eff = hypot(vf, c_bin * dvf);
        double vg = sg[1] * x + sg[0] * y;
        double dvg = sg[1] * dx + sg[0] * dy;
        double vg_eff = hypot(vg, c_bin * dvg);
        double lnf = lsc_f + log(fmax(1e-300, vf_eff)) - ln_q + alpha_f;
        double lng = lsc_g + log(fmax(1e-300, vg_eff));
        double ug = fmax(1.0, lng * inv_lnb0);
        double uf = fmax(1.0, lnf * inv_lnb1);
        tot += ps_dickman_rho(ug) * ps_dickman_rho(uf);
    }
    return tot / 128.0;
}

static double ps_optimize_joint_skew(
    const mpz_t *g, const mpz_t *f, int deg,
    double b0, double b1, double area, double q_avg,
    double alpha_f, double sk_seed, double *best_e_out
) {
    double lsc_g = 0.0, sg[2];
    double lsc_f = 0.0, sf[PS_MAX_COEFF];
    ps_scale_poly(g, 1, &lsc_g, sg);
    ps_scale_poly(f, deg, &lsc_f, sf);

    double max_sk_lim = fmax(2048.0, fmin(400000.0, 0.25 * q_avg));
    double lo_s = fmax(1.0, sk_seed / 16.0);
    if (lo_s > max_sk_lim * 0.5) lo_s = fmax(1.0, max_sk_lim * 0.1);
    double hi_s = fmin(max_sk_lim, fmax(sk_seed * 16.0, 4096.0));
    if (hi_s <= lo_s) hi_s = lo_s * 2.0;
    double lo = log(lo_s), hi = log(hi_s);
    const double phi = 0.6180339887498949;
    double x1 = hi - phi * (hi - lo);
    double x2 = lo + phi * (hi - lo);
    double e1 = ps_murphy_e_scaled(lsc_g, sg, lsc_f, sf, deg, exp(x1), b0, b1, area, q_avg, alpha_f);
    double e2 = ps_murphy_e_scaled(lsc_g, sg, lsc_f, sf, deg, exp(x2), b0, b1, area, q_avg, alpha_f);
    for (int it = 0; it < 16; ++it) {
        if (e1 > e2) {
            hi = x2; x2 = x1; e2 = e1;
            x1 = hi - phi * (hi - lo);
            e1 = ps_murphy_e_scaled(lsc_g, sg, lsc_f, sf, deg, exp(x1), b0, b1, area, q_avg, alpha_f);
        } else {
            lo = x1; x1 = x2; e1 = e2;
            x2 = lo + phi * (hi - lo);
            e2 = ps_murphy_e_scaled(lsc_g, sg, lsc_f, sf, deg, exp(x2), b0, b1, area, q_avg, alpha_f);
        }
    }
    double best_s = exp(0.5 * (lo + hi));
    double best_e = ps_murphy_e_scaled(lsc_g, sg, lsc_f, sf, deg, best_s, b0, b1, area, q_avg, alpha_f);
    if (e1 > best_e) { best_e = e1; best_s = exp(x1); }
    if (e2 > best_e) { best_e = e2; best_s = exp(x2); }
    *best_e_out = best_e;
    return best_s;
}

static double ps_initial_skew_est(const mpz_t *f, int deg) {
    double c0 = fmax(1.0, fabs(mpz_get_d(f[0])));
    double cmid = fmax(1.0, fabs(mpz_get_d(f[deg - 2])));
    double cd = fmax(1.0, fabs(mpz_get_d(f[deg])));
    double s1 = pow(c0 / cd, 1.0 / (double)deg);
    double s2 = sqrt(cmid / cd);
    return fmax(1.0, fmin(500000.0, fmax(s1, s2)));
}

/* Exact compute_murphy_alpha(f, b_alpha) matching classical_titans_lab.py */
static double ps_murphy_alpha(const mpz_t *f, int deg, const int *primes, int n_primes, const double *log_p) {
    double alpha = 0.0;
    for (int pi = 0; pi < n_primes; ++pi) {
        int p = primes[pi];
        uint32_t cp[PS_MAX_COEFF];
        for (int i = 0; i <= deg; ++i) cp[i] = (uint32_t)mpz_fdiv_ui(f[i], (unsigned long)p);
        uint32_t dp[PS_MAX_COEFF];
        for (int i = 1; i <= deg; ++i) dp[i - 1] = (uint32_t)(((uint64_t)cp[i] * (uint64_t)i) % (uint32_t)p);

        double cont = 0.0;
        for (int r = 0; r < p; ++r) {
            uint64_t val = cp[deg];
            for (int i = deg - 1; i >= 0; --i) val = (val * (uint64_t)r + cp[i]) % (uint32_t)p;
            if (val != 0ULL) continue;
            uint64_t df = dp[deg - 1];
            for (int i = deg - 2; i >= 0; --i) df = (df * (uint64_t)r + dp[i]) % (uint32_t)p;
            if (df != 0ULL) {
                cont += (double)p / ((double)p * (double)p - 1.0);
            } else {
                uint64_t p2 = (uint64_t)p * (uint64_t)p;
                uint64_t fp2 = mpz_fdiv_ui(f[deg], (unsigned long)p2);
                for (int i = deg - 1; i >= 0; --i) {
                    fp2 = (ps_mulmod64(fp2, (uint64_t)r, p2) + (uint64_t)mpz_fdiv_ui(f[i], (unsigned long)p2)) % p2;
                }
                if (fp2 == 0ULL) cont += 1.0 / (double)(p - 1);
                else cont += 1.0 / ((double)p * (double)(p + 1));
            }
        }
        if (cp[deg] == 0U) cont += (double)p / ((double)p * (double)p - 1.0);
        alpha += (1.0 / (double)(p - 1) - cont * ((double)p / (double)(p + 1))) * log_p[pi];
    }
    return alpha;
}

static int ps_build_monic_cand(const mpz_t N, int deg, uint32_t ad, const mpz_t m, mpz_t f[PS_MAX_COEFF]) {
    mpz_t rem, mp, half_m, di;
    mpz_init(rem); mpz_init(mp); mpz_init(half_m); mpz_init(di);
    mpz_pow_ui(mp, m, (unsigned long)deg);
    mpz_mul_ui(rem, mp, (unsigned long)ad);
    mpz_sub(rem, N, rem);
    mpz_tdiv_q_2exp(half_m, m, 1);
    for (int i = 0; i < deg; ++i) {
        mpz_fdiv_r(di, rem, m);
        if (mpz_cmp(di, half_m) > 0) mpz_sub(di, di, m);
        mpz_set(f[i], di);
        mpz_sub(rem, rem, di);
        mpz_tdiv_q(rem, rem, m);
    }
    mpz_add_ui(f[deg], rem, (unsigned long)ad);
    int ok = (mpz_sgn(f[deg]) > 0 && mpz_sgn(f[0]) != 0);
    mpz_clear(rem); mpz_clear(mp); mpz_clear(half_m); mpz_clear(di);
    return ok;
}

static void ps_nearest_coeff_mod_l1(const mpz_t T, const mpz_t l0_pow, uint64_t l1, uint64_t l0p, int pw, mpz_t a_out) {
    uint64_t tp = mpz_fdiv_ui(T, (unsigned long)l1);
    uint64_t lp_p = 1ULL;
    uint64_t inv0 = ps_invmod64(l0p, l1);
    for (int k = 0; k < pw; ++k) lp_p = ps_mulmod64(lp_p, inv0, l1);
    uint64_t r = ps_mulmod64(tp, lp_p, l1);
    mpz_t q, d, l1z;
    mpz_init(q); mpz_init(d); mpz_init(l1z);
    mpz_fdiv_q(q, T, l0_pow);
    uint64_t qp = mpz_fdiv_ui(q, (unsigned long)l1);
    uint64_t diff = (qp >= r) ? (qp - r) : (l1 - (r - qp));
    mpz_sub_ui(a_out, q, (unsigned long)diff);
    if (diff > (l1 >> 1)) mpz_add_ui(a_out, a_out, (unsigned long)l1);
    mpz_clear(q); mpz_clear(d); mpz_clear(l1z);
}

static int ps_build_nonmonic_cand(const mpz_t N, int deg, uint32_t ad, uint64_t l1, uint64_t rcrt, mpz_t f[PS_MAX_COEFF], mpz_t l0_out) {
    mpz_t l1z, l1s, mh, rem, l0, R, T1, Tcur, pow_l0, tmp;
    mpz_init(l1z); mpz_init(l1s); mpz_init(mh); mpz_init(rem);
    mpz_init(l0); mpz_init(R); mpz_init(T1); mpz_init(Tcur); mpz_init(pow_l0); mpz_init(tmp);

    mpz_set_ui(l1z, (unsigned long)l1);
    mpz_mul(l1s, l1z, l1z);
    mpz_tdiv_q_ui(mh, N, (unsigned long)ad);
    mpz_root(mh, mh, (unsigned long)deg);

    mpz_sub_ui(rem, mh, (unsigned long)rcrt);
    mpz_fdiv_r(rem, rem, l1s);
    mpz_sub(l0, mh, rem);
    mpz_tdiv_q_2exp(tmp, l1s, 1);
    if (mpz_cmp(rem, tmp) > 0) mpz_add(l0, l0, l1s);
    if (mpz_sgn(l0) <= 0) {
        mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(rem);
        mpz_clear(l0); mpz_clear(R); mpz_clear(T1); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp);
        return 0;
    }

    mpz_pow_ui(pow_l0, l0, (unsigned long)deg);
    mpz_mul_ui(tmp, pow_l0, (unsigned long)ad);
    mpz_sub(R, N, tmp);
    if (!mpz_divisible_p(R, l1s)) {
        mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(rem);
        mpz_clear(l0); mpz_clear(R); mpz_clear(T1); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp);
        return 0;
    }
    mpz_divexact(T1, R, l1s);

    /* Nearest a_{d-1} = u * l1 matching T1 / l0^{d-1}, then translate x -> x - k so |a_{d-1}| <= d*ad/2 */
    mpz_pow_ui(pow_l0, l0, (unsigned long)(deg - 1));
    mpz_tdiv_q(tmp, T1, pow_l0);
    double u_frac = 0.0;
    {
        mpz_t rpart;
        mpz_init(rpart);
        mpz_tdiv_qr(tmp, rpart, T1, pow_l0);
        u_frac = mpz_get_d(rpart) / mpz_get_d(pow_l0);
        mpz_clear(rpart);
    }
    int64_t u_shift = (u_frac >= 0.5) ? 1 : ((u_frac <= -0.5) ? -1 : 0);
    if (u_shift > 0) mpz_add_ui(tmp, tmp, 1);
    else if (u_shift < 0) mpz_sub_ui(tmp, tmp, 1);

    mpz_t a_dm1, k_z;
    mpz_init(a_dm1); mpz_init(k_z);
    mpz_mul(a_dm1, tmp, l1z);
    double kf = mpz_get_d(a_dm1) / ((double)deg * (double)ad);
    int64_t k_tr = (int64_t)llround(kf);
    mpz_mul_si(tmp, l1z, (long)k_tr);
    mpz_add(l0, l0, tmp);
    mpz_sub_ui(a_dm1, a_dm1, 0);
    {
        mpz_t d_ad;
        mpz_init_set_si(d_ad, (long)deg * (long)ad);
        mpz_mul_si(d_ad, d_ad, (long)k_tr);
        mpz_sub(a_dm1, a_dm1, d_ad);
        mpz_clear(d_ad);
    }

    mpz_gcd(tmp, l0, l1z);
    mpz_t gn;
    mpz_init(gn);
    mpz_gcd(gn, l1z, N);
    if (mpz_cmp_ui(tmp, 1UL) != 0 || mpz_cmp_ui(gn, 1UL) != 0 || mpz_sgn(l0) <= 0) {
        mpz_clear(gn); mpz_clear(a_dm1); mpz_clear(k_z);
        mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(rem);
        mpz_clear(l0); mpz_clear(R); mpz_clear(T1); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp);
        return 0;
    }
    mpz_clear(gn);

    mpz_pow_ui(pow_l0, l0, (unsigned long)deg);
    mpz_mul_ui(tmp, pow_l0, (unsigned long)ad);
    mpz_sub(R, N, tmp);
    mpz_pow_ui(pow_l0, l0, (unsigned long)(deg - 1));
    mpz_mul(tmp, pow_l0, a_dm1);
    mpz_mul(tmp, tmp, l1z);
    mpz_sub(R, R, tmp);
    if (!mpz_divisible_p(R, l1s)) {
        mpz_clear(a_dm1); mpz_clear(k_z);
        mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(rem);
        mpz_clear(l0); mpz_clear(R); mpz_clear(T1); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp);
        return 0;
    }
    mpz_divexact(Tcur, R, l1s);

    mpz_set_ui(f[deg], (unsigned long)ad);
    mpz_set(f[deg - 1], a_dm1);
    uint64_t l0p = mpz_fdiv_ui(l0, (unsigned long)l1);
    for (int i = deg - 2; i >= 1; --i) {
        mpz_pow_ui(pow_l0, l0, (unsigned long)i);
        ps_nearest_coeff_mod_l1(Tcur, pow_l0, l1, l0p, i, f[i]);
        mpz_mul(tmp, f[i], pow_l0);
        mpz_sub(Tcur, Tcur, tmp);
        if (!mpz_divisible_p(Tcur, l1z)) {
            mpz_clear(a_dm1); mpz_clear(k_z);
            mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(rem);
            mpz_clear(l0); mpz_clear(R); mpz_clear(T1); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp);
            return 0;
        }
        mpz_divexact(Tcur, Tcur, l1z);
    }
    mpz_set(f[0], Tcur);
    mpz_set(l0_out, l0);
    int ok = (mpz_sgn(f[deg]) > 0 && mpz_sgn(f[0]) != 0);

    mpz_clear(a_dm1); mpz_clear(k_z);
    mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(rem);
    mpz_clear(l0); mpz_clear(R); mpz_clear(T1); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp);
    return ok;
}

static int ps_build_nonmonic_from_E(const mpz_t N, int deg, uint32_t ad, uint64_t l1, int64_t E_int, mpz_t f[PS_MAX_COEFF], mpz_t l0_out) {
    uint64_t M = (uint64_t)deg * (uint64_t)ad;
    uint64_t inv_l1 = ps_invmod64(l1 % M, M);
    if (inv_l1 == 0ULL) return 0;
    int64_t rem_M = E_int % (int64_t)M;
    if (rem_M < 0) rem_M += (int64_t)M;
    uint64_t a_u = ps_mulmod64((uint64_t)rem_M, inv_l1, M);
    int64_t a_dm1 = (a_u > (M >> 1)) ? ((int64_t)a_u - (int64_t)M) : (int64_t)a_u;
    __int128 num = (__int128)E_int - (__int128)a_dm1 * (__int128)l1;
    if ((num % (__int128)M) != 0) return 0;
    int64_t shift_l0 = (int64_t)(num / (__int128)M);

    mpz_t l1z, l1s, mh, l0, R, Tcur, pow_l0, tmp, gn;
    mpz_init(l1z); mpz_init(l1s); mpz_init(mh); mpz_init(l0);
    mpz_init(R); mpz_init(Tcur); mpz_init(pow_l0); mpz_init(tmp); mpz_init(gn);

    mpz_set_ui(l1z, (unsigned long)l1);
    mpz_mul(l1s, l1z, l1z);
    mpz_tdiv_q_ui(mh, N, (unsigned long)ad);
    mpz_root(mh, mh, (unsigned long)deg);
    if (shift_l0 >= 0) mpz_add_ui(l0, mh, (unsigned long)shift_l0);
    else mpz_sub_ui(l0, mh, (unsigned long)(-shift_l0));

    mpz_gcd(tmp, l0, l1z);
    mpz_gcd(gn, l1z, N);
    if (mpz_sgn(l0) <= 0 || mpz_cmp_ui(tmp, 1UL) != 0 || mpz_cmp_ui(gn, 1UL) != 0) {
        mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(l0);
        mpz_clear(R); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp); mpz_clear(gn);
        return 0;
    }

    mpz_pow_ui(pow_l0, l0, (unsigned long)deg);
    mpz_mul_ui(tmp, pow_l0, (unsigned long)ad);
    mpz_sub(R, N, tmp);
    mpz_pow_ui(pow_l0, l0, (unsigned long)(deg - 1));
    mpz_mul_si(tmp, pow_l0, (long)a_dm1);
    mpz_mul(tmp, tmp, l1z);
    mpz_sub(R, R, tmp);
    if (!mpz_divisible_p(R, l1s)) {
        mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(l0);
        mpz_clear(R); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp); mpz_clear(gn);
        return 0;
    }
    mpz_divexact(Tcur, R, l1s);

    mpz_set_ui(f[deg], (unsigned long)ad);
    mpz_set_si(f[deg - 1], (long)a_dm1);
    uint64_t l0p = mpz_fdiv_ui(l0, (unsigned long)l1);
    for (int i = deg - 2; i >= 1; --i) {
        mpz_pow_ui(pow_l0, l0, (unsigned long)i);
        ps_nearest_coeff_mod_l1(Tcur, pow_l0, l1, l0p, i, f[i]);
        mpz_mul(tmp, f[i], pow_l0);
        mpz_sub(Tcur, Tcur, tmp);
        if (!mpz_divisible_p(Tcur, l1z)) {
            mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(l0);
            mpz_clear(R); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp); mpz_clear(gn);
            return 0;
        }
        mpz_divexact(Tcur, Tcur, l1z);
    }
    mpz_set(f[0], Tcur);
    mpz_set(l0_out, l0);
    int ok = (mpz_sgn(f[deg]) > 0 && mpz_sgn(f[0]) != 0);

    mpz_clear(l1z); mpz_clear(l1s); mpz_clear(mh); mpz_clear(l0);
    mpz_clear(R); mpz_clear(Tcur); mpz_clear(pow_l0); mpz_clear(tmp); mpz_clear(gn);
    return ok;
}

static int ps_sieve_primes_up_to(int lim, int *out_p, double *out_logp) {
    uint8_t is_c[512];
    memset(is_c, 0, sizeof(is_c));
    int np = 0;
    for (int p = 2; p <= lim && np < PS_MAX_PRIMES_ALPHA; ++p) {
        if (!is_c[p]) {
            out_p[np] = p;
            if (out_logp) out_logp[np] = log((double)p);
            ++np;
            for (int j = p * p; j <= lim && j < 512; j += p) is_c[j] = 1;
        }
    }
    return np;
}

static int ps_gen_smooth_ads(uint32_t max_ad, uint32_t mult_req, uint32_t *out, int cap) {
    uint32_t *tmp = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    if (!tmp) return 0;
    tmp[0] = 1U;
    int cnt = 1;
    const uint32_t sp[] = {2U, 3U, 5U, 7U, 11U, 13U, 17U, 19U, 23U};
    for (int pi = 0; pi < 9; ++pi) {
        int cur = cnt;
        uint32_t p = sp[pi];
        for (int i = 0; i < cur; ++i) {
            uint64_t v = (uint64_t)tmp[i] * (uint64_t)p;
            while (v <= (uint64_t)max_ad && cnt < cap) {
                tmp[cnt++] = (uint32_t)v;
                v *= p;
            }
        }
    }
    int o = 0;
    for (int i = 0; i < cnt; ++i) {
        if ((tmp[i] % mult_req) == 0U) out[o++] = tmp[i];
    }
    free(tmp);
    /* Sort ascending */
    for (int i = 0; i < o; ++i) {
        int mi = i;
        for (int j = i + 1; j < o; ++j) if (out[j] < out[mi]) mi = j;
        if (mi != i) { uint32_t t = out[i]; out[i] = out[mi]; out[mi] = t; }
    }
    return o;
}

/* Comparison for qsort of MonHit / NMHit / PSCand indices */
static int cmp_nmhit_asc(const void *a, const void *b) {
    double da = ((const NMHit *)a)->score, db = ((const NMHit *)b)->score;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}
static int cmp_monhit_asc(const void *a, const void *b) {
    double da = ((const MonHit *)a)->score, db = ((const MonHit *)b)->score;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}
static int cmp_rothit_desc(const void *a, const void *b) {
    double da = ((const RotHit *)a)->e_val, db = ((const RotHit *)b)->e_val;
    return (da > db) ? -1 : (da < db ? 1 : 0);
}

int gnfs_polyselect_c(
    const char *n_hex,
    int degree,
    double b0,
    double b1,
    double area,
    double q_avg,
    int b_alpha,
    int max_out,
    int n_threads,
    char *out_buf,
    size_t out_buf_sz
) {
    if (!n_hex || !out_buf || out_buf_sz < 256 || (degree != 4 && degree != 5)) return -1;
    if (b_alpha < 30) b_alpha = 30;
    if (b_alpha > 450) b_alpha = 450;
    if (max_out < 1) max_out = 1;
    if (max_out > 16) max_out = 16;

    ps_init_rho();
    if (n_threads > 0) omp_set_num_threads(n_threads);

    mpz_t N;
    mpz_init(N);
    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_cmp_ui(N, 16UL) <= 0) {
        mpz_clear(N);
        return -1;
    }
    int bits = (int)mpz_sizeinbase(N, 2);

    int alpha_primes[PS_MAX_PRIMES_ALPHA], n_ap_full = 0;
    double alpha_logp[PS_MAX_PRIMES_ALPHA];
    n_ap_full = ps_sieve_primes_up_to(b_alpha, alpha_primes, alpha_logp);
    int n_ap_quick = 0;
    while (n_ap_quick < n_ap_full && alpha_primes[n_ap_quick] <= 80) ++n_ap_quick;
    int n_ap_sieve = 0;
    while (n_ap_sieve < n_ap_full && alpha_primes[n_ap_sieve] <= 127) ++n_ap_sieve;
    if (n_ap_sieve == 0) n_ap_sieve = n_ap_quick;

    /* 1. Generate 23-smooth a_d pool */
    uint32_t ad_max = (bits <= 150) ? 12000U
                    : (degree == 4 ? (uint32_t)fmin(1ULL << 27, fmax(60000.0, pow(2.0, bits / 10.0)))
                                   : (uint32_t)fmin((bits >= 368) ? (double)(1ULL << 25) : ((bits >= 352) ? (double)(1ULL << 24) : ((bits >= 320) ? (double)(1ULL << 23) : (double)(1ULL << 22))), fmax(24000.0, pow(2.0, bits / 11.2))));
    uint32_t *ads = (uint32_t *)malloc(65536 * sizeof(uint32_t));
    if (!ads) { mpz_clear(N); return -2; }
    int n_ads = ps_gen_smooth_ads(ad_max, 60U, ads, 65536);

    /* Keep fallback small multiples if n_ads small (low bit sizes) */
    if (n_ads < 16) {
        const uint32_t fb_ad[] = {1U, 12U, 24U, 30U, 36U, 48U, 60U, 120U, 180U, 240U, 360U};
        for (int i = 0; i < 11; ++i) ads[n_ads++] = fb_ad[i];
    }
    /* Filter ad^(d+2) < N */
    int valid_ads = 0;
    mpz_t adp_t;
    mpz_init(adp_t);
    for (int i = 0; i < n_ads; ++i) {
        if (ads[i] == 0U) continue;
        mpz_ui_pow_ui(adp_t, (unsigned long)ads[i], (unsigned long)(degree + 2));
        if (mpz_cmp(adp_t, N) < 0) ads[valid_ads++] = ads[i];
    }
    mpz_clear(adp_t);
    n_ads = valid_ads;

    /* 2. Pool B: Wide Monic Smooth-a_d Search across ALL valid_ads */
    MonHit *mon_hits = (MonHit *)malloc((size_t)(n_ads + 8) * sizeof(MonHit));
    if (!mon_hits) { free(ads); mpz_clear(N); return -2; }
    for (int i = 0; i < n_ads; ++i) { mpz_init(mon_hits[i].m); mon_hits[i].score = 1e18; }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int ai = 0; ai < n_ads; ++ai) {
        uint32_t ad = ads[ai];
        mpz_t m_est, mc, err, best_err, best_m, half_m;
        mpz_t f[PS_MAX_COEFF];
        mpz_init(m_est); mpz_init(mc); mpz_init(err); mpz_init(best_err); mpz_init(best_m); mpz_init(half_m);
        for (int i = 0; i < PS_MAX_COEFF; ++i) mpz_init(f[i]);

        mpz_tdiv_q_ui(m_est, N, (unsigned long)ad);
        mpz_root(m_est, m_est, (unsigned long)degree);
        mpz_set_ui(best_err, 0UL);
        int have_m = 0;
        for (int dm = -1; dm <= 2; ++dm) {
            if (dm < 0) mpz_sub_ui(mc, m_est, (unsigned long)(-dm));
            else mpz_add_ui(mc, m_est, (unsigned long)dm);
            if (mpz_cmp_ui(mc, 4UL) < 0) continue;
            mpz_pow_ui(err, mc, (unsigned long)degree);
            mpz_mul_ui(err, err, (unsigned long)ad);
            mpz_sub(err, N, err);
            mpz_abs(err, err);
            if (!have_m || mpz_cmp(err, best_err) < 0) {
                mpz_set(best_err, err);
                mpz_set(best_m, mc);
                have_m = 1;
            }
        }
        mpz_tdiv_q_2exp(half_m, best_m, 1);
        if (have_m && mpz_cmp_ui(half_m, (unsigned long)ad * (unsigned long)(degree + 1)) > 0) {
            if (ps_build_monic_cand(N, degree, ad, best_m, f)) {
                double sk = ps_initial_skew_est(f, degree);
                double lnsk = log(sk);
                double max_t = -1e18;
                for (int i = 0; i <= degree; ++i) {
                    double lci = log(fmax(1.0, fabs(mpz_get_d(f[i]))));
                    double term = lci + ((double)i - 0.5 * (double)degree) * lnsk;
                    if (term > max_t) max_t = term;
                }
                double m_l = mpz_sizeinbase(best_m, 2) * log(2.0);
                double g_l = fmax(0.5 * lnsk, m_l - 0.5 * lnsk);
                mon_hits[ai].score = max_t + g_l;
                mon_hits[ai].ad = ad;
                mpz_set(mon_hits[ai].m, best_m);
            }
        }
        mpz_clear(m_est); mpz_clear(mc); mpz_clear(err); mpz_clear(best_err); mpz_clear(best_m); mpz_clear(half_m);
        for (int i = 0; i < PS_MAX_COEFF; ++i) mpz_clear(f[i]);
    }
    qsort(mon_hits, (size_t)n_ads, sizeof(MonHit), cmp_monhit_asc);

    /* 3. Pool A2: Kleinjung (2006) l1 = p1*p2 (bits >= 180) + Pool A3: Kleinjung (2008) l1 = p1*p2*p3 (bits >= 260) */
    int n_nm_keep = 0, n_nm3_keep = 0;
    int nm_cap = (bits >= 368) ? 640 : ((bits >= 352) ? 560 : ((bits >= 332) ? 480 : 320));
    int nm3_cap = (bits >= 368) ? 520 : ((bits >= 352) ? 440 : ((bits >= 332) ? 360 : 220));
    NMHit *nm_top = (NMHit *)calloc((size_t)nm_cap, sizeof(NMHit));
    NMHit *nm3_top = (bits >= 260) ? (NMHit *)calloc((size_t)nm3_cap, sizeof(NMHit)) : NULL;
    if (bits >= 180 && nm_top) {
        int nm_primes[512], n_nmp = 0;
        for (int p = 31; p < 8500 && n_nmp < 460; p += 2) {
            if ((p % degree) != 1) continue;
            int is_p = 1;
            for (int d = 3; d * d <= p; d += 2) if ((p % d) == 0) { is_p = 0; break; }
            if (is_p) nm_primes[n_nmp++] = p;
        }
        int n_elig = 0;
        uint32_t ad_cap_nm = (bits >= 416) ? 8000000U : ((bits >= 240) ? 4000000U : 120000U);
        for (int i = 0; i < n_ads; ++i) {
            if (ads[i] <= ad_cap_nm) ++n_elig;
        }
        int max_sad = (bits >= 368) ? 1536 : 1024;
        int half_sad = max_sad / 2;
        int n_sad = 0;
        uint32_t small_ads[1536];
        if (n_elig <= max_sad) {
            for (int i = 0; i < n_ads && n_sad < max_sad; ++i) {
                if (ads[i] <= ad_cap_nm) small_ads[n_sad++] = ads[i];
            }
        } else {
            int kept = 0, rem_idx = 0;
            int rem_total = n_elig - half_sad;
            for (int i = 0; i < n_ads; ++i) {
                if (ads[i] > ad_cap_nm) continue;
                if (kept < half_sad) {
                    small_ads[n_sad++] = ads[i];
                    ++kept;
                } else {
                    int target_pos = ((n_sad - half_sad) * rem_total) / half_sad;
                    if (n_sad < max_sad && rem_idx >= target_pos) {
                        small_ads[n_sad++] = ads[i];
                    }
                    ++rem_idx;
                }
            }
        }
        uint64_t l1_lo = 800ULL, l1_hi = (bits >= 416) ? 2000000ULL : ((bits >= 352) ? 1200000ULL : ((bits >= 332) ? 900000ULL : ((bits >= 240) ? 480000ULL : 120000ULL)));

        #pragma omp parallel
        {
            NMHit loc[64];
            int n_loc = 0;
            for (int i = 0; i < 64; ++i) loc[i].score = 1e9;
            mpz_t q, rem;
            mpz_init(q); mpz_init(rem);

            #pragma omp for schedule(dynamic, 2)
            for (int ai = 0; ai < n_sad; ++ai) {
                uint32_t ad = small_ads[ai];
                mpz_tdiv_q_ui(q, N, (unsigned long)ad);
                mpz_root(q, q, (unsigned long)degree);
                mpz_pow_ui(rem, q, (unsigned long)degree);
                mpz_mul_ui(rem, rem, (unsigned long)ad);
                mpz_sub(rem, N, rem);
                double qd = mpz_get_d(q);
                double den_e = (double)degree * (double)ad * pow(qd, (double)(degree - 1));
                double e0 = (den_e > 1.0) ? (mpz_get_d(rem) / den_e) : 0.0;

                uint64_t rmat[460][5];
                int rcnt[460];
                uint64_t mh_mod[460];
                for (int pi = 0; pi < n_nmp; ++pi) {
                    uint64_t p = (uint64_t)nm_primes[pi];
                    rcnt[pi] = 0;
                    if ((ad % p) == 0ULL) continue;
                    int nr = (degree == 4)
                        ? ps_roots4_mod_p2(ad, N, p, rmat[pi])
                        : ps_roots5_mod_p2(ad, N, p, rmat[pi]);
                    if (nr > 0) {
                        rcnt[pi] = nr;
                        mh_mod[pi] = mpz_fdiv_ui(q, (unsigned long)(p * p));
                    }
                }
                for (int i = 0; i < n_nmp; ++i) {
                    if (rcnt[i] == 0) continue;
                    uint64_t p1 = (uint64_t)nm_primes[i], p1s = p1 * p1;
                    for (int j = i + 1; j < n_nmp; ++j) {
                        if (rcnt[j] == 0) continue;
                        uint64_t p2 = (uint64_t)nm_primes[j], p2s = p2 * p2;
                        uint64_t l1 = p1 * p2;
                        if (l1 < l1_lo || l1 > l1_hi) continue;
                        uint64_t l1s = p1s * p2s;
                        double inv_l1s = 1.0 / (double)l1s;
                        uint64_t inv1 = ps_invmod64(p1s % p2s, p2s);
                        if (inv1 == 0ULL) continue;
                        uint64_t mj_diff = (mh_mod[j] + p2s - (mh_mod[i] % p2s)) % p2s;
                        uint64_t mhl = (mh_mod[i] + p1s * ps_mulmod64(mj_diff, inv1, p2s)) % l1s;
                        for (int a = 0; a < rcnt[i]; ++a) {
                            uint64_t r1 = rmat[i][a];
                            uint64_t r1_p2s = r1 % p2s;
                            for (int b = 0; b < rcnt[j]; ++b) {
                                uint64_t r2 = rmat[j][b];
                                uint64_t dr = (r2 >= r1_p2s) ? (r2 - r1_p2s) : (p2s - (r1_p2s - r2));
                                uint64_t rcrt = r1 + p1s * ps_mulmod64(dr, inv1, p2s);
                                int64_t d0 = (int64_t)mhl - (int64_t)rcrt;
                                int64_t half = (int64_t)(l1s >> 1);
                                if (d0 > half) d0 -= (int64_t)l1s;
                                if (d0 < -half) d0 += (int64_t)l1s;
                                double val = (double)degree * (double)ad * ((double)d0 + e0) * inv_l1s;
                                double fe = fabs(val - nearbyint(val));
                                double sc = fe * pow((double)ad, 0.15);
                                if (n_loc < 64 || sc < loc[63].score) {
                                    int pos = (n_loc < 64) ? n_loc++ : 63;
                                    loc[pos] = (NMHit){sc, ad, l1, (int64_t)rcrt, 0};
                                    for (int k = pos; k > 0 && loc[k].score < loc[k - 1].score; --k) {
                                        NMHit t = loc[k]; loc[k] = loc[k - 1]; loc[k - 1] = t;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            #pragma omp critical(ps_nm_merge)
            {
                for (int i = 0; i < n_loc; ++i) {
                    if (n_nm_keep < nm_cap || loc[i].score < nm_top[nm_cap - 1].score) {
                        int pos = (n_nm_keep < nm_cap) ? n_nm_keep++ : (nm_cap - 1);
                        nm_top[pos] = loc[i];
                        for (int k = pos; k > 0 && nm_top[k].score < nm_top[k - 1].score; --k) {
                            NMHit t = nm_top[k]; nm_top[k] = nm_top[k - 1]; nm_top[k - 1] = t;
                        }
                    }
                }
            }
            mpz_clear(q); mpz_clear(rem);
        }
        qsort(nm_top, (size_t)n_nm_keep, sizeof(NMHit), cmp_nmhit_asc);

        if (bits >= 260 && nm3_top) {
            int a3_primes[256], n_a3p = 0;
            for (int p = 11; p < 3500 && n_a3p < 256; p += 2) {
                if ((p % degree) != 1) continue;
                int is_p = 1;
                for (int d = 3; d * d <= p; d += 2) if ((p % d) == 0) { is_p = 0; break; }
                if (is_p) a3_primes[n_a3p++] = p;
            }
            const int64_t B_DELTA = (bits >= 368) ? 2097152LL : 1048576LL;
            const size_t N_WIN = (size_t)(2 * B_DELTA + 1);
            const uint64_t l1_lo_a3 = 4000ULL, l1_hi_a3 = 30000000ULL;

            #pragma omp parallel
            {
                uint8_t *cnt = (uint8_t *)malloc(N_WIN);
                NMHit loc3[64];
                int n_loc3 = 0;
                for (int i = 0; i < 64; ++i) loc3[i].score = 1e9;
                mpz_t q, rem;
                mpz_init(q); mpz_init(rem);

                #pragma omp for schedule(dynamic, 2)
                for (int ai = 0; ai < n_sad; ++ai) {
                    if (!cnt) continue;
                    uint32_t ad = small_ads[ai];
                    mpz_tdiv_q_ui(q, N, (unsigned long)ad);
                    mpz_root(q, q, (unsigned long)degree);
                    mpz_pow_ui(rem, q, (unsigned long)degree);
                    mpz_mul_ui(rem, rem, (unsigned long)ad);
                    mpz_sub(rem, N, rem);
                    double qd = mpz_get_d(q);
                    double den_e = (double)degree * (double)ad * pow(qd, (double)(degree - 1));
                    double e0 = (den_e > 1.0) ? (mpz_get_d(rem) / den_e) : 0.0;
                    double e_real = (double)degree * (double)ad * e0;
                    int64_t E_center = (int64_t)llround(e_real);
                    if (E_center < 0) E_center = 0;

                    memset(cnt, 0, N_WIN);
                    uint64_t rmat3[256][5];
                    uint64_t base_pos[256][5];
                    uint64_t p2_arr[256];
                    int rcnt3[256];
                    int act_pi[256], n_act = 0;
                    double ad_pen = pow((double)ad, 0.15);

                    for (int pi = 0; pi < n_a3p; ++pi) {
                        uint64_t p = (uint64_t)a3_primes[pi];
                        rcnt3[pi] = 0;
                        if ((ad % p) == 0ULL) continue;
                        int nr = (degree == 4)
                            ? ps_roots4_mod_p2(ad, N, p, rmat3[pi])
                            : ps_roots5_mod_p2(ad, N, p, rmat3[pi]);
                        if (nr > 0) {
                            uint64_t p2 = p * p;
                            p2_arr[pi] = p2;
                            rcnt3[pi] = nr;
                            uint64_t mh_p2 = mpz_fdiv_ui(q, (unsigned long)p2);
                            uint64_t ec_mod = (uint64_t)E_center % p2;
                            act_pi[n_act++] = pi;
                            for (int rj = 0; rj < nr; ++rj) {
                                uint64_t r = rmat3[pi][rj];
                                uint64_t diff = (r >= mh_p2) ? (r - mh_p2) : (p2 - (mh_p2 - r));
                                uint64_t e_mod = (uint64_t)(((__uint128_t)((uint64_t)degree * (uint64_t)ad) * (__uint128_t)diff) % (__uint128_t)p2);
                                uint64_t dmod = (e_mod >= ec_mod) ? (e_mod - ec_mod) : (p2 - (ec_mod - e_mod));
                                uint64_t start = ((uint64_t)B_DELTA + dmod) % p2;
                                base_pos[pi][rj] = start;
                                for (uint64_t pos = start; pos < (uint64_t)N_WIN; pos += p2) {
                                    if (cnt[pos] < 255) cnt[pos]++;
                                }
                            }
                        }
                    }

                    size_t n_u64 = N_WIN / 8;
                    for (size_t ui = 0; ui <= n_u64; ++ui) {
                        size_t bpos = ui * 8;
                        size_t lim = 8;
                        if (ui < n_u64) {
                            uint64_t w;
                            memcpy(&w, cnt + bpos, 8);
                            uint64_t mask3 = (w & 0xFCFCFCFCFCFCFCFCULL) | ((w & 0x0101010101010101ULL) & ((w >> 1) & 0x0101010101010101ULL));
                            if (!mask3) continue;
                        } else {
                            lim = N_WIN - bpos;
                        }
                        for (size_t off = 0; off < lim; ++off) {
                            size_t pos = bpos + off;
                            if (cnt[pos] < 3) continue;
                            uint64_t hits[16];
                            int nh = 0;
                            for (int ai_p = 0; ai_p < n_act; ++ai_p) {
                                int pi = act_pi[ai_p];
                                uint64_t p2 = p2_arr[pi];
                                uint64_t rem_p = (uint64_t)pos % p2;
                                int nr = rcnt3[pi];
                                int matched = 0;
                                for (int rj = 0; rj < nr; ++rj) {
                                    if (rem_p == base_pos[pi][rj]) { matched = 1; break; }
                                }
                                if (matched) {
                                    hits[nh++] = (uint64_t)a3_primes[pi];
                                    if (nh >= 16) break;
                                }
                            }
                            if (nh < 3) continue;
                            int64_t Delta = (int64_t)pos - B_DELTA;
                            int64_t E_int = E_center + Delta;
                            double de = fabs((double)Delta + ((double)E_center - e_real));
                            for (int a = 0; a < nh; ++a) {
                                for (int b = a + 1; b < nh; ++b) {
                                    uint64_t l12 = hits[a] * hits[b];
                                    if (l12 > l1_hi_a3) continue;
                                    for (int c = b + 1; c < nh; ++c) {
                                        uint64_t l1 = l12 * hits[c];
                                        if (l1 < l1_lo_a3 || l1 > l1_hi_a3) continue;
                                        double fe = de / ((double)l1 * (double)l1);
                                        double sc = fe * ad_pen;
                                        if (n_loc3 < 64 || sc < loc3[63].score) {
                                            int lpos = (n_loc3 < 64) ? n_loc3++ : 63;
                                            loc3[lpos] = (NMHit){sc, ad, l1, E_int, 1};
                                            for (int k = lpos; k > 0 && loc3[k].score < loc3[k - 1].score; --k) {
                                                NMHit t = loc3[k]; loc3[k] = loc3[k - 1]; loc3[k - 1] = t;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                #pragma omp critical(ps_nm3_merge)
                {
                    for (int i = 0; i < n_loc3; ++i) {
                        if (n_nm3_keep < nm3_cap || loc3[i].score < nm3_top[nm3_cap - 1].score) {
                            int pos = (n_nm3_keep < nm3_cap) ? n_nm3_keep++ : (nm3_cap - 1);
                            nm3_top[pos] = loc3[i];
                            for (int k = pos; k > 0 && nm3_top[k].score < nm3_top[k - 1].score; --k) {
                                NMHit t = nm3_top[k]; nm3_top[k] = nm3_top[k - 1]; nm3_top[k - 1] = t;
                            }
                        }
                    }
                }
                free(cnt);
                mpz_clear(q); mpz_clear(rem);
            }
            qsort(nm3_top, (size_t)n_nm3_keep, sizeof(NMHit), cmp_nmhit_asc);
        }
    }

    /* 4. Build concrete Stage-1 candidates from Pool B + Pool A2 + Pool A3, rank by quick Murphy-E */
    int cap_s1 = (bits >= 368) ? 1600 : ((bits >= 352) ? 1300 : ((bits >= 332) ? 1060 : 660));
    PSCand *s1 = (PSCand *)calloc((size_t)cap_s1, sizeof(PSCand));
    if (!s1) { free(nm_top); free(nm3_top); for (int i = 0; i < n_ads; ++i) mpz_clear(mon_hits[i].m); free(mon_hits); free(ads); mpz_clear(N); return -2; }
    for (int i = 0; i < cap_s1; ++i) {
        s1[i].deg = degree;
        mpz_init(s1[i].l0);
        for (int c = 0; c < PS_MAX_COEFF; ++c) mpz_init(s1[i].c[c]);
    }
    int n_s1 = 0;
    int n_mon_lim = (bits >= 332) ? 340 : 220;
    int n_mon_take = (n_ads < n_mon_lim) ? n_ads : n_mon_lim;
    for (int i = 0; i < n_mon_take && n_s1 < cap_s1; ++i) {
        if (mon_hits[i].score >= 1e17) break;
        if (ps_build_monic_cand(N, degree, mon_hits[i].ad, mon_hits[i].m, s1[n_s1].c)) {
            mpz_set(s1[n_s1].l0, mon_hits[i].m);
            s1[n_s1].l1 = 1ULL;
            ++n_s1;
        }
    }
    int n_nm_take_lim = (bits >= 368) ? 560 : ((bits >= 352) ? 480 : ((bits >= 332) ? 360 : 220));
    int n_nm_take = (n_nm_keep < n_nm_take_lim) ? n_nm_keep : n_nm_take_lim;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n_nm_take; ++i) {
        mpz_t f_loc[PS_MAX_COEFF], l0_loc;
        mpz_init(l0_loc);
        for (int c = 0; c < PS_MAX_COEFF; ++c) mpz_init(f_loc[c]);
        uint64_t l1 = nm_top[i].l1;
        if (ps_build_nonmonic_cand(N, degree, nm_top[i].ad, l1, (uint64_t)nm_top[i].e_or_rcrt, f_loc, l0_loc)) {
            int slot = -1;
            #pragma omp critical(ps_s1_add)
            {
                if (n_s1 < cap_s1) slot = n_s1++;
            }
            if (slot >= 0) {
                for (int c = 0; c <= degree; ++c) mpz_set(s1[slot].c[c], f_loc[c]);
                mpz_set(s1[slot].l0, l0_loc);
                s1[slot].l1 = l1;
            }
        }
        mpz_clear(l0_loc);
        for (int c = 0; c < PS_MAX_COEFF; ++c) mpz_clear(f_loc[c]);
    }
    int n_nm3_take_lim = (bits >= 368) ? 520 : ((bits >= 352) ? 440 : ((bits >= 332) ? 360 : 220));
    int n_nm3_take = (n_nm3_keep < n_nm3_take_lim) ? n_nm3_keep : n_nm3_take_lim;
    if (nm3_top && n_nm3_take > 0) {
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < n_nm3_take; ++i) {
            mpz_t f_loc[PS_MAX_COEFF], l0_loc;
            mpz_init(l0_loc);
            for (int c = 0; c < PS_MAX_COEFF; ++c) mpz_init(f_loc[c]);
            uint64_t l1 = nm3_top[i].l1;
            if (ps_build_nonmonic_from_E(N, degree, nm3_top[i].ad, l1, nm3_top[i].e_or_rcrt, f_loc, l0_loc)) {
                int slot = -1;
                #pragma omp critical(ps_s1_add)
                {
                    if (n_s1 < cap_s1) slot = n_s1++;
                }
                if (slot >= 0) {
                    for (int c = 0; c <= degree; ++c) mpz_set(s1[slot].c[c], f_loc[c]);
                    mpz_set(s1[slot].l0, l0_loc);
                    s1[slot].l1 = l1;
                }
            }
            mpz_clear(l0_loc);
            for (int c = 0; c < PS_MAX_COEFF; ++c) mpz_clear(f_loc[c]);
        }
    }
    free(nm_top);
    free(nm3_top);
    for (int i = 0; i < n_ads; ++i) mpz_clear(mon_hits[i].m);
    free(mon_hits);
    free(ads);

    /* Quick Stage-1 evaluation (alpha_80 + 3-skew Murphy-E) */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < n_s1; ++i) {
        mpz_t g[2];
        mpz_init(g[0]); mpz_init(g[1]);
        mpz_neg(g[0], s1[i].l0);
        mpz_set_ui(g[1], (unsigned long)s1[i].l1);
        double alq = ps_murphy_alpha(s1[i].c, degree, alpha_primes, n_ap_quick, alpha_logp);
        double sk0 = ps_initial_skew_est(s1[i].c, degree);
        double lsc_g = 0.0, sg[2], lsc_f = 0.0, sf[PS_MAX_COEFF];
        ps_scale_poly(g, 1, &lsc_g, sg);
        ps_scale_poly(s1[i].c, degree, &lsc_f, sf);
        double best_e = -1.0, best_s = sk0;
        const double mults[4] = {0.25, 0.65, 1.0, 2.2};
        double max_sk_s1 = fmax(2048.0, fmin(400000.0, 0.25 * q_avg));
        for (int m = 0; m < 4; ++m) {
            double st = fmax(1.0, fmin(max_sk_s1, sk0 * mults[m]));
            double ev = ps_murphy_e_scaled(lsc_g, sg, lsc_f, sf, degree, st, b0, b1, area, q_avg, alq);
            if (ev > best_e) { best_e = ev; best_s = st; }
        }
        s1[i].skew = best_s;
        s1[i].alpha = alq;
        s1[i].murphy_e = best_e;
        mpz_clear(g[0]); mpz_clear(g[1]);
    }

    /* Sort Stage-1 indices by murphy_e descending */
    int *ord1 = (int *)malloc((size_t)(n_s1 > 0 ? n_s1 : 1) * sizeof(int));
    for (int i = 0; i < n_s1; ++i) ord1[i] = i;
    for (int i = 0; i < n_s1; ++i) {
        int bi = i;
        for (int j = i + 1; j < n_s1; ++j) if (s1[ord1[j]].murphy_e > s1[ord1[bi]].murphy_e) bi = j;
        if (bi != i) { int t = ord1[i]; ord1[i] = ord1[bi]; ord1[bi] = t; }
    }

    /* 5. Stage 2: Native C99 + OpenMP 2D/3D Root-Sieve across top K Stage-1 candidates */
    int n_s2 = (bits <= 180) ? 28 : ((bits >= 368) ? 240 : ((bits >= 344) ? 200 : ((bits >= 332) ? 140 : ((bits >= 280) ? 64 : 52))));
    if (n_s2 > n_s1) n_s2 = n_s1;
    int U_MAX = (bits <= 180) ? 16 : ((bits >= 332) ? 48 : ((bits >= 280) ? 36 : 24));
    int V_MAX = (bits <= 180) ? 128 : ((bits >= 368) ? 2048 : ((bits >= 332) ? 1024 : ((bits >= 280) ? 768 : 512)));
    int NU = 2 * U_MAX + 1;
    int NV = 2 * V_MAX + 1;
    int n_peaks = (bits <= 180) ? 16 : 24;
    int w_slots = (degree == 5) ? ((bits >= 352) ? 8 : ((bits >= 320) ? 5 : 3)) : 1;

    RotHit *rot_pool = (RotHit *)malloc((size_t)(n_s2 * w_slots * (n_peaks + 1) + 16) * sizeof(RotHit));
    int n_rot_pool = 0;

    #pragma omp parallel
    {
        float *grid = (float *)malloc((size_t)(NU * NV) * sizeof(float));
        mpz_t g[2], f_base[PS_MAX_COEFF], f_rot[PS_MAX_COEFF], t1, t2, g_c;
        mpz_init(g[0]); mpz_init(g[1]); mpz_init(t1); mpz_init(t2); mpz_init(g_c);
        for (int c = 0; c < PS_MAX_COEFF; ++c) { mpz_init(f_base[c]); mpz_init(f_rot[c]); }

        #pragma omp for schedule(dynamic, 1)
        for (int si = 0; si < n_s2; ++si) {
            if (!grid || !rot_pool) continue;
            int idx = ord1[si];
            const PSCand *pc = &s1[idx];
            mpz_neg(g[0], pc->l0);
            mpz_set_ui(g[1], (unsigned long)pc->l1);

            int w_list[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int n_w = 1;
            if (degree == 5) {
                int w_lim = (bits >= 368) ? 32 : ((bits >= 320) ? 20 : 8);
                double w_scores[8] = {-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0};
                int w_best[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                int n_wb = 0;
                double lsc_g = 0.0, sg[2];
                ps_scale_poly(g, 1, &lsc_g, sg);
                double max_sk_w = fmax(2048.0, fmin(400000.0, 0.25 * q_avg));
                for (int w = -w_lim; w <= w_lim; ++w) {
                    for (int c = 0; c <= degree; ++c) mpz_set(f_base[c], pc->c[c]);
                    if (w != 0) {
                        mpz_mul_si(t1, pc->l0, (long)w);
                        mpz_sub(f_base[2], f_base[2], t1);
                        mpz_set_ui(t1, (unsigned long)pc->l1);
                        mpz_mul_si(t1, t1, (long)w);
                        mpz_add(f_base[3], f_base[3], t1);
                    }
                    mpz_abs(g_c, f_base[0]);
                    for (int c = 1; c <= degree && mpz_cmp_ui(g_c, 1UL) > 0; ++c) mpz_gcd(g_c, g_c, f_base[c]);
                    if (mpz_cmp_ui(g_c, 1UL) != 0) continue;
                    double alq = ps_murphy_alpha(f_base, degree, alpha_primes, n_ap_quick, alpha_logp);
                    double sk0 = (w == 0) ? pc->skew : ps_initial_skew_est(f_base, degree);
                    double lsc_f = 0.0, sf[PS_MAX_COEFF];
                    ps_scale_poly(f_base, degree, &lsc_f, sf);
                    double best_ew = -1.0;
                    const double mults_w[3] = {0.65, 1.0, 1.5};
                    for (int m = 0; m < 3; ++m) {
                        double st = fmax(1.0, fmin(max_sk_w, sk0 * mults_w[m]));
                        double ev = ps_murphy_e_scaled(lsc_g, sg, lsc_f, sf, degree, st, b0, b1, area, q_avg, alq);
                        if (ev > best_ew) best_ew = ev;
                    }
                    if (n_wb < w_slots || best_ew > w_scores[w_slots - 1]) {
                        int pos = (n_wb < w_slots) ? n_wb++ : (w_slots - 1);
                        w_scores[pos] = best_ew;
                        w_best[pos] = w;
                        for (int k = pos; k > 0 && w_scores[k] > w_scores[k - 1]; --k) {
                            double ts = w_scores[k]; w_scores[k] = w_scores[k - 1]; w_scores[k - 1] = ts;
                            int tw = w_best[k]; w_best[k] = w_best[k - 1]; w_best[k - 1] = tw;
                        }
                    }
                }
                if (n_wb > 0) {
                    n_w = n_wb;
                    int has_w0 = 0;
                    for (int i = 0; i < n_w; ++i) {
                        w_list[i] = w_best[i];
                        if (w_list[i] == 0) has_w0 = 1;
                    }
                    if (!has_w0) {
                        if (n_w < w_slots) w_list[n_w++] = 0;
                        else w_list[w_slots - 1] = 0;
                    }
                }
            }

            for (int wi = 0; wi < n_w; ++wi) {
                int w = w_list[wi];
                for (int c = 0; c <= degree; ++c) mpz_set(f_base[c], pc->c[c]);
                if (w != 0) {
                    mpz_mul_si(t1, pc->l0, (long)w);
                    mpz_sub(f_base[2], f_base[2], t1);
                    mpz_set_ui(t1, (unsigned long)pc->l1);
                    mpz_mul_si(t1, t1, (long)w);
                    mpz_add(f_base[3], f_base[3], t1);
                }

                memset(grid, 0, (size_t)(NU * NV) * sizeof(float));
                for (int pi = 0; pi < n_ap_sieve; ++pi) {
                    int p = alpha_primes[pi];
                    float wp = (float)((double)p * alpha_logp[pi] / ((double)p * (double)p - 1.0));
                    uint32_t l0p = (uint32_t)mpz_fdiv_ui(pc->l0, (unsigned long)p);
                    uint32_t l1p = (uint32_t)(pc->l1 % (uint64_t)p);
                    uint32_t cp[PS_MAX_COEFF];
                    for (int c = 0; c <= degree; ++c) cp[c] = (uint32_t)mpz_fdiv_ui(f_base[c], (unsigned long)p);
                    int v_mod_off = (V_MAX % p);

                    for (int r = 0; r < p; ++r) {
                        uint32_t gp = (uint32_t)(((uint64_t)l1p * (uint64_t)r + (uint64_t)p - (uint64_t)l0p) % (uint64_t)p);
                        if (gp == 0U) continue;
                        uint64_t fv = cp[degree];
                        for (int c = degree - 1; c >= 0; --c) fv = (fv * (uint64_t)r + cp[c]) % (uint64_t)p;
                        uint64_t invg = ps_invmod64((uint64_t)gp, (uint64_t)p);
                        uint32_t cr = (uint32_t)(((uint64_t)p - (fv % (uint64_t)p)) * invg % (uint64_t)p);
                        int u_mod = ((-U_MAX) % p + p) % p;
                        for (int ui = 0; ui < NU; ++ui) {
                            int v0 = (int)(((int64_t)cr - (int64_t)u_mod * (int64_t)r + (int64_t)v_mod_off) % (int64_t)p);
                            if (v0 < 0) v0 += p;
                            float *row = grid + ui * NV;
                            for (int vi = v0; vi < NV; vi += p) row[vi] += wp;
                            ++u_mod;
                            if (u_mod == p) u_mod = 0;
                        }
                    }
                }

                /* Pick top n_peaks + (0, 0) using tiny fixed heap, then exact Murphy-E(400) */
                RotHit topk[32];
                int nt = 0;
                for (int ui = 0; ui < NU; ++ui) {
                    for (int vi = 0; vi < NV; ++vi) {
                        double val = (double)grid[ui * NV + vi];
                        if (nt < n_peaks || val > topk[nt - 1].e_val) {
                            int pos = (nt < n_peaks) ? nt++ : (n_peaks - 1);
                            topk[pos] = (RotHit){val, idx, ui - U_MAX, vi - V_MAX, w};
                            for (int k = pos; k > 0 && topk[k].e_val > topk[k - 1].e_val; --k) {
                                RotHit t = topk[k]; topk[k] = topk[k - 1]; topk[k - 1] = t;
                            }
                        }
                    }
                }
                int has00 = 0;
                for (int k = 0; k < nt; ++k) if (topk[k].u == 0 && topk[k].v == 0) has00 = 1;
                if (!has00) topk[nt++] = (RotHit){0.0, idx, 0, 0, w};

                for (int k = 0; k < nt; ++k) {
                    int u = topk[k].u, v = topk[k].v;
                    for (int c = 0; c <= degree; ++c) mpz_set(f_rot[c], f_base[c]);
                    /* + (u*x + v)*(l1*x - l0) = (u*l1) x^2 + (v*l1 - u*l0) x - v*l0 */
                    mpz_mul_si(t1, pc->l0, (long)v);
                    mpz_sub(f_rot[0], f_rot[0], t1);
                    mpz_set_ui(t1, (unsigned long)pc->l1);
                    mpz_mul_si(t1, t1, (long)v);
                    mpz_mul_si(t2, pc->l0, (long)u);
                    mpz_sub(t1, t1, t2);
                    mpz_add(f_rot[1], f_rot[1], t1);
                    mpz_set_ui(t1, (unsigned long)pc->l1);
                    mpz_mul_si(t1, t1, (long)u);
                    mpz_add(f_rot[2], f_rot[2], t1);

                    /* Ensure content gcd(f_rot) == 1 so |Res(g, f_rot)| == N */
                    mpz_abs(g_c, f_rot[0]);
                    for (int c = 1; c <= degree && mpz_cmp_ui(g_c, 1UL) > 0; ++c) {
                        mpz_gcd(g_c, g_c, f_rot[c]);
                    }
                    if (mpz_cmp_ui(g_c, 1UL) != 0) continue;

                    double al = ps_murphy_alpha(f_rot, degree, alpha_primes, n_ap_full, alpha_logp);
                    double sk0 = (u == 0 && v == 0 && w == 0) ? pc->skew : ps_initial_skew_est(f_rot, degree);
                    double opt_e = 0.0;
                    (void)ps_optimize_joint_skew(g, f_rot, degree, b0, b1, area, q_avg, al, sk0, &opt_e);

                    #pragma omp critical(ps_rot_add)
                    {
                        rot_pool[n_rot_pool++] = (RotHit){opt_e, idx, u, v, w};
                    }
                }
            }
        }
        mpz_clear(g[0]); mpz_clear(g[1]); mpz_clear(t1); mpz_clear(t2); mpz_clear(g_c);
        for (int c = 0; c < PS_MAX_COEFF; ++c) { mpz_clear(f_base[c]); mpz_clear(f_rot[c]); }
        free(grid);
    }

    qsort(rot_pool, (size_t)n_rot_pool, sizeof(RotHit), cmp_rothit_desc);

    /* 6. Format top max_out distinct results into out_buf */
    /* Format per line: "f0,f1,...,fd|g0,g1|l0|l1|skew|alpha|murphy_e\n" (signed hex via gmp +/-x) */
    size_t pos = 0;
    out_buf[0] = '\0';
    int emitted = 0;
    mpz_t g_f[2], fr[PS_MAX_COEFF], t1, t2, g_c;
    mpz_init(g_f[0]); mpz_init(g_f[1]); mpz_init(t1); mpz_init(t2); mpz_init(g_c);
    for (int c = 0; c < PS_MAX_COEFF; ++c) mpz_init(fr[c]);

    for (int ri = 0; ri < n_rot_pool && emitted < max_out; ++ri) {
        const PSCand *pc = &s1[rot_pool[ri].cand_idx];
        int u = rot_pool[ri].u, v = rot_pool[ri].v, w = rot_pool[ri].w;
        for (int c = 0; c <= degree; ++c) mpz_set(fr[c], pc->c[c]);
        mpz_mul_si(t1, pc->l0, (long)v); mpz_sub(fr[0], fr[0], t1);
        mpz_set_ui(t1, (unsigned long)pc->l1); mpz_mul_si(t1, t1, (long)v);
        mpz_mul_si(t2, pc->l0, (long)u); mpz_sub(t1, t1, t2);
        mpz_add(fr[1], fr[1], t1);
        mpz_set_ui(t1, (unsigned long)pc->l1); mpz_mul_si(t1, t1, (long)u);
        mpz_add(fr[2], fr[2], t1);
        if (w != 0 && degree >= 5) {
            mpz_mul_si(t1, pc->l0, (long)w); mpz_sub(fr[2], fr[2], t1);
            mpz_set_ui(t1, (unsigned long)pc->l1); mpz_mul_si(t1, t1, (long)w);
            mpz_add(fr[3], fr[3], t1);
        }
        mpz_abs(g_c, fr[0]);
        for (int c = 1; c <= degree && mpz_cmp_ui(g_c, 1UL) > 0; ++c) mpz_gcd(g_c, g_c, fr[c]);
        if (mpz_cmp_ui(g_c, 1UL) != 0) continue;

        mpz_neg(g_f[0], pc->l0);
        mpz_set_ui(g_f[1], (unsigned long)pc->l1);

        double al = ps_murphy_alpha(fr, degree, alpha_primes, n_ap_full, alpha_logp);
        double sk0 = (u == 0 && v == 0 && w == 0) ? pc->skew : ps_initial_skew_est(fr, degree);
        double opt_e = 0.0;
        double opt_sk = ps_optimize_joint_skew(g_f, fr, degree, b0, b1, area, q_avg, al, sk0, &opt_e);

        char line[8192];
        size_t lp = 0;
        for (int c = 0; c <= degree; ++c) {
            char *hs = mpz_get_str(NULL, 16, fr[c]);
            int nch = snprintf(line + lp, sizeof(line) - lp, "%s%s", hs, (c < degree ? "," : "|"));
            free(hs);
            if (nch < 0 || lp + (size_t)nch >= sizeof(line)) break;
            lp += (size_t)nch;
        }
        char *g0s = mpz_get_str(NULL, 16, g_f[0]);
        char *g1s = mpz_get_str(NULL, 16, g_f[1]);
        char *l0s = mpz_get_str(NULL, 16, pc->l0);
        int nch = snprintf(
            line + lp, sizeof(line) - lp, "%s,%s|%s|%llx|%.17g|%.17g|%.17g\n",
            g0s, g1s, l0s, (unsigned long long)pc->l1, opt_sk, al, opt_e
        );
        free(g0s); free(g1s); free(l0s);
        if (nch > 0 && lp + (size_t)nch < sizeof(line) && pos + lp + (size_t)nch + 1 < out_buf_sz) {
            memcpy(out_buf + pos, line, lp + (size_t)nch);
            pos += lp + (size_t)nch;
            out_buf[pos] = '\0';
            ++emitted;
        }
    }

    mpz_clear(g_f[0]); mpz_clear(g_f[1]); mpz_clear(t1); mpz_clear(t2); mpz_clear(g_c);
    for (int c = 0; c < PS_MAX_COEFF; ++c) mpz_clear(fr[c]);
    free(rot_pool);
    free(ord1);
    for (int i = 0; i < cap_s1; ++i) {
        mpz_clear(s1[i].l0);
        for (int c = 0; c < PS_MAX_COEFF; ++c) mpz_clear(s1[i].c[c]);
    }
    free(s1);
    mpz_clear(N);
    return emitted;
}
