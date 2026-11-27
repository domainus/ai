#define _GNU_SOURCE
#include <gmp.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c_gf2_lanczos.h"

/* ========================================================================= */
/* 64-bit / 128-bit Modular Arithmetic, Primality, Roots Mod p               */
/* ========================================================================= */

static inline uint64_t gnfs_mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)m);
}

static uint64_t gnfs_powmod64(uint64_t base, uint64_t exp, uint64_t m) {
    uint64_t res = 1ULL % m;
    uint64_t b = base % m;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = gnfs_mulmod64(res, b, m);
        b = gnfs_mulmod64(b, b, m);
        exp >>= 1ULL;
    }
    return res;
}

static uint64_t gnfs_gcd64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t gnfs_invmod_p(uint64_t a, uint64_t p) {
    a %= p;
    if (a == 0ULL) return 0ULL;
    return gnfs_powmod64(a, p - 2ULL, p);
}

static int gnfs_legendre64(uint64_t a, uint64_t p) {
    a %= p;
    if (a == 0ULL) return 0;
    if (p == 2ULL) return 1;
    uint64_t r = gnfs_powmod64(a, (p - 1ULL) >> 1ULL, p);
    return (r == 1ULL) ? 1 : -1;
}

static uint64_t gnfs_tonelli64(uint64_t n, uint64_t p) {
    n %= p;
    if (p == 2ULL || n == 0ULL) return n;
    if ((p & 3ULL) == 3ULL) return gnfs_powmod64(n, (p + 1ULL) >> 2ULL, p);
    uint64_t q = p - 1ULL;
    int s = __builtin_ctzll(q);
    q >>= s;
    uint64_t z = 2ULL;
    while (gnfs_legendre64(z, p) != -1) ++z;
    uint64_t m = (uint64_t)s;
    uint64_t c = gnfs_powmod64(z, q, p);
    uint64_t t = gnfs_powmod64(n, q, p);
    uint64_t r = gnfs_powmod64(n, (q + 1ULL) >> 1ULL, p);
    while (t != 1ULL) {
        uint64_t tt = t;
        uint64_t i = 0ULL;
        while (tt != 1ULL) {
            tt = gnfs_mulmod64(tt, tt, p);
            ++i;
            if (i >= m) return 0ULL;
        }
        uint64_t b = gnfs_powmod64(c, 1ULL << (m - i - 1ULL), p);
        m = i;
        c = gnfs_mulmod64(b, b, p);
        t = gnfs_mulmod64(t, c, p);
        r = gnfs_mulmod64(r, b, p);
    }
    return r;
}

static int gnfs_mr64(uint64_t n) {
    if (n < 2ULL) return 0;
    static const uint64_t sp[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; ++i) {
        if (n == sp[i]) return 1;
        if (n % sp[i] == 0ULL) return 0;
    }
    uint64_t d = n - 1ULL;
    int s = __builtin_ctzll(d);
    d >>= s;
    for (int i = 0; i < 12; ++i) {
        uint64_t a = sp[i];
        if (a >= n) break;
        uint64_t x = gnfs_powmod64(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        int wit = 1;
        for (int r = 1; r < s; ++r) {
            x = gnfs_mulmod64(x, x, n);
            if (x == n - 1ULL) { wit = 0; break; }
        }
        if (wit) return 0;
    }
    return 1;
}

static uint64_t gnfs_brent64(uint64_t n, int max_steps) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    static const uint64_t cvals[3] = {1ULL, 3ULL, 5ULL};
    for (int ci = 0; ci < 3; ++ci) {
        uint64_t c = cvals[ci];
        uint64_t y = c + 1ULL, r = 1ULL, q = 1ULL, g = 1ULL, x = y, ys = y;
        int steps = 0;
        while (g == 1ULL && steps < max_steps) {
            x = y;
            for (uint64_t k = 0; k < r; ++k) y = (gnfs_mulmod64(y, y, n) + c) % n;
            uint64_t k = 0;
            while (k < r && g == 1ULL && steps < max_steps) {
                ys = y;
                uint64_t lim = r - k;
                if (lim > 32ULL) lim = 32ULL;
                if (lim > (uint64_t)(max_steps - steps)) lim = (uint64_t)(max_steps - steps);
                for (uint64_t j = 0; j < lim; ++j) {
                    y = (gnfs_mulmod64(y, y, n) + c) % n;
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = gnfs_mulmod64(q, diff, n);
                }
                steps += (int)lim;
                g = gnfs_gcd64(q, n);
                k += lim;
            }
            r <<= 1ULL;
        }
        if (g == n) {
            for (int guard = 0; guard < max_steps + 64; ++guard) {
                ys = (gnfs_mulmod64(ys, ys, n) + c) % n;
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = gnfs_gcd64(diff, n);
                if (g > 1ULL) break;
            }
        }
        if (1ULL < g && g < n) return g;
    }
    return 0ULL;
}

static int gnfs_sieve_primes_upto(int limit, uint32_t **out_primes) {
    if (limit < 2) limit = 2;
    uint8_t *comp = (uint8_t *)calloc((size_t)(limit + 1), 1);
    if (!comp) return -1;
    int sq = (int)sqrt((double)limit);
    for (int p = 3; p <= sq; p += 2) {
        if (!comp[p]) {
            for (int j = p * p; j <= limit; j += 2 * p) comp[j] = 1;
        }
    }
    int cnt = 1;
    for (int p = 3; p <= limit; p += 2) {
        if (!comp[p]) ++cnt;
    }
    uint32_t *pr = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    if (!pr) { free(comp); return -1; }
    pr[0] = 2U;
    int wi = 1;
    for (int p = 3; p <= limit; p += 2) {
        if (!comp[p]) pr[wi++] = (uint32_t)p;
    }
    free(comp);
    *out_primes = pr;
    return cnt;
}

/* ========================================================================= */
/* Small Polynomial Algebra over F_p (degree <= 6 for Cantor-Zassenhaus)     */
/* ========================================================================= */

typedef struct {
    int deg;
    uint64_t c[8];
} PolyFp;

static void polyfp_trim(PolyFp *a, uint64_t p) {
    for (int i = 0; i <= a->deg; ++i) a->c[i] %= p;
    while (a->deg > 0 && a->c[a->deg] == 0ULL) a->deg--;
    if (a->deg == 0 && a->c[0] == 0ULL) a->deg = -1;
}

static void polyfp_rem(const PolyFp *a_in, const PolyFp *mod_p, uint64_t p, PolyFp *out) {
    PolyFp r = *a_in;
    polyfp_trim(&r, p);
    if (mod_p->deg <= 0) {
        out->deg = -1;
        return;
    }
    uint64_t inv_lc = gnfs_invmod_p(mod_p->c[mod_p->deg], p);
    while (r.deg >= mod_p->deg) {
        int shift = r.deg - mod_p->deg;
        uint64_t fac = gnfs_mulmod64(r.c[r.deg], inv_lc, p);
        for (int i = 0; i <= mod_p->deg; ++i) {
            uint64_t sub = gnfs_mulmod64(fac, mod_p->c[i], p);
            r.c[i + shift] = (r.c[i + shift] >= sub) ? (r.c[i + shift] - sub) : (r.c[i + shift] + p - sub);
        }
        polyfp_trim(&r, p);
    }
    *out = r;
}

static void polyfp_gcd(PolyFp a, PolyFp b, uint64_t p, PolyFp *out) {
    polyfp_trim(&a, p);
    polyfp_trim(&b, p);
    while (b.deg >= 0) {
        PolyFp r;
        polyfp_rem(&a, &b, p, &r);
        a = b;
        b = r;
    }
    if (a.deg >= 0) {
        uint64_t inv = gnfs_invmod_p(a.c[a.deg], p);
        for (int i = 0; i <= a.deg; ++i) a.c[i] = gnfs_mulmod64(a.c[i], inv, p);
    }
    *out = a;
}

static void polyfp_mul_mod(const PolyFp *a, const PolyFp *b, const PolyFp *mod_p, uint64_t p, PolyFp *out) {
    PolyFp tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.deg = (a->deg >= 0 && b->deg >= 0) ? (a->deg + b->deg) : -1;
    if (tmp.deg < 0) {
        *out = tmp;
        return;
    }
    for (int i = 0; i <= a->deg; ++i) {
        if (a->c[i] == 0ULL) continue;
        for (int j = 0; j <= b->deg; ++j) {
            if (b->c[j] == 0ULL) continue;
            uint64_t pr = gnfs_mulmod64(a->c[i], b->c[j], p);
            tmp.c[i + j] += pr;
            if (tmp.c[i + j] >= p) tmp.c[i + j] -= p;
        }
    }
    polyfp_rem(&tmp, mod_p, p, out);
}

static void polyfp_pow_mod(const PolyFp *base, uint64_t exp, const PolyFp *mod_p, uint64_t p, PolyFp *out) {
    PolyFp res, cur;
    memset(&res, 0, sizeof(res));
    res.deg = 0;
    res.c[0] = 1ULL;
    cur = *base;
    polyfp_rem(&cur, mod_p, p, &cur);
    while (exp > 0ULL) {
        if (exp & 1ULL) polyfp_mul_mod(&res, &cur, mod_p, p, &res);
        exp >>= 1ULL;
        if (exp > 0ULL) polyfp_mul_mod(&cur, &cur, mod_p, p, &cur);
    }
    *out = res;
}

/* Return distinct affine roots in [0, p) of deg <= 3 polynomial mod prime p. */
static int poly_roots_mod_p_u64(const mpz_t *f_coeffs, int deg, uint64_t p, uint64_t *roots_out) {
    uint64_t c[4] = {0, 0, 0, 0};
    for (int i = 0; i <= deg && i < 4; ++i) {
        c[i] = (uint64_t)mpz_fdiv_ui(f_coeffs[i], p);
    }
    int d = deg;
    while (d > 0 && c[d] == 0ULL) --d;
    if (d <= 0) return 0;

    if (d == 1) {
        uint64_t r = gnfs_mulmod64((c[0] == 0ULL) ? 0ULL : (p - c[0]), gnfs_invmod_p(c[1], p), p);
        roots_out[0] = r;
        return 1;
    }

    if (p <= 31ULL) {
        int nr = 0;
        for (uint64_t x = 0ULL; x < p; ++x) {
            uint64_t acc = 0ULL;
            for (int i = d; i >= 0; --i) acc = (gnfs_mulmod64(acc, x, p) + c[i]) % p;
            if (acc == 0ULL) roots_out[nr++] = x;
        }
        return nr;
    }

    if (d == 2) {
        uint64_t a2 = c[2], a1 = c[1], a0 = c[0];
        uint64_t disc = gnfs_mulmod64(a1, a1, p);
        uint64_t four_ac = gnfs_mulmod64(4ULL % p, gnfs_mulmod64(a2, a0, p), p);
        disc = (disc >= four_ac) ? (disc - four_ac) : (disc + p - four_ac);
        if (disc == 0ULL) {
            uint64_t r = gnfs_mulmod64((a1 == 0ULL) ? 0ULL : (p - a1), gnfs_invmod_p(gnfs_mulmod64(2ULL, a2, p), p), p);
            roots_out[0] = r;
            return 1;
        }
        if (gnfs_legendre64(disc, p) != 1) return 0;
        uint64_t sq = gnfs_tonelli64(disc, p);
        uint64_t inv2a = gnfs_invmod_p(gnfs_mulmod64(2ULL, a2, p), p);
        uint64_t neg_a1 = (a1 == 0ULL) ? 0ULL : (p - a1);
        uint64_t r1 = gnfs_mulmod64((neg_a1 + sq) % p, inv2a, p);
        uint64_t r2 = gnfs_mulmod64((neg_a1 + p - sq) % p, inv2a, p);
        if (r1 <= r2) { roots_out[0] = r1; roots_out[1] = r2; }
        else { roots_out[0] = r2; roots_out[1] = r1; }
        return (r1 == r2) ? 1 : 2;
    }

    /* d == 3 Cantor-Zassenhaus */
    int nr = 0;
    PolyFp f;
    memset(&f, 0, sizeof(f));
    f.deg = d;
    for (int i = 0; i <= d; ++i) f.c[i] = c[i];
    if (f.c[0] == 0ULL) {
        roots_out[nr++] = 0ULL;
        while (f.deg > 0 && f.c[0] == 0ULL) {
            for (int i = 0; i < f.deg; ++i) f.c[i] = f.c[i + 1];
            f.c[f.deg] = 0ULL;
            f.deg--;
        }
    }
    if (f.deg == 1) {
        uint64_t r = gnfs_mulmod64((f.c[0] == 0ULL) ? 0ULL : (p - f.c[0]), gnfs_invmod_p(f.c[1], p), p);
        if (nr == 0 || roots_out[0] != r) roots_out[nr++] = r;
        return nr;
    }
    if (f.deg == 2) {
        mpz_t tmpc[3];
        for (int i = 0; i < 3; ++i) { mpz_init_set_ui(tmpc[i], f.c[i]); }
        nr += poly_roots_mod_p_u64(tmpc, 2, p, roots_out + nr);
        for (int i = 0; i < 3; ++i) mpz_clear(tmpc[i]);
        goto sort_roots;
    }

    uint64_t inv_lc = gnfs_invmod_p(f.c[f.deg], p);
    for (int i = 0; i <= f.deg; ++i) f.c[i] = gnfs_mulmod64(f.c[i], inv_lc, p);

    PolyFp xp, xp_x, xpoly, g;
    memset(&xpoly, 0, sizeof(xpoly));
    xpoly.deg = 1;
    xpoly.c[1] = 1ULL;
    polyfp_pow_mod(&xpoly, p, &f, p, &xp);
    xp_x = xp;
    if (xp_x.deg < 1) { xp_x.c[1] = 0ULL; xp_x.deg = 1; }
    xp_x.c[1] = (xp_x.c[1] >= 1ULL) ? (xp_x.c[1] - 1ULL) : (p - 1ULL);
    polyfp_trim(&xp_x, p);
    polyfp_gcd(f, xp_x, p, &g);

    PolyFp stack[4];
    int sp = 0;
    if (g.deg >= 1) stack[sp++] = g;
    uint64_t rng_s = p ^ 0x5A5A9E37ULL;
    while (sp > 0) {
        PolyFp cur = stack[--sp];
        if (cur.deg <= 0) continue;
        if (cur.deg == 1) {
            uint64_t r = gnfs_mulmod64((cur.c[0] == 0ULL) ? 0ULL : (p - cur.c[0]), gnfs_invmod_p(cur.c[1], p), p);
            roots_out[nr++] = r;
            continue;
        }
        if (cur.deg == 2) {
            mpz_t tmpc[3];
            for (int i = 0; i < 3; ++i) mpz_init_set_ui(tmpc[i], cur.c[i]);
            nr += poly_roots_mod_p_u64(tmpc, 2, p, roots_out + nr);
            for (int i = 0; i < 3; ++i) mpz_clear(tmpc[i]);
            continue;
        }
        for (int tries = 0; tries < 40; ++tries) {
            rng_s = rng_s * 6364136223846793005ULL + 1442695040888963407ULL;
            PolyFp xa, h, split;
            memset(&xa, 0, sizeof(xa));
            xa.deg = 1;
            xa.c[0] = (rng_s >> 16) % p;
            xa.c[1] = 1ULL;
            polyfp_pow_mod(&xa, (p - 1ULL) >> 1ULL, &cur, p, &h);
            if (h.deg < 0) { h.deg = 0; h.c[0] = p - 1ULL; }
            else h.c[0] = (h.c[0] >= 1ULL) ? (h.c[0] - 1ULL) : (p - 1ULL);
            polyfp_trim(&h, p);
            polyfp_gcd(cur, h, p, &split);
            if (split.deg >= 1 && split.deg < cur.deg) {
                /* quo = cur / split */
                PolyFp quo, rem = cur;
                memset(&quo, 0, sizeof(quo));
                quo.deg = cur.deg - split.deg;
                uint64_t invs = gnfs_invmod_p(split.c[split.deg], p);
                for (int kp = cur.deg - split.deg; kp >= 0; --kp) {
                    if (rem.deg < kp + split.deg) continue;
                    uint64_t cf = gnfs_mulmod64(rem.c[kp + split.deg], invs, p);
                    quo.c[kp] = cf;
                    for (int j = 0; j <= split.deg; ++j) {
                        uint64_t sub = gnfs_mulmod64(cf, split.c[j], p);
                        rem.c[kp + j] = (rem.c[kp + j] >= sub) ? (rem.c[kp + j] - sub) : (rem.c[kp + j] + p - sub);
                    }
                    polyfp_trim(&rem, p);
                }
                stack[sp++] = split;
                stack[sp++] = quo;
                break;
            }
        }
    }

sort_roots:
    for (int i = 1; i < nr; ++i) {
        uint64_t kv = roots_out[i];
        int j = i - 1;
        while (j >= 0 && roots_out[j] > kv) {
            roots_out[j + 1] = roots_out[j];
            --j;
        }
        roots_out[j + 1] = kv;
    }
    int uniq = 0;
    for (int i = 0; i < nr; ++i) {
        if (i == 0 || roots_out[i] != roots_out[uniq - 1]) roots_out[uniq++] = roots_out[i];
    }
    return uniq;
}

/* Evaluate F(a, b) = sum c_i a^i b^(d-i) exactly into res_out (temp workspace w1, w2). */
static void eval_homog_mpz(const mpz_t *coeffs, int deg, int64_t a, int64_t b, mpz_t res, mpz_t bpow, mpz_t term) {
    mpz_set_ui(res, 0UL);
    mpz_set_ui(bpow, 1UL);
    /* Build using Horner in a, tracked by powers of b: F(a, b) */
    if (deg == 1) {
        mpz_mul_si(res, coeffs[1], a);
        mpz_mul_si(term, coeffs[0], b);
        mpz_add(res, res, term);
        return;
    }
    mpz_set(res, coeffs[deg]);
    for (int i = deg - 1; i >= 0; --i) {
        mpz_mul_si(res, res, a);
        mpz_mul_si(bpow, bpow, b);
        mpz_mul(term, coeffs[i], bpow);
        mpz_add(res, res, term);
    }
}

/* Compute approximate real roots of normalized polynomial (double precision bisection + Newton) */
static int find_real_roots_approx(const mpz_t *f_coeffs, int deg, double *roots_out) {
    if (deg <= 0) return 0;
    if (deg == 1) {
        double c1 = mpz_get_d(f_coeffs[1]);
        double c0 = mpz_get_d(f_coeffs[0]);
        roots_out[0] = (c1 != 0.0) ? (-c0 / c1) : 0.0;
        return 1;
    }
    int max_e = 0;
    double sc[4] = {0, 0, 0, 0};
    for (int i = 0; i <= deg; ++i) {
        int b = (int)mpz_sizeinbase(f_coeffs[i], 2);
        if (b > max_e) max_e = b;
    }
    int shift = (max_e > 400) ? (max_e - 400) : 0;
    mpz_t t;
    mpz_init(t);
    for (int i = 0; i <= deg; ++i) {
        if (shift > 0) {
            mpz_tdiv_q_2exp(t, f_coeffs[i], (mp_bitcnt_t)shift);
            sc[i] = mpz_get_d(t);
        } else {
            sc[i] = mpz_get_d(f_coeffs[i]);
        }
    }
    mpz_clear(t);

    if (deg == 2) {
        double a = sc[2], b = sc[1], c = sc[0];
        double disc = b * b - 4.0 * a * c;
        if (disc <= 0.0 || a == 0.0) return 0;
        double sq = sqrt(disc);
        double r1 = (-b - sq) / (2.0 * a);
        double r2 = (-b + sq) / (2.0 * a);
        if (r1 <= r2) { roots_out[0] = r1; roots_out[1] = r2; }
        else { roots_out[0] = r2; roots_out[1] = r1; }
        return 2;
    }

    /* deg == 3: depress x = t - b/(3a) -> t^3 + p t + q = 0 */
    double a = sc[3], b = sc[2], c = sc[1], d = sc[0];
    double ba = b / (3.0 * a);
    double p = (3.0 * a * c - b * b) / (3.0 * a * a);
    double q = (2.0 * b * b * b - 9.0 * a * b * c + 27.0 * a * a * d) / (27.0 * a * a * a);
    double disc = (q * q) / 4.0 + (p * p * p) / 27.0;
    if (disc > 0.0) {
        double s = sqrt(disc);
        double u = cbrt(-q / 2.0 + s);
        double v = cbrt(-q / 2.0 - s);
        roots_out[0] = (u + v) - ba;
        return 1;
    } else if (fabs(p) < 1e-30) {
        roots_out[0] = -ba;
        return 1;
    } else {
        double r = 2.0 * sqrt(-p / 3.0);
        double arg = (3.0 * q) / (2.0 * p) * sqrt(-3.0 / p);
        if (arg > 1.0) arg = 1.0;
        if (arg < -1.0) arg = -1.0;
        double phi = acos(arg);
        for (int k = 0; k < 3; ++k) {
            roots_out[k] = r * cos((phi - 2.0 * M_PI * (double)k) / 3.0) - ba;
        }
        for (int i = 1; i < 3; ++i) {
            double kv = roots_out[i];
            int j = i - 1;
            while (j >= 0 && roots_out[j] > kv) { roots_out[j + 1] = roots_out[j]; --j; }
            roots_out[j + 1] = kv;
        }
        return 3;
    }
}

/* ========================================================================= */
/* Hensel p-adic Algebraic Square Root in Q(alpha) for deg in {2, 3}         */
/* ========================================================================= */

typedef struct {
    int deg;
    mpz_t c[4]; /* coefficients c[0]..c[deg-1] */
} ZPolyMod;

static void zpolymod_init(ZPolyMod *p, int deg) {
    p->deg = deg;
    for (int i = 0; i < 4; ++i) mpz_init(p->c[i]);
}

static void zpolymod_clear(ZPolyMod *p) {
    for (int i = 0; i < 4; ++i) mpz_clear(p->c[i]);
}

static void zpolymod_mul_mod(
    const ZPolyMod *a,
    const ZPolyMod *b,
    const mpz_t *f_hat, /* monic degree d: f_hat[d] == 1 */
    int d,
    const mpz_t mod_M,
    ZPolyMod *out
) {
    mpz_t acc[6];
    mpz_t prod;
    for (int i = 0; i < 2 * d; ++i) mpz_init_set_ui(acc[i], 0UL);
    mpz_init(prod);

    for (int i = 0; i < d; ++i) {
        if (mpz_sgn(a->c[i]) == 0) continue;
        for (int j = 0; j < d; ++j) {
            if (mpz_sgn(b->c[j]) == 0) continue;
            mpz_mul(prod, a->c[i], b->c[j]);
            mpz_add(acc[i + j], acc[i + j], prod);
        }
    }
    /* Reduce degree 2d-2 down to d-1 using monic f_hat */
    for (int k = 2 * d - 2; k >= d; --k) {
        mpz_mod(acc[k], acc[k], mod_M);
        if (mpz_sgn(acc[k]) == 0) continue;
        int sh = k - d;
        for (int j = 0; j < d; ++j) {
            mpz_mul(prod, acc[k], f_hat[j]);
            mpz_sub(acc[sh + j], acc[sh + j], prod);
        }
    }
    for (int i = 0; i < d; ++i) mpz_mod(out->c[i], acc[i], mod_M);
    for (int i = d; i < 4; ++i) mpz_set_ui(out->c[i], 0UL);
    out->deg = d;

    mpz_clear(prod);
    for (int i = 0; i < 2 * d; ++i) mpz_clear(acc[i]);
}

/* Balanced binary product tree of linear elements (c_d * a_i - b_i * y) mod (mod_M, f_hat). */
static void zpoly_product_tree(
    const int64_t *a_arr,
    const int64_t *b_arr,
    int l,
    int r,
    const mpz_t c_d,
    const mpz_t *f_hat,
    int d,
    const mpz_t mod_M,
    ZPolyMod *out
) {
    if (l + 1 == r) {
        mpz_mul_si(out->c[0], c_d, a_arr[l]);
        mpz_mod(out->c[0], out->c[0], mod_M);
        mpz_set_si(out->c[1], -b_arr[l]);
        mpz_mod(out->c[1], out->c[1], mod_M);
        for (int i = 2; i < 4; ++i) mpz_set_ui(out->c[i], 0UL);
        out->deg = d;
        return;
    }
    if (r - l <= 16) {
        mpz_mul_si(out->c[0], c_d, a_arr[l]);
        mpz_mod(out->c[0], out->c[0], mod_M);
        mpz_set_si(out->c[1], -b_arr[l]);
        mpz_mod(out->c[1], out->c[1], mod_M);
        for (int i = 2; i < 4; ++i) mpz_set_ui(out->c[i], 0UL);
        out->deg = d;

        ZPolyMod elem, tmp;
        zpolymod_init(&elem, d);
        zpolymod_init(&tmp, d);
        for (int idx = l + 1; idx < r; ++idx) {
            mpz_mul_si(elem.c[0], c_d, a_arr[idx]);
            mpz_mod(elem.c[0], elem.c[0], mod_M);
            mpz_set_si(elem.c[1], -b_arr[idx]);
            mpz_mod(elem.c[1], elem.c[1], mod_M);
            zpolymod_mul_mod(out, &elem, f_hat, d, mod_M, &tmp);
            for (int j = 0; j < d; ++j) mpz_swap(out->c[j], tmp.c[j]);
        }
        zpolymod_clear(&elem);
        zpolymod_clear(&tmp);
        return;
    }
    int mid = l + ((r - l) >> 1);
    ZPolyMod left_p, right_p;
    zpolymod_init(&left_p, d);
    zpolymod_init(&right_p, d);
    zpoly_product_tree(a_arr, b_arr, l, mid, c_d, f_hat, d, mod_M, &left_p);
    zpoly_product_tree(a_arr, b_arr, mid, r, c_d, f_hat, d, mod_M, &right_p);
    zpolymod_mul_mod(&left_p, &right_p, f_hat, d, mod_M, out);
    zpolymod_clear(&left_p);
    zpolymod_clear(&right_p);
}

/* 64-bit F_{p0^d} polynomial arithmetic for fast Tonelli-Shanks base-field inverse sqrt */
typedef struct {
    uint64_t c[3];
} FpExt;

static FpExt fpext_mul(FpExt a, FpExt b, const uint64_t f_hat_p[3], int d, uint64_t p) {
    uint64_t acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < d; ++i) {
        if (a.c[i] == 0ULL) continue;
        for (int j = 0; j < d; ++j) {
            if (b.c[j] == 0ULL) continue;
            uint64_t pr = gnfs_mulmod64(a.c[i], b.c[j], p);
            acc[i + j] += pr;
            if (acc[i + j] >= p) acc[i + j] -= p;
        }
    }
    for (int k = 2 * d - 2; k >= d; --k) {
        uint64_t ck = acc[k] % p;
        if (ck == 0ULL) continue;
        int sh = k - d;
        for (int j = 0; j < d; ++j) {
            uint64_t sub = gnfs_mulmod64(ck, f_hat_p[j], p);
            acc[sh + j] = (acc[sh + j] >= sub) ? (acc[sh + j] - sub) : (acc[sh + j] + p - sub);
        }
    }
    FpExt r = {{0ULL, 0ULL, 0ULL}};
    for (int i = 0; i < d; ++i) r.c[i] = acc[i] % p;
    return r;
}

static FpExt fpext_pow(FpExt base, uint64_t exp, const uint64_t f_hat_p[3], int d, uint64_t p) {
    FpExt res = {{1ULL, 0ULL, 0ULL}};
    FpExt cur = base;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = fpext_mul(res, cur, f_hat_p, d, p);
        exp >>= 1ULL;
        if (exp > 0ULL) cur = fpext_mul(cur, cur, f_hat_p, d, p);
    }
    return res;
}

static int fpext_is_one(FpExt a, int d) {
    if (a.c[0] != 1ULL) return 0;
    for (int i = 1; i < d; ++i) if (a.c[i] != 0ULL) return 0;
    return 1;
}

static int fpext_is_zero(FpExt a, int d) {
    for (int i = 0; i < d; ++i) if (a.c[i] != 0ULL) return 0;
    return 1;
}

/* Compute u0 = gamma^(-1/2) in F_{p0^d}^x (p0^d < 2^63). Returns 1 on success, 0 if gamma==0 or non-square. */
static int fpext_inv_sqrt(FpExt g_p, const uint64_t f_hat_p[3], int d, uint64_t p0, FpExt *u0_out) {
    if (fpext_is_zero(g_p, d)) return 0;
    uint64_t Q = 1ULL;
    for (int i = 0; i < d; ++i) Q *= p0;
    uint64_t half_q = (Q - 1ULL) >> 1ULL;

    FpExt chk = fpext_pow(g_p, half_q, f_hat_p, d, p0);
    if (!fpext_is_one(chk, d)) return 0;

    if ((Q & 3ULL) == 3ULL) {
        *u0_out = fpext_pow(g_p, (Q - 3ULL) >> 2ULL, f_hat_p, d, p0);
        FpExt ver = fpext_mul(g_p, fpext_mul(*u0_out, *u0_out, f_hat_p, d, p0), f_hat_p, d, p0);
        return fpext_is_one(ver, d);
    }

    uint64_t q = Q - 1ULL;
    int s = __builtin_ctzll(q);
    q >>= s;

    /* Find quadratic non-residue in F_{p0^d} */
    FpExt z = {{1ULL, 1ULL, 0ULL}};
    uint64_t tries = 1ULL;
    while (1) {
        FpExt zchk = fpext_pow(z, half_q, f_hat_p, d, p0);
        if (!fpext_is_zero(zchk, d) && !fpext_is_one(zchk, d)) break;
        ++tries;
        z.c[0] = tries % p0;
        z.c[1] = 1ULL + (tries / p0) % p0;
        if (d > 2) z.c[2] = (tries * 7ULL) % p0;
    }

    int m = s;
    FpExt c = fpext_pow(z, q, f_hat_p, d, p0);
    FpExt t = fpext_pow(g_p, q, f_hat_p, d, p0);
    FpExt r = fpext_pow(g_p, (q + 1ULL) >> 1ULL, f_hat_p, d, p0);
    while (!fpext_is_one(t, d)) {
        FpExt tt = t;
        int i = 0;
        while (!fpext_is_one(tt, d)) {
            tt = fpext_mul(tt, tt, f_hat_p, d, p0);
            ++i;
            if (i >= m) return 0;
        }
        FpExt b = fpext_pow(c, 1ULL << (m - i - 1), f_hat_p, d, p0);
        m = i;
        c = fpext_mul(b, b, f_hat_p, d, p0);
        t = fpext_mul(t, c, f_hat_p, d, p0);
        r = fpext_mul(r, b, f_hat_p, d, p0);
    }
    /* Invert sqrt(g_p) via Fermat r^(Q - 2) */
    *u0_out = fpext_pow(r, Q - 2ULL, f_hat_p, d, p0);
    FpExt ver = fpext_mul(g_p, fpext_mul(*u0_out, *u0_out, f_hat_p, d, p0), f_hat_p, d, p0);
    return fpext_is_one(ver, d);
}

/*
 * Exact Hensel p-adic algebraic square root in Z[alpha_hat]:
 * Computes Y = beta(m_hat) mod N where beta^2 = f_hat'(alpha_hat)^2 * prod_{i=0}^{n_pairs-1} (c_d * a_i - b_i * alpha_hat).
 * Returns 1 on success, 0 if no square root (not a square), -1 on alloc error.
 */
static int gnfs_alg_sqrt_c(
    const mpz_t N,
    int d,
    const mpz_t *f_coeffs,
    const mpz_t m_root,
    int n_pairs,
    const int64_t *a_arr,
    const int64_t *b_arr,
    int b_alg_hint,
    mpz_t Y_out
) {
    if (d < 2 || d > 3 || n_pairs <= 0) return 0;

    mpz_t c_d, f_hat[4], df_hat[3], tmp;
    mpz_init_set(c_d, f_coeffs[d]);
    for (int i = 0; i < 4; ++i) mpz_init(f_hat[i]);
    for (int i = 0; i < 3; ++i) mpz_init(df_hat[i]);
    mpz_init(tmp);

    /* Ensure c_d > 0 */
    int flip = (mpz_sgn(c_d) < 0);
    if (flip) mpz_neg(c_d, c_d);

    /* Monic f_hat(y) = sum_{j=0}^{d-1} (c_j * c_d^{d-1-j}) y^j + y^d */
    mpz_set_ui(f_hat[d], 1UL);
    mpz_t cd_pow;
    mpz_init_set_ui(cd_pow, 1UL);
    for (int j = d - 1; j >= 0; --j) {
        if (flip) mpz_neg(tmp, f_coeffs[j]);
        else mpz_set(tmp, f_coeffs[j]);
        mpz_mul(f_hat[j], tmp, cd_pow);
        mpz_mul(cd_pow, cd_pow, c_d);
    }
    mpz_clear(cd_pow);

    /* f_hat'(y) = d * y^(d-1) + sum_{j=1}^{d-1} j * f_hat[j] * y^(j-1) */
    for (int j = 1; j <= d; ++j) mpz_mul_ui(df_hat[j - 1], f_hat[j], (unsigned long)j);

    /* Tight Fujiwara root bound R < 2 * max_{1<=j<=d} |f_hat[d-j]|^{1/j} */
    double log2_r = 1.0;
    for (int j = 1; j <= d; ++j) {
        if (mpz_sgn(f_hat[d - j]) != 0) {
            double lb = (double)mpz_sizeinbase(f_hat[d - j], 2) / (double)j + 1.5;
            if (lb > log2_r) log2_r = lb;
        }
    }
    double r_log2_bits = log2_r;
    double cd_bits = (double)mpz_sizeinbase(c_d, 2);

    double sum_factor_bits = 0.0;
    for (int i = 0; i < n_pairs; ++i) {
        double ab = (a_arr[i] != 0) ? (cd_bits + log2((double)(a_arr[i] > 0 ? a_arr[i] : -a_arr[i])) + 1.0) : 0.0;
        double bb = (b_arr[i] != 0) ? (r_log2_bits + log2((double)(b_arr[i] > 0 ? b_arr[i] : -b_arr[i])) + 1.0) : 0.0;
        double mx = (ab > bb) ? ab : bb;
        sum_factor_bits += (mx + 2.0);
    }
    double B_bits_needed = 0.5 * sum_factor_bits + (double)d * (r_log2_bits + 2.0) + 256.0;

    /* Find inert prime p0 in [max(1000003, b_alg_hint+11), 2000000] where f_hat is irreducible mod p0 and gamma_p0 is nonzero square */
    uint64_t p0_start = (uint64_t)((b_alg_hint > 1000000) ? (b_alg_hint + 11) : 1000003);
    if ((p0_start & 1ULL) == 0ULL) ++p0_start;
    uint64_t p0_chosen = 0ULL;
    FpExt u0_chosen;
    memset(&u0_chosen, 0, sizeof(u0_chosen));

    for (uint64_t cand = p0_start; cand < 2097151ULL; cand += 2ULL) {
        if (!gnfs_mr64(cand)) continue;
        if (mpz_divisible_ui_p(c_d, cand)) continue;
        uint64_t tmp_roots[4];
        if (poly_roots_mod_p_u64(f_hat, d, cand, tmp_roots) != 0) continue;

        /* Compute gamma mod (cand, f_hat) in pure 64-bit F_{cand^d} */
        uint64_t fh_p[3] = {0ULL, 0ULL, 0ULL};
        for (int j = 0; j < d; ++j) fh_p[j] = (uint64_t)mpz_fdiv_ui(f_hat[j], cand);
        uint64_t cd_p = (uint64_t)mpz_fdiv_ui(c_d, cand);
        FpExt df_p = {{0ULL, 0ULL, 0ULL}};
        for (int j = 0; j < d; ++j) df_p.c[j] = (uint64_t)mpz_fdiv_ui(df_hat[j], cand);
        FpExt g_p = fpext_mul(df_p, df_p, fh_p, d, cand);

        for (int i = 0; i < n_pairs; ++i) {
            int64_t am = a_arr[i] % (int64_t)cand;
            if (am < 0) am += (int64_t)cand;
            int64_t bm = b_arr[i] % (int64_t)cand;
            if (bm < 0) bm += (int64_t)cand;
            FpExt lin = {{
                gnfs_mulmod64(cd_p, (uint64_t)am, cand),
                (bm == 0) ? 0ULL : (cand - (uint64_t)bm),
                0ULL
            }};
            g_p = fpext_mul(g_p, lin, fh_p, d, cand);
        }
        if (fpext_is_zero(g_p, d)) continue;
        if (fpext_inv_sqrt(g_p, fh_p, d, cand, &u0_chosen)) {
            p0_chosen = cand;
            break;
        }
        /* Nonzero mod p0 yet non-square in F_{p0^d}: cannot be a global square in Z[alpha_hat] */
        for (int i = 0; i < 4; ++i) mpz_clear(f_hat[i]);
        for (int i = 0; i < 3; ++i) mpz_clear(df_hat[i]);
        mpz_clear(c_d);
        mpz_clear(tmp);
        return 0;
    }

    if (p0_chosen == 0ULL) {
        for (int i = 0; i < 4; ++i) mpz_clear(f_hat[i]);
        for (int i = 0; i < 3; ++i) mpz_clear(df_hat[i]);
        mpz_clear(c_d);
        mpz_clear(tmp);
        return 0;
    }

    /* Choose K = 2^t so K * log2(p0) > B_bits_needed */
    double p0_bits = log2((double)p0_chosen);
    int K_steps = 1;
    while ((double)(1 << K_steps) * p0_bits < B_bits_needed) ++K_steps;

    int ret_ok = 0;
    for (int extra_attempt = 0; extra_attempt < 2; ++extra_attempt) {
        int steps_cur = K_steps + extra_attempt;
        mpz_t *mods = (mpz_t *)malloc((size_t)(steps_cur + 1) * sizeof(mpz_t));
        if (!mods) { ret_ok = -1; break; }
        mpz_init_set_ui(mods[0], p0_chosen);
        for (int k = 1; k <= steps_cur; ++k) {
            mpz_init(mods[k]);
            mpz_mul(mods[k], mods[k - 1], mods[k - 1]);
        }

        ZPolyMod gamma, df_poly, df_sq, prod_el, u_cur, u2, gu2, thr_g, inv2, tmp_p;
        zpolymod_init(&gamma, d);
        zpolymod_init(&df_poly, d);
        zpolymod_init(&df_sq, d);
        zpolymod_init(&prod_el, d);
        zpolymod_init(&u_cur, d);
        zpolymod_init(&u2, d);
        zpolymod_init(&gu2, d);
        zpolymod_init(&thr_g, d);
        zpolymod_init(&tmp_p, d);
        (void)inv2;

        for (int j = 0; j < d; ++j) mpz_mod(df_poly.c[j], df_hat[j], mods[steps_cur]);
        zpolymod_mul_mod(&df_poly, &df_poly, f_hat, d, mods[steps_cur], &df_sq);
        zpoly_product_tree(a_arr, b_arr, 0, n_pairs, c_d, f_hat, d, mods[steps_cur], &prod_el);
        zpolymod_mul_mod(&df_sq, &prod_el, f_hat, d, mods[steps_cur], &gamma);

        for (int j = 0; j < d; ++j) mpz_set_ui(u_cur.c[j], u0_chosen.c[j]);

        /* Newton-Hensel: u_{k+1} = u_k * (3 - gamma * u_k^2) / 2 mod (mods[k+1], f_hat) */
        mpz_t inv2_z, half_mod;
        mpz_init(inv2_z);
        mpz_init(half_mod);
        for (int k = 0; k < steps_cur; ++k) {
            const mpz_t *Mk = &mods[k + 1];
            /* inv2 = (Mk + 1) / 2 */
            mpz_add_ui(inv2_z, *Mk, 1UL);
            mpz_tdiv_q_2exp(inv2_z, inv2_z, 1);

            zpolymod_mul_mod(&u_cur, &u_cur, f_hat, d, *Mk, &u2);
            zpolymod_mul_mod(&gamma, &u2, f_hat, d, *Mk, &gu2);

            for (int j = 0; j < d; ++j) {
                mpz_neg(thr_g.c[j], gu2.c[j]);
                mpz_mod(thr_g.c[j], thr_g.c[j], *Mk);
            }
            mpz_add_ui(thr_g.c[0], thr_g.c[0], 3UL);
            mpz_mod(thr_g.c[0], thr_g.c[0], *Mk);

            zpolymod_mul_mod(&u_cur, &thr_g, f_hat, d, *Mk, &tmp_p);
            for (int j = 0; j < d; ++j) {
                mpz_mul(u_cur.c[j], tmp_p.c[j], inv2_z);
                mpz_mod(u_cur.c[j], u_cur.c[j], *Mk);
            }
        }

        /* beta = gamma * u_cur mod (mods[steps_cur], f_hat) -> center into (-M/2, M/2] */
        ZPolyMod beta, beta_sq;
        zpolymod_init(&beta, d);
        zpolymod_init(&beta_sq, d);
        zpolymod_mul_mod(&gamma, &u_cur, f_hat, d, mods[steps_cur], &beta);

        mpz_tdiv_q_2exp(half_mod, mods[steps_cur], 1);
        int fits_margin = 1;
        mpz_t quarter_mod;
        mpz_init(quarter_mod);
        mpz_tdiv_q_2exp(quarter_mod, mods[steps_cur], 2);

        for (int j = 0; j < d; ++j) {
            if (mpz_cmp(beta.c[j], half_mod) > 0) {
                mpz_sub(beta.c[j], beta.c[j], mods[steps_cur]);
            }
            mpz_abs(tmp, beta.c[j]);
            if (mpz_cmp(tmp, quarter_mod) >= 0) fits_margin = 0;
        }
        mpz_clear(quarter_mod);

        /* Verify beta^2 == gamma mod (mods[steps_cur], f_hat) */
        zpolymod_mul_mod(&beta, &beta, f_hat, d, mods[steps_cur], &beta_sq);
        int sq_ok = 1;
        for (int j = 0; j < d; ++j) {
            mpz_mod(tmp, beta_sq.c[j], mods[steps_cur]);
            if (mpz_cmp(tmp, gamma.c[j]) != 0) { sq_ok = 0; break; }
        }

        if (sq_ok && fits_margin) {
            /* Evaluate Y = beta(m_hat) mod N, where m_hat = (c_d * m_root) mod N */
            mpz_t m_hat;
            mpz_init(m_hat);
            mpz_mul(m_hat, c_d, m_root);
            mpz_mod(m_hat, m_hat, N);

            mpz_mod(Y_out, beta.c[d - 1], N);
            for (int j = d - 2; j >= 0; --j) {
                mpz_mul(Y_out, Y_out, m_hat);
                mpz_add(Y_out, Y_out, beta.c[j]);
                mpz_mod(Y_out, Y_out, N);
            }
            mpz_clear(m_hat);
            ret_ok = 1;
        }

        mpz_clear(inv2_z);
        mpz_clear(half_mod);
        zpolymod_clear(&beta); zpolymod_clear(&beta_sq);
        zpolymod_clear(&gamma); zpolymod_clear(&df_poly); zpolymod_clear(&df_sq);
        zpolymod_clear(&prod_el); zpolymod_clear(&u_cur); zpolymod_clear(&u2);
        zpolymod_clear(&gu2); zpolymod_clear(&thr_g); zpolymod_clear(&tmp_p);
        for (int k = 0; k <= steps_cur; ++k) mpz_clear(mods[k]);
        free(mods);

        if (ret_ok != 0) break;
    }

    for (int i = 0; i < 4; ++i) mpz_clear(f_hat[i]);
    for (int i = 0; i < 3; ++i) mpz_clear(df_hat[i]);
    mpz_clear(c_d);
    mpz_clear(tmp);
    return ret_ok;
}

/* Standalone verification helper callable directly from Python unit tests */
int gnfs_alg_sqrt_test_c(
    const char *n_hex,
    int deg,
    const char **f_hex_coeffs,
    const char *m_hex,
    int n_pairs,
    const int64_t *a_arr,
    const int64_t *b_arr,
    int b_alg_hint,
    char *y_hex_out,
    size_t out_cap
) {
    mpz_t N, m_root, f_coeffs[4], Y;
    mpz_init(N); mpz_init(m_root); mpz_init(Y);
    for (int i = 0; i < 4; ++i) mpz_init(f_coeffs[i]);
    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_set_str(m_root, m_hex, 16) != 0) {
        mpz_clear(N); mpz_clear(m_root); mpz_clear(Y);
        for (int i = 0; i < 4; ++i) mpz_clear(f_coeffs[i]);
        return -2;
    }
    for (int i = 0; i <= deg && i < 4; ++i) {
        if (mpz_set_str(f_coeffs[i], f_hex_coeffs[i], 16) != 0) {
            mpz_clear(N); mpz_clear(m_root); mpz_clear(Y);
            for (int j = 0; j < 4; ++j) mpz_clear(f_coeffs[j]);
            return -2;
        }
    }
    int rc = gnfs_alg_sqrt_c(N, deg, f_coeffs, m_root, n_pairs, a_arr, b_arr, b_alg_hint, Y);
    if (rc == 1 && y_hex_out && out_cap > 4) {
        void (*gmp_free_fn)(void *, size_t);
        mp_get_memory_functions(NULL, NULL, &gmp_free_fn);
        char *hs = mpz_get_str(NULL, 16, Y);
        snprintf(y_hex_out, out_cap, "%s", hs);
        gmp_free_fn(hs, strlen(hs) + 1);
    }
    mpz_clear(N); mpz_clear(m_root); mpz_clear(Y);
    for (int i = 0; i < 4; ++i) mpz_clear(f_coeffs[i]);
    return rc;
}

/* ========================================================================= */
/* Hash Sets & Large-Prime Ideal Tables                                      */
/* ========================================================================= */

static inline uint64_t gnfs_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

typedef struct {
    uint64_t *keys;
    int32_t *vals;
    uint8_t *used;
    size_t cap;
    size_t count;
} GHashMap64;

static int ghashmap_init(GHashMap64 *mp, size_t init_cap) {
    size_t c = 1024;
    while (c < init_cap) c <<= 1;
    mp->keys = (uint64_t *)malloc(c * sizeof(uint64_t));
    mp->vals = (int32_t *)malloc(c * sizeof(int32_t));
    mp->used = (uint8_t *)calloc(c, 1);
    if (!mp->keys || !mp->vals || !mp->used) {
        free(mp->keys); free(mp->vals); free(mp->used);
        mp->cap = 0;
        return -1;
    }
    mp->cap = c;
    mp->count = 0;
    return 0;
}

static void ghashmap_free(GHashMap64 *mp) {
    free(mp->keys); free(mp->vals); free(mp->used);
    mp->cap = 0;
}

static int ghashmap_rehash(GHashMap64 *mp) {
    size_t nc = mp->cap * 2;
    uint64_t *nk = (uint64_t *)malloc(nc * sizeof(uint64_t));
    int32_t *nv = (int32_t *)malloc(nc * sizeof(int32_t));
    uint8_t *nu = (uint8_t *)calloc(nc, 1);
    if (!nk || !nv || !nu) { free(nk); free(nv); free(nu); return -1; }
    size_t mask = nc - 1;
    for (size_t i = 0; i < mp->cap; ++i) {
        if (!mp->used[i]) continue;
        size_t p = (size_t)gnfs_mix64(mp->keys[i]) & mask;
        while (nu[p]) p = (p + 1) & mask;
        nu[p] = 1; nk[p] = mp->keys[i]; nv[p] = mp->vals[i];
    }
    free(mp->keys); free(mp->vals); free(mp->used);
    mp->keys = nk; mp->vals = nv; mp->used = nu; mp->cap = nc;
    return 0;
}

static int32_t ghashmap_get_or_add(GHashMap64 *mp, uint64_t key, int32_t new_val, int *inserted) {
    if ((mp->count + 1) * 10 >= mp->cap * 7) {
        if (ghashmap_rehash(mp) != 0) { *inserted = -1; return -1; }
    }
    size_t mask = mp->cap - 1;
    size_t p = (size_t)gnfs_mix64(key) & mask;
    while (mp->used[p]) {
        if (mp->keys[p] == key) { *inserted = 0; return mp->vals[p]; }
        p = (p + 1) & mask;
    }
    mp->used[p] = 1;
    mp->keys[p] = key;
    mp->vals[p] = new_val;
    mp->count++;
    *inserted = 1;
    return new_val;
}

/* ========================================================================= */
/* Side Context (degree 1, 2, or 3), FB Ideals & Quadratic Characters        */
/* ========================================================================= */

typedef struct {
    uint32_t p;
    uint32_t r; /* r < p affine root, OR r == p projective infinity root */
    uint8_t logp;
    uint64_t recip;
    int32_t col_id;
} FBItem;

typedef struct {
    uint64_t q;
    uint64_t r_hat; /* root of monic f_hat(r_hat) == 0 mod q */
} QuadChar;

typedef struct {
    int deg;
    mpz_t coeffs[4];
    mpz_t c_d;       /* signed leading coeff (for deg 2,3 also used in norm) */
    uint64_t cd_abs_bits;
    int r1;
    double real_roots[3];

    int B_bound;
    uint64_t lp1_bound;
    uint64_t lp2_bound;

    FBItem *small_fb;
    int n_small;
    FBItem *sieve_fb;
    int n_sieve;
    int n_fb_cols;
    double skip_bits;

    int sign_col_base;
    int fb_col_base;
    int char_col_base;
    int n_chars;
    QuadChar chars[64];
    double log2_abs_max_hint;
} GNFSSide;

static void side_clear(GNFSSide *s) {
    for (int i = 0; i < 4; ++i) mpz_clear(s->coeffs[i]);
    mpz_clear(s->c_d);
    free(s->small_fb);
    free(s->sieve_fb);
}

static int side_init(
    GNFSSide *s,
    int deg,
    const mpz_t *coeffs,
    int B_bound,
    int skip_cut,
    const uint32_t *all_primes,
    int n_all_primes,
    int use_2lp,
    int col_offset
) {
    memset(s, 0, sizeof(*s));
    s->deg = deg;
    for (int i = 0; i < 4; ++i) {
        if (i <= deg) mpz_init_set(s->coeffs[i], coeffs[i]);
        else mpz_init(s->coeffs[i]);
    }
    mpz_init_set(s->c_d, s->coeffs[deg]);
    if (deg >= 2 && mpz_sgn(s->c_d) < 0) {
        /* Normalize sign of polynomial f -> -f if leading coeff negative */
        for (int i = 0; i <= deg; ++i) mpz_neg(s->coeffs[i], s->coeffs[i]);
        mpz_set(s->c_d, s->coeffs[deg]);
    }
    s->B_bound = B_bound;
    s->r1 = find_real_roots_approx(s->coeffs, deg, s->real_roots);

    s->sign_col_base = col_offset;
    int n_sign_cols = (deg == 1) ? 1 : s->r1;
    s->fb_col_base = col_offset + n_sign_cols;

    /* Count max capacity */
    int cap_fb = (n_all_primes * (deg + 1)) + 32;
    s->small_fb = (FBItem *)malloc((size_t)cap_fb * sizeof(FBItem));
    s->sieve_fb = (FBItem *)malloc((size_t)cap_fb * sizeof(FBItem));
    if (!s->small_fb || !s->sieve_fb) return -1;

    int fb_cid = 0;
    s->skip_bits = 0.6;
    uint32_t max_p = 2U;

    for (int pi = 0; pi < n_all_primes; ++pi) {
        uint32_t p = all_primes[pi];
        if ((int)p > B_bound) break;
        max_p = p;
        uint8_t lp = (uint8_t)fmax(1.0, llround(log2((double)p)));
        uint64_t rec = (1ULL << 42) / (uint64_t)p;

        int is_proj = (mpz_divisible_ui_p(s->c_d, p) != 0);
        uint64_t roots[4];
        int nr = poly_roots_mod_p_u64(s->coeffs, deg, p, roots);

        for (int ri = 0; ri < nr; ++ri) {
            FBItem it = {p, (uint32_t)roots[ri], lp, rec, s->fb_col_base + fb_cid};
            ++fb_cid;
            if ((int)p < skip_cut) {
                s->small_fb[s->n_small++] = it;
                s->skip_bits += log2((double)p) / (double)(p + 1U);
            } else {
                s->sieve_fb[s->n_sieve++] = it;
            }
        }
        if (is_proj) {
            FBItem it = {p, p, lp, rec, s->fb_col_base + fb_cid};
            ++fb_cid;
            if ((int)p < skip_cut) {
                s->small_fb[s->n_small++] = it;
                s->skip_bits += log2((double)p) / (double)(p + 1U);
            } else {
                s->sieve_fb[s->n_sieve++] = it;
            }
        }
    }
    s->n_fb_cols = fb_cid;

    uint64_t B_eff = (uint64_t)max_p;
    uint64_t b2 = B_eff * B_eff;
    s->lp1_bound = (deg == 1) ? (B_eff * 16ULL) : (B_eff * 12ULL);
    if (s->lp1_bound >= b2 && b2 > B_eff + 10ULL) s->lp1_bound = b2 - 1ULL;
    if (s->lp1_bound < B_eff) s->lp1_bound = B_eff;
    s->lp2_bound = use_2lp ? (b2 * 24ULL) : s->lp1_bound;
    if (s->lp1_bound <= (1ULL << 30) && s->lp2_bound > s->lp1_bound * s->lp1_bound) {
        s->lp2_bound = s->lp1_bound * s->lp1_bound;
    }

    s->char_col_base = s->fb_col_base + s->n_fb_cols;
    s->n_chars = 0;

    if (deg >= 2) {
        /* 24 unramified quadratic character pairs (q, r_hat) -> 2^-24 spurious square rate */
        mpz_t df[3];
        for (int j = 1; j <= deg; ++j) {
            mpz_init(df[j - 1]);
            mpz_mul_ui(df[j - 1], s->coeffs[j], (unsigned long)j);
        }
        uint64_t q = (uint64_t)((B_bound > 50000) ? (B_bound * 3 + 101) : 50021);
        if ((q & 1ULL) == 0ULL) ++q;
        while (s->n_chars < 24 && q < (1ULL << 31)) {
            if (gnfs_mr64(q) && !mpz_divisible_ui_p(s->c_d, q)) {
                uint64_t roots[4];
                int nr = poly_roots_mod_p_u64(s->coeffs, deg, q, roots);
                uint64_t cd_q = (uint64_t)mpz_fdiv_ui(s->c_d, q);
                for (int ri = 0; ri < nr && s->n_chars < 24; ++ri) {
                    uint64_t r = roots[ri];
                    /* Check unramified: f'(r) != 0 mod q */
                    uint64_t df_val = 0ULL;
                    for (int j = deg - 1; j >= 0; --j) {
                        df_val = (gnfs_mulmod64(df_val, r, q) + (uint64_t)mpz_fdiv_ui(df[j], q)) % q;
                    }
                    if (df_val == 0ULL) continue;
                    s->chars[s->n_chars].q = q;
                    s->chars[s->n_chars].r_hat = gnfs_mulmod64(cd_q, r, q);
                    s->n_chars++;
                }
            }
            q += 2ULL;
        }
        for (int j = 0; j < deg; ++j) mpz_clear(df[j]);
    }
    return s->char_col_base + s->n_chars;
}

/* ========================================================================= */
/* Relation Record & Trial Division Helpers                                  */
/* ========================================================================= */

typedef struct {
    int64_t a;
    int64_t b;
    uint8_t field_id; /* 1 or 2 in MNFS; 1 in standard GNFS */
    int32_t n_cols;
    int32_t *cols;
} GNFSRel;

static int append_col(int32_t **buf, int32_t *cnt, int32_t *cap, int32_t col) {
    if (*cnt >= *cap) {
        int32_t nc = (*cap < 64) ? 64 : (*cap * 2);
        int32_t *nb = (int32_t *)realloc(*buf, (size_t)nc * sizeof(int32_t));
        if (!nb) return -1;
        *buf = nb;
        *cap = nc;
    }
    (*buf)[(*cnt)++] = col;
    return 0;
}

static uint64_t ab_key(int64_t a, int64_t b, uint8_t field_id) {
    uint64_t ha = gnfs_mix64((uint64_t)a);
    uint64_t hb = gnfs_mix64((uint64_t)b ^ ((uint64_t)field_id * 0x517cc1b727220a95ULL));
    return ha ^ (hb * 0x9e3779b97f4a7c15ULL);
}

/* Trial divide F_s(a, b) across small + sieve FB, split 1LP/2LP cofactors into lp_list. */
typedef struct {
    int side_idx;
    uint64_t p;
    uint64_t r;
} LPEntry;

static int trial_divide_side(
    const GNFSSide *side,
    int side_idx,
    int64_t a,
    int64_t b,
    uint64_t special_q,
    uint64_t special_rq,
    mpz_t val_z,
    mpz_t tmp1,
    mpz_t tmp2,
    int use_2lp,
    int32_t **col_buf,
    int32_t *n_cols,
    int32_t *col_cap,
    LPEntry *lp_out,
    int *n_lp_out,
    uint8_t *is_full_side
) {
    *n_lp_out = 0;
    *is_full_side = 1;
    eval_homog_mpz(side->coeffs, side->deg, a, b, val_z, tmp1, tmp2);
    if (mpz_sgn(val_z) == 0) return 0;

    /* Sign & real embedding columns */
    if (side->deg == 1) {
        if (mpz_sgn(val_z) < 0) {
            if (append_col(col_buf, n_cols, col_cap, side->sign_col_base) != 0) return -1;
        }
    } else {
        /* c_d * a - b * hat_alpha_k = c_d * b * (a/b - alpha_k) < 0 iff a/b < alpha_k (since c_d > 0, b > 0) */
        double ratio = (double)a / (double)b;
        for (int k = 0; k < side->r1; ++k) {
            if (ratio < side->real_roots[k]) {
                if (append_col(col_buf, n_cols, col_cap, side->sign_col_base + k) != 0) return -1;
            }
        }
    }

    mpz_abs(val_z, val_z);

    /* Divide Special-Q first if provided on this side */
    if (special_q > 1ULL) {
        if (!mpz_divisible_ui_p(val_z, (unsigned long)special_q)) return 0;
        int cnt = 0;
        do {
            mpz_divexact_ui(val_z, val_z, (unsigned long)special_q);
            ++cnt;
        } while (mpz_divisible_ui_p(val_z, (unsigned long)special_q));
        if (cnt & 1) {
            if ((int)special_q <= side->B_bound) {
                /* Wait: special_q is normally > B_bound, handle safely just in case */
            }
            lp_out[(*n_lp_out)++] = (LPEntry){side_idx, special_q, special_rq};
            *is_full_side = 0;
        }
    }

    /* Small FB */
    for (int i = 0; i < side->n_small && mpz_cmp_ui(val_z, 1UL) > 0; ++i) {
        const FBItem *it = &side->small_fb[i];
        uint32_t p = it->p;
        int64_t bm = b % (int64_t)p;
        if (it->r == p) {
            if (bm != 0) continue;
        } else {
            int64_t am = a % (int64_t)p;
            if (am < 0) am += (int64_t)p;
            if (((uint64_t)am) != (((uint64_t)it->r * (uint64_t)bm) % (uint64_t)p)) continue;
        }
        if (mpz_divisible_ui_p(val_z, p)) {
            int cnt = 0;
            do {
                mpz_divexact_ui(val_z, val_z, p);
                ++cnt;
            } while (mpz_divisible_ui_p(val_z, p));
            if (cnt & 1) {
                if (append_col(col_buf, n_cols, col_cap, it->col_id) != 0) return -1;
            }
        }
    }

    /* Sieved FB */
    uint64_t rem64 = 0ULL;
    int in_u64 = 0;
    if (mpz_sizeinbase(val_z, 2) <= 62) {
        rem64 = (uint64_t)mpz_get_ui(val_z);
        in_u64 = 1;
    }

    for (int i = 0; i < side->n_sieve; ++i) {
        if (in_u64) {
            if (rem64 == 1ULL) break;
        } else {
            if (mpz_cmp_ui(val_z, 1UL) == 0) break;
        }
        const FBItem *it = &side->sieve_fb[i];
        uint32_t p = it->p;
        if (in_u64 && rem64 > (uint64_t)side->B_bound && rem64 < (uint64_t)p * (uint64_t)p) {
            break; /* remaining rem64 is prime > B_bound */
        }
        int64_t bm = b % (int64_t)p;
        if (it->r == p) {
            if (bm != 0) continue;
        } else {
            int64_t am = a % (int64_t)p;
            if (am < 0) am += (int64_t)p;
            if (((uint64_t)am) != (((uint64_t)it->r * (uint64_t)bm) % (uint64_t)p)) continue;
        }

        if (!in_u64) {
            if (mpz_divisible_ui_p(val_z, p)) {
                int cnt = 0;
                do {
                    mpz_divexact_ui(val_z, val_z, p);
                    ++cnt;
                } while (mpz_divisible_ui_p(val_z, p));
                if (cnt & 1) {
                    if (append_col(col_buf, n_cols, col_cap, it->col_id) != 0) return -1;
                }
                if (mpz_sizeinbase(val_z, 2) <= 62) {
                    rem64 = (uint64_t)mpz_get_ui(val_z);
                    in_u64 = 1;
                }
            }
        } else if (rem64 % p == 0ULL) {
            int cnt = 0;
            do {
                rem64 /= p;
                ++cnt;
            } while (rem64 % p == 0ULL);
            if (cnt & 1) {
                if (append_col(col_buf, n_cols, col_cap, it->col_id) != 0) return -1;
            }
        }
    }

    if (!in_u64) {
        if (mpz_sizeinbase(val_z, 2) <= 62) rem64 = (uint64_t)mpz_get_ui(val_z);
        else return 0;
    }

    if (rem64 > side->lp2_bound) return 0;

    uint64_t b2 = (uint64_t)side->B_bound * (uint64_t)side->B_bound;
    if (rem64 > 1ULL) {
        *is_full_side = 0;
        if (rem64 <= (uint64_t)side->B_bound) {
            /* Rare case when p*p early break wasn't hit or missed? Wait: couldn't happen unless p > B; skip safely */
            return 0;
        } else if (rem64 <= side->lp1_bound) {
            if (!(rem64 < b2 || gnfs_mr64(rem64))) {
                if (!use_2lp) return 0;
                uint64_t sp = gnfs_brent64(rem64, 200);
                if (sp <= 1ULL || sp >= rem64) return 0;
                uint64_t q1 = sp, q2 = rem64 / sp;
                if (q1 <= (uint64_t)side->B_bound || q2 <= (uint64_t)side->B_bound) return 0;
                if (q1 != q2) {
                    for (int k = 0; k < 2; ++k) {
                        uint64_t qv = (k == 0) ? q1 : q2;
                        if (qv == special_q) return 0;
                        uint64_t bm = (uint64_t)(b % (int64_t)qv);
                        uint64_t rq = (bm == 0ULL) ? qv : gnfs_mulmod64((uint64_t)((a % (int64_t)qv + (int64_t)qv) % (int64_t)qv), gnfs_invmod_p(bm, qv), qv);
                        lp_out[(*n_lp_out)++] = (LPEntry){side_idx, qv, rq};
                    }
                }
            } else {
                if (rem64 == special_q) return 0;
                uint64_t bm = (uint64_t)(b % (int64_t)rem64);
                uint64_t rq = (bm == 0ULL) ? rem64 : gnfs_mulmod64((uint64_t)((a % (int64_t)rem64 + (int64_t)rem64) % (int64_t)rem64), gnfs_invmod_p(bm, rem64), rem64);
                lp_out[(*n_lp_out)++] = (LPEntry){side_idx, rem64, rq};
            }
        } else {
            if (!use_2lp || gnfs_mr64(rem64)) return 0;
            uint64_t sp = gnfs_brent64(rem64, 220);
            if (sp <= 1ULL || sp >= rem64) return 0;
            uint64_t q1 = sp, q2 = rem64 / sp;
            if (q1 <= (uint64_t)side->B_bound || q2 <= (uint64_t)side->B_bound) return 0;
            if (q1 > side->lp1_bound || q2 > side->lp1_bound) return 0;
            if ((q1 >= b2 && !gnfs_mr64(q1)) || (q2 >= b2 && !gnfs_mr64(q2))) return 0;
            if (q1 != q2) {
                for (int k = 0; k < 2; ++k) {
                    uint64_t qv = (k == 0) ? q1 : q2;
                    if (qv == special_q) return 0;
                    uint64_t bm = (uint64_t)(b % (int64_t)qv);
                    uint64_t rq = (bm == 0ULL) ? qv : gnfs_mulmod64((uint64_t)((a % (int64_t)qv + (int64_t)qv) % (int64_t)qv), gnfs_invmod_p(bm, qv), qv);
                    lp_out[(*n_lp_out)++] = (LPEntry){side_idx, qv, rq};
                }
            }
        }
    }

    /* Quadratic character columns (using exact c_d * a - b * r_hat mod q_k) */
    if (side->deg >= 2) {
        for (int ci = 0; ci < side->n_chars; ++ci) {
            uint64_t q = side->chars[ci].q;
            uint64_t cd_q = (uint64_t)mpz_fdiv_ui(side->c_d, q);
            int64_t am = a % (int64_t)q;
            if (am < 0) am += (int64_t)q;
            int64_t bm = b % (int64_t)q;
            uint64_t t1 = gnfs_mulmod64(cd_q, (uint64_t)am, q);
            uint64_t t2 = gnfs_mulmod64((uint64_t)bm, side->chars[ci].r_hat, q);
            uint64_t res_q = (t1 >= t2) ? (t1 - t2) : (t1 + q - t2);
            if (res_q == 0ULL) return 0; /* rare collision with quad char prime: reject cleanly */
            if (gnfs_legendre64(res_q, q) == -1) {
                if (append_col(col_buf, n_cols, col_cap, side->char_col_base + ci) != 0) return -1;
            }
        }
    }

    return 1;
}

/* Estimate surviving excess after LP singleton peeling to decide when sieving can stop. */
static int compute_lp_peel_excess(
    const GNFSRel *rels,
    int n_rels,
    int n_fixed_rows,
    int n_lp_rows
) {
    if (n_rels <= n_fixed_rows) return -1000;
    int32_t *lp_deg = (int32_t *)calloc((size_t)(n_lp_rows > 0 ? n_lp_rows : 1), sizeof(int32_t));
    int32_t *lp_xor = (int32_t *)calloc((size_t)(n_lp_rows > 0 ? n_lp_rows : 1), sizeof(int32_t));
    uint8_t *active = (uint8_t *)malloc((size_t)n_rels);
    int32_t *q = (int32_t *)malloc((size_t)(n_lp_rows > 0 ? n_lp_rows : 1) * sizeof(int32_t));
    if (!lp_deg || !lp_xor || !active || !q) {
        free(lp_deg); free(lp_xor); free(active); free(q);
        return -1000;
    }
    memset(active, 1, (size_t)n_rels);
    for (int r = 0; r < n_rels; ++r) {
        for (int k = 0; k < rels[r].n_cols; ++k) {
            int32_t c = rels[r].cols[k];
            if (c >= n_fixed_rows) {
                int lp = c - n_fixed_rows;
                lp_deg[lp]++;
                lp_xor[lp] ^= r;
            }
        }
    }
    int qh = 0, qt = 0;
    for (int i = 0; i < n_lp_rows; ++i) {
        if (lp_deg[i] == 1) q[qt++] = i;
    }
    int act_rels = n_rels;
    while (qh < qt) {
        int lp = q[qh++];
        if (lp_deg[lp] != 1) continue;
        int r = lp_xor[lp];
        if (r < 0 || r >= n_rels || !active[r]) continue;
        active[r] = 0;
        --act_rels;
        for (int k = 0; k < rels[r].n_cols; ++k) {
            int32_t c = rels[r].cols[k];
            if (c >= n_fixed_rows) {
                int l2 = c - n_fixed_rows;
                lp_deg[l2]--;
                lp_xor[l2] ^= r;
                if (lp_deg[l2] == 1) q[qt++] = l2;
            }
        }
    }
    int act_lps = 0;
    for (int i = 0; i < n_lp_rows; ++i) if (lp_deg[i] > 0) ++act_lps;
    free(lp_deg); free(lp_xor); free(active); free(q);
    return act_rels - (n_fixed_rows + act_lps);
}

/* Estimate log2 |F(a, b)| quickly across a 1D chunk */
static double estimate_max_log2_homog(const mpz_t *coeffs, int deg, int64_t a0, int64_t a1, int64_t b0, int64_t b1, mpz_t val, mpz_t t1, mpz_t t2) {
    int64_t as[3] = {a0, (a0 + a1) >> 1, a1};
    int64_t bs[3] = {b0, (b0 + b1) >> 1, b1};
    double mx = 1.0;
    for (int k = 0; k < 3; ++k) {
        eval_homog_mpz(coeffs, deg, as[k], bs[k], val, t1, t2);
        mpz_abs(val, val);
        if (mpz_cmp_ui(val, 2UL) > 0) {
            signed long ex = 0;
            double mn = mpz_get_d_2exp(&ex, val);
            double l2 = (double)ex + log2(fabs(mn));
            if (l2 > mx) mx = l2;
        }
    }
    return mx;
}

/* 2D Gauss reduction of Special-Q basis: L_q = Z*(q, 0) + Z*(r_q, 1) */
static void gauss_reduce_special_q(int64_t q, int64_t r_q, int64_t *u0, int64_t *v0, int64_t *u1, int64_t *v1) {
    int64_t ax0 = q, ay0 = 0;
    int64_t ax1 = (r_q <= (q >> 1)) ? r_q : (r_q - q), ay1 = 1;
    while (1) {
        __int128 n0 = (__int128)ax0 * ax0 + (__int128)ay0 * ay0;
        __int128 n1 = (__int128)ax1 * ax1 + (__int128)ay1 * ay1;
        if (n0 > n1) {
            int64_t tx = ax0, ty = ay0;
            ax0 = ax1; ay0 = ay1; ax1 = tx; ay1 = ty;
            n0 = n1;
        }
        __int128 dot = (__int128)ax0 * ax1 + (__int128)ay0 * ay1;
        int64_t mu = (dot >= 0) ? (int64_t)((2 * dot + n0) / (2 * n0)) : -(int64_t)((-2 * dot + n0) / (2 * n0));
        if (mu == 0) break;
        ax1 -= mu * ax0;
        ay1 -= mu * ay0;
        __int128 n1_new = (__int128)ax1 * ax1 + (__int128)ay1 * ay1;
        if (n1_new >= n0) break;
    }
    *u0 = ax0; *v0 = ay0; *u1 = ax1; *v1 = ay1;
}

/* Shared local dependency checker for GNFS (side0 + side1) OR MNFS (rat + field1 + field2) */
static int extract_gnfs_factor_from_rel_subset(
    const mpz_t N,
    const mpz_t m_root,
    const GNFSSide *side0,
    const GNFSSide *side1,
    const GNFSSide *side2, /* NULL for standard 2-side GNFS, non-NULL for MNFS V=2 */
    const GNFSRel *rels,
    const int *chosen_idx,
    int n_chosen,
    mpz_t factor_out
) {
    mpz_t *val_eval0 = NULL;
    int32_t *exp_sum0 = NULL;

    /* Count subsets per field */
    int cnt1 = 0, cnt2 = 0;
    for (int k = 0; k < n_chosen; ++k) {
        if (rels[chosen_idx[k]].field_id == 1) ++cnt1;
        else ++cnt2;
    }
    if (side2 == NULL) {
        if (n_chosen <= 0 || (n_chosen & 1)) return 0;
    } else {
        if (n_chosen <= 0 || (cnt1 & 1) || (cnt2 & 1)) return 0;
    }

    /* Side 0 contribution (either exact rational square root R if deg0==1, or Hensel sqrt beta0 if deg0==2) */
    mpz_t S0, S1, S2, lhs, rhs, mult, tmp, f1d_m, f2d_m, f0d_m;
    mpz_init_set_ui(S0, 1UL); mpz_init_set_ui(S1, 1UL); mpz_init_set_ui(S2, 1UL);
    mpz_init(lhs); mpz_init(rhs); mpz_init(mult); mpz_init(tmp);
    mpz_init(f0d_m); mpz_init(f1d_m); mpz_init(f2d_m);

    int64_t *a_sub1 = (int64_t *)malloc((size_t)(cnt1 > 0 ? cnt1 : 1) * sizeof(int64_t));
    int64_t *b_sub1 = (int64_t *)malloc((size_t)(cnt1 > 0 ? cnt1 : 1) * sizeof(int64_t));
    int64_t *a_sub2 = (side2 != NULL) ? (int64_t *)malloc((size_t)(cnt2 > 0 ? cnt2 : 1) * sizeof(int64_t)) : NULL;
    int64_t *b_sub2 = (side2 != NULL) ? (int64_t *)malloc((size_t)(cnt2 > 0 ? cnt2 : 1) * sizeof(int64_t)) : NULL;
    if (!a_sub1 || !b_sub1 || (side2 && (!a_sub2 || !b_sub2))) {
        free(a_sub1); free(b_sub1); free(a_sub2); free(b_sub2);
        mpz_clear(S0); mpz_clear(S1); mpz_clear(S2);
        mpz_clear(lhs); mpz_clear(rhs); mpz_clear(mult); mpz_clear(tmp);
        mpz_clear(f0d_m); mpz_clear(f1d_m); mpz_clear(f2d_m);
        return -1;
    }

    int w1 = 0, w2 = 0;
    for (int k = 0; k < n_chosen; ++k) {
        const GNFSRel *rr = &rels[chosen_idx[k]];
        if (rr->field_id == 1) { a_sub1[w1] = rr->a; b_sub1[w1] = rr->b; ++w1; }
        else { a_sub2[w2] = rr->a; b_sub2[w2] = rr->b; ++w2; }
    }

    int ok_all = 1;

    if (side0->deg == 1) {
        /* Exact rational product sqrt: side0 coeffs [c0, c1], where c1*m + c0 == 0 mod N => prod (c1 a + c0 b) = R^2 */
        /* Note: if c1 != 1, prod(c1 a + c0 b) = c1^|S| * prod(a - bm) */
        mpz_t prod0, t1, t2, gtmp;
        mpz_init_set_ui(prod0, 1UL);
        mpz_init(t1); mpz_init(t2); mpz_init(gtmp);
        /* Count prime exponents via direct exact trial division + gcd-factored cofactors of all chosen rels on side 0 */
        /* Simpler & 100% immune to any missed LP/2LP: collect unique primes touching side0 OR factor side0 integers mod small+large! */
        int n_fb_all = side0->n_small + side0->n_sieve;
        exp_sum0 = (int32_t *)calloc((size_t)(n_fb_all > 0 ? n_fb_all : 1), sizeof(int32_t));
        uint64_t *rem_lps = (uint64_t *)malloc((size_t)n_chosen * 3ULL * sizeof(uint64_t));
        int n_rlp = 0;
        for (int k = 0; k < n_chosen; ++k) {
            const GNFSRel *rr = &rels[chosen_idx[k]];
            eval_homog_mpz(side0->coeffs, 1, rr->a, rr->b, gtmp, t1, t2);
            mpz_abs(gtmp, gtmp);
            for (int i = 0; i < side0->n_small && mpz_cmp_ui(gtmp, 1UL) > 0; ++i) {
                uint32_t p = side0->small_fb[i].p;
                while (mpz_divisible_ui_p(gtmp, p)) { mpz_divexact_ui(gtmp, gtmp, p); exp_sum0[i]++; }
            }
            for (int i = 0; i < side0->n_sieve && mpz_cmp_ui(gtmp, 1UL) > 0; ++i) {
                uint32_t p = side0->sieve_fb[i].p;
                while (mpz_divisible_ui_p(gtmp, p)) { mpz_divexact_ui(gtmp, gtmp, p); exp_sum0[side0->n_small + i]++; }
            }
            if (mpz_cmp_ui(gtmp, 1UL) > 0 && mpz_sizeinbase(gtmp, 2) <= 62) {
                uint64_t r64 = (uint64_t)mpz_get_ui(gtmp);
                if (gnfs_mr64(r64)) {
                    rem_lps[n_rlp++] = r64;
                } else {
                    uint64_t sp = gnfs_brent64(r64, 240);
                    if (sp > 1ULL && sp < r64) {
                        rem_lps[n_rlp++] = sp;
                        rem_lps[n_rlp++] = r64 / sp;
                    } else ok_all = 0;
                }
            } else if (mpz_cmp_ui(gtmp, 1UL) > 0) {
                ok_all = 0;
            }
        }
        if (ok_all) {
            for (int i = 0; i < side0->n_small; ++i) {
                if (exp_sum0[i] & 1) { ok_all = 0; break; }
                int he = exp_sum0[i] >> 1;
                if (he > 0) {
                    mpz_ui_pow_ui(t1, side0->small_fb[i].p, (unsigned long)he);
                    mpz_mul(S0, S0, t1);
                    mpz_mod(S0, S0, N);
                }
            }
            for (int i = 0; i < side0->n_sieve && ok_all; ++i) {
                int idx = side0->n_small + i;
                if (exp_sum0[idx] & 1) { ok_all = 0; break; }
                int he = exp_sum0[idx] >> 1;
                if (he > 0) {
                    mpz_ui_pow_ui(t1, side0->sieve_fb[i].p, (unsigned long)he);
                    mpz_mul(S0, S0, t1);
                    mpz_mod(S0, S0, N);
                }
            }
            /* Sort & pair LPs */
            if (ok_all && n_rlp > 0) {
                if (n_rlp & 1) ok_all = 0;
                for (int i = 1; i < n_rlp && ok_all; ++i) {
                    uint64_t kv = rem_lps[i];
                    int j = i - 1;
                    while (j >= 0 && rem_lps[j] > kv) { rem_lps[j + 1] = rem_lps[j]; --j; }
                    rem_lps[j + 1] = kv;
                }
                for (int i = 0; i < n_rlp && ok_all; i += 2) {
                    if (rem_lps[i] != rem_lps[i + 1]) { ok_all = 0; break; }
                    mpz_set_ui(t1, (unsigned long)(rem_lps[i] & 0xFFFFFFFFULL));
                    if (rem_lps[i] >> 32) {
                        mpz_set_ui(t2, (unsigned long)(rem_lps[i] >> 32));
                        mpz_mul_2exp(t2, t2, 32);
                        mpz_add(t1, t1, t2);
                    }
                    mpz_mul(S0, S0, t1);
                    mpz_mod(S0, S0, N);
                }
            }
        }
        free(exp_sum0);
        free(rem_lps);
        mpz_clear(prod0); mpz_clear(t1); mpz_clear(t2); mpz_clear(gtmp);
    } else {
        /* Side 0 has degree 2 (Montgomery (2,2)) */
        int rc0 = gnfs_alg_sqrt_c(N, side0->deg, side0->coeffs, m_root, n_chosen, a_sub1, b_sub1, side0->B_bound, S0);
        if (rc0 != 1) ok_all = 0;
    }
    (void)val_eval0;

    if (ok_all && cnt1 > 0) {
        int rc1 = gnfs_alg_sqrt_c(N, side1->deg, side1->coeffs, m_root, cnt1, a_sub1, b_sub1, side1->B_bound, S1);
        if (rc1 != 1) ok_all = 0;
    }
    if (ok_all && side2 != NULL && cnt2 > 0) {
        int rc2 = gnfs_alg_sqrt_c(N, side2->deg, side2->coeffs, m_root, cnt2, a_sub2, b_sub2, side2->B_bound, S2);
        if (rc2 != 1) ok_all = 0;
    }

    int factor_found = 0;
    if (ok_all) {
        /* Helper lambda-equivalent: compute f_hat'(m_hat) * c_d^(|S|/2) mod N for non-linear sides */
        mpz_set_ui(f0d_m, 1UL);
        mpz_set_ui(f1d_m, 1UL);
        mpz_set_ui(f2d_m, 1UL);

        for (int pass_s = 0; pass_s < 3; ++pass_s) {
            const GNFSSide *sd = (pass_s == 0) ? side0 : ((pass_s == 1) ? side1 : side2);
            int cnt_s = (pass_s == 0) ? n_chosen : ((pass_s == 1) ? cnt1 : cnt2);
            mpz_t *tgt = (pass_s == 0) ? &f0d_m : ((pass_s == 1) ? &f1d_m : &f2d_m);
            if (!sd) continue;
            if (sd->deg == 1) {
                /* c_{0,1}^(|S|/2) mod N */
                mpz_powm_ui(*tgt, sd->c_d, (unsigned long)(cnt_s >> 1), N);
            } else if (cnt_s == 0) {
                mpz_set_ui(*tgt, 1UL);
            } else {
                /* Evaluate f_hat'(m_hat) * c_d^(cnt_s/2) mod N */
                mpz_t mh, cdp, fh[4], dfh, tm;
                mpz_init(mh); mpz_init_set_ui(cdp, 1UL); mpz_init(dfh); mpz_init(tm);
                for (int i = 0; i < 4; ++i) mpz_init(fh[i]);
                mpz_set_ui(fh[sd->deg], 1UL);
                for (int j = sd->deg - 1; j >= 0; --j) {
                    mpz_mul(fh[j], sd->coeffs[j], cdp);
                    mpz_mul(cdp, cdp, sd->c_d);
                }
                mpz_mul(mh, sd->c_d, m_root);
                mpz_mod(mh, mh, N);
                /* df_hat(mh) */
                mpz_set_ui(dfh, (unsigned long)sd->deg);
                for (int j = sd->deg - 1; j >= 1; --j) {
                    mpz_mul(dfh, dfh, mh);
                    mpz_mul_ui(tm, fh[j], (unsigned long)j);
                    mpz_add(dfh, dfh, tm);
                    mpz_mod(dfh, dfh, N);
                }
                mpz_powm_ui(tm, sd->c_d, (unsigned long)(cnt_s >> 1), N);
                mpz_mul(*tgt, dfh, tm);
                mpz_mod(*tgt, *tgt, N);
                mpz_clear(mh); mpz_clear(cdp); mpz_clear(dfh); mpz_clear(tm);
                for (int i = 0; i < 4; ++i) mpz_clear(fh[i]);
            }
        }

        if (side2 == NULL) {
            /* X = S0 * f1d_m, Y = S1 * f0d_m mod N */
            mpz_mul(lhs, S0, f1d_m);
            mpz_mod(lhs, lhs, N);
            mpz_mul(rhs, S1, f0d_m);
            mpz_mod(rhs, rhs, N);
        } else {
            /* MNFS: S0^2 = prod(g) -> X = S0 * f1d_m * f2d_m, Y = S1 * S2 * f0d_m */
            mpz_mul(lhs, S0, f1d_m);
            mpz_mod(lhs, lhs, N);
            mpz_mul(lhs, lhs, f2d_m);
            mpz_mod(lhs, lhs, N);

            mpz_mul(rhs, S1, S2);
            mpz_mod(rhs, rhs, N);
            mpz_mul(rhs, rhs, f0d_m);
            mpz_mod(rhs, rhs, N);
        }

        mpz_sub(tmp, lhs, rhs);
        mpz_gcd(mult, tmp, N);
        if (mpz_cmp_ui(mult, 1UL) > 0 && mpz_cmp(mult, N) < 0) {
            mpz_set(factor_out, mult);
            factor_found = 1;
        } else {
            mpz_add(tmp, lhs, rhs);
            mpz_gcd(mult, tmp, N);
            if (mpz_cmp_ui(mult, 1UL) > 0 && mpz_cmp(mult, N) < 0) {
                mpz_set(factor_out, mult);
                factor_found = 1;
            }
        }
    }

    free(a_sub1); free(b_sub1); free(a_sub2); free(b_sub2);
    mpz_clear(S0); mpz_clear(S1); mpz_clear(S2);
    mpz_clear(lhs); mpz_clear(rhs); mpz_clear(mult); mpz_clear(tmp);
    mpz_clear(f0d_m); mpz_clear(f1d_m); mpz_clear(f2d_m);
    return factor_found;
}

/* ========================================================================= */
/* Unified Two-Sided & MNFS (V=2) GNFS Sieve + SGE + Block Lanczos Driver    */
/* ========================================================================= */

static int run_gnfs_core(
    const mpz_t N,
    const mpz_t m_root,
    int deg0, const mpz_t *f0_c,
    int deg1, const mpz_t *f1_c,
    int has_field2, int deg2, const mpz_t *f2_c,
    int B0, int B1,
    int use_special_q,
    int use_2lp,
    int A_lim,
    int B_lim,
    int n_threads,
    double timeout_s,
    mpz_t factor_out,
    double *stats_out
) {
    double t0 = omp_get_wtime();
    double deadline = t0 + ((timeout_s > 0.1) ? timeout_s : 60.0);

    int thr = (n_threads > 0) ? n_threads : omp_get_max_threads();
    if (thr < 1) thr = 1;
    if (thr > 16) thr = 16;

    int max_B = (B0 > B1) ? B0 : B1;
    uint32_t *all_primes = NULL;
    int n_all_primes = gnfs_sieve_primes_upto(max_B + 100, &all_primes);
    if (n_all_primes < 0) return -1;

    int skip_cut = 13;
    GNFSSide side0, side1, side2;
    int col_off = has_field2 ? 2 : 1; /* parity bits: bit 0 (and bit 1 in MNFS) */
    col_off = side_init(&side0, deg0, f0_c, B0, skip_cut, all_primes, n_all_primes, use_2lp, col_off);
    if (col_off < 0) { free(all_primes); side_clear(&side0); return -1; }
    col_off = side_init(&side1, deg1, f1_c, B1, skip_cut, all_primes, n_all_primes, use_2lp, col_off);
    if (col_off < 0) { free(all_primes); side_clear(&side0); side_clear(&side1); return -1; }
    if (has_field2) {
        col_off = side_init(&side2, deg2, f2_c, B1, skip_cut, all_primes, n_all_primes, use_2lp, col_off);
        if (col_off < 0) { free(all_primes); side_clear(&side0); side_clear(&side1); side_clear(&side2); return -1; }
    } else {
        memset(&side2, 0, sizeof(side2));
    }
    free(all_primes);

    int n_fixed_rows = col_off;

    /* Precompute Special-Q list if enabled: primes q > B1 with affine roots of f1 (and f2 in MNFS) */
    typedef struct { uint64_t q; uint64_t r_q; uint8_t field_id; } SQItem;
    SQItem *sq_list = NULL;
    int n_sq = 0;
    if (use_special_q) {
        int cap_sq = 24576;
        sq_list = (SQItem *)malloc((size_t)cap_sq * sizeof(SQItem));
        if (!sq_list) {
            side_clear(&side0); side_clear(&side1); if (has_field2) side_clear(&side2);
            return -1;
        }
        uint64_t q_max = (uint64_t)B1 * 40ULL + 50000ULL;
        uint64_t q = (uint64_t)(B1 + 1);
        if ((q & 1ULL) == 0ULL) ++q;
        for (; q < q_max && n_sq < cap_sq - 8; q += 2ULL) {
            if (!gnfs_mr64(q)) continue;
            if (!mpz_divisible_ui_p(side1.c_d, q)) {
                uint64_t rts[4];
                int nr = poly_roots_mod_p_u64(side1.coeffs, side1.deg, q, rts);
                for (int ri = 0; ri < nr && n_sq < cap_sq; ++ri) {
                    sq_list[n_sq++] = (SQItem){q, rts[ri], 1U};
                }
            }
            if (has_field2 && !mpz_divisible_ui_p(side2.c_d, q)) {
                uint64_t rts[4];
                int nr = poly_roots_mod_p_u64(side2.coeffs, side2.deg, q, rts);
                for (int ri = 0; ri < nr && n_sq < cap_sq; ++ri) {
                    sq_list[n_sq++] = (SQItem){q, rts[ri], 2U};
                }
            }
        }
    }

    double t_setup_end = omp_get_wtime();

    int cap_rels = n_fixed_rows * 3 + 4096;
    GNFSRel *rels = (GNFSRel *)malloc((size_t)cap_rels * sizeof(GNFSRel));
    GHashMap64 seen_ab, lp_map;
    if (!rels || ghashmap_init(&seen_ab, 32768) != 0 || ghashmap_init(&lp_map, 32768) != 0) {
        free(rels); ghashmap_free(&seen_ab); ghashmap_free(&lp_map); free(sq_list);
        side_clear(&side0); side_clear(&side1); if (has_field2) side_clear(&side2);
        return -1;
    }

    int n_rels = 0;
    int32_t next_lp_id = 0;
    int64_t cnt_full = 0, cnt_1lp = 0, cnt_2lp = 0;
    volatile int stop_flag = 0;
    int target_excess = 48;
    int next_check_rels = n_fixed_rows + 80;
    int cur_excess = -1000;

    int line_b_cursor = 1;
    int sq_cursor = 0;
    int alloc_fail = 0;

    double fudge0 = side0.skip_bits + log2((double)side0.lp1_bound) + (use_2lp ? ((side0.deg >= 2) ? 9.5 : 8.5) : 5.5);
    double max_f0 = side0.skip_bits + log2((double)side0.lp2_bound) + 5.5;
    if (fudge0 > max_f0) fudge0 = max_f0;

    double fudge1 = side1.skip_bits + log2((double)side1.lp1_bound) + (use_2lp ? 9.5 : 5.5);
    double max_f1 = side1.skip_bits + log2((double)side1.lp2_bound) + 5.5;
    if (fudge1 > max_f1) fudge1 = max_f1;

    double fudge2 = has_field2 ? (side2.skip_bits + log2((double)side2.lp1_bound) + (use_2lp ? 9.5 : 5.5)) : 0.0;
    if (has_field2) {
        double max_f2 = side2.skip_bits + log2((double)side2.lp2_bound) + 5.5;
        if (fudge2 > max_f2) fudge2 = max_f2;
    }

    /* Compute Special-Q grid dimensions fitting comfortably in L1d */
    int I_q = (A_lim < 2048) ? ((A_lim + 63) & ~63) : 2048;
    if (I_q < 512) I_q = 512;
    int J_q = (B_lim < 1024) ? B_lim : 1024;
    if (J_q < 64) J_q = 64;

    int solved = 0;
    double total_linalg_ms = 0.0;
    double total_sqrt_ms = 0.0;
    int last_m_act = 0, last_n_act = 0;

    while (!solved && omp_get_wtime() < deadline && !alloc_fail) {
        stop_flag = (cur_excess >= target_excess);
        if (!stop_flag && ((use_special_q && sq_cursor >= n_sq) || (!use_special_q && line_b_cursor > B_lim))) {
            break;
        }

        #pragma omp parallel num_threads(thr) if(!stop_flag)
        {
            typedef struct {
                int64_t a, b;
                uint8_t field_id;
                int32_t n_cols;
                int32_t *cols;
                int n_lp;
                LPEntry lps[8];
                uint8_t is_full;
            } LocalRel;

            mpz_t val0, val1, val2, t1, t2;
            mpz_init(val0); mpz_init(val1); mpz_init(val2); mpz_init(t1); mpz_init(t2);

            int row_w = use_special_q ? (2 * I_q) : (2 * A_lim + 1);
            int sieve_blk = (row_w > 16384) ? 16384 : row_w;
            uint8_t *buf0 = (uint8_t *)malloc((size_t)sieve_blk);
            uint8_t *buf1 = (uint8_t *)malloc((size_t)sieve_blk);
            uint8_t *buf2 = has_field2 ? (uint8_t *)malloc((size_t)sieve_blk) : NULL;

            int32_t *td_cols = (int32_t *)malloc(256 * sizeof(int32_t));
            int32_t td_cap = 256;

            int max_alg_sieve = (has_field2 && side2.n_sieve > side1.n_sieve) ? side2.n_sieve : side1.n_sieve;
            int32_t *rho0 = use_special_q ? (int32_t *)malloc((size_t)(side0.n_sieve + 1) * sizeof(int32_t)) : NULL;
            int32_t *off0 = use_special_q ? (int32_t *)malloc((size_t)(side0.n_sieve + 1) * sizeof(int32_t)) : NULL;
            int32_t *rho1 = use_special_q ? (int32_t *)malloc((size_t)(max_alg_sieve + 1) * sizeof(int32_t)) : NULL;
            int32_t *off1 = use_special_q ? (int32_t *)malloc((size_t)(max_alg_sieve + 1) * sizeof(int32_t)) : NULL;
            int32_t *rho2 = NULL;
            int32_t *off2 = NULL;

            LocalRel *loc = (LocalRel *)malloc(128 * sizeof(LocalRel));
            int n_loc = 0, cap_loc = 128;

            while (!stop_flag && omp_get_wtime() < deadline) {
                if (!use_special_q) {
                    /* ---------- LINE SIEVE MODE ---------- */
                    int my_b0 = 0, my_b1 = 0;
                    #pragma omp critical(gnfs_work_pop)
                    {
                        if (!stop_flag && line_b_cursor <= B_lim) {
                            my_b0 = line_b_cursor;
                            int step = 8;
                            line_b_cursor += step;
                            my_b1 = (line_b_cursor - 1 < B_lim) ? (line_b_cursor - 1) : B_lim;
                        }
                    }
                    if (my_b0 == 0) break;

                    for (int b = my_b0; b <= my_b1 && !stop_flag && omp_get_wtime() < deadline; ++b) {
                        for (int b_off = 0; b_off < 2 * A_lim + 1; b_off += sieve_blk) {
                            int blen = (2 * A_lim + 1) - b_off;
                            if (blen > sieve_blk) blen = sieve_blk;
                            int64_t a_start = -(int64_t)A_lim + (int64_t)b_off;

                            for (int seg = 0; seg < blen; seg += 256) {
                                int sl = (seg + 256 <= blen) ? 256 : (blen - seg);
                                int64_t s0 = a_start + (int64_t)seg;
                                int64_t s1 = s0 + (int64_t)(sl - 1);
                                double ml0 = estimate_max_log2_homog(side0.coeffs, side0.deg, s0, s1, b, b, val0, t1, t2);
                                double ml1 = estimate_max_log2_homog(side1.coeffs, side1.deg, s0, s1, b, b, val1, t1, t2);
                                int th0 = (int)llround(ml0 - fudge0);
                                int th1 = (int)llround(ml1 - fudge1);
                                if (th0 < 1) th0 = 1;
                                if (th0 > 120) th0 = 120;
                                if (th1 < 1) th1 = 1;
                                if (th1 > 120) th1 = 120;
                                memset(buf0 + seg, (uint8_t)(128 - th0), (size_t)sl);
                                memset(buf1 + seg, (uint8_t)(128 - th1), (size_t)sl);
                                if (has_field2) {
                                    double ml2 = estimate_max_log2_homog(side2.coeffs, side2.deg, s0, s1, b, b, val2, t1, t2);
                                    int th2 = (int)llround(ml2 - fudge2);
                                    if (th2 < 1) th2 = 1;
                                    if (th2 > 120) th2 = 120;
                                    memset(buf2 + seg, (uint8_t)(128 - th2), (size_t)sl);
                                }
                            }

                            /* Sieve side 0, side 1, and optional field 2 */
                            for (int pass_s = 0; pass_s < (has_field2 ? 3 : 2); ++pass_s) {
                                const GNFSSide *sd = (pass_s == 0) ? &side0 : ((pass_s == 1) ? &side1 : &side2);
                                uint8_t *bf = (pass_s == 0) ? buf0 : ((pass_s == 1) ? buf1 : buf2);
                                for (int i = 0; i < sd->n_sieve; ++i) {
                                    int32_t p = (int32_t)sd->sieve_fb[i].p;
                                    int32_t r = (int32_t)sd->sieve_fb[i].r;
                                    uint8_t lp = sd->sieve_fb[i].logp;
                                    if (r == p) {
                                        if ((b % p) == 0) {
                                            for (int k = 0; k < blen; ++k) bf[k] += lp;
                                        }
                                        continue;
                                    }
                                    int64_t a_target = (int64_t)r * (int64_t)b;
                                    int64_t diff_mod = (a_target - a_start) % (int64_t)p;
                                    if (diff_mod < 0) diff_mod += (int64_t)p;
                                    for (int pos = (int)diff_mod; pos < blen; pos += p) {
                                        bf[pos] += lp;
                                    }
                                }
                            }

                            /* Scan joint survivors across 8 bytes simultaneously */
                            for (int jj = 0; jj < blen; ++jj) {
                                if ((jj & 7) == 0 && jj + 8 <= blen) {
                                    uint64_t w0, w1, joint;
                                    memcpy(&w0, buf0 + jj, 8);
                                    memcpy(&w1, buf1 + jj, 8);
                                    if (has_field2) {
                                        uint64_t w2;
                                        memcpy(&w2, buf2 + jj, 8);
                                        joint = w0 & (w1 | w2);
                                    } else {
                                        joint = w0 & w1;
                                    }
                                    if ((joint & 0x8080808080808080ULL) == 0ULL) {
                                        jj += 7;
                                        continue;
                                    }
                                }
                                int hit0 = (buf0[jj] >= 128U);
                                if (!hit0) continue;
                                int hit1 = (buf1[jj] >= 128U);
                                int hit2 = has_field2 && (buf2[jj] >= 128U);
                                if (!hit1 && !hit2) continue;

                                int64_t a = a_start + (int64_t)jj;
                                if (a == 0) continue;
                                uint64_t ga = gnfs_gcd64((uint64_t)(a > 0 ? a : -a), (uint64_t)b);
                                if (ga != 1ULL) continue;

                                int32_t n_c0 = 0;
                                LPEntry lps[8];
                                int n_lp0 = 0, n_lp1 = 0;
                                uint8_t full0 = 1, full1 = 1;
                                int ok0 = trial_divide_side(&side0, 0, a, b, 0ULL, 0ULL, val0, t1, t2, use_2lp, &td_cols, &n_c0, &td_cap, lps, &n_lp0, &full0);
                                if (ok0 != 1) continue;

                                if (hit1) {
                                    int32_t n_c_tot = n_c0;
                                    if (append_col(&td_cols, &n_c_tot, &td_cap, 0) != 0) continue;
                                    n_lp1 = 0; full1 = 1;
                                    int ok1 = trial_divide_side(&side1, 1, a, b, 0ULL, 0ULL, val1, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps + n_lp0, &n_lp1, &full1);
                                    if (ok1 == 1) {
                                        if (n_loc >= cap_loc) {
                                            cap_loc *= 2;
                                            loc = (LocalRel *)realloc(loc, (size_t)cap_loc * sizeof(LocalRel));
                                        }
                                        LocalRel *lr = &loc[n_loc++];
                                        lr->a = a; lr->b = b; lr->field_id = 1U;
                                        lr->n_cols = n_c_tot;
                                        lr->cols = (int32_t *)malloc((size_t)n_c_tot * sizeof(int32_t));
                                        memcpy(lr->cols, td_cols, (size_t)n_c_tot * sizeof(int32_t));
                                        lr->n_lp = n_lp0 + n_lp1;
                                        for (int u = 0; u < lr->n_lp; ++u) lr->lps[u] = lps[u];
                                        lr->is_full = (uint8_t)(full0 && full1);
                                    }
                                }
                                if (hit2) {
                                    int32_t n_c_tot = 0;
                                    if (append_col(&td_cols, &n_c_tot, &td_cap, 1) != 0) continue; /* field 2 parity row 1 */
                                    n_lp0 = 0; n_lp1 = 0; full0 = 1; full1 = 1;
                                    if (trial_divide_side(&side0, 0, a, b, 0ULL, 0ULL, val0, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps, &n_lp0, &full0) == 1 &&
                                        trial_divide_side(&side2, 2, a, b, 0ULL, 0ULL, val2, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps + n_lp0, &n_lp1, &full1) == 1) {
                                        if (n_loc >= cap_loc) {
                                            cap_loc *= 2;
                                            loc = (LocalRel *)realloc(loc, (size_t)cap_loc * sizeof(LocalRel));
                                        }
                                        LocalRel *lr = &loc[n_loc++];
                                        lr->a = a; lr->b = b; lr->field_id = 2U;
                                        lr->n_cols = n_c_tot;
                                        lr->cols = (int32_t *)malloc((size_t)n_c_tot * sizeof(int32_t));
                                        memcpy(lr->cols, td_cols, (size_t)n_c_tot * sizeof(int32_t));
                                        lr->n_lp = n_lp0 + n_lp1;
                                        for (int u = 0; u < lr->n_lp; ++u) lr->lps[u] = lps[u];
                                        lr->is_full = (uint8_t)(full0 && full1);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    /* ---------- SPECIAL-Q 2D LATTICE SIEVE MODE ---------- */
                    SQItem my_sq;
                    int got_sq = 0;
                    #pragma omp critical(gnfs_work_pop)
                    {
                        if (!stop_flag && sq_cursor < n_sq) {
                            my_sq = sq_list[sq_cursor++];
                            got_sq = 1;
                        }
                    }
                    if (!got_sq) break;

                    const GNFSSide *alg_sd = (my_sq.field_id == 1U) ? &side1 : &side2;
                    double f_alg = (my_sq.field_id == 1U) ? fudge1 : fudge2;
                    int64_t u0, v0, u1, v1;
                    gauss_reduce_special_q((int64_t)my_sq.q, (int64_t)my_sq.r_q, &u0, &v0, &u1, &v1);

                    /* Transform FB0 & alg_sd ideals into rho and initial row-1 offset in [0, 2*I_q) */
                    for (int pass_s = 0; pass_s < 2; ++pass_s) {
                        const GNFSSide *sd = (pass_s == 0) ? &side0 : alg_sd;
                        int32_t *rhop = (pass_s == 0) ? rho0 : rho1;
                        int32_t *offp = (pass_s == 0) ? off0 : off1;
                        for (int i = 0; i < sd->n_sieve; ++i) {
                            int64_t p = (int64_t)sd->sieve_fb[i].p;
                            int64_t r = (int64_t)sd->sieve_fb[i].r;
                            int64_t Ap, Bp;
                            if (r == p) {
                                Ap = v0 % p;
                                Bp = v1 % p;
                            } else {
                                Ap = (u0 - r * v0) % p;
                                Bp = (u1 - r * v1) % p;
                            }
                            if (Ap < 0) Ap += p;
                            if (Bp < 0) Bp += p;
                            if (Ap == 0) {
                                rhop[i] = (Bp == 0) ? -2 : -3;
                                offp[i] = (Bp == 0) ? 0 : -1;
                            } else {
                                uint64_t invA = gnfs_invmod_p((uint64_t)Ap, (uint64_t)p);
                                uint64_t negB = (Bp == 0) ? 0ULL : ((uint64_t)p - (uint64_t)Bp);
                                int64_t rh = (int64_t)gnfs_mulmod64(negB, invA, (uint64_t)p);
                                int64_t st = (rh + (int64_t)I_q) % p;
                                if (st < 0) st += p;
                                rhop[i] = (int32_t)rh;
                                offp[i] = (int32_t)st;
                            }
                        }
                    }
                    (void)rho2; (void)off2;

                    double log2_q = log2((double)my_sq.q);
                    int rlen = 2 * I_q;
                    for (int j = 1; j <= J_q && !stop_flag && omp_get_wtime() < deadline; ++j) {
                        for (int seg = 0; seg < rlen; seg += 256) {
                            int sl = (seg + 256 <= rlen) ? 256 : (rlen - seg);
                            int64_t iL = (int64_t)seg - (int64_t)I_q;
                            int64_t iR = iL + (int64_t)(sl - 1);
                            int64_t aL = u0 * iL + u1 * (int64_t)j;
                            int64_t bL = v0 * iL + v1 * (int64_t)j;
                            int64_t aR = u0 * iR + u1 * (int64_t)j;
                            int64_t bR = v0 * iR + v1 * (int64_t)j;

                            double ml0 = estimate_max_log2_homog(side0.coeffs, side0.deg, aL, aR, bL, bR, val0, t1, t2);
                            double ml1 = estimate_max_log2_homog(alg_sd->coeffs, alg_sd->deg, aL, aR, bL, bR, val1, t1, t2) - log2_q;
                            int th0 = (int)llround(ml0 - fudge0);
                            int th1 = (int)llround(ml1 - f_alg);
                            if (th0 < 1) th0 = 1;
                            if (th0 > 120) th0 = 120;
                            if (th1 < 1) th1 = 1;
                            if (th1 > 120) th1 = 120;
                            memset(buf0 + seg, (uint8_t)(128 - th0), (size_t)sl);
                            memset(buf1 + seg, (uint8_t)(128 - th1), (size_t)sl);
                        }

                        for (int pass_s = 0; pass_s < 2; ++pass_s) {
                            const GNFSSide *sd = (pass_s == 0) ? &side0 : alg_sd;
                            uint8_t *bf = (pass_s == 0) ? buf0 : buf1;
                            int32_t *rhop = (pass_s == 0) ? rho0 : rho1;
                            int32_t *offp = (pass_s == 0) ? off0 : off1;
                            for (int k = 0; k < sd->n_sieve; ++k) {
                                int32_t rh = rhop[k];
                                int32_t p = (int32_t)sd->sieve_fb[k].p;
                                uint8_t lp = sd->sieve_fb[k].logp;
                                if (rh < 0) {
                                    if (rh == -2 || (rh == -3 && (j % p) == 0)) {
                                        for (int pos = 0; pos < rlen; ++pos) bf[pos] += lp;
                                    }
                                    continue;
                                }
                                int pos = offp[k];
                                while (pos < rlen) {
                                    bf[pos] += lp;
                                    pos += p;
                                }
                                int nxt = offp[k] + rh;
                                if (nxt >= p) nxt -= p;
                                offp[k] = nxt;
                            }
                        }

                        for (int jj = 0; jj < rlen; ++jj) {
                            if ((jj & 7) == 0 && jj + 8 <= rlen) {
                                uint64_t w0, w1;
                                memcpy(&w0, buf0 + jj, 8);
                                memcpy(&w1, buf1 + jj, 8);
                                if (((w0 & w1) & 0x8080808080808080ULL) == 0ULL) {
                                    jj += 7;
                                    continue;
                                }
                            }
                            if (buf0[jj] < 128U || buf1[jj] < 128U) continue;
                            int64_t i_val = (int64_t)jj - (int64_t)I_q;
                            if (gnfs_gcd64((uint64_t)(i_val > 0 ? i_val : -i_val), (uint64_t)j) != 1ULL) continue;
                            int64_t a = u0 * i_val + u1 * (int64_t)j;
                            int64_t b = v0 * i_val + v1 * (int64_t)j;
                            if (b < 0) { a = -a; b = -b; }
                            if (b == 0 || a == 0) continue;
                            if (gnfs_gcd64((uint64_t)(a > 0 ? a : -a), (uint64_t)b) != 1ULL) continue;

                            int32_t n_c_tot = 0;
                            if (has_field2) {
                                td_cols[n_c_tot++] = (my_sq.field_id == 1U) ? 0 : 1;
                            } else {
                                td_cols[n_c_tot++] = 0; /* single parity row 0 */
                            }
                            LPEntry lps[8];
                            int n_lp0 = 0, n_lp1 = 0;
                            uint8_t full0 = 1, full1 = 1;
                            if (trial_divide_side(&side0, 0, a, b, 0ULL, 0ULL, val0, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps, &n_lp0, &full0) == 1 &&
                                trial_divide_side(alg_sd, (int)my_sq.field_id, a, b, my_sq.q, my_sq.r_q, val1, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps + n_lp0, &n_lp1, &full1) == 1) {
                                if (n_loc >= cap_loc) {
                                    cap_loc *= 2;
                                    loc = (LocalRel *)realloc(loc, (size_t)cap_loc * sizeof(LocalRel));
                                }
                                LocalRel *lr = &loc[n_loc++];
                                lr->a = a; lr->b = b; lr->field_id = my_sq.field_id;
                                lr->n_cols = n_c_tot;
                                lr->cols = (int32_t *)malloc((size_t)n_c_tot * sizeof(int32_t));
                                memcpy(lr->cols, td_cols, (size_t)n_c_tot * sizeof(int32_t));
                                lr->n_lp = n_lp0 + n_lp1;
                                for (int u = 0; u < lr->n_lp; ++u) lr->lps[u] = lps[u];
                                lr->is_full = (uint8_t)(full0 && full1);
                            }
                        }
                    }
                }

                /* Flush local batch into shared rels + dedup + LP index */
                if (n_loc >= 32 || (n_loc > 0 && stop_flag)) {
                    #pragma omp critical(gnfs_rel_commit)
                    {
                        for (int li = 0; li < n_loc; ++li) {
                            LocalRel *lr = &loc[li];
                            int ins = 0;
                            uint64_t hk = ab_key(lr->a, lr->b, lr->field_id);
                            ghashmap_get_or_add(&seen_ab, hk, 1, &ins);
                            if (ins != 1) {
                                free(lr->cols);
                                continue;
                            }
                            /* Append LP row IDs */
                            int32_t tot_c = lr->n_cols + lr->n_lp;
                            int32_t *final_cols = (int32_t *)realloc(lr->cols, (size_t)tot_c * sizeof(int32_t));
                            if (!final_cols) { alloc_fail = 1; free(lr->cols); continue; }
                            for (int u = 0; u < lr->n_lp; ++u) {
                                uint64_t lk = (((uint64_t)lr->lps[u].side_idx) << 60) ^ gnfs_mix64(lr->lps[u].p) ^ (lr->lps[u].r * 0x9e3779b97f4a7c15ULL);
                                int lins = 0;
                                int32_t lpid = ghashmap_get_or_add(&lp_map, lk, next_lp_id, &lins);
                                if (lins == 1) ++next_lp_id;
                                final_cols[lr->n_cols + u] = n_fixed_rows + lpid;
                            }
                            if (n_rels >= cap_rels) {
                                cap_rels *= 2;
                                GNFSRel *nr = (GNFSRel *)realloc(rels, (size_t)cap_rels * sizeof(GNFSRel));
                                if (!nr) { alloc_fail = 1; free(final_cols); continue; }
                                rels = nr;
                            }
                            rels[n_rels].a = lr->a;
                            rels[n_rels].b = lr->b;
                            rels[n_rels].field_id = lr->field_id;
                            rels[n_rels].n_cols = tot_c;
                            rels[n_rels].cols = final_cols;
                            ++n_rels;
                            if (lr->is_full) cnt_full++;
                            else if (lr->n_lp == 1) cnt_1lp++;
                            else cnt_2lp++;
                        }
                        if (n_rels >= next_check_rels) {
                            cur_excess = compute_lp_peel_excess(rels, n_rels, n_fixed_rows, next_lp_id);
                            if (cur_excess >= target_excess) stop_flag = 1;
                            else next_check_rels = n_rels + ((target_excess - cur_excess) > 256 ? 256 : 96);
                        }
                    }
                    n_loc = 0;
                }
            }

            if (n_loc > 0) {
                #pragma omp critical(gnfs_rel_commit)
                {
                    for (int li = 0; li < n_loc; ++li) {
                        LocalRel *lr = &loc[li];
                        int ins = 0;
                        uint64_t hk = ab_key(lr->a, lr->b, lr->field_id);
                        ghashmap_get_or_add(&seen_ab, hk, 1, &ins);
                        if (ins != 1) { free(lr->cols); continue; }
                        int32_t tot_c = lr->n_cols + lr->n_lp;
                        int32_t *final_cols = (int32_t *)realloc(lr->cols, (size_t)tot_c * sizeof(int32_t));
                        if (!final_cols) { free(lr->cols); continue; }
                        for (int u = 0; u < lr->n_lp; ++u) {
                            uint64_t lk = (((uint64_t)lr->lps[u].side_idx) << 60) ^ gnfs_mix64(lr->lps[u].p) ^ (lr->lps[u].r * 0x9e3779b97f4a7c15ULL);
                            int lins = 0;
                            int32_t lpid = ghashmap_get_or_add(&lp_map, lk, next_lp_id, &lins);
                            if (lins == 1) ++next_lp_id;
                            final_cols[lr->n_cols + u] = n_fixed_rows + lpid;
                        }
                        if (n_rels >= cap_rels) {
                            cap_rels *= 2;
                            GNFSRel *nr = (GNFSRel *)realloc(rels, (size_t)cap_rels * sizeof(GNFSRel));
                            if (!nr) { free(final_cols); continue; }
                            rels = nr;
                        }
                        rels[n_rels].a = lr->a; rels[n_rels].b = lr->b;
                        rels[n_rels].field_id = lr->field_id;
                        rels[n_rels].n_cols = tot_c; rels[n_rels].cols = final_cols;
                        ++n_rels;
                        if (lr->is_full) cnt_full++;
                        else if (lr->n_lp == 1) cnt_1lp++;
                        else cnt_2lp++;
                    }
                }
            }

            free(loc);
            free(buf0); free(buf1); free(buf2); free(td_cols);
            free(rho0); free(off0); free(rho1); free(off1); free(rho2); free(off2);
            mpz_clear(val0); mpz_clear(val1); mpz_clear(val2); mpz_clear(t1); mpz_clear(t2);
        }

        cur_excess = compute_lp_peel_excess(rels, n_rels, n_fixed_rows, next_lp_id);
        if (cur_excess < 4) {
            target_excess += 16;
            if ((use_special_q && sq_cursor >= n_sq) || (!use_special_q && line_b_cursor > B_lim)) break;
            continue;
        }

        /* Build CSC matrix (rows = n_fixed_rows + next_lp_id, cols = n_rels) & run SGE + Block Lanczos */
        int tot_rows = n_fixed_rows + next_lp_id;
        int32_t *col_ptr = (int32_t *)malloc((size_t)(n_rels + 1) * sizeof(int32_t));
        size_t nnz = 0;
        for (int r = 0; r < n_rels; ++r) {
            col_ptr[r] = (int32_t)nnz;
            nnz += (size_t)rels[r].n_cols;
        }
        col_ptr[n_rels] = (int32_t)nnz;
        int32_t *col_rows = (int32_t *)malloc((nnz > 0 ? nnz : 1ULL) * sizeof(int32_t));
        uint64_t *deps_out = (uint64_t *)calloc((size_t)n_rels, sizeof(uint64_t));
        if (!col_ptr || !col_rows || !deps_out) {
            free(col_ptr); free(col_rows); free(deps_out);
            alloc_fail = 1;
            break;
        }
        size_t wpos = 0;
        for (int r = 0; r < n_rels; ++r) {
            memcpy(col_rows + wpos, rels[r].cols, (size_t)rels[r].n_cols * sizeof(int32_t));
            wpos += (size_t)rels[r].n_cols;
        }

        GF2Stats gst;
        double tla0 = omp_get_wtime();
        int nv = gf2_lanczos_solve(tot_rows, n_rels, col_ptr, col_rows, thr, deps_out, &gst);
        total_linalg_ms += (omp_get_wtime() - tla0) * 1000.0;
        last_m_act = gst.m_act;
        last_n_act = gst.n_act;
        free(col_ptr);
        free(col_rows);

        if (nv > 0) {
            int *chosen = (int *)malloc((size_t)n_rels * sizeof(int));
            double tsq0 = omp_get_wtime();
            for (int vi = 0; vi < nv && vi < 24 && omp_get_wtime() < deadline; ++vi) {
                uint64_t vm = 1ULL << vi;
                int nc = 0;
                for (int r = 0; r < n_rels; ++r) {
                    if (deps_out[r] & vm) chosen[nc++] = r;
                }
                int f_rc = extract_gnfs_factor_from_rel_subset(
                    N, m_root, &side0, &side1, has_field2 ? &side2 : NULL, rels, chosen, nc, factor_out
                );
                if (f_rc == 1) {
                    solved = 1;
                    break;
                }
            }
            total_sqrt_ms += (omp_get_wtime() - tsq0) * 1000.0;
            free(chosen);
        }
        free(deps_out);

        if (!solved) {
            target_excess = cur_excess + 28;
            next_check_rels = n_rels + 64;
        }
    }

    double t_end = omp_get_wtime();
    if (stats_out) {
        stats_out[0] = (double)side0.n_fb_cols;
        stats_out[1] = (double)(side1.n_fb_cols + (has_field2 ? side2.n_fb_cols : 0));
        stats_out[2] = (double)n_rels;
        stats_out[3] = (double)cnt_full;
        stats_out[4] = (double)cnt_1lp;
        stats_out[5] = (double)cnt_2lp;
        stats_out[6] = (t_setup_end - t0) * 1000.0;
        stats_out[7] = (t_end - t_setup_end) * 1000.0 - total_linalg_ms - total_sqrt_ms;
        stats_out[8] = total_linalg_ms;
        stats_out[9] = total_sqrt_ms;
        stats_out[10] = (double)last_m_act;
        stats_out[11] = (double)last_n_act;
    }

    for (int r = 0; r < n_rels; ++r) free(rels[r].cols);
    free(rels);
    ghashmap_free(&seen_ab);
    ghashmap_free(&lp_map);
    free(sq_list);
    side_clear(&side0);
    side_clear(&side1);
    if (has_field2) side_clear(&side2);
    return solved ? 1 : (alloc_fail ? -4 : 0);
}

int gnfs_factor_c(
    const char *n_hex,
    int deg0, const char **f0_hex,
    int deg1, const char **f1_hex,
    const char *m_hex,
    int B0, int B1,
    int use_special_q,
    int use_2lp,
    int A_lim,
    int B_lim,
    int n_threads,
    double timeout_s,
    char *factor_hex_out,
    size_t out_cap,
    double *stats_out
) {
    mpz_t N, m_root, f0[4], f1[4], factor_out;
    mpz_init(N); mpz_init(m_root); mpz_init(factor_out);
    for (int i = 0; i < 4; ++i) { mpz_init(f0[i]); mpz_init(f1[i]); }

    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_set_str(m_root, m_hex, 16) != 0) {
        goto err_parse;
    }
    for (int i = 0; i <= deg0 && i < 4; ++i) {
        if (mpz_set_str(f0[i], f0_hex[i], 16) != 0) goto err_parse;
    }
    for (int i = 0; i <= deg1 && i < 4; ++i) {
        if (mpz_set_str(f1[i], f1_hex[i], 16) != 0) goto err_parse;
    }

    int rc = run_gnfs_core(
        N, m_root, deg0, f0, deg1, f1, 0, 0, NULL,
        B0, B1, use_special_q, use_2lp, A_lim, B_lim, n_threads, timeout_s,
        factor_out, stats_out
    );
    if (rc == 1 && factor_hex_out && out_cap > 4) {
        void (*gmp_free_fn)(void *, size_t);
        mp_get_memory_functions(NULL, NULL, &gmp_free_fn);
        char *hs = mpz_get_str(NULL, 16, factor_out);
        snprintf(factor_hex_out, out_cap, "%s", hs);
        gmp_free_fn(hs, strlen(hs) + 1);
    }
    mpz_clear(N); mpz_clear(m_root); mpz_clear(factor_out);
    for (int i = 0; i < 4; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); }
    return rc;

err_parse:
    mpz_clear(N); mpz_clear(m_root); mpz_clear(factor_out);
    for (int i = 0; i < 4; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); }
    return -2;
}

int mnfs_factor_c(
    const char *n_hex,
    const char *m_hex,
    int deg1, const char **f1_hex,
    int deg2, const char **f2_hex,
    int B_rat, int B_alg,
    int use_special_q,
    int use_2lp,
    int A_lim,
    int B_lim,
    int n_threads,
    double timeout_s,
    char *factor_hex_out,
    size_t out_cap,
    double *stats_out
) {
    mpz_t N, m_root, f0[4], f1[4], f2[4], factor_out;
    mpz_init(N); mpz_init(m_root); mpz_init(factor_out);
    for (int i = 0; i < 4; ++i) { mpz_init(f0[i]); mpz_init(f1[i]); mpz_init(f2[i]); }

    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_set_str(m_root, m_hex, 16) != 0) goto err_parse;
    /* Side 0: g(x) = x - m */
    mpz_neg(f0[0], m_root);
    mpz_set_ui(f0[1], 1UL);
    for (int i = 0; i <= deg1 && i < 4; ++i) {
        if (mpz_set_str(f1[i], f1_hex[i], 16) != 0) goto err_parse;
    }
    for (int i = 0; i <= deg2 && i < 4; ++i) {
        if (mpz_set_str(f2[i], f2_hex[i], 16) != 0) goto err_parse;
    }

    int rc = run_gnfs_core(
        N, m_root, 1, f0, deg1, f1, 1, deg2, f2,
        B_rat, B_alg, use_special_q, use_2lp, A_lim, B_lim, n_threads, timeout_s,
        factor_out, stats_out
    );
    if (rc == 1 && factor_hex_out && out_cap > 4) {
        void (*gmp_free_fn)(void *, size_t);
        mp_get_memory_functions(NULL, NULL, &gmp_free_fn);
        char *hs = mpz_get_str(NULL, 16, factor_out);
        snprintf(factor_hex_out, out_cap, "%s", hs);
        gmp_free_fn(hs, strlen(hs) + 1);
    }
    mpz_clear(N); mpz_clear(m_root); mpz_clear(factor_out);
    for (int i = 0; i < 4; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); mpz_clear(f2[i]); }
    return rc;

err_parse:
    mpz_clear(N); mpz_clear(m_root); mpz_clear(factor_out);
    for (int i = 0; i < 4; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); mpz_clear(f2[i]); }
    return -2;
}
