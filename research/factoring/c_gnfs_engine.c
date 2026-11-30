#define _GNU_SOURCE
#include <gmp.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include "c_gf2_lanczos.h"
#include "c_gnfs_cuda.h"
#include "c_gnfs_cuda_la.h"

/* ========================================================================= */
/* 64-bit / 128-bit Modular Arithmetic, Primality, Roots Mod p               */
/* ========================================================================= */

static inline uint32_t gnfs_invmod_u32(uint32_t a, uint32_t p) {
    uint32_t am = a % p;
    if (am == 0U) return 0U;
    int32_t t = 0, newt = 1;
    int32_t r = (int32_t)p, newr = (int32_t)am;
    while (newr != 0) {
        int32_t q = r / newr;
        int32_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int32_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r > 1) return 0U;
    if (t < 0) t += (int32_t)p;
    return (uint32_t)t;
}

static inline uint32_t barrett_mod_s64(int64_t val, uint32_t p, uint64_t mu) {
    uint64_t u = (val >= 0) ? (uint64_t)val : (uint64_t)(-val);
    uint64_t q = (uint64_t)(((__uint128_t)u * (__uint128_t)mu) >> 64);
    uint64_t r = u - q * (uint64_t)p;
    if (r >= (uint64_t)p) r -= (uint64_t)p;
    if (val < 0 && r != 0ULL) r = (uint64_t)p - r;
    return (uint32_t)r;
}

static inline uint32_t barrett_mod_u64(uint64_t u, uint32_t p, uint64_t mu) {
    uint64_t q = (uint64_t)(((__uint128_t)u * (__uint128_t)mu) >> 64);
    uint64_t r = u - q * (uint64_t)p;
    if (r >= (uint64_t)p) r -= (uint64_t)p;
    return (uint32_t)r;
}

#ifdef __AVX2__
/* 8-wide Bernstein-Yang safegcd directly computing rh = (negB * inv(Ap)) mod p for odd p < 2^23 */
static inline void avx2_safegcd_rh8(
    const uint32_t *p_arr,
    const uint32_t *Ap_arr,
    const uint32_t *negB_arr,
    uint32_t *rh_out
) {
    __m256i vp = _mm256_loadu_si256((const __m256i *)p_arr);
    __m256i vf = vp;
    __m256i vg = _mm256_loadu_si256((const __m256i *)Ap_arr);
    __m256i vzero = _mm256_setzero_si256();
    __m256i vone = _mm256_set1_epi32(1);
    __m256i vpm1 = _mm256_sub_epi32(vp, vone);
    __m256i vdelta = vone;
    __m256i vu = vzero;
    __m256i vv = _mm256_loadu_si256((const __m256i *)negB_arr);

    for (int step = 0; step < 72; ++step) {
        if ((step & 7) == 0 && step >= 24) {
            if (_mm256_testz_si256(vg, vg)) break;
        }
        __m256i g_odd = _mm256_sub_epi32(vzero, _mm256_and_si256(vg, vone));
        __m256i d_pos = _mm256_cmpgt_epi32(vdelta, vzero);
        __m256i swap  = _mm256_and_si256(d_pos, g_odd);

        vdelta = _mm256_sub_epi32(_mm256_add_epi32(_mm256_xor_si256(vdelta, swap), vone), swap);

        __m256i f_add = _mm256_and_si256(g_odd, vf);
        __m256i f_sgn = _mm256_sub_epi32(_mm256_xor_si256(f_add, swap), swap);
        __m256i new_g = _mm256_srai_epi32(_mm256_add_epi32(vg, f_sgn), 1);
        __m256i new_f = _mm256_blendv_epi8(vf, vg, swap);

        __m256i u_add  = _mm256_and_si256(g_odd, vu);
        __m256i p_m_u  = _mm256_sub_epi32(vp, vu);
        __m256i u_term = _mm256_blendv_epi8(u_add, p_m_u, swap);
        __m256i d      = _mm256_add_epi32(vv, u_term);
        __m256i ge_p   = _mm256_cmpgt_epi32(d, vpm1);
        d              = _mm256_sub_epi32(d, _mm256_and_si256(ge_p, vp));
        __m256i d_odd  = _mm256_sub_epi32(vzero, _mm256_and_si256(d, vone));
        __m256i new_v  = _mm256_srli_epi32(_mm256_add_epi32(d, _mm256_and_si256(d_odd, vp)), 1);
        __m256i new_u  = _mm256_blendv_epi8(vu, vv, swap);

        vf = new_f;
        vg = new_g;
        vu = new_u;
        vv = new_v;
    }
    __m256i f_neg = _mm256_cmpgt_epi32(vzero, vf);
    __m256i u_nz  = _mm256_cmpgt_epi32(vu, vzero);
    __m256i flip  = _mm256_and_si256(f_neg, u_nz);
    __m256i res   = _mm256_blendv_epi8(vu, _mm256_sub_epi32(vp, vu), flip);
    _mm256_storeu_si256((__m256i *)rh_out, res);
}
#else
static inline void avx2_safegcd_rh8(
    const uint32_t *p_arr,
    const uint32_t *Ap_arr,
    const uint32_t *negB_arr,
    uint32_t *rh_out
) {
    for (int u = 0; u < 8; ++u) {
        uint32_t p32 = p_arr[u];
        uint32_t invA = gnfs_invmod_u32(Ap_arr[u], p32);
        rh_out[u] = (uint32_t)(((uint64_t)negB_arr[u] * (uint64_t)invA) % (uint64_t)p32);
    }
}
#endif

static inline uint64_t gnfs_mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    if (m < (1ULL << 32) && a < m && b < m) {
        return (a * b) % m;
    }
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
    if (a == 0ULL) return b;
    if (b == 0ULL) return a;
    int s = __builtin_ctzll(a | b);
    a >>= __builtin_ctzll(a);
    do {
        b >>= __builtin_ctzll(b);
        if (a > b) { uint64_t t = a; a = b; b = t; }
        b -= a;
    } while (b != 0ULL);
    return a << s;
}

static uint64_t gnfs_invmod_p(uint64_t a, uint64_t p) {
    if (p < 0x80000000ULL) {
        return (uint64_t)gnfs_invmod_u32((uint32_t)(a % p), (uint32_t)p);
    }
    a %= p;
    if (a == 0ULL) return 0ULL;
    return gnfs_powmod64(a, p - 2ULL, p);
}

static int gnfs_legendre64(uint64_t a, uint64_t p) {
    if (p <= 2ULL) return (a % p == 0ULL) ? 0 : 1;
    a %= p;
    if (a == 0ULL) return 0;
    int t = 1;
    while (a != 0ULL) {
        int z = __builtin_ctzll(a);
        a >>= z;
        if ((z & 1) && (((p & 7ULL) == 3ULL) || ((p & 7ULL) == 5ULL))) t = -t;
        if ((a & p & 3ULL) == 3ULL) t = -t;
        uint64_t tmp = a;
        a = p % a;
        p = tmp;
    }
    return (p == 1ULL) ? t : 0;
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

/* Fast 64-bit CIOS Montgomery arithmetic for odd n < 2^62 */
static inline uint64_t mont_ninv64(uint64_t n) {
    uint64_t inv = n;
    for (int i = 0; i < 5; ++i) inv *= 2ULL - n * inv;
    return ~inv + 1ULL; /* -n^(-1) mod 2^64 */
}

static inline uint64_t mont_mul64(uint64_t a, uint64_t b, uint64_t n, uint64_t ninv) {
    __uint128_t t = (__uint128_t)a * (__uint128_t)b;
    uint64_t m = (uint64_t)t * ninv;
    __uint128_t u = t + (__uint128_t)m * (__uint128_t)n;
    uint64_t hi = (uint64_t)(u >> 64);
    return (hi >= n) ? (hi - n) : hi;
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
    if (n < (1ULL << 62)) {
        static const uint64_t b32[3] = {2ULL, 7ULL, 61ULL};
        static const uint64_t b64[7] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
        const uint64_t *bases = (n < 4759123141ULL) ? b32 : b64;
        int nb = (n < 4759123141ULL) ? 3 : 7;
        uint64_t ninv = mont_ninv64(n);
        uint64_t R1 = (uint64_t)((((__uint128_t)1ULL) << 64) % (__uint128_t)n);
        uint64_t nR = n - R1;
        uint64_t R2 = (uint64_t)(((__uint128_t)R1 * (__uint128_t)R1) % (__uint128_t)n);
        for (int i = 0; i < nb; ++i) {
            uint64_t ar = bases[i] % n;
            if (ar == 0ULL) continue;
            uint64_t cur = mont_mul64(ar, R2, n, ninv);
            uint64_t x = R1;
            uint64_t e = d;
            while (e > 0ULL) {
                if (e & 1ULL) x = mont_mul64(x, cur, n, ninv);
                e >>= 1ULL;
                if (e > 0ULL) cur = mont_mul64(cur, cur, n, ninv);
            }
            if (x == R1 || x == nR) continue;
            int wit = 1;
            for (int r = 1; r < s; ++r) {
                x = mont_mul64(x, x, n, ninv);
                if (x == nR) { wit = 0; break; }
            }
            if (wit) return 0;
        }
        return 1;
    }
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

int gnfs_test_mr64_c(uint64_t n) {
    return gnfs_mr64(n);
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

static uint64_t gnfs_brent64_mont(uint64_t n, int max_steps) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    if (n >= (1ULL << 62)) return gnfs_brent64(n, max_steps);
    uint64_t ninv = mont_ninv64(n);
    uint64_t R1 = (uint64_t)((((__uint128_t)1ULL) << 64) % (__uint128_t)n);
    uint64_t R2 = (uint64_t)(((__uint128_t)R1 * (__uint128_t)R1) % (__uint128_t)n);
    static const uint64_t cvals[4] = {1ULL, 3ULL, 5ULL, 7ULL};
    for (int ci = 0; ci < 4; ++ci) {
        uint64_t cm = mont_mul64(cvals[ci] % n, R2, n, ninv);
        uint64_t y = mont_mul64((cvals[ci] + 1ULL) % n, R2, n, ninv);
        uint64_t r = 1ULL, q = R1, g = 1ULL, x = y, ys = y;
        int steps = 0;
        while (g == 1ULL && steps < max_steps) {
            x = y;
            for (uint64_t k = 0; k < r; ++k) {
                y = mont_mul64(y, y, n, ninv) + cm;
                if (y >= n) y -= n;
            }
            uint64_t k = 0;
            while (k < r && g == 1ULL && steps < max_steps) {
                ys = y;
                uint64_t lim = r - k;
                if (lim > 64ULL) lim = 64ULL;
                if (lim > (uint64_t)(max_steps - steps)) lim = (uint64_t)(max_steps - steps);
                for (uint64_t j = 0; j < lim; ++j) {
                    y = mont_mul64(y, y, n, ninv) + cm;
                    if (y >= n) y -= n;
                    uint64_t diff = (x >= y) ? (x - y) : (y - x);
                    q = mont_mul64(q, diff, n, ninv);
                }
                steps += (int)lim;
                g = gnfs_gcd64(q, n);
                k += lim;
            }
            r <<= 1ULL;
        }
        if (g == n) {
            for (int guard = 0; guard < max_steps + 128; ++guard) {
                ys = mont_mul64(ys, ys, n, ninv) + cm;
                if (ys >= n) ys -= n;
                uint64_t diff = (x >= ys) ? (x - ys) : (ys - x);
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
/* Small Polynomial Algebra over F_p (degree <= 5 for Cantor-Zassenhaus)     */
/* ========================================================================= */

#define MAX_DEG 5
#define MAX_COEFFS 6

typedef struct {
    int deg;
    uint64_t c[12];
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

/* Return distinct affine roots in [0, p) of deg <= 5 polynomial mod prime p. */
static int poly_roots_mod_p_u64(const mpz_t *f_coeffs, int deg, uint64_t p, uint64_t *roots_out) {
    uint64_t c[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i <= deg && i < 6; ++i) {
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

    PolyFp stack[8];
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

/* Exact Rabin irreducibility test for monic f_hat (deg in [2..5]) over F_p. */
static int polyfp_is_irreducible(const mpz_t *f_hat, int d, uint64_t p) {
    if (d <= 1) return (d == 1);
    PolyFp f, xpoly, g, xcur, h, gres;
    memset(&f, 0, sizeof(f));
    f.deg = d;
    for (int i = 0; i <= d; ++i) f.c[i] = (uint64_t)mpz_fdiv_ui(f_hat[i], p);
    if (f.c[d] == 0ULL) return 0;
    if (f.c[d] != 1ULL) {
        uint64_t inv = gnfs_invmod_p(f.c[d], p);
        for (int i = 0; i <= d; ++i) f.c[i] = gnfs_mulmod64(f.c[i], inv, p);
    }
    memset(&xpoly, 0, sizeof(xpoly));
    xpoly.deg = 1;
    xpoly.c[1] = 1ULL;
    xcur = xpoly;
    for (int k = 1; k <= (d >> 1); ++k) {
        polyfp_pow_mod(&xcur, p, &f, p, &h);
        xcur = h;
        g = xcur;
        if (g.deg < 1) { g.c[1] = 0ULL; g.deg = 1; }
        g.c[1] = (g.c[1] >= 1ULL) ? (g.c[1] - 1ULL) : (p - 1ULL);
        polyfp_trim(&g, p);
        if (g.deg < 0) return 0;
        polyfp_gcd(f, g, p, &gres);
        if (gres.deg >= 1) return 0;
    }
    return 1;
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
    double sc[6] = {0, 0, 0, 0, 0, 0};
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

    if (deg == 3) {
        /* depress x = t - b/(3a) -> t^3 + p t + q = 0 */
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

    /* deg in {4, 5}: Durand-Kerner complex root finder + real Newton polish */
    double lc = sc[deg];
    if (fabs(lc) < 1e-300) return 0;
    double mc[6] = {0};
    double max_c = 1.0;
    for (int i = 0; i <= deg; ++i) {
        mc[i] = sc[i] / lc;
        if (i < deg && fabs(mc[i]) > max_c) max_c = fabs(mc[i]);
    }
    double R_est = 1.0 + max_c;
    if (R_est > 1e6) {
        R_est = 2.0;
        for (int j = 1; j <= deg; ++j) {
            double v = pow(fmax(1e-30, fabs(mc[deg - j])), 1.0 / (double)j) * 2.0;
            if (v > R_est) R_est = v;
        }
    }
    double zr[5], zi[5];
    for (int k = 0; k < deg; ++k) {
        double ang = 0.27 + 2.0 * M_PI * (double)k / (double)deg;
        zr[k] = R_est * cos(ang);
        zi[k] = R_est * sin(ang);
    }
    for (int it = 0; it < 110; ++it) {
        for (int k = 0; k < deg; ++k) {
            /* Evaluate monic polynomial f(z_k) */
            double pr = 1.0, pi = 0.0;
            for (int j = deg - 1; j >= 0; --j) {
                double npr = pr * zr[k] - pi * zi[k] + mc[j];
                double npi = pr * zi[k] + pi * zr[k];
                pr = npr; pi = npi;
            }
            /* Product over j != k of (z_k - z_j) */
            double dr = 1.0, di = 0.0;
            for (int j = 0; j < deg; ++j) {
                if (j == k) continue;
                double xr = zr[k] - zr[j];
                double xi = zi[k] - zi[j];
                double ndr = dr * xr - di * xi;
                double ndi = dr * xi + di * xr;
                dr = ndr; di = ndi;
            }
            double denom = dr * dr + di * di;
            if (denom > 1e-300) {
                zr[k] -= (pr * dr + pi * di) / denom;
                zi[k] -= (pi * dr - pr * di) / denom;
            }
        }
    }
    int n_real = 0;
    for (int k = 0; k < deg; ++k) {
        if (fabs(zi[k]) < 1e-5 * fmax(1.0, fabs(zr[k]))) {
            double x = zr[k];
            for (int np = 0; np < 8; ++np) {
                double fv = mc[deg], dfv = 0.0;
                for (int j = deg - 1; j >= 0; --j) {
                    dfv = dfv * x + fv;
                    fv = fv * x + mc[j];
                }
                if (fabs(dfv) < 1e-300) break;
                x -= fv / dfv;
            }
            int dup = 0;
            for (int j = 0; j < n_real; ++j) {
                if (fabs(roots_out[j] - x) < 1e-7 * fmax(1.0, fabs(x))) { dup = 1; break; }
            }
            if (!dup) roots_out[n_real++] = x;
        }
    }
    for (int i = 1; i < n_real; ++i) {
        double kv = roots_out[i];
        int j = i - 1;
        while (j >= 0 && roots_out[j] > kv) { roots_out[j + 1] = roots_out[j]; --j; }
        roots_out[j + 1] = kv;
    }
    return n_real;
}

/* ========================================================================= */
/* Fast Hensel p-adic & Montgomery Algebraic Square Root (deg in [2..5])     */
/* ========================================================================= */

typedef struct {
    int deg;
    mpz_t c[6]; /* coefficients c[0]..c[deg-1] */
} ZPolyMod;

static void zpolymod_init(ZPolyMod *p, int deg) {
    p->deg = deg;
    for (int i = 0; i < 6; ++i) mpz_init(p->c[i]);
}

static void zpolymod_clear(ZPolyMod *p) {
    for (int i = 0; i < 6; ++i) mpz_clear(p->c[i]);
}

static size_t zpolymod_max_bits(const ZPolyMod *a, const ZPolyMod *b, int d) {
    size_t mx = 0;
    for (int i = 0; i < d; ++i) {
        size_t ba = mpz_sizeinbase(a->c[i], 2);
        size_t bb = mpz_sizeinbase(b->c[i], 2);
        if (ba > mx) mx = ba;
        if (bb > mx) mx = bb;
    }
    return mx;
}

static inline int gnfs_abort_read(volatile int *abort_flag) {
    if (!abort_flag) return 0;
    int v = 0;
    #pragma omp atomic read
    v = *abort_flag;
    return v;
}

static void zpolymod_accum_kronecker(
    const ZPolyMod *a,
    const ZPolyMod *b,
    int d,
    mpz_t *acc
) {
    size_t ma = 0, mb = 0;
    for (int i = 0; i < d; ++i) {
        if (mpz_sgn(a->c[i]) != 0) {
            size_t ba = mpz_sizeinbase(a->c[i], 2);
            if (ba > ma) ma = ba;
        }
        if (mpz_sgn(b->c[i]) != 0) {
            size_t bb = mpz_sizeinbase(b->c[i], 2);
            if (bb > mb) mb = bb;
        }
    }
    if (ma == 0 || mb == 0) return;

    size_t K = ma + mb + 8;
    mpz_t PA, PB, PC, twoK, ck;
    mpz_init_set_ui(PA, 0UL);
    mpz_init_set_ui(PB, 0UL);
    mpz_init(PC);
    mpz_init_set_ui(twoK, 1UL);
    mpz_mul_2exp(twoK, twoK, (mp_bitcnt_t)K);
    mpz_init(ck);

    for (int i = d - 1; i >= 0; --i) {
        if (i < d - 1) mpz_mul_2exp(PA, PA, (mp_bitcnt_t)K);
        if (mpz_sgn(a->c[i]) != 0) mpz_add(PA, PA, a->c[i]);
    }
    for (int j = d - 1; j >= 0; --j) {
        if (j < d - 1) mpz_mul_2exp(PB, PB, (mp_bitcnt_t)K);
        if (mpz_sgn(b->c[j]) != 0) mpz_add(PB, PB, b->c[j]);
    }
    mpz_mul(PC, PA, PB);

    int out_terms = 2 * d - 1;
    for (int k = 0; k < out_terms; ++k) {
        mpz_fdiv_r_2exp(ck, PC, (mp_bitcnt_t)K);
        mpz_fdiv_q_2exp(PC, PC, (mp_bitcnt_t)K);
        if (mpz_tstbit(ck, (mp_bitcnt_t)(K - 1))) {
            mpz_sub(ck, ck, twoK);
            mpz_add_ui(PC, PC, 1UL);
        }
        if (mpz_sgn(ck) != 0) mpz_add(acc[k], acc[k], ck);
    }

    mpz_clear(PA); mpz_clear(PB); mpz_clear(PC);
    mpz_clear(twoK); mpz_clear(ck);
}

static void zpolymod_accum_products(
    const ZPolyMod *a,
    const ZPolyMod *b,
    int d,
    int do_par,
    int in_task_pool,
    int n_thr,
    mpz_t *acc
) {
    int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
    if (eff_thr < 1) eff_thr = 1;
    if (do_par) {
        int nd2 = d * d;
        mpz_t prods[36];
        for (int idx = 0; idx < nd2; ++idx) mpz_init_set_ui(prods[idx], 0UL);
        if (in_task_pool && omp_in_parallel()) {
            for (int idx = 0; idx < nd2; ++idx) {
                int i = idx / d, j = idx % d;
                if (mpz_sgn(a->c[i]) != 0 && mpz_sgn(b->c[j]) != 0) {
                    #pragma omp task firstprivate(idx, i, j, a, b) shared(prods)
                    mpz_mul(prods[idx], a->c[i], b->c[j]);
                }
            }
            #pragma omp taskwait
        } else {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(eff_thr) if(eff_thr > 1)
            for (int idx = 0; idx < nd2; ++idx) {
                int i = idx / d, j = idx % d;
                if (mpz_sgn(a->c[i]) != 0 && mpz_sgn(b->c[j]) != 0) {
                    mpz_mul(prods[idx], a->c[i], b->c[j]);
                }
            }
        }
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                if (mpz_sgn(prods[i * d + j]) != 0) {
                    mpz_add(acc[i + j], acc[i + j], prods[i * d + j]);
                }
            }
        }
        for (int idx = 0; idx < nd2; ++idx) mpz_clear(prods[idx]);
    } else {
        if (d >= 3) {
            size_t ma = 0, mb = 0;
            for (int i = 0; i < d; ++i) {
                if (mpz_sgn(a->c[i]) != 0) {
                    size_t ba = mpz_sizeinbase(a->c[i], 2);
                    if (ba > ma) ma = ba;
                }
                if (mpz_sgn(b->c[i]) != 0) {
                    size_t bb = mpz_sizeinbase(b->c[i], 2);
                    if (bb > mb) mb = bb;
                }
            }
            if (ma >= 2048 && mb >= 2048) {
                zpolymod_accum_kronecker(a, b, d, acc);
                return;
            }
        }
        mpz_t prod;
        mpz_init(prod);
        for (int i = 0; i < d; ++i) {
            if (mpz_sgn(a->c[i]) == 0) continue;
            for (int j = 0; j < d; ++j) {
                if (mpz_sgn(b->c[j]) == 0) continue;
                mpz_mul(prod, a->c[i], b->c[j]);
                mpz_add(acc[i + j], acc[i + j], prod);
            }
        }
        mpz_clear(prod);
    }
}

static void zpolymod_finish_reduce(
    mpz_t *acc,
    int d,
    const mpz_t mod_M,
    size_t exact_bits,
    int do_par,
    int in_task_pool,
    int n_thr,
    ZPolyMod *out
) {
    int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
    if (eff_thr < 1) eff_thr = 1;
    if (do_par) {
        if (in_task_pool && omp_in_parallel()) {
            for (int i = 0; i < d; ++i) {
                #pragma omp task firstprivate(i, acc, mod_M, exact_bits, out)
                {
                    if (exact_bits == 0 || mpz_sizeinbase(acc[i], 2) > exact_bits) {
                        mpz_mod(out->c[i], acc[i], mod_M);
                    } else {
                        mpz_set(out->c[i], acc[i]);
                    }
                }
            }
            #pragma omp taskwait
        } else {
            #pragma omp parallel for schedule(static, 1) num_threads(eff_thr) if(eff_thr > 1)
            for (int i = 0; i < d; ++i) {
                if (exact_bits == 0 || mpz_sizeinbase(acc[i], 2) > exact_bits) {
                    mpz_mod(out->c[i], acc[i], mod_M);
                } else {
                    mpz_set(out->c[i], acc[i]);
                }
            }
        }
    } else {
        for (int i = 0; i < d; ++i) {
            if (exact_bits == 0 || mpz_sizeinbase(acc[i], 2) > exact_bits) {
                mpz_mod(out->c[i], acc[i], mod_M);
            } else {
                mpz_set(out->c[i], acc[i]);
            }
        }
    }
    for (int i = d; i < 6; ++i) mpz_set_ui(out->c[i], 0UL);
    out->deg = d;
}

static void zpolymod_accum_sqr(
    const ZPolyMod *a,
    int d,
    int do_par,
    int in_task_pool,
    int n_thr,
    mpz_t *acc
) {
    int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
    if (eff_thr < 1) eff_thr = 1;
    if (do_par) {
        int np = (d * (d + 1)) / 2;
        int pi[21], pj[21];
        int pc = 0;
        for (int i = 0; i < d; ++i) {
            for (int j = i; j < d; ++j) {
                pi[pc] = i; pj[pc] = j; ++pc;
            }
        }
        mpz_t prods[21];
        for (int idx = 0; idx < np; ++idx) mpz_init_set_ui(prods[idx], 0UL);
        if (in_task_pool && omp_in_parallel()) {
            for (int idx = 0; idx < np; ++idx) {
                int i = pi[idx], j = pj[idx];
                if (mpz_sgn(a->c[i]) != 0 && mpz_sgn(a->c[j]) != 0) {
                    #pragma omp task firstprivate(idx, i, j, a) shared(prods)
                    mpz_mul(prods[idx], a->c[i], a->c[j]);
                }
            }
            #pragma omp taskwait
        } else {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(eff_thr) if(eff_thr > 1)
            for (int idx = 0; idx < np; ++idx) {
                int i = pi[idx], j = pj[idx];
                if (mpz_sgn(a->c[i]) != 0 && mpz_sgn(a->c[j]) != 0) {
                    mpz_mul(prods[idx], a->c[i], a->c[j]);
                }
            }
        }
        for (int idx = 0; idx < np; ++idx) {
            if (mpz_sgn(prods[idx]) != 0) {
                if (pi[idx] != pj[idx]) mpz_mul_2exp(prods[idx], prods[idx], 1);
                mpz_add(acc[pi[idx] + pj[idx]], acc[pi[idx] + pj[idx]], prods[idx]);
            }
        }
        for (int idx = 0; idx < np; ++idx) mpz_clear(prods[idx]);
    } else {
        zpolymod_accum_products(a, a, d, 0, in_task_pool, n_thr, acc);
    }
}

static void zpolymod_mul_mod_ex(
    const ZPolyMod *a,
    const ZPolyMod *b,
    const mpz_t *f_hat, /* monic degree d: f_hat[d] == 1 */
    int d,
    const mpz_t mod_M,
    int n_thr,
    ZPolyMod *out
) {
    mpz_t acc[12];
    mpz_t prod;
    for (int i = 0; i < 2 * d; ++i) mpz_init_set_ui(acc[i], 0UL);
    mpz_init(prod);

    int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
    int do_par = (d >= 3 && eff_thr > 1 && zpolymod_max_bits(a, b, d) >= 16384);
    zpolymod_accum_products(a, b, d, do_par, 0, eff_thr, acc);

    for (int k = 2 * d - 2; k >= d; --k) {
        mpz_mod(acc[k], acc[k], mod_M);
        if (mpz_sgn(acc[k]) == 0) continue;
        int sh = k - d;
        for (int j = 0; j < d; ++j) {
            mpz_mul(prod, acc[k], f_hat[j]);
            mpz_sub(acc[sh + j], acc[sh + j], prod);
        }
    }
    zpolymod_finish_reduce(acc, d, mod_M, 0, do_par, 0, eff_thr, out);

    mpz_clear(prod);
    for (int i = 0; i < 2 * d; ++i) mpz_clear(acc[i]);
}

static void zpolymod_sqr_mod_ex(
    const ZPolyMod *a,
    const mpz_t *f_hat, /* monic degree d: f_hat[d] == 1 */
    int d,
    const mpz_t mod_M,
    int n_thr,
    ZPolyMod *out
) {
    mpz_t acc[12];
    mpz_t prod;
    for (int i = 0; i < 2 * d; ++i) mpz_init_set_ui(acc[i], 0UL);
    mpz_init(prod);

    int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
    int do_par = (d >= 3 && eff_thr > 1 && zpolymod_max_bits(a, a, d) >= 16384);
    zpolymod_accum_sqr(a, d, do_par, 0, eff_thr, acc);

    for (int k = 2 * d - 2; k >= d; --k) {
        mpz_mod(acc[k], acc[k], mod_M);
        if (mpz_sgn(acc[k]) == 0) continue;
        int sh = k - d;
        for (int j = 0; j < d; ++j) {
            mpz_mul(prod, acc[k], f_hat[j]);
            mpz_sub(acc[sh + j], acc[sh + j], prod);
        }
    }
    zpolymod_finish_reduce(acc, d, mod_M, 0, do_par, 0, eff_thr, out);

    mpz_clear(prod);
    for (int i = 0; i < 2 * d; ++i) mpz_clear(acc[i]);
}

static void zpolymod_mul_exact_red(
    const ZPolyMod *a,
    const ZPolyMod *b,
    const mpz_t *f_hat, /* monic degree d: f_hat[d] == 1 */
    int d,
    const mpz_t mod_M,
    size_t mod_bits,
    int n_thr,
    int allow_par_mul,
    ZPolyMod *out
) {
    mpz_t acc[12];
    mpz_t prod;
    for (int i = 0; i < 2 * d; ++i) mpz_init_set_ui(acc[i], 0UL);
    mpz_init(prod);

    int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
    int in_pool = (eff_thr > 1 && omp_in_parallel());
    int do_par = (allow_par_mul && d >= 3 && eff_thr > 1 && zpolymod_max_bits(a, b, d) >= 16384);
    zpolymod_accum_products(a, b, d, do_par, in_pool, eff_thr, acc);

    for (int k = 2 * d - 2; k >= d; --k) {
        if (mpz_sgn(acc[k]) == 0) continue;
        if (mpz_sizeinbase(acc[k], 2) > mod_bits) mpz_mod(acc[k], acc[k], mod_M);
        int sh = k - d;
        for (int j = 0; j < d; ++j) {
            if (mpz_sgn(f_hat[j]) == 0) continue;
            mpz_mul(prod, acc[k], f_hat[j]);
            mpz_sub(acc[sh + j], acc[sh + j], prod);
        }
    }
    zpolymod_finish_reduce(acc, d, mod_M, mod_bits, do_par, in_pool, eff_thr, out);

    mpz_clear(prod);
    for (int i = 0; i < 2 * d; ++i) mpz_clear(acc[i]);
}

/* Balanced signed binary product tree of linear elements (c_d * a_i - b_i * y) mod f_hat, keeping small leaves exact. */
static void zpoly_product_tree_fast_rec(
    const int64_t *a_arr,
    const int64_t *b_arr,
    int l,
    int r,
    const mpz_t c_d,
    const mpz_t *f_hat,
    int d,
    const mpz_t mod_M,
    size_t mod_bits,
    ZPolyMod *out,
    int depth,
    volatile int *abort_flag,
    int n_thr
) {
    if (gnfs_abort_read(abort_flag)) return;
    if (l + 1 == r) {
        mpz_mul_si(out->c[0], c_d, a_arr[l]);
        mpz_set_si(out->c[1], -b_arr[l]);
        for (int i = 2; i < 6; ++i) mpz_set_ui(out->c[i], 0UL);
        out->deg = d;
        return;
    }
    if (r - l <= 16) {
        mpz_mul_si(out->c[0], c_d, a_arr[l]);
        mpz_set_si(out->c[1], -b_arr[l]);
        for (int i = 2; i < 6; ++i) mpz_set_ui(out->c[i], 0UL);
        out->deg = d;

        ZPolyMod elem, tmp;
        zpolymod_init(&elem, d);
        zpolymod_init(&tmp, d);
        for (int idx = l + 1; idx < r; ++idx) {
            if (gnfs_abort_read(abort_flag)) break;
            mpz_mul_si(elem.c[0], c_d, a_arr[idx]);
            mpz_set_si(elem.c[1], -b_arr[idx]);
            zpolymod_mul_exact_red(out, &elem, f_hat, d, mod_M, mod_bits, n_thr, 0, &tmp);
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
    if (depth < 5 && (r - l) >= 512 && n_thr > 1 && omp_in_parallel()) {
        #pragma omp task shared(left_p) firstprivate(a_arr, b_arr, l, mid, c_d, f_hat, d, mod_M, mod_bits, depth, abort_flag, n_thr)
        zpoly_product_tree_fast_rec(a_arr, b_arr, l, mid, c_d, f_hat, d, mod_M, mod_bits, &left_p, depth + 1, abort_flag, n_thr);
        zpoly_product_tree_fast_rec(a_arr, b_arr, mid, r, c_d, f_hat, d, mod_M, mod_bits, &right_p, depth + 1, abort_flag, n_thr);
        #pragma omp taskwait
    } else {
        zpoly_product_tree_fast_rec(a_arr, b_arr, l, mid, c_d, f_hat, d, mod_M, mod_bits, &left_p, depth + 1, abort_flag, n_thr);
        if (!gnfs_abort_read(abort_flag)) {
            zpoly_product_tree_fast_rec(a_arr, b_arr, mid, r, c_d, f_hat, d, mod_M, mod_bits, &right_p, depth + 1, abort_flag, n_thr);
        }
    }
    if (!gnfs_abort_read(abort_flag)) {
        int deep_par_cutoff = (n_thr >= 16) ? 4 : 3;
        int allow_par = (!omp_in_parallel() || n_thr <= 1 || depth < deep_par_cutoff) ? 1 : 0;
        zpolymod_mul_exact_red(&left_p, &right_p, f_hat, d, mod_M, mod_bits, n_thr, allow_par, out);
    }
    zpolymod_clear(&left_p);
    zpolymod_clear(&right_p);
}

static void zpoly_product_tree_ex(
    const int64_t *a_arr,
    const int64_t *b_arr,
    int l,
    int r,
    const mpz_t c_d,
    const mpz_t *f_hat,
    int d,
    const mpz_t mod_M,
    volatile int *abort_flag,
    int n_thr,
    ZPolyMod *out
) {
    if (gnfs_abort_read(abort_flag)) return;
    int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
    if (eff_thr < 1) eff_thr = 1;
    size_t mod_bits = mpz_sizeinbase(mod_M, 2);
    if ((r - l) >= 512 && eff_thr > 1) {
        #pragma omp parallel num_threads(eff_thr)
        {
            #pragma omp single
            zpoly_product_tree_fast_rec(a_arr, b_arr, l, r, c_d, f_hat, d, mod_M, mod_bits, out, 0, abort_flag, eff_thr);
        }
    } else {
        zpoly_product_tree_fast_rec(a_arr, b_arr, l, r, c_d, f_hat, d, mod_M, mod_bits, out, 0, abort_flag, eff_thr);
    }
    if (gnfs_abort_read(abort_flag)) return;
    if (mod_bits >= 16384 && eff_thr > 1) {
        #pragma omp parallel for schedule(static, 1) num_threads(eff_thr)
        for (int j = 0; j < d; ++j) mpz_mod(out->c[j], out->c[j], mod_M);
    } else {
        for (int j = 0; j < d; ++j) mpz_mod(out->c[j], out->c[j], mod_M);
    }
}

/* 64-bit F_{p0^d} polynomial arithmetic for fast Tonelli-Shanks base-field inverse sqrt */
typedef struct {
    uint64_t c[6];
} FpExt;

static FpExt fpext_mul(FpExt a, FpExt b, const uint64_t f_hat_p[6], int d, uint64_t p) {
    uint64_t acc[12] = {0};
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
    FpExt r;
    memset(&r, 0, sizeof(r));
    for (int i = 0; i < d; ++i) r.c[i] = acc[i] % p;
    return r;
}

static FpExt fpext_pow(FpExt base, uint64_t exp, const uint64_t f_hat_p[6], int d, uint64_t p) {
    FpExt res;
    memset(&res, 0, sizeof(res));
    res.c[0] = 1ULL;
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
static int fpext_inv_sqrt(FpExt g_p, const uint64_t f_hat_p[6], int d, uint64_t p0, FpExt *u0_out) {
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
    FpExt z;
    memset(&z, 0, sizeof(z));
    z.c[0] = 1ULL; z.c[1] = 1ULL;
    uint64_t tries = 1ULL;
    while (1) {
        FpExt zchk = fpext_pow(z, half_q, f_hat_p, d, p0);
        if (!fpext_is_zero(zchk, d) && !fpext_is_one(zchk, d)) break;
        ++tries;
        z.c[0] = tries % p0;
        z.c[1] = (1ULL + tries / p0) % p0;
        for (int k = 2; k < d; ++k) z.c[k] = ((tries * (uint64_t)(k * 7 + 3)) + (uint64_t)k) % p0;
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
typedef struct {
    mpz_t w0, w1, nt;
} MontStepRec;

static int zpolymod_inv_hensel_ex(
    const ZPolyMod *a,
    const mpz_t *f_hat,
    int d,
    const mpz_t *mods,
    int steps,
    uint64_t p0,
    volatile int *abort_flag,
    int n_thr,
    ZPolyMod *inv_out
) {
    if (gnfs_abort_read(abort_flag)) return 0;
    uint64_t fh_p[6] = {0};
    for (int j = 0; j < d; ++j) fh_p[j] = (uint64_t)mpz_fdiv_ui(f_hat[j], p0);
    FpExt ap;
    memset(&ap, 0, sizeof(ap));
    for (int j = 0; j < d; ++j) ap.c[j] = (uint64_t)mpz_fdiv_ui(a->c[j], p0);
    if (fpext_is_zero(ap, d)) return 0;

    uint64_t Q = 1ULL;
    for (int i = 0; i < d; ++i) Q *= p0;
    FpExt v0 = fpext_pow(ap, Q - 2ULL, fh_p, d, p0);
    FpExt chk = fpext_mul(ap, v0, fh_p, d, p0);
    if (!fpext_is_one(chk, d)) return 0;

    ZPolyMod v_cur, a_k, av, two_av, tmp_v;
    zpolymod_init(&v_cur, d); zpolymod_init(&a_k, d);
    zpolymod_init(&av, d); zpolymod_init(&two_av, d); zpolymod_init(&tmp_v, d);
    for (int j = 0; j < d; ++j) mpz_set_ui(v_cur.c[j], v0.c[j]);

    int inv_ok = 1;
    for (int k = 0; k < steps; ++k) {
        if (gnfs_abort_read(abort_flag)) { inv_ok = 0; break; }
        const mpz_t *Mk = &mods[k + 1];
        for (int j = 0; j < d; ++j) mpz_mod(a_k.c[j], a->c[j], *Mk);
        zpolymod_mul_mod_ex(&a_k, &v_cur, f_hat, d, *Mk, n_thr, &av);
        for (int j = 0; j < d; ++j) {
            mpz_neg(two_av.c[j], av.c[j]);
            mpz_mod(two_av.c[j], two_av.c[j], *Mk);
        }
        mpz_add_ui(two_av.c[0], two_av.c[0], 2UL);
        mpz_mod(two_av.c[0], two_av.c[0], *Mk);
        zpolymod_mul_mod_ex(&v_cur, &two_av, f_hat, d, *Mk, n_thr, &tmp_v);
        for (int j = 0; j < d; ++j) mpz_swap(v_cur.c[j], tmp_v.c[j]);
    }
    if (inv_ok) {
        for (int j = 0; j < d; ++j) mpz_set(inv_out->c[j], v_cur.c[j]);
    }
    zpolymod_clear(&v_cur); zpolymod_clear(&a_k);
    zpolymod_clear(&av); zpolymod_clear(&two_av); zpolymod_clear(&tmp_v);
    return inv_ok;
}

static int gnfs_hensel_core_c_ex(
    const mpz_t N,
    int d,
    const mpz_t *f_coeffs,
    const mpz_t m_root,
    int n_pairs,
    const int64_t *a_arr,
    const int64_t *b_arr,
    const MontStepRec *m_steps,
    int n_m_steps,
    double custom_bits_needed,
    int b_alg_hint,
    volatile int *abort_flag,
    int n_thr,
    mpz_t Y_out,
    int *peak_bits_out
) {
    if (d < 2 || d > MAX_DEG) return 0;
    if (n_pairs <= 0 && n_m_steps == 0) return 0;

    mpz_t c_d, f_hat[6], df_hat[5], tmp;
    mpz_init_set(c_d, f_coeffs[d]);
    for (int i = 0; i < 6; ++i) mpz_init(f_hat[i]);
    for (int i = 0; i < 5; ++i) mpz_init(df_hat[i]);
    mpz_init(tmp);

    int flip = (mpz_sgn(c_d) < 0);
    if (flip) mpz_neg(c_d, c_d);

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

    for (int j = 1; j <= d; ++j) mpz_mul_ui(df_hat[j - 1], f_hat[j], (unsigned long)j);

    double B_bits_needed = custom_bits_needed;
    if (B_bits_needed <= 0.0) {
        double log2_r = 1.0;
        for (int j = 1; j <= d; ++j) {
            if (mpz_sgn(f_hat[d - j]) != 0) {
                double lb = (double)mpz_sizeinbase(f_hat[d - j], 2) / (double)j + 1.5;
                if (lb > log2_r) log2_r = lb;
            }
        }
        double cd_bits = (double)mpz_sizeinbase(c_d, 2);
        double sum_factor_bits = 0.0;
        for (int i = 0; i < n_pairs; ++i) {
            double ab = (a_arr[i] != 0) ? (cd_bits + log2((double)(a_arr[i] > 0 ? a_arr[i] : -a_arr[i])) + 1.0) : 0.0;
            double bb = (b_arr[i] != 0) ? (log2_r + log2((double)(b_arr[i] > 0 ? b_arr[i] : -b_arr[i])) + 1.0) : 0.0;
            double mx = (ab > bb) ? ab : bb;
            sum_factor_bits += (mx + 2.0);
        }
        B_bits_needed = 0.5 * sum_factor_bits + (double)d * (log2_r + 2.0) + 256.0;
    }

    uint64_t p0_start, p0_end;
    if (d <= 3) {
        p0_start = (uint64_t)((b_alg_hint > 1000000) ? (b_alg_hint + 11) : 1000003);
        p0_end = 1600000ULL;
    } else if (d == 4) {
        p0_start = 32771ULL;
        p0_end = 54000ULL;
    } else {
        p0_start = 4099ULL;
        p0_end = 6100ULL;
    }
    if ((p0_start & 1ULL) == 0ULL) ++p0_start;

    uint64_t p0_chosen = 0ULL;
    FpExt u0_chosen;
    memset(&u0_chosen, 0, sizeof(u0_chosen));

    for (uint64_t cand = p0_start; cand < p0_end; cand += 2ULL) {
        if (!gnfs_mr64(cand)) continue;
        if (mpz_divisible_ui_p(c_d, cand)) continue;
        if (!polyfp_is_irreducible(f_hat, d, cand)) continue;

        int bad_step = 0;
        for (int si = 0; si < n_m_steps; ++si) {
            if (mpz_divisible_ui_p(m_steps[si].nt, cand)) { bad_step = 1; break; }
            if (mpz_divisible_ui_p(m_steps[si].w0, cand) && mpz_divisible_ui_p(m_steps[si].w1, cand)) { bad_step = 1; break; }
        }
        if (bad_step) continue;

        uint64_t fh_p[6] = {0};
        for (int j = 0; j < d; ++j) fh_p[j] = (uint64_t)mpz_fdiv_ui(f_hat[j], cand);
        uint64_t cd_p = (uint64_t)mpz_fdiv_ui(c_d, cand);
        FpExt df_p;
        memset(&df_p, 0, sizeof(df_p));
        for (int j = 0; j < d; ++j) df_p.c[j] = (uint64_t)mpz_fdiv_ui(df_hat[j], cand);
        FpExt g_p = fpext_mul(df_p, df_p, fh_p, d, cand);

        for (int i = 0; i < n_pairs; ++i) {
            int64_t am = a_arr[i] % (int64_t)cand;
            if (am < 0) am += (int64_t)cand;
            int64_t bm = b_arr[i] % (int64_t)cand;
            if (bm < 0) bm += (int64_t)cand;
            FpExt lin;
            memset(&lin, 0, sizeof(lin));
            lin.c[0] = gnfs_mulmod64(cd_p, (uint64_t)am, cand);
            lin.c[1] = (bm == 0) ? 0ULL : (cand - (uint64_t)bm);
            g_p = fpext_mul(g_p, lin, fh_p, d, cand);
        }
        if (n_m_steps > 0) {
            uint64_t Q = 1ULL;
            for (int i = 0; i < d; ++i) Q *= cand;
            FpExt wp;
            memset(&wp, 0, sizeof(wp));
            wp.c[0] = 1ULL;
            uint64_t dp = 1ULL;
            for (int si = 0; si < n_m_steps; ++si) {
                FpExt sw;
                memset(&sw, 0, sizeof(sw));
                sw.c[0] = (uint64_t)mpz_fdiv_ui(m_steps[si].w0, cand);
                sw.c[1] = (uint64_t)mpz_fdiv_ui(m_steps[si].w1, cand);
                wp = fpext_mul(wp, sw, fh_p, d, cand);
                dp = gnfs_mulmod64(dp, (uint64_t)mpz_fdiv_ui(m_steps[si].nt, cand), cand);
            }
            if (fpext_is_zero(wp, d) || dp == 0ULL) continue;
            FpExt winv = fpext_pow(wp, Q - 2ULL, fh_p, d, cand);
            for (int j = 0; j < d; ++j) winv.c[j] = gnfs_mulmod64(winv.c[j], dp, cand);
            FpExt scale2 = fpext_mul(winv, winv, fh_p, d, cand);
            g_p = fpext_mul(g_p, scale2, fh_p, d, cand);
        }
        if (fpext_is_zero(g_p, d)) continue;
        if (fpext_inv_sqrt(g_p, fh_p, d, cand, &u0_chosen)) {
            p0_chosen = cand;
            break;
        }
        for (int i = 0; i < 6; ++i) mpz_clear(f_hat[i]);
        for (int i = 0; i < 5; ++i) mpz_clear(df_hat[i]);
        mpz_clear(c_d);
        mpz_clear(tmp);
        return 0;
    }

    if (p0_chosen == 0ULL) {
        for (int i = 0; i < 6; ++i) mpz_clear(f_hat[i]);
        for (int i = 0; i < 5; ++i) mpz_clear(df_hat[i]);
        mpz_clear(c_d);
        mpz_clear(tmp);
        return 0;
    }

    double p0_bits = log2((double)p0_chosen);
    uint64_t E_base = (uint64_t)ceil((B_bits_needed + 64.0) / p0_bits) + 2ULL;
    if (E_base < 2ULL) E_base = 2ULL;

    int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
    if (eff_thr < 1) eff_thr = 1;
    int ret_ok = 0;
    int max_attempts = (n_m_steps > 0) ? 4 : 2;
    for (int extra_attempt = 0; extra_attempt < max_attempts; ++extra_attempt) {
        if (gnfs_abort_read(abort_flag)) break;
        uint64_t E_cur = E_base << extra_attempt;
        uint64_t rev_exps[64];
        int n_rev = 0;
        uint64_t cur_e = E_cur;
        while (n_rev < 63) {
            rev_exps[n_rev++] = cur_e;
            if (cur_e <= 1ULL) break;
            cur_e = (cur_e + 1ULL) >> 1;
        }
        int steps_cur = n_rev - 1;
        mpz_t *mods = (mpz_t *)malloc((size_t)(steps_cur + 1) * sizeof(mpz_t));
        if (!mods) { ret_ok = -1; break; }
        mpz_init_set_ui(mods[0], p0_chosen);
        for (int k = 1; k <= steps_cur; ++k) {
            uint64_t ep = rev_exps[n_rev - k];
            uint64_t ec = rev_exps[n_rev - 1 - k];
            mpz_init(mods[k]);
            mpz_mul(mods[k], mods[k - 1], mods[k - 1]);
            if (ec < 2ULL * ep) {
                mpz_divexact_ui(mods[k], mods[k], (unsigned long)p0_chosen);
            }
        }
        if (peak_bits_out) {
            int mb = (int)mpz_sizeinbase(mods[steps_cur], 2);
            if (mb > *peak_bits_out) *peak_bits_out = mb;
        }

        ZPolyMod gamma, gamma_k, df_poly, df_sq, prod_el, u_cur, u2, gu2, thr_g, tmp_p;
        zpolymod_init(&gamma, d); zpolymod_init(&gamma_k, d);
        zpolymod_init(&df_poly, d); zpolymod_init(&df_sq, d);
        zpolymod_init(&prod_el, d); zpolymod_init(&u_cur, d);
        zpolymod_init(&u2, d); zpolymod_init(&gu2, d);
        zpolymod_init(&thr_g, d); zpolymod_init(&tmp_p, d);

        for (int j = 0; j < d; ++j) mpz_mod(df_poly.c[j], df_hat[j], mods[steps_cur]);
        zpolymod_mul_mod_ex(&df_poly, &df_poly, f_hat, d, mods[steps_cur], eff_thr, &df_sq);
        if (n_pairs > 0) {
            zpoly_product_tree_ex(a_arr, b_arr, 0, n_pairs, c_d, f_hat, d, mods[steps_cur], abort_flag, eff_thr, &prod_el);
        } else {
            mpz_set_ui(prod_el.c[0], 1UL);
        }
        int aborted = gnfs_abort_read(abort_flag);
        if (!aborted) {
            zpolymod_mul_mod_ex(&df_sq, &prod_el, f_hat, d, mods[steps_cur], eff_thr, &gamma);
        }

        if (!aborted && n_m_steps > 0) {
            ZPolyMod w_prod, w_inv, w_inv2, s_el;
            zpolymod_init(&w_prod, d); zpolymod_init(&w_inv, d);
            zpolymod_init(&w_inv2, d); zpolymod_init(&s_el, d);
            mpz_set_ui(w_prod.c[0], 1UL);
            mpz_t d_prod;
            mpz_init_set_ui(d_prod, 1UL);
            for (int si = 0; si < n_m_steps; ++si) {
                if (gnfs_abort_read(abort_flag)) { aborted = 1; break; }
                mpz_mod(s_el.c[0], m_steps[si].w0, mods[steps_cur]);
                mpz_mod(s_el.c[1], m_steps[si].w1, mods[steps_cur]);
                zpolymod_mul_mod_ex(&w_prod, &s_el, f_hat, d, mods[steps_cur], eff_thr, &tmp_p);
                for (int j = 0; j < d; ++j) mpz_swap(w_prod.c[j], tmp_p.c[j]);
                mpz_mul(d_prod, d_prod, m_steps[si].nt);
                mpz_mod(d_prod, d_prod, mods[steps_cur]);
            }
            int inv_ok = aborted ? 0 : zpolymod_inv_hensel_ex(&w_prod, f_hat, d, mods, steps_cur, p0_chosen, abort_flag, eff_thr, &w_inv);
            if (!aborted && gnfs_abort_read(abort_flag)) aborted = 1;
            if (inv_ok && !aborted) {
                for (int j = 0; j < d; ++j) {
                    mpz_mul(w_inv.c[j], w_inv.c[j], d_prod);
                    mpz_mod(w_inv.c[j], w_inv.c[j], mods[steps_cur]);
                }
                zpolymod_mul_mod_ex(&w_inv, &w_inv, f_hat, d, mods[steps_cur], eff_thr, &w_inv2);
                zpolymod_mul_mod_ex(&gamma, &w_inv2, f_hat, d, mods[steps_cur], eff_thr, &tmp_p);
                for (int j = 0; j < d; ++j) mpz_swap(gamma.c[j], tmp_p.c[j]);
            }
            mpz_clear(d_prod);
            zpolymod_clear(&w_prod); zpolymod_clear(&w_inv);
            zpolymod_clear(&w_inv2); zpolymod_clear(&s_el);
            if (aborted || !inv_ok) {
                zpolymod_clear(&gamma); zpolymod_clear(&gamma_k);
                zpolymod_clear(&df_poly); zpolymod_clear(&df_sq);
                zpolymod_clear(&prod_el); zpolymod_clear(&u_cur);
                zpolymod_clear(&u2); zpolymod_clear(&gu2);
                zpolymod_clear(&thr_g); zpolymod_clear(&tmp_p);
                for (int k = 0; k <= steps_cur; ++k) mpz_clear(mods[k]);
                free(mods);
                if (aborted) break;
                continue;
            }
        }

        for (int j = 0; j < d; ++j) mpz_set_ui(u_cur.c[j], u0_chosen.c[j]);

        mpz_t half_mod, q_mod, diff_z, q_quo, q_rem;
        ZPolyMod u_q, r_poly;
        mpz_init(half_mod);
        mpz_init(q_mod); mpz_init(diff_z); mpz_init(q_quo); mpz_init(q_rem);
        zpolymod_init(&u_q, d);
        zpolymod_init(&r_poly, d);
        for (int k = 0; k < steps_cur && !aborted; ++k) {
            if (gnfs_abort_read(abort_flag)) { aborted = 1; break; }
            const mpz_t *M_prev = &mods[k];
            const mpz_t *Mk = &mods[k + 1];
            int par_j = (d >= 3 && eff_thr > 1 && mpz_sizeinbase(*Mk, 2) >= 16384);

            if (par_j) {
                #pragma omp parallel for schedule(static, 1) num_threads(eff_thr)
                for (int j = 0; j < d; ++j) mpz_mod(gamma_k.c[j], gamma.c[j], *Mk);
            } else {
                for (int j = 0; j < d; ++j) mpz_mod(gamma_k.c[j], gamma.c[j], *Mk);
            }
            zpolymod_sqr_mod_ex(&u_cur, f_hat, d, *Mk, eff_thr, &u2);
            zpolymod_mul_mod_ex(&gamma_k, &u2, f_hat, d, *Mk, eff_thr, &gu2);

            if (mpz_sizeinbase(*M_prev, 2) >= 512) {
                mpz_tdiv_q(q_mod, *Mk, *M_prev);
                int div_ok = 1;
                if (par_j) {
                    #pragma omp parallel for schedule(static, 1) num_threads(eff_thr) reduction(&:div_ok)
                    for (int j = 0; j < d; ++j) {
                        mpz_t dj, rj;
                        mpz_init(dj); mpz_init(rj);
                        if (j == 0) mpz_ui_sub(dj, 1UL, gu2.c[0]);
                        else mpz_neg(dj, gu2.c[j]);
                        mpz_fdiv_qr(r_poly.c[j], rj, dj, *M_prev);
                        if (mpz_sgn(rj) != 0) div_ok = 0;
                        else mpz_mod(r_poly.c[j], r_poly.c[j], q_mod);
                        mpz_mod(u_q.c[j], u_cur.c[j], q_mod);
                        mpz_clear(dj); mpz_clear(rj);
                    }
                } else {
                    for (int j = 0; j < d; ++j) {
                        if (j == 0) mpz_ui_sub(diff_z, 1UL, gu2.c[0]);
                        else mpz_neg(diff_z, gu2.c[j]);
                        mpz_fdiv_qr(r_poly.c[j], q_rem, diff_z, *M_prev);
                        if (mpz_sgn(q_rem) != 0) div_ok = 0;
                        else mpz_mod(r_poly.c[j], r_poly.c[j], q_mod);
                        mpz_mod(u_q.c[j], u_cur.c[j], q_mod);
                    }
                }
                if (div_ok) {
                    zpolymod_mul_mod_ex(&u_q, &r_poly, f_hat, d, q_mod, eff_thr, &tmp_p);
                    if (par_j) {
                        #pragma omp parallel for schedule(static, 1) num_threads(eff_thr)
                        for (int j = 0; j < d; ++j) {
                            mpz_t tj;
                            mpz_init(tj);
                            if (mpz_odd_p(tmp_p.c[j])) {
                                mpz_add(tj, tmp_p.c[j], q_mod);
                                mpz_tdiv_q_2exp(tj, tj, 1);
                            } else {
                                mpz_tdiv_q_2exp(tj, tmp_p.c[j], 1);
                            }
                            mpz_mul(tj, tj, *M_prev);
                            mpz_add(u_cur.c[j], u_cur.c[j], tj);
                            mpz_mod(u_cur.c[j], u_cur.c[j], *Mk);
                            mpz_clear(tj);
                        }
                    } else {
                        for (int j = 0; j < d; ++j) {
                            if (mpz_odd_p(tmp_p.c[j])) {
                                mpz_add(q_quo, tmp_p.c[j], q_mod);
                                mpz_tdiv_q_2exp(q_quo, q_quo, 1);
                            } else {
                                mpz_tdiv_q_2exp(q_quo, tmp_p.c[j], 1);
                            }
                            mpz_mul(q_quo, q_quo, *M_prev);
                            mpz_add(u_cur.c[j], u_cur.c[j], q_quo);
                            mpz_mod(u_cur.c[j], u_cur.c[j], *Mk);
                        }
                    }
                    continue;
                }
            }

            if (par_j) {
                #pragma omp parallel for schedule(static, 1) num_threads(eff_thr)
                for (int j = 0; j < d; ++j) {
                    if (mpz_sgn(gu2.c[j]) == 0) mpz_set_ui(thr_g.c[j], 0UL);
                    else mpz_sub(thr_g.c[j], *Mk, gu2.c[j]);
                }
            } else {
                for (int j = 0; j < d; ++j) {
                    if (mpz_sgn(gu2.c[j]) == 0) mpz_set_ui(thr_g.c[j], 0UL);
                    else mpz_sub(thr_g.c[j], *Mk, gu2.c[j]);
                }
            }
            mpz_add_ui(thr_g.c[0], thr_g.c[0], 3UL);
            if (mpz_cmp(thr_g.c[0], *Mk) >= 0) mpz_sub(thr_g.c[0], thr_g.c[0], *Mk);

            zpolymod_mul_mod_ex(&u_cur, &thr_g, f_hat, d, *Mk, eff_thr, &tmp_p);
            if (par_j) {
                #pragma omp parallel for schedule(static, 1) num_threads(eff_thr)
                for (int j = 0; j < d; ++j) {
                    if (mpz_odd_p(tmp_p.c[j])) {
                        mpz_add(u_cur.c[j], tmp_p.c[j], *Mk);
                        mpz_tdiv_q_2exp(u_cur.c[j], u_cur.c[j], 1);
                    } else {
                        mpz_tdiv_q_2exp(u_cur.c[j], tmp_p.c[j], 1);
                    }
                }
            } else {
                for (int j = 0; j < d; ++j) {
                    if (mpz_odd_p(tmp_p.c[j])) {
                        mpz_add(u_cur.c[j], tmp_p.c[j], *Mk);
                        mpz_tdiv_q_2exp(u_cur.c[j], u_cur.c[j], 1);
                    } else {
                        mpz_tdiv_q_2exp(u_cur.c[j], tmp_p.c[j], 1);
                    }
                }
            }
        }
        mpz_clear(q_mod); mpz_clear(diff_z); mpz_clear(q_quo); mpz_clear(q_rem);
        zpolymod_clear(&u_q); zpolymod_clear(&r_poly);

        if (!aborted && gnfs_abort_read(abort_flag)) aborted = 1;
        ZPolyMod beta, beta_sq;
        zpolymod_init(&beta, d);
        zpolymod_init(&beta_sq, d);
        if (!aborted) {
            zpolymod_mul_mod_ex(&gamma, &u_cur, f_hat, d, mods[steps_cur], eff_thr, &beta);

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

            int sq_ok = 1;
            if (n_m_steps == 0 && d >= 3 && mpz_sizeinbase(mods[steps_cur], 2) >= 16384) {
                /* Verify exact beta^2 == gamma (deg-hat ring) at 2 independent 31-bit primes */
                uint64_t vp = 1000000007ULL;
                int checked = 0;
                while (checked < 2 && vp < 1000010000ULL) {
                    if (vp != p0_chosen && gnfs_mr64(vp) && !mpz_divisible_ui_p(c_d, (unsigned long)vp)) {
                        uint64_t fh_p[6] = {0};
                        for (int j = 0; j < d; ++j) fh_p[j] = (uint64_t)mpz_fdiv_ui(f_hat[j], (unsigned long)vp);
                        uint64_t cd_p = (uint64_t)mpz_fdiv_ui(c_d, (unsigned long)vp);
                        FpExt df_p, b_pk;
                        memset(&df_p, 0, sizeof(df_p));
                        memset(&b_pk, 0, sizeof(b_pk));
                        for (int j = 0; j < d; ++j) {
                            df_p.c[j] = (uint64_t)mpz_fdiv_ui(df_hat[j], (unsigned long)vp);
                            if (mpz_sgn(beta.c[j]) < 0) {
                                mpz_neg(tmp, beta.c[j]);
                                uint64_t rm = (uint64_t)mpz_fdiv_ui(tmp, (unsigned long)vp);
                                b_pk.c[j] = (rm == 0ULL) ? 0ULL : (vp - rm);
                            } else {
                                b_pk.c[j] = (uint64_t)mpz_fdiv_ui(beta.c[j], (unsigned long)vp);
                            }
                        }
                        FpExt g_pk = fpext_mul(df_p, df_p, fh_p, d, vp);
                        for (int i = 0; i < n_pairs; ++i) {
                            int64_t am = a_arr[i] % (int64_t)vp;
                            if (am < 0) am += (int64_t)vp;
                            int64_t bm = b_arr[i] % (int64_t)vp;
                            if (bm < 0) bm += (int64_t)vp;
                            FpExt lin;
                            memset(&lin, 0, sizeof(lin));
                            lin.c[0] = gnfs_mulmod64(cd_p, (uint64_t)am, vp);
                            lin.c[1] = (bm == 0) ? 0ULL : (vp - (uint64_t)bm);
                            g_pk = fpext_mul(g_pk, lin, fh_p, d, vp);
                        }
                        FpExt bsq_pk = fpext_mul(b_pk, b_pk, fh_p, d, vp);
                        for (int j = 0; j < d; ++j) {
                            if (bsq_pk.c[j] != g_pk.c[j]) { sq_ok = 0; break; }
                        }
                        ++checked;
                    }
                    vp += 2ULL;
                }
                if (checked < 2) sq_ok = 0;
            } else {
                zpolymod_sqr_mod_ex(&beta, f_hat, d, mods[steps_cur], eff_thr, &beta_sq);
                for (int j = 0; j < d; ++j) {
                    mpz_mod(tmp, beta_sq.c[j], mods[steps_cur]);
                    if (mpz_cmp(tmp, gamma.c[j]) != 0) { sq_ok = 0; break; }
                }
            }

            if (sq_ok && fits_margin) {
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
        }

        mpz_clear(half_mod);
        zpolymod_clear(&beta); zpolymod_clear(&beta_sq);
        zpolymod_clear(&gamma); zpolymod_clear(&gamma_k);
        zpolymod_clear(&df_poly); zpolymod_clear(&df_sq);
        zpolymod_clear(&prod_el); zpolymod_clear(&u_cur); zpolymod_clear(&u2);
        zpolymod_clear(&gu2); zpolymod_clear(&thr_g); zpolymod_clear(&tmp_p);
        for (int k = 0; k <= steps_cur; ++k) mpz_clear(mods[k]);
        free(mods);

        if (aborted || ret_ok != 0) break;
    }

    for (int i = 0; i < 6; ++i) mpz_clear(f_hat[i]);
    for (int i = 0; i < 5; ++i) mpz_clear(df_hat[i]);
    mpz_clear(c_d);
    mpz_clear(tmp);
    return ret_ok;
}

static int gnfs_hensel_core_c(
    const mpz_t N,
    int d,
    const mpz_t *f_coeffs,
    const mpz_t m_root,
    int n_pairs,
    const int64_t *a_arr,
    const int64_t *b_arr,
    const MontStepRec *m_steps,
    int n_m_steps,
    double custom_bits_needed,
    int b_alg_hint,
    mpz_t Y_out,
    int *peak_bits_out
) {
    return gnfs_hensel_core_c_ex(
        N, d, f_coeffs, m_root, n_pairs, a_arr, b_arr, m_steps, n_m_steps,
        custom_bits_needed, b_alg_hint, NULL, 0, Y_out, peak_bits_out
    );
}

static int gnfs_alg_sqrt_ex(
    const mpz_t N,
    int d,
    const mpz_t *f_coeffs,
    const mpz_t m_root,
    int n_pairs,
    const int64_t *a_arr,
    const int64_t *b_arr,
    int b_alg_hint,
    volatile int *abort_flag,
    int n_thr,
    mpz_t Y_out
) {
    return gnfs_hensel_core_c_ex(N, d, f_coeffs, m_root, n_pairs, a_arr, b_arr, NULL, 0, -1.0, b_alg_hint, abort_flag, n_thr, Y_out, NULL);
}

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
    return gnfs_alg_sqrt_ex(N, d, f_coeffs, m_root, n_pairs, a_arr, b_arr, b_alg_hint, NULL, 0, Y_out);
}

typedef struct {
    int64_t a, b;
} MontPairAB;

static int cmp_mont_pair_ab(const void *pa, const void *pb) {
    const MontPairAB *x = (const MontPairAB *)pa;
    const MontPairAB *y = (const MontPairAB *)pb;
    if (x->a != y->a) return (x->a > y->a) ? 1 : -1;
    if (x->b != y->b) return (x->b > y->b) ? 1 : -1;
    return 0;
}

typedef struct {
    uint64_t p, r;
    int32_t cnt;
} MontSplitId;

static int cmp_mont_split_id(const void *pa, const void *pb) {
    const MontSplitId *x = (const MontSplitId *)pa;
    const MontSplitId *y = (const MontSplitId *)pb;
    if (x->p != y->p) return (x->p > y->p) ? 1 : -1;
    if (x->r != y->r) return (x->r > y->r) ? 1 : -1;
    return 0;
}

static void mont_try_gauss_reduce_step(
    mpz_t I_A,
    mpz_t I_B,
    const mpz_t B_h,
    const mpz_t C_h,
    const mpz_t G00,
    const mpz_t G01,
    const mpz_t G11,
    const mpz_t N,
    const mpz_t m_hat,
    MontStepRec **msteps,
    int *n_msteps,
    int *cap_steps,
    mpz_t red_N_num,
    mpz_t red_N_den,
    int *peak_bits
) {
    mpz_t v0_x, v0_y, v1_x, v1_y, n0, n1, dot, q_mu, n_new, nw, nt, w1_inv, b_nxt, t1, t2;
    mpz_init_set(v0_x, I_A); mpz_init_set_ui(v0_y, 0UL);
    mpz_init(v1_x); mpz_neg(v1_x, I_B);
    mpz_init_set_ui(v1_y, 1UL);
    mpz_init(n0); mpz_init(n1); mpz_init(dot); mpz_init(q_mu); mpz_init(n_new);
    mpz_init(nw); mpz_init(nt); mpz_init(w1_inv); mpz_init(b_nxt);
    mpz_init(t1); mpz_init(t2);

    for (int gi = 0; gi < 64; ++gi) {
        mpz_mul(t1, v0_x, v0_x); mpz_mul(n0, G00, t1);
        mpz_mul(t1, v0_x, v0_y); mpz_addmul(n0, G01, t1);
        mpz_mul(t1, v0_y, v0_y); mpz_addmul(n0, G11, t1);

        mpz_mul(t1, v1_x, v1_x); mpz_mul(n1, G00, t1);
        mpz_mul(t1, v1_x, v1_y); mpz_addmul(n1, G01, t1);
        mpz_mul(t1, v1_y, v1_y); mpz_addmul(n1, G11, t1);

        if (mpz_cmp(n0, n1) > 0) {
            mpz_swap(v0_x, v1_x); mpz_swap(v0_y, v1_y);
            mpz_swap(n0, n1);
        }
        if (mpz_sgn(n0) <= 0) break;

        mpz_mul(t1, v0_x, v1_x); mpz_mul(dot, G00, t1); mpz_mul_ui(dot, dot, 2UL);
        mpz_mul(t1, v0_x, v1_y); mpz_addmul(t1, v0_y, v1_x); mpz_addmul(dot, G01, t1);
        mpz_mul(t1, v0_y, v1_y); mpz_mul(t2, G11, t1); mpz_addmul_ui(dot, t2, 2UL);

        mpz_mul_ui(t2, n0, 2UL);
        if (mpz_sgn(dot) >= 0) {
            mpz_add(t1, dot, n0);
            mpz_tdiv_q(q_mu, t1, t2);
        } else {
            mpz_sub(t1, n0, dot);
            mpz_tdiv_q(q_mu, t1, t2);
            mpz_neg(q_mu, q_mu);
        }
        if (mpz_sgn(q_mu) == 0) break;

        mpz_submul(v1_x, q_mu, v0_x);
        mpz_submul(v1_y, q_mu, v0_y);

        mpz_mul(t1, v1_x, v1_x); mpz_mul(n_new, G00, t1);
        mpz_mul(t1, v1_x, v1_y); mpz_addmul(n_new, G01, t1);
        mpz_mul(t1, v1_y, v1_y); mpz_addmul(n_new, G11, t1);
        if (mpz_cmp(n_new, n1) >= 0) {
            mpz_addmul(v1_x, q_mu, v0_x);
            mpz_addmul(v1_y, q_mu, v0_y);
            break;
        }
    }

    if (mpz_sgn(v0_y) != 0) {
        mpz_mul(nw, v0_x, v0_x);
        mpz_mul(t1, B_h, v0_x); mpz_submul(nw, t1, v0_y);
        mpz_mul(t1, v0_y, v0_y); mpz_addmul(nw, C_h, t1);
        mpz_abs(nw, nw);
        if (mpz_divisible_p(nw, I_A) && mpz_cmp(nw, I_A) >= 0) {
            mpz_divexact(nt, nw, I_A);
            int step_ok = 0;
            if (mpz_cmp_ui(nt, 1UL) == 0) {
                step_ok = 1;
                mpz_set_ui(I_A, 1UL);
                mpz_set_ui(I_B, 0UL);
            } else if (mpz_invert(w1_inv, v0_y, nt) != 0) {
                mpz_set(t1, v0_x);
                mpz_submul(t1, B_h, v0_y);
                mpz_mul(b_nxt, t1, w1_inv);
                mpz_mod(b_nxt, b_nxt, nt);
                mpz_set(I_A, nt);
                mpz_set(I_B, b_nxt);
                step_ok = 1;
            }
            if (step_ok) {
                if (*n_msteps >= *cap_steps) {
                    *cap_steps *= 2;
                    *msteps = (MontStepRec *)realloc(*msteps, (size_t)(*cap_steps) * sizeof(MontStepRec));
                }
                if (*msteps) {
                    MontStepRec *rec = &((*msteps)[(*n_msteps)++]);
                    mpz_init_set(rec->w0, v0_x);
                    mpz_init_set(rec->w1, v0_y);
                    mpz_init_set(rec->nt, nt);

                    mpz_mul(t1, v0_y, m_hat);
                    mpz_add(t1, t1, v0_x);
                    mpz_mul(red_N_num, red_N_num, t1);
                    mpz_mod(red_N_num, red_N_num, N);

                    mpz_mul(red_N_den, red_N_den, nt);
                    mpz_mod(red_N_den, red_N_den, N);

                    int wb = (int)mpz_sizeinbase(v0_x, 2);
                    if (wb > *peak_bits) *peak_bits = wb;
                    int ib = (int)mpz_sizeinbase(I_A, 2);
                    if (ib > *peak_bits) *peak_bits = ib;
                }
            }
        }
    }

    mpz_clear(v0_x); mpz_clear(v0_y); mpz_clear(v1_x); mpz_clear(v1_y);
    mpz_clear(n0); mpz_clear(n1); mpz_clear(dot); mpz_clear(q_mu); mpz_clear(n_new);
    mpz_clear(nw); mpz_clear(nt); mpz_clear(w1_inv); mpz_clear(b_nxt);
    mpz_clear(t1); mpz_clear(t2);
}

static int mont_compose_ideals(mpz_t I_A, mpz_t I_B, const mpz_t A2, const mpz_t B2, const mpz_t B_h, const mpz_t C_h) {
    mpz_t d1, u1, v1, s, d, x1, w1, prod_A, new_B, t1, t2;
    mpz_init(d1); mpz_init(u1); mpz_init(v1); mpz_init(s); mpz_init(d);
    mpz_init(x1); mpz_init(w1); mpz_init(prod_A); mpz_init(new_B);
    mpz_init(t1); mpz_init(t2);

    mpz_gcdext(d1, u1, v1, I_A, A2);
    mpz_add(s, I_B, B2);
    mpz_add(s, s, B_h);
    mpz_gcdext(d, x1, w1, d1, s);
    if (mpz_cmp_ui(d, 1UL) != 0) {
        mpz_clear(d1); mpz_clear(u1); mpz_clear(v1); mpz_clear(s); mpz_clear(d);
        mpz_clear(x1); mpz_clear(w1); mpz_clear(prod_A); mpz_clear(new_B);
        mpz_clear(t1); mpz_clear(t2);
        return 0;
    }
    mpz_mul(prod_A, I_A, A2);
    mpz_mul(t1, x1, u1); mpz_mul(t1, t1, I_A); mpz_mul(t1, t1, B2);
    mpz_mul(t2, x1, v1); mpz_mul(t2, t2, A2); mpz_mul(t2, t2, I_B);
    mpz_add(new_B, t1, t2);
    mpz_mul(t1, I_B, B2); mpz_sub(t1, t1, C_h); mpz_mul(t1, t1, w1);
    mpz_add(new_B, new_B, t1);
    mpz_mod(new_B, new_B, prod_A);

    mpz_set(I_A, prod_A);
    mpz_set(I_B, new_B);

    mpz_clear(d1); mpz_clear(u1); mpz_clear(v1); mpz_clear(s); mpz_clear(d);
    mpz_clear(x1); mpz_clear(w1); mpz_clear(prod_A); mpz_clear(new_B);
    mpz_clear(t1); mpz_clear(t2);
    return 1;
}

static int gnfs_montgomery_sqrt_c(
    const mpz_t N,
    const mpz_t *f_coeffs,
    const mpz_t m_root,
    int n_pairs,
    const int64_t *a_arr,
    const int64_t *b_arr,
    int b_alg_hint,
    mpz_t Y_out,
    int *peak_bits_out
) {
    if (n_pairs <= 0) return 0;

    mpz_t c_d, B_h, C_h, df_hat0, df_hat1, Delta_fh, m_hat, tmp;
    mpz_init_set(c_d, f_coeffs[2]);
    mpz_init(B_h); mpz_init(C_h);
    mpz_init(df_hat0); mpz_init(df_hat1); mpz_init(Delta_fh);
    mpz_init(m_hat); mpz_init(tmp);

    int flip = (mpz_sgn(c_d) < 0);
    if (flip) mpz_neg(c_d, c_d);
    if (flip) { mpz_neg(B_h, f_coeffs[1]); mpz_neg(C_h, f_coeffs[0]); }
    else { mpz_set(B_h, f_coeffs[1]); mpz_set(C_h, f_coeffs[0]); }
    mpz_mul(C_h, C_h, c_d);

    mpz_set(df_hat0, B_h);
    mpz_set_ui(df_hat1, 2UL);
    mpz_mul(Delta_fh, B_h, B_h);
    mpz_submul_ui(Delta_fh, C_h, 4UL);

    mpz_mul(m_hat, c_d, m_root);
    mpz_mod(m_hat, m_hat, N);

    MontPairAB *pab = (MontPairAB *)malloc((size_t)n_pairs * sizeof(MontPairAB));
    int64_t *rem_a = (int64_t *)malloc((size_t)n_pairs * sizeof(int64_t));
    int64_t *rem_b = (int64_t *)malloc((size_t)n_pairs * sizeof(int64_t));
    if (!pab || !rem_a || !rem_b) {
        free(pab); free(rem_a); free(rem_b);
        mpz_clear(c_d); mpz_clear(B_h); mpz_clear(C_h);
        mpz_clear(df_hat0); mpz_clear(df_hat1); mpz_clear(Delta_fh);
        mpz_clear(m_hat); mpz_clear(tmp);
        return -1;
    }
    for (int i = 0; i < n_pairs; ++i) { pab[i].a = a_arr[i]; pab[i].b = b_arr[i]; }
    qsort(pab, (size_t)n_pairs, sizeof(MontPairAB), cmp_mont_pair_ab);

    mpz_t pair_N, t_b;
    mpz_init_set_ui(pair_N, 1UL);
    mpz_init(t_b);
    int n_rem = 0;
    for (int i = 0; i < n_pairs; ) {
        if (i + 1 < n_pairs && pab[i].a == pab[i + 1].a && pab[i].b == pab[i + 1].b) {
            mpz_mul_si(tmp, c_d, pab[i].a);
            mpz_mul_si(t_b, m_hat, pab[i].b);
            mpz_sub(tmp, tmp, t_b);
            mpz_mul(pair_N, pair_N, tmp);
            mpz_mod(pair_N, pair_N, N);
            i += 2;
        } else {
            rem_a[n_rem] = pab[i].a;
            rem_b[n_rem] = pab[i].b;
            ++n_rem;
            ++i;
        }
    }
    mpz_clear(t_b);
    free(pab);

    int peak_bits = (int)mpz_sizeinbase(N, 2);
    if (n_rem == 0) {
        mpz_mul(tmp, df_hat1, m_hat);
        mpz_add(tmp, tmp, df_hat0);
        mpz_mul(Y_out, tmp, pair_N);
        mpz_mod(Y_out, Y_out, N);
        if (peak_bits_out) *peak_bits_out = peak_bits;
        free(rem_a); free(rem_b);
        mpz_clear(pair_N); mpz_clear(c_d); mpz_clear(B_h); mpz_clear(C_h);
        mpz_clear(df_hat0); mpz_clear(df_hat1); mpz_clear(Delta_fh);
        mpz_clear(m_hat); mpz_clear(tmp);
        return 1;
    }

    mpz_t G00, G01, G11;
    mpz_init(G00); mpz_init(G01); mpz_init(G11);
    if (mpz_sgn(Delta_fh) < 0) {
        mpz_set_ui(G00, 1UL);
        mpz_neg(G01, B_h);
        mpz_set(G11, C_h);
    } else {
        mpz_set_ui(G00, 2UL);
        mpz_mul_si(G01, B_h, -2L);
        mpz_mul(G11, B_h, B_h);
        mpz_submul_ui(G11, C_h, 2UL);
    }

    uint32_t *sm_pr = NULL;
    int td_lim = (b_alg_hint > 40000) ? 40000 : ((b_alg_hint < 2000) ? 2000 : b_alg_hint);
    int n_sm = gnfs_sieve_primes_upto(td_lim, &sm_pr);

    int cap_sp = n_rem * 8 + 64, n_sp = 0;
    MontSplitId *sp_list = (MontSplitId *)malloc((size_t)cap_sp * sizeof(MontSplitId));

    mpz_t f_prim[3], eval_z, t1, t2;
    for (int i = 0; i < 3; ++i) {
        mpz_init_set(f_prim[i], f_coeffs[i]);
        if (flip) mpz_neg(f_prim[i], f_prim[i]);
    }
    mpz_init(eval_z); mpz_init(t1); mpz_init(t2);

    double log2_r = 1.0;
    for (int j = 1; j <= 2; ++j) {
        const mpz_t *cf = (j == 1) ? &B_h : &C_h;
        if (mpz_sgn(*cf) != 0) {
            double lb = (double)mpz_sizeinbase(*cf, 2) / (double)j + 1.5;
            if (lb > log2_r) log2_r = lb;
        }
    }
    double cd_bits = (double)mpz_sizeinbase(c_d, 2);
    double total_pair_bits = 0.0;
    for (int i = 0; i < n_rem; ++i) {
        double ab = (rem_a[i] != 0) ? (cd_bits + log2((double)(rem_a[i] > 0 ? rem_a[i] : -rem_a[i])) + 1.0) : 0.0;
        double bb = (rem_b[i] != 0) ? (log2_r + log2((double)(rem_b[i] > 0 ? rem_b[i] : -rem_b[i])) + 1.0) : 0.0;
        total_pair_bits += ((ab > bb ? ab : bb) + 2.0);
    }

    for (int i = 0; i < n_rem && n_sm > 0 && sp_list; ++i) {
        int64_t a = rem_a[i], b = rem_b[i];
        if (gnfs_gcd64((uint64_t)(a > 0 ? a : -a), (uint64_t)(b > 0 ? b : -b)) != 1ULL) continue;
        eval_homog_mpz(f_prim, 2, a, b, eval_z, t1, t2);
        mpz_abs(eval_z, eval_z);
        if (mpz_cmp_ui(eval_z, 1UL) <= 0) continue;

        for (int pi = 0; pi < n_sm && mpz_cmp_ui(eval_z, 1UL) > 0; ++pi) {
            uint64_t p = (uint64_t)sm_pr[pi];
            if (!mpz_divisible_ui_p(eval_z, (unsigned long)p)) continue;
            int cnt = 0;
            do { mpz_divexact_ui(eval_z, eval_z, (unsigned long)p); ++cnt; } while (mpz_divisible_ui_p(eval_z, (unsigned long)p));
            if (mpz_divisible_ui_p(c_d, (unsigned long)p) || mpz_divisible_ui_p(Delta_fh, (unsigned long)p)) continue;
            int64_t bm = b % (int64_t)p;
            if (bm == 0) continue;
            if (bm < 0) bm += (int64_t)p;
            int64_t am = a % (int64_t)p;
            if (am < 0) am += (int64_t)p;
            uint64_t cdp = (uint64_t)mpz_fdiv_ui(c_d, (unsigned long)p);
            uint64_t rp = gnfs_mulmod64(gnfs_mulmod64(cdp, (uint64_t)am, p), gnfs_invmod_p((uint64_t)bm, p), p);
            if (n_sp >= cap_sp) {
                cap_sp *= 2;
                sp_list = (MontSplitId *)realloc(sp_list, (size_t)cap_sp * sizeof(MontSplitId));
            }
            if (sp_list) sp_list[n_sp++] = (MontSplitId){p, rp, cnt};
        }

        if (mpz_cmp_ui(eval_z, 1UL) > 0 && mpz_sizeinbase(eval_z, 2) <= 62) {
            uint64_t st[8];
            int ssz = 1;
            st[0] = (uint64_t)mpz_get_ui(eval_z);
            while (ssz > 0) {
                uint64_t v = st[--ssz];
                if (v <= 1ULL) continue;
                if (gnfs_mr64(v)) {
                    if (!mpz_divisible_ui_p(c_d, (unsigned long)v) && !mpz_divisible_ui_p(Delta_fh, (unsigned long)v)) {
                        int64_t bm = b % (int64_t)v;
                        if (bm != 0) {
                            if (bm < 0) bm += (int64_t)v;
                            int64_t am = a % (int64_t)v;
                            if (am < 0) am += (int64_t)v;
                            uint64_t cdv = (uint64_t)mpz_fdiv_ui(c_d, (unsigned long)v);
                            uint64_t rv = gnfs_mulmod64(gnfs_mulmod64(cdv, (uint64_t)am, v), gnfs_invmod_p((uint64_t)bm, v), v);
                            if (n_sp >= cap_sp) {
                                cap_sp *= 2;
                                sp_list = (MontSplitId *)realloc(sp_list, (size_t)cap_sp * sizeof(MontSplitId));
                            }
                            if (sp_list) sp_list[n_sp++] = (MontSplitId){v, rv, 1};
                        }
                    }
                } else {
                    uint64_t sp = gnfs_brent64_mont(v, 3000);
                    if (sp > 1ULL && sp < v) {
                        st[ssz++] = sp;
                        st[ssz++] = v / sp;
                    }
                }
            }
        }
    }
    free(sm_pr);
    for (int i = 0; i < 3; ++i) mpz_clear(f_prim[i]);
    mpz_clear(eval_z);

    qsort(sp_list, (size_t)n_sp, sizeof(MontSplitId), cmp_mont_split_id);
    int n_u = 0;
    for (int i = 0; i < n_sp; ++i) {
        if (n_u > 0 && sp_list[n_u - 1].p == sp_list[i].p && sp_list[n_u - 1].r == sp_list[i].r) {
            sp_list[n_u - 1].cnt += sp_list[i].cnt;
        } else {
            sp_list[n_u++] = sp_list[i];
        }
    }

    mpz_t I_A, I_B, A_p, B_p, rat_N, red_N_num, red_N_den, ap_tmp, inv_ap;
    mpz_init_set_ui(I_A, 1UL);
    mpz_init_set_ui(I_B, 0UL);
    mpz_init(A_p); mpz_init(B_p);
    mpz_init_set(rat_N, pair_N);
    mpz_init_set_ui(red_N_num, 1UL);
    mpz_init_set_ui(red_N_den, 1UL);
    mpz_init(ap_tmp); mpz_init(inv_ap);

    int cap_steps = 128, n_msteps = 0;
    MontStepRec *msteps = (MontStepRec *)malloc((size_t)cap_steps * sizeof(MontStepRec));

    double extracted_half_bits = 0.0;
    int delta_bits = (int)mpz_sizeinbase(Delta_fh, 2);
    int red_thresh_bits = (delta_bits < 120) ? 180 : (delta_bits + 64);

    if ((n_rem & 1) == 0 && msteps) {
        mpz_t c2_split, d2_chk;
        mpz_init_set(c2_split, c_d);
        mpz_init(d2_chk);
        mpz_mul_ui(d2_chk, Delta_fh, 2UL);
        mpz_abs(d2_chk, d2_chk);
        while (1) {
            mpz_gcd(ap_tmp, c2_split, d2_chk);
            if (mpz_cmp_ui(ap_tmp, 1UL) <= 0) break;
            mpz_divexact(c2_split, c2_split, ap_tmp);
        }
        mpz_clear(d2_chk);
        if (mpz_cmp_ui(c2_split, 1UL) > 0) {
            mpz_t P_A, P_B;
            mpz_init_set(P_A, c2_split);
            mpz_init_set_ui(P_B, 0UL);
            int e_rem = n_rem >> 1;
            int e_done = 0;
            int e_bit = 1;
            int inf_ok = 1;
            while (e_rem > 0 && inf_ok) {
                if (e_rem & 1) {
                    if (mont_compose_ideals(I_A, I_B, P_A, P_B, B_h, C_h)) {
                        e_done += e_bit;
                        if ((int)mpz_sizeinbase(I_A, 2) >= red_thresh_bits) {
                            mont_try_gauss_reduce_step(I_A, I_B, B_h, C_h, G00, G01, G11, N, m_hat,
                                &msteps, &n_msteps, &cap_steps, red_N_num, red_N_den, &peak_bits);
                        }
                    } else {
                        inf_ok = 0;
                    }
                }
                e_rem >>= 1;
                e_bit <<= 1;
                if (e_rem > 0 && inf_ok) {
                    if (mont_compose_ideals(P_A, P_B, P_A, P_B, B_h, C_h)) {
                        if ((int)mpz_sizeinbase(P_A, 2) > 4096) inf_ok = 0;
                    } else {
                        inf_ok = 0;
                    }
                }
            }
            extracted_half_bits += (double)e_done * (double)mpz_sizeinbase(c2_split, 2);
            mpz_clear(P_A); mpz_clear(P_B);
        }
        mpz_clear(c2_split);
    }

    for (int idx = 0; idx < n_u && msteps; ) {
        uint64_t p = sp_list[idx].p;
        int i_end = idx;
        while (i_end < n_u && sp_list[i_end].p == p) ++i_end;

        if (i_end - idx == 2) {
            int h0 = sp_list[idx].cnt >> 1;
            int h1 = sp_list[idx + 1].cnt >> 1;
            int mn = (h0 < h1) ? h0 : h1;
            if (mn > 0) {
                mpz_ui_pow_ui(ap_tmp, (unsigned long)p, (unsigned long)mn);
                mpz_mul(rat_N, rat_N, ap_tmp);
                mpz_mod(rat_N, rat_N, N);
                extracted_half_bits += (double)(2 * mn) * log2((double)p);
                sp_list[idx].cnt -= 2 * mn;
                sp_list[idx + 1].cnt -= 2 * mn;
            }
        }

        for (int si = idx; si < i_end; ++si) {
            int half = sp_list[si].cnt >> 1;
            if (half <= 0) continue;

            mpz_ui_pow_ui(A_p, (unsigned long)p, (unsigned long)half);
            mpz_set_ui(B_p, (unsigned long)(sp_list[si].r % p));
            for (int lift = 1; lift < half; ) {
                int nl = lift * 2;
                if (nl > half) nl = half;
                mpz_ui_pow_ui(ap_tmp, (unsigned long)p, (unsigned long)nl);
                mpz_mul(t1, B_p, B_p);
                mpz_mul(t2, B_h, B_p);
                mpz_add(t1, t1, t2);
                mpz_add(t1, t1, C_h);
                mpz_mod(t1, t1, ap_tmp);
                mpz_mul_ui(t2, B_p, 2UL);
                mpz_add(t2, t2, B_h);
                if (mpz_invert(inv_ap, t2, ap_tmp) == 0) { mpz_set_ui(A_p, 0UL); break; }
                mpz_mul(t1, t1, inv_ap);
                mpz_sub(B_p, B_p, t1);
                mpz_mod(B_p, B_p, ap_tmp);
                lift = nl;
            }
            if (mpz_cmp_ui(A_p, 1UL) <= 0) continue;
            if (!mont_compose_ideals(I_A, I_B, A_p, B_p, B_h, C_h)) continue;

            int ib = (int)mpz_sizeinbase(I_A, 2);
            if (ib > peak_bits) peak_bits = ib;
            extracted_half_bits += (double)half * log2((double)p);

            if ((int)mpz_sizeinbase(I_A, 2) >= red_thresh_bits) {
                mont_try_gauss_reduce_step(I_A, I_B, B_h, C_h, G00, G01, G11, N, m_hat,
                    &msteps, &n_msteps, &cap_steps, red_N_num, red_N_den, &peak_bits);
            }
        }
        idx = i_end;
    }

    double res_bits = 0.5 * total_pair_bits - extracted_half_bits + (double)mpz_sizeinbase(I_A, 2) + 2.0 * log2_r + 512.0;
    if (res_bits < 512.0) res_bits = 512.0;

    mpz_t Y_res;
    mpz_init(Y_res);
    int res_peak = peak_bits;
    int hrc = gnfs_hensel_core_c(
        N, 2, f_coeffs, m_root, n_rem, rem_a, rem_b,
        msteps, n_msteps, res_bits, b_alg_hint, Y_res, &res_peak
    );

    if (hrc == 1) {
        if (mpz_invert(tmp, red_N_den, N) != 0) {
            mpz_mul(Y_out, Y_res, rat_N);
            mpz_mod(Y_out, Y_out, N);
            mpz_mul(Y_out, Y_out, red_N_num);
            mpz_mod(Y_out, Y_out, N);
            mpz_mul(Y_out, Y_out, tmp);
            mpz_mod(Y_out, Y_out, N);
        } else {
            mpz_set(Y_out, Y_res);
            hrc = 0;
        }
    }
    if (peak_bits_out) *peak_bits_out = (res_peak > peak_bits) ? res_peak : peak_bits;

    for (int si = 0; si < n_msteps; ++si) {
        mpz_clear(msteps[si].w0); mpz_clear(msteps[si].w1); mpz_clear(msteps[si].nt);
    }
    free(msteps);
    free(sp_list);
    free(rem_a); free(rem_b);

    mpz_clear(Y_res); mpz_clear(t1); mpz_clear(t2);
    mpz_clear(ap_tmp); mpz_clear(inv_ap);
    mpz_clear(I_A); mpz_clear(I_B); mpz_clear(A_p); mpz_clear(B_p);
    mpz_clear(rat_N); mpz_clear(red_N_num); mpz_clear(red_N_den);
    mpz_clear(G00); mpz_clear(G01); mpz_clear(G11);
    mpz_clear(pair_N); mpz_clear(c_d); mpz_clear(B_h); mpz_clear(C_h);
    mpz_clear(df_hat0); mpz_clear(df_hat1); mpz_clear(Delta_fh);
    mpz_clear(m_hat); mpz_clear(tmp);
    return hrc;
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
    mpz_t N, m_root, f_coeffs[6], Y;
    mpz_init(N); mpz_init(m_root); mpz_init(Y);
    for (int i = 0; i < 6; ++i) mpz_init(f_coeffs[i]);
    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_set_str(m_root, m_hex, 16) != 0) {
        mpz_clear(N); mpz_clear(m_root); mpz_clear(Y);
        for (int i = 0; i < 6; ++i) mpz_clear(f_coeffs[i]);
        return -2;
    }
    for (int i = 0; i <= deg && i < 6; ++i) {
        if (mpz_set_str(f_coeffs[i], f_hex_coeffs[i], 16) != 0) {
            mpz_clear(N); mpz_clear(m_root); mpz_clear(Y);
            for (int j = 0; j < 6; ++j) mpz_clear(f_coeffs[j]);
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
    for (int i = 0; i < 6; ++i) mpz_clear(f_coeffs[i]);
    return rc;
}

/* Sqrt ablation hook returning [hensel_ms, mont_ms, hensel_peak_bits, mont_peak_bits, match_ok] */
int gnfs_sqrt_bench_c(
    const char *n_hex,
    int deg,
    const char **f_hex_coeffs,
    const char *m_hex,
    int n_pairs,
    const int64_t *a_arr,
    const int64_t *b_arr,
    int b_alg_hint,
    double *out_stats
) {
    mpz_t N, m_root, f_coeffs[6], Y_h, Y_m, lhs, rhs;
    mpz_init(N); mpz_init(m_root); mpz_init(Y_h); mpz_init(Y_m); mpz_init(lhs); mpz_init(rhs);
    for (int i = 0; i < 6; ++i) mpz_init(f_coeffs[i]);
    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_set_str(m_root, m_hex, 16) != 0) {
        mpz_clear(N); mpz_clear(m_root); mpz_clear(Y_h); mpz_clear(Y_m); mpz_clear(lhs); mpz_clear(rhs);
        for (int i = 0; i < 6; ++i) mpz_clear(f_coeffs[i]);
        return -2;
    }
    for (int i = 0; i <= deg && i < 6; ++i) {
        if (mpz_set_str(f_coeffs[i], f_hex_coeffs[i], 16) != 0) {
            mpz_clear(N); mpz_clear(m_root); mpz_clear(Y_h); mpz_clear(Y_m); mpz_clear(lhs); mpz_clear(rhs);
            for (int j = 0; j < 6; ++j) mpz_clear(f_coeffs[j]);
            return -2;
        }
    }

    int h_peak = 0, m_peak = 0;
    double th0 = omp_get_wtime();
    int rc_h = gnfs_hensel_core_c(N, deg, f_coeffs, m_root, n_pairs, a_arr, b_arr, NULL, 0, -1.0, b_alg_hint, Y_h, &h_peak);
    double h_ms = (omp_get_wtime() - th0) * 1000.0;

    int rc_m = 0;
    double m_ms = 0.0;
    int match_ok = 0;
    if (deg == 2 && rc_h == 1) {
        double tm0 = omp_get_wtime();
        rc_m = gnfs_montgomery_sqrt_c(N, f_coeffs, m_root, n_pairs, a_arr, b_arr, b_alg_hint, Y_m, &m_peak);
        m_ms = (omp_get_wtime() - tm0) * 1000.0;
        if (rc_m == 1) {
            mpz_mul(lhs, Y_h, Y_h); mpz_mod(lhs, lhs, N);
            mpz_mul(rhs, Y_m, Y_m); mpz_mod(rhs, rhs, N);
            match_ok = (mpz_cmp(lhs, rhs) == 0);
        }
    }

    if (out_stats) {
        out_stats[0] = h_ms;
        out_stats[1] = m_ms;
        out_stats[2] = (double)h_peak;
        out_stats[3] = (double)m_peak;
        out_stats[4] = (double)match_ok;
    }

    mpz_clear(N); mpz_clear(m_root); mpz_clear(Y_h); mpz_clear(Y_m); mpz_clear(lhs); mpz_clear(rhs);
    for (int i = 0; i < 6; ++i) mpz_clear(f_coeffs[i]);
    return (rc_h == 1) ? 1 : 0;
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
    uint64_t cd_q;  /* c_d mod q */
} QuadChar;

typedef struct {
    int deg;
    mpz_t coeffs[6];
    mpz_t c_d;       /* signed leading coeff (for deg >= 2 also used in norm) */
    uint64_t cd_abs_bits;
    int r1;
    double real_roots[5];
    double dcoeffs[6];
    int dcoeffs_shift;

    int B_bound;
    uint64_t lp1_bound;
    uint64_t lp2_bound;

    FBItem *small_fb;
    int n_small;
    FBItem *sieve_fb;
    uint8_t *sieve_logp;
    uint32_t *sieve_p;
    uint32_t *sieve_r;
    uint32_t *sieve_inv32;
    uint32_t *sieve_maxq32;
    uint64_t *sieve_mu64;
    int32_t *sieve_col;
    int n_sieve;
    int n_fb_cols;
    double skip_bits;

    int can_eval_128;
    int c_max_bits;
    __int128 c0_128;
    __int128 c1_128;

    int sign_col_base;
    int fb_col_base;
    int char_col_base;
    int n_chars;
    QuadChar chars[64];
    double log2_abs_max_hint;
} GNFSSide;

static int mpz_to_i128(const mpz_t z, __int128 *out) {
    int sgn = mpz_sgn(z);
    if (sgn == 0) {
        *out = 0;
        return 1;
    }
    if (mpz_sizeinbase(z, 2) > 125) return 0;
    uint64_t words[2] = {0ULL, 0ULL};
    size_t count = 0;
    mpz_export(words, &count, -1, sizeof(uint64_t), 0, 0, z);
    __uint128_t mag = (((__uint128_t)words[1]) << 64) | (__uint128_t)words[0];
    *out = (sgn < 0) ? -(__int128)mag : (__int128)mag;
    return 1;
}

static void side_clear(GNFSSide *s) {
    for (int i = 0; i < 6; ++i) mpz_clear(s->coeffs[i]);
    mpz_clear(s->c_d);
    free(s->small_fb);
    free(s->sieve_fb);
    free(s->sieve_logp);
    free(s->sieve_p);
    free(s->sieve_r);
    free(s->sieve_inv32);
    free(s->sieve_maxq32);
    free(s->sieve_mu64);
    free(s->sieve_col);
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
    int max_e = 0;
    for (int i = 0; i < 6; ++i) {
        if (i <= deg) {
            mpz_init_set(s->coeffs[i], coeffs[i]);
            int eb = (int)mpz_sizeinbase(coeffs[i], 2);
            if (eb > max_e) max_e = eb;
        } else {
            mpz_init(s->coeffs[i]);
        }
    }
    mpz_init_set(s->c_d, s->coeffs[deg]);
    if (deg >= 2 && mpz_sgn(s->c_d) < 0) {
        /* Normalize sign of polynomial f -> -f if leading coeff negative */
        for (int i = 0; i <= deg; ++i) mpz_neg(s->coeffs[i], s->coeffs[i]);
        mpz_set(s->c_d, s->coeffs[deg]);
    }
    s->dcoeffs_shift = (max_e > 400) ? (max_e - 400) : 0;
    mpz_t tsh;
    mpz_init(tsh);
    for (int i = 0; i <= deg && i < 6; ++i) {
        if (s->dcoeffs_shift > 0) {
            mpz_tdiv_q_2exp(tsh, s->coeffs[i], (mp_bitcnt_t)s->dcoeffs_shift);
            s->dcoeffs[i] = mpz_get_d(tsh);
        } else {
            s->dcoeffs[i] = mpz_get_d(s->coeffs[i]);
        }
    }
    mpz_clear(tsh);
    s->B_bound = B_bound;
    s->r1 = find_real_roots_approx(s->coeffs, deg, s->real_roots);

    s->can_eval_128 = 0;
    s->c_max_bits = max_e;
    s->c0_128 = 0;
    s->c1_128 = 0;
    if (deg == 1 && max_e <= 92) {
        if (mpz_to_i128(s->coeffs[0], &s->c0_128) && mpz_to_i128(s->coeffs[1], &s->c1_128)) {
            s->can_eval_128 = 1;
        }
    }

    s->sign_col_base = col_offset;
    int n_sign_cols = (deg == 1) ? 1 : s->r1;
    s->fb_col_base = col_offset + n_sign_cols;

    /* Count max capacity */
    int cap_fb = (n_all_primes * (deg + 1)) + 32;
    s->small_fb = (FBItem *)malloc((size_t)cap_fb * sizeof(FBItem));
    s->sieve_fb = (FBItem *)malloc((size_t)cap_fb * sizeof(FBItem));
    s->sieve_logp = (uint8_t *)malloc((size_t)cap_fb * sizeof(uint8_t));
    s->sieve_p = (uint32_t *)malloc((size_t)cap_fb * sizeof(uint32_t));
    s->sieve_r = (uint32_t *)malloc((size_t)cap_fb * sizeof(uint32_t));
    s->sieve_inv32 = (uint32_t *)malloc((size_t)cap_fb * sizeof(uint32_t));
    s->sieve_maxq32 = (uint32_t *)malloc((size_t)cap_fb * sizeof(uint32_t));
    s->sieve_mu64 = (uint64_t *)malloc((size_t)cap_fb * sizeof(uint64_t));
    s->sieve_col = (int32_t *)malloc((size_t)cap_fb * sizeof(int32_t));
    if (!s->small_fb || !s->sieve_fb || !s->sieve_logp || !s->sieve_p || !s->sieve_r || !s->sieve_inv32 || !s->sieve_maxq32 || !s->sieve_mu64 || !s->sieve_col) return -1;

    int fb_cid = 0;
    s->skip_bits = 0.6;
    uint32_t max_p = 2U;

    for (int pi = 0; pi < n_all_primes; ++pi) {
        uint32_t p = all_primes[pi];
        if ((int)p > B_bound) break;
        max_p = p;
        uint8_t lp = (uint8_t)fmax(1.0, llround(log2((double)p)));
        uint64_t rec = (1ULL << 42) / (uint64_t)p;
        uint32_t inv32 = p;
        for (int nt = 0; nt < 4; ++nt) inv32 *= 2U - p * inv32;
        uint32_t maxq32 = UINT32_MAX / p;
        uint64_t mu64 = (uint64_t)(((__uint128_t)1 << 64) / (uint64_t)p);

        int is_proj = (mpz_divisible_ui_p(s->c_d, p) != 0);
        uint64_t roots[6];
        int nr = poly_roots_mod_p_u64(s->coeffs, deg, p, roots);

        for (int ri = 0; ri < nr; ++ri) {
            FBItem it = {p, (uint32_t)roots[ri], lp, rec, s->fb_col_base + fb_cid};
            ++fb_cid;
            if ((int)p < skip_cut) {
                s->small_fb[s->n_small++] = it;
                s->skip_bits += log2((double)p) / (double)(p + 1U);
            } else {
                int idx = s->n_sieve++;
                s->sieve_logp[idx] = lp;
                s->sieve_p[idx] = p;
                s->sieve_r[idx] = it.r;
                s->sieve_inv32[idx] = inv32;
                s->sieve_maxq32[idx] = maxq32;
                s->sieve_mu64[idx] = mu64;
                s->sieve_col[idx] = it.col_id;
                s->sieve_fb[idx] = it;
            }
        }
        if (is_proj) {
            FBItem it = {p, p, lp, rec, s->fb_col_base + fb_cid};
            ++fb_cid;
            if ((int)p < skip_cut) {
                s->small_fb[s->n_small++] = it;
                s->skip_bits += log2((double)p) / (double)(p + 1U);
            } else {
                int idx = s->n_sieve++;
                s->sieve_logp[idx] = lp;
                s->sieve_p[idx] = p;
                s->sieve_r[idx] = it.r;
                s->sieve_inv32[idx] = inv32;
                s->sieve_maxq32[idx] = maxq32;
                s->sieve_mu64[idx] = mu64;
                s->sieve_col[idx] = it.col_id;
                s->sieve_fb[idx] = it;
            }
        }
    }
    s->n_fb_cols = fb_cid;

    uint64_t B_eff = (uint64_t)max_p;
    uint64_t b2 = B_eff * B_eff;
    if (B_eff < 4000ULL) {
        s->lp1_bound = (deg == 1) ? (B_eff * 16ULL) : (B_eff * 12ULL);
        if (s->lp1_bound >= b2 && b2 > B_eff + 10ULL) s->lp1_bound = b2 - 1ULL;
        if (s->lp1_bound < B_eff) s->lp1_bound = B_eff;
        s->lp2_bound = use_2lp ? (b2 * 24ULL) : s->lp1_bound;
        if (s->lp1_bound <= (1ULL << 30) && s->lp2_bound > s->lp1_bound * s->lp1_bound) {
            s->lp2_bound = s->lp1_bound * s->lp1_bound;
        }
    } else {
        uint64_t mult;
        uint64_t lp1_cap;
        int lp2_bits;
        if (B_eff >= 5200000ULL) {
            mult = 18ULL;
            lp1_cap = 110000000ULL;
            lp2_bits = 54;
        } else if (B_eff >= 3600000ULL) {
            mult = 18ULL;
            lp1_cap = 80000000ULL;
            lp2_bits = 53;
        } else if (B_eff >= 2400000ULL) {
            mult = 16ULL;
            lp1_cap = 48000000ULL;
            lp2_bits = 52;
        } else if (B_eff >= 1900000ULL) {
            mult = 20ULL;
            lp1_cap = 40000000ULL;
            lp2_bits = 51;
        } else if (B_eff >= 1050000ULL) {
            mult = 25ULL;
            lp1_cap = 28000000ULL;
            lp2_bits = 50;
        } else if (B_eff >= 840000ULL) {
            mult = 24ULL;
            lp1_cap = 22000000ULL;
            lp2_bits = 49;
        } else if (B_eff >= 740000ULL) {
            mult = 19ULL;
            lp1_cap = 15000000ULL;
            lp2_bits = 48;
        } else if (B_eff >= 600000ULL) {
            mult = 22ULL;
            lp1_cap = 14000000ULL;
            lp2_bits = 48;
        } else if (B_eff >= 520000ULL) {
            mult = 18ULL;
            lp1_cap = 11000000ULL;
            lp2_bits = 47;
        } else if (B_eff >= 470000ULL) {
            mult = 16ULL;
            lp1_cap = 8000000ULL;
            lp2_bits = 46;
        } else if (B_eff >= 410000ULL) {
            mult = 15ULL;
            lp1_cap = 6800000ULL;
            lp2_bits = 45;
        } else if (B_eff >= 355000ULL) {
            mult = 16ULL;
            lp1_cap = 5200000ULL;
            lp2_bits = 44;
        } else if (B_eff >= 310000ULL) {
            mult = 14ULL;
            lp1_cap = 4200000ULL;
            lp2_bits = 43;
        } else if (B_eff >= 260000ULL) {
            mult = 14ULL;
            lp1_cap = 3600000ULL;
            lp2_bits = 43;
        } else if (B_eff >= 150000ULL) {
            mult = 10ULL;
            lp1_cap = 2600000ULL;
            lp2_bits = 42;
        } else if (B_eff >= 40000ULL) {
            mult = 14ULL;
            lp1_cap = (1ULL << 23);
            lp2_bits = 42;
        } else if (B_eff >= 16000ULL) {
            mult = 18ULL;
            lp1_cap = (1ULL << 23);
            lp2_bits = 42;
        } else {
            mult = 24ULL;
            lp1_cap = (1ULL << 23);
            lp2_bits = 42;
        }
        s->lp1_bound = B_eff * mult;
        if (s->lp1_bound > lp1_cap) s->lp1_bound = lp1_cap;
        if (s->lp1_bound < B_eff * 2ULL) s->lp1_bound = B_eff * 2ULL;
        s->lp2_bound = use_2lp ? (s->lp1_bound * s->lp1_bound) : s->lp1_bound;
        uint64_t lp2_cap = (lp2_bits >= 60) ? (1ULL << 60) : (1ULL << lp2_bits);
        if (s->lp2_bound > lp2_cap) s->lp2_bound = lp2_cap;
    }

    s->char_col_base = s->fb_col_base + s->n_fb_cols;
    s->n_chars = 0;

    if (deg >= 2) {
        /* 24 unramified quadratic character pairs (q, r_hat) -> 2^-24 spurious square rate */
        mpz_t df[5];
        for (int j = 1; j <= deg; ++j) {
            mpz_init(df[j - 1]);
            mpz_mul_ui(df[j - 1], s->coeffs[j], (unsigned long)j);
        }
        uint64_t q = (B_bound >= 500000) ? 2146435073ULL
                   : ((B_bound >= 8000) ? ((uint64_t)B_bound * 32ULL + 500001ULL) : 50021ULL);
        if ((q & 1ULL) == 0ULL) ++q;
        while (s->n_chars < 24 && q < (1ULL << 31)) {
            if (gnfs_mr64(q) && !mpz_divisible_ui_p(s->c_d, q)) {
                uint64_t roots[6];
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
                    s->chars[s->n_chars].cd_q = cd_q;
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
    uint8_t n_lp;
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

static int finalize_side_cofactor_and_chars(
    const GNFSSide *side, int side_idx, int64_t a, int64_t b,
    uint64_t rem64, uint64_t special_q, int use_2lp,
    int32_t **col_buf, int32_t *n_cols, int32_t *col_cap,
    LPEntry *lp_out, int *n_lp_out, uint8_t *is_full_side
);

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
    if (rem64 > side->lp1_bound && (!use_2lp || gnfs_mr64(rem64))) return 0;

    return finalize_side_cofactor_and_chars(
        side, side_idx, a, b, rem64, special_q, use_2lp,
        col_buf, n_cols, col_cap, lp_out, n_lp_out, is_full_side
    );
}

static int finalize_side_cofactor_and_chars(
    const GNFSSide *side,
    int side_idx,
    int64_t a,
    int64_t b,
    uint64_t rem64,
    uint64_t special_q,
    int use_2lp,
    int32_t **col_buf,
    int32_t *n_cols,
    int32_t *col_cap,
    LPEntry *lp_out,
    int *n_lp_out,
    uint8_t *is_full_side
) {
    uint64_t b2 = (uint64_t)side->B_bound * (uint64_t)side->B_bound;
    int brent_iters = (rem64 < (1ULL << 34)) ? 400 : ((rem64 < (1ULL << 42)) ? 1600 : 3200);
    if (rem64 > 1ULL) {
        *is_full_side = 0;
        if (rem64 <= (uint64_t)side->B_bound) {
            return 0;
        } else if (rem64 <= side->lp1_bound) {
            if (!(rem64 < b2 || gnfs_mr64(rem64))) {
                if (!use_2lp) return 0;
                uint64_t sp = gnfs_brent64_mont(rem64, brent_iters);
                if (sp <= 1ULL || sp >= rem64) return 0;
                uint64_t q1 = sp, q2 = rem64 / sp;
                if (q1 <= (uint64_t)side->B_bound || q2 <= (uint64_t)side->B_bound) return 0;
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
            } else {
                if (rem64 == special_q) return 0;
                uint64_t bm = (uint64_t)(b % (int64_t)rem64);
                uint64_t rq = (bm == 0ULL) ? rem64 : gnfs_mulmod64((uint64_t)((a % (int64_t)rem64 + (int64_t)rem64) % (int64_t)rem64), gnfs_invmod_p(bm, rem64), rem64);
                lp_out[(*n_lp_out)++] = (LPEntry){side_idx, rem64, rq};
            }
        } else {
            if (!use_2lp) return 0;
            uint64_t sp = gnfs_brent64_mont(rem64, brent_iters);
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
            uint64_t cd_q = side->chars[ci].cd_q;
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

static inline int td_strip_prime(
    int *in_u64,
    int *in_128,
    uint64_t *rem64,
    __uint128_t *mag128,
    mpz_t val_z,
    uint32_t p,
    int32_t col_id,
    int32_t **col_buf,
    int32_t *n_cols,
    int32_t *col_cap
) {
    if (*in_u64) {
        uint64_t v = *rem64;
        if (v % (uint64_t)p == 0ULL) {
            int cnt = 0;
            do { v /= (uint64_t)p; ++cnt; } while (v % (uint64_t)p == 0ULL);
            *rem64 = v;
            if ((cnt & 1) && col_id >= 0) {
                if (append_col(col_buf, n_cols, col_cap, col_id) != 0) return -1;
            }
        }
        return 0;
    }
    if (*in_128) {
        __uint128_t m = *mag128;
        if (m % (__uint128_t)p == 0) {
            int cnt = 0;
            do { m /= (__uint128_t)p; ++cnt; } while (m % (__uint128_t)p == 0);
            *mag128 = m;
            if ((cnt & 1) && col_id >= 0) {
                if (append_col(col_buf, n_cols, col_cap, col_id) != 0) return -1;
            }
            if ((m >> 62) == 0) {
                *rem64 = (uint64_t)m;
                *in_u64 = 1;
            }
        }
        return 0;
    }
    if (mpz_divisible_ui_p(val_z, p)) {
        int cnt = 0;
        do { mpz_divexact_ui(val_z, val_z, p); ++cnt; } while (mpz_divisible_ui_p(val_z, p));
        if ((cnt & 1) && col_id >= 0) {
            if (append_col(col_buf, n_cols, col_cap, col_id) != 0) return -1;
        }
        size_t nb = mpz_sizeinbase(val_z, 2);
        if (nb <= 62) {
            *rem64 = (uint64_t)mpz_get_ui(val_z);
            *in_u64 = 1;
        } else if (nb <= 125) {
            uint64_t words[2] = {0ULL, 0ULL};
            size_t count = 0;
            mpz_export(words, &count, -1, sizeof(uint64_t), 0, 0, val_z);
            *mag128 = (((__uint128_t)words[1]) << 64) | (__uint128_t)words[0];
            *in_128 = 1;
        }
    }
    return 0;
}

/* Bucket-assisted Phase A trial division (no Pollard-Rho; defers cofactor split until both sides pass) */
static int trial_divide_side_bucket_phase_a(
    const GNFSSide *side,
    int side_idx,
    int64_t a,
    int64_t b,
    int64_t j,
    int32_t x,
    int32_t jr,
    int32_t R_ROWS,
    const int32_t *rhop,
    const int32_t *off_reg_start,
    uint64_t special_q,
    uint64_t special_rq,
    int split_idx,
    int bucket_end,
    const int32_t *always_hits,
    int n_always,
    const int32_t *divj_hits,
    int n_divj,
    const int32_t *hit_idxs,
    int n_hits,
    int hit_overflow,
    mpz_t val_z,
    mpz_t tmp1,
    mpz_t tmp2,
    int use_2lp,
    int32_t **col_buf,
    int32_t *n_cols,
    int32_t *col_cap,
    LPEntry *lp_out,
    int *n_lp_out,
    uint8_t *is_full_side,
    uint64_t *rem64_out
) {
    *n_lp_out = 0;
    *is_full_side = 1;

    uint64_t rem64 = 0ULL;
    __uint128_t mag128 = 0;
    int in_u64 = 0;
    int in_128 = 0;

    int64_t aa = (a < 0) ? -a : a;
    uint64_t ab_u = (uint64_t)aa | (uint64_t)(b > 0 ? b : -b);
    int ab_bits = (ab_u == 0ULL) ? 1 : (64 - __builtin_clzll(ab_u));

    if (side->can_eval_128 && (side->c_max_bits + ab_bits <= 123)) {
        __int128 v128 = side->c1_128 * (__int128)a + side->c0_128 * (__int128)b;
        if (v128 == 0) return 0;
        if (v128 < 0) {
            if (append_col(col_buf, n_cols, col_cap, side->sign_col_base) != 0) return -1;
            mag128 = (__uint128_t)(-v128);
        } else {
            mag128 = (__uint128_t)v128;
        }
        in_128 = 1;
        if ((mag128 >> 62) == 0) {
            rem64 = (uint64_t)mag128;
            in_u64 = 1;
        }
    } else {
        eval_homog_mpz(side->coeffs, side->deg, a, b, val_z, tmp1, tmp2);
        if (mpz_sgn(val_z) == 0) return 0;

        if (side->deg == 1) {
            if (mpz_sgn(val_z) < 0) {
                if (append_col(col_buf, n_cols, col_cap, side->sign_col_base) != 0) return -1;
            }
        } else {
            double ratio = (double)a / (double)b;
            for (int k = 0; k < side->r1; ++k) {
                if (ratio < side->real_roots[k]) {
                    if (append_col(col_buf, n_cols, col_cap, side->sign_col_base + k) != 0) return -1;
                }
            }
        }

        mpz_abs(val_z, val_z);
        size_t nb = mpz_sizeinbase(val_z, 2);
        if (nb <= 62) {
            rem64 = (uint64_t)mpz_get_ui(val_z);
            in_u64 = 1;
        } else if (nb <= 125) {
            uint64_t words[2] = {0ULL, 0ULL};
            size_t count = 0;
            mpz_export(words, &count, -1, sizeof(uint64_t), 0, 0, val_z);
            mag128 = (((__uint128_t)words[1]) << 64) | (__uint128_t)words[0];
            in_128 = 1;
        }
    }

    if (special_q > 1ULL) {
        int sq_cnt = 0;
        if (in_u64) {
            if (rem64 % special_q != 0ULL) return 0;
            do { rem64 /= special_q; ++sq_cnt; } while (rem64 % special_q == 0ULL);
        } else if (in_128) {
            if (mag128 % (__uint128_t)special_q != 0) return 0;
            do { mag128 /= (__uint128_t)special_q; ++sq_cnt; } while (mag128 % (__uint128_t)special_q == 0);
            if ((mag128 >> 62) == 0) { rem64 = (uint64_t)mag128; in_u64 = 1; }
        } else {
            if (!mpz_divisible_ui_p(val_z, (unsigned long)special_q)) return 0;
            do {
                mpz_divexact_ui(val_z, val_z, (unsigned long)special_q);
                ++sq_cnt;
            } while (mpz_divisible_ui_p(val_z, (unsigned long)special_q));
            size_t nb = mpz_sizeinbase(val_z, 2);
            if (nb <= 62) {
                rem64 = (uint64_t)mpz_get_ui(val_z);
                in_u64 = 1;
            } else if (nb <= 125) {
                uint64_t words[2] = {0ULL, 0ULL};
                size_t count = 0;
                mpz_export(words, &count, -1, sizeof(uint64_t), 0, 0, val_z);
                mag128 = (((__uint128_t)words[1]) << 64) | (__uint128_t)words[0];
                in_128 = 1;
            }
        }
        if (sq_cnt & 1) {
            lp_out[(*n_lp_out)++] = (LPEntry){side_idx, special_q, special_rq};
            *is_full_side = 0;
        }
    }

    if (in_u64 && rem64 == 1ULL) {
        *rem64_out = 1ULL;
        return 1;
    }

    /* Tier 2 (p >= W) first: strip known bucket hits immediately to collapse bit-width into u128/u64 */
    const uint32_t *sp_p = side->sieve_p;
    const uint32_t *sp_inv = side->sieve_inv32;
    const uint32_t *sp_maxq = side->sieve_maxq32;
    const int32_t *sp_col = side->sieve_col;

    if (!hit_overflow) {
        for (int hi = 0; hi < n_always; ++hi) {
            if (in_u64 && rem64 == 1ULL) { *rem64_out = 1ULL; return 1; }
            int idx = always_hits[hi];
            if (td_strip_prime(&in_u64, &in_128, &rem64, &mag128, val_z, sp_p[idx], sp_col[idx], col_buf, n_cols, col_cap) != 0) return -1;
        }
        for (int hi = 0; hi < n_divj; ++hi) {
            if (in_u64 && rem64 == 1ULL) { *rem64_out = 1ULL; return 1; }
            int idx = divj_hits[hi];
            uint32_t p = sp_p[idx];
            if ((uint32_t)((uint32_t)j * sp_inv[idx]) > sp_maxq[idx]) continue;
            if (td_strip_prime(&in_u64, &in_128, &rem64, &mag128, val_z, p, sp_col[idx], col_buf, n_cols, col_cap) != 0) return -1;
        }
        for (int hi = 0; hi < n_hits; ++hi) {
            if (in_u64 && rem64 == 1ULL) { *rem64_out = 1ULL; return 1; }
            int idx = hit_idxs[hi];
            if (td_strip_prime(&in_u64, &in_128, &rem64, &mag128, val_z, sp_p[idx], sp_col[idx], col_buf, n_cols, col_cap) != 0) return -1;
        }
    }

    if (in_u64 && rem64 == 1ULL) {
        *rem64_out = 1ULL;
        return 1;
    }

    /* Small primes (p < skip_cut = 13) */
    for (int i = 0; i < side->n_small; ++i) {
        if (in_u64 && rem64 == 1ULL) { *rem64_out = 1ULL; return 1; }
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
        if (td_strip_prime(&in_u64, &in_128, &rem64, &mag128, val_z, p, it->col_id, col_buf, n_cols, col_cap) != 0) return -1;
    }

    if (in_u64 && rem64 == 1ULL) {
        *rem64_out = 1ULL;
        return 1;
    }

    /* Tier 1 (skip_cut <= p < W): zero-division Granlund-Montgomery OR zero-modinv Barrett fast-TD */
    uint64_t b_bound = (uint64_t)side->B_bound;
    if (rhop != NULL) {
        uint32_t ux = (uint32_t)x;
        uint32_t ujr = (uint32_t)jr;
        uint32_t uR = (uint32_t)R_ROWS;
        uint32_t uj = (uint32_t)j;
        for (int i = 0; i < split_idx; ++i) {
            if (in_u64) {
                if (rem64 == 1ULL) { *rem64_out = 1ULL; return 1; }
                uint32_t p = sp_p[i];
                if (rem64 > b_bound && rem64 < (uint64_t)p * (uint64_t)p) {
                    *rem64_out = rem64;
                    return (rem64 <= side->lp1_bound) ? 1 : 0;
                }
                int32_t rh = rhop[i];
                if (rh >= 0) {
                    uint32_t u = ux + uR * p - (uint32_t)off_reg_start[i] - ujr * (uint32_t)rh;
                    if ((uint32_t)(u * sp_inv[i]) > sp_maxq[i]) continue;
                } else if (rh == -3) {
                    if ((uint32_t)(uj * sp_inv[i]) > sp_maxq[i]) continue;
                } else if (rh != -2) {
                    continue;
                }
                if (rem64 % (uint64_t)p == 0ULL) {
                    int cnt = 0;
                    do { rem64 /= (uint64_t)p; ++cnt; } while (rem64 % (uint64_t)p == 0ULL);
                    if (cnt & 1) {
                        if (append_col(col_buf, n_cols, col_cap, sp_col[i]) != 0) return -1;
                    }
                }
            } else {
                uint32_t p = sp_p[i];
                int32_t rh = rhop[i];
                if (rh >= 0) {
                    uint32_t u = ux + uR * p - (uint32_t)off_reg_start[i] - ujr * (uint32_t)rh;
                    if ((uint32_t)(u * sp_inv[i]) > sp_maxq[i]) continue;
                } else if (rh == -3) {
                    if ((uint32_t)(uj * sp_inv[i]) > sp_maxq[i]) continue;
                } else if (rh != -2) {
                    continue;
                }
                if (td_strip_prime(&in_u64, &in_128, &rem64, &mag128, val_z, p, sp_col[i], col_buf, n_cols, col_cap) != 0) return -1;
            }
        }
    } else {
        const uint32_t *sp_r = side->sieve_r;
        const uint64_t *sp_mu = side->sieve_mu64;
        int64_t bb_abs = (b < 0) ? -b : b;
        int safe_ab = ((uint64_t)bb_abs < (1ULL << 46) && (uint64_t)aa < (1ULL << 61));
        for (int i = 0; i < split_idx; ++i) {
            if (in_u64) {
                if (rem64 == 1ULL) { *rem64_out = 1ULL; return 1; }
                uint32_t p = sp_p[i];
                if (rem64 > b_bound && rem64 < (uint64_t)p * (uint64_t)p) {
                    *rem64_out = rem64;
                    return (rem64 <= side->lp1_bound) ? 1 : 0;
                }
                uint64_t mu = sp_mu[i];
                if (barrett_mod_u64(rem64, p, mu) != 0U) continue;
                uint32_t r = sp_r[i];
                if (r == p) {
                    if (barrett_mod_s64(b, p, mu) != 0U) continue;
                } else if (safe_ab) {
                    if (barrett_mod_s64(a - (int64_t)r * b, p, mu) != 0U) continue;
                } else {
                    uint32_t am = barrett_mod_s64(a, p, mu);
                    uint32_t bm = barrett_mod_s64(b, p, mu);
                    if (am != (uint32_t)(((uint64_t)r * (uint64_t)bm) % (uint64_t)p)) continue;
                }
                int cnt = 0;
                do { rem64 /= (uint64_t)p; ++cnt; } while (rem64 % (uint64_t)p == 0ULL);
                if (cnt & 1) {
                    if (append_col(col_buf, n_cols, col_cap, sp_col[i]) != 0) return -1;
                }
            } else {
                uint32_t p = sp_p[i];
                uint32_t r = sp_r[i];
                uint64_t mu = sp_mu[i];
                if (r == p) {
                    if (barrett_mod_s64(b, p, mu) != 0U) continue;
                } else if (safe_ab) {
                    if (barrett_mod_s64(a - (int64_t)r * b, p, mu) != 0U) continue;
                } else {
                    uint32_t am = barrett_mod_s64(a, p, mu);
                    uint32_t bm = barrett_mod_s64(b, p, mu);
                    if (am != (uint32_t)(((uint64_t)r * (uint64_t)bm) % (uint64_t)p)) continue;
                }
                if (td_strip_prime(&in_u64, &in_128, &rem64, &mag128, val_z, p, sp_col[i], col_buf, n_cols, col_cap) != 0) return -1;
            }
        }
    }

    int rem_start = hit_overflow ? split_idx : bucket_end;
    for (int i = rem_start; i < side->n_sieve; ++i) {
        if (in_u64 && rem64 == 1ULL) break;
        const FBItem *it = &side->sieve_fb[i];
        uint32_t p = it->p;
        if (in_u64 && rem64 > b_bound && rem64 < (uint64_t)p * (uint64_t)p) break;
        int64_t bm = b % (int64_t)p;
        if (it->r == p) {
            if (bm != 0) continue;
        } else {
            int64_t am = a % (int64_t)p;
            if (am < 0) am += (int64_t)p;
            if (((uint64_t)am) != (((uint64_t)it->r * (uint64_t)bm) % (uint64_t)p)) continue;
        }
        if (td_strip_prime(&in_u64, &in_128, &rem64, &mag128, val_z, p, it->col_id, col_buf, n_cols, col_cap) != 0) return -1;
    }

    if (!in_u64) return 0;
    if (rem64 > side->lp2_bound) return 0;
    uint64_t b2 = b_bound * b_bound;
    if (rem64 > side->lp1_bound && (!use_2lp || rem64 < b2 || gnfs_mr64(rem64))) return 0;
    *rem64_out = rem64;
    return 1;
}

typedef struct {
    int32_t *lp_deg;
    int32_t *lp_xor;
    int32_t *q;
    uint8_t *active;
    int cap_lp;
    int cap_rels;
} LPPeelScratch;

static void lp_peel_scratch_free(LPPeelScratch *sc) {
    if (!sc) return;
    free(sc->lp_deg);
    free(sc->lp_xor);
    free(sc->q);
    free(sc->active);
    memset(sc, 0, sizeof(*sc));
}

/* Estimate surviving excess after LP singleton peeling using reusable flat buffers. */
static int compute_lp_peel_excess_fast(
    const GNFSRel *rels,
    const int32_t (*rel_lps)[4],
    const uint8_t *rel_nlp,
    int n_rels,
    int n_fixed_rows,
    int n_lp_rows,
    LPPeelScratch *sc
) {
    if (n_rels <= n_fixed_rows) return -1000;
    int need_lp = (n_lp_rows > 0) ? n_lp_rows : 1;
    if (need_lp > sc->cap_lp) {
        int new_cap = (sc->cap_lp > 0) ? (sc->cap_lp * 2) : 65536;
        if (new_cap < need_lp) new_cap = need_lp;
        int32_t *nd = (int32_t *)realloc(sc->lp_deg, (size_t)new_cap * sizeof(int32_t));
        if (!nd) return -1000;
        sc->lp_deg = nd;
        int32_t *nx = (int32_t *)realloc(sc->lp_xor, (size_t)new_cap * sizeof(int32_t));
        if (!nx) return -1000;
        sc->lp_xor = nx;
        int32_t *nq = (int32_t *)realloc(sc->q, (size_t)new_cap * sizeof(int32_t));
        if (!nq) return -1000;
        sc->q = nq;
        sc->cap_lp = new_cap;
    }
    if (n_rels > sc->cap_rels) {
        int new_rcap = (sc->cap_rels > 0) ? (sc->cap_rels * 2) : 65536;
        if (new_rcap < n_rels) new_rcap = n_rels;
        uint8_t *na = (uint8_t *)realloc(sc->active, (size_t)new_rcap);
        if (!na) return -1000;
        sc->active = na;
        sc->cap_rels = new_rcap;
    }
    int32_t *lp_deg = sc->lp_deg;
    int32_t *lp_xor = sc->lp_xor;
    int32_t *q = sc->q;
    uint8_t *active = sc->active;
    if (n_lp_rows > 0) {
        memset(lp_deg, 0, (size_t)n_lp_rows * sizeof(int32_t));
        memset(lp_xor, 0, (size_t)n_lp_rows * sizeof(int32_t));
    }
    memset(active, 1, (size_t)n_rels);
    for (int r = 0; r < n_rels; ++r) {
        uint8_t nl = rel_nlp[r];
        if (nl == 0U) continue;
        if (nl <= 4U) {
            for (uint8_t k = 0U; k < nl; ++k) {
                int32_t lp = rel_lps[r][k];
                lp_deg[lp]++;
                lp_xor[lp] ^= r;
            }
        } else {
            int k0 = rels[r].n_cols - (int)nl;
            if (k0 < 0) k0 = 0;
            for (int k = k0; k < rels[r].n_cols; ++k) {
                int32_t c = rels[r].cols[k];
                if (c >= n_fixed_rows) {
                    int32_t lp = c - n_fixed_rows;
                    lp_deg[lp]++;
                    lp_xor[lp] ^= r;
                }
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
        uint8_t nl = rel_nlp[r];
        if (nl == 0U) continue;
        if (nl <= 4U) {
            for (uint8_t k = 0U; k < nl; ++k) {
                int32_t l2 = rel_lps[r][k];
                lp_deg[l2]--;
                lp_xor[l2] ^= r;
                if (lp_deg[l2] == 1) q[qt++] = l2;
            }
        } else {
            int k0 = rels[r].n_cols - (int)nl;
            if (k0 < 0) k0 = 0;
            for (int k = k0; k < rels[r].n_cols; ++k) {
                int32_t c = rels[r].cols[k];
                if (c >= n_fixed_rows) {
                    int32_t l2 = c - n_fixed_rows;
                    lp_deg[l2]--;
                    lp_xor[l2] ^= r;
                    if (lp_deg[l2] == 1) q[qt++] = l2;
                }
            }
        }
    }
    int act_lps = 0;
    for (int i = 0; i < n_lp_rows; ++i) if (lp_deg[i] > 0) ++act_lps;
    return act_rels - (n_fixed_rows + act_lps);
}

static const double GNFS_LOG2_MANT_LUT[64] = {
    0.011227255423254, 0.033423001537450, 0.055282435501190, 0.076815597050831,
    0.098032082960527, 0.118941072723507, 0.139551352398794, 0.159871336778389,
    0.179909090014934, 0.199672344836364, 0.219168520462162, 0.238404739325079,
    0.257387842692652, 0.276124405274238, 0.294620748891627, 0.312882955284355,
    0.330916878114617, 0.348728154231078, 0.366322214245816, 0.383704292474052,
    0.400879436282184, 0.417852514885898, 0.434628227636725, 0.451211111832329,
    0.467605550082997, 0.483815777264256, 0.499845887083205, 0.515699838284042,
    0.531381460516312, 0.546894459887637, 0.562242424221073, 0.577428828035749,
    0.592457037268080, 0.607330313749611, 0.622051819456376, 0.636624620543649,
    0.651051691178929, 0.665335917185176, 0.679480099505446, 0.693486957499325,
    0.707359132080883, 0.721099188707185, 0.734709620225838, 0.748192849589460,
    0.761551232444479, 0.774787059601173, 0.787902559391432, 0.800899899920305,
    0.813781191217037, 0.826548487290915, 0.839203788096944, 0.851749041416058,
    0.864186144654280, 0.876516946565000, 0.888743248898259, 0.900866807980749,
    0.912889336229962, 0.924812503605781, 0.936637939002571, 0.948367231584678,
    0.960001932068081, 0.971543553950772, 0.982993574694310, 0.994353436858858,
};

static inline double fast_log2_pos(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    int exp2 = (int)((u >> 52) & 0x7FFULL) - 1023;
    int mant6 = (int)((u >> 46) & 63ULL);
    return (double)exp2 + GNFS_LOG2_MANT_LUT[mant6];
}

/* Pure-double scaled Horner norm estimator (hot sieve replacement for GMP coeffs) */
static double estimate_max_log2_homog_fast(const GNFSSide *side, int64_t a0, int64_t a1, int64_t b0, int64_t b1) {
    int64_t as[3] = {a0, (a0 + a1) >> 1, a1};
    int64_t bs[3] = {b0, (b0 + b1) >> 1, b1};
    double mx = 1.0;
    int deg = side->deg;
    for (int i = 0; i < 3; ++i) {
        double ad = (double)as[i];
        double bd = (double)bs[i];
        double aad = fabs(ad), abd = fabs(bd);
        double sc = (aad > abd) ? aad : abd;
        if (sc < 1.0) continue;
        double inv_sc = 1.0 / sc;
        double u = ad * inv_sc;
        double w = bd * inv_sc;
        double wp = 1.0;
        double val = side->dcoeffs[deg];
        for (int k = deg - 1; k >= 0; --k) {
            wp *= w;
            val = val * u + side->dcoeffs[k] * wp;
        }
        double av = fabs(val);
        if (av > 1e-300) {
            double l2 = (double)side->dcoeffs_shift + (double)deg * fast_log2_pos(sc) + fast_log2_pos(av);
            if (l2 > mx) mx = l2;
        }
    }
    return mx;
}

/* Skewed 2D Gauss reduction of Special-Q basis: L_q = Z*(q, 0) + Z*(r_q, 1) minimizing a^2/S + b^2*S */
static void gauss_reduce_special_q_skewed(
    int64_t q,
    int64_t r_q,
    double skew,
    int64_t *u0,
    int64_t *v0,
    int64_t *u1,
    int64_t *v1
) {
    long double S = (skew > 1e-4) ? ((skew < 1e7) ? (long double)skew : 1e7L) : 1.0L;
    int64_t ax0 = q, ay0 = 0;
    int64_t ax1 = (r_q <= (q >> 1)) ? r_q : (r_q - q), ay1 = 1;
    for (int it = 0; it < 128; ++it) {
        long double w0 = ((long double)ax0 * (long double)ax0) / S + ((long double)ay0 * (long double)ay0) * S;
        long double w1 = ((long double)ax1 * (long double)ax1) / S + ((long double)ay1 * (long double)ay1) * S;
        if (w0 > w1) {
            int64_t tx = ax0, ty = ay0;
            ax0 = ax1; ay0 = ay1; ax1 = tx; ay1 = ty;
            long double tw = w0; w0 = w1; w1 = tw;
        }
        if (w0 <= 0.0L) break;
        long double dot = ((long double)ax0 * (long double)ax1) / S + ((long double)ay0 * (long double)ay1) * S;
        long double mu_ld = roundl(dot / w0);
        if (fabsl(mu_ld) > 2e9L) break;
        int64_t mu = (int64_t)mu_ld;
        if (mu == 0) break;
        int64_t nx = ax1 - mu * ax0;
        int64_t ny = ay1 - mu * ay0;
        long double w_new = ((long double)nx * (long double)nx) / S + ((long double)ny * (long double)ny) * S;
        if (w_new >= w1 * (1.0L - 1e-12L)) break;
        ax1 = nx;
        ay1 = ny;
        if (w_new >= w0 * (1.0L - 1e-12L)) break;
    }
    *u0 = ax0; *v0 = ay0; *u1 = ax1; *v1 = ay1;
}

/* Franke-Kleinjung 2D lattice basis reduction for sieve width W = 2*I_q (p >= W, 0 < rh < p) */
static void fk_compute_basis(
    int32_t p,
    int32_t rh,
    int32_t W,
    int32_t *a0_out,
    int32_t *b0_out,
    int32_t *a1_out,
    int32_t *b1_out
) {
    int32_t a0 = p, b0 = 0;
    int32_t a1 = rh - p, b1 = 1;
    while (a0 >= W || -a1 >= W) {
        if (a0 >= W && -a1 >= W) {
            if (a0 >= -a1) {
                int32_t q = a0 / (-a1);
                a0 += q * a1;
                b0 += q * b1;
            } else {
                int32_t q = (-a1) / a0;
                a1 += q * a0;
                b1 += q * b0;
            }
        } else if (a0 >= W) {
            int32_t k = (a0 - W) / (-a1) + 1;
            a0 += k * a1;
            b0 += k * b1;
            break;
        } else {
            int32_t k = ((-a1) - W) / a0 + 1;
            a1 += k * a0;
            b1 += k * b0;
            break;
        }
    }
    *a0_out = a0;
    *b0_out = b0;
    *a1_out = a1;
    *b1_out = b1;
}

/* Unit test hook verifying Franke-Kleinjung lattice enumeration parity vs brute-force */
int gnfs_test_fk_enum_c(
    int32_t p,
    int32_t rh,
    int32_t I_q,
    int32_t J_q,
    int32_t *out_x,
    int32_t *out_j,
    int32_t max_out
) {
    int32_t W = 2 * I_q;
    if (p < W || rh < 0 || rh >= p || I_q <= 0 || J_q <= 0) return -2;
    int cnt = 0;
    if (rh == 0) {
        for (int32_t j = 1; j <= J_q; ++j) {
            if (cnt >= max_out) return -1;
            out_x[cnt] = I_q;
            out_j[cnt] = j;
            ++cnt;
        }
        return cnt;
    }
    int32_t a0, b0, a1, b1;
    fk_compute_basis(p, rh, W, &a0, &b0, &a1, &b1);
    int32_t limA = W - a0, limB = -a1, a2 = a0 + a1, b2 = b0 + b1;
    int32_t x = I_q, j = 0;
    while (1) {
        if (x < limA) { x += a0; j += b0; }
        else if (x >= limB) { x += a1; j += b1; }
        else { x += a2; j += b2; }
        if (j > J_q) break;
        if (cnt >= max_out) return -1;
        out_x[cnt] = x;
        out_j[cnt] = j;
        ++cnt;
    }
    return cnt;
}

#ifdef __AVX2__
/* 8-wide Franke-Kleinjung 2D lattice basis reduction for odd p in [W, 2^23) and 0 < rh < p */
static inline void fk_avx2_8(
    const uint32_t *p_arr,
    const uint32_t *rh_arr,
    int32_t W,
    int32_t *a0_out,
    int32_t *b0_out,
    int32_t *a1_out,
    int32_t *b1_out
) {
    __m256i vx = _mm256_loadu_si256((const __m256i *)p_arr);
    __m256i vrh = _mm256_loadu_si256((const __m256i *)rh_arr);
    __m256i vy = _mm256_sub_epi32(vx, vrh);
    __m256i vb0 = _mm256_setzero_si256();
    __m256i vb1 = _mm256_set1_epi32(1);
    __m256i vW = _mm256_set1_epi32(W);
    __m256i vWm1 = _mm256_set1_epi32(W - 1);
    __m256i vone = _mm256_set1_epi32(1);
    __m256i vzero = _mm256_setzero_si256();

    for (int it = 0; it < 32; ++it) {
        __m256i both = _mm256_and_si256(_mm256_cmpgt_epi32(vx, vWm1), _mm256_cmpgt_epi32(vy, vWm1));
        if (_mm256_testz_si256(both, both)) break;
        __m256i xgey = _mm256_cmpgt_epi32(vx, _mm256_sub_epi32(vy, vone));
        __m256i m_x = _mm256_and_si256(both, xgey);
        __m256i m_y = _mm256_andnot_si256(xgey, both);
        __m256i num = _mm256_blendv_epi8(vy, vx, xgey);
        __m256i den = _mm256_max_epi32(_mm256_blendv_epi8(vx, vy, xgey), vone);
        __m256i vq = _mm256_cvttps_epi32(_mm256_div_ps(_mm256_cvtepi32_ps(num), _mm256_cvtepi32_ps(den)));
        __m256i vrem = _mm256_sub_epi32(num, _mm256_mullo_epi32(vq, den));
        __m256i neg_r = _mm256_cmpgt_epi32(vzero, vrem);
        vq = _mm256_add_epi32(vq, neg_r);
        vrem = _mm256_add_epi32(vrem, _mm256_and_si256(neg_r, den));
        __m256i ge_d = _mm256_cmpgt_epi32(vrem, _mm256_sub_epi32(den, vone));
        vq = _mm256_sub_epi32(vq, ge_d);
        vrem = _mm256_sub_epi32(vrem, _mm256_and_si256(ge_d, den));
        vx  = _mm256_blendv_epi8(vx, vrem, m_x);
        vy  = _mm256_blendv_epi8(vy, vrem, m_y);
        vb0 = _mm256_blendv_epi8(vb0, _mm256_add_epi32(vb0, _mm256_mullo_epi32(vq, vb1)), m_x);
        vb1 = _mm256_blendv_epi8(vb1, _mm256_add_epi32(vb1, _mm256_mullo_epi32(vq, vb0)), m_y);
    }
    __m256i xgeW = _mm256_cmpgt_epi32(vx, vWm1);
    __m256i ygeW = _mm256_cmpgt_epi32(vy, vWm1);
    __m256i anyW = _mm256_or_si256(xgeW, ygeW);
    if (!_mm256_testz_si256(anyW, anyW)) {
        __m256i num = _mm256_sub_epi32(_mm256_blendv_epi8(vy, vx, xgeW), vW);
        __m256i den = _mm256_max_epi32(_mm256_blendv_epi8(vx, vy, xgeW), vone);
        __m256i vq = _mm256_cvttps_epi32(_mm256_div_ps(_mm256_cvtepi32_ps(num), _mm256_cvtepi32_ps(den)));
        __m256i vrem = _mm256_sub_epi32(num, _mm256_mullo_epi32(vq, den));
        __m256i neg_r = _mm256_cmpgt_epi32(vzero, vrem);
        vq = _mm256_add_epi32(vq, neg_r);
        vrem = _mm256_add_epi32(vrem, _mm256_and_si256(neg_r, den));
        __m256i ge_d = _mm256_cmpgt_epi32(vrem, _mm256_sub_epi32(den, vone));
        vq = _mm256_sub_epi32(vq, ge_d);
        __m256i vk = _mm256_add_epi32(vq, vone);
        vx  = _mm256_blendv_epi8(vx,  _mm256_sub_epi32(vx, _mm256_mullo_epi32(vk, vy)), xgeW);
        vb0 = _mm256_blendv_epi8(vb0, _mm256_add_epi32(vb0, _mm256_mullo_epi32(vk, vb1)), xgeW);
        vy  = _mm256_blendv_epi8(vy,  _mm256_sub_epi32(vy, _mm256_mullo_epi32(vk, vx)), ygeW);
        vb1 = _mm256_blendv_epi8(vb1, _mm256_add_epi32(vb1, _mm256_mullo_epi32(vk, vb0)), ygeW);
    }
    _mm256_storeu_si256((__m256i *)a0_out, vx);
    _mm256_storeu_si256((__m256i *)b0_out, vb0);
    _mm256_storeu_si256((__m256i *)a1_out, _mm256_sub_epi32(vzero, vy));
    _mm256_storeu_si256((__m256i *)b1_out, vb1);
}
#else
static inline void fk_avx2_8(
    const uint32_t *p_arr,
    const uint32_t *rh_arr,
    int32_t W,
    int32_t *a0_out,
    int32_t *b0_out,
    int32_t *a1_out,
    int32_t *b1_out
) {
    for (int u = 0; u < 8; ++u) {
        fk_compute_basis((int32_t)p_arr[u], (int32_t)rh_arr[u], W, &a0_out[u], &b0_out[u], &a1_out[u], &b1_out[u]);
    }
}
#endif

/* Unit test hook verifying 8-wide AVX2 Bernstein-Yang safegcd rh = (negB * inv(Ap)) mod p */
int gnfs_test_safegcd_rh_c(
    int n,
    const uint32_t *p_arr,
    const uint32_t *ap_arr,
    const uint32_t *negb_arr,
    uint32_t *rh_out
) {
    if (n < 0 || !p_arr || !ap_arr || !negb_arr || !rh_out) return -1;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint32_t p8[8], ap8[8], nb8[8];
        int simd_ok = 1;
        for (int u = 0; u < 8; ++u) {
            uint32_t p32 = p_arr[i + u];
            uint32_t ap = (p32 > 0U) ? (ap_arr[i + u] % p32) : 0U;
            uint32_t nb = (p32 > 0U) ? (negb_arr[i + u] % p32) : 0U;
            p8[u] = p32;
            ap8[u] = ap;
            nb8[u] = nb;
            if ((p32 & 1U) == 0U || p32 < 3U || p32 >= (1U << 23) || ap == 0U) simd_ok = 0;
        }
        if (simd_ok) {
            avx2_safegcd_rh8(p8, ap8, nb8, rh_out + i);
        } else {
            for (int u = 0; u < 8; ++u) {
                uint32_t p32 = p8[u];
                uint32_t invA = (p32 > 1U && ap8[u] > 0U) ? gnfs_invmod_u32(ap8[u], p32) : 0U;
                rh_out[i + u] = (p32 > 1U && invA > 0U)
                    ? (uint32_t)(((uint64_t)nb8[u] * (uint64_t)invA) % (uint64_t)p32) : 0U;
            }
        }
    }
    for (; i < n; ++i) {
        uint32_t p32 = p_arr[i];
        uint32_t invA = (p32 > 1U) ? gnfs_invmod_u32(ap_arr[i] % p32, p32) : 0U;
        rh_out[i] = (p32 > 1U && invA > 0U)
            ? (uint32_t)(((uint64_t)(negb_arr[i] % p32) * (uint64_t)invA) % (uint64_t)p32) : 0U;
    }
    return 0;
}

/* Unit test hook verifying 8-wide AVX2 Franke-Kleinjung lattice basis reduction */
int gnfs_test_fk_avx2_c(
    int n,
    const uint32_t *p_arr,
    const uint32_t *rh_arr,
    int32_t W,
    int32_t *a0_out,
    int32_t *b0_out,
    int32_t *a1_out,
    int32_t *b1_out
) {
    if (n < 0 || W < 2 || !p_arr || !rh_arr || !a0_out || !b0_out || !a1_out || !b1_out) return -1;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int simd_ok = 1;
        for (int u = 0; u < 8; ++u) {
            uint32_t p32 = p_arr[i + u], rh = rh_arr[i + u];
            if ((int32_t)p32 < W || p32 >= (1U << 23) || rh == 0U || rh >= p32) { simd_ok = 0; break; }
        }
        if (simd_ok) {
            fk_avx2_8(p_arr + i, rh_arr + i, W, a0_out + i, b0_out + i, a1_out + i, b1_out + i);
        } else {
            for (int u = 0; u < 8; ++u) {
                fk_compute_basis((int32_t)p_arr[i + u], (int32_t)rh_arr[i + u], W,
                                 &a0_out[i + u], &b0_out[i + u], &a1_out[i + u], &b1_out[i + u]);
            }
        }
    }
    for (; i < n; ++i) {
        fk_compute_basis((int32_t)p_arr[i], (int32_t)rh_arr[i], W, &a0_out[i], &b0_out[i], &a1_out[i], &b1_out[i]);
    }
    return 0;
}

static int run_alg_sqrt_auto_ex(
    const mpz_t N,
    int deg,
    const mpz_t *coeffs,
    const mpz_t m_root,
    int n_pairs,
    const int64_t *a_arr,
    const int64_t *b_arr,
    int b_hint,
    int use_mont_sqrt,
    volatile int *abort_flag,
    int n_thr,
    mpz_t S_out
) {
    if (gnfs_abort_read(abort_flag)) return 0;
    if (use_mont_sqrt && deg == 2) {
        if (gnfs_montgomery_sqrt_c(N, coeffs, m_root, n_pairs, a_arr, b_arr, b_hint, S_out, NULL) == 1) {
            return 1;
        }
    }
    return gnfs_alg_sqrt_ex(N, deg, coeffs, m_root, n_pairs, a_arr, b_arr, b_hint, abort_flag, n_thr, S_out);
}

static int cmp_u64_asc(const void *pa, const void *pb) {
    uint64_t a = *(const uint64_t *)pa;
    uint64_t b = *(const uint64_t *)pb;
    return (a > b) ? 1 : ((a < b) ? -1 : 0);
}

static int gnfs_rat_sqrt_push_rlp(uint64_t **rlp, int *n_rlp, int *cap_rlp, uint64_t val) {
    if (*n_rlp >= *cap_rlp) {
        int ncap = (*cap_rlp > 0) ? (*cap_rlp * 2) : 64;
        uint64_t *nr = (uint64_t *)realloc(*rlp, (size_t)ncap * sizeof(uint64_t));
        if (!nr) return 0;
        *rlp = nr;
        *cap_rlp = ncap;
    }
    (*rlp)[(*n_rlp)++] = val;
    return 1;
}

static int gnfs_rat_sqrt_factor_rel(
    const mpz_t N,
    const GNFSSide *side0,
    int base0,
    int n_fb0,
    const uint32_t *col_to_p0,
    const uint64_t *lp_prime,
    const uint8_t *lp_side,
    int n_fixed_rows,
    int next_lp_id,
    const GNFSRel *rr,
    mpz_t gtmp,
    mpz_t t1,
    mpz_t t2,
    int32_t *exp_loc,
    uint64_t **rlp_loc,
    int *n_rlp_loc,
    int *cap_rlp_loc,
    mpz_t S0_loc
) {
    eval_homog_mpz(side0->coeffs, 1, rr->a, rr->b, gtmp, t1, t2);
    mpz_abs(gtmp, gtmp);

    for (int ci = 0; ci < rr->n_cols && mpz_cmp_ui(gtmp, 1UL) > 0; ++ci) {
        int32_t col = rr->cols[ci];
        int cid = col - base0;
        if (cid >= 0 && cid < n_fb0) {
            uint32_t p = col_to_p0[cid];
            if (p > 0U && mpz_divisible_ui_p(gtmp, p)) {
                do {
                    mpz_divexact_ui(gtmp, gtmp, p);
                    exp_loc[cid]++;
                } while (mpz_divisible_ui_p(gtmp, p));
            }
        } else if (lp_prime && col >= n_fixed_rows) {
            int lpid = col - n_fixed_rows;
            if (lpid < next_lp_id && lp_side[lpid] == 0U) {
                uint64_t lp_p = lp_prime[lpid];
                if (lp_p > 1ULL && mpz_divisible_ui_p(gtmp, (unsigned long)lp_p)) {
                    do {
                        mpz_divexact_ui(gtmp, gtmp, (unsigned long)lp_p);
                        if (!gnfs_rat_sqrt_push_rlp(rlp_loc, n_rlp_loc, cap_rlp_loc, lp_p)) return 0;
                    } while (mpz_divisible_ui_p(gtmp, (unsigned long)lp_p));
                }
            }
        }
    }
    if (mpz_cmp_ui(gtmp, 1UL) == 0) return 1;
    if (mpz_perfect_square_p(gtmp)) {
        mpz_sqrt(t1, gtmp);
        mpz_mul(S0_loc, S0_loc, t1);
        mpz_mod(S0_loc, S0_loc, N);
        return 1;
    }
    for (int i = 0; i < side0->n_small && mpz_cmp_ui(gtmp, 1UL) > 0; ++i) {
        uint32_t p = side0->small_fb[i].p;
        if (mpz_divisible_ui_p(gtmp, p)) {
            int cid = side0->small_fb[i].col_id - base0;
            do {
                mpz_divexact_ui(gtmp, gtmp, p);
                if (cid >= 0 && cid < n_fb0) exp_loc[cid]++;
            } while (mpz_divisible_ui_p(gtmp, p));
        }
    }
    if (mpz_cmp_ui(gtmp, 1UL) == 0) return 1;
    if (mpz_perfect_square_p(gtmp)) {
        mpz_sqrt(t1, gtmp);
        mpz_mul(S0_loc, S0_loc, t1);
        mpz_mod(S0_loc, S0_loc, N);
        return 1;
    }
    if (mpz_sizeinbase(gtmp, 2) > 62) {
        for (int i = 0; i < side0->n_sieve && mpz_sizeinbase(gtmp, 2) > 62; ++i) {
            uint32_t p = side0->sieve_fb[i].p;
            if (mpz_divisible_ui_p(gtmp, p)) {
                int cid = side0->sieve_fb[i].col_id - base0;
                do {
                    mpz_divexact_ui(gtmp, gtmp, p);
                    if (cid >= 0 && cid < n_fb0) exp_loc[cid]++;
                } while (mpz_divisible_ui_p(gtmp, p));
            }
        }
        if (mpz_cmp_ui(gtmp, 1UL) == 0) return 1;
        if (mpz_perfect_square_p(gtmp)) {
            mpz_sqrt(t1, gtmp);
            mpz_mul(S0_loc, S0_loc, t1);
            mpz_mod(S0_loc, S0_loc, N);
            return 1;
        }
    }
    if (mpz_sizeinbase(gtmp, 2) <= 62) {
        uint64_t st[32];
        int ssz = 1;
        st[0] = (uint64_t)mpz_get_ui(gtmp);
        while (ssz > 0) {
            uint64_t v = st[--ssz];
            if (v <= 1ULL) continue;
            while ((v & 1ULL) == 0ULL) {
                if (!gnfs_rat_sqrt_push_rlp(rlp_loc, n_rlp_loc, cap_rlp_loc, 2ULL)) return 0;
                v >>= 1ULL;
            }
            if (v <= 1ULL) continue;
            if (gnfs_mr64(v)) {
                if (!gnfs_rat_sqrt_push_rlp(rlp_loc, n_rlp_loc, cap_rlp_loc, v)) return 0;
            } else {
                uint64_t sp = gnfs_brent64_mont(v, 3200);
                if (sp > 1ULL && sp < v && ssz <= 30) {
                    st[ssz++] = sp;
                    st[ssz++] = v / sp;
                } else {
                    return 0;
                }
            }
        }
        return 1;
    }
    return 0;
}

/* Shared local dependency checker for GNFS (side0 + side1) OR MNFS (rat + field1 + field2) */
static int extract_gnfs_factor_from_rel_subset_ex(
    const mpz_t N,
    const mpz_t m_root,
    const GNFSSide *side0,
    const GNFSSide *side1,
    const GNFSSide *side2, /* NULL for standard 2-side GNFS, non-NULL for MNFS V=2 */
    const GNFSRel *rels,
    const int *chosen_idx,
    int n_chosen,
    const uint64_t *lp_prime,
    const uint8_t *lp_side,
    int n_fixed_rows,
    int next_lp_id,
    int use_mont_sqrt,
    volatile int *abort_flag,
    int n_thr,
    mpz_t factor_out
) {
    if (gnfs_abort_read(abort_flag)) return 0;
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
        /* Column-guided rational product sqrt: O(n_chosen * avg_cols) + qsort on cofactors */
        mpz_t prod0, t1, t2, gtmp;
        mpz_init_set_ui(prod0, 1UL);
        mpz_init(t1); mpz_init(t2); mpz_init(gtmp);

        int base0 = side0->fb_col_base;
        int n_fb0 = side0->n_fb_cols;
        uint32_t *col_to_p0 = (uint32_t *)calloc((size_t)(n_fb0 > 0 ? n_fb0 : 1), sizeof(uint32_t));
        exp_sum0 = (int32_t *)calloc((size_t)(n_fb0 > 0 ? n_fb0 : 1), sizeof(int32_t));
        int cap_rlp = n_chosen * 4 + 64;
        uint64_t *rem_lps = (uint64_t *)malloc((size_t)cap_rlp * sizeof(uint64_t));
        if (!col_to_p0 || !exp_sum0 || !rem_lps) {
            free(col_to_p0); free(exp_sum0); free(rem_lps);
            mpz_clear(prod0); mpz_clear(t1); mpz_clear(t2); mpz_clear(gtmp);
            free(a_sub1); free(b_sub1); free(a_sub2); free(b_sub2);
            mpz_clear(S0); mpz_clear(S1); mpz_clear(S2);
            mpz_clear(lhs); mpz_clear(rhs); mpz_clear(mult); mpz_clear(tmp);
            mpz_clear(f0d_m); mpz_clear(f1d_m); mpz_clear(f2d_m);
            return -1;
        }
        for (int i = 0; i < side0->n_small; ++i) {
            int cid = side0->small_fb[i].col_id - base0;
            if (cid >= 0 && cid < n_fb0) col_to_p0[cid] = side0->small_fb[i].p;
        }
        for (int i = 0; i < side0->n_sieve; ++i) {
            int cid = side0->sieve_fb[i].col_id - base0;
            if (cid >= 0 && cid < n_fb0) col_to_p0[cid] = side0->sieve_fb[i].p;
        }

        int n_rlp = 0;
        int eff_thr = (n_thr > 0) ? n_thr : omp_get_max_threads();
        int thr_r = eff_thr;
        if (thr_r < 1) thr_r = 1;
        if (n_chosen >= 4096 && thr_r > 1) {
            size_t n_fb0_safe = (size_t)(n_fb0 > 0 ? n_fb0 : 1);
            int32_t *thr_exp = (int32_t *)calloc((size_t)thr_r * n_fb0_safe, sizeof(int32_t));
            uint64_t **thr_rlp = (uint64_t **)calloc((size_t)thr_r, sizeof(uint64_t *));
            int *thr_n_rlp = (int *)calloc((size_t)thr_r, sizeof(int));
            int *thr_cap_rlp = (int *)calloc((size_t)thr_r, sizeof(int));
            int *thr_ok = (int *)malloc((size_t)thr_r * sizeof(int));
            mpz_t *thr_S0 = (mpz_t *)malloc((size_t)thr_r * sizeof(mpz_t));
            int alloc_ok = (thr_exp && thr_rlp && thr_n_rlp && thr_cap_rlp && thr_ok && thr_S0);
            if (alloc_ok) {
                int init_cap = (n_chosen / thr_r) * 2 + 128;
                for (int t = 0; t < thr_r; ++t) {
                    thr_ok[t] = 1;
                    mpz_init_set_ui(thr_S0[t], 1UL);
                    thr_cap_rlp[t] = init_cap;
                    thr_rlp[t] = (uint64_t *)malloc((size_t)init_cap * sizeof(uint64_t));
                    if (!thr_rlp[t]) alloc_ok = 0;
                }
            }
            if (alloc_ok) {
                #pragma omp parallel num_threads(thr_r)
                {
                    int tid = omp_get_thread_num();
                    int32_t *e_loc = thr_exp + (size_t)tid * n_fb0_safe;
                    mpz_t gtmp_t, t1_t, t2_t;
                    mpz_init(gtmp_t); mpz_init(t1_t); mpz_init(t2_t);
                    #pragma omp for schedule(dynamic, 256)
                    for (int k = 0; k < n_chosen; ++k) {
                        if (!thr_ok[tid] || ((k & 255) == 0 && gnfs_abort_read(abort_flag))) continue;
                        if (!gnfs_rat_sqrt_factor_rel(
                                N, side0, base0, n_fb0, col_to_p0, lp_prime, lp_side, n_fixed_rows, next_lp_id,
                                &rels[chosen_idx[k]],
                                gtmp_t, t1_t, t2_t, e_loc,
                                &thr_rlp[tid], &thr_n_rlp[tid], &thr_cap_rlp[tid], thr_S0[tid])) {
                            thr_ok[tid] = 0;
                        }
                    }
                    mpz_clear(gtmp_t); mpz_clear(t1_t); mpz_clear(t2_t);
                }
                if (gnfs_abort_read(abort_flag)) ok_all = 0;
                for (int t = 0; t < thr_r; ++t) {
                    if (!thr_ok[t]) ok_all = 0;
                    if (ok_all) {
                        const int32_t *e_loc = thr_exp + (size_t)t * n_fb0_safe;
                        for (int i = 0; i < n_fb0; ++i) exp_sum0[i] += e_loc[i];
                        for (int i = 0; i < thr_n_rlp[t]; ++i) {
                            if (!gnfs_rat_sqrt_push_rlp(&rem_lps, &n_rlp, &cap_rlp, thr_rlp[t][i])) {
                                ok_all = 0;
                                break;
                            }
                        }
                        if (ok_all) {
                            mpz_mul(S0, S0, thr_S0[t]);
                            mpz_mod(S0, S0, N);
                        }
                    }
                }
            } else {
                ok_all = 0;
            }
            if (thr_S0) {
                for (int t = 0; t < thr_r; ++t) mpz_clear(thr_S0[t]);
            }
            if (thr_rlp) {
                for (int t = 0; t < thr_r; ++t) free(thr_rlp[t]);
            }
            free(thr_exp); free(thr_rlp); free(thr_n_rlp); free(thr_cap_rlp); free(thr_ok); free(thr_S0);
            if (!alloc_ok) {
                free(col_to_p0); free(exp_sum0); free(rem_lps);
                mpz_clear(prod0); mpz_clear(t1); mpz_clear(t2); mpz_clear(gtmp);
                free(a_sub1); free(b_sub1); free(a_sub2); free(b_sub2);
                mpz_clear(S0); mpz_clear(S1); mpz_clear(S2);
                mpz_clear(lhs); mpz_clear(rhs); mpz_clear(mult); mpz_clear(tmp);
                mpz_clear(f0d_m); mpz_clear(f1d_m); mpz_clear(f2d_m);
                return -1;
            }
        } else {
            for (int k = 0; k < n_chosen && ok_all; ++k) {
                if ((k & 255) == 0 && gnfs_abort_read(abort_flag)) { ok_all = 0; break; }
                if (!gnfs_rat_sqrt_factor_rel(
                        N, side0, base0, n_fb0, col_to_p0, lp_prime, lp_side, n_fixed_rows, next_lp_id,
                        &rels[chosen_idx[k]],
                        gtmp, t1, t2, exp_sum0,
                        &rem_lps, &n_rlp, &cap_rlp, S0)) {
                    ok_all = 0;
                }
            }
        }
        if (ok_all) {
            for (int i = 0; i < n_fb0; ++i) {
                if (exp_sum0[i] & 1) { ok_all = 0; break; }
                int he = exp_sum0[i] >> 1;
                if (he > 0 && col_to_p0[i] > 0U) {
                    mpz_set_ui(t2, col_to_p0[i]);
                    mpz_powm_ui(t1, t2, (unsigned long)he, N);
                    mpz_mul(S0, S0, t1);
                    mpz_mod(S0, S0, N);
                }
            }
            if (ok_all && n_rlp > 0) {
                if (n_rlp & 1) {
                    ok_all = 0;
                } else {
                    qsort(rem_lps, (size_t)n_rlp, sizeof(uint64_t), cmp_u64_asc);
                    for (int i = 0; i < n_rlp; i += 2) {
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
        }
        free(col_to_p0);
        free(exp_sum0);
        free(rem_lps);
        mpz_clear(prod0); mpz_clear(t1); mpz_clear(t2); mpz_clear(gtmp);
    } else if (cnt1 > 0) {
        /* Parallelize algebraic sqrt across side0 and side1 when both are non-linear (Montgomery (2,2)) */
        int rc0 = 1, rc1 = 1;
        int eff_s = (n_thr > 0) ? n_thr : omp_get_max_threads();
        #pragma omp parallel sections num_threads(2) if(eff_s > 1)
        {
            #pragma omp section
            rc0 = run_alg_sqrt_auto_ex(N, side0->deg, side0->coeffs, m_root, n_chosen, a_sub1, b_sub1, side0->B_bound, use_mont_sqrt, abort_flag, eff_s > 1 ? (eff_s / 2) : 1, S0);
            #pragma omp section
            rc1 = run_alg_sqrt_auto_ex(N, side1->deg, side1->coeffs, m_root, cnt1, a_sub1, b_sub1, side1->B_bound, use_mont_sqrt, abort_flag, eff_s > 1 ? (eff_s / 2) : 1, S1);
        }
        if (rc0 != 1 || rc1 != 1) ok_all = 0;
    } else {
        int rc0 = run_alg_sqrt_auto_ex(N, side0->deg, side0->coeffs, m_root, n_chosen, a_sub1, b_sub1, side0->B_bound, use_mont_sqrt, abort_flag, n_thr, S0);
        if (rc0 != 1) ok_all = 0;
    }
    (void)val_eval0;

    if (ok_all && side0->deg == 1 && cnt1 > 0 && !gnfs_abort_read(abort_flag)) {
        int rc1 = run_alg_sqrt_auto_ex(N, side1->deg, side1->coeffs, m_root, cnt1, a_sub1, b_sub1, side1->B_bound, use_mont_sqrt, abort_flag, n_thr, S1);
        if (rc1 != 1) ok_all = 0;
    }
    if (ok_all && side2 != NULL && cnt2 > 0 && !gnfs_abort_read(abort_flag)) {
        int rc2 = run_alg_sqrt_auto_ex(N, side2->deg, side2->coeffs, m_root, cnt2, a_sub2, b_sub2, side2->B_bound, use_mont_sqrt, abort_flag, n_thr, S2);
        if (rc2 != 1) ok_all = 0;
    }
    if (gnfs_abort_read(abort_flag)) ok_all = 0;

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
                mpz_t mh, cdp, fh[6], dfh, tm;
                mpz_init(mh); mpz_init_set_ui(cdp, 1UL); mpz_init(dfh); mpz_init(tm);
                for (int i = 0; i < 6; ++i) mpz_init(fh[i]);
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
                for (int i = 0; i < 6; ++i) mpz_clear(fh[i]);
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

typedef struct {
    uint32_t *items;
    int len;
    int cap;
} SQBucket;

static void __attribute__((noinline)) sq_bucket_grow(SQBucket *b) {
    int nc = (b->cap < 4096) ? 4096 : ((b->cap < 8192) ? 8192 : (b->cap + 4096));
    uint32_t *ni = (uint32_t *)realloc(b->items, (size_t)nc * sizeof(uint32_t));
    if (!ni) return;
    b->items = ni;
    b->cap = nc;
}

static inline void sq_bucket_push(SQBucket *b, uint32_t v) {
    if (__builtin_expect(b->len >= b->cap, 0)) {
        sq_bucket_grow(b);
        if (b->len >= b->cap) return;
    }
    b->items[b->len++] = v;
}

typedef struct {
    uint64_t *items;
    int len;
    int cap;
} SQSuperBucket;

static void __attribute__((noinline)) sq_sbucket_grow(SQSuperBucket *b) {
    int nc = (b->cap < 8192) ? 8192 : (b->cap + 8192);
    uint64_t *ni = (uint64_t *)realloc(b->items, (size_t)nc * sizeof(uint64_t));
    if (!ni) return;
    b->items = ni;
    b->cap = nc;
}

#define GNFS_LP_MIN 9
#define GNFS_LP_MAX 25
#define GNFS_LP_STRIDE 26

static inline void fk_push_basis_linear_2level(
    int32_t a0,
    int32_t b0,
    int32_t a1,
    int32_t b1,
    int k,
    uint8_t lp_c,
    int32_t W,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    int32_t c_lim,
    const uint8_t *reg_to_sb,
    SQSuperBucket *sbkt,
    uint64_t **swp,
    uint64_t **swend
) {
    int32_t b0c = (b0 > J_q + 2) ? (J_q + 2) : b0;
    int32_t b1c = (b1 > J_q + 2) ? (J_q + 2) : b1;
    int32_t limA = W - a0, limB = -a1;
    int32_t s0 = (b0c << logW) + a0;
    int32_t s1 = (b1c << logW) + a1;
    int32_t s2 = s0 + s1;
    int32_t wm1 = W - 1;
    int32_t c = I_q - W;
    int32_t x = I_q;
    uint64_t hi_klp = (((uint64_t)lp_c) << 56) | (((uint64_t)k) << 24);
    while (1) {
        int32_t sc = (x < limA) ? s0 : ((x >= limB) ? s1 : s2);
        c += sc;
        if (c >= c_lim) break;
        x = c & wm1;
        int sb = (int)reg_to_sb[c >> 15];
        if (__builtin_expect(swp[sb] >= swend[sb], 0)) {
            sbkt[sb].len = (int)(swp[sb] - sbkt[sb].items);
            sq_sbucket_grow(&sbkt[sb]);
            swp[sb] = sbkt[sb].items + sbkt[sb].len;
            swend[sb] = sbkt[sb].items + sbkt[sb].cap;
            if (swp[sb] >= swend[sb]) continue;
        }
        *(swp[sb]++) = hi_klp | ((uint64_t)c & 0xFFFFFFULL);
    }
}

static inline void fk_push_avx2_8_sbkt(
    const int32_t *a0,
    const int32_t *b0,
    const int32_t *a1,
    const int32_t *b1,
    int kbase,
    uint8_t lp_c,
    int32_t W,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    int32_t c_lim,
    const uint8_t *reg_to_sb,
    SQSuperBucket *sbkt,
    uint64_t **swp,
    uint64_t **swend
) {
#ifdef __AVX2__
    __m256i vW = _mm256_set1_epi32(W);
    __m256i vwm1 = _mm256_set1_epi32(W - 1);
    __m256i vone = _mm256_set1_epi32(1);
    __m256i vjcap = _mm256_set1_epi32(J_q + 2);
    __m256i vclim = _mm256_set1_epi32(c_lim);
    __m256i va0 = _mm256_loadu_si256((const __m256i *)a0);
    __m256i vb0 = _mm256_min_epi32(_mm256_loadu_si256((const __m256i *)b0), vjcap);
    __m256i va1 = _mm256_loadu_si256((const __m256i *)a1);
    __m256i vb1 = _mm256_min_epi32(_mm256_loadu_si256((const __m256i *)b1), vjcap);
    __m256i vlimA = _mm256_sub_epi32(vW, va0);
    __m256i vlimBm1 = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_setzero_si256(), va1), vone);
    __m256i vs0 = _mm256_add_epi32(_mm256_slli_epi32(vb0, logW), va0);
    __m256i vs1 = _mm256_add_epi32(_mm256_slli_epi32(vb1, logW), va1);
    __m256i vs2 = _mm256_add_epi32(vs0, vs1);
    __m256i vc = _mm256_set1_epi32(I_q - W);
    __m256i vx = _mm256_set1_epi32(I_q);
    uint64_t hik[8];
    for (int u = 0; u < 8; ++u) hik[u] = (((uint64_t)lp_c) << 56) | (((uint64_t)(kbase + u)) << 24);
    int32_t cbuf[8];
    while (1) {
        __m256i ltA = _mm256_cmpgt_epi32(vlimA, vx);
        __m256i geB = _mm256_cmpgt_epi32(vx, vlimBm1);
        __m256i vsc = _mm256_blendv_epi8(_mm256_blendv_epi8(vs2, vs1, geB), vs0, ltA);
        vc = _mm256_add_epi32(vc, vsc);
        __m256i act = _mm256_cmpgt_epi32(vclim, vc);
        uint32_t mask = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(act));
        if (mask == 0U) break;
        vx = _mm256_and_si256(vc, vwm1);
        _mm256_storeu_si256((__m256i *)cbuf, vc);
        while (mask) {
            int u = __builtin_ctz(mask);
            mask &= mask - 1U;
            uint32_t cv = (uint32_t)cbuf[u];
            int sb = (int)reg_to_sb[cv >> 15];
            if (__builtin_expect(swp[sb] >= swend[sb], 0)) {
                sbkt[sb].len = (int)(swp[sb] - sbkt[sb].items);
                sq_sbucket_grow(&sbkt[sb]);
                swp[sb] = sbkt[sb].items + sbkt[sb].len;
                swend[sb] = sbkt[sb].items + sbkt[sb].cap;
                if (swp[sb] >= swend[sb]) continue;
            }
            *(swp[sb]++) = hik[u] | ((uint64_t)cv & 0xFFFFFFULL);
        }
    }
#else
    for (int u = 0; u < 8; ++u) {
        fk_push_basis_linear_2level(
            a0[u], b0[u], a1[u], b1[u], kbase + u, lp_c, W, I_q, J_q, logW, c_lim,
            reg_to_sb, sbkt, swp, swend
        );
    }
#endif
}

static void gnfs_scatter_super_bucket(
    const SQSuperBucket *sbkt,
    const uint16_t *reg_to_local,
    int n_local,
    SQBucket *bkt,
    int32_t *lp_end
) {
    if (n_local <= 0 || n_local > 256) return;
    uint32_t *wp[256], *wend[256];
    for (int lr = 0; lr < n_local; ++lr) {
        if (bkt[lr].cap < 4096) sq_bucket_grow(&bkt[lr]);
        wp[lr] = bkt[lr].items;
        wend[lr] = bkt[lr].items + bkt[lr].cap;
    }
    memset(lp_end, 0, (size_t)n_local * GNFS_LP_STRIDE * sizeof(int32_t));
    int n = sbkt->len;
    if (n <= 0) {
        for (int lr = 0; lr < n_local; ++lr) bkt[lr].len = 0;
        return;
    }
    const uint64_t *items = sbkt->items;
    int cur_lp = (int)(items[0] >> 56);
    if (cur_lp < GNFS_LP_MIN) cur_lp = GNFS_LP_MIN;
    if (cur_lp > GNFS_LP_MAX) cur_lp = GNFS_LP_MAX;

    for (int i = 0; i < n; ++i) {
        uint64_t e = items[i];
        int lc = (int)(e >> 56);
        if (__builtin_expect(lc != cur_lp, 0)) {
            if (lc < GNFS_LP_MIN) lc = GNFS_LP_MIN;
            if (lc > GNFS_LP_MAX) lc = GNFS_LP_MAX;
            for (int lr = 0; lr < n_local; ++lr) {
                lp_end[lr * GNFS_LP_STRIDE + cur_lp] = (int32_t)(wp[lr] - bkt[lr].items);
            }
            cur_lp = lc;
        }
        uint32_t c = (uint32_t)(e & 0xFFFFFFULL);
        int lr = (int)reg_to_local[c >> 15];
        if (__builtin_expect(wp[lr] >= wend[lr], 0)) {
            bkt[lr].len = (int)(wp[lr] - bkt[lr].items);
            sq_bucket_grow(&bkt[lr]);
            wp[lr] = bkt[lr].items + bkt[lr].len;
            wend[lr] = bkt[lr].items + bkt[lr].cap;
            if (wp[lr] >= wend[lr]) continue;
        }
        uint32_t k = (uint32_t)((e >> 24) & 0xFFFFFFFFULL);
        *(wp[lr]++) = (k << 15) | (c & 0x7FFFU);
    }

    for (int lr = 0; lr < n_local; ++lr) {
        int bl = (int)(wp[lr] - bkt[lr].items);
        bkt[lr].len = bl;
        lp_end[lr * GNFS_LP_STRIDE + cur_lp] = bl;
        int32_t prev = 0;
        for (int l = GNFS_LP_MIN; l <= GNFS_LP_MAX; ++l) {
            int32_t v = lp_end[lr * GNFS_LP_STRIDE + l];
            if (v < prev) lp_end[lr * GNFS_LP_STRIDE + l] = prev;
            else prev = v;
        }
    }
}

static inline void fk_push_basis_linear(
    int32_t a0,
    int32_t b0,
    int32_t a1,
    int32_t b1,
    int k,
    int32_t W,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    int32_t c_lim,
    SQBucket *bkt,
    uint32_t **wp,
    uint32_t **wend
) {
    int32_t b0c = (b0 > J_q + 2) ? (J_q + 2) : b0;
    int32_t b1c = (b1 > J_q + 2) ? (J_q + 2) : b1;
    int32_t limA = W - a0, limB = -a1;
    int32_t s0 = (b0c << logW) + a0;
    int32_t s1 = (b1c << logW) + a1;
    int32_t s2 = s0 + s1;
    int32_t wm1 = W - 1;
    int32_t c = I_q - W;
    int32_t x = I_q;
    uint32_t hi_k = ((uint32_t)k) << 15;
    while (1) {
        int32_t sc = (x < limA) ? s0 : ((x >= limB) ? s1 : s2);
        c += sc;
        if (c >= c_lim) break;
        x = c & wm1;
        int reg = c >> 15;
        if (__builtin_expect(wp[reg] >= wend[reg], 0)) {
            bkt[reg].len = (int)(wp[reg] - bkt[reg].items);
            sq_bucket_grow(&bkt[reg]);
            wp[reg] = bkt[reg].items + bkt[reg].len;
            wend[reg] = bkt[reg].items + bkt[reg].cap;
            if (wp[reg] >= wend[reg]) continue;
        }
        *(wp[reg]++) = hi_k | ((uint32_t)c & 0x7FFFU);
    }
}

static inline void fk_push_avx2_8_bkt(
    const int32_t *a0,
    const int32_t *b0,
    const int32_t *a1,
    const int32_t *b1,
    int kbase,
    int32_t W,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    int32_t c_lim,
    SQBucket *bkt,
    uint32_t **wp,
    uint32_t **wend
) {
#ifdef __AVX2__
    __m256i vW = _mm256_set1_epi32(W);
    __m256i vwm1 = _mm256_set1_epi32(W - 1);
    __m256i vone = _mm256_set1_epi32(1);
    __m256i vjcap = _mm256_set1_epi32(J_q + 2);
    __m256i vclim = _mm256_set1_epi32(c_lim);
    __m256i va0 = _mm256_loadu_si256((const __m256i *)a0);
    __m256i vb0 = _mm256_min_epi32(_mm256_loadu_si256((const __m256i *)b0), vjcap);
    __m256i va1 = _mm256_loadu_si256((const __m256i *)a1);
    __m256i vb1 = _mm256_min_epi32(_mm256_loadu_si256((const __m256i *)b1), vjcap);
    __m256i vlimA = _mm256_sub_epi32(vW, va0);
    __m256i vlimBm1 = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_setzero_si256(), va1), vone);
    __m256i vs0 = _mm256_add_epi32(_mm256_slli_epi32(vb0, logW), va0);
    __m256i vs1 = _mm256_add_epi32(_mm256_slli_epi32(vb1, logW), va1);
    __m256i vs2 = _mm256_add_epi32(vs0, vs1);
    __m256i vc = _mm256_set1_epi32(I_q - W);
    __m256i vx = _mm256_set1_epi32(I_q);
    uint32_t hik[8];
    for (int u = 0; u < 8; ++u) hik[u] = ((uint32_t)(kbase + u)) << 15;
    int32_t cbuf[8];
    while (1) {
        __m256i ltA = _mm256_cmpgt_epi32(vlimA, vx);
        __m256i geB = _mm256_cmpgt_epi32(vx, vlimBm1);
        __m256i vsc = _mm256_blendv_epi8(_mm256_blendv_epi8(vs2, vs1, geB), vs0, ltA);
        vc = _mm256_add_epi32(vc, vsc);
        __m256i act = _mm256_cmpgt_epi32(vclim, vc);
        uint32_t mask = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(act));
        if (mask == 0U) break;
        vx = _mm256_and_si256(vc, vwm1);
        _mm256_storeu_si256((__m256i *)cbuf, vc);
        while (mask) {
            int u = __builtin_ctz(mask);
            mask &= mask - 1U;
            int32_t cv = cbuf[u];
            int rg = cv >> 15;
            if (__builtin_expect(wp[rg] >= wend[rg], 0)) {
                bkt[rg].len = (int)(wp[rg] - bkt[rg].items);
                sq_bucket_grow(&bkt[rg]);
                wp[rg] = bkt[rg].items + bkt[rg].len;
                wend[rg] = bkt[rg].items + bkt[rg].cap;
                if (wp[rg] >= wend[rg]) continue;
            }
            *(wp[rg]++) = hik[u] | ((uint32_t)cv & 0x7FFFU);
        }
    }
#else
    for (int u = 0; u < 8; ++u) {
        fk_push_basis_linear(a0[u], b0[u], a1[u], b1[u], kbase + u, W, I_q, J_q, logW, c_lim, bkt, wp, wend);
    }
#endif
}

static inline int gnfs_clamp_lp(uint8_t lp) {
    int v = (int)lp;
    if (v < GNFS_LP_MIN) v = GNFS_LP_MIN;
    if (v > GNFS_LP_MAX) v = GNFS_LP_MAX;
    return v;
}

static void gnfs_sq_setup_tier1(
    const GNFSSide *sd,
    int sp_i,
    int64_t u0,
    int64_t v0,
    int64_t u1,
    int64_t v1,
    int32_t I_q,
    int32_t *rhop,
    int32_t *offp,
    int32_t *t1_alw,
    int *n_t1_alw,
    int32_t *t1_divj,
    int *n_t1_divj
) {
    const uint32_t *sd_p = sd->sieve_p;
    const uint32_t *sd_r = sd->sieve_r;
    const uint64_t *sd_mu = sd->sieve_mu64;

    *n_t1_alw = 0;
    *n_t1_divj = 0;

    int b_idx[8];
    uint32_t bp[8], bap[8], bnb[8], brh[8];
    uint64_t bmu[8];
    int nb = 0;

    for (int i = 0; i < sp_i; ++i) {
        uint32_t p32 = sd_p[i];
        uint32_t r32 = sd_r[i];
        uint64_t mu = sd_mu[i];
        uint32_t Ap, Bp;
        if (r32 == p32) {
            Ap = barrett_mod_s64(v0, p32, mu);
            Bp = barrett_mod_s64(v1, p32, mu);
        } else {
            Ap = barrett_mod_s64(u0 - (int64_t)r32 * v0, p32, mu);
            Bp = barrett_mod_s64(u1 - (int64_t)r32 * v1, p32, mu);
        }
        if (Ap == 0U) {
            if (Bp == 0U) {
                rhop[i] = -2;
                offp[i] = 0;
                if (*n_t1_alw < 256) t1_alw[(*n_t1_alw)++] = (int32_t)i;
            } else {
                rhop[i] = -3;
                offp[i] = -1;
                if (*n_t1_divj < 256) t1_divj[(*n_t1_divj)++] = (int32_t)i;
            }
            continue;
        }
        uint32_t negB = (Bp == 0U) ? 0U : (p32 - Bp);
        if (__builtin_expect((p32 & 1U) == 0U || p32 >= (1U << 23), 0)) {
            uint32_t invA = gnfs_invmod_u32(Ap, p32);
            uint32_t rh = (uint32_t)(((uint64_t)negB * (uint64_t)invA) % (uint64_t)p32);
            int32_t st = (int32_t)barrett_mod_s64((int64_t)rh + (int64_t)I_q, p32, mu);
            rhop[i] = (int32_t)rh;
            offp[i] = st;
            continue;
        }
        b_idx[nb] = i;
        bp[nb] = p32;
        bap[nb] = Ap;
        bnb[nb] = negB;
        bmu[nb] = mu;
        nb++;
        if (nb == 8) {
            avx2_safegcd_rh8(bp, bap, bnb, brh);
            for (int u = 0; u < 8; ++u) {
                uint32_t rh = brh[u];
                int32_t st = (int32_t)barrett_mod_s64((int64_t)rh + (int64_t)I_q, bp[u], bmu[u]);
                rhop[b_idx[u]] = (int32_t)rh;
                offp[b_idx[u]] = st;
            }
            nb = 0;
        }
    }
    for (int u = 0; u < nb; ++u) {
        uint32_t p32 = bp[u];
        uint32_t invA = gnfs_invmod_u32(bap[u], p32);
        uint32_t rh = (uint32_t)(((uint64_t)bnb[u] * (uint64_t)invA) % (uint64_t)p32);
        int32_t st = (int32_t)barrett_mod_s64((int64_t)rh + (int64_t)I_q, p32, bmu[u]);
        rhop[b_idx[u]] = (int32_t)rh;
        offp[b_idx[u]] = st;
    }
}

static void gnfs_sq_setup_side_2level(
    const GNFSSide *sd,
    int sp_i,
    int bk_e,
    int64_t u0,
    int64_t v0,
    int64_t u1,
    int64_t v1,
    int32_t W,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    int n_sb,
    const uint8_t *reg_to_sb,
    int32_t *rhop,
    int32_t *offp,
    int32_t *t1_alw,
    int *n_t1_alw,
    int32_t *t1_divj,
    int *n_t1_divj,
    int32_t *alw,
    int *n_alw,
    int32_t *dvj,
    int *n_dvj,
    int *tier2_overflow_setup,
    SQSuperBucket *sbkt
) {
    gnfs_sq_setup_tier1(
        sd, sp_i, u0, v0, u1, v1, I_q,
        rhop, offp, t1_alw, n_t1_alw, t1_divj, n_t1_divj
    );

    const uint32_t *sd_p = sd->sieve_p;
    const uint32_t *sd_r = sd->sieve_r;
    const uint64_t *sd_mu = sd->sieve_mu64;
    const uint8_t *sd_lp = sd->sieve_logp;

    if (n_sb <= 0 || n_sb > 16) return;
    uint64_t *swp[16], *swend[16];
    for (int sb = 0; sb < n_sb; ++sb) {
        if (sbkt[sb].cap < 8192) sq_sbucket_grow(&sbkt[sb]);
        swp[sb] = sbkt[sb].items;
        swend[sb] = sbkt[sb].items + sbkt[sb].cap;
    }
    int32_t c_lim = J_q << logW;
    int k = sp_i;
    for (; k + 8 <= bk_e && sd_p[k + 7] < (1U << 23); k += 8) {
        uint32_t Ap8[8], negB8[8], rh8[8];
        uint32_t zmask = 0U;
        for (int u = 0; u < 8; ++u) {
            int ku = k + u;
            uint32_t p32 = sd_p[ku];
            uint32_t r32 = sd_r[ku];
            uint64_t mu = sd_mu[ku];
            uint32_t Ap, Bp;
            if (r32 == p32) {
                Ap = barrett_mod_s64(v0, p32, mu);
                Bp = barrett_mod_s64(v1, p32, mu);
            } else {
                Ap = barrett_mod_s64(u0 - (int64_t)r32 * v0, p32, mu);
                Bp = barrett_mod_s64(u1 - (int64_t)r32 * v1, p32, mu);
            }
            if (Ap == 0U) { zmask |= (1U << u); Ap8[u] = 1U; }
            else { Ap8[u] = Ap; }
            negB8[u] = (Bp == 0U) ? 0U : (p32 - Bp);
        }
        avx2_safegcd_rh8(sd_p + k, Ap8, negB8, rh8);

        if (__builtin_expect(zmask == 0U, 1)) {
            uint32_t rh_zero_mask = 0U;
            for (int u = 0; u < 8; ++u) if (rh8[u] == 0U) rh_zero_mask |= (1U << u);
            if (__builtin_expect(rh_zero_mask == 0U && sd_lp[k] == sd_lp[k + 7], 1)) {
                int32_t a0[8], b0[8], a1[8], b1[8];
                fk_avx2_8(sd_p + k, rh8, W, a0, b0, a1, b1);
                fk_push_avx2_8_sbkt(
                    a0, b0, a1, b1, k, (uint8_t)gnfs_clamp_lp(sd_lp[k]),
                    W, I_q, J_q, logW, c_lim, reg_to_sb, sbkt, swp, swend
                );
                continue;
            }
        }
        uint32_t rh_safe[8];
        for (int u = 0; u < 8; ++u) rh_safe[u] = ((zmask & (1U << u)) || rh8[u] == 0U) ? 1U : rh8[u];
        int32_t a0[8], b0[8], a1[8], b1[8];
        fk_avx2_8(sd_p + k, rh_safe, W, a0, b0, a1, b1);
        for (int u = 0; u < 8; ++u) {
            int ku = k + u;
            uint8_t lc = (uint8_t)gnfs_clamp_lp(sd_lp[ku]);
            if (zmask & (1U << u)) {
                if (negB8[u] == 0U) {
                    if (*n_alw < 256) alw[(*n_alw)++] = (int32_t)ku;
                    else *tier2_overflow_setup = 1;
                } else if (sd_p[ku] <= (uint32_t)J_q) {
                    if (*n_dvj < 256) dvj[(*n_dvj)++] = (int32_t)ku;
                    else *tier2_overflow_setup = 1;
                }
                continue;
            }
            if (rh8[u] == 0U) {
                uint64_t hi_klp = (((uint64_t)lc) << 56) | (((uint64_t)ku) << 24);
                int32_t c = I_q;
                for (int32_t j = 1; j <= J_q; ++j, c += W) {
                    int sb = (int)reg_to_sb[c >> 15];
                    if (__builtin_expect(swp[sb] >= swend[sb], 0)) {
                        sbkt[sb].len = (int)(swp[sb] - sbkt[sb].items);
                        sq_sbucket_grow(&sbkt[sb]);
                        swp[sb] = sbkt[sb].items + sbkt[sb].len;
                        swend[sb] = sbkt[sb].items + sbkt[sb].cap;
                        if (swp[sb] >= swend[sb]) continue;
                    }
                    *(swp[sb]++) = hi_klp | ((uint64_t)c & 0xFFFFFFULL);
                }
            } else {
                fk_push_basis_linear_2level(
                    a0[u], b0[u], a1[u], b1[u], ku, lc, W, I_q, J_q, logW, c_lim,
                    reg_to_sb, sbkt, swp, swend
                );
            }
        }
    }
    for (; k < bk_e; ++k) {
        uint32_t p32 = sd_p[k], r32 = sd_r[k];
        uint64_t mu = sd_mu[k];
        uint8_t lc = (uint8_t)gnfs_clamp_lp(sd_lp[k]);
        uint32_t Ap, Bp;
        if (r32 == p32) { Ap = barrett_mod_s64(v0, p32, mu); Bp = barrett_mod_s64(v1, p32, mu); }
        else { Ap = barrett_mod_s64(u0 - (int64_t)r32 * v0, p32, mu); Bp = barrett_mod_s64(u1 - (int64_t)r32 * v1, p32, mu); }
        if (Ap == 0U) {
            if (Bp == 0U) { if (*n_alw < 256) alw[(*n_alw)++] = (int32_t)k; else *tier2_overflow_setup = 1; }
            else if (p32 <= (uint32_t)J_q) { if (*n_dvj < 256) dvj[(*n_dvj)++] = (int32_t)k; else *tier2_overflow_setup = 1; }
            continue;
        }
        uint32_t invA = gnfs_invmod_u32(Ap, p32);
        uint32_t negB = (Bp == 0U) ? 0U : (p32 - Bp);
        int32_t rh = (int32_t)(((uint64_t)negB * (uint64_t)invA) % (uint64_t)p32);
        if (rh == 0) {
            uint64_t hi_klp = (((uint64_t)lc) << 56) | (((uint64_t)k) << 24);
            int32_t c = I_q;
            for (int32_t j = 1; j <= J_q; ++j, c += W) {
                int sb = (int)reg_to_sb[c >> 15];
                if (__builtin_expect(swp[sb] >= swend[sb], 0)) {
                    sbkt[sb].len = (int)(swp[sb] - sbkt[sb].items);
                    sq_sbucket_grow(&sbkt[sb]);
                    swp[sb] = sbkt[sb].items + sbkt[sb].len;
                    swend[sb] = sbkt[sb].items + sbkt[sb].cap;
                    if (swp[sb] >= swend[sb]) continue;
                }
                *(swp[sb]++) = hi_klp | ((uint64_t)c & 0xFFFFFFULL);
            }
        } else {
            int32_t a0, b0, a1, b1;
            fk_compute_basis((int32_t)p32, rh, W, &a0, &b0, &a1, &b1);
            fk_push_basis_linear_2level(
                a0, b0, a1, b1, k, lc, W, I_q, J_q, logW, c_lim, reg_to_sb, sbkt, swp, swend
            );
        }
    }
    for (int sb = 0; sb < n_sb; ++sb) sbkt[sb].len = (int)(swp[sb] - sbkt[sb].items);
}

static void gnfs_sq_setup_side(
    const GNFSSide *sd,
    int sp_i,
    int bk_e,
    int64_t u0,
    int64_t v0,
    int64_t u1,
    int64_t v1,
    int32_t W,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    int n_reg,
    int32_t *rhop,
    int32_t *offp,
    int32_t *t1_alw,
    int *n_t1_alw,
    int32_t *t1_divj,
    int *n_t1_divj,
    int32_t *alw,
    int *n_alw,
    int32_t *dvj,
    int *n_dvj,
    int *tier2_overflow_setup,
    SQBucket *bkt,
    int32_t *lp_end
) {
    const uint32_t *sd_p = sd->sieve_p;
    const uint32_t *sd_r = sd->sieve_r;
    const uint64_t *sd_mu = sd->sieve_mu64;
    const uint8_t *sd_lp = sd->sieve_logp;

    gnfs_sq_setup_tier1(
        sd, sp_i, u0, v0, u1, v1, I_q,
        rhop, offp, t1_alw, n_t1_alw, t1_divj, n_t1_divj
    );

    /* Tier 2 (p >= W): Barrett + AVX2 safegcd + AVX2 FK basis + linear-c bucket push */
    if (n_reg <= 0 || n_reg > 1024) return;
    uint32_t *wp[1024], *wend[1024];
    for (int rg = 0; rg < n_reg; ++rg) {
        if (bkt[rg].cap < 4096) sq_bucket_grow(&bkt[rg]);
        wp[rg] = bkt[rg].items;
        wend[rg] = bkt[rg].items + bkt[rg].cap;
    }
    memset(lp_end, 0, (size_t)n_reg * GNFS_LP_STRIDE * sizeof(int32_t));
    int cur_lp = (sp_i < bk_e) ? gnfs_clamp_lp(sd_lp[sp_i]) : GNFS_LP_MIN;
    int32_t c_lim = J_q << logW;

    int k = sp_i;
    for (; k + 8 <= bk_e && sd_p[k + 7] < (1U << 23); k += 8) {
        uint32_t Ap8[8], negB8[8], rh8[8];
        uint32_t zmask = 0U;
        for (int u = 0; u < 8; ++u) {
            int ku = k + u;
            uint32_t p32 = sd_p[ku];
            uint32_t r32 = sd_r[ku];
            uint64_t mu = sd_mu[ku];
            uint32_t Ap, Bp;
            if (r32 == p32) {
                Ap = barrett_mod_s64(v0, p32, mu);
                Bp = barrett_mod_s64(v1, p32, mu);
            } else {
                Ap = barrett_mod_s64(u0 - (int64_t)r32 * v0, p32, mu);
                Bp = barrett_mod_s64(u1 - (int64_t)r32 * v1, p32, mu);
            }
            if (Ap == 0U) {
                zmask |= (1U << u);
                Ap8[u] = 1U;
            } else {
                Ap8[u] = Ap;
            }
            negB8[u] = (Bp == 0U) ? 0U : (p32 - Bp);
        }
        avx2_safegcd_rh8(sd_p + k, Ap8, negB8, rh8);

        int same_lp = (sd_lp[k] == sd_lp[k + 7]);
        uint32_t rh_zero_mask = 0U;
        if (__builtin_expect(zmask == 0U, 1)) {
            for (int u = 0; u < 8; ++u) {
                if (rh8[u] == 0U) rh_zero_mask |= (1U << u);
            }
            if (__builtin_expect(rh_zero_mask == 0U, 1)) {
                int32_t a0[8], b0[8], a1[8], b1[8];
                fk_avx2_8(sd_p + k, rh8, W, a0, b0, a1, b1);
                if (__builtin_expect(same_lp, 1)) {
                    int lc = gnfs_clamp_lp(sd_lp[k]);
                    if (__builtin_expect(lc != cur_lp, 0)) {
                        for (int rg = 0; rg < n_reg; ++rg) {
                            lp_end[rg * GNFS_LP_STRIDE + cur_lp] = (int32_t)(wp[rg] - bkt[rg].items);
                        }
                        cur_lp = lc;
                    }
                    fk_push_avx2_8_bkt(a0, b0, a1, b1, k, W, I_q, J_q, logW, c_lim, bkt, wp, wend);
                } else {
                    for (int u = 0; u < 8; ++u) {
                        int ku = k + u;
                        int lc = gnfs_clamp_lp(sd_lp[ku]);
                        if (lc != cur_lp) {
                            for (int rg = 0; rg < n_reg; ++rg) {
                                lp_end[rg * GNFS_LP_STRIDE + cur_lp] = (int32_t)(wp[rg] - bkt[rg].items);
                            }
                            cur_lp = lc;
                        }
                        fk_push_basis_linear(a0[u], b0[u], a1[u], b1[u], ku, W, I_q, J_q, logW, c_lim, bkt, wp, wend);
                    }
                }
                continue;
            }
        }

        /* Rare slow lane: at least one Ap==0 or rh==0 */
        uint32_t rh_safe[8];
        for (int u = 0; u < 8; ++u) {
            rh_safe[u] = ((zmask & (1U << u)) || rh8[u] == 0U) ? 1U : rh8[u];
        }
        int32_t a0[8], b0[8], a1[8], b1[8];
        fk_avx2_8(sd_p + k, rh_safe, W, a0, b0, a1, b1);
        for (int u = 0; u < 8; ++u) {
            int ku = k + u;
            int lc = gnfs_clamp_lp(sd_lp[ku]);
            if (lc != cur_lp) {
                for (int rg = 0; rg < n_reg; ++rg) {
                    lp_end[rg * GNFS_LP_STRIDE + cur_lp] = (int32_t)(wp[rg] - bkt[rg].items);
                }
                cur_lp = lc;
            }
            if (zmask & (1U << u)) {
                if (negB8[u] == 0U) {
                    if (*n_alw < 256) alw[(*n_alw)++] = (int32_t)ku;
                    else *tier2_overflow_setup = 1;
                } else if (sd_p[ku] <= (uint32_t)J_q) {
                    if (*n_dvj < 256) dvj[(*n_dvj)++] = (int32_t)ku;
                    else *tier2_overflow_setup = 1;
                }
                continue;
            }
            if (rh8[u] == 0U) {
                uint32_t hi_k = ((uint32_t)ku) << 15;
                int32_t c = I_q;
                for (int32_t j = 1; j <= J_q; ++j, c += W) {
                    int reg = c >> 15;
                    if (__builtin_expect(wp[reg] >= wend[reg], 0)) {
                        bkt[reg].len = (int)(wp[reg] - bkt[reg].items);
                        sq_bucket_grow(&bkt[reg]);
                        wp[reg] = bkt[reg].items + bkt[reg].len;
                        wend[reg] = bkt[reg].items + bkt[reg].cap;
                        if (wp[reg] >= wend[reg]) continue;
                    }
                    *(wp[reg]++) = hi_k | ((uint32_t)c & 0x7FFFU);
                }
            } else {
                fk_push_basis_linear(a0[u], b0[u], a1[u], b1[u], ku, W, I_q, J_q, logW, c_lim, bkt, wp, wend);
            }
        }
    }

    for (; k < bk_e; ++k) {
        int lc = gnfs_clamp_lp(sd_lp[k]);
        if (lc != cur_lp) {
            for (int rg = 0; rg < n_reg; ++rg) {
                lp_end[rg * GNFS_LP_STRIDE + cur_lp] = (int32_t)(wp[rg] - bkt[rg].items);
            }
            cur_lp = lc;
        }
        uint32_t p32 = sd_p[k];
        uint32_t r32 = sd_r[k];
        uint64_t mu = sd_mu[k];
        uint32_t Ap, Bp;
        if (r32 == p32) {
            Ap = barrett_mod_s64(v0, p32, mu);
            Bp = barrett_mod_s64(v1, p32, mu);
        } else {
            Ap = barrett_mod_s64(u0 - (int64_t)r32 * v0, p32, mu);
            Bp = barrett_mod_s64(u1 - (int64_t)r32 * v1, p32, mu);
        }
        if (Ap == 0U) {
            if (Bp == 0U) {
                if (*n_alw < 256) alw[(*n_alw)++] = (int32_t)k;
                else *tier2_overflow_setup = 1;
            } else if (p32 <= (uint32_t)J_q) {
                if (*n_dvj < 256) dvj[(*n_dvj)++] = (int32_t)k;
                else *tier2_overflow_setup = 1;
            }
            continue;
        }
        uint32_t invA = gnfs_invmod_u32(Ap, p32);
        uint32_t negB = (Bp == 0U) ? 0U : (p32 - Bp);
        int32_t rh = (int32_t)(((uint64_t)negB * (uint64_t)invA) % (uint64_t)p32);
        if (rh == 0) {
            uint32_t hi_k = ((uint32_t)k) << 15;
            int32_t c = I_q;
            for (int32_t j = 1; j <= J_q; ++j, c += W) {
                int reg = c >> 15;
                if (__builtin_expect(wp[reg] >= wend[reg], 0)) {
                    bkt[reg].len = (int)(wp[reg] - bkt[reg].items);
                    sq_bucket_grow(&bkt[reg]);
                    wp[reg] = bkt[reg].items + bkt[reg].len;
                    wend[reg] = bkt[reg].items + bkt[reg].cap;
                    if (wp[reg] >= wend[reg]) continue;
                }
                *(wp[reg]++) = hi_k | ((uint32_t)c & 0x7FFFU);
            }
        } else {
            int32_t a0, b0, a1, b1;
            fk_compute_basis((int32_t)p32, rh, W, &a0, &b0, &a1, &b1);
            fk_push_basis_linear(a0, b0, a1, b1, k, W, I_q, J_q, logW, c_lim, bkt, wp, wend);
        }
    }

    for (int rg = 0; rg < n_reg; ++rg) {
        int bl = (int)(wp[rg] - bkt[rg].items);
        bkt[rg].len = bl;
        lp_end[rg * GNFS_LP_STRIDE + cur_lp] = bl;
        int32_t prev = 0;
        for (int l = GNFS_LP_MIN; l <= GNFS_LP_MAX; ++l) {
            int32_t v = lp_end[rg * GNFS_LP_STRIDE + l];
            if (v < prev) lp_end[rg * GNFS_LP_STRIDE + l] = prev;
            else prev = v;
        }
    }
}

static void gnfs_t1_sieve_region(
    const GNFSSide *sd,
    uint8_t * __restrict buf,
    int sp_q1,
    int sp_q2,
    int sp_i,
    int W,
    int rows,
    int j0,
    int reg_cells,
    const int32_t * __restrict rho,
    int32_t * __restrict off_arr,
    const int32_t *t1_alw,
    int n_t1_alw,
    const int32_t *t1_divj,
    int n_t1_divj
) {
    const uint32_t * __restrict sp_p = sd->sieve_p;
    const uint8_t * __restrict lpp = sd->sieve_logp;

    for (int hi = 0; hi < n_t1_alw; ++hi) {
        uint8_t lp = lpp[t1_alw[hi]];
        for (int ppos = 0; ppos < reg_cells; ++ppos) buf[ppos] += lp;
    }
    for (int hi = 0; hi < n_t1_divj; ++hi) {
        int32_t k = t1_divj[hi];
        int32_t p = (int32_t)sp_p[k];
        uint8_t lp = lpp[k];
        for (int jr = 0; jr < rows; ++jr) {
            if (((j0 + jr) % p) == 0) {
                uint8_t *rp = buf + jr * W;
                for (int pos = 0; pos < W; ++pos) rp[pos] += lp;
            }
        }
    }

    for (int k = 0; k < sp_q1; ++k) {
        int32_t rh = rho[k];
        if (__builtin_expect(rh < 0, 0)) continue;
        int32_t p = (int32_t)sp_p[k];
        uint8_t lp = lpp[k];
        int32_t off = off_arr[k];
        int32_t p2 = p + p, p3 = p2 + p, p4 = p2 + p2;
        int32_t lim4 = W - p4;
        for (int jr = 0; jr < rows; ++jr) {
            uint8_t * __restrict rp = buf + jr * W;
            int32_t pos = off;
            while (pos <= lim4) {
                rp[pos] += lp;
                rp[pos + p] += lp;
                rp[pos + p2] += lp;
                rp[pos + p3] += lp;
                pos += p4;
            }
            while (pos < W) {
                rp[pos] += lp;
                pos += p;
            }
            off += rh;
            if (off >= p) off -= p;
        }
        off_arr[k] = off;
    }

    for (int k = sp_q1; k < sp_q2; ++k) {
        int32_t rh = rho[k];
        if (__builtin_expect(rh < 0, 0)) continue;
        int32_t p = (int32_t)sp_p[k];
        int32_t p2 = p + p;
        uint8_t lp = lpp[k];
        int32_t off = off_arr[k];
        for (int jr = 0; jr < rows; ++jr) {
            uint8_t * __restrict rp = buf + jr * W;
            rp[off] += lp;
            rp[off + p] += lp;
            int32_t pos = off + p2;
            if (pos < W) {
                rp[pos] += lp;
                if (pos + p < W) rp[pos + p] += lp;
            }
            off += rh;
            if (off >= p) off -= p;
        }
        off_arr[k] = off;
    }

    for (int k = sp_q2; k < sp_i; ++k) {
        int32_t rh = rho[k];
        if (__builtin_expect(rh < 0, 0)) continue;
        int32_t p = (int32_t)sp_p[k];
        uint8_t lp = lpp[k];
        int32_t off = off_arr[k];
        for (int jr = 0; jr < rows; ++jr) {
            uint8_t * __restrict rp = buf + jr * W;
            rp[off] += lp;
            if (off + p < W) rp[off + p] += lp;
            off += rh;
            if (off >= p) off -= p;
        }
        off_arr[k] = off;
    }
}

static inline void gnfs_t2_apply_region(
    uint8_t * __restrict buf,
    const uint32_t * __restrict bk,
    const int32_t * __restrict lp_end_reg
) {
    int bi = 0;
    for (int lp = GNFS_LP_MIN; lp <= GNFS_LP_MAX; ++lp) {
        int end = lp_end_reg[lp];
        uint8_t lv = (uint8_t)lp;
        for (; bi + 4 <= end; bi += 4) {
            buf[bk[bi]     & 0x7FFFU] += lv;
            buf[bk[bi + 1] & 0x7FFFU] += lv;
            buf[bk[bi + 2] & 0x7FFFU] += lv;
            buf[bk[bi + 3] & 0x7FFFU] += lv;
        }
        for (; bi < end; ++bi) {
            buf[bk[bi] & 0x7FFFU] += lv;
        }
    }
}

/* ========================================================================= */
/* Cavallar / Markowitz Relation Filtering (2/3/4-Way Merge + Excess Prune)  */
/* ========================================================================= */

typedef struct {
    int32_t *rows;
    int32_t len;
    int32_t cap;
} FiltCol;

typedef struct {
    int32_t dst;
    int32_t src;
} FiltMerge;

typedef struct {
    int32_t col;
    int32_t wt;
} FiltColWt;

static int cmp_filt_col_wt_desc(const void *pa, const void *pb) {
    const FiltColWt *a = (const FiltColWt *)pa;
    const FiltColWt *b = (const FiltColWt *)pb;
    if (b->wt != a->wt) return (b->wt > a->wt) ? 1 : -1;
    return (a->col > b->col) ? 1 : ((a->col < b->col) ? -1 : 0);
}

static void filt_drain_singletons(
    int n_cols,
    FiltCol *cols,
    uint8_t *c_act,
    int32_t *rdeg,
    int32_t *rxor,
    int32_t *s_queue,
    int *sq_head,
    int *sq_tail
) {
    while (*sq_head < *sq_tail) {
        int32_t r0 = s_queue[(*sq_head)++];
        if (rdeg[r0] != 1) continue;
        int32_t c = rxor[r0];
        if (c < 0 || c >= n_cols || !c_act[c]) continue;
        c_act[c] = 0;
        for (int32_t k = 0; k < cols[c].len; ++k) {
            int32_t rr = cols[c].rows[k];
            rdeg[rr]--;
            rxor[rr] ^= c;
            if (rdeg[rr] == 1) s_queue[(*sq_tail)++] = rr;
        }
        free(cols[c].rows);
        cols[c].rows = NULL;
        cols[c].len = 0;
    }
    *sq_head = 0;
    *sq_tail = 0;
}

static int filt_merge_two_cols(
    int32_t dst,
    int32_t src,
    int deact_src,
    FiltCol *cols,
    uint8_t *c_act,
    int32_t *rdeg,
    int32_t *rxor,
    int32_t *s_queue,
    int *sq_tail,
    int32_t **sym_tmp_p,
    int *sym_cap_p,
    FiltMerge **merges_p,
    int *n_merges_p,
    int *cap_merges_p,
    int32_t *zero_cols,
    int *n_zero_cols_p
) {
    int32_t need = cols[dst].len + cols[src].len;
    if (need > *sym_cap_p) {
        int ncap = (need * 2 > 256) ? (need * 2) : 256;
        int32_t *nt = (int32_t *)realloc(*sym_tmp_p, (size_t)ncap * sizeof(int32_t));
        if (!nt) return -1;
        *sym_tmp_p = nt;
        *sym_cap_p = ncap;
    }
    if (*n_merges_p >= *cap_merges_p) {
        int ncm = (*cap_merges_p < 1024) ? 1024 : (*cap_merges_p * 2);
        FiltMerge *nm = (FiltMerge *)realloc(*merges_p, (size_t)ncm * sizeof(FiltMerge));
        if (!nm) return -1;
        *merges_p = nm;
        *cap_merges_p = ncm;
    }

    int32_t *sym_tmp = *sym_tmp_p;
    int32_t i1 = 0, i2 = 0, out_l = 0;
    const int32_t *r1 = cols[dst].rows;
    const int32_t *r2 = cols[src].rows;
    int32_t l1 = cols[dst].len, l2 = cols[src].len;
    while (i1 < l1 && i2 < l2) {
        int32_t a = r1[i1], b = r2[i2];
        if (a < b) { sym_tmp[out_l++] = a; ++i1; }
        else if (b < a) { sym_tmp[out_l++] = b; ++i2; }
        else { ++i1; ++i2; }
    }
    while (i1 < l1) sym_tmp[out_l++] = r1[i1++];
    while (i2 < l2) sym_tmp[out_l++] = r2[i2++];

    for (int32_t k = 0; k < l1; ++k) {
        int32_t rr = r1[k];
        rdeg[rr]--;
        rxor[rr] ^= dst;
        if (rdeg[rr] == 1) s_queue[(*sq_tail)++] = rr;
    }

    (*merges_p)[(*n_merges_p)++] = (FiltMerge){dst, src};

    if (deact_src) {
        for (int32_t k = 0; k < l2; ++k) {
            int32_t rr = r2[k];
            rdeg[rr]--;
            rxor[rr] ^= src;
            if (rdeg[rr] == 1) s_queue[(*sq_tail)++] = rr;
        }
        c_act[src] = 0;
        free(cols[src].rows);
        cols[src].rows = NULL;
        cols[src].len = 0;
    }

    if (out_l == 0) {
        c_act[dst] = 0;
        free(cols[dst].rows);
        cols[dst].rows = NULL;
        cols[dst].len = 0;
        if (*n_zero_cols_p < 64) zero_cols[(*n_zero_cols_p)++] = dst;
    } else {
        if (out_l > cols[dst].cap) {
            int32_t ncap = out_l * 2;
            int32_t *nb = (int32_t *)realloc(cols[dst].rows, (size_t)ncap * sizeof(int32_t));
            if (!nb) return -1;
            cols[dst].rows = nb;
            cols[dst].cap = ncap;
        }
        memcpy(cols[dst].rows, sym_tmp, (size_t)out_l * sizeof(int32_t));
        cols[dst].len = out_l;
        for (int32_t k = 0; k < out_l; ++k) {
            int32_t rr = sym_tmp[k];
            rdeg[rr]++;
            rxor[rr] ^= dst;
            if (rdeg[rr] == 1) s_queue[(*sq_tail)++] = rr;
        }
    }
    return 0;
}

static int gnfs_filter_and_solve(
    int n_rows,
    int n_cols,
    const int32_t *col_ptr,
    const int32_t *col_rows,
    int n_threads,
    int use_gpu,
    uint64_t *deps_orig_out,
    GF2Stats *gst_out,
    int *m_filt_out,
    int *n_filt_out,
    int *n_merges_out,
    double *t_filter_ms_out,
    double *t_la_ms_out
) {
    if (deps_orig_out && n_cols > 0) memset(deps_orig_out, 0, (size_t)n_cols * sizeof(uint64_t));
    if (m_filt_out) *m_filt_out = n_rows;
    if (n_filt_out) *n_filt_out = n_cols;
    if (n_merges_out) *n_merges_out = 0;
    if (t_filter_ms_out) *t_filter_ms_out = 0.0;
    if (t_la_ms_out) *t_la_ms_out = 0.0;
    if (n_rows <= 0 || n_cols <= 0 || !col_ptr || !col_rows || !deps_orig_out) return 0;

    double tf0 = omp_get_wtime();

    FiltCol *cols = (FiltCol *)calloc((size_t)n_cols, sizeof(FiltCol));
    uint8_t *c_act = (uint8_t *)malloc((size_t)n_cols);
    uint8_t *col_touched = (uint8_t *)malloc((size_t)n_cols);
    int32_t *rdeg = (int32_t *)calloc((size_t)n_rows, sizeof(int32_t));
    int32_t *rxor = (int32_t *)calloc((size_t)n_rows, sizeof(int32_t));
    int32_t *s_queue = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    int32_t *w_cols = (int32_t *)malloc((size_t)n_rows * 7ULL * sizeof(int32_t));
    uint8_t *w_cnt = (uint8_t *)malloc((size_t)n_rows);
    int32_t *w_rows = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    int32_t *w_rows_ord = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    uint8_t *w_piv_wt = (uint8_t *)malloc((size_t)n_rows);
    FiltColWt *cw_buf = (FiltColWt *)malloc((size_t)n_cols * sizeof(FiltColWt));
    int cap_merges = n_cols * 2 + 1024;
    FiltMerge *merges = (FiltMerge *)malloc((size_t)cap_merges * sizeof(FiltMerge));
    int32_t *sym_tmp = (int32_t *)malloc(512 * sizeof(int32_t));
    int sym_cap = 512;
    int32_t zero_cols[64];
    int n_zero_cols = 0;
    int n_merges = 0;

    if (!cols || !c_act || !col_touched || !rdeg || !rxor || !s_queue ||
        !w_cols || !w_cnt || !w_rows || !w_rows_ord || !w_piv_wt || !cw_buf || !merges || !sym_tmp) {
        free(cols); free(c_act); free(col_touched); free(rdeg); free(rxor); free(s_queue);
        free(w_cols); free(w_cnt); free(w_rows); free(w_rows_ord); free(w_piv_wt); free(cw_buf); free(merges); free(sym_tmp);
        return -1;
    }

    int alloc_err = 0;
    for (int j = 0; j < n_cols; ++j) {
        int32_t p0 = col_ptr[j], p1 = col_ptr[j + 1];
        int32_t raw_len = p1 - p0;
        if (raw_len > 0) {
            int32_t *buf = (int32_t *)malloc((size_t)raw_len * sizeof(int32_t));
            if (!buf) { alloc_err = 1; break; }
            int32_t valid = 0;
            for (int32_t k = p0; k < p1; ++k) {
                int32_t rr = col_rows[k];
                if (rr >= 0 && rr < n_rows) buf[valid++] = rr;
            }
            if (valid > 1) qsort(buf, (size_t)valid, sizeof(int32_t), gf2_cmp_i32);
            int32_t ulen = 0;
            for (int32_t k = 0; k < valid; ) {
                int32_t rr = buf[k];
                int32_t k2 = k + 1;
                while (k2 < valid && buf[k2] == rr) ++k2;
                if ((k2 - k) & 1) buf[ulen++] = rr;
                k = k2;
            }
            if (ulen > 0) {
                cols[j].rows = buf;
                cols[j].len = ulen;
                cols[j].cap = raw_len;
                c_act[j] = 1;
                for (int32_t k = 0; k < ulen; ++k) {
                    int32_t rr = buf[k];
                    rdeg[rr]++;
                    rxor[rr] ^= j;
                }
            } else {
                free(buf);
                c_act[j] = 0;
                if (n_zero_cols < 64) zero_cols[n_zero_cols++] = j;
            }
        } else {
            c_act[j] = 0;
            if (n_zero_cols < 64) zero_cols[n_zero_cols++] = j;
        }
    }

    if (!alloc_err) {
        int sq_head = 0, sq_tail = 0;
        for (int r = 0; r < n_rows; ++r) {
            if (rdeg[r] == 1) s_queue[sq_tail++] = r;
        }
        filt_drain_singletons(n_cols, cols, c_act, rdeg, rxor, s_queue, &sq_head, &sq_tail);

        int max_wt_cap = (n_rows > 2200000) ? 400 : ((n_rows > 1200000) ? 380 : ((n_rows > 650000) ? 360 : ((n_rows > 350000) ? 340 : ((n_rows > 120000) ? 300 : ((n_rows > 60000) ? 260 : ((n_rows > 12000) ? 220 : 120))))));
        int max_outer = (n_rows > 2200000) ? 24 : ((n_rows > 1200000) ? 22 : ((n_rows > 650000) ? 20 : ((n_rows > 350000) ? 18 : 14)));
        for (int outer = 0; outer < max_outer && !alloc_err; ++outer) {
            int progress = 0;

            /* Pass A: repeated disjoint weight-2 merges + singletons */
            for (int w2p = 0; w2p < 4 && !alloc_err; ++w2p) {
                memset(w_cnt, 0, (size_t)n_rows);
                int n_w = 0;
                for (int j = 0; j < n_cols; ++j) {
                    if (!c_act[j]) continue;
                    for (int32_t k = 0; k < cols[j].len; ++k) {
                        int32_t r = cols[j].rows[k];
                        if (rdeg[r] == 2) {
                            uint8_t c = w_cnt[r];
                            if (c < 2U) {
                                w_cols[(size_t)r * 7ULL + c] = j;
                                w_cnt[r] = (uint8_t)(c + 1U);
                                if (c == 1U) w_rows[n_w++] = r;
                            }
                        }
                    }
                }
                if (n_w == 0) break;
                memset(col_touched, 0, (size_t)n_cols);
                int merged_w2 = 0;
                for (int wi = 0; wi < n_w; ++wi) {
                    int32_t r = w_rows[wi];
                    if (rdeg[r] != 2 || w_cnt[r] != 2U) continue;
                    int32_t c1 = w_cols[(size_t)r * 7ULL];
                    int32_t c2 = w_cols[(size_t)r * 7ULL + 1ULL];
                    if (!c_act[c1] || !c_act[c2] || c1 == c2) continue;
                    if (col_touched[c1] || col_touched[c2]) continue;
                    if (cols[c1].len + cols[c2].len > max_wt_cap) continue;
                    int32_t src = (cols[c1].len <= cols[c2].len) ? c1 : c2;
                    int32_t dst = (src == c1) ? c2 : c1;
                    if (filt_merge_two_cols(
                            dst, src, 1, cols, c_act, rdeg, rxor, s_queue, &sq_tail,
                            &sym_tmp, &sym_cap, &merges, &n_merges, &cap_merges, zero_cols, &n_zero_cols
                        ) != 0) {
                        alloc_err = 1;
                        break;
                    }
                    col_touched[c1] = 1;
                    col_touched[c2] = 1;
                    ++merged_w2;
                    ++progress;
                }
                filt_drain_singletons(n_cols, cols, c_act, rdeg, rxor, s_queue, &sq_head, &sq_tail);
                if (!merged_w2) break;
            }
            if (alloc_err) break;

            /* Count active rows/cols and total nnz */
            int m_act = 0, n_act = 0;
            size_t tot_nnz = 0;
            for (int r = 0; r < n_rows; ++r) {
                if (rdeg[r] > 0) ++m_act;
            }
            for (int j = 0; j < n_cols; ++j) {
                if (c_act[j] && cols[j].len > 0) {
                    cw_buf[n_act++] = (FiltColWt){j, cols[j].len};
                    tot_nnz += (size_t)cols[j].len;
                }
            }
            if (m_act <= 2500 || n_act <= m_act + 16) break;

            /* Pass B: Excess heavy-column dropping keeping >= keep_ex headroom */
            int keep_ex = (n_rows > 12000) ? 140 : 72;
            int ex = n_act - m_act;
            if (ex > keep_ex + 96) {
                qsort(cw_buf, (size_t)n_act, sizeof(FiltColWt), cmp_filt_col_wt_desc);
                int cur_n = n_act, cur_m = m_act;
                int drop_limit = ex - keep_ex - 32;
                int dropped = 0;
                for (int ci = 0; ci < n_act && dropped < drop_limit; ++ci) {
                    if (cur_n - cur_m <= keep_ex + 32) break;
                    int32_t c = cw_buf[ci].col;
                    if (!c_act[c] || cols[c].len < 12) continue;
                    c_act[c] = 0;
                    cur_n--;
                    dropped++;
                    for (int32_t k = 0; k < cols[c].len; ++k) {
                        int32_t rr = cols[c].rows[k];
                        rdeg[rr]--;
                        rxor[rr] ^= c;
                        if (rdeg[rr] == 0) cur_m--;
                        else if (rdeg[rr] == 1) s_queue[sq_tail++] = rr;
                    }
                    free(cols[c].rows);
                    cols[c].rows = NULL;
                    cols[c].len = 0;
                }
                if (dropped > 0) {
                    filt_drain_singletons(n_cols, cols, c_act, rdeg, rxor, s_queue, &sq_head, &sq_tail);
                    m_act = 0; n_act = 0; tot_nnz = 0;
                    for (int r = 0; r < n_rows; ++r) if (rdeg[r] > 0) ++m_act;
                    for (int j = 0; j < n_cols; ++j) {
                        if (c_act[j] && cols[j].len > 0) {
                            ++n_act;
                            tot_nnz += (size_t)cols[j].len;
                        }
                    }
                    progress += dropped;
                }
            }

            if (m_act <= 2500) break;
            double avg_wt = (n_act > 0) ? ((double)tot_nnz / (double)n_act) : 999.0;
            double avg_wt_cap = (m_act > 2200000) ? 164.0 : ((m_act > 1200000) ? 156.0 : ((m_act > 650000) ? 148.0 : ((m_act > 350000) ? 140.0 : 125.0)));
            if (avg_wt >= avg_wt_cap) break;

            /* Pass C: Fill-in-ordered bounded weight-3..7 Cavallar merges */
            int max_target_w = ((m_act > 1200000 && avg_wt < 150.0 && outer >= 3) || (m_act > 350000 && avg_wt < 142.0 && outer >= 3)) ? 7
                             : ((m_act > 140000 && avg_wt < 120.0 && outer >= 4) ? 7
                             : ((m_act > 80000 && avg_wt < 115.0 && outer >= 3) ? 6
                             : ((m_act > 40000 && avg_wt < 105.0 && outer >= 2) ? 5
                             : ((m_act > 6000 && avg_wt < 95.0 && outer >= 1) ? 4 : 3))));
            for (int target_w = 3; target_w <= max_target_w && !alloc_err; ++target_w) {
                memset(w_cnt, 0, (size_t)n_rows);
                int n_w = 0;
                for (int j = 0; j < n_cols; ++j) {
                    if (!c_act[j]) continue;
                    for (int32_t k = 0; k < cols[j].len; ++k) {
                        int32_t r = cols[j].rows[k];
                        if (rdeg[r] == target_w) {
                            uint8_t c = w_cnt[r];
                            if ((int)c < target_w) {
                                w_cols[(size_t)r * 7ULL + c] = j;
                                w_cnt[r] = (uint8_t)(c + 1U);
                                if ((int)c + 1 == target_w) w_rows[n_w++] = r;
                            }
                        }
                    }
                }
                if (n_w == 0) continue;
                int max_piv_wt = (m_act > 350000)
                    ? ((target_w == 3) ? 70 : ((target_w == 4) ? 46 : ((target_w == 5) ? 30 : ((target_w == 6) ? 22 : 16))))
                    : ((target_w == 3) ? 65 : ((target_w == 4) ? 42 : ((target_w == 5) ? 26 : ((target_w == 6) ? 18 : 14))));
                int32_t wt_cnt[128];
                int32_t wt_lim = (max_piv_wt < 127) ? max_piv_wt : 127;
                memset(wt_cnt, 0, (size_t)(wt_lim + 1) * sizeof(int32_t));
                for (int wi = 0; wi < n_w; ++wi) {
                    int32_t r = w_rows[wi];
                    int32_t mn = 0x7FFFFFFF;
                    for (int u = 0; u < target_w; ++u) {
                        int32_t c = w_cols[(size_t)r * 7ULL + (size_t)u];
                        int32_t cl = cols[c].len;
                        if (cl < mn) mn = cl;
                    }
                    if (mn >= 0 && mn <= wt_lim) {
                        w_piv_wt[wi] = (uint8_t)mn;
                        wt_cnt[mn]++;
                    } else {
                        w_piv_wt[wi] = 255U;
                    }
                }
                int32_t wt_off[128], n_ord = 0;
                for (int w = 0; w <= wt_lim; ++w) {
                    wt_off[w] = n_ord;
                    n_ord += wt_cnt[w];
                }
                for (int wi = 0; wi < n_w; ++wi) {
                    uint8_t pw = w_piv_wt[wi];
                    if (pw != 255U) w_rows_ord[wt_off[pw]++] = w_rows[wi];
                }
                int budget_cols = (n_cols > 10000) ? (n_cols / 3) : n_cols;
                int merged_k = 0;
                memset(col_touched, 0, (size_t)n_cols);
                for (int wi = 0; wi < n_ord && merged_k < budget_cols; ++wi) {
                    int32_t r = w_rows_ord[wi];
                    if (rdeg[r] != target_w || (int)w_cnt[r] != target_w) continue;
                    int32_t g[7];
                    int ok = 1;
                    for (int u = 0; u < target_w; ++u) {
                        g[u] = w_cols[(size_t)r * 7ULL + (size_t)u];
                        if (!c_act[g[u]] || col_touched[g[u]]) { ok = 0; break; }
                        for (int v = 0; v < u; ++v) {
                            if (g[v] == g[u]) { ok = 0; break; }
                        }
                        if (!ok) break;
                    }
                    if (!ok) continue;

                    int piv = 0;
                    for (int u = 1; u < target_w; ++u) {
                        if (cols[g[u]].len < cols[g[piv]].len) piv = u;
                    }
                    if (piv != 0) {
                        int32_t t = g[0]; g[0] = g[piv]; g[piv] = t;
                    }
                    int32_t src = g[0];
                    if (cols[src].len > max_piv_wt) continue;
                    for (int u = 1; u < target_w; ++u) {
                        if (cols[g[u]].len + cols[src].len > max_wt_cap) { ok = 0; break; }
                    }
                    if (!ok) continue;

                    for (int u = 0; u < target_w; ++u) col_touched[g[u]] = 1;
                    for (int u = 1; u < target_w; ++u) {
                        if (filt_merge_two_cols(
                                g[u], src, (u == target_w - 1), cols, c_act, rdeg, rxor, s_queue, &sq_tail,
                                &sym_tmp, &sym_cap, &merges, &n_merges, &cap_merges, zero_cols, &n_zero_cols
                            ) != 0) {
                            alloc_err = 1;
                            break;
                        }
                    }
                    if (alloc_err) break;
                    ++merged_k;
                    ++progress;
                }
                filt_drain_singletons(n_cols, cols, c_act, rdeg, rxor, s_queue, &sq_head, &sq_tail);
            }

            if (!progress) break;
        }
    }

    free(col_touched); free(s_queue); free(w_cols); free(w_cnt); free(w_rows); free(w_rows_ord); free(w_piv_wt); free(cw_buf); free(rxor); free(sym_tmp);

    if (alloc_err) {
        for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
        free(cols); free(c_act); free(rdeg); free(merges);
        return -1;
    }

    int32_t *row_map = (int32_t *)malloc((size_t)n_rows * sizeof(int32_t));
    int32_t *act_col_to_orig = (int32_t *)malloc((size_t)n_cols * sizeof(int32_t));
    if (!row_map || !act_col_to_orig) {
        for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
        free(cols); free(c_act); free(rdeg); free(merges); free(row_map); free(act_col_to_orig);
        return -1;
    }

    int m_act = 0;
    for (int r = 0; r < n_rows; ++r) {
        row_map[r] = (rdeg[r] > 0) ? (m_act++) : -1;
    }
    free(rdeg);

    int n_act = 0;
    size_t act_nnz = 0;
    for (int j = 0; j < n_cols; ++j) {
        if (c_act[j] && cols[j].len > 0) {
            act_col_to_orig[n_act++] = j;
            act_nnz += (size_t)cols[j].len;
        }
    }
    free(c_act);

    if (m_filt_out) *m_filt_out = m_act;
    if (n_filt_out) *n_filt_out = n_act;
    if (n_merges_out) *n_merges_out = n_merges;

    int32_t *c_ptr = (int32_t *)malloc((size_t)(n_act + 1) * sizeof(int32_t));
    int32_t *c_rows = (int32_t *)malloc((act_nnz > 0 ? act_nnz : 1ULL) * sizeof(int32_t));
    uint64_t *out_act = (n_act > 0) ? (uint64_t *)calloc((size_t)n_act, sizeof(uint64_t)) : NULL;
    if (!c_ptr || !c_rows || (n_act > 0 && !out_act)) {
        for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
        free(cols); free(merges); free(row_map); free(act_col_to_orig);
        free(c_ptr); free(c_rows); free(out_act);
        return -1;
    }

    size_t wpos = 0;
    for (int aj = 0; aj < n_act; ++aj) {
        int oj = act_col_to_orig[aj];
        c_ptr[aj] = (int32_t)wpos;
        for (int32_t k = 0; k < cols[oj].len; ++k) {
            c_rows[wpos++] = row_map[cols[oj].rows[k]];
        }
    }
    c_ptr[n_act] = (int32_t)wpos;

    for (int j = 0; j < n_cols; ++j) free(cols[j].rows);
    free(cols);
    free(row_map);

    double tf1 = omp_get_wtime();
    if (t_filter_ms_out) *t_filter_ms_out = (tf1 - tf0) * 1000.0;

    int nv_act = 0;
    GF2Stats gst;
    memset(&gst, 0, sizeof(gst));
    double tla0 = omp_get_wtime();
    if (n_act > 0 && n_act > m_act) {
        if (use_gpu && m_act >= 8000 && gnfs_gpu_la_available_internal()) {
            nv_act = gf2_lanczos_solve_gpu(m_act, n_act, c_ptr, c_rows, out_act, &gst);
            if (nv_act <= 0) {
                nv_act = gf2_lanczos_solve(m_act, n_act, c_ptr, c_rows, n_threads, out_act, &gst);
            }
        } else {
            nv_act = gf2_lanczos_solve(m_act, n_act, c_ptr, c_rows, n_threads, out_act, &gst);
        }
    }
    double tla1 = omp_get_wtime();
    if (t_la_ms_out) *t_la_ms_out = (tla1 - tla0) * 1000.0;
    if (gst_out) *gst_out = gst;

    free(c_ptr);
    free(c_rows);
    if (nv_act < 0) {
        free(out_act); free(act_col_to_orig); free(merges);
        return nv_act;
    }

    for (int aj = 0; aj < n_act; ++aj) {
        deps_orig_out[act_col_to_orig[aj]] = out_act[aj];
    }
    free(out_act);
    free(act_col_to_orig);

    int total_nv = nv_act;
    for (int z = 0; z < n_zero_cols && total_nv < 64; ++z) {
        deps_orig_out[zero_cols[z]] |= (1ULL << total_nv);
        ++total_nv;
    }

    /* Reverse merge replay into original column indices */
    for (int mi = n_merges - 1; mi >= 0; --mi) {
        deps_orig_out[merges[mi].src] ^= deps_orig_out[merges[mi].dst];
    }
    free(merges);

    if (total_nv <= 0) return 0;

    /* Exact GF(2) verification against original CSC matrix B_orig * x == 0 */
    uint64_t valid_mask = (total_nv == 64) ? ~0ULL : ((1ULL << total_nv) - 1ULL);
    uint64_t nz_mask = 0ULL;
    uint64_t *row_acc = (uint64_t *)calloc((size_t)n_rows, sizeof(uint64_t));
    if (!row_acc) return -1;
    for (int j = 0; j < n_cols; ++j) {
        uint64_t xj = deps_orig_out[j] & valid_mask;
        if (xj == 0ULL) continue;
        nz_mask |= xj;
        for (int32_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
            int32_t r = col_rows[k];
            if (r >= 0 && r < n_rows) row_acc[r] ^= xj;
        }
    }
    uint64_t bad_mask = 0ULL;
    for (int r = 0; r < n_rows; ++r) bad_mask |= row_acc[r];
    free(row_acc);

    uint64_t good_mask = valid_mask & nz_mask & (~bad_mask);
    if (good_mask == 0ULL) {
        memset(deps_orig_out, 0, (size_t)n_cols * sizeof(uint64_t));
        return 0;
    }
    if (good_mask != valid_mask) {
        int bit_map[64];
        int n_good = 0;
        for (int b = 0; b < 64; ++b) {
            if ((good_mask >> b) & 1ULL) bit_map[n_good++] = b;
        }
        for (int j = 0; j < n_cols; ++j) {
            uint64_t v = deps_orig_out[j], nv_bits = 0ULL;
            for (int k = 0; k < n_good; ++k) {
                if ((v >> bit_map[k]) & 1ULL) nv_bits |= (1ULL << k);
            }
            deps_orig_out[j] = nv_bits;
        }
        total_nv = n_good;
    }
    return total_nv;
}

int gnfs_test_filter_c(
    int n_rows,
    int n_cols,
    const int32_t *col_ptr,
    const int32_t *col_rows,
    int *m_act_out,
    int *n_act_out,
    int *n_merges_out,
    int *n_vecs_out,
    int *verified_vecs_out
) {
    if (n_rows <= 0 || n_cols <= 0 || !col_ptr || !col_rows) return -2;
    uint64_t *deps = (uint64_t *)calloc((size_t)n_cols, sizeof(uint64_t));
    if (!deps) return -1;
    GF2Stats gst;
    int m_f = 0, n_f = 0, n_m = 0;
    double tf_ms = 0.0, tla_ms = 0.0;
    int nv = gnfs_filter_and_solve(n_rows, n_cols, col_ptr, col_rows, 0, 0, deps, &gst, &m_f, &n_f, &n_m, &tf_ms, &tla_ms);
    int v_ok = 0;
    if (nv > 0) {
        uint64_t *row_acc = (uint64_t *)calloc((size_t)n_rows, sizeof(uint64_t));
        if (row_acc) {
            uint64_t nz = 0ULL;
            for (int j = 0; j < n_cols; ++j) {
                uint64_t xj = deps[j];
                nz |= xj;
                for (int32_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
                    int32_t r = col_rows[k];
                    if (r >= 0 && r < n_rows) row_acc[r] ^= xj;
                }
            }
            uint64_t bad = 0ULL;
            for (int r = 0; r < n_rows; ++r) bad |= row_acc[r];
            for (int b = 0; b < nv; ++b) {
                if (((nz >> b) & 1ULL) && !((bad >> b) & 1ULL)) ++v_ok;
            }
            free(row_acc);
        }
    }
    if (m_act_out) *m_act_out = (m_f > 0 && n_f > 0 && gst.m_act > 0 && gst.m_act < m_f) ? gst.m_act : m_f;
    if (n_act_out) *n_act_out = (m_f > 0 && n_f > 0 && gst.n_act > 0 && gst.n_act < n_f) ? gst.n_act : n_f;
    if (n_merges_out) *n_merges_out = n_m + gst.n_merges;
    if (n_vecs_out) *n_vecs_out = (nv > 0) ? nv : 0;
    if (verified_vecs_out) *verified_vecs_out = v_ok;
    free(deps);
    return (nv >= 0) ? 0 : -1;
}

typedef struct {
    uint64_t q;
    uint64_t r_q;
    uint8_t field_id;
} SQItem;

typedef struct {
    int64_t a, b;
    uint8_t field_id;
    int32_t n_cols;
    int32_t *cols;
    int n_lp;
    LPEntry lps[8];
    uint8_t is_full;
} GNFSLocalRel;

typedef struct {
    GNFSRel **rels_p;
    int32_t (**rel_lps_p)[4];
    uint8_t **rel_nlp_p;
    int *n_rels_p;
    int *cap_rels_p;
    GHashMap64 *seen_ab;
    GHashMap64 *lp_map;
    uint64_t **lp_prime_p;
    uint8_t **lp_side_p;
    int32_t *cap_lp_info_p;
    int32_t *next_lp_id_p;
    int n_fixed_rows;
    int64_t *cnt_full_p;
    int64_t *cnt_1lp_p;
    int64_t *cnt_2lp_p;
    int *next_check_rels_p;
    int *prev_check_rels_p;
    int *prev_check_ce_p;
    int *cur_excess_p;
    int target_excess;
    volatile int *stop_flag_p;
    int *alloc_fail_p;
    LPPeelScratch *peel_scratch;
    int do_profile;
    double *prof_commit_ms_p;
    double *prof_peel_ms_p;
    int *prof_peel_cnt_p;
} GNFSRelCommitCtx;

static void gnfs_commit_local_rels(
    GNFSRelCommitCtx *ctx,
    GNFSLocalRel *loc,
    int *n_loc_p
) {
    int n_loc = *n_loc_p;
    if (n_loc <= 0) return;
    #pragma omp critical(gnfs_rel_commit)
    {
        double t_cm0 = ctx->do_profile ? omp_get_wtime() : 0.0;
        for (int li = 0; li < n_loc; ++li) {
            GNFSLocalRel *lr = &loc[li];
            int ins = 0;
            uint64_t hk = ab_key(lr->a, lr->b, lr->field_id);
            ghashmap_get_or_add(ctx->seen_ab, hk, 1, &ins);
            if (ins < 0) { *(ctx->alloc_fail_p) = 1; free(lr->cols); continue; }
            if (ins != 1) {
                free(lr->cols);
                continue;
            }
            int32_t tot_c = lr->n_cols + lr->n_lp;
            int32_t *final_cols = lr->cols;
            if (!final_cols) { *(ctx->alloc_fail_p) = 1; continue; }
            int32_t lps_tmp[4] = {0, 0, 0, 0};
            int lp_err = 0;
            for (int u = 0; u < lr->n_lp; ++u) {
                uint64_t lk = (((uint64_t)lr->lps[u].side_idx) << 60) ^ gnfs_mix64(lr->lps[u].p) ^ (lr->lps[u].r * 0x9e3779b97f4a7c15ULL);
                int lins = 0;
                int32_t lpid = ghashmap_get_or_add(ctx->lp_map, lk, *(ctx->next_lp_id_p), &lins);
                if (lins < 0) { lp_err = 1; break; }
                if (lins == 1) {
                    if (lpid >= *(ctx->cap_lp_info_p)) {
                        int32_t nc = (*(ctx->cap_lp_info_p) > 0) ? (*(ctx->cap_lp_info_p) * 2) : 65536;
                        while (nc <= lpid) nc *= 2;
                        uint64_t *np = (uint64_t *)realloc(*(ctx->lp_prime_p), (size_t)nc * sizeof(uint64_t));
                        if (!np) { lp_err = 1; break; }
                        *(ctx->lp_prime_p) = np;
                        uint8_t *ns = (uint8_t *)realloc(*(ctx->lp_side_p), (size_t)nc);
                        if (!ns) { lp_err = 1; break; }
                        *(ctx->lp_side_p) = ns;
                        *(ctx->cap_lp_info_p) = nc;
                    }
                    (*(ctx->lp_prime_p))[lpid] = lr->lps[u].p;
                    (*(ctx->lp_side_p))[lpid] = (uint8_t)lr->lps[u].side_idx;
                    ++(*(ctx->next_lp_id_p));
                }
                final_cols[lr->n_cols + u] = ctx->n_fixed_rows + lpid;
                if (u < 4) lps_tmp[u] = lpid;
            }
            if (lp_err) { *(ctx->alloc_fail_p) = 1; free(final_cols); continue; }
            if (*(ctx->n_rels_p) >= *(ctx->cap_rels_p)) {
                int nc = (*(ctx->cap_rels_p)) * 2;
                GNFSRel *nr = (GNFSRel *)realloc(*(ctx->rels_p), (size_t)nc * sizeof(GNFSRel));
                if (!nr) { *(ctx->alloc_fail_p) = 1; free(final_cols); continue; }
                *(ctx->rels_p) = nr;
                int32_t (*nl)[4] = (int32_t (*)[4])realloc(*(ctx->rel_lps_p), (size_t)nc * sizeof(*nl));
                if (!nl) { *(ctx->alloc_fail_p) = 1; free(final_cols); continue; }
                *(ctx->rel_lps_p) = nl;
                uint8_t *nnp = (uint8_t *)realloc(*(ctx->rel_nlp_p), (size_t)nc);
                if (!nnp) { *(ctx->alloc_fail_p) = 1; free(final_cols); continue; }
                *(ctx->rel_nlp_p) = nnp;
                *(ctx->cap_rels_p) = nc;
            }
            int r_idx = *(ctx->n_rels_p);
            GNFSRel *dst = &(*(ctx->rels_p))[r_idx];
            dst->a = lr->a;
            dst->b = lr->b;
            dst->field_id = lr->field_id;
            dst->n_lp = (uint8_t)lr->n_lp;
            dst->n_cols = tot_c;
            dst->cols = final_cols;
            int n_flat = (lr->n_lp <= 4) ? lr->n_lp : 4;
            for (int u = 0; u < n_flat; ++u) (*(ctx->rel_lps_p))[r_idx][u] = lps_tmp[u];
            (*(ctx->rel_nlp_p))[r_idx] = (uint8_t)lr->n_lp;
            ++(*(ctx->n_rels_p));
            if (lr->is_full) (*(ctx->cnt_full_p))++;
            else if (lr->n_lp == 1) (*(ctx->cnt_1lp_p))++;
            else (*(ctx->cnt_2lp_p))++;
        }
        if (ctx->do_profile) {
            *(ctx->prof_commit_ms_p) += (omp_get_wtime() - t_cm0) * 1000.0;
        }
        int nr_now = *(ctx->n_rels_p);
        if (nr_now >= *(ctx->next_check_rels_p)) {
            double t_pl0 = ctx->do_profile ? omp_get_wtime() : 0.0;
            int ce = compute_lp_peel_excess_fast(
                *(ctx->rels_p), *(ctx->rel_lps_p), *(ctx->rel_nlp_p),
                nr_now, ctx->n_fixed_rows, *(ctx->next_lp_id_p), ctx->peel_scratch
            );
            if (ctx->do_profile) {
                *(ctx->prof_peel_ms_p) += (omp_get_wtime() - t_pl0) * 1000.0;
                ++(*(ctx->prof_peel_cnt_p));
            }
            *(ctx->cur_excess_p) = ce;
            if (ce >= ctx->target_excess) {
                *(ctx->stop_flag_p) = 1;
            } else {
                int gap = ctx->target_excess - ce;
                int step;
                if (ctx->n_fixed_rows < 12000) {
                    if (gap >= 10000) {
                        step = nr_now / 8;
                        if (step > 32768) step = 32768;
                        if (step < 4096) step = 4096;
                    } else if (gap >= 3000) {
                        step = gap / 2;
                        if (step > 8192) step = 8192;
                        if (step < 2048) step = 2048;
                    } else {
                        step = gap / 2;
                        if (step > 1024) step = 1024;
                        if (step < 128) step = 128;
                    }
                } else {
                    int dr = nr_now - *(ctx->prev_check_rels_p);
                    int dce = ce - *(ctx->prev_check_ce_p);
                    if (*(ctx->prev_check_rels_p) > 0 && dce > 0 && dr > 0) {
                        int64_t est = ((int64_t)gap * (int64_t)dr) / (int64_t)dce;
                        int64_t half = est / 2;
                        step = (half > 262144) ? 262144 : (int)half;
                    } else {
                        step = (gap >= 20000) ? (nr_now / 4) : (gap * 2);
                    }
                    if (gap >= 20000) {
                        if (step > 262144) step = 262144;
                        if (step < 32768) step = 32768;
                    } else if (gap >= 3000) {
                        if (step > 65536) step = 65536;
                        if (step < 4096) step = 4096;
                    } else {
                        if (step > 16384) step = 16384;
                        if (step < 1024) step = 1024;
                    }
                }
                *(ctx->prev_check_rels_p) = nr_now;
                *(ctx->prev_check_ce_p) = ce;
                *(ctx->next_check_rels_p) = nr_now + step;
            }
        }
    }
    *n_loc_p = 0;
}

typedef struct {
    mpz_t val0, val1, t1, t2;
    int32_t *rho0, *off0, *rho1, *off1;
    int32_t *td_cols;
    int32_t td_cap;
    int32_t t1_alw0[256], t1_alw1[256], t1_divj0[256], t1_divj1[256];
    GNFSLocalRel *loc;
    int n_loc, cap_loc;
    double loc_sq_setup, loc_td0, loc_td1, loc_cofac;
    long long loc_sq_cnt, loc_surv, loc_p0, loc_p1;
} GNFSTdWork;

void gnfs_cuda_set_nvrtc_path_c(const char *path) {
    gnfs_cuda_set_nvrtc_path_internal(path);
}

static inline void gnfs_fill_gpu_side_input(
    GNFSGpuSideInput *dst,
    const GNFSSide *s,
    double fudge,
    int W,
    int split_idx,
    int bucket_end,
    int use_2lp
) {
    memset(dst, 0, sizeof(*dst));
    double mx_dc = 0.0;
    for (int i = 0; i <= s->deg && i < 6; ++i) {
        double v = fabs(s->dcoeffs[i]);
        if (v > mx_dc) mx_dc = v;
    }
    int fshift = 0;
    if (mx_dc > 0.0) {
        int exp_s = 0;
        (void)frexp(mx_dc, &exp_s);
        if (exp_s > 100) fshift = exp_s - 100;
    }
    for (int i = 0; i < 6; ++i) {
        dst->dc[i] = s->dcoeffs[i];
        dst->fc[i] = (i <= s->deg) ? (float)ldexp(s->dcoeffs[i], -fshift) : 0.0f;
    }
    dst->fc_shift = (float)(s->dcoeffs_shift + fshift);
    dst->_fpad = 0.0f;
    dst->fudge = fudge;
    dst->dcoeffs_shift = s->dcoeffs_shift;
    dst->deg = s->deg;
    dst->split_idx = split_idx;
    dst->bk_e = bucket_end;
    int sp_small = 0;
    while (sp_small < split_idx && (int)s->sieve_p[sp_small] < 256) ++sp_small;
    dst->sp_small = sp_small;
    int sp_w = sp_small;
    while (sp_w < split_idx && (int)s->sieve_p[sp_w] < W) ++sp_w;
    dst->sp_w = sp_w;
    dst->_sp_pad = 0;

    dst->lp_base = 0;
    dst->lp_use_lut = 0;
    for (int c = 0; c < 8; ++c) dst->lp_cut[c] = 0x7FFFFFFF;
    if (bucket_end > split_idx && s->sieve_logp) {
        int base_lp = (int)s->sieve_logp[split_idx];
        int prev_lp = base_lp;
        int mono_ok = 1;
        for (int c = 0; c < 8; ++c) dst->lp_cut[c] = bucket_end;
        for (int k = split_idx + 1; k < bucket_end; ++k) {
            int cur_lp = (int)s->sieve_logp[k];
            if (cur_lp < prev_lp || cur_lp - base_lp > 8) {
                mono_ok = 0;
                break;
            }
            while (prev_lp < cur_lp) {
                int cut_idx = prev_lp - base_lp;
                if (cut_idx >= 0 && cut_idx < 8) dst->lp_cut[cut_idx] = k;
                prev_lp++;
            }
        }
        if (mono_ok) {
            dst->lp_base = base_lp;
            dst->lp_use_lut = 1;
        }
    }

    if (s->deg == 1 && s->c_max_bits <= 124 && s->n_small <= GPU_MAX_SMALL_FB &&
        s->sieve_inv32 && s->sieve_maxq32) {
        int ok0 = 1;
        uint64_t w0[2] = {0ULL, 0ULL}, w1[2] = {0ULL, 0ULL};
        size_t wc0 = 0, wc1 = 0;
        int sgn0 = mpz_sgn(s->coeffs[0]), sgn1 = mpz_sgn(s->coeffs[1]);
        if (sgn0 != 0) {
            if (mpz_sizeinbase(s->coeffs[0], 2) > 124) ok0 = 0;
            else mpz_export(w0, &wc0, -1, sizeof(uint64_t), 0, 0, s->coeffs[0]);
        }
        if (ok0 && sgn1 != 0) {
            if (mpz_sizeinbase(s->coeffs[1], 2) > 124) ok0 = 0;
            else mpz_export(w1, &wc1, -1, sizeof(uint64_t), 0, 0, s->coeffs[1]);
        }
        if (ok0) {
            dst->c0_neg = (sgn0 < 0) ? 1 : 0;
            dst->c0_lo = w0[0];
            dst->c0_hi = (wc0 >= 2) ? w0[1] : 0ULL;
            dst->c1_neg = (sgn1 < 0) ? 1 : 0;
            dst->c1_lo = w1[0];
            dst->c1_hi = (wc1 >= 2) ? w1[1] : 0ULL;
            dst->can_eval_128_gpu = 1;
        }
    }
    if (s->deg >= 2 && s->deg <= 5 && s->c_max_bits <= 188 &&
        s->n_small <= GPU_MAX_SMALL_FB && s->sieve_inv32 && s->sieve_maxq32) {
        int ok_c = 1;
        for (int k = 0; k <= s->deg; ++k) {
            int sgn = mpz_sgn(s->coeffs[k]);
            if (sgn == 0) {
                dst->coeff_lo[k] = 0ULL;
                dst->coeff_mid[k] = 0ULL;
                dst->coeff_hi[k] = 0ULL;
                dst->coeff_neg[k] = 0;
                dst->coeff_bits[k] = 0;
            } else {
                size_t nb = mpz_sizeinbase(s->coeffs[k], 2);
                if (nb > 188) { ok_c = 0; break; }
                uint64_t words[3] = {0ULL, 0ULL, 0ULL};
                size_t wc = 0;
                mpz_export(words, &wc, -1, sizeof(uint64_t), 0, 0, s->coeffs[k]);
                dst->coeff_lo[k] = words[0];
                dst->coeff_mid[k] = (wc >= 2) ? words[1] : 0ULL;
                dst->coeff_hi[k] = (wc >= 3) ? words[2] : 0ULL;
                dst->coeff_neg[k] = (sgn < 0) ? 1 : 0;
                dst->coeff_bits[k] = (int32_t)nb;
            }
        }
        dst->can_eval_256_gpu = ok_c;
    }

    dst->B_bound = (uint64_t)s->B_bound;
    dst->lp1_bound = s->lp1_bound;
    dst->lp2_bound = s->lp2_bound;
    dst->use_2lp = use_2lp ? 1 : 0;
    dst->all_fb_in_bkt = (bucket_end == s->n_sieve) ? 1 : 0;
    dst->n_small = (s->n_small > GPU_MAX_SMALL_FB) ? GPU_MAX_SMALL_FB : s->n_small;
    for (int i = 0; i < dst->n_small; ++i) {
        dst->small_p[i] = s->small_fb[i].p;
        dst->small_r[i] = s->small_fb[i].r;
        dst->small_mu[i] = (s->small_fb[i].p > 1U) ? (uint64_t)(((__uint128_t)1 << 64) / (uint64_t)s->small_fb[i].p) : 0ULL;
    }
    dst->sieve_p = s->sieve_p;
    dst->sieve_r = s->sieve_r;
    dst->sieve_mu64 = s->sieve_mu64;
    dst->sieve_logp = s->sieve_logp;
    dst->sieve_inv32 = s->sieve_inv32;
    dst->sieve_maxq32 = s->sieve_maxq32;
}

int gnfs_gpu_available_c(void) {
    return gnfs_gpu_init_internal();
}

static void gnfs_process_one_gpu_sq(
    int s,
    const SQItem *my_sq,
    const GPUSQDesc *sq_d,
    const GNFSGpuCtx *gpu_ctx,
    const GNFSGpuStreamSlot *sl,
    const GPUSurvivor *svs,
    const uint32_t *surv_perm,
    int32_t p_begin,
    int32_t p_end,
    const GNFSSide *side0,
    const GNFSSide *side1,
    int split_idx0,
    int bucket_end0,
    int split_idx1,
    int bucket_end1,
    int32_t I_q,
    int32_t J_q,
    int32_t logW,
    int use_2lp,
    int do_profile,
    GNFSTdWork *wk
) {
    if (p_begin >= p_end) return;

    int use_t1_rho = ((p_end - p_begin) > 12);
    if (use_t1_rho) {
        double tp_a = do_profile ? omp_get_wtime() : 0.0;
        int dummy_alw0 = 0, dummy_dv0 = 0, dummy_alw1 = 0, dummy_dv1 = 0;
        gnfs_sq_setup_tier1(
            side0, split_idx0, sq_d->u0, sq_d->v0, sq_d->u1, sq_d->v1, I_q,
            wk->rho0, wk->off0, wk->t1_alw0, &dummy_alw0, wk->t1_divj0, &dummy_dv0
        );
        gnfs_sq_setup_tier1(
            side1, split_idx1, sq_d->u0, sq_d->v0, sq_d->u1, sq_d->v1, I_q,
            wk->rho1, wk->off1, wk->t1_alw1, &dummy_alw1, wk->t1_divj1, &dummy_dv1
        );
        if (do_profile) {
            wk->loc_sq_setup += (omp_get_wtime() - tp_a) * 1000.0;
            wk->loc_sq_cnt++;
        }
    }

    uint32_t mbase = (uint32_t)s * 8U;
    int n_alw0 = (int)sl->h_meta_cnt[mbase + 2U]; if (n_alw0 > GPU_MAX_ALW) n_alw0 = GPU_MAX_ALW;
    int n_divj0 = (int)sl->h_meta_cnt[mbase + 3U]; if (n_divj0 > GPU_MAX_DIVJ) n_divj0 = GPU_MAX_DIVJ;
    int n_alw1 = (int)sl->h_meta_cnt[mbase + 6U]; if (n_alw1 > GPU_MAX_ALW) n_alw1 = GPU_MAX_ALW;
    int n_divj1 = (int)sl->h_meta_cnt[mbase + 7U]; if (n_divj1 > GPU_MAX_DIVJ) n_divj1 = GPU_MAX_DIVJ;
    const int32_t *alw0 = sl->h_t2_alw0 + (size_t)s * GPU_MAX_ALW;
    const int32_t *divj0 = sl->h_t2_divj0 + (size_t)s * GPU_MAX_DIVJ;
    const int32_t *alw1 = sl->h_t2_alw1 + (size_t)s * GPU_MAX_ALW;
    const int32_t *divj1 = sl->h_t2_divj1 + (size_t)s * GPU_MAX_DIVJ;

    if (do_profile) wk->loc_surv += (long long)(p_end - p_begin);

    for (int32_t ui = p_begin; ui < p_end; ++ui) {
        const GPUSurvivor *sv = &svs[surv_perm[ui]];
        int j0_r = sv->reg * gpu_ctx->rows_gpu + 1;
        int jr_r = (int)(sv->pos >> logW);
        int x = (int)(sv->pos & (uint16_t)(gpu_ctx->W - 1));
        int64_t j = (int64_t)(j0_r + jr_r);
        if (j < 1 || j > (int64_t)J_q) continue;
        int64_t i_val = (int64_t)x - (int64_t)I_q;
        if (gnfs_gcd64((uint64_t)(i_val > 0 ? i_val : -i_val), (uint64_t)j) != 1ULL) continue;
        int64_t a = sq_d->u0 * i_val + sq_d->u1 * j;
        int64_t b = sq_d->v0 * i_val + sq_d->v1 * j;
        if (b < 0) { a = -a; b = -b; }
        if (b == 0 || a == 0) continue;
        if (gnfs_gcd64((uint64_t)(a > 0 ? a : -a), (uint64_t)b) != 1ULL) continue;

        int32_t n_c_tot = 0;
        wk->td_cols[n_c_tot++] = 0;
        LPEntry lps0[4], lps1[4];
        int n_lp0 = 0, n_lp1 = 0;
        uint8_t full0 = 1, full1 = 1;
        uint64_t rem0 = 0ULL, rem1 = 0ULL;

        double td_t0 = do_profile ? omp_get_wtime() : 0.0;
        int p0 = trial_divide_side_bucket_phase_a(
            side0, 0, a, b, j, (int32_t)x, (int32_t)(j - 1), (int32_t)J_q,
            use_t1_rho ? wk->rho0 : NULL, use_t1_rho ? wk->off0 : NULL, 0ULL, 0ULL,
            split_idx0, bucket_end0, alw0, n_alw0, divj0, n_divj0,
            sv->hits0, (int)sv->cnt0, (int)sv->ovf0,
            wk->val0, wk->t1, wk->t2, use_2lp, &wk->td_cols, &n_c_tot, &wk->td_cap, lps0, &n_lp0, &full0, &rem0
        );
        if (do_profile) {
            double td_t1 = omp_get_wtime();
            wk->loc_td0 += (td_t1 - td_t0) * 1000.0;
            td_t0 = td_t1;
        }
        if (p0 != 1) continue;
        if (do_profile) wk->loc_p0++;

        int p1 = trial_divide_side_bucket_phase_a(
            side1, (int)my_sq->field_id, a, b, j, (int32_t)x, (int32_t)(j - 1), (int32_t)J_q,
            use_t1_rho ? wk->rho1 : NULL, use_t1_rho ? wk->off1 : NULL, my_sq->q, my_sq->r_q,
            split_idx1, bucket_end1, alw1, n_alw1, divj1, n_divj1,
            sv->hits1, (int)sv->cnt1, (int)sv->ovf1,
            wk->val1, wk->t1, wk->t2, use_2lp, &wk->td_cols, &n_c_tot, &wk->td_cap, lps1, &n_lp1, &full1, &rem1
        );
        if (do_profile) {
            double td_t1 = omp_get_wtime();
            wk->loc_td1 += (td_t1 - td_t0) * 1000.0;
            td_t0 = td_t1;
        }
        if (p1 != 1) continue;
        if (do_profile) wk->loc_p1++;

        int fc_ok = (finalize_side_cofactor_and_chars(
                         side0, 0, a, b, rem0, 0ULL, use_2lp,
                         &wk->td_cols, &n_c_tot, &wk->td_cap, lps0, &n_lp0, &full0) == 1 &&
                     finalize_side_cofactor_and_chars(
                         side1, (int)my_sq->field_id, a, b, rem1, my_sq->q, use_2lp,
                         &wk->td_cols, &n_c_tot, &wk->td_cap, lps1, &n_lp1, &full1) == 1);
        if (do_profile) wk->loc_cofac += (omp_get_wtime() - td_t0) * 1000.0;
        if (fc_ok) {
            int n_lp_tot = n_lp0 + n_lp1;
            int tot_c = n_c_tot + n_lp_tot;
            int32_t *col_buf = (int32_t *)malloc((size_t)tot_c * sizeof(int32_t));
            if (col_buf) {
                if (wk->n_loc >= wk->cap_loc) {
                    wk->cap_loc *= 2;
                    wk->loc = (GNFSLocalRel *)realloc(wk->loc, (size_t)wk->cap_loc * sizeof(GNFSLocalRel));
                }
                GNFSLocalRel *lr = &wk->loc[wk->n_loc++];
                lr->a = a; lr->b = b; lr->field_id = my_sq->field_id;
                lr->n_cols = n_c_tot;
                lr->cols = col_buf;
                memcpy(lr->cols, wk->td_cols, (size_t)n_c_tot * sizeof(int32_t));
                lr->n_lp = n_lp_tot;
                for (int u = 0; u < n_lp0; ++u) lr->lps[u] = lps0[u];
                for (int u = 0; u < n_lp1; ++u) lr->lps[n_lp0 + u] = lps1[u];
                lr->is_full = (uint8_t)(full0 && full1);
            }
        }
    }
}

#define GNFS_SQ_BUF_CAP 524288
#define GNFS_SQ_SEG_SPAN 524288ULL

typedef struct {
    int enabled;
    uint64_t next_q;
    uint64_t q_max;
    int cap_sq;
    int total_emitted;
    int has_field2;
    int thr;
    const GNFSSide *side1;
    const GNFSSide *side2;
    uint32_t *base_primes;
    int n_base_primes;
    uint8_t *seg_comp;
    uint64_t *cand_q;
    SQItem *tmp_sq;
    int *tmp_cnt;
} GNFSSqGen;

static void gnfs_sqgen_clear(GNFSSqGen *g) {
    if (!g) return;
    free(g->base_primes);
    free(g->seg_comp);
    free(g->cand_q);
    free(g->tmp_sq);
    free(g->tmp_cnt);
    memset(g, 0, sizeof(*g));
}

static int gnfs_sqgen_init(
    GNFSSqGen *g,
    int B1,
    uint64_t q_max,
    int cap_sq,
    int has_field2,
    int thr,
    const GNFSSide *side1,
    const GNFSSide *side2
) {
    memset(g, 0, sizeof(*g));
    g->enabled = 1;
    g->next_q = (B1 >= 1) ? ((uint64_t)B1 + 1ULL) : 2ULL;
    if (g->next_q < 2ULL) g->next_q = 2ULL;
    g->q_max = q_max;
    g->cap_sq = cap_sq;
    g->has_field2 = has_field2;
    g->thr = thr;
    g->side1 = side1;
    g->side2 = side2;

    int base_lim = (int)sqrt((double)q_max) + 128;
    g->n_base_primes = gnfs_sieve_primes_upto(base_lim, &g->base_primes);
    g->seg_comp = (uint8_t *)malloc((size_t)GNFS_SQ_SEG_SPAN);
    g->cand_q = (uint64_t *)malloc(65536ULL * sizeof(uint64_t));
    g->tmp_sq = (SQItem *)malloc(65536ULL * 10ULL * sizeof(SQItem));
    g->tmp_cnt = (int *)malloc(65536ULL * sizeof(int));
    if (g->n_base_primes < 0 || !g->base_primes || !g->seg_comp || !g->cand_q || !g->tmp_sq || !g->tmp_cnt) {
        gnfs_sqgen_clear(g);
        return -1;
    }
    return 0;
}

static inline int gnfs_sqgen_has_more(const GNFSSqGen *g, int sq_cursor, int n_sq) {
    if (sq_cursor < n_sq) return 1;
    return g->enabled && (g->next_q <= g->q_max) && (g->total_emitted < g->cap_sq);
}

static int gnfs_sqgen_ensure(GNFSSqGen *g, SQItem *sq_list, int *sq_cursor_p, int *n_sq_p, int min_need) {
    if (*n_sq_p - *sq_cursor_p >= min_need) return 1;
    if (!g->enabled || g->next_q > g->q_max || g->total_emitted >= g->cap_sq) {
        return (*n_sq_p > *sq_cursor_p);
    }
    int rem = *n_sq_p - *sq_cursor_p;
    if (rem > 0 && *sq_cursor_p > 0) {
        memmove(sq_list, sq_list + *sq_cursor_p, (size_t)rem * sizeof(SQItem));
    }
    int n_sq = (rem > 0) ? rem : 0;
    *sq_cursor_p = 0;

    while (n_sq < min_need && g->next_q <= g->q_max && g->total_emitted < g->cap_sq && n_sq < GNFS_SQ_BUF_CAP - 16) {
        uint64_t lo = g->next_q;
        uint64_t hi = lo + GNFS_SQ_SEG_SPAN - 1ULL;
        if (hi > g->q_max) hi = g->q_max;
        size_t len = (size_t)(hi - lo + 1ULL);
        memset(g->seg_comp, 0, len);
        for (int bi = 0; bi < g->n_base_primes; ++bi) {
            uint64_t p = (uint64_t)g->base_primes[bi];
            uint64_t pp = p * p;
            if (pp > hi) break;
            uint64_t first = ((lo + p - 1ULL) / p) * p;
            if (first < pp) first = pp;
            for (uint64_t x = first; x <= hi; x += p) g->seg_comp[x - lo] = 1U;
        }
        int n_cand = 0;
        for (size_t i = 0; i < len && n_cand < 65536; ++i) {
            if (!g->seg_comp[i]) g->cand_q[n_cand++] = lo + (uint64_t)i;
        }
        g->next_q = hi + 1ULL;
        if (n_cand == 0) continue;

        #pragma omp parallel for schedule(dynamic, 64) num_threads(g->thr) if(!omp_in_parallel() && g->thr > 1)
        for (int idx = 0; idx < n_cand; ++idx) {
            uint64_t q = g->cand_q[idx];
            int c = 0;
            if (!mpz_divisible_ui_p(g->side1->c_d, q)) {
                uint64_t rts[6];
                int nr = poly_roots_mod_p_u64(g->side1->coeffs, g->side1->deg, q, rts);
                for (int ri = 0; ri < nr; ++ri) g->tmp_sq[idx * 10 + c++] = (SQItem){q, rts[ri], 1U};
            }
            if (g->has_field2 && !mpz_divisible_ui_p(g->side2->c_d, q)) {
                uint64_t rts[6];
                int nr = poly_roots_mod_p_u64(g->side2->coeffs, g->side2->deg, q, rts);
                for (int ri = 0; ri < nr; ++ri) g->tmp_sq[idx * 10 + c++] = (SQItem){q, rts[ri], 2U};
            }
            g->tmp_cnt[idx] = c;
        }
        for (int idx = 0; idx < n_cand && g->total_emitted < g->cap_sq && n_sq < GNFS_SQ_BUF_CAP; ++idx) {
            for (int k = 0; k < g->tmp_cnt[idx] && g->total_emitted < g->cap_sq && n_sq < GNFS_SQ_BUF_CAP; ++k) {
                sq_list[n_sq++] = g->tmp_sq[idx * 10 + k];
                g->total_emitted++;
            }
        }
    }
    *n_sq_p = n_sq;
    return n_sq > 0;
}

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
    double skew_hint,
    int use_mont_sqrt,
    int use_gpu,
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

    int skip_cut = (B0 >= 16000 && B1 >= 16000) ? 29 : 13;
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

    /* Lazy segmented Special-Q generator: eliminates 4-10s upfront prime sieve stall */
    SQItem *sq_list = NULL;
    int n_sq = 0;
    GNFSSqGen sqg;
    memset(&sqg, 0, sizeof(sqg));
    if (use_special_q) {
        int cap_sq = (B1 >= 3600000) ? 36000000 : ((B1 >= 2400000) ? 24000000 : ((B1 >= 1050000) ? 15000000 : ((B1 >= 860000) ? 6000000 : ((B1 >= 740000) ? 5242880 : ((B1 >= 600000) ? 2621440 : ((B1 >= 520000) ? 1400000 : ((B1 >= 450000) ? 800000 : 524288)))))));
        sq_list = (SQItem *)malloc((size_t)GNFS_SQ_BUF_CAP * sizeof(SQItem));
        if (!sq_list) {
            side_clear(&side0); side_clear(&side1); if (has_field2) side_clear(&side2);
            return -1;
        }
        uint64_t q_max = (uint64_t)B1 * ((B1 >= 2400000) ? 280ULL : ((B1 >= 1050000) ? 260ULL : ((B1 >= 860000) ? 140ULL : ((B1 >= 740000) ? 120ULL : ((B1 >= 600000) ? 80ULL : ((B1 >= 520000) ? 48ULL : 40ULL)))))) + 200000ULL;
        uint64_t q_cap = (B1 >= 3600000) ? 950000000ULL : ((B1 >= 2400000) ? 600000000ULL : ((B1 >= 1050000) ? 360000000ULL : ((B1 >= 860000) ? 140000000ULL : ((B1 >= 740000) ? 100000000ULL : ((B1 >= 600000) ? 60000000ULL : ((B1 >= 520000) ? 30000000ULL : ((B1 >= 450000) ? 18000000ULL : ((B1 >= 350000) ? 14000000ULL : 10000000ULL))))))));
        if (q_max > q_cap) q_max = q_cap;
        if (gnfs_sqgen_init(&sqg, B1, q_max, cap_sq, has_field2, thr, &side1, &side2) != 0) {
            free(sq_list);
            side_clear(&side0); side_clear(&side1); if (has_field2) side_clear(&side2);
            return -1;
        }
    }

    double t_setup_end = omp_get_wtime();

    const char *prof_env = getenv("GNFS_PROFILE");
    int do_profile = (prof_env != NULL && prof_env[0] != '\0' && prof_env[0] != '0');
    double prof_sq_setup_ms = 0.0, prof_norm_ms = 0.0, prof_t1_ms = 0.0, prof_t2_ms = 0.0;
    double prof_scan_ms = 0.0, prof_td0_ms = 0.0, prof_td1_ms = 0.0, prof_cofac_ms = 0.0;
    double prof_filter_ms = 0.0, prof_gpu_sync_ms = 0.0, prof_gpu_sort_ms = 0.0, prof_gpu_launch_ms = 0.0, prof_gpu_omp_ms = 0.0;
    double prof_gpu_k_setup_ms = 0.0, prof_gpu_k_sieve_ms = 0.0, prof_gpu_k_f0_ms = 0.0, prof_gpu_k_f1_ms = 0.0;
    double prof_commit_ms = 0.0, prof_peel_ms = 0.0;
    int prof_peel_cnt = 0;
    long long prof_sq_done = 0, prof_surv = 0, prof_pass0 = 0, prof_pass1 = 0;

    int cap_rels = n_fixed_rows * 3 + 4096;
    GNFSRel *rels = (GNFSRel *)malloc((size_t)cap_rels * sizeof(GNFSRel));
    int32_t (*rel_lps)[4] = (int32_t (*)[4])malloc((size_t)cap_rels * sizeof(*rel_lps));
    uint8_t *rel_nlp = (uint8_t *)malloc((size_t)cap_rels);
    LPPeelScratch peel_scratch;
    memset(&peel_scratch, 0, sizeof(peel_scratch));
    GHashMap64 seen_ab, lp_map;
    memset(&seen_ab, 0, sizeof(seen_ab));
    memset(&lp_map, 0, sizeof(lp_map));
    size_t init_hm = (n_fixed_rows >= 250000) ? (1ULL << 21) : ((n_fixed_rows >= 60000) ? (1ULL << 20) : ((n_fixed_rows >= 12000) ? (1ULL << 18) : 32768ULL));
    int32_t cap_lp_info = (n_fixed_rows >= 250000) ? (1 << 21) : ((n_fixed_rows >= 60000) ? (1 << 20) : 65536);
    uint64_t *lp_prime = (uint64_t *)malloc((size_t)cap_lp_info * sizeof(uint64_t));
    uint8_t *lp_side = (uint8_t *)malloc((size_t)cap_lp_info);
    if (!rels || !rel_lps || !rel_nlp || !lp_prime || !lp_side || ghashmap_init(&seen_ab, init_hm) != 0 || ghashmap_init(&lp_map, init_hm) != 0) {
        free(rels); free(rel_lps); free(rel_nlp); free(lp_prime); free(lp_side); lp_peel_scratch_free(&peel_scratch);
        ghashmap_free(&seen_ab); ghashmap_free(&lp_map); gnfs_sqgen_clear(&sqg); free(sq_list);
        side_clear(&side0); side_clear(&side1); if (has_field2) side_clear(&side2);
        return -1;
    }

    int n_rels = 0;
    int32_t next_lp_id = 0;
    int64_t cnt_full = 0, cnt_1lp = 0, cnt_2lp = 0;
    volatile int stop_flag = 0;
    int target_excess = (n_fixed_rows >= 12000) ? 128 : 48;
    int next_check_rels = (n_fixed_rows >= 12000) ? (n_fixed_rows * 2) : (n_fixed_rows + 80);
    int prev_check_rels = 0;
    int prev_check_ce = -1000000000;
    int cur_excess = -1000;

    int line_b_cursor = 1;
    int sq_cursor = 0;
    int alloc_fail = 0;

    double fudge0;
    if (use_2lp && side0.B_bound >= 4000) {
        fudge0 = side0.skip_bits + fmin(log2((double)side0.lp2_bound) - 4.0, log2((double)side0.lp1_bound) + 12.5);
    } else {
        fudge0 = side0.skip_bits + log2((double)side0.lp1_bound) + (use_2lp ? ((side0.deg >= 2) ? 9.5 : 8.5) : 5.5);
        double max_f0 = side0.skip_bits + log2((double)side0.lp2_bound) + 5.5;
        if (fudge0 > max_f0) fudge0 = max_f0;
    }

    double fudge1;
    if (use_2lp && side1.B_bound >= 4000) {
        fudge1 = side1.skip_bits + fmin(log2((double)side1.lp2_bound) - 4.0, log2((double)side1.lp1_bound) + 12.5);
    } else {
        fudge1 = side1.skip_bits + log2((double)side1.lp1_bound) + (use_2lp ? 9.5 : 5.5);
        double max_f1 = side1.skip_bits + log2((double)side1.lp2_bound) + 5.5;
        if (fudge1 > max_f1) fudge1 = max_f1;
    }

    double fudge2 = 0.0;
    if (has_field2) {
        if (use_2lp && side2.B_bound >= 4000) {
            fudge2 = side2.skip_bits + fmin(log2((double)side2.lp2_bound) - 4.0, log2((double)side2.lp1_bound) + 12.5);
        } else {
            fudge2 = side2.skip_bits + log2((double)side2.lp1_bound) + (use_2lp ? 9.5 : 5.5);
            double max_f2 = side2.skip_bits + log2((double)side2.lp2_bound) + 5.5;
            if (fudge2 > max_f2) fudge2 = max_f2;
        }
    }

    if (use_special_q && use_2lp) {
        double extra_f = 0.0;
        if (B1 >= 5200000) {
            extra_f = 24.0;
        } else if (B1 >= 3600000) {
            extra_f = 22.8;
        } else if (B1 >= 2400000) {
            extra_f = 21.5;
        } else if (B1 >= 1050000) {
            extra_f = 18.5;
        } else if (B1 >= 860000) {
            extra_f = 15.0;
        } else if (B1 >= 740000) {
            extra_f = 14.0;
        } else if (B1 >= 600000) {
            extra_f = 13.5;
        } else if (B1 >= 520000) {
            extra_f = 12.2;
        } else if (B1 >= 410000) {
            extra_f = 10.5;
        } else if (B1 >= 355000) {
            extra_f = 7.5;
        } else if (B1 >= 310000) {
            extra_f = 5.2;
        } else if (B1 >= 260000) {
            extra_f = 4.8;
        } else if (B1 >= 220000) {
            extra_f = 5.5;
        }
        fudge0 += extra_f;
        fudge1 += extra_f;
        fudge2 += extra_f;
    }

    /* Special-Q power-of-2 grid fitting 32KB L1d region with 15-bit pos */
    int I_q = (A_lim <= 512) ? 512 : ((A_lim <= 1024) ? 1024 : ((A_lim <= 2048) ? 2048 : ((A_lim <= 4096) ? 4096 : 8192)));
    int W = 2 * I_q;
    int logW = (W == 1024) ? 10 : ((W == 2048) ? 11 : ((W == 4096) ? 12 : ((W == 8192) ? 13 : 14)));
    int J_q = (B_lim < 4096) ? B_lim : 4096;
    if (J_q < 64) J_q = 64;
    const int REG_SIZE = 32768;
    int R_ROWS = REG_SIZE / W; /* 2 when W=16384, 4 when W=8192, 8 when W=4096, 16 when W=2048, 32 when W=1024 */
    int n_reg = (J_q + R_ROWS - 1) / R_ROWS;
    int use_2level = (use_special_q && n_reg > 64);
    int n_sb = (n_reg > 512) ? 16 : 8;
    int super_span = use_2level ? ((n_reg + n_sb - 1) / n_sb) : n_reg;
    int n_fine_bkt = use_2level ? super_span : n_reg;
    uint8_t reg_to_sb[2048];
    uint16_t reg_to_local[2048];
    memset(reg_to_sb, 0, sizeof(reg_to_sb));
    memset(reg_to_local, 0, sizeof(reg_to_local));
    for (int rg = 0; rg < n_reg && rg < 2048; ++rg) {
        int sb = use_2level ? (rg / super_span) : 0;
        reg_to_sb[rg] = (uint8_t)sb;
        reg_to_local[rg] = (uint16_t)(use_2level ? (rg - sb * super_span) : rg);
    }

    int split_idx0 = 0;
    while (split_idx0 < side0.n_sieve && (int)side0.sieve_fb[split_idx0].p < W) ++split_idx0;
    int bucket_end0 = (side0.n_sieve < 131072) ? side0.n_sieve : 131072;
    int sp_q1_0 = 0;
    while (sp_q1_0 < split_idx0 && (int)side0.sieve_p[sp_q1_0] < (W >> 2)) ++sp_q1_0;
    int sp_q2_0 = sp_q1_0;
    while (sp_q2_0 < split_idx0 && (int)side0.sieve_p[sp_q2_0] < (W >> 1)) ++sp_q2_0;

    int split_idx1 = 0;
    while (split_idx1 < side1.n_sieve && (int)side1.sieve_fb[split_idx1].p < W) ++split_idx1;
    int bucket_end1 = (side1.n_sieve < 131072) ? side1.n_sieve : 131072;
    int sp_q1_1 = 0;
    while (sp_q1_1 < split_idx1 && (int)side1.sieve_p[sp_q1_1] < (W >> 2)) ++sp_q1_1;
    int sp_q2_1 = sp_q1_1;
    while (sp_q2_1 < split_idx1 && (int)side1.sieve_p[sp_q2_1] < (W >> 1)) ++sp_q2_1;

    int split_idx2 = 0, bucket_end2 = 0, sp_q1_2 = 0, sp_q2_2 = 0;
    if (has_field2) {
        while (split_idx2 < side2.n_sieve && (int)side2.sieve_fb[split_idx2].p < W) ++split_idx2;
        bucket_end2 = (side2.n_sieve < 131072) ? side2.n_sieve : 131072;
        while (sp_q1_2 < split_idx2 && (int)side2.sieve_p[sp_q1_2] < (W >> 2)) ++sp_q1_2;
        sp_q2_2 = sp_q1_2;
        while (sp_q2_2 < split_idx2 && (int)side2.sieve_p[sp_q2_2] < (W >> 1)) ++sp_q2_2;
    }

    int solved = 0;
    double total_linalg_ms = 0.0;
    double total_sqrt_ms = 0.0;
    int last_m_act = 0, last_n_act = 0;

    GNFSRelCommitCtx rc_ctx = {
        &rels, &rel_lps, &rel_nlp, &n_rels, &cap_rels, &seen_ab, &lp_map,
        &lp_prime, &lp_side, &cap_lp_info, &next_lp_id, n_fixed_rows,
        &cnt_full, &cnt_1lp, &cnt_2lp, &next_check_rels, &prev_check_rels, &prev_check_ce,
        &cur_excess, target_excess, &stop_flag, &alloc_fail,
        &peel_scratch, do_profile, &prof_commit_ms, &prof_peel_ms, &prof_peel_cnt
    };

    int gpu_split_p = (B1 >= 200000 && W <= 8192) ? GPU_REG_SIZE : W;
    int gpu_split_idx0 = 0;
    while (gpu_split_idx0 < side0.n_sieve && (int)side0.sieve_fb[gpu_split_idx0].p < gpu_split_p) ++gpu_split_idx0;
    int gpu_split_idx1 = 0;
    while (gpu_split_idx1 < side1.n_sieve && (int)side1.sieve_fb[gpu_split_idx1].p < gpu_split_p) ++gpu_split_idx1;
    int gpu_bucket_end0 = (side0.n_sieve < 524288) ? side0.n_sieve : 524288;
    int gpu_bucket_end1 = (side1.n_sieve < 524288) ? side1.n_sieve : 524288;

    int gpu_active = (use_gpu && use_special_q && !has_field2 &&
                      W >= 256 && W <= GPU_REG_SIZE && (W & (W - 1)) == 0 &&
                      gpu_bucket_end0 <= 524288 && gpu_bucket_end1 <= 524288 &&
                      gnfs_gpu_available_c());
    GNFSGpuCtx *gpu_ctx = NULL;
    GNFSGpuSideInput gsi0, gsi1;
    int req_bsq = (B1 < 50000) ? 16 : ((B1 < 220000) ? 64 : 128);
    int alloc_bsq = req_bsq;
    GNFSTdWork *gpu_wks = NULL;
    uint32_t *gpu_surv_perm = NULL;
    int32_t *gpu_sq_off = NULL, *gpu_sq_cnt = NULL;
    if (gpu_active) {
        gnfs_fill_gpu_side_input(&gsi0, &side0, fudge0, W, gpu_split_idx0, gpu_bucket_end0, use_2lp);
        gnfs_fill_gpu_side_input(&gsi1, &side1, fudge1, W, gpu_split_idx1, gpu_bucket_end1, use_2lp);
        gpu_ctx = gnfs_gpu_create_ctx(req_bsq, W, I_q, J_q, logW, &gsi0, &gsi1, do_profile);
        if (!gpu_ctx) {
            gpu_active = 0;
        } else {
            alloc_bsq = gpu_ctx->B_sq;
            gpu_wks = (GNFSTdWork *)calloc((size_t)thr, sizeof(GNFSTdWork));
            gpu_surv_perm = (uint32_t *)malloc((size_t)GPU_MAX_HOST_SURV * sizeof(uint32_t));
            gpu_sq_off = (int32_t *)malloc((size_t)(gpu_ctx->B_sq + 1) * sizeof(int32_t));
            gpu_sq_cnt = (int32_t *)malloc((size_t)gpu_ctx->B_sq * sizeof(int32_t));
            if (!gpu_wks || !gpu_surv_perm || !gpu_sq_off || !gpu_sq_cnt) {
                free(gpu_wks); free(gpu_surv_perm); free(gpu_sq_off); free(gpu_sq_cnt);
                gpu_wks = NULL; gpu_surv_perm = NULL; gpu_sq_off = NULL; gpu_sq_cnt = NULL;
                gnfs_gpu_destroy_ctx(gpu_ctx);
                gpu_ctx = NULL;
                gpu_active = 0;
            } else {
                for (int t = 0; t < thr; ++t) {
                    GNFSTdWork *w = &gpu_wks[t];
                    mpz_init(w->val0); mpz_init(w->val1); mpz_init(w->t1); mpz_init(w->t2);
                    w->rho0 = (int32_t *)malloc((size_t)(gpu_split_idx0 + 1) * sizeof(int32_t));
                    w->off0 = (int32_t *)malloc((size_t)(gpu_split_idx0 + 1) * sizeof(int32_t));
                    w->rho1 = (int32_t *)malloc((size_t)(gpu_split_idx1 + 1) * sizeof(int32_t));
                    w->off1 = (int32_t *)malloc((size_t)(gpu_split_idx1 + 1) * sizeof(int32_t));
                    w->td_cap = 256;
                    w->td_cols = (int32_t *)malloc(256 * sizeof(int32_t));
                    w->cap_loc = 128;
                    w->loc = (GNFSLocalRel *)malloc(128 * sizeof(GNFSLocalRel));
                }
            }
        }
    }

    while (!solved && omp_get_wtime() < deadline && !alloc_fail) {
        stop_flag = (cur_excess >= target_excess);
        if (!stop_flag && ((use_special_q && !gnfs_sqgen_has_more(&sqg, sq_cursor, n_sq)) || (!use_special_q && line_b_cursor > B_lim))) {
            break;
        }

        if (gpu_active && !stop_flag) {
            SQItem slot_sqs[2][512];
            GPUSQDesc slot_descs[2][512];
            int slot_pending[2] = {0, 0};
            int B_sq = gpu_ctx->B_sq;
            if (B_sq > 512) B_sq = 512;
            int cur = 0;

            #define GPU_POP_AND_LAUNCH(sl_idx) do { \
                double _tl0 = do_profile ? omp_get_wtime() : 0.0; \
                if (n_sq - sq_cursor < B_sq) gnfs_sqgen_ensure(&sqg, sq_list, &sq_cursor, &n_sq, B_sq); \
                int _nb = 0; \
                while (_nb < B_sq && sq_cursor < n_sq) { \
                    SQItem _it = sq_list[sq_cursor++]; \
                    int64_t _u0, _v0, _u1, _v1; \
                    gauss_reduce_special_q_skewed((int64_t)_it.q, (int64_t)_it.r_q, skew_hint, &_u0, &_v0, &_u1, &_v1); \
                    uint64_t _qm = (_it.q > 1ULL) ? (uint64_t)(((__uint128_t)1 << 64) / _it.q) : 0ULL; \
                    slot_sqs[sl_idx][_nb] = _it; \
                    slot_descs[sl_idx][_nb] = (GPUSQDesc){_u0, _v0, _u1, _v1, _it.q, _qm, fast_log2_pos((double)_it.q)}; \
                    _nb++; \
                } \
                if (_nb > 0 && gnfs_gpu_launch_batch(gpu_ctx, sl_idx, slot_descs[sl_idx], _nb, 2) == 0) { \
                    slot_pending[sl_idx] = 1; \
                } \
                if (do_profile) prof_gpu_launch_ms += (omp_get_wtime() - _tl0) * 1000.0; \
            } while (0)

            GPU_POP_AND_LAUNCH(0);
            if (!stop_flag && omp_get_wtime() < deadline && gnfs_sqgen_has_more(&sqg, sq_cursor, n_sq)) {
                GPU_POP_AND_LAUNCH(1);
            }
            while ((slot_pending[0] || slot_pending[1]) && !alloc_fail) {
                int nxt = cur ^ 1;
                if (slot_pending[cur]) {
                    uint32_t n_surv = 0U;
                    double t_gs0 = do_profile ? omp_get_wtime() : 0.0;
                    int sy_rc = gnfs_gpu_sync_slot_hdr(gpu_ctx, cur, &n_surv);
                    if (do_profile) prof_gpu_sync_ms += (omp_get_wtime() - t_gs0) * 1000.0;
                    if (sy_rc != 0) {
                        slot_pending[cur] = 0;
                        break;
                    }
                    slot_pending[cur] = 0;
                    int batch_n = gpu_ctx->slots[cur].n_launched;

                    if (!stop_flag && omp_get_wtime() < deadline && gnfs_sqgen_has_more(&sqg, sq_cursor, n_sq) && !slot_pending[nxt]) {
                        GPU_POP_AND_LAUNCH(nxt);
                    }

                    if (n_surv > 0U) {
                        double t_gsrt0 = do_profile ? omp_get_wtime() : 0.0;
                        const GPUSurvivor *svs = gpu_ctx->slots[cur].h_surv;
                        memset(gpu_sq_cnt, 0, (size_t)batch_n * sizeof(int32_t));
                        for (uint32_t si = 0; si < n_surv; ++si) {
                            int32_t ql = svs[si].sq_local;
                            if (ql >= 0 && ql < batch_n) gpu_sq_cnt[ql]++;
                        }
                        gpu_sq_off[0] = 0;
                        for (int s = 0; s < batch_n; ++s) {
                            gpu_sq_off[s + 1] = gpu_sq_off[s] + gpu_sq_cnt[s];
                            gpu_sq_cnt[s] = gpu_sq_off[s];
                        }
                        for (uint32_t si = 0; si < n_surv; ++si) {
                            int32_t ql = svs[si].sq_local;
                            if (ql >= 0 && ql < batch_n) gpu_surv_perm[gpu_sq_cnt[ql]++] = si;
                        }
                        if (do_profile) prof_gpu_sort_ms += (omp_get_wtime() - t_gsrt0) * 1000.0;

                        double t_gomp0 = do_profile ? omp_get_wtime() : 0.0;
                        const GNFSGpuStreamSlot *sl = &gpu_ctx->slots[cur];
                        int gpu_thr = (n_surv < 32U) ? 1 : ((thr > 8) ? 8 : thr);
                        if (gpu_thr < 1) gpu_thr = 1;
                        #pragma omp parallel num_threads(gpu_thr) if(gpu_thr > 1)
                        {
                            int tid = omp_get_thread_num();
                            GNFSTdWork *wk = &gpu_wks[tid];
                            #pragma omp for schedule(dynamic, 1) nowait
                            for (int s = 0; s < batch_n; ++s) {
                                if (stop_flag || omp_get_wtime() >= deadline) continue;
                                gnfs_process_one_gpu_sq(
                                    s, &slot_sqs[cur][s], &slot_descs[cur][s], gpu_ctx, sl,
                                    svs, gpu_surv_perm, gpu_sq_off[s], gpu_sq_off[s + 1],
                                    &side0, &side1, gpu_split_idx0, gpu_bucket_end0, gpu_split_idx1, gpu_bucket_end1,
                                    I_q, J_q, logW, use_2lp, do_profile, wk
                                );
                            }
                        }
                        for (int t = 0; t < gpu_thr; ++t) {
                            if (gpu_wks[t].n_loc > 0) {
                                gnfs_commit_local_rels(&rc_ctx, gpu_wks[t].loc, &gpu_wks[t].n_loc);
                            }
                        }
                        if (do_profile) prof_gpu_omp_ms += (omp_get_wtime() - t_gomp0) * 1000.0;
                    }
                    if (!stop_flag && omp_get_wtime() < deadline && gnfs_sqgen_has_more(&sqg, sq_cursor, n_sq)) {
                        GPU_POP_AND_LAUNCH(cur);
                    }
                    if (do_profile) {
                        prof_sq_done += (long long)batch_n;
                        prof_surv += (long long)n_surv;
                    }
                }
                cur = nxt;
            }
            for (int t = 0; t < thr; ++t) {
                if (gpu_wks[t].n_loc > 0) {
                    gnfs_commit_local_rels(&rc_ctx, gpu_wks[t].loc, &gpu_wks[t].n_loc);
                }
            }
            #undef GPU_POP_AND_LAUNCH

            if (do_profile) {
                for (int t = 0; t < thr; ++t) {
                    prof_sq_setup_ms += gpu_wks[t].loc_sq_setup;
                    prof_td0_ms += gpu_wks[t].loc_td0;
                    prof_td1_ms += gpu_wks[t].loc_td1;
                    prof_cofac_ms += gpu_wks[t].loc_cofac;
                    prof_pass0 += gpu_wks[t].loc_p0;
                    prof_pass1 += gpu_wks[t].loc_p1;
                    gpu_wks[t].loc_sq_setup = gpu_wks[t].loc_td0 = gpu_wks[t].loc_td1 = gpu_wks[t].loc_cofac = 0.0;
                    gpu_wks[t].loc_p0 = gpu_wks[t].loc_p1 = 0;
                }
            }
        } else {
        #pragma omp parallel num_threads(thr) if(!stop_flag)
        {
            mpz_t val0, val1, val2, t1, t2;
            mpz_init(val0); mpz_init(val1); mpz_init(val2); mpz_init(t1); mpz_init(t2);

            int row_w = use_special_q ? W : (2 * A_lim + 1);
            int sieve_blk = use_special_q ? REG_SIZE : ((row_w > 16384) ? 16384 : row_w);
            uint8_t *buf0 = (uint8_t *)malloc((size_t)sieve_blk);
            uint8_t *buf1 = (uint8_t *)malloc((size_t)sieve_blk);
            uint8_t *buf2 = has_field2 ? (uint8_t *)malloc((size_t)sieve_blk) : NULL;

            int32_t *td_cols = (int32_t *)malloc(256 * sizeof(int32_t));
            int32_t td_cap = 256;

            int max_alg_split = (has_field2 && split_idx2 > split_idx1) ? split_idx2 : split_idx1;
            int32_t *rho0 = use_special_q ? (int32_t *)malloc((size_t)(split_idx0 + 1) * sizeof(int32_t)) : NULL;
            int32_t *off0 = use_special_q ? (int32_t *)malloc((size_t)(split_idx0 + 1) * sizeof(int32_t)) : NULL;
            int32_t *off_reg0 = use_special_q ? (int32_t *)malloc((size_t)(split_idx0 + 1) * sizeof(int32_t)) : NULL;
            int32_t *rho1 = use_special_q ? (int32_t *)malloc((size_t)(max_alg_split + 1) * sizeof(int32_t)) : NULL;
            int32_t *off1 = use_special_q ? (int32_t *)malloc((size_t)(max_alg_split + 1) * sizeof(int32_t)) : NULL;
            int32_t *off_reg1 = use_special_q ? (int32_t *)malloc((size_t)(max_alg_split + 1) * sizeof(int32_t)) : NULL;

            double loc_sq_setup = 0.0, loc_norm = 0.0, loc_t1 = 0.0, loc_t2 = 0.0;
            double loc_scan = 0.0, loc_td0 = 0.0, loc_td1 = 0.0, loc_cofac = 0.0;
            long long loc_sq_cnt = 0, loc_surv = 0, loc_p0 = 0, loc_p1 = 0;

            SQBucket *bkt0 = use_special_q ? (SQBucket *)calloc((size_t)n_fine_bkt, sizeof(SQBucket)) : NULL;
            SQBucket *bkt1 = use_special_q ? (SQBucket *)calloc((size_t)n_fine_bkt, sizeof(SQBucket)) : NULL;
            SQSuperBucket *sbkt0 = use_2level ? (SQSuperBucket *)calloc((size_t)n_sb, sizeof(SQSuperBucket)) : NULL;
            SQSuperBucket *sbkt1 = use_2level ? (SQSuperBucket *)calloc((size_t)n_sb, sizeof(SQSuperBucket)) : NULL;
            int32_t *lp_end0 = use_special_q ? (int32_t *)malloc((size_t)n_fine_bkt * GNFS_LP_STRIDE * sizeof(int32_t)) : NULL;
            int32_t *lp_end1 = use_special_q ? (int32_t *)malloc((size_t)n_fine_bkt * GNFS_LP_STRIDE * sizeof(int32_t)) : NULL;

            uint64_t surv_bits[512];
            memset(surv_bits, 0, sizeof(surv_bits));
            int32_t *pos_to_surv = use_special_q ? (int32_t *)malloc((size_t)REG_SIZE * sizeof(int32_t)) : NULL;
            int cap_surv = 4096;
            int32_t *surv_pos = use_special_q ? (int32_t *)malloc((size_t)cap_surv * sizeof(int32_t)) : NULL;
            int32_t *surv_hits0 = use_special_q ? (int32_t *)malloc((size_t)cap_surv * 32ULL * sizeof(int32_t)) : NULL;
            int32_t *surv_hits1 = use_special_q ? (int32_t *)malloc((size_t)cap_surv * 32ULL * sizeof(int32_t)) : NULL;
            uint8_t *surv_cnt0 = use_special_q ? (uint8_t *)malloc((size_t)cap_surv) : NULL;
            uint8_t *surv_cnt1 = use_special_q ? (uint8_t *)malloc((size_t)cap_surv) : NULL;
            uint8_t *surv_ovf0 = use_special_q ? (uint8_t *)malloc((size_t)cap_surv) : NULL;
            uint8_t *surv_ovf1 = use_special_q ? (uint8_t *)malloc((size_t)cap_surv) : NULL;

            int32_t always0[256], always1[256], divj0[256], divj1[256];
            int32_t t1_alw0[256], t1_alw1[256], t1_divj0[256], t1_divj1[256];

            GNFSLocalRel *loc = (GNFSLocalRel *)malloc(128 * sizeof(GNFSLocalRel));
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
                                double ml0 = estimate_max_log2_homog_fast(&side0, s0, s1, b, b);
                                double ml1 = estimate_max_log2_homog_fast(&side1, s0, s1, b, b);
                                int th0 = (int)llround(ml0 - fudge0);
                                int th1 = (int)llround(ml1 - fudge1);
                                if (th0 < 1) th0 = 1;
                                if (th0 > 120) th0 = 120;
                                if (th1 < 1) th1 = 1;
                                if (th1 > 120) th1 = 120;
                                memset(buf0 + seg, (uint8_t)(128 - th0), (size_t)sl);
                                memset(buf1 + seg, (uint8_t)(128 - th1), (size_t)sl);
                                if (has_field2) {
                                    double ml2 = estimate_max_log2_homog_fast(&side2, s0, s1, b, b);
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
                                        int n_lp_tot = n_lp0 + n_lp1;
                                        int tot_c = n_c_tot + n_lp_tot;
                                        int32_t *col_buf = (int32_t *)malloc((size_t)tot_c * sizeof(int32_t));
                                        if (col_buf) {
                                            if (n_loc >= cap_loc) {
                                                cap_loc *= 2;
                                                loc = (GNFSLocalRel *)realloc(loc, (size_t)cap_loc * sizeof(GNFSLocalRel));
                                            }
                                            GNFSLocalRel *lr = &loc[n_loc++];
                                            lr->a = a; lr->b = b; lr->field_id = 1U;
                                            lr->n_cols = n_c_tot;
                                            lr->cols = col_buf;
                                            memcpy(lr->cols, td_cols, (size_t)n_c_tot * sizeof(int32_t));
                                            lr->n_lp = n_lp_tot;
                                            for (int u = 0; u < lr->n_lp; ++u) lr->lps[u] = lps[u];
                                            lr->is_full = (uint8_t)(full0 && full1);
                                        }
                                    }
                                }
                                if (hit2) {
                                    int32_t n_c_tot = 0;
                                    if (append_col(&td_cols, &n_c_tot, &td_cap, 1) != 0) continue; /* field 2 parity row 1 */
                                    n_lp0 = 0; n_lp1 = 0; full0 = 1; full1 = 1;
                                    if (trial_divide_side(&side0, 0, a, b, 0ULL, 0ULL, val0, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps, &n_lp0, &full0) == 1 &&
                                        trial_divide_side(&side2, 2, a, b, 0ULL, 0ULL, val2, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps + n_lp0, &n_lp1, &full1) == 1) {
                                        int n_lp_tot = n_lp0 + n_lp1;
                                        int tot_c = n_c_tot + n_lp_tot;
                                        int32_t *col_buf = (int32_t *)malloc((size_t)tot_c * sizeof(int32_t));
                                        if (col_buf) {
                                            if (n_loc >= cap_loc) {
                                                cap_loc *= 2;
                                                loc = (GNFSLocalRel *)realloc(loc, (size_t)cap_loc * sizeof(GNFSLocalRel));
                                            }
                                            GNFSLocalRel *lr = &loc[n_loc++];
                                            lr->a = a; lr->b = b; lr->field_id = 2U;
                                            lr->n_cols = n_c_tot;
                                            lr->cols = col_buf;
                                            memcpy(lr->cols, td_cols, (size_t)n_c_tot * sizeof(int32_t));
                                            lr->n_lp = n_lp_tot;
                                            for (int u = 0; u < lr->n_lp; ++u) lr->lps[u] = lps[u];
                                            lr->is_full = (uint8_t)(full0 && full1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    /* ---------- SPECIAL-Q TWO-TIER BUCKET LATTICE SIEVE MODE ---------- */
                    SQItem my_sq;
                    int got_sq = 0;
                    #pragma omp critical(gnfs_work_pop)
                    {
                        if (!stop_flag) {
                            if (sq_cursor >= n_sq) gnfs_sqgen_ensure(&sqg, sq_list, &sq_cursor, &n_sq, 64);
                            if (sq_cursor < n_sq) {
                                my_sq = sq_list[sq_cursor++];
                                got_sq = 1;
                            }
                        }
                    }
                    if (!got_sq) break;

                    const GNFSSide *alg_sd = (my_sq.field_id == 1U) ? &side1 : &side2;
                    double f_alg = (my_sq.field_id == 1U) ? fudge1 : fudge2;
                    int alg_split = (my_sq.field_id == 1U) ? split_idx1 : split_idx2;
                    int alg_q1 = (my_sq.field_id == 1U) ? sp_q1_1 : sp_q1_2;
                    int alg_q2 = (my_sq.field_id == 1U) ? sp_q2_1 : sp_q2_2;
                    int alg_bk_end = (my_sq.field_id == 1U) ? bucket_end1 : bucket_end2;

                    double tp_a = do_profile ? omp_get_wtime() : 0.0;
                    int64_t u0, v0, u1, v1;
                    gauss_reduce_special_q_skewed((int64_t)my_sq.q, (int64_t)my_sq.r_q, skew_hint, &u0, &v0, &u1, &v1);

                    int n_always0 = 0, n_always1 = 0, n_divj0 = 0, n_divj1 = 0;
                    int n_t1_alw0 = 0, n_t1_alw1 = 0, n_t1_divj0 = 0, n_t1_divj1 = 0;
                    int tier2_overflow_setup = 0;

                    if (use_2level) {
                        gnfs_sq_setup_side_2level(
                            &side0, split_idx0, bucket_end0, u0, v0, u1, v1,
                            W, I_q, J_q, logW, n_sb, reg_to_sb,
                            rho0, off0, t1_alw0, &n_t1_alw0, t1_divj0, &n_t1_divj0,
                            always0, &n_always0, divj0, &n_divj0, &tier2_overflow_setup,
                            sbkt0
                        );
                        gnfs_sq_setup_side_2level(
                            alg_sd, alg_split, alg_bk_end, u0, v0, u1, v1,
                            W, I_q, J_q, logW, n_sb, reg_to_sb,
                            rho1, off1, t1_alw1, &n_t1_alw1, t1_divj1, &n_t1_divj1,
                            always1, &n_always1, divj1, &n_divj1, &tier2_overflow_setup,
                            sbkt1
                        );
                    } else {
                        gnfs_sq_setup_side(
                            &side0, split_idx0, bucket_end0, u0, v0, u1, v1,
                            W, I_q, J_q, logW, n_reg,
                            rho0, off0, t1_alw0, &n_t1_alw0, t1_divj0, &n_t1_divj0,
                            always0, &n_always0, divj0, &n_divj0, &tier2_overflow_setup,
                            bkt0, lp_end0
                        );
                        gnfs_sq_setup_side(
                            alg_sd, alg_split, alg_bk_end, u0, v0, u1, v1,
                            W, I_q, J_q, logW, n_reg,
                            rho1, off1, t1_alw1, &n_t1_alw1, t1_divj1, &n_t1_divj1,
                            always1, &n_always1, divj1, &n_divj1, &tier2_overflow_setup,
                            bkt1, lp_end1
                        );
                    }
                    if (do_profile) {
                        loc_sq_setup += (omp_get_wtime() - tp_a) * 1000.0;
                        loc_sq_cnt++;
                    }

                    double log2_q = fast_log2_pos((double)my_sq.q);
                    int n_outer_sb = use_2level ? n_sb : 1;
                    for (int sb = 0; sb < n_outer_sb && !stop_flag && omp_get_wtime() < deadline; ++sb) {
                        int reg_base = use_2level ? (sb * super_span) : 0;
                        int reg_cnt = use_2level ? (n_reg - reg_base) : n_reg;
                        if (use_2level && reg_cnt > super_span) reg_cnt = super_span;
                        if (reg_cnt <= 0) break;
                        if (use_2level) {
                            double tp_sc0 = do_profile ? omp_get_wtime() : 0.0;
                            gnfs_scatter_super_bucket(&sbkt0[sb], reg_to_local, reg_cnt, bkt0, lp_end0);
                            gnfs_scatter_super_bucket(&sbkt1[sb], reg_to_local, reg_cnt, bkt1, lp_end1);
                            if (do_profile) loc_sq_setup += (omp_get_wtime() - tp_sc0) * 1000.0;
                        }
                        for (int lr = 0; lr < reg_cnt && !stop_flag && omp_get_wtime() < deadline; ++lr) {
                            int reg = reg_base + lr;
                            int j0 = reg * R_ROWS + 1;
                        int rows = J_q - j0 + 1;
                        if (rows > R_ROWS) rows = R_ROWS;
                        int reg_cells = rows * W;

                        /* ---------- SIDE 0 L1d-RESIDENT PASS ---------- */
                        double tp0 = do_profile ? omp_get_wtime() : 0.0;
                        for (int jr = 0; jr < rows; ++jr) {
                            int j = j0 + jr;
                            int rbase = jr * W;
                            for (int seg = 0; seg < W; seg += 256) {
                                int sl = (seg + 256 <= W) ? 256 : (W - seg);
                                int64_t iL = (int64_t)seg - (int64_t)I_q;
                                int64_t iR = iL + (int64_t)(sl - 1);
                                int64_t aL = u0 * iL + u1 * (int64_t)j;
                                int64_t bL = v0 * iL + v1 * (int64_t)j;
                                int64_t aR = u0 * iR + u1 * (int64_t)j;
                                int64_t bR = v0 * iR + v1 * (int64_t)j;
                                double ml0 = estimate_max_log2_homog_fast(&side0, aL, aR, bL, bR);
                                int th0 = (int)llround(ml0 - fudge0);
                                if (th0 < 1) th0 = 1;
                                if (th0 > 120) th0 = 120;
                                memset(buf0 + rbase + seg, (uint8_t)(128 - th0), (size_t)sl);
                            }
                        }
                        if (do_profile) {
                            double tp1 = omp_get_wtime();
                            loc_norm += (tp1 - tp0) * 1000.0;
                            tp0 = tp1;
                        }

                        for (int hi = 0; hi < n_always0; ++hi) {
                            uint8_t lp = side0.sieve_logp[always0[hi]];
                            for (int p = 0; p < reg_cells; ++p) buf0[p] += lp;
                        }
                        for (int hi = 0; hi < n_divj0; ++hi) {
                            int32_t k = divj0[hi];
                            int32_t p = (int32_t)side0.sieve_p[k];
                            uint8_t lp = side0.sieve_logp[k];
                            for (int jr = 0; jr < rows; ++jr) {
                                if (((j0 + jr) % p) == 0) {
                                    uint8_t *rp = buf0 + jr * W;
                                    for (int x = 0; x < W; ++x) rp[x] += lp;
                                }
                            }
                        }

                        memcpy(off_reg0, off0, (size_t)split_idx0 * sizeof(int32_t));
                        gnfs_t1_sieve_region(
                            &side0, buf0, sp_q1_0, sp_q2_0, split_idx0, W, rows, j0, reg_cells,
                            rho0, off0, t1_alw0, n_t1_alw0, t1_divj0, n_t1_divj0
                        );
                        if (do_profile) {
                            double tp1 = omp_get_wtime();
                            loc_t1 += (tp1 - tp0) * 1000.0;
                            tp0 = tp1;
                        }
                        gnfs_t2_apply_region(buf0, bkt0[lr].items, lp_end0 + (size_t)lr * GNFS_LP_STRIDE);
                        if (do_profile) {
                            loc_t2 += (omp_get_wtime() - tp0) * 1000.0;
                        }

                        /* ---------- SIDE 1 L1d-RESIDENT PASS ---------- */
                        tp0 = do_profile ? omp_get_wtime() : 0.0;
                        for (int jr = 0; jr < rows; ++jr) {
                            int j = j0 + jr;
                            int rbase = jr * W;
                            for (int seg = 0; seg < W; seg += 256) {
                                int sl = (seg + 256 <= W) ? 256 : (W - seg);
                                int64_t iL = (int64_t)seg - (int64_t)I_q;
                                int64_t iR = iL + (int64_t)(sl - 1);
                                int64_t aL = u0 * iL + u1 * (int64_t)j;
                                int64_t bL = v0 * iL + v1 * (int64_t)j;
                                int64_t aR = u0 * iR + u1 * (int64_t)j;
                                int64_t bR = v0 * iR + v1 * (int64_t)j;
                                double ml1 = estimate_max_log2_homog_fast(alg_sd, aL, aR, bL, bR) - log2_q;
                                int th1 = (int)llround(ml1 - f_alg);
                                if (th1 < 1) th1 = 1;
                                if (th1 > 120) th1 = 120;
                                memset(buf1 + rbase + seg, (uint8_t)(128 - th1), (size_t)sl);
                            }
                        }
                        if (do_profile) {
                            double tp1 = omp_get_wtime();
                            loc_norm += (tp1 - tp0) * 1000.0;
                            tp0 = tp1;
                        }

                        for (int hi = 0; hi < n_always1; ++hi) {
                            uint8_t lp = alg_sd->sieve_logp[always1[hi]];
                            for (int p = 0; p < reg_cells; ++p) buf1[p] += lp;
                        }
                        for (int hi = 0; hi < n_divj1; ++hi) {
                            int32_t k = divj1[hi];
                            int32_t p = (int32_t)alg_sd->sieve_p[k];
                            uint8_t lp = alg_sd->sieve_logp[k];
                            for (int jr = 0; jr < rows; ++jr) {
                                if (((j0 + jr) % p) == 0) {
                                    uint8_t *rp = buf1 + jr * W;
                                    for (int x = 0; x < W; ++x) rp[x] += lp;
                                }
                            }
                        }

                        memcpy(off_reg1, off1, (size_t)alg_split * sizeof(int32_t));
                        gnfs_t1_sieve_region(
                            alg_sd, buf1, alg_q1, alg_q2, alg_split, W, rows, j0, reg_cells,
                            rho1, off1, t1_alw1, n_t1_alw1, t1_divj1, n_t1_divj1
                        );
                        if (do_profile) {
                            double tp1 = omp_get_wtime();
                            loc_t1 += (tp1 - tp0) * 1000.0;
                            tp0 = tp1;
                        }
                        gnfs_t2_apply_region(buf1, bkt1[lr].items, lp_end1 + (size_t)lr * GNFS_LP_STRIDE);
                        if (do_profile) {
                            double tp1 = omp_get_wtime();
                            loc_t2 += (tp1 - tp0) * 1000.0;
                            tp0 = tp1;
                        }

                        /* 5. Collect joint survivors via AVX2 (or SWAR fallback) + 4KB L1d bitset */
                        int n_surv = 0;
                        int pos = 0;
                        #ifdef __AVX2__
                        for (; pos + 32 <= reg_cells; pos += 32) {
                            __m256i v0 = _mm256_loadu_si256((const __m256i *)(buf0 + pos));
                            __m256i v1 = _mm256_loadu_si256((const __m256i *)(buf1 + pos));
                            uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(v0, v1));
                            while (m != 0U) {
                                int b_idx = __builtin_ctz(m);
                                int ppos = pos + b_idx;
                                m &= (m - 1U);
                                if (n_surv >= cap_surv) {
                                    int nc = cap_surv * 2;
                                    surv_pos = (int32_t *)realloc(surv_pos, (size_t)nc * sizeof(int32_t));
                                    surv_hits0 = (int32_t *)realloc(surv_hits0, (size_t)nc * 32ULL * sizeof(int32_t));
                                    surv_hits1 = (int32_t *)realloc(surv_hits1, (size_t)nc * 32ULL * sizeof(int32_t));
                                    surv_cnt0 = (uint8_t *)realloc(surv_cnt0, (size_t)nc);
                                    surv_cnt1 = (uint8_t *)realloc(surv_cnt1, (size_t)nc);
                                    surv_ovf0 = (uint8_t *)realloc(surv_ovf0, (size_t)nc);
                                    surv_ovf1 = (uint8_t *)realloc(surv_ovf1, (size_t)nc);
                                    cap_surv = nc;
                                }
                                int si = n_surv++;
                                surv_pos[si] = ppos;
                                surv_cnt0[si] = 0;
                                surv_cnt1[si] = 0;
                                surv_ovf0[si] = (uint8_t)tier2_overflow_setup;
                                surv_ovf1[si] = (uint8_t)tier2_overflow_setup;
                                pos_to_surv[ppos] = si;
                                surv_bits[(uint32_t)ppos >> 6] |= (1ULL << ((uint32_t)ppos & 63U));
                            }
                        }
                        #endif
                        for (; pos + 8 <= reg_cells; pos += 8) {
                            uint64_t w0, w1;
                            memcpy(&w0, buf0 + pos, 8);
                            memcpy(&w1, buf1 + pos, 8);
                            uint64_t m = (w0 & w1) & 0x8080808080808080ULL;
                            while (m != 0ULL) {
                                int b_idx = __builtin_ctzll(m) >> 3;
                                int ppos = pos + b_idx;
                                m &= (m - 1ULL);
                                if (n_surv >= cap_surv) {
                                    int nc = cap_surv * 2;
                                    surv_pos = (int32_t *)realloc(surv_pos, (size_t)nc * sizeof(int32_t));
                                    surv_hits0 = (int32_t *)realloc(surv_hits0, (size_t)nc * 32ULL * sizeof(int32_t));
                                    surv_hits1 = (int32_t *)realloc(surv_hits1, (size_t)nc * 32ULL * sizeof(int32_t));
                                    surv_cnt0 = (uint8_t *)realloc(surv_cnt0, (size_t)nc);
                                    surv_cnt1 = (uint8_t *)realloc(surv_cnt1, (size_t)nc);
                                    surv_ovf0 = (uint8_t *)realloc(surv_ovf0, (size_t)nc);
                                    surv_ovf1 = (uint8_t *)realloc(surv_ovf1, (size_t)nc);
                                    cap_surv = nc;
                                }
                                int si = n_surv++;
                                surv_pos[si] = ppos;
                                surv_cnt0[si] = 0;
                                surv_cnt1[si] = 0;
                                surv_ovf0[si] = (uint8_t)tier2_overflow_setup;
                                surv_ovf1[si] = (uint8_t)tier2_overflow_setup;
                                pos_to_surv[ppos] = si;
                                surv_bits[(uint32_t)ppos >> 6] |= (1ULL << ((uint32_t)ppos & 63U));
                            }
                        }
                        if (do_profile) {
                            loc_scan += (omp_get_wtime() - tp0) * 1000.0;
                            loc_surv += n_surv;
                        }

                        if (n_surv == 0) continue;

                        /* 6. Recover Tier-2 FB hits in ONE linear pass over buckets via 4KB surv_bits */
                        {
                            const uint32_t *bk0 = bkt0[lr].items;
                            int nb0 = bkt0[lr].len;
                            for (int bi = 0; bi < nb0; ++bi) {
                                uint32_t e = bk0[bi];
                                uint32_t ppos = e & 0x7FFFU;
                                if (surv_bits[ppos >> 6] & (1ULL << (ppos & 63U))) {
                                    int si = pos_to_surv[ppos];
                                    uint8_t c = surv_cnt0[si];
                                    if (c < 32U) {
                                        surv_hits0[(size_t)si * 32ULL + c] = (int32_t)(e >> 15);
                                        surv_cnt0[si] = (uint8_t)(c + 1U);
                                    } else {
                                        surv_ovf0[si] = 1U;
                                    }
                                }
                            }
                            const uint32_t *bk1 = bkt1[lr].items;
                            int nb1 = bkt1[lr].len;
                            for (int bi = 0; bi < nb1; ++bi) {
                                uint32_t e = bk1[bi];
                                uint32_t ppos = e & 0x7FFFU;
                                if (surv_bits[ppos >> 6] & (1ULL << (ppos & 63U))) {
                                    int si = pos_to_surv[ppos];
                                    uint8_t c = surv_cnt1[si];
                                    if (c < 32U) {
                                        surv_hits1[(size_t)si * 32ULL + c] = (int32_t)(e >> 15);
                                        surv_cnt1[si] = (uint8_t)(c + 1U);
                                    } else {
                                        surv_ovf1[si] = 1U;
                                    }
                                }
                            }
                            for (int si = 0; si < n_surv; ++si) {
                                surv_bits[(uint32_t)surv_pos[si] >> 6] = 0ULL;
                            }
                        }

                        /* 7. Two-phase survivor verification (zero-div Tier-1 TD + defer Brent Rho & quad chars until BOTH sides pass) */
                        for (int si = 0; si < n_surv; ++si) {
                            int ppos = surv_pos[si];
                            int jr = ppos >> logW;
                            int x = ppos & (W - 1);
                            int64_t j = (int64_t)(j0 + jr);
                            int64_t i_val = (int64_t)x - (int64_t)I_q;
                            if (gnfs_gcd64((uint64_t)(i_val > 0 ? i_val : -i_val), (uint64_t)j) != 1ULL) continue;
                            int64_t a = u0 * i_val + u1 * j;
                            int64_t b = v0 * i_val + v1 * j;
                            if (b < 0) { a = -a; b = -b; }
                            if (b == 0 || a == 0) continue;
                            if (gnfs_gcd64((uint64_t)(a > 0 ? a : -a), (uint64_t)b) != 1ULL) continue;

                            int32_t n_c_tot = 0;
                            td_cols[n_c_tot++] = has_field2 ? ((my_sq.field_id == 1U) ? 0 : 1) : 0;

                            LPEntry lps0[4], lps1[4];
                            int n_lp0 = 0, n_lp1 = 0;
                            uint8_t full0 = 1, full1 = 1;
                            uint64_t rem0 = 0ULL, rem1 = 0ULL;

                            double td_t0 = do_profile ? omp_get_wtime() : 0.0;
                            int p0 = trial_divide_side_bucket_phase_a(
                                &side0, 0, a, b, j, (int32_t)x, (int32_t)jr, (int32_t)R_ROWS, rho0, off_reg0,
                                0ULL, 0ULL,
                                split_idx0, bucket_end0, always0, n_always0, divj0, n_divj0,
                                surv_hits0 + (size_t)si * 32ULL, (int)surv_cnt0[si], (int)surv_ovf0[si],
                                val0, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps0, &n_lp0, &full0, &rem0
                            );
                            if (do_profile) {
                                double td_t1 = omp_get_wtime();
                                loc_td0 += (td_t1 - td_t0) * 1000.0;
                                td_t0 = td_t1;
                            }
                            if (p0 != 1) continue;
                            if (do_profile) loc_p0++;

                            int p1 = trial_divide_side_bucket_phase_a(
                                alg_sd, (int)my_sq.field_id, a, b, j, (int32_t)x, (int32_t)jr, (int32_t)R_ROWS, rho1, off_reg1,
                                my_sq.q, my_sq.r_q,
                                alg_split, alg_bk_end, always1, n_always1, divj1, n_divj1,
                                surv_hits1 + (size_t)si * 32ULL, (int)surv_cnt1[si], (int)surv_ovf1[si],
                                val1, t1, t2, use_2lp, &td_cols, &n_c_tot, &td_cap, lps1, &n_lp1, &full1, &rem1
                            );
                            if (do_profile) {
                                double td_t1 = omp_get_wtime();
                                loc_td1 += (td_t1 - td_t0) * 1000.0;
                                td_t0 = td_t1;
                            }
                            if (p1 != 1) continue;
                            if (do_profile) loc_p1++;

                            int fc_ok = (finalize_side_cofactor_and_chars(
                                             &side0, 0, a, b, rem0, 0ULL, use_2lp,
                                             &td_cols, &n_c_tot, &td_cap, lps0, &n_lp0, &full0) == 1 &&
                                         finalize_side_cofactor_and_chars(
                                             alg_sd, (int)my_sq.field_id, a, b, rem1, my_sq.q, use_2lp,
                                             &td_cols, &n_c_tot, &td_cap, lps1, &n_lp1, &full1) == 1);
                            if (do_profile) loc_cofac += (omp_get_wtime() - td_t0) * 1000.0;
                            if (fc_ok) {
                                int n_lp_tot = n_lp0 + n_lp1;
                                int tot_c = n_c_tot + n_lp_tot;
                                int32_t *col_buf = (int32_t *)malloc((size_t)tot_c * sizeof(int32_t));
                                if (col_buf) {
                                    if (n_loc >= cap_loc) {
                                        cap_loc *= 2;
                                        loc = (GNFSLocalRel *)realloc(loc, (size_t)cap_loc * sizeof(GNFSLocalRel));
                                    }
                                    GNFSLocalRel *lr = &loc[n_loc++];
                                    lr->a = a; lr->b = b; lr->field_id = my_sq.field_id;
                                    lr->n_cols = n_c_tot;
                                    lr->cols = col_buf;
                                    memcpy(lr->cols, td_cols, (size_t)n_c_tot * sizeof(int32_t));
                                    lr->n_lp = n_lp_tot;
                                    for (int u = 0; u < n_lp0; ++u) lr->lps[u] = lps0[u];
                                    for (int u = 0; u < n_lp1; ++u) lr->lps[n_lp0 + u] = lps1[u];
                                    lr->is_full = (uint8_t)(full0 && full1);
                                }
                            }
                        }
                        }
                    }
                }

                /* Flush local batch into shared rels + dedup + LP index */
                if (n_loc >= 32 || (n_loc > 0 && stop_flag)) {
                    gnfs_commit_local_rels(&rc_ctx, loc, &n_loc);
                }
            }

            if (n_loc > 0) {
                gnfs_commit_local_rels(&rc_ctx, loc, &n_loc);
            }

            if (do_profile) {
                #pragma omp critical(gnfs_prof_reduce)
                {
                    prof_sq_setup_ms += loc_sq_setup;
                    prof_norm_ms += loc_norm;
                    prof_t1_ms += loc_t1;
                    prof_t2_ms += loc_t2;
                    prof_scan_ms += loc_scan;
                    prof_td0_ms += loc_td0;
                    prof_td1_ms += loc_td1;
                    prof_cofac_ms += loc_cofac;
                    prof_sq_done += loc_sq_cnt;
                    prof_surv += loc_surv;
                    prof_pass0 += loc_p0;
                    prof_pass1 += loc_p1;
                }
            }

            if (use_special_q && bkt0 && bkt1) {
                for (int r = 0; r < n_fine_bkt; ++r) { free(bkt0[r].items); free(bkt1[r].items); }
            }
            if (use_2level && sbkt0 && sbkt1) {
                for (int s = 0; s < n_sb; ++s) { free(sbkt0[s].items); free(sbkt1[s].items); }
            }
            free(bkt0); free(bkt1);
            free(sbkt0); free(sbkt1);
            free(lp_end0); free(lp_end1);
            free(pos_to_surv); free(surv_pos);
            free(surv_hits0); free(surv_hits1);
            free(surv_cnt0); free(surv_cnt1); free(surv_ovf0); free(surv_ovf1);
            free(loc);
            free(buf0); free(buf1); free(buf2); free(td_cols);
            free(rho0); free(off0); free(off_reg0);
            free(rho1); free(off1); free(off_reg1);
            mpz_clear(val0); mpz_clear(val1); mpz_clear(val2); mpz_clear(t1); mpz_clear(t2);
        }
        }

        double t_pl_end0 = do_profile ? omp_get_wtime() : 0.0;
        cur_excess = compute_lp_peel_excess_fast(rels, rel_lps, rel_nlp, n_rels, n_fixed_rows, next_lp_id, &peel_scratch);
        if (do_profile) {
            prof_peel_ms += (omp_get_wtime() - t_pl_end0) * 1000.0;
            prof_peel_cnt++;
        }
        if (cur_excess < 4) {
            target_excess += 16;
            if ((use_special_q && !gnfs_sqgen_has_more(&sqg, sq_cursor, n_sq)) || (!use_special_q && line_b_cursor > B_lim)) break;
            continue;
        }

        /* Quick O(n_rels) LP singleton peel -> CSC matrix -> Cavallar 2/3/4-way filter -> Block Lanczos */
        int32_t *lp_deg = (int32_t *)calloc((size_t)(next_lp_id > 0 ? next_lp_id : 1), sizeof(int32_t));
        int32_t *lp_xor = (int32_t *)calloc((size_t)(next_lp_id > 0 ? next_lp_id : 1), sizeof(int32_t));
        uint8_t *act_rel = (uint8_t *)malloc((size_t)n_rels);
        int32_t *peel_q = (int32_t *)malloc((size_t)(next_lp_id > 0 ? next_lp_id : 1) * sizeof(int32_t));
        int32_t *lp_remap = (int32_t *)malloc((size_t)(next_lp_id > 0 ? next_lp_id : 1) * sizeof(int32_t));
        int32_t *act_rel_idx = (int32_t *)malloc((size_t)n_rels * sizeof(int32_t));
        if (!lp_deg || !lp_xor || !act_rel || !peel_q || !lp_remap || !act_rel_idx) {
            free(lp_deg); free(lp_xor); free(act_rel); free(peel_q); free(lp_remap); free(act_rel_idx);
            alloc_fail = 1;
            break;
        }
        memset(act_rel, 1, (size_t)n_rels);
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
        int pqh = 0, pqt = 0;
        for (int i = 0; i < next_lp_id; ++i) {
            if (lp_deg[i] == 1) peel_q[pqt++] = i;
        }
        while (pqh < pqt) {
            int lp = peel_q[pqh++];
            if (lp_deg[lp] != 1) continue;
            int r = lp_xor[lp];
            if (r < 0 || r >= n_rels || !act_rel[r]) continue;
            act_rel[r] = 0;
            for (int k = 0; k < rels[r].n_cols; ++k) {
                int32_t c = rels[r].cols[k];
                if (c >= n_fixed_rows) {
                    int l2 = c - n_fixed_rows;
                    lp_deg[l2]--;
                    lp_xor[l2] ^= r;
                    if (lp_deg[l2] == 1) peel_q[pqt++] = l2;
                }
            }
        }

        int n_act_lps = 0;
        for (int i = 0; i < next_lp_id; ++i) {
            if (lp_deg[i] > 0) lp_remap[i] = n_fixed_rows + n_act_lps++;
            else lp_remap[i] = -1;
        }
        int n_act_rels = 0;
        size_t nnz = 0;
        for (int r = 0; r < n_rels; ++r) {
            if (act_rel[r]) {
                act_rel_idx[n_act_rels++] = r;
                nnz += (size_t)rels[r].n_cols;
            }
        }
        free(lp_deg); free(lp_xor); free(act_rel); free(peel_q);

        int tot_rows = n_fixed_rows + n_act_lps;
        int32_t *col_ptr = (int32_t *)malloc((size_t)(n_act_rels + 1) * sizeof(int32_t));
        int32_t *col_rows = (int32_t *)malloc((nnz > 0 ? nnz : 1ULL) * sizeof(int32_t));
        uint64_t *deps_out = (uint64_t *)calloc((size_t)(n_act_rels > 0 ? n_act_rels : 1), sizeof(uint64_t));
        if (!col_ptr || !col_rows || !deps_out) {
            free(col_ptr); free(col_rows); free(deps_out);
            free(lp_remap); free(act_rel_idx);
            alloc_fail = 1;
            break;
        }
        size_t wpos = 0;
        for (int j = 0; j < n_act_rels; ++j) {
            int r = act_rel_idx[j];
            col_ptr[j] = (int32_t)wpos;
            for (int k = 0; k < rels[r].n_cols; ++k) {
                int32_t c = rels[r].cols[k];
                col_rows[wpos++] = (c < n_fixed_rows) ? c : lp_remap[c - n_fixed_rows];
            }
        }
        col_ptr[n_act_rels] = (int32_t)wpos;
        free(lp_remap);

        /* Reclaim sieve VRAM before GPU Block Lanczos so large >=1M-row solves use full GPU memory */
        if (gpu_ctx) {
            prof_gpu_k_setup_ms += gpu_ctx->k_setup_ms;
            prof_gpu_k_sieve_ms += gpu_ctx->k_sieve_ms;
            prof_gpu_k_f0_ms += gpu_ctx->k_filt0_ms;
            prof_gpu_k_f1_ms += gpu_ctx->k_filt1_ms;
            gnfs_gpu_destroy_ctx(gpu_ctx);
            gpu_ctx = NULL;
        }

        GF2Stats gst;
        memset(&gst, 0, sizeof(gst));
        int m_filt = tot_rows, n_filt = n_act_rels, n_m_filt = 0;
        double tf_ms = 0.0, tla_ms = 0.0;
        int nv = (n_act_rels > tot_rows)
            ? gnfs_filter_and_solve(tot_rows, n_act_rels, col_ptr, col_rows, thr, use_gpu && gnfs_gpu_available_c(), deps_out, &gst, &m_filt, &n_filt, &n_m_filt, &tf_ms, &tla_ms)
            : 0;
        total_linalg_ms += tf_ms + tla_ms;
        prof_filter_ms += tf_ms;
        last_m_act = (gst.m_act > 0 && gst.m_act < m_filt) ? gst.m_act : m_filt;
        last_n_act = (gst.n_act > 0 && gst.n_act < n_filt) ? gst.n_act : n_filt;
        free(col_ptr);
        free(col_rows);

        if (nv > 0) {
            FiltColWt ord[64];
            for (int vi = 0; vi < nv; ++vi) {
                uint64_t vm = 1ULL << vi;
                int32_t w = 0;
                for (int j = 0; j < n_act_rels; ++j) {
                    if (deps_out[j] & vm) ++w;
                }
                ord[vi] = (FiltColWt){vi, w};
            }
            /* Sort ascending by Hamming weight (try lightest dependencies first) */
            for (int a = 0; a < nv; ++a) {
                for (int b = a + 1; b < nv; ++b) {
                    if (ord[b].wt < ord[a].wt) {
                        FiltColWt t = ord[a]; ord[a] = ord[b]; ord[b] = t;
                    }
                }
            }
            int n_try = (nv < 16) ? nv : 16;
            int conc_w = (n_act_rels >= 60000 && n_act_rels < 550000 && side1.deg <= 4 && thr >= 16 && n_try >= 4) ? 4
                       : ((n_act_rels >= 2048 && thr >= 8 && n_try >= 2) ? 2 : 1);
            int seq_sqrt = (n_act_rels >= 2048 || n_try <= 1 || thr <= 1);
            int sqrt_found = 0;

            double tsq0 = omp_get_wtime();
            if (conc_w >= 2) {
                for (int base = 0; base < n_try && !sqrt_found && omp_get_wtime() < deadline; base += conc_w) {
                    int rem = n_try - base;
                    int cur_w = (rem < conc_w) ? rem : conc_w;
                    if (cur_w <= 1) {
                        mpz_t loc_fac;
                        mpz_init(loc_fac);
                        int *chosen = (int *)malloc((size_t)n_act_rels * sizeof(int));
                        if (chosen) {
                            int vi = ord[base].col;
                            uint64_t vm = 1ULL << vi;
                            int nc = 0;
                            for (int j = 0; j < n_act_rels; ++j) {
                                if (deps_out[j] & vm) chosen[nc++] = act_rel_idx[j];
                            }
                            if (extract_gnfs_factor_from_rel_subset_ex(
                                    N, m_root, &side0, &side1, has_field2 ? &side2 : NULL,
                                    rels, chosen, nc, lp_prime, lp_side, n_fixed_rows, next_lp_id,
                                    use_mont_sqrt, NULL, thr, loc_fac) == 1) {
                                mpz_set(factor_out, loc_fac);
                                sqrt_found = 1;
                            }
                            free(chosen);
                        }
                        mpz_clear(loc_fac);
                    } else {
                        int sub_thr = thr / cur_w;
                        if (sub_thr < 1) sub_thr = 1;
                        volatile int wave_abort = 0;
                        int prev_lvl = omp_get_max_active_levels();
                        omp_set_max_active_levels(2);
                        #pragma omp parallel num_threads(cur_w)
                        {
                            int tid = omp_get_thread_num();
                            int oi = base + tid;
                            mpz_t loc_fac;
                            mpz_init(loc_fac);
                            int *chosen = (int *)malloc((size_t)n_act_rels * sizeof(int));
                            if (chosen && omp_get_wtime() < deadline) {
                                int vi = ord[oi].col;
                                uint64_t vm = 1ULL << vi;
                                int nc = 0;
                                for (int j = 0; j < n_act_rels; ++j) {
                                    if (deps_out[j] & vm) chosen[nc++] = act_rel_idx[j];
                                }
                                int f_rc = extract_gnfs_factor_from_rel_subset_ex(
                                    N, m_root, &side0, &side1, has_field2 ? &side2 : NULL,
                                    rels, chosen, nc, lp_prime, lp_side, n_fixed_rows, next_lp_id,
                                    use_mont_sqrt, &wave_abort, sub_thr, loc_fac
                                );
                                if (f_rc == 1) {
                                    #pragma omp critical(gnfs_sqrt_win)
                                    {
                                        if (!sqrt_found) {
                                            mpz_set(factor_out, loc_fac);
                                            sqrt_found = 1;
                                            #pragma omp atomic write
                                            wave_abort = 1;
                                        }
                                    }
                                }
                            }
                            free(chosen);
                            mpz_clear(loc_fac);
                        }
                        omp_set_max_active_levels(prev_lvl);
                    }
                }
            } else if (seq_sqrt) {
                mpz_t loc_fac;
                mpz_init(loc_fac);
                int *chosen = (int *)malloc((size_t)n_act_rels * sizeof(int));
                for (int oi = 0; oi < n_try && chosen && omp_get_wtime() < deadline; ++oi) {
                    int vi = ord[oi].col;
                    uint64_t vm = 1ULL << vi;
                    int nc = 0;
                    for (int j = 0; j < n_act_rels; ++j) {
                        if (deps_out[j] & vm) chosen[nc++] = act_rel_idx[j];
                    }
                    if (extract_gnfs_factor_from_rel_subset_ex(
                            N, m_root, &side0, &side1, has_field2 ? &side2 : NULL,
                            rels, chosen, nc, lp_prime, lp_side, n_fixed_rows, next_lp_id,
                            use_mont_sqrt, NULL, thr, loc_fac) == 1) {
                        mpz_set(factor_out, loc_fac);
                        sqrt_found = 1;
                        break;
                    }
                }
                free(chosen);
                mpz_clear(loc_fac);
            } else {
                int sqrt_thr = (thr < 4) ? thr : 4;
                if (sqrt_thr > n_try) sqrt_thr = n_try;
                volatile int par_found = 0;
                #pragma omp parallel num_threads(sqrt_thr)
                {
                    mpz_t loc_fac;
                    mpz_init(loc_fac);
                    int *chosen = (int *)malloc((size_t)n_act_rels * sizeof(int));
                    #pragma omp for schedule(dynamic, 1)
                    for (int oi = 0; oi < n_try; ++oi) {
                        int done = 0;
                        #pragma omp atomic read
                        done = par_found;
                        if (done || omp_get_wtime() >= deadline || !chosen) continue;
                        int vi = ord[oi].col;
                        uint64_t vm = 1ULL << vi;
                        int nc = 0;
                        for (int j = 0; j < n_act_rels; ++j) {
                            if (deps_out[j] & vm) chosen[nc++] = act_rel_idx[j];
                        }
                        int f_rc = extract_gnfs_factor_from_rel_subset_ex(
                            N, m_root, &side0, &side1, has_field2 ? &side2 : NULL,
                            rels, chosen, nc, lp_prime, lp_side, n_fixed_rows, next_lp_id,
                            use_mont_sqrt, NULL, 1, loc_fac
                        );
                        if (f_rc == 1) {
                            #pragma omp critical(gnfs_sqrt_win)
                            {
                                int already = 0;
                                #pragma omp atomic read
                                already = par_found;
                                if (!already) {
                                    mpz_set(factor_out, loc_fac);
                                    #pragma omp atomic write
                                    par_found = 1;
                                }
                            }
                        }
                    }
                    free(chosen);
                    mpz_clear(loc_fac);
                }
                sqrt_found = par_found;
            }
            if (sqrt_found) solved = 1;
            total_sqrt_ms += (omp_get_wtime() - tsq0) * 1000.0;
        }
        free(deps_out);
        free(act_rel_idx);

        if (!solved) {
            target_excess = cur_excess + 28;
            prev_check_rels = n_rels;
            prev_check_ce = cur_excess;
            next_check_rels = n_rels + 64;
            if (gpu_active && !gpu_ctx) {
                gpu_ctx = gnfs_gpu_create_ctx(alloc_bsq, W, I_q, J_q, logW, &gsi0, &gsi1, do_profile);
                if (!gpu_ctx) gpu_active = 0;
            }
        }
    }

    double t_end = omp_get_wtime();
    if (do_profile) {
        double ks = prof_gpu_k_setup_ms + (gpu_ctx ? gpu_ctx->k_setup_ms : 0.0);
        double kv = prof_gpu_k_sieve_ms + (gpu_ctx ? gpu_ctx->k_sieve_ms : 0.0);
        double kf0 = prof_gpu_k_f0_ms + (gpu_ctx ? gpu_ctx->k_filt0_ms : 0.0);
        double kf1 = prof_gpu_k_f1_ms + (gpu_ctx ? gpu_ctx->k_filt1_ms : 0.0);
        fprintf(
            stderr,
            "[GNFS_PROFILE] thr=%d sq=%lld rels=%d(f=%lld,1=%lld,2=%lld) mat=%dx%d ex=%d lp=%d | "
            "cpu_ms: sq_setup=%.1f norm=%.1f t1=%.1f t2=%.1f scan=%.1f td0=%.1f td1=%.1f cofac=%.1f | "
            "wall_ms: gpu_launch=%.1f gpu_sync=%.1f gpu_sort=%.1f gpu_omp=%.1f commit=%.1f peel=%.1f(%d) filter=%.1f la=%.1f sqrt=%.1f | "
            "gpu_k=(setup=%.1f,sieve=%.1f,f0=%.1f,f1=%.1f) | surv=%lld pass0=%lld pass1=%lld\n",
            thr, prof_sq_done, n_rels, (long long)cnt_full, (long long)cnt_1lp, (long long)cnt_2lp,
            last_m_act, last_n_act, cur_excess, (int)next_lp_id,
            prof_sq_setup_ms, prof_norm_ms, prof_t1_ms, prof_t2_ms, prof_scan_ms, prof_td0_ms, prof_td1_ms, prof_cofac_ms,
            prof_gpu_launch_ms, prof_gpu_sync_ms, prof_gpu_sort_ms, prof_gpu_omp_ms, prof_commit_ms, prof_peel_ms, prof_peel_cnt, prof_filter_ms, total_linalg_ms - prof_filter_ms, total_sqrt_ms,
            ks, kv, kf0, kf1,
            prof_surv, prof_pass0, prof_pass1
        );
    }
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

    if (gpu_ctx) gnfs_gpu_destroy_ctx(gpu_ctx);
    if (gpu_wks) {
        for (int t = 0; t < thr; ++t) {
            mpz_clear(gpu_wks[t].val0); mpz_clear(gpu_wks[t].val1);
            mpz_clear(gpu_wks[t].t1); mpz_clear(gpu_wks[t].t2);
            free(gpu_wks[t].rho0); free(gpu_wks[t].off0);
            free(gpu_wks[t].rho1); free(gpu_wks[t].off1);
            free(gpu_wks[t].td_cols);
            for (int li = 0; li < gpu_wks[t].n_loc; ++li) free(gpu_wks[t].loc[li].cols);
            free(gpu_wks[t].loc);
        }
        free(gpu_wks);
    }
    free(gpu_surv_perm); free(gpu_sq_off); free(gpu_sq_cnt);
    for (int r = 0; r < n_rels; ++r) free(rels[r].cols);
    free(rels);
    free(rel_lps);
    free(rel_nlp);
    free(lp_prime);
    free(lp_side);
    lp_peel_scratch_free(&peel_scratch);
    ghashmap_free(&seen_ab);
    ghashmap_free(&lp_map);
    gnfs_sqgen_clear(&sqg);
    free(sq_list);
    side_clear(&side0);
    side_clear(&side1);
    if (has_field2) side_clear(&side2);
    return solved ? 1 : (alloc_fail ? -4 : 0);
}

int gnfs_factor_v3_c(
    const char *n_hex,
    int deg0, const char **f0_hex,
    int deg1, const char **f1_hex,
    const char *m_hex,
    int B0, int B1,
    int use_special_q,
    int use_2lp,
    int A_lim,
    int B_lim,
    double skew_hint,
    int use_mont_sqrt,
    int use_gpu,
    int n_threads,
    double timeout_s,
    char *factor_hex_out,
    size_t out_cap,
    double *stats_out
) {
    mpz_t N, m_root, f0[6], f1[6], factor_out;
    mpz_init(N); mpz_init(m_root); mpz_init(factor_out);
    for (int i = 0; i < 6; ++i) { mpz_init(f0[i]); mpz_init(f1[i]); }

    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_set_str(m_root, m_hex, 16) != 0) {
        goto err_parse_v3;
    }
    for (int i = 0; i <= deg0 && i < 6; ++i) {
        if (mpz_set_str(f0[i], f0_hex[i], 16) != 0) goto err_parse_v3;
    }
    for (int i = 0; i <= deg1 && i < 6; ++i) {
        if (mpz_set_str(f1[i], f1_hex[i], 16) != 0) goto err_parse_v3;
    }

    int rc = run_gnfs_core(
        N, m_root, deg0, f0, deg1, f1, 0, 0, NULL,
        B0, B1, use_special_q, use_2lp, A_lim, B_lim, skew_hint, use_mont_sqrt, use_gpu, n_threads, timeout_s,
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
    for (int i = 0; i < 6; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); }
    return rc;

err_parse_v3:
    mpz_clear(N); mpz_clear(m_root); mpz_clear(factor_out);
    for (int i = 0; i < 6; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); }
    return -2;
}

int gnfs_factor_v2_c(
    const char *n_hex,
    int deg0, const char **f0_hex,
    int deg1, const char **f1_hex,
    const char *m_hex,
    int B0, int B1,
    int use_special_q,
    int use_2lp,
    int A_lim,
    int B_lim,
    double skew_hint,
    int use_mont_sqrt,
    int n_threads,
    double timeout_s,
    char *factor_hex_out,
    size_t out_cap,
    double *stats_out
) {
    return gnfs_factor_v3_c(
        n_hex, deg0, f0_hex, deg1, f1_hex, m_hex,
        B0, B1, use_special_q, use_2lp, A_lim, B_lim,
        skew_hint, use_mont_sqrt, 0, n_threads, timeout_s,
        factor_hex_out, out_cap, stats_out
    );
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
    return gnfs_factor_v2_c(
        n_hex, deg0, f0_hex, deg1, f1_hex, m_hex,
        B0, B1, use_special_q, use_2lp, A_lim, B_lim,
        1.0, 0, n_threads, timeout_s, factor_hex_out, out_cap, stats_out
    );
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
    mpz_t N, m_root, f0[6], f1[6], f2[6], factor_out;
    mpz_init(N); mpz_init(m_root); mpz_init(factor_out);
    for (int i = 0; i < 6; ++i) { mpz_init(f0[i]); mpz_init(f1[i]); mpz_init(f2[i]); }

    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_set_str(m_root, m_hex, 16) != 0) goto err_parse;
    /* Side 0: g(x) = x - m */
    mpz_neg(f0[0], m_root);
    mpz_set_ui(f0[1], 1UL);
    for (int i = 0; i <= deg1 && i < 6; ++i) {
        if (mpz_set_str(f1[i], f1_hex[i], 16) != 0) goto err_parse;
    }
    for (int i = 0; i <= deg2 && i < 6; ++i) {
        if (mpz_set_str(f2[i], f2_hex[i], 16) != 0) goto err_parse;
    }

    int rc = run_gnfs_core(
        N, m_root, 1, f0, deg1, f1, 1, deg2, f2,
        B_rat, B_alg, use_special_q, use_2lp, A_lim, B_lim, 1.0, 0, 0, n_threads, timeout_s,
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
    for (int i = 0; i < 6; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); mpz_clear(f2[i]); }
    return rc;

err_parse:
    mpz_clear(N); mpz_clear(m_root); mpz_clear(factor_out);
    for (int i = 0; i < 6; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); mpz_clear(f2[i]); }
    return -2;
}


int gnfs_test_gpu_sieve_parity_c(
    const char *n_hex,
    int deg0, const char **f0_hex,
    int deg1, const char **f1_hex,
    const char *m_hex,
    int B0, int B1,
    int A_lim, int B_lim,
    double skew_hint,
    int n_sq_test,
    int *cpu_surv_out,
    int *gpu_surv_out,
    int *overlap_out,
    int *invalid_gpu_hits_out
) {
    if (!gnfs_gpu_available_c()) return -10;
    if (n_sq_test <= 0) n_sq_test = 1;
    if (n_sq_test > 64) n_sq_test = 64;

    mpz_t N, m_root, f0[6], f1[6];
    mpz_init(N); mpz_init(m_root);
    for (int i = 0; i < 6; ++i) { mpz_init(f0[i]); mpz_init(f1[i]); }
    if (mpz_set_str(N, n_hex, 16) != 0 || mpz_set_str(m_root, m_hex, 16) != 0) {
        mpz_clear(N); mpz_clear(m_root);
        for (int i = 0; i < 6; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); }
        return -2;
    }
    for (int i = 0; i <= deg0 && i < 6; ++i) {
        if (mpz_set_str(f0[i], f0_hex[i], 16) != 0) {
            mpz_clear(N); mpz_clear(m_root);
            for (int k = 0; k < 6; ++k) { mpz_clear(f0[k]); mpz_clear(f1[k]); }
            return -2;
        }
    }
    for (int i = 0; i <= deg1 && i < 6; ++i) {
        if (mpz_set_str(f1[i], f1_hex[i], 16) != 0) {
            mpz_clear(N); mpz_clear(m_root);
            for (int k = 0; k < 6; ++k) { mpz_clear(f0[k]); mpz_clear(f1[k]); }
            return -2;
        }
    }

    int max_B = (B0 > B1) ? B0 : B1;
    uint32_t *all_primes = NULL;
    int n_all_primes = gnfs_sieve_primes_upto(max_B + 100, &all_primes);
    int skip_cut = (B0 >= 16000 && B1 >= 16000) ? 29 : 13;
    GNFSSide side0, side1;
    int col_off = 1;
    col_off = side_init(&side0, deg0, f0, B0, skip_cut, all_primes, n_all_primes, 1, col_off);
    col_off = side_init(&side1, deg1, f1, B1, skip_cut, all_primes, n_all_primes, 1, col_off);
    free(all_primes);

    double fudge0 = side0.skip_bits + fmin(log2((double)side0.lp2_bound) - 4.0, log2((double)side0.lp1_bound) + 12.5);
    double fudge1 = side1.skip_bits + fmin(log2((double)side1.lp2_bound) - 4.0, log2((double)side1.lp1_bound) + 12.5);
    if (side0.B_bound < 4000) {
        fudge0 = side0.skip_bits + log2((double)side0.lp1_bound) + ((side0.deg >= 2) ? 9.5 : 8.5);
        double mx = side0.skip_bits + log2((double)side0.lp2_bound) + 5.5;
        if (fudge0 > mx) fudge0 = mx;
    }
    if (side1.B_bound < 4000) {
        fudge1 = side1.skip_bits + log2((double)side1.lp1_bound) + 9.5;
        double mx = side1.skip_bits + log2((double)side1.lp2_bound) + 5.5;
        if (fudge1 > mx) fudge1 = mx;
    }

    int I_q = (A_lim <= 512) ? 512 : ((A_lim <= 1024) ? 1024 : ((A_lim <= 2048) ? 2048 : 4096));
    int W = 2 * I_q;
    int logW = (W == 1024) ? 10 : ((W == 2048) ? 11 : ((W == 4096) ? 12 : 13));
    int J_q = (B_lim < 2048) ? B_lim : 2048;
    if (J_q < 64) J_q = 64;
    const int REG_SIZE = 32768;
    int R_ROWS = REG_SIZE >> logW;
    int n_reg_cpu = (J_q + R_ROWS - 1) / R_ROWS;

    int split_idx0 = 0;
    while (split_idx0 < side0.n_sieve && (int)side0.sieve_fb[split_idx0].p < W) ++split_idx0;
    int bucket_end0 = (side0.n_sieve < 131072) ? side0.n_sieve : 131072;
    int sp_q1_0 = 0; while (sp_q1_0 < split_idx0 && (int)side0.sieve_p[sp_q1_0] < (W >> 2)) ++sp_q1_0;
    int sp_q2_0 = sp_q1_0; while (sp_q2_0 < split_idx0 && (int)side0.sieve_p[sp_q2_0] < (W >> 1)) ++sp_q2_0;

    int split_idx1 = 0;
    while (split_idx1 < side1.n_sieve && (int)side1.sieve_fb[split_idx1].p < W) ++split_idx1;
    int bucket_end1 = (side1.n_sieve < 131072) ? side1.n_sieve : 131072;
    int sp_q1_1 = 0; while (sp_q1_1 < split_idx1 && (int)side1.sieve_p[sp_q1_1] < (W >> 2)) ++sp_q1_1;
    int sp_q2_1 = sp_q1_1; while (sp_q2_1 < split_idx1 && (int)side1.sieve_p[sp_q2_1] < (W >> 1)) ++sp_q2_1;

    uint32_t *sq_primes = NULL;
    int n_sq_p = gnfs_sieve_primes_upto(B1 + 50000, &sq_primes);
    SQItem sqs[64];
    GPUSQDesc sq_descs[64];
    int got_n = 0;
    for (int pi = 0; pi < n_sq_p && got_n < n_sq_test; ++pi) {
        uint64_t q = (uint64_t)sq_primes[pi];
        if ((int)q <= B1 || mpz_divisible_ui_p(side1.c_d, q)) continue;
        uint64_t rts[6];
        int nr = poly_roots_mod_p_u64(side1.coeffs, side1.deg, q, rts);
        for (int ri = 0; ri < nr && got_n < n_sq_test; ++ri) {
            int64_t u0, v0, u1, v1;
            gauss_reduce_special_q_skewed((int64_t)q, (int64_t)rts[ri], skew_hint, &u0, &v0, &u1, &v1);
            sqs[got_n] = (SQItem){q, rts[ri], 1U};
            uint64_t qm = (q > 1ULL) ? (uint64_t)(((__uint128_t)1 << 64) / q) : 0ULL;
            sq_descs[got_n] = (GPUSQDesc){u0, v0, u1, v1, q, qm, fast_log2_pos((double)q)};
            got_n++;
        }
    }
    free(sq_primes);

    size_t per_sq_cells = (size_t)W * (size_t)J_q;
    uint8_t *cpu_mask = (uint8_t *)calloc((size_t)(got_n > 0 ? got_n : 1) * per_sq_cells, 1);
    int cpu_surv = 0, gpu_surv = 0, overlap = 0, bad_hits = 0;

    uint8_t *buf0 = (uint8_t *)malloc((size_t)REG_SIZE);
    uint8_t *buf1 = (uint8_t *)malloc((size_t)REG_SIZE);
    int32_t *rho0 = (int32_t *)malloc((size_t)(split_idx0 + 1) * sizeof(int32_t));
    int32_t *off0 = (int32_t *)malloc((size_t)(split_idx0 + 1) * sizeof(int32_t));
    int32_t *rho1 = (int32_t *)malloc((size_t)(split_idx1 + 1) * sizeof(int32_t));
    int32_t *off1 = (int32_t *)malloc((size_t)(split_idx1 + 1) * sizeof(int32_t));
    SQBucket *bkt0 = (SQBucket *)calloc((size_t)n_reg_cpu, sizeof(SQBucket));
    SQBucket *bkt1 = (SQBucket *)calloc((size_t)n_reg_cpu, sizeof(SQBucket));
    int32_t *lp_end0 = (int32_t *)malloc((size_t)n_reg_cpu * GNFS_LP_STRIDE * sizeof(int32_t));
    int32_t *lp_end1 = (int32_t *)malloc((size_t)n_reg_cpu * GNFS_LP_STRIDE * sizeof(int32_t));
    int32_t always0[256], always1[256], divj0[256], divj1[256];
    int32_t t1_alw0[256], t1_alw1[256], t1_divj0[256], t1_divj1[256];

    for (int s = 0; s < got_n; ++s) {
        int64_t u0 = sq_descs[s].u0, v0 = sq_descs[s].v0, u1 = sq_descs[s].u1, v1 = sq_descs[s].v1;
        int n_a0 = 0, n_a1 = 0, n_d0 = 0, n_d1 = 0, nt1a0 = 0, nt1a1 = 0, nt1d0 = 0, nt1d1 = 0, tovf = 0;
        gnfs_sq_setup_side(&side0, split_idx0, bucket_end0, u0, v0, u1, v1, W, I_q, J_q, logW, n_reg_cpu, rho0, off0, t1_alw0, &nt1a0, t1_divj0, &nt1d0, always0, &n_a0, divj0, &n_d0, &tovf, bkt0, lp_end0);
        gnfs_sq_setup_side(&side1, split_idx1, bucket_end1, u0, v0, u1, v1, W, I_q, J_q, logW, n_reg_cpu, rho1, off1, t1_alw1, &nt1a1, t1_divj1, &nt1d1, always1, &n_a1, divj1, &n_d1, &tovf, bkt1, lp_end1);
        double log2_q = sq_descs[s].log2_q;
        for (int reg = 0; reg < n_reg_cpu; ++reg) {
            int j0 = reg * R_ROWS + 1;
            int rows = J_q - j0 + 1; if (rows > R_ROWS) rows = R_ROWS;
            if (rows <= 0) break;
            int reg_cells = rows * W;
            for (int jr = 0; jr < rows; ++jr) {
                int j = j0 + jr, rbase = jr * W;
                for (int seg = 0; seg < W; seg += 256) {
                    int sl = (seg + 256 <= W) ? 256 : (W - seg);
                    int64_t iL = (int64_t)seg - (int64_t)I_q, iR = iL + (int64_t)(sl - 1);
                    int64_t aL = u0 * iL + u1 * (int64_t)j, bL = v0 * iL + v1 * (int64_t)j;
                    int64_t aR = u0 * iR + u1 * (int64_t)j, bR = v0 * iR + v1 * (int64_t)j;
                    int th0 = (int)llround(estimate_max_log2_homog_fast(&side0, aL, aR, bL, bR) - fudge0);
                    int th1 = (int)llround(estimate_max_log2_homog_fast(&side1, aL, aR, bL, bR) - log2_q - fudge1);
                    if (th0 < 1) th0 = 1;
                    if (th0 > 120) th0 = 120;
                    if (th1 < 1) th1 = 1;
                    if (th1 > 120) th1 = 120;
                    memset(buf0 + rbase + seg, (uint8_t)(128 - th0), (size_t)sl);
                    memset(buf1 + rbase + seg, (uint8_t)(128 - th1), (size_t)sl);
                }
            }
            for (int hi = 0; hi < n_a0; ++hi) { uint8_t lp = side0.sieve_logp[always0[hi]]; for (int p = 0; p < reg_cells; ++p) buf0[p] += lp; }
            for (int hi = 0; hi < n_d0; ++hi) { int32_t k = divj0[hi], p = (int32_t)side0.sieve_p[k]; uint8_t lp = side0.sieve_logp[k]; for (int jr = 0; jr < rows; ++jr) if (((j0 + jr) % p) == 0) { for (int x = 0; x < W; ++x) buf0[jr * W + x] += lp; } }
            for (int hi = 0; hi < n_a1; ++hi) { uint8_t lp = side1.sieve_logp[always1[hi]]; for (int p = 0; p < reg_cells; ++p) buf1[p] += lp; }
            for (int hi = 0; hi < n_d1; ++hi) { int32_t k = divj1[hi], p = (int32_t)side1.sieve_p[k]; uint8_t lp = side1.sieve_logp[k]; for (int jr = 0; jr < rows; ++jr) if (((j0 + jr) % p) == 0) { for (int x = 0; x < W; ++x) buf1[jr * W + x] += lp; } }
            gnfs_t1_sieve_region(&side0, buf0, sp_q1_0, sp_q2_0, split_idx0, W, rows, j0, reg_cells, rho0, off0, t1_alw0, nt1a0, t1_divj0, nt1d0);
            gnfs_t1_sieve_region(&side1, buf1, sp_q1_1, sp_q2_1, split_idx1, W, rows, j0, reg_cells, rho1, off1, t1_alw1, nt1a1, t1_divj1, nt1d1);
            gnfs_t2_apply_region(buf0, bkt0[reg].items, lp_end0 + (size_t)reg * GNFS_LP_STRIDE);
            gnfs_t2_apply_region(buf1, bkt1[reg].items, lp_end1 + (size_t)reg * GNFS_LP_STRIDE);
            for (int ppos = 0; ppos < reg_cells; ++ppos) {
                if ((buf0[ppos] & 0x80U) && (buf1[ppos] & 0x80U)) {
                    int jr = ppos >> logW, x = ppos & (W - 1);
                    int j = j0 + jr;
                    int64_t iv = (int64_t)x - (int64_t)I_q;
                    uint64_t iabs = (uint64_t)(iv >= 0 ? iv : -iv);
                    if ((iabs == 0ULL && j != 1) || (((iabs | (uint64_t)j) & 1ULL) == 0ULL)) continue;
                    if (gnfs_gcd64(iabs, (uint64_t)j) != 1ULL) continue;
                    cpu_mask[(size_t)s * per_sq_cells + (size_t)(j - 1) * (size_t)W + (size_t)x] = 1U;
                    cpu_surv++;
                }
            }
        }
    }

    int gpu_split_p = (B1 >= 200000 && W <= 8192) ? GPU_REG_SIZE : W;
    int gpu_split_idx0 = 0;
    while (gpu_split_idx0 < side0.n_sieve && (int)side0.sieve_fb[gpu_split_idx0].p < gpu_split_p) ++gpu_split_idx0;
    int gpu_split_idx1 = 0;
    while (gpu_split_idx1 < side1.n_sieve && (int)side1.sieve_fb[gpu_split_idx1].p < gpu_split_p) ++gpu_split_idx1;
    int gpu_bucket_end0 = (side0.n_sieve < 524288) ? side0.n_sieve : 524288;
    int gpu_bucket_end1 = (side1.n_sieve < 524288) ? side1.n_sieve : 524288;

    GNFSGpuSideInput gsi0, gsi1;
    gnfs_fill_gpu_side_input(&gsi0, &side0, fudge0, W, gpu_split_idx0, gpu_bucket_end0, 1);
    gnfs_fill_gpu_side_input(&gsi1, &side1, fudge1, W, gpu_split_idx1, gpu_bucket_end1, 1);

    GNFSGpuCtx *gctx = gnfs_gpu_create_ctx(got_n > 0 ? got_n : 4, W, I_q, J_q, logW, &gsi0, &gsi1, 0);
    int parity_rc = 0;
    if (!gctx) {
        parity_rc = -11;
    } else {
        uint32_t g_surv_cnt = 0;
        uint8_t *raw_p0_ok = (uint8_t *)calloc((size_t)(got_n > 0 ? got_n : 1) * per_sq_cells, 1);
        uint8_t *raw_p01_td_ok = (uint8_t *)calloc((size_t)(got_n > 0 ? got_n : 1) * per_sq_cells, 1);
        uint8_t *raw_rel_ok = (uint8_t *)calloc((size_t)(got_n > 0 ? got_n : 1) * per_sq_cells, 1);
        uint8_t *filt_mask = (uint8_t *)calloc((size_t)(got_n > 0 ? got_n : 1) * per_sq_cells, 1);
        uint8_t *filt1_mask = (uint8_t *)calloc((size_t)(got_n > 0 ? got_n : 1) * per_sq_cells, 1);
        if (!raw_p0_ok || !raw_p01_td_ok || !raw_rel_ok || !filt_mask || !filt1_mask ||
            (got_n > 0 && (gnfs_gpu_launch_batch(gctx, 0, sq_descs, got_n, 0) != 0 || gnfs_gpu_sync_slot_hdr(gctx, 0, &g_surv_cnt) != 0))) {
            parity_rc = -12;
        } else {
            const GPUSurvivor *svs = gctx->slots[0].h_surv;
            const GNFSGpuStreamSlot *sl = &gctx->slots[0];
            mpz_t v0_z, t1_z, t2_z;
            mpz_init(v0_z); mpz_init(t1_z); mpz_init(t2_z);
            int32_t td_cap = 256;
            int32_t *td_cols = (int32_t *)malloc(256 * sizeof(int32_t));
            int32_t *sq_rho0 = (int32_t *)malloc((size_t)(got_n > 0 ? got_n : 1) * (size_t)(gpu_split_idx0 + 1) * sizeof(int32_t));
            int32_t *sq_off0 = (int32_t *)malloc((size_t)(got_n > 0 ? got_n : 1) * (size_t)(gpu_split_idx0 + 1) * sizeof(int32_t));
            int32_t *sq_rho1 = (int32_t *)malloc((size_t)(got_n > 0 ? got_n : 1) * (size_t)(gpu_split_idx1 + 1) * sizeof(int32_t));
            int32_t *sq_off1 = (int32_t *)malloc((size_t)(got_n > 0 ? got_n : 1) * (size_t)(gpu_split_idx1 + 1) * sizeof(int32_t));
            int32_t dummy_alw0[256], dummy_dv0[256], dummy_alw1[256], dummy_dv1[256];
            for (int s = 0; s < got_n; ++s) {
                int da = 0, dd = 0;
                gnfs_sq_setup_tier1(
                    &side0, gpu_split_idx0, sq_descs[s].u0, sq_descs[s].v0, sq_descs[s].u1, sq_descs[s].v1, I_q,
                    sq_rho0 + (size_t)s * (size_t)(gpu_split_idx0 + 1),
                    sq_off0 + (size_t)s * (size_t)(gpu_split_idx0 + 1),
                    dummy_alw0, &da, dummy_dv0, &dd
                );
                int da1 = 0, dd1 = 0;
                gnfs_sq_setup_tier1(
                    &side1, gpu_split_idx1, sq_descs[s].u0, sq_descs[s].v0, sq_descs[s].u1, sq_descs[s].v1, I_q,
                    sq_rho1 + (size_t)s * (size_t)(gpu_split_idx1 + 1),
                    sq_off1 + (size_t)s * (size_t)(gpu_split_idx1 + 1),
                    dummy_alw1, &da1, dummy_dv1, &dd1
                );
            }
            for (uint32_t i = 0; i < g_surv_cnt; ++i) {
                const GPUSurvivor *sv = &svs[i];
                int s = sv->sq_local;
                if (s < 0 || s >= got_n) { bad_hits++; continue; }
                int j = sv->reg * gctx->rows_gpu + 1 + (int)(sv->pos >> logW);
                int x = (int)(sv->pos & (uint16_t)(W - 1));
                if (j < 1 || j > J_q) continue;
                gpu_surv++;
                size_t cell = (size_t)s * per_sq_cells + (size_t)(j - 1) * (size_t)W + (size_t)x;
                if (cpu_mask[cell]) overlap++;
                int64_t iv = (int64_t)x - (int64_t)I_q;
                int64_t a = sq_descs[s].u0 * iv + sq_descs[s].u1 * (int64_t)j;
                int64_t b = sq_descs[s].v0 * iv + sq_descs[s].v1 * (int64_t)j;
                for (int h = 0; h < (int)sv->cnt0; ++h) {
                    int k = sv->hits0[h];
                    if (k < gpu_split_idx0 || k >= gpu_bucket_end0) { bad_hits++; continue; }
                    int64_t p = (int64_t)side0.sieve_p[k], r = (int64_t)side0.sieve_r[k];
                    int ok = (r == p) ? ((b % p) == 0) : (((a - r * b) % p) == 0);
                    if (!ok) bad_hits++;
                }
                for (int h = 0; h < (int)sv->cnt1; ++h) {
                    int k = sv->hits1[h];
                    if (k < gpu_split_idx1 || k >= gpu_bucket_end1) { bad_hits++; continue; }
                    int64_t p = (int64_t)side1.sieve_p[k], r = (int64_t)side1.sieve_r[k];
                    int ok = (r == p) ? ((b % p) == 0) : (((a - r * b) % p) == 0);
                    if (!ok) bad_hits++;
                }
                if (b < 0) { a = -a; b = -b; }
                if (a != 0 && b != 0 && gnfs_gcd64((uint64_t)(a > 0 ? a : -a), (uint64_t)b) == 1ULL) {
                    uint32_t mbase = (uint32_t)s * 8U;
                    int n_alw0 = (int)sl->h_meta_cnt[mbase + 2U]; if (n_alw0 > GPU_MAX_ALW) n_alw0 = GPU_MAX_ALW;
                    int n_divj0 = (int)sl->h_meta_cnt[mbase + 3U]; if (n_divj0 > GPU_MAX_DIVJ) n_divj0 = GPU_MAX_DIVJ;
                    int n_alw1 = (int)sl->h_meta_cnt[mbase + 6U]; if (n_alw1 > GPU_MAX_ALW) n_alw1 = GPU_MAX_ALW;
                    int n_divj1 = (int)sl->h_meta_cnt[mbase + 7U]; if (n_divj1 > GPU_MAX_DIVJ) n_divj1 = GPU_MAX_DIVJ;
                    int32_t n_c_tot = 0;
                    LPEntry lps0[4], lps1[4];
                    int n_lp0 = 0, n_lp1 = 0;
                    uint8_t full0 = 1, full1 = 1;
                    uint64_t rem0 = 0ULL, rem1 = 0ULL;
                    int p0_ok = trial_divide_side_bucket_phase_a(
                        &side0, 0, a, b, (int64_t)j, (int32_t)x, (int32_t)(j - 1), (int32_t)J_q,
                        sq_rho0 + (size_t)s * (size_t)(gpu_split_idx0 + 1),
                        sq_off0 + (size_t)s * (size_t)(gpu_split_idx0 + 1),
                        0ULL, 0ULL, gpu_split_idx0, gpu_bucket_end0,
                        sl->h_t2_alw0 + (size_t)s * GPU_MAX_ALW, n_alw0,
                        sl->h_t2_divj0 + (size_t)s * GPU_MAX_DIVJ, n_divj0,
                        sv->hits0, (int)sv->cnt0, (int)sv->ovf0,
                        v0_z, t1_z, t2_z, 1, &td_cols, &n_c_tot, &td_cap, lps0, &n_lp0, &full0, &rem0
                    );
                    if (p0_ok == 1) {
                        raw_p0_ok[cell] = 1U;
                        int p1_ok = trial_divide_side_bucket_phase_a(
                            &side1, 1, a, b, (int64_t)j, (int32_t)x, (int32_t)(j - 1), (int32_t)J_q,
                            sq_rho1 + (size_t)s * (size_t)(gpu_split_idx1 + 1),
                            sq_off1 + (size_t)s * (size_t)(gpu_split_idx1 + 1),
                            sqs[s].q, sqs[s].r_q, gpu_split_idx1, gpu_bucket_end1,
                            sl->h_t2_alw1 + (size_t)s * GPU_MAX_ALW, n_alw1,
                            sl->h_t2_divj1 + (size_t)s * GPU_MAX_DIVJ, n_divj1,
                            sv->hits1, (int)sv->cnt1, (int)sv->ovf1,
                            v0_z, t1_z, t2_z, 1, &td_cols, &n_c_tot, &td_cap, lps1, &n_lp1, &full1, &rem1
                        );
                        if (p1_ok == 1) {
                            raw_p01_td_ok[cell] = 1U;
                            if (finalize_side_cofactor_and_chars(&side0, 0, a, b, rem0, 0ULL, 1, &td_cols, &n_c_tot, &td_cap, lps0, &n_lp0, &full0) == 1 &&
                                finalize_side_cofactor_and_chars(&side1, 1, a, b, rem1, sqs[s].q, 1, &td_cols, &n_c_tot, &td_cap, lps1, &n_lp1, &full1) == 1) {
                                raw_rel_ok[cell] = 1U;
                            }
                        }
                    }
                }
            }
            free(td_cols); free(sq_rho0); free(sq_off0); free(sq_rho1); free(sq_off1);
            mpz_clear(v0_z); mpz_clear(t1_z); mpz_clear(t2_z);

            if (got_n > 0 && gctx->s0.can_eval_128_gpu) {
                uint32_t filt_cnt = 0;
                if (gnfs_gpu_launch_batch(gctx, 0, sq_descs, got_n, 1) != 0 || gnfs_gpu_sync_slot_hdr(gctx, 0, &filt_cnt) != 0) {
                    parity_rc = -13;
                } else {
                    const GPUSurvivor *fsv = gctx->slots[0].h_surv;
                    for (uint32_t i = 0; i < filt_cnt; ++i) {
                        int s = fsv[i].sq_local;
                        int j = fsv[i].reg * gctx->rows_gpu + 1 + (int)(fsv[i].pos >> logW);
                        int x = (int)(fsv[i].pos & (uint16_t)(W - 1));
                        if (s >= 0 && s < got_n && j >= 1 && j <= J_q) {
                            size_t cell = (size_t)s * per_sq_cells + (size_t)(j - 1) * (size_t)W + (size_t)x;
                            filt_mask[cell] = 1U;
                            if (!raw_p0_ok[cell] && fsv[i].ovf0 == 0U) bad_hits++;
                        }
                    }
                    for (size_t idx = 0; idx < (size_t)got_n * per_sq_cells; ++idx) {
                        if (raw_p0_ok[idx] && !filt_mask[idx]) bad_hits++;
                    }
                }
            }

            if (got_n > 0 && parity_rc == 0 && gctx->s0.can_eval_128_gpu && gctx->s1.can_eval_256_gpu) {
                uint32_t filt1_cnt = 0;
                if (gnfs_gpu_launch_batch(gctx, 0, sq_descs, got_n, 2) != 0 || gnfs_gpu_sync_slot_hdr(gctx, 0, &filt1_cnt) != 0) {
                    parity_rc = -14;
                } else {
                    const GPUSurvivor *fsv = gctx->slots[0].h_surv;
                    for (uint32_t i = 0; i < filt1_cnt; ++i) {
                        int s = fsv[i].sq_local;
                        int j = fsv[i].reg * gctx->rows_gpu + 1 + (int)(fsv[i].pos >> logW);
                        int x = (int)(fsv[i].pos & (uint16_t)(W - 1));
                        if (s >= 0 && s < got_n && j >= 1 && j <= J_q) {
                            size_t cell = (size_t)s * per_sq_cells + (size_t)(j - 1) * (size_t)W + (size_t)x;
                            filt1_mask[cell] = 1U;
                            if (!raw_p01_td_ok[cell] && fsv[i].ovf0 == 0U && fsv[i].ovf1 == 0U) bad_hits++;
                        }
                    }
                    for (size_t idx = 0; idx < (size_t)got_n * per_sq_cells; ++idx) {
                        if (raw_rel_ok[idx] && !filt1_mask[idx]) bad_hits++;
                    }
                }
            }
        }
        free(raw_p0_ok);
        free(raw_p01_td_ok);
        free(raw_rel_ok);
        free(filt_mask);
        free(filt1_mask);
        gnfs_gpu_destroy_ctx(gctx);
    }

    if (cpu_surv_out) *cpu_surv_out = cpu_surv;
    if (gpu_surv_out) *gpu_surv_out = gpu_surv;
    if (overlap_out) *overlap_out = overlap;
    if (invalid_gpu_hits_out) *invalid_gpu_hits_out = bad_hits;

    for (int r = 0; r < n_reg_cpu; ++r) { free(bkt0[r].items); free(bkt1[r].items); }
    free(bkt0); free(bkt1); free(lp_end0); free(lp_end1);
    free(rho0); free(off0); free(rho1); free(off1);
    free(buf0); free(buf1); free(cpu_mask);
    side_clear(&side0); side_clear(&side1);
    mpz_clear(N); mpz_clear(m_root);
    for (int i = 0; i < 6; ++i) { mpz_clear(f0[i]); mpz_clear(f1[i]); }
    (void)sqs;
    return parity_rc;
}

int gnfs_test_gpu_lanczos_parity_c(
    int m_rows,
    int n_cols,
    uint64_t seed,
    int *n_vecs_out,
    int *bad_rows_out,
    double *vram_leak_kb_out
) {
    if (m_rows < 64 || n_cols <= m_rows) return -1;
    if (!gnfs_gpu_la_available_internal()) return -2;

    /* Warm up module/context before sampling free VRAM, then run GPU Lanczos */
    size_t v_free0 = 0, v_tot = 0, v_free1 = 0;
    g_gpu.cuCtxSetCurrent(g_gpu.ctx);
    g_gpu.cuMemGetInfo(&v_free0, &v_tot);

    /* Sparse CSC matrix (~20 nonzeros/col) + 4 heavy rows (> 1000 nonzeros) exercising both light & heavy CSR kernels */
    int32_t *c_ptr = (int32_t *)malloc((size_t)(n_cols + 1) * sizeof(int32_t));
    size_t est_nnz = (size_t)n_cols * 22ULL;
    int32_t *c_rows = (int32_t *)malloc(est_nnz * sizeof(int32_t));
    uint64_t *out = (uint64_t *)calloc((size_t)n_cols, sizeof(uint64_t));
    if (!c_ptr || !c_rows || !out) {
        free(c_ptr); free(c_rows); free(out);
        return -3;
    }

    uint64_t st = seed ^ 0x9e3779b97f4a7c15ULL;
    size_t pos = 0;
    int32_t light_base = 8;
    for (int j = 0; j < n_cols; ++j) {
        c_ptr[j] = (int32_t)pos;
        int32_t picked[24];
        int np = 0;
        for (int hr = 0; hr < 4; ++hr) {
            st += 0x9e3779b97f4a7c15ULL;
            uint64_t z = (st ^ (st >> 30)) * 0xbf58476d1ce4e5b9ULL;
            if ((z % 3ULL) == 0ULL) picked[np++] = hr;
        }
        while (np < 18) {
            st += 0x9e3779b97f4a7c15ULL;
            uint64_t z = (st ^ (st >> 30)) * 0xbf58476d1ce4e5b9ULL;
            int32_t r = light_base + (int32_t)(z % (uint64_t)(m_rows - light_base));
            int dup = 0;
            for (int u = 0; u < np; ++u) if (picked[u] == r) { dup = 1; break; }
            if (!dup) picked[np++] = r;
        }
        qsort(picked, (size_t)np, sizeof(int32_t), gf2_cmp_i32);
        for (int u = 0; u < np; ++u) c_rows[pos++] = picked[u];
    }
    c_ptr[n_cols] = (int32_t)pos;

    GF2Stats gst;
    int nv = gf2_lanczos_solve_gpu(m_rows, n_cols, c_ptr, c_rows, out, &gst);
    g_gpu.cuMemGetInfo(&v_free1, &v_tot);

    int bad_rows = 0;
    int valid_vecs = 0;
    if (nv > 0) {
        uint64_t mask = (nv == 64) ? ~0ULL : ((1ULL << nv) - 1ULL);
        uint64_t *chk = (uint64_t *)calloc((size_t)m_rows, sizeof(uint64_t));
        if (chk) {
            uint64_t nz = 0ULL;
            for (int j = 0; j < n_cols; ++j) {
                uint64_t xj = out[j] & mask;
                if (!xj) continue;
                nz |= xj;
                for (int32_t k = c_ptr[j]; k < c_ptr[j + 1]; ++k) chk[c_rows[k]] ^= xj;
            }
            uint64_t bad = 0ULL;
            for (int r = 0; r < m_rows; ++r) {
                if (chk[r] & mask) ++bad_rows;
                bad |= chk[r];
            }
            valid_vecs = __builtin_popcountll(nz & (~bad) & mask);
            free(chk);
        }
    }

    if (n_vecs_out) *n_vecs_out = valid_vecs;
    if (bad_rows_out) *bad_rows_out = bad_rows;
    if (vram_leak_kb_out) *vram_leak_kb_out = (v_free0 > v_free1) ? (double)(v_free0 - v_free1) / 1024.0 : 0.0;

    free(c_ptr); free(c_rows); free(out);
    return (nv > 0) ? 0 : -4;
}
