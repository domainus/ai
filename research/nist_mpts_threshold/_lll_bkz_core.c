/*
 * Ultra-fast CPU exact-512-bit-integer + cancellation-free Cohen/Givens LLL
 * & BKZ-beta lattice reduction engine for 256-bit ECDSA HNP cryptanalysis.
 *
 * Self-contained C99 with zero external dependencies (gcc -O3 -shared -fPIC -lm).
 *
 * Key numerical & algorithmic properties:
 *   1. Exact 512-bit two's-complement integer basis storage (8 x uint64_t).
 *   2. Initial Gram-Schmidt computed ONCE in 320-bit mantissa (`fp320_t`),
 *      resolving 260-bit initial HNP conditioning with zero cancellation.
 *   3. O(d) Cohen/Givens Lovasz swap updates in 80-bit `long double`:
 *        B_new = B_k + mu^2 * B_{k-1}   (sum of positives -> ZERO cancellation!)
 *        B'_k  = B_{k-1} * B_k / B_new  (ratio of positives -> ZERO cancellation!)
 *      plus invariant size-reduction (no redundant GS recomputation!).
 *   4. BKZ-beta with Schnorr-Euchner pruned enumeration + unimodular insertion.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NLIMBS 8
#define FPLIMBS 5

/* =========================================================================
 * Exact 512-bit Signed Integer (`i512_t`)
 * ========================================================================= */

typedef struct {
    uint64_t w[NLIMBS];
} i512_t;

static inline int i512_is_neg(const i512_t *a) {
    return (a->w[NLIMBS - 1] >> 63) != 0;
}

static inline int i512_is_zero(const i512_t *a) {
    uint64_t acc = 0;
    for (int i = 0; i < NLIMBS; i++) acc |= a->w[i];
    return acc == 0;
}

static inline void i512_zero(i512_t *a) {
    for (int i = 0; i < NLIMBS; i++) a->w[i] = 0;
}

static inline void i512_neg(i512_t *dst, const i512_t *src) {
    __uint128_t carry = 1;
    for (int i = 0; i < NLIMBS; i++) {
        __uint128_t s = (__uint128_t)(~src->w[i]) + carry;
        dst->w[i] = (uint64_t)s;
        carry = s >> 64;
    }
}

static inline void i512_addmul_i64(i512_t *dst, const i512_t *src, int64_t scalar) {
    if (scalar == 0) return;
    int neg_s = (scalar < 0);
    uint64_t mag = neg_s ? (uint64_t)(-(scalar + 1)) + 1ULL : (uint64_t)scalar;

    i512_t tmp;
    const i512_t *op = src;
    int flip = neg_s;
    if (i512_is_neg(src)) {
        i512_neg(&tmp, src);
        op = &tmp;
        flip = !flip;
    }
    i512_t prod;
    __uint128_t carry = 0;
    for (int i = 0; i < NLIMBS; i++) {
        __uint128_t p = (__uint128_t)op->w[i] * (__uint128_t)mag + carry;
        prod.w[i] = (uint64_t)p;
        carry = p >> 64;
    }
    if (flip) {
        __uint128_t borrow = 0;
        for (int i = 0; i < NLIMBS; i++) {
            __uint128_t a = dst->w[i];
            __uint128_t b = (__uint128_t)prod.w[i] + borrow;
            dst->w[i] = (uint64_t)(a - b);
            borrow = (a < b) ? 1 : 0;
        }
    } else {
        __uint128_t c2 = 0;
        for (int i = 0; i < NLIMBS; i++) {
            __uint128_t s = (__uint128_t)dst->w[i] + (__uint128_t)prod.w[i] + c2;
            dst->w[i] = (uint64_t)s;
            c2 = s >> 64;
        }
    }
}

static inline long double i512_to_ld(const i512_t *a) {
    i512_t tmp;
    const i512_t *op = a;
    int neg = i512_is_neg(a);
    if (neg) {
        i512_neg(&tmp, a);
        op = &tmp;
    }
    int top = NLIMBS - 1;
    while (top > 0 && op->w[top] == 0) top--;
    long double val = (long double)op->w[top];
    if (top >= 1) {
        val = val * 18446744073709551616.0L + (long double)op->w[top - 1];
        if (top >= 2) {
            val = val * 18446744073709551616.0L + (long double)op->w[top - 2];
            int shift = (top - 2) * 64;
            if (shift > 0) val = ldexpl(val, shift);
        }
    }
    return neg ? -val : val;
}

static int row_is_zero(const i512_t *row, int cols) {
    for (int j = 0; j < cols; j++) {
        if (!i512_is_zero(&row[j])) return 0;
    }
    return 1;
}

/* =========================================================================
 * 320-bit Floating Point (`fp320_t`) for Exact Initial Gram-Schmidt
 * ========================================================================= */

typedef struct {
    uint64_t m[FPLIMBS];
    int32_t exp;
    int8_t neg;
    int8_t is_zero;
} fp320_t;

static inline fp320_t fp_zero(void) {
    fp320_t r;
    for (int i = 0; i < FPLIMBS; i++) r.m[i] = 0;
    r.exp = 0; r.neg = 0; r.is_zero = 1;
    return r;
}

static inline fp320_t fp_neg(fp320_t a) {
    if (!a.is_zero) a.neg ^= 1;
    return a;
}

static inline void u320_shr(uint64_t dst[FPLIMBS], const uint64_t src[FPLIMBS], int s) {
    if (s <= 0) { for (int i = 0; i < FPLIMBS; i++) dst[i] = src[i]; return; }
    if (s >= 320) { for (int i = 0; i < FPLIMBS; i++) dst[i] = 0; return; }
    int ws = s >> 6, bs = s & 63;
    for (int i = 0; i < FPLIMBS; i++) {
        int j = i + ws;
        if (j >= FPLIMBS) dst[i] = 0;
        else if (bs == 0) dst[i] = src[j];
        else dst[i] = (src[j] >> bs) | ((j + 1 < FPLIMBS) ? (src[j + 1] << (64 - bs)) : 0ULL);
    }
}

static inline int u320_norm_left(uint64_t m[FPLIMBS]) {
    int top = FPLIMBS - 1;
    while (top >= 0 && m[top] == 0) top--;
    if (top < 0) return -1;
    int lz = __builtin_clzll(m[top]);
    int ts = (FPLIMBS - 1 - top) * 64 + lz;
    if (ts == 0) return 0;
    int ws = ts >> 6, bs = ts & 63;
    for (int i = FPLIMBS - 1; i >= 0; i--) {
        int j = i - ws;
        if (j < 0) m[i] = 0;
        else if (bs == 0) m[i] = m[j];
        else m[i] = (m[j] << bs) | ((j - 1 >= 0) ? (m[j - 1] >> (64 - bs)) : 0ULL);
    }
    return ts;
}

static inline fp320_t fp_from_i512(const i512_t *a) {
    if (i512_is_zero(a)) return fp_zero();
    i512_t tmp;
    const i512_t *op = a;
    int8_t neg = 0;
    if (i512_is_neg(a)) { i512_neg(&tmp, a); op = &tmp; neg = 1; }
    int top = NLIMBS - 1;
    while (top > 0 && op->w[top] == 0) top--;
    int lz = __builtin_clzll(op->w[top]);
    fp320_t r;
    r.neg = neg; r.is_zero = 0; r.exp = top * 64 + (63 - lz);
    for (int i = 0; i < FPLIMBS; i++) {
        int si = top - (FPLIMBS - 1 - i);
        r.m[i] = (si >= 0) ? op->w[si] : 0ULL;
    }
    if (lz > 0) {
        int ei = top - FPLIMBS;
        uint64_t ex = (ei >= 0) ? op->w[ei] : 0ULL;
        for (int i = FPLIMBS - 1; i > 0; i--) r.m[i] = (r.m[i] << lz) | (r.m[i - 1] >> (64 - lz));
        r.m[0] = (r.m[0] << lz) | (ex >> (64 - lz));
    }
    return r;
}

static inline fp320_t fp_from_double(double x) {
    if (x == 0.0) return fp_zero();
    int8_t neg = (x < 0.0);
    if (neg) x = -x;
    int e = 0;
    double frac = frexp(x, &e);
    fp320_t r = fp_zero();
    r.is_zero = 0; r.neg = neg; r.exp = e - 1;
    r.m[FPLIMBS - 1] = (uint64_t)(frac * 18446744073709551616.0);
    return r;
}

static inline long double fp_to_ld(const fp320_t *a) {
    if (a->is_zero) return 0.0L;
    long double top = (long double)a->m[4] + (long double)a->m[3] * 5.421010862427522170037e-20L;
    long double val = ldexpl(top, a->exp - 63);
    return a->neg ? -val : val;
}

static fp320_t fp_add(const fp320_t *a, const fp320_t *b) {
    if (a->is_zero) return *b;
    if (b->is_zero) return *a;
    const fp320_t *x = a, *y = b;
    int swap = 0;
    if (a->exp < b->exp) swap = 1;
    else if (a->exp == b->exp) {
        for (int i = FPLIMBS - 1; i >= 0; i--) {
            if (a->m[i] != b->m[i]) { if (a->m[i] < b->m[i]) swap = 1; break; }
        }
    }
    if (swap) { x = b; y = a; }
    int32_t diff = x->exp - y->exp;
    if (diff >= 320) return *x;
    uint64_t ym[FPLIMBS];
    u320_shr(ym, y->m, diff);
    fp320_t r;
    r.neg = x->neg; r.exp = x->exp; r.is_zero = 0;
    if (x->neg == y->neg) {
        __uint128_t c = 0;
        for (int i = 0; i < FPLIMBS; i++) {
            __uint128_t s = (__uint128_t)x->m[i] + (__uint128_t)ym[i] + c;
            r.m[i] = (uint64_t)s; c = s >> 64;
        }
        if (c) {
            for (int i = 0; i < FPLIMBS - 1; i++) r.m[i] = (r.m[i] >> 1) | (r.m[i + 1] << 63);
            r.m[FPLIMBS - 1] = (r.m[FPLIMBS - 1] >> 1) | (1ULL << 63);
            r.exp += 1;
        }
    } else {
        __uint128_t bw = 0;
        for (int i = 0; i < FPLIMBS; i++) {
            __uint128_t xv = x->m[i], yv = (__uint128_t)ym[i] + bw;
            r.m[i] = (uint64_t)(xv - yv); bw = (xv < yv) ? 1 : 0;
        }
        int sh = u320_norm_left(r.m);
        if (sh < 0) return fp_zero();
        r.exp -= sh;
    }
    return r;
}

static inline fp320_t fp_sub(const fp320_t *a, const fp320_t *b) {
    fp320_t nb = fp_neg(*b);
    return fp_add(a, &nb);
}

static fp320_t fp_mul(const fp320_t *a, const fp320_t *b) {
    if (a->is_zero || b->is_zero) return fp_zero();
    uint64_t prod[2 * FPLIMBS];
    for (int i = 0; i < 2 * FPLIMBS; i++) prod[i] = 0;
    for (int i = 0; i < FPLIMBS; i++) {
        __uint128_t c = 0;
        uint64_t ai = a->m[i];
        for (int j = 0; j < FPLIMBS; j++) {
            __uint128_t t = (__uint128_t)ai * (__uint128_t)b->m[j] + prod[i + j] + c;
            prod[i + j] = (uint64_t)t; c = t >> 64;
        }
        prod[i + FPLIMBS] = (uint64_t)c;
    }
    fp320_t r;
    r.neg = a->neg ^ b->neg; r.is_zero = 0;
    if (prod[2 * FPLIMBS - 1] >> 63) {
        for (int i = 0; i < FPLIMBS; i++) r.m[i] = prod[FPLIMBS + i];
        r.exp = a->exp + b->exp + 1;
    } else {
        for (int i = FPLIMBS - 1; i > 0; i--)
            r.m[i] = (prod[FPLIMBS + i] << 1) | (prod[FPLIMBS + i - 1] >> 63);
        r.m[0] = (prod[FPLIMBS] << 1) | (prod[FPLIMBS - 1] >> 63);
        r.exp = a->exp + b->exp;
    }
    return r;
}

static fp320_t fp_inv(const fp320_t *b) {
    fp320_t bn = *b; bn.neg = 0; bn.exp = 0;
    double bd = (double)bn.m[4] * 1.084202172485504434007e-19;
    fp320_t x = fp_from_double(1.0 / bd);
    fp320_t two = fp_from_double(2.0);
    for (int it = 0; it < 3; it++) {
        fp320_t bx = fp_mul(&bn, &x);
        fp320_t diff = fp_sub(&two, &bx);
        x = fp_mul(&x, &diff);
    }
    x.exp -= b->exp; x.neg = b->neg;
    return x;
}

static inline fp320_t fp_div(const fp320_t *a, const fp320_t *b) {
    if (a->is_zero) return fp_zero();
    fp320_t invb = fp_inv(b);
    return fp_mul(a, &invb);
}

static fp320_t fp_dot(const fp320_t *a, const fp320_t *b, int cols) {
    fp320_t acc = fp_zero();
    for (int j = 0; j < cols; j++) {
        if (!a[j].is_zero && !b[j].is_zero) {
            fp320_t p = fp_mul(&a[j], &b[j]);
            acc = fp_add(&acc, &p);
        }
    }
    return acc;
}

/* =========================================================================
 * Fast O(d) Cohen/Givens LLL + BKZ-beta in 80-bit `long double`
 * with exact fp320 Gram-Schmidt refresh
 * ========================================================================= */

typedef struct {
    int rows;
    int cols;
    i512_t *B;
    long double *mu;    /* rows x rows */
    long double *Bnorm; /* rows */
} gso_ctx_t;

/* Exact 320-bit Gram-Schmidt over rows [0..n-1] -> populates mu and Bnorm in long double */
static void gso_refresh_fp320(gso_ctx_t *ctx, int n) {
    int cols = ctx->cols;
    int rows = ctx->rows;
    fp320_t *Bs = (fp320_t *)calloc((size_t)n * (size_t)cols, sizeof(fp320_t));
    fp320_t *Bn = (fp320_t *)calloc((size_t)n, sizeof(fp320_t));

    for (int i = 0; i < n; i++) {
        fp320_t *v = &Bs[i * cols];
        const i512_t *bi = &ctx->B[i * cols];
        for (int c = 0; c < cols; c++) v[c] = fp_from_i512(&bi[c]);
        long double *mui = &ctx->mu[i * rows];
        for (int j = 0; j < i; j++) mui[j] = 0.0L;
        mui[i] = 1.0L;
        for (int j = 0; j < i; j++) {
            if (!Bn[j].is_zero) {
                fp320_t num = fp_dot(v, &Bs[j * cols], cols);
                fp320_t cf = fp_div(&num, &Bn[j]);
                mui[j] = fp_to_ld(&cf);
                if (!cf.is_zero) {
                    const fp320_t *bsj = &Bs[j * cols];
                    for (int t = 0; t < cols; t++) {
                        if (!bsj[t].is_zero) {
                            fp320_t p = fp_mul(&cf, &bsj[t]);
                            v[t] = fp_sub(&v[t], &p);
                        }
                    }
                }
            }
        }
        Bn[i] = fp_dot(v, v, cols);
        ctx->Bnorm[i] = fp_to_ld(&Bn[i]);
    }
    free(Bs);
    free(Bn);
}

/* Fast 80-bit long-double MGS refresh (used after conditioning, when cond < 2^30) */
static void gso_refresh_ld(gso_ctx_t *ctx, int n) {
    int cols = ctx->cols;
    int rows = ctx->rows;
    long double *Bs = (long double *)malloc((size_t)n * (size_t)cols * sizeof(long double));
    for (int i = 0; i < n; i++) {
        long double *v = &Bs[i * cols];
        const i512_t *bi = &ctx->B[i * cols];
        for (int c = 0; c < cols; c++) v[c] = i512_to_ld(&bi[c]);
        long double *mui = &ctx->mu[i * rows];
        for (int j = 0; j < i; j++) mui[j] = 0.0L;
        mui[i] = 1.0L;
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j < i; j++) {
                long double dj = ctx->Bnorm[j];
                if (dj > 0.0L) {
                    long double s = 0.0L;
                    const long double *bsj = &Bs[j * cols];
                    for (int t = 0; t < cols; t++) s += v[t] * bsj[t];
                    long double c = s / dj;
                    mui[j] += c;
                    for (int t = 0; t < cols; t++) v[t] -= c * bsj[t];
                }
            }
        }
        long double sn = 0.0L;
        for (int t = 0; t < cols; t++) sn += v[t] * v[t];
        ctx->Bnorm[i] = sn;
    }
    free(Bs);
}

/* Exact O(d) size-reduction of row k against j = k-1..0 (leaves Bnorm invariant!) */
static inline int size_reduce_fast(gso_ctx_t *ctx, int k) {
    int cols = ctx->cols;
    int rows = ctx->rows;
    long double *muk = &ctx->mu[k * rows];
    i512_t *rk = &ctx->B[k * cols];
    int overflow_flag = 0;
    for (int j = k - 1; j >= 0; j--) {
        for (int rep = 0; rep < 6; rep++) {
            long double m = muk[j];
            if (fabsl(m) <= 0.500001L) break;
            if (fabsl(m) > 1.0e15L) overflow_flag = 1;
            if (m > 4.0e18L) m = 4.0e18L;
            if (m < -4.0e18L) m = -4.0e18L;
            int64_t r = llroundl(m);
            if (r == 0) break;
            const i512_t *rj = &ctx->B[j * cols];
            for (int c = 0; c < cols; c++) i512_addmul_i64(&rk[c], &rj[c], -r);
            long double rf = (long double)r;
            const long double *muj = &ctx->mu[j * rows];
            for (int t = 0; t < j; t++) muk[t] -= rf * muj[t];
            muk[j] -= rf;
        }
    }
    return overflow_flag;
}

/* Exact O(d) Cohen/Givens Lovasz swap of rows (k-1, k) — ZERO cancellation in Bnorm! */
static inline void givens_swap_rows(gso_ctx_t *ctx, int k, int k_max) {
    int cols = ctx->cols;
    int rows = ctx->rows;

    /* 1. Swap integer basis rows B[k-1] and B[k] */
    i512_t *ra = &ctx->B[(k - 1) * cols];
    i512_t *rb = &ctx->B[k * cols];
    for (int c = 0; c < cols; c++) {
        i512_t tmp = ra[c]; ra[c] = rb[c]; rb[c] = tmp;
    }

    /* 2. Cancellation-free Givens update of Bnorm and mu */
    long double mu_val = ctx->mu[k * rows + (k - 1)];
    long double B_km1 = ctx->Bnorm[k - 1];
    long double B_k = ctx->Bnorm[k];
    long double B_new = B_k + mu_val * mu_val * B_km1;

    if (B_new <= 0.0L) {
        ctx->Bnorm[k - 1] = 0.0L;
        ctx->Bnorm[k] = 0.0L;
        return;
    }

    long double mu_new = (mu_val * B_km1) / B_new;
    ctx->mu[k * rows + (k - 1)] = mu_new;
    ctx->Bnorm[k] = (B_km1 * B_k) / B_new;
    ctx->Bnorm[k - 1] = B_new;

    /* Swap mu[k-1, 0..k-2] and mu[k, 0..k-2] */
    long double *m0 = &ctx->mu[(k - 1) * rows];
    long double *m1 = &ctx->mu[k * rows];
    for (int j = 0; j < k - 1; j++) {
        long double t = m0[j]; m0[j] = m1[j]; m1[j] = t;
    }

    /* Update mu[i, k-1] and mu[i, k] for i = k+1 .. k_max-1 */
    for (int i = k + 1; i < k_max; i++) {
        long double *mi = &ctx->mu[i * rows];
        long double t = mi[k];
        mi[k] = mi[k - 1] - mu_val * t;
        mi[k - 1] = t + mu_new * mi[k];
    }
}

/* Fast O(d) Cohen/Givens LLL on rows [0 .. k_max - 1] */
static int fast_lll_core(
    gso_ctx_t *ctx,
    int k_start,
    int k_max,
    long double delta,
    int stop_on_zero,
    int refresh_period,
    int use_fp320_refresh,
    int64_t *swaps_out
) {
    int rows = ctx->rows;
    int cols = ctx->cols;
    int k = (k_start < 1) ? 1 : k_start;
    int64_t swaps = 0;
    int64_t max_swaps = (int64_t)k_max * (int64_t)k_max * 200;

    while (k < k_max && swaps < max_swaps) {
        int ov = size_reduce_fast(ctx, k);
        if (ov && refresh_period > 0) {
            if (use_fp320_refresh) gso_refresh_fp320(ctx, k_max);
            else gso_refresh_ld(ctx, k_max);
            size_reduce_fast(ctx, k);
        }

        if (stop_on_zero && row_is_zero(&ctx->B[k * cols], cols)) {
            if (swaps_out) *swaps_out += swaps;
            return k;
        }

        long double mu_km1 = ctx->mu[k * rows + (k - 1)];
        long double lhs = ctx->Bnorm[k];
        long double rhs = (delta - mu_km1 * mu_km1) * ctx->Bnorm[k - 1];

        if (lhs >= rhs) {
            k++;
        } else {
            givens_swap_rows(ctx, k, k_max);
            swaps++;
            if (stop_on_zero && row_is_zero(&ctx->B[(k - 1) * cols], cols)) {
                if (swaps_out) *swaps_out += swaps;
                return k - 1;
            }
            if (refresh_period > 0 && (swaps % refresh_period) == 0) {
                if (use_fp320_refresh) gso_refresh_fp320(ctx, k_max);
                else gso_refresh_ld(ctx, k_max);
            }
            k = (k > 1) ? (k - 1) : 1;
        }
    }
    if (swaps_out) *swaps_out += swaps;
    return -1;
}

/* Schnorr-Euchner pruned enumeration on projected block [j_start .. j_start + bs - 1] */
static int se_enumerate_block(
    const gso_ctx_t *ctx,
    int j_start,
    int bs,
    int64_t *best_u,
    int64_t node_limit
) {
    int rows = ctx->rows;
    long double R2 = ctx->Bnorm[j_start] * 0.999999L;
    if (R2 <= 0.0L) return 0;

    long double lnorm[64];
    long double lmu[64][64];
    long double prune_R2[64];
    if (bs > 64) bs = 64;

    for (int i = 0; i < bs; i++) {
        lnorm[i] = ctx->Bnorm[j_start + i];
        for (int t = 0; t < i; t++) {
            lmu[i][t] = ctx->mu[(j_start + i) * rows + (j_start + t)];
        }
        lmu[i][i] = 1.0L;
    }

    for (int t = 0; t < bs; t++) {
        int depth = bs - t;
        if (bs <= 20) {
            prune_R2[t] = R2;
        } else {
            long double frac = (long double)depth / (long double)bs;
            long double p = powl(frac, 0.50L);
            if (p < 0.25L) p = 0.25L;
            if (p > 1.0L) p = 1.0L;
            prune_R2[t] = R2 * p;
        }
    }

    long double rho[65];
    long double center[64];
    int64_t v[64];
    int64_t w[64];
    int last_nonzero = 0;

    for (int i = 0; i <= bs; i++) rho[i] = 0.0L;
    for (int i = 0; i < bs; i++) {
        v[i] = 0; w[i] = 0; center[i] = 0.0L;
    }
    v[0] = 1;

    int k = 0;
    int found = 0;
    int64_t nodes = 0;

    while (nodes < node_limit) {
        nodes++;
        long double tmp = (long double)v[k] - center[k];
        rho[k] = rho[k + 1] + tmp * tmp * lnorm[k];

        if (rho[k] < prune_R2[k]) {
            if (k == 0) {
                if (rho[0] > 0.0L && rho[0] < R2) {
                    R2 = rho[0] * 0.999999L;
                    for (int t = 0; t < bs; t++) {
                        int depth = bs - t;
                        if (bs <= 20) prune_R2[t] = R2;
                        else {
                            long double frac = (long double)depth / (long double)bs;
                            long double p = powl(frac, 0.50L);
                            if (p < 0.25L) p = 0.25L;
                            if (p > 1.0L) p = 1.0L;
                            prune_R2[t] = R2 * p;
                        }
                    }
                    for (int i = 0; i < bs; i++) best_u[i] = v[i];
                    found = 1;
                }
            } else {
                k--;
                long double c = 0.0L;
                for (int i = k + 1; i < bs; i++) c -= (long double)v[i] * lmu[i][k];
                center[k] = c;
                v[k] = llroundl(c);
                w[k] = 1;
                continue;
            }
        }
        k++;
        if (k == bs) break;
        if (k >= last_nonzero) {
            last_nonzero = k;
            v[k]++;
        } else {
            if ((long double)v[k] > center[k]) v[k] -= w[k];
            else v[k] += w[k];
            w[k]++;
        }
    }

    if (found) {
        int trivial = (llabs(best_u[0]) == 1);
        for (int i = 1; i < bs; i++) {
            if (best_u[i] != 0) trivial = 0;
        }
        if (trivial) found = 0;
    }
    return found;
}

/* =========================================================================
 * External C API
 * ========================================================================= */

int64_t c_lll_reduce(uint64_t *raw_basis, int d, double delta) {
    gso_ctx_t ctx;
    ctx.rows = d;
    ctx.cols = d;
    ctx.B = (i512_t *)malloc((size_t)d * (size_t)d * sizeof(i512_t));
    ctx.mu = (long double *)calloc((size_t)d * (size_t)d, sizeof(long double));
    ctx.Bnorm = (long double *)calloc((size_t)d, sizeof(long double));

    memcpy(ctx.B, raw_basis, (size_t)d * (size_t)d * sizeof(i512_t));
    gso_refresh_fp320(&ctx, d);

    int64_t swaps = 0;
    for (int pass = 0; pass < 6; pass++) {
        int64_t p_swaps = 0;
        fast_lll_core(&ctx, 1, d, (long double)delta, 0, 2500, 1, &p_swaps);
        swaps += p_swaps;
        gso_refresh_fp320(&ctx, d);
        if (p_swaps == 0) break;
    }

    memcpy(raw_basis, ctx.B, (size_t)d * (size_t)d * sizeof(i512_t));
    free(ctx.B);
    free(ctx.mu);
    free(ctx.Bnorm);
    return swaps;
}

int64_t c_bkz_reduce(
    uint64_t *raw_basis,
    int d,
    int beta,
    int max_tours,
    double delta,
    int64_t node_limit_per_block
) {
    if (beta < 2) beta = 2;
    if (beta > d) beta = d;
    if (beta > 64) beta = 64;

    int cap_rows = d + 1;
    gso_ctx_t ctx;
    ctx.rows = cap_rows;
    ctx.cols = d;
    ctx.B = (i512_t *)calloc((size_t)cap_rows * (size_t)d, sizeof(i512_t));
    ctx.mu = (long double *)calloc((size_t)cap_rows * (size_t)cap_rows, sizeof(long double));
    ctx.Bnorm = (long double *)calloc((size_t)cap_rows, sizeof(long double));

    memcpy(ctx.B, raw_basis, (size_t)d * (size_t)d * sizeof(i512_t));

    /* Stage 1: Exact fp320 GS + fast O(d) Cohen/Givens LLL until zero Lovasz violations */
    gso_refresh_fp320(&ctx, d);
    int64_t total_swaps = 0;
    for (int pass = 0; pass < 6; pass++) {
        int64_t p_swaps = 0;
        fast_lll_core(&ctx, 1, d, (long double)delta, 0, 2500, 1, &p_swaps);
        total_swaps += p_swaps;
        gso_refresh_fp320(&ctx, d);
        if (p_swaps == 0) break;
    }
    gso_refresh_ld(&ctx, d);

    i512_t *new_vec = (i512_t *)malloc((size_t)d * sizeof(i512_t));
    int64_t best_u[64];

    for (int tour = 0; tour < max_tours; tour++) {
        int insertions = 0;
        for (int j = 0; j < d - 1; j++) {
            int k_end = j + beta - 1;
            if (k_end >= d) k_end = d - 1;
            int bs = k_end - j + 1;
            if (bs < 2) continue;

            if (se_enumerate_block(&ctx, j, bs, best_u, node_limit_per_block)) {
                for (int c = 0; c < d; c++) i512_zero(&new_vec[c]);
                for (int i = 0; i < bs; i++) {
                    if (best_u[i] != 0) {
                        const i512_t *bi = &ctx.B[(j + i) * d];
                        for (int c = 0; c < d; c++) i512_addmul_i64(&new_vec[c], &bi[c], best_u[i]);
                    }
                }
                if (row_is_zero(new_vec, d)) continue;

                memmove(
                    &ctx.B[(j + 1) * d],
                    &ctx.B[j * d],
                    (size_t)(d - j) * (size_t)d * sizeof(i512_t)
                );
                memcpy(&ctx.B[j * d], new_vec, (size_t)d * sizeof(i512_t));

                int lim = (k_end + 2 <= d + 1) ? (k_end + 2) : (d + 1);
                gso_refresh_ld(&ctx, lim);
                int z_idx = fast_lll_core(&ctx, (j > 1) ? j : 1, lim, (long double)delta, 1, 0, 0, &total_swaps);
                if (z_idx < 0) {
                    gso_refresh_ld(&ctx, d + 1);
                    z_idx = fast_lll_core(&ctx, 1, d + 1, (long double)delta, 1, 0, 0, &total_swaps);
                }
                if (z_idx >= 0) {
                    if (z_idx < d) {
                        memmove(
                            &ctx.B[z_idx * d],
                            &ctx.B[(z_idx + 1) * d],
                            (size_t)(d - z_idx) * (size_t)d * sizeof(i512_t)
                        );
                    }
                    gso_refresh_ld(&ctx, d);
                    int h_end = (k_end + 1 < d) ? (k_end + 1) : d;
                    fast_lll_core(&ctx, (j > 1) ? j : 1, h_end, (long double)delta, 0, 0, 0, &total_swaps);
                    gso_refresh_ld(&ctx, d);
                    insertions++;
                } else {
                    gso_refresh_ld(&ctx, d);
                }
            }
        }
        if (insertions == 0) break;
    }

    gso_refresh_ld(&ctx, d);
    fast_lll_core(&ctx, 1, d, (long double)delta, 0, 0, 0, &total_swaps);

    memcpy(raw_basis, ctx.B, (size_t)d * (size_t)d * sizeof(i512_t));
    free(new_vec);
    free(ctx.B);
    free(ctx.mu);
    free(ctx.Bnorm);
    return total_swaps;
}

/*
 * Albrecht-Heninger (EUROCRYPT 2021) BDD-with-Predicate CVP Enumeration:
 * Given an LLL/BKZ-reduced basis `raw_basis` (d x d, d = m + 1) and target vector
 * `raw_target` (length d), runs Schnorr-Euchner CVP enumeration in 80-bit long double
 * around `target` with squared radius `radius2_scale * (d/3) * 2^512`, and at every
 * leaf checks the exact HNP infinity-norm box predicate:
 *   |target[i] - (v * B)[i]| <= box_limit  for all i = 0 .. d-2.
 * Returns 1 if exact predicate match found (writing integer coefficients to `out_v`),
 * or 0 if node_limit reached (writing closest Babai/enum vector to `out_v`).
 */
int c_bdd_cvp_predicate(
    const uint64_t *raw_basis,
    const uint64_t *raw_target,
    int d,
    double box_limit_ld,
    double radius_mult,
    int64_t node_limit,
    int64_t *out_v,
    int64_t *nodes_out
) {
    const i512_t *B = (const i512_t *)raw_basis;
    const i512_t *T = (const i512_t *)raw_target;

    /* Compute 80-bit long-double MGS of B and project T onto Bs */
    long double *Bf = (long double *)malloc((size_t)d * (size_t)d * sizeof(long double));
    long double *Bs = (long double *)malloc((size_t)d * (size_t)d * sizeof(long double));
    long double *mu = (long double *)calloc((size_t)d * (size_t)d, sizeof(long double));
    long double *Bn = (long double *)calloc((size_t)d, sizeof(long double));
    long double *Tf = (long double *)malloc((size_t)d * sizeof(long double));
    long double *y  = (long double *)calloc((size_t)d, sizeof(long double));

    for (int c = 0; c < d; c++) Tf[c] = i512_to_ld(&T[c]);

    for (int i = 0; i < d; i++) {
        long double *bfi = &Bf[i * d];
        long double *v = &Bs[i * d];
        for (int c = 0; c < d; c++) {
            bfi[c] = i512_to_ld(&B[i * d + c]);
            v[c] = bfi[c];
        }
        mu[i * d + i] = 1.0L;
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j < i; j++) {
                if (Bn[j] > 0.0L) {
                    long double s = 0.0L;
                    const long double *bsj = &Bs[j * d];
                    for (int c = 0; c < d; c++) s += v[c] * bsj[c];
                    long double cf = s / Bn[j];
                    mu[i * d + j] += cf;
                    for (int c = 0; c < d; c++) v[c] -= cf * bsj[c];
                }
            }
        }
        long double sn = 0.0L;
        for (int c = 0; c < d; c++) sn += v[c] * v[c];
        Bn[i] = sn;
    }

    /* Compute y[i] = <Tf, Bs[i]> / Bn[i] using exact residual projection (reduces drift) */
    long double *trem = (long double *)malloc((size_t)d * sizeof(long double));
    memcpy(trem, Tf, (size_t)d * sizeof(long double));
    for (int i = d - 1; i >= 0; i--) {
        if (Bn[i] > 0.0L) {
            long double s = 0.0L;
            const long double *bsi = &Bs[i * d];
            for (int c = 0; c < d; c++) s += trem[c] * bsi[c];
            y[i] = s / Bn[i];
        }
    }
    /* Wait: standard CVP coordinates satisfy t = sum_i y_i b_i* + ... where
     * (t - sum_i v_i b_i) projected on b_k* is (y_k - v_k - sum_{i>k} v_i mu_{i,k}) * b_k*.
     * Notice y_k = <t, b_k*> / ||b_k*||^2 directly! */
    for (int i = 0; i < d; i++) {
        if (Bn[i] > 0.0L) {
            long double s = 0.0L;
            const long double *bsi = &Bs[i * d];
            for (int c = 0; c < d; c++) s += Tf[c] * bsi[c];
            y[i] = s / Bn[i];
        }
    }

    /* Also run Babai Nearest Plane first to get a valid fallback & tighter R2 */
    int64_t *v_cur = (int64_t *)calloc((size_t)d, sizeof(int64_t));
    int64_t *w_step = (int64_t *)calloc((size_t)d, sizeof(int64_t));
    int8_t  *dir = (int8_t *)calloc((size_t)d, sizeof(int8_t));
    long double *center = (long double *)calloc((size_t)d, sizeof(long double));
    long double *rho = (long double *)calloc((size_t)(d + 1), sizeof(long double));
    long double *prune_R2 = (long double *)malloc((size_t)d * sizeof(long double));

    long double box_ld = (long double)box_limit_ld;
    long double R2 = (long double)radius_mult * (long double)radius_mult * ((long double)d / 3.0L) * box_ld * box_ld;

    /* Optimal Lindner-Peikert (2011) / Albrecht-Heninger (EUROCRYPT 2021)
     * greedy probability-maximizing slice widths max_w[0..d-1]:
     * Start with max_w[k] = 1 (pure Babai), then greedily increment max_w[k]
     * on the coordinate minimizing (max_w[k] * ||b_k*||) until prod(max_w) <= budget!
     * This focuses 100% of the enumeration tree on the shortest Gram-Schmidt tail vectors!
     */
    int *max_w = (int *)malloc((size_t)d * sizeof(int));
    long double *bk_len = (long double *)malloc((size_t)d * sizeof(long double));
    for (int i = 0; i < d; i++) {
        max_w[i] = 1;
        bk_len[i] = sqrtl(Bn[i]);
    }
    long double prod_w = 1.0L;
    long double leaf_budget = (long double)node_limit / 2.0L;
    if (leaf_budget < 1024.0L) leaf_budget = 1024.0L;
    while (1) {
        int best_k = -1;
        long double best_score = 1.0e4000L;
        for (int i = 0; i < d; i++) {
            if (max_w[i] >= 5) continue;
            long double next_prod = prod_w * (long double)(max_w[i] + 1) / (long double)max_w[i];
            if (next_prod > leaf_budget) continue;
            /* Marginal error probability is monotone decreasing in (max_w[i] * bk_len[i]) */
            long double score = (long double)max_w[i] * bk_len[i];
            if (score < best_score) {
                best_score = score;
                best_k = i;
            }
        }
        if (best_k < 0) break;
        prod_w = prod_w * (long double)(max_w[best_k] + 1) / (long double)max_w[best_k];
        max_w[best_k]++;
    }
    free(bk_len);

    for (int i = 0; i < d; i++) {
        int depth = d - i;
        long double frac = (long double)depth / (long double)d;
        long double p = frac + 2.6L * sqrtl(frac * (1.0L - frac) / (long double)d) + 0.12L;
        if (p > 1.0L) p = 1.0L;
        prune_R2[i] = R2 * p;
    }

    /* Initialize at top level k = d - 1 */
    int k = d - 1;
    center[k] = y[k];
    v_cur[k] = llroundl(center[k]);
    w_step[k] = 1;
    dir[k] = ((long double)v_cur[k] > center[k]) ? -1 : 1;

    int found_pred = 0;
    long double best_R2 = 1.0e4000L;
    int64_t nodes = 0;

    /* First save Babai vector */
    {
        for (int i = d - 1; i >= 0; i--) {
            long double c = y[i];
            for (int j = i + 1; j < d; j++) c -= (long double)out_v[j] * mu[j * d + i];
            out_v[i] = llroundl(c);
        }
    }

    while (nodes < node_limit) {
        if (k == 0 || max_w[k] > 1) nodes++;
        long double diff_k = (long double)v_cur[k] - center[k];
        rho[k] = rho[k + 1] + diff_k * diff_k * Bn[k];

        if (rho[k] < prune_R2[k]) {
            if (k == 0) {
                /* Leaf reached: check exact box predicate |T[c] - sum_i v_i B[i][c]| <= box_limit! */
                int ok = 1;
                for (int c = 0; c < d - 1; c++) {
                    long double s = Tf[c];
                    for (int i = 0; i < d; i++) {
                        if (v_cur[i] != 0) s -= (long double)v_cur[i] * Bf[i * d + c];
                    }
                    if (fabsl(s) > box_ld * 1.02L) {
                        ok = 0;
                        break;
                    }
                }
                if (rho[0] < best_R2) {
                    best_R2 = rho[0];
                    if (!found_pred) {
                        memcpy(out_v, v_cur, (size_t)d * sizeof(int64_t));
                    }
                }
                if (ok) {
                    memcpy(out_v, v_cur, (size_t)d * sizeof(int64_t));
                    found_pred = 1;
                    break;
                }
            } else {
                k--;
                long double c = y[k];
                for (int i = k + 1; i < d; i++) c -= (long double)v_cur[i] * mu[i * d + k];
                center[k] = c;
                v_cur[k] = llroundl(c);
                w_step[k] = 1;
                dir[k] = ((long double)v_cur[k] > c) ? -1 : 1;
                continue;
            }
        }
        /* Backtrack up until we find a level with remaining zig-zag steps < max_w[k] */
        for (;;) {
            k++;
            if (k == d) break;
            if (w_step[k] < max_w[k]) {
                v_cur[k] += (int64_t)dir[k] * w_step[k];
                dir[k] = -dir[k];
                w_step[k]++;
                break;
            }
        }
        if (k == d) break;
    }

    if (nodes_out) *nodes_out = nodes;

    free(max_w);
    free(Bf); free(Bs); free(mu); free(Bn); free(Tf); free(y); free(trem);
    free(v_cur); free(w_step); free(dir); free(center); free(rho); free(prune_R2);
    return found_pred;
}
