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
/* 64-bit / 128-bit modular helpers, Miller-Rabin, Tonelli-Shanks, Brent-Rho */
/* ========================================================================= */

static inline uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)m);
}

static uint64_t powmod64(uint64_t base, uint64_t exp, uint64_t m) {
    uint64_t res = 1 % m;
    uint64_t b = base % m;
    while (exp > 0) {
        if (exp & 1ULL) res = mulmod64(res, b, m);
        b = mulmod64(b, b, m);
        exp >>= 1ULL;
    }
    return res;
}

static uint64_t gcd64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t invmod_prime_u64(uint64_t a, uint64_t p) {
    a %= p;
    if (a == 0ULL) return 0ULL;
    return powmod64(a, p - 2ULL, p);
}

static int mr64(uint64_t n) {
    if (n < 2ULL) return 0;
    static const uint64_t small_p[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; ++i) {
        if (n == small_p[i]) return 1;
        if (n % small_p[i] == 0ULL) return 0;
    }
    uint64_t d = n - 1ULL;
    int s = __builtin_ctzll(d);
    d >>= s;
    for (int i = 0; i < 12; ++i) {
        uint64_t a = small_p[i];
        if (a >= n) break;
        uint64_t x = powmod64(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        int witness = 1;
        for (int r = 1; r < s; ++r) {
            x = mulmod64(x, x, n);
            if (x == n - 1ULL) {
                witness = 0;
                break;
            }
        }
        if (witness) return 0;
    }
    return 1;
}

static uint64_t brent64(uint64_t n, int max_steps) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    static const uint64_t c_vals[3] = {1ULL, 3ULL, 5ULL};
    for (int ci = 0; ci < 3; ++ci) {
        uint64_t c = c_vals[ci];
        uint64_t y = c + 1ULL;
        uint64_t r = 1ULL;
        uint64_t q = 1ULL;
        uint64_t g = 1ULL;
        uint64_t x = y;
        uint64_t ys = y;
        int steps = 0;
        while (g == 1ULL && steps < max_steps) {
            x = y;
            for (uint64_t k = 0; k < r; ++k) {
                y = (mulmod64(y, y, n) + c) % n;
            }
            uint64_t k = 0;
            while (k < r && g == 1ULL && steps < max_steps) {
                ys = y;
                uint64_t lim = r - k;
                if (lim > 32ULL) lim = 32ULL;
                if (lim > (uint64_t)(max_steps - steps)) lim = (uint64_t)(max_steps - steps);
                for (uint64_t j = 0; j < lim; ++j) {
                    y = (mulmod64(y, y, n) + c) % n;
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mulmod64(q, diff, n);
                }
                steps += (int)lim;
                g = gcd64(q, n);
                k += lim;
            }
            r <<= 1ULL;
        }
        if (g == n) {
            for (int guard = 0; guard < max_steps + 64; ++guard) {
                ys = (mulmod64(ys, ys, n) + c) % n;
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = gcd64(diff, n);
                if (g > 1ULL) break;
            }
        }
        if (1ULL < g && g < n) return g;
    }
    return 0ULL;
}

static int legendre_mpz_p(const mpz_t a, uint32_t p) {
    uint64_t r = (uint64_t)mpz_fdiv_ui(a, p);
    if (r == 0ULL) return 0;
    uint64_t res = powmod64(r, (p - 1U) >> 1U, p);
    return (res == 1ULL) ? 1 : -1;
}

static uint32_t tonelli_shanks_mpz_p(const mpz_t nk, uint32_t p) {
    uint64_t n = (uint64_t)mpz_fdiv_ui(nk, p);
    if (n == 0ULL) return 0U;
    if ((p & 3U) == 3U) {
        return (uint32_t)powmod64(n, (p + 1U) >> 2U, p);
    }
    uint64_t q = p - 1U;
    int s = __builtin_ctzll(q);
    q >>= s;
    uint64_t z = 2ULL;
    while (powmod64(z, (p - 1U) >> 1U, p) != p - 1ULL) {
        ++z;
    }
    int m = s;
    uint64_t c = powmod64(z, q, p);
    uint64_t t = powmod64(n, q, p);
    uint64_t r = powmod64(n, (q + 1U) >> 1U, p);
    while (t != 1ULL) {
        uint64_t tt = t;
        int i = 0;
        while (tt != 1ULL && i < m) {
            tt = mulmod64(tt, tt, p);
            ++i;
        }
        if (i == m) return 0U;
        uint64_t b = c;
        for (int j = 0; j < m - i - 1; ++j) b = mulmod64(b, b, p);
        m = i;
        c = mulmod64(b, b, p);
        t = mulmod64(t, c, p);
        r = mulmod64(r, b, p);
    }
    return (uint32_t)r;
}

/* ========================================================================= */
/* Sieve primes & Knuth-Schroeppel multiplier                                */
/* ========================================================================= */

static int sieve_primes_upto(int limit, uint32_t **out_primes) {
    if (limit < 2) {
        *out_primes = NULL;
        return 0;
    }
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(limit + 1), sizeof(uint8_t));
    if (!is_comp) return -1;
    for (int p = 2; (long long)p * p <= limit; ++p) {
        if (!is_comp[p]) {
            for (int q = p * p; q <= limit; q += p) is_comp[q] = 1;
        }
    }
    int cnt = 0;
    for (int i = 2; i <= limit; ++i) {
        if (!is_comp[i]) ++cnt;
    }
    uint32_t *pr = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
    if (!pr) {
        free(is_comp);
        return -1;
    }
    int idx = 0;
    for (int i = 2; i <= limit; ++i) {
        if (!is_comp[i]) pr[idx++] = (uint32_t)i;
    }
    free(is_comp);
    *out_primes = pr;
    return cnt;
}

static int choose_ks_multiplier(const mpz_t m, int max_k, int prime_bound, mpz_t early_fac) {
    uint32_t *pr = NULL;
    int n_pr = sieve_primes_upto((max_k > prime_bound) ? max_k : prime_bound, &pr);
    if (n_pr <= 0) {
        free(pr);
        return 1;
    }
    mpz_t km;
    mpz_init(km);
    double ln2 = log(2.0);
    int best_k = 1;
    double best_score = -1e18;

    for (int k = 1; k <= max_k; k += 2) {
        int sqfree = 1;
        for (int i = 0; i < n_pr; ++i) {
            uint32_t p = pr[i];
            if (p < 3U) continue;
            if ((uint64_t)p * p > (uint64_t)k) break;
            if (k % (int)(p * p) == 0) {
                sqfree = 0;
                break;
            }
        }
        if (!sqfree) continue;
        if (k > 1) {
            unsigned long g = mpz_gcd_ui(early_fac, m, (unsigned long)k);
            if (g > 1UL && mpz_cmp_ui(m, g) > 0) {
                mpz_set_ui(early_fac, g);
                mpz_clear(km);
                free(pr);
                return -k; /* early split signal */
            }
        }
        mpz_mul_ui(km, m, (unsigned long)k);
        double sc = -0.50 * log((double)k);
        unsigned long mod8 = mpz_fdiv_ui(km, 8UL);
        if (mod8 == 1UL) sc += 2.0 * ln2;
        else if (mod8 == 5UL) sc += ln2;
        else sc += 0.5 * ln2;

        for (int i = 0; i < n_pr; ++i) {
            uint32_t p = pr[i];
            if (p < 3U) continue;
            if ((int)p > prime_bound) break;
            unsigned long r = mpz_fdiv_ui(km, p);
            if (r == 0UL) sc += log((double)p) / (double)p;
            else if (legendre_mpz_p(km, p) == 1) sc += 2.0 * log((double)p) / (double)(p - 1U);
        }
        if (sc > best_score) {
            best_score = sc;
            best_k = k;
        }
    }
    mpz_clear(km);
    free(pr);
    return best_k;
}

/* ========================================================================= */
/* Relations, X-dedup hash table, and Rooted LCA Spanning Forest (1LP+2LP)   */
/* ========================================================================= */

typedef struct {
    mpz_t x_mod;
    mpz_t y_extra;
    uint8_t sign;
    int32_t n_odd;
    int32_t *odd_fb;
    uint64_t u;
    uint64_t v;
} RelItem;

typedef struct {
    uint64_t *keys;
    uint8_t *used;
    size_t cap;
    size_t count;
} HashSet64;

static int hashset64_init(HashSet64 *hs, size_t cap_pow2) {
    hs->cap = cap_pow2;
    hs->count = 0;
    hs->keys = (uint64_t *)calloc(cap_pow2, sizeof(uint64_t));
    hs->used = (uint8_t *)calloc(cap_pow2, sizeof(uint8_t));
    if (!hs->keys || !hs->used) {
        free(hs->keys);
        free(hs->used);
        return -1;
    }
    return 0;
}

static void hashset64_free(HashSet64 *hs) {
    free(hs->keys);
    free(hs->used);
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static int hashset64_insert(HashSet64 *hs, uint64_t key) {
    if ((hs->count + 1) * 4 >= hs->cap * 3) {
        size_t new_cap = hs->cap * 2;
        uint64_t *nk = (uint64_t *)calloc(new_cap, sizeof(uint64_t));
        uint8_t *nu = (uint8_t *)calloc(new_cap, sizeof(uint8_t));
        if (!nk || !nu) {
            free(nk);
            free(nu);
            return -1;
        }
        size_t mask = new_cap - 1;
        for (size_t i = 0; i < hs->cap; ++i) {
            if (hs->used[i]) {
                size_t p = (size_t)mix64(hs->keys[i]) & mask;
                while (nu[p]) p = (p + 1) & mask;
                nk[p] = hs->keys[i];
                nu[p] = 1;
            }
        }
        free(hs->keys);
        free(hs->used);
        hs->keys = nk;
        hs->used = nu;
        hs->cap = new_cap;
    }
    size_t mask = hs->cap - 1;
    size_t p = (size_t)mix64(key) & mask;
    while (hs->used[p]) {
        if (hs->keys[p] == key) return 0; /* already exists */
        p = (p + 1) & mask;
    }
    hs->used[p] = 1;
    hs->keys[p] = key;
    hs->count++;
    return 1;
}

typedef struct {
    uint64_t *keys;
    int32_t *vals;
    uint8_t *used;
    size_t cap;
    size_t count;
} Map64To32;

static int map64_init(Map64To32 *mp, size_t cap_pow2) {
    mp->cap = cap_pow2;
    mp->count = 0;
    mp->keys = (uint64_t *)calloc(cap_pow2, sizeof(uint64_t));
    mp->vals = (int32_t *)calloc(cap_pow2, sizeof(int32_t));
    mp->used = (uint8_t *)calloc(cap_pow2, sizeof(uint8_t));
    if (!mp->keys || !mp->vals || !mp->used) {
        free(mp->keys);
        free(mp->vals);
        free(mp->used);
        return -1;
    }
    return 0;
}

static void map64_free(Map64To32 *mp) {
    free(mp->keys);
    free(mp->vals);
    free(mp->used);
}

static int32_t map64_get_or_insert(Map64To32 *mp, uint64_t key, int32_t new_val, int *inserted) {
    if ((mp->count + 1) * 4 >= mp->cap * 3) {
        size_t new_cap = mp->cap * 2;
        uint64_t *nk = (uint64_t *)calloc(new_cap, sizeof(uint64_t));
        int32_t *nv = (int32_t *)calloc(new_cap, sizeof(int32_t));
        uint8_t *nu = (uint8_t *)calloc(new_cap, sizeof(uint8_t));
        if (!nk || !nv || !nu) {
            free(nk);
            free(nv);
            free(nu);
            *inserted = -1;
            return -1;
        }
        size_t mask = new_cap - 1;
        for (size_t i = 0; i < mp->cap; ++i) {
            if (mp->used[i]) {
                size_t p = (size_t)mix64(mp->keys[i]) & mask;
                while (nu[p]) p = (p + 1) & mask;
                nk[p] = mp->keys[i];
                nv[p] = mp->vals[i];
                nu[p] = 1;
            }
        }
        free(mp->keys);
        free(mp->vals);
        free(mp->used);
        mp->keys = nk;
        mp->vals = nv;
        mp->used = nu;
        mp->cap = new_cap;
    }
    size_t mask = mp->cap - 1;
    size_t p = (size_t)mix64(key) & mask;
    while (mp->used[p]) {
        if (mp->keys[p] == key) {
            *inserted = 0;
            return mp->vals[p];
        }
        p = (p + 1) & mask;
    }
    mp->used[p] = 1;
    mp->keys[p] = key;
    mp->vals[p] = new_val;
    mp->count++;
    *inserted = 1;
    return new_val;
}

typedef struct {
    mpz_t m;
    const uint32_t *fb;
    int fb_size;

    Map64To32 vertex_map;
    uint64_t *node_val;
    int32_t *dsu_parent;
    int32_t *comp_size;
    int32_t *tree_root;
    int32_t *tree_parent;
    int32_t *tree_eid;
    int32_t n_nodes;
    int32_t cap_nodes;

    RelItem *edges;
    int32_t n_edges;
    int32_t cap_edges;

    int32_t *fb_mark;
    int32_t *fb_cnt;
    int32_t *active_fb;
    int32_t mark_gen;

    int32_t *pos_stamp;
    int32_t *pos_idx;
    int32_t stamp_gen;
    int32_t *anc_u;
    int32_t *edges_u;
    int32_t *anc_v;
    int32_t *edges_v;
    int32_t path_cap;

    int64_t n_1lp_cycles;
    int64_t n_2lp_cycles;
} LPGraph;

static int lpgraph_init(LPGraph *g, const mpz_t m, const uint32_t *fb, int fb_size) {
    memset(g, 0, sizeof(*g));
    mpz_init_set(g->m, m);
    g->fb = fb;
    g->fb_size = fb_size;
    if (map64_init(&g->vertex_map, 4096) != 0) return -1;
    g->cap_nodes = 4096;
    g->node_val = (uint64_t *)malloc((size_t)g->cap_nodes * sizeof(uint64_t));
    g->dsu_parent = (int32_t *)malloc((size_t)g->cap_nodes * sizeof(int32_t));
    g->comp_size = (int32_t *)malloc((size_t)g->cap_nodes * sizeof(int32_t));
    g->tree_root = (int32_t *)malloc((size_t)g->cap_nodes * sizeof(int32_t));
    g->tree_parent = (int32_t *)malloc((size_t)g->cap_nodes * sizeof(int32_t));
    g->tree_eid = (int32_t *)malloc((size_t)g->cap_nodes * sizeof(int32_t));
    g->pos_stamp = (int32_t *)calloc((size_t)g->cap_nodes, sizeof(int32_t));
    g->pos_idx = (int32_t *)malloc((size_t)g->cap_nodes * sizeof(int32_t));

    g->cap_edges = 4096;
    g->edges = (RelItem *)malloc((size_t)g->cap_edges * sizeof(RelItem));
    g->fb_mark = (int32_t *)calloc((size_t)fb_size, sizeof(int32_t));
    g->fb_cnt = (int32_t *)calloc((size_t)fb_size, sizeof(int32_t));
    g->active_fb = (int32_t *)malloc((size_t)fb_size * sizeof(int32_t));

    g->path_cap = 2048;
    g->anc_u = (int32_t *)malloc((size_t)g->path_cap * sizeof(int32_t));
    g->edges_u = (int32_t *)malloc((size_t)g->path_cap * sizeof(int32_t));
    g->anc_v = (int32_t *)malloc((size_t)g->path_cap * sizeof(int32_t));
    g->edges_v = (int32_t *)malloc((size_t)g->path_cap * sizeof(int32_t));

    if (!g->node_val || !g->dsu_parent || !g->comp_size || !g->tree_root ||
        !g->tree_parent || !g->tree_eid || !g->pos_stamp || !g->pos_idx ||
        !g->edges || !g->fb_mark || !g->fb_cnt || !g->active_fb ||
        !g->anc_u || !g->edges_u || !g->anc_v || !g->edges_v) {
        return -1;
    }

    int ins = 0;
    map64_get_or_insert(&g->vertex_map, 1ULL, 0, &ins);
    g->node_val[0] = 1ULL;
    g->dsu_parent[0] = 0;
    g->comp_size[0] = 1;
    g->tree_root[0] = 0;
    g->tree_parent[0] = -1;
    g->tree_eid[0] = -1;
    g->n_nodes = 1;
    return 0;
}

static void lpgraph_free(LPGraph *g) {
    mpz_clear(g->m);
    map64_free(&g->vertex_map);
    free(g->node_val);
    free(g->dsu_parent);
    free(g->comp_size);
    free(g->tree_root);
    free(g->tree_parent);
    free(g->tree_eid);
    free(g->pos_stamp);
    free(g->pos_idx);
    for (int32_t i = 0; i < g->n_edges; ++i) {
        mpz_clear(g->edges[i].x_mod);
        mpz_clear(g->edges[i].y_extra);
        free(g->edges[i].odd_fb);
    }
    free(g->edges);
    free(g->fb_mark);
    free(g->fb_cnt);
    free(g->active_fb);
    free(g->anc_u);
    free(g->edges_u);
    free(g->anc_v);
    free(g->edges_v);
}

static int32_t lpgraph_get_node(LPGraph *g, uint64_t val) {
    int ins = 0;
    int32_t id = map64_get_or_insert(&g->vertex_map, val, g->n_nodes, &ins);
    if (ins < 0) return -1;
    if (ins == 1) {
        if (g->n_nodes >= g->cap_nodes) {
            int32_t nc = g->cap_nodes * 2;
            uint64_t *nv = (uint64_t *)realloc(g->node_val, (size_t)nc * sizeof(uint64_t));
            int32_t *dp = (int32_t *)realloc(g->dsu_parent, (size_t)nc * sizeof(int32_t));
            int32_t *cs = (int32_t *)realloc(g->comp_size, (size_t)nc * sizeof(int32_t));
            int32_t *tr = (int32_t *)realloc(g->tree_root, (size_t)nc * sizeof(int32_t));
            int32_t *tp = (int32_t *)realloc(g->tree_parent, (size_t)nc * sizeof(int32_t));
            int32_t *te = (int32_t *)realloc(g->tree_eid, (size_t)nc * sizeof(int32_t));
            int32_t *ps = (int32_t *)realloc(g->pos_stamp, (size_t)nc * sizeof(int32_t));
            int32_t *pi = (int32_t *)realloc(g->pos_idx, (size_t)nc * sizeof(int32_t));
            if (!nv || !dp || !cs || !tr || !tp || !te || !ps || !pi) return -1;
            memset(ps + g->cap_nodes, 0, (size_t)(nc - g->cap_nodes) * sizeof(int32_t));
            g->node_val = nv; g->dsu_parent = dp; g->comp_size = cs;
            g->tree_root = tr; g->tree_parent = tp; g->tree_eid = te;
            g->pos_stamp = ps; g->pos_idx = pi;
            g->cap_nodes = nc;
        }
        g->node_val[id] = val;
        g->dsu_parent[id] = id;
        g->comp_size[id] = 1;
        g->tree_root[id] = id;
        g->tree_parent[id] = -1;
        g->tree_eid[id] = -1;
        g->n_nodes++;
    }
    return id;
}

static int32_t lpgraph_dsu_find(LPGraph *g, int32_t x) {
    int32_t p = x;
    while (p != g->dsu_parent[p]) {
        g->dsu_parent[p] = g->dsu_parent[g->dsu_parent[p]];
        p = g->dsu_parent[p];
    }
    while (x != p) {
        int32_t nxt = g->dsu_parent[x];
        g->dsu_parent[x] = p;
        x = nxt;
    }
    return p;
}

static void lpgraph_reroot_attach(LPGraph *g, int32_t reroot_node, int32_t attach_into, int32_t eid) {
    int32_t cur = reroot_node;
    int32_t prev_child = attach_into;
    int32_t prev_eid = eid;
    while (cur >= 0) {
        int32_t old_par = g->tree_parent[cur];
        int32_t old_eid = g->tree_eid[cur];
        g->tree_parent[cur] = prev_child;
        g->tree_eid[cur] = prev_eid;
        prev_child = cur;
        prev_eid = old_eid;
        cur = old_par;
    }
}

/* Takes ownership of `in_rel` on return. Returns 1 if full relation written to `out_full`, 0 if stored as edge, -1 on OOM. */
static int lpgraph_add_partial(LPGraph *g, RelItem *in_rel, RelItem *out_full) {
    uint64_t u = in_rel->u;
    uint64_t v = in_rel->v;
    if (u > v) {
        uint64_t tmp = u;
        u = v;
        v = tmp;
    }
    int is_2lp = (u > 1ULL && v > 1ULL);

    if (u == v) {
        mpz_init_set(out_full->x_mod, in_rel->x_mod);
        mpz_init(out_full->y_extra);
        /* y_extra * u mod m */
        mpz_t u_z;
        mpz_init(u_z);
        mpz_import(u_z, 1, 1, sizeof(uint64_t), 0, 0, &u);
        mpz_mul(out_full->y_extra, in_rel->y_extra, u_z);
        mpz_mod(out_full->y_extra, out_full->y_extra, g->m);
        mpz_clear(u_z);

        out_full->sign = in_rel->sign;
        out_full->n_odd = in_rel->n_odd;
        out_full->odd_fb = in_rel->odd_fb;
        out_full->u = 1ULL;
        out_full->v = 1ULL;

        mpz_clear(in_rel->x_mod);
        mpz_clear(in_rel->y_extra);
        if (is_2lp) g->n_2lp_cycles++;
        else g->n_1lp_cycles++;
        return 1;
    }

    int32_t uid = lpgraph_get_node(g, u);
    int32_t vid = lpgraph_get_node(g, v);
    if (uid < 0 || vid < 0) return -1;

    int32_t ru = lpgraph_dsu_find(g, uid);
    int32_t rv = lpgraph_dsu_find(g, vid);

    if (ru != rv) {
        if (g->n_edges >= g->cap_edges) {
            int32_t nc = g->cap_edges * 2;
            RelItem *ne = (RelItem *)realloc(g->edges, (size_t)nc * sizeof(RelItem));
            if (!ne) return -1;
            g->edges = ne;
            g->cap_edges = nc;
        }
        int32_t eid = g->n_edges++;
        g->edges[eid] = *in_rel; /* transfer ownership */
        in_rel->odd_fb = NULL;

        if (g->tree_root[ru] == 0) {
            lpgraph_reroot_attach(g, vid, uid, eid);
            g->dsu_parent[rv] = ru;
            g->comp_size[ru] += g->comp_size[rv];
        } else if (g->tree_root[rv] == 0) {
            lpgraph_reroot_attach(g, uid, vid, eid);
            g->dsu_parent[ru] = rv;
            g->comp_size[rv] += g->comp_size[ru];
        } else if (g->comp_size[ru] >= g->comp_size[rv]) {
            lpgraph_reroot_attach(g, vid, uid, eid);
            g->dsu_parent[rv] = ru;
            g->comp_size[ru] += g->comp_size[rv];
        } else {
            lpgraph_reroot_attach(g, uid, vid, eid);
            g->dsu_parent[ru] = rv;
            g->comp_size[rv] += g->comp_size[ru];
        }
        return 0;
    }

    /* Cycle closed: walk uid -> root and vid -> LCA */
    g->stamp_gen++;
    int32_t st = g->stamp_gen;
    int32_t len_u = 0;
    int32_t cur = uid;
    g->anc_u[0] = uid;
    g->pos_stamp[uid] = st;
    g->pos_idx[uid] = 0;
    len_u = 1;
    int32_t n_eu = 0;
    while (g->tree_parent[cur] >= 0) {
        if (len_u >= g->path_cap) {
            int32_t nc = g->path_cap * 2;
            g->anc_u = (int32_t *)realloc(g->anc_u, (size_t)nc * sizeof(int32_t));
            g->edges_u = (int32_t *)realloc(g->edges_u, (size_t)nc * sizeof(int32_t));
            g->anc_v = (int32_t *)realloc(g->anc_v, (size_t)nc * sizeof(int32_t));
            g->edges_v = (int32_t *)realloc(g->edges_v, (size_t)nc * sizeof(int32_t));
            g->path_cap = nc;
        }
        g->edges_u[n_eu++] = g->tree_eid[cur];
        cur = g->tree_parent[cur];
        g->pos_stamp[cur] = st;
        g->pos_idx[cur] = len_u;
        g->anc_u[len_u++] = cur;
    }

    int32_t len_v = 0;
    int32_t n_ev = 0;
    cur = vid;
    while (g->pos_stamp[cur] != st) {
        if (len_v >= g->path_cap) {
            int32_t nc = g->path_cap * 2;
            g->anc_u = (int32_t *)realloc(g->anc_u, (size_t)nc * sizeof(int32_t));
            g->edges_u = (int32_t *)realloc(g->edges_u, (size_t)nc * sizeof(int32_t));
            g->anc_v = (int32_t *)realloc(g->anc_v, (size_t)nc * sizeof(int32_t));
            g->edges_v = (int32_t *)realloc(g->edges_v, (size_t)nc * sizeof(int32_t));
            g->path_cap = nc;
        }
        g->anc_v[len_v++] = cur;
        g->edges_v[n_ev++] = g->tree_eid[cur];
        cur = g->tree_parent[cur];
    }
    int32_t lca_idx = g->pos_idx[cur]; /* 0..len_u-1 */

    /* Combine cycle edges + in_rel */
    mpz_t x_comb, y_comb, tmp_z;
    mpz_init_set(x_comb, in_rel->x_mod);
    mpz_init_set(y_comb, in_rel->y_extra);
    mpz_init(tmp_z);

    uint8_t sgn = in_rel->sign;
    int any_2lp = is_2lp;

    g->mark_gen++;
    int32_t mgen = g->mark_gen;
    int32_t n_act = 0;

    #define ACCUM_REL(rp) do {                                  \
        const RelItem *_r = (rp);                               \
        sgn ^= _r->sign;                                        \
        for (int32_t _k = 0; _k < _r->n_odd; ++_k) {            \
            int32_t _fi = _r->odd_fb[_k];                       \
            if (g->fb_mark[_fi] != mgen) {                      \
                g->fb_mark[_fi] = mgen;                         \
                g->fb_cnt[_fi] = 1;                             \
                g->active_fb[n_act++] = _fi;                    \
            } else {                                            \
                g->fb_cnt[_fi]++;                               \
            }                                                   \
        }                                                       \
    } while (0)

    ACCUM_REL(in_rel);

    for (int32_t i = 0; i < lca_idx; ++i) {
        const RelItem *er = &g->edges[g->edges_u[i]];
        if (er->u > 1ULL) any_2lp = 1;
        mpz_mul(x_comb, x_comb, er->x_mod);
        mpz_mod(x_comb, x_comb, g->m);
        if (mpz_cmp_ui(er->y_extra, 1UL) != 0) {
            mpz_mul(y_comb, y_comb, er->y_extra);
            mpz_mod(y_comb, y_comb, g->m);
        }
        ACCUM_REL(er);
    }
    for (int32_t i = 0; i < n_ev; ++i) {
        const RelItem *er = &g->edges[g->edges_v[i]];
        if (er->u > 1ULL) any_2lp = 1;
        mpz_mul(x_comb, x_comb, er->x_mod);
        mpz_mod(x_comb, x_comb, g->m);
        if (mpz_cmp_ui(er->y_extra, 1UL) != 0) {
            mpz_mul(y_comb, y_comb, er->y_extra);
            mpz_mod(y_comb, y_comb, g->m);
        }
        ACCUM_REL(er);
    }
    #undef ACCUM_REL

    /* Multiply every vertex w > 1 on the simple cycle */
    for (int32_t i = 0; i <= lca_idx; ++i) {
        uint64_t w = g->node_val[g->anc_u[i]];
        if (w > 1ULL) {
            mpz_import(tmp_z, 1, 1, sizeof(uint64_t), 0, 0, &w);
            mpz_mul(y_comb, y_comb, tmp_z);
            mpz_mod(y_comb, y_comb, g->m);
        }
    }
    for (int32_t i = 0; i < len_v; ++i) {
        uint64_t w = g->node_val[g->anc_v[i]];
        if (w > 1ULL) {
            mpz_import(tmp_z, 1, 1, sizeof(uint64_t), 0, 0, &w);
            mpz_mul(y_comb, y_comb, tmp_z);
            mpz_mod(y_comb, y_comb, g->m);
        }
    }

    /* Fold squared FB counts into y_comb and collect odd FB indices */
    int32_t odd_cnt = 0;
    for (int32_t i = 0; i < n_act; ++i) {
        int32_t fi = g->active_fb[i];
        int32_t c = g->fb_cnt[fi];
        int32_t halves = c >> 1;
        while (halves-- > 0) {
            mpz_mul_ui(y_comb, y_comb, (unsigned long)g->fb[fi]);
            if (mpz_cmp(y_comb, g->m) >= 0) mpz_mod(y_comb, y_comb, g->m);
        }
        if (c & 1) ++odd_cnt;
    }

    int32_t *odd_arr = odd_cnt ? (int32_t *)malloc((size_t)odd_cnt * sizeof(int32_t)) : NULL;
    if (odd_cnt && !odd_arr) {
        mpz_clear(x_comb);
        mpz_clear(y_comb);
        mpz_clear(tmp_z);
        return -1;
    }
    int32_t wi = 0;
    for (int32_t i = 0; i < n_act; ++i) {
        int32_t fi = g->active_fb[i];
        if (g->fb_cnt[fi] & 1) odd_arr[wi++] = fi;
    }

    mpz_init_set(out_full->x_mod, x_comb);
    mpz_init_set(out_full->y_extra, y_comb);
    out_full->sign = sgn;
    out_full->n_odd = odd_cnt;
    out_full->odd_fb = odd_arr;
    out_full->u = 1ULL;
    out_full->v = 1ULL;

    mpz_clear(x_comb);
    mpz_clear(y_comb);
    mpz_clear(tmp_z);
    mpz_clear(in_rel->x_mod);
    mpz_clear(in_rel->y_extra);
    free(in_rel->odd_fb);
    in_rel->odd_fb = NULL;

    if (any_2lp) g->n_2lp_cycles++;
    else g->n_1lp_cycles++;
    return 1;
}

/* ========================================================================= */
/* Distinct sorted s-prime combination generator around ideal_q              */
/* ========================================================================= */

typedef struct {
    int *elig_idx;      /* indices into fb[] */
    uint32_t *elig_p;
    int n_elig;
    int s;
    int win_lo;
    int win_len;
    int tail_lo;
    double a_target_d;
    uint64_t cursor;
    HashSet64 seen_hashes;
} PolyGenState;

static int polygen_init(
    PolyGenState *pg,
    const uint32_t *fb,
    int fb_size,
    int k,
    double a_target_d,
    int min_a_prime,
    int s_override
) {
    pg->elig_idx = (int *)malloc((size_t)fb_size * sizeof(int));
    pg->elig_p = (uint32_t *)malloc((size_t)fb_size * sizeof(uint32_t));
    if (!pg->elig_idx || !pg->elig_p) return -1;

    int ne = 0;
    for (int i = 1; i < fb_size; ++i) {
        uint32_t p = fb[i];
        if ((int)p >= min_a_prime && (k % (int)p) != 0) {
            pg->elig_idx[ne] = i;
            pg->elig_p[ne] = p;
            ++ne;
        }
    }
    if (ne < 4) {
        ne = 0;
        for (int i = 1; i < fb_size; ++i) {
            uint32_t p = fb[i];
            if (p >= 5U && (k % (int)p) != 0) {
                pg->elig_idx[ne] = i;
                pg->elig_p[ne] = p;
                ++ne;
            }
        }
    }
    pg->n_elig = ne;
    pg->a_target_d = a_target_d;
    pg->cursor = 0ULL;
    if (hashset64_init(&pg->seen_hashes, 8192) != 0) return -1;

    if (ne < 3) {
        pg->s = 1;
        pg->win_lo = 0;
        pg->win_len = ne;
        pg->tail_lo = 0;
        return 0;
    }

    int best_s = (s_override >= 2) ? s_override : 3;
    if (s_override <= 0) {
        double best_dist = 1e18;
        double min_e = (double)pg->elig_p[0];
        double max_e = (double)pg->elig_p[ne - 1];
        for (int sc = 3; sc <= 10 && sc < ne; ++sc) {
            double iq = pow(a_target_d, 1.0 / (double)sc);
            if (iq >= min_e * 1.1 && iq <= max_e * 0.95) {
                double dist = fabs(log(iq / 900.0));
                if (dist < best_dist) {
                    best_dist = dist;
                    best_s = sc;
                }
            }
        }
        if (best_dist > 1e17) {
            best_s = 3;
            while (best_s < 10 && best_s + 1 < ne && pow(a_target_d, 1.0 / (double)best_s) > max_e) {
                ++best_s;
            }
        }
    }
    if (best_s > ne - 1) best_s = ne - 1;
    if (best_s < 2) best_s = 2;
    pg->s = best_s;

    double iq = pow(a_target_d, 1.0 / (double)best_s);
    int center = 0;
    double best_d = 1e18;
    for (int i = 0; i < ne; ++i) {
        double d = fabs((double)pg->elig_p[i] - iq);
        if (d < best_d) {
            best_d = d;
            center = i;
        }
    }
    int half_w = (ne > 180) ? 75 : (ne / 3);
    if (half_w < best_s + 8) half_w = best_s + 8;
    int w_lo = center - half_w;
    int w_hi = center + half_w;
    if (w_lo < 0) {
        w_hi -= w_lo;
        w_lo = 0;
    }
    if (w_hi >= ne - 1) {
        int excess = w_hi - (ne - 2);
        w_hi = ne - 2;
        w_lo = (w_lo >= excess) ? (w_lo - excess) : 0;
    }
    pg->win_lo = w_lo;
    pg->win_len = w_hi - w_lo + 1;
    pg->tail_lo = (center > 0) ? center : 1;
    (void)0;
    return 0;
}

static void polygen_free(PolyGenState *pg) {
    free(pg->elig_idx);
    free(pg->elig_p);
    hashset64_free(&pg->seen_hashes);
}

static uint64_t comb_hash(int s, const int *sorted_fb_idx) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < s; ++i) {
        h ^= mix64((uint64_t)sorted_fb_idx[i] + 0x517cc1b727220a95ULL * (uint64_t)(i + 1));
    }
    return h;
}

static int polygen_next(PolyGenState *pg, int *out_fb_idx) {
    int s = pg->s;
    if (s == 1) {
        if ((int)pg->cursor >= pg->n_elig) return 0;
        out_fb_idx[0] = pg->elig_idx[pg->cursor++];
        return 1;
    }
    int wlen = pg->win_len;
    int ne = pg->n_elig;
    int k_pre = s - 1;
    if (wlen < k_pre) return 0;

    int chosen_e[16];
    int chosen_fb[16];
    for (int tries = 0; tries < 20000; ++tries) {
        uint64_t seq = pg->cursor++;
        /* Deterministic pseudo-random well-spread sample inside window using SplitMix64 */
        uint64_t seed = mix64(seq + 1ULL);
        double prod_prev = 1.0;
        int cnt = 0;
        int guard = 0;
        while (cnt < k_pre && guard++ < 64) {
            seed = mix64(seed);
            int cand_pos = pg->win_lo + (int)(seed % (uint64_t)wlen);
            int dup = 0;
            for (int i = 0; i < cnt; ++i) {
                if (chosen_e[i] == cand_pos) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) {
                chosen_e[cnt++] = cand_pos;
                prod_prev *= (double)pg->elig_p[cand_pos];
            }
        }
        if (cnt < k_pre) continue;

        double rem_t = pg->a_target_d / prod_prev;
        int lo = 0, hi = ne - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if ((double)pg->elig_p[mid] < rem_t) lo = mid + 1;
            else hi = mid;
        }
        int last_e = -1;
        for (int delta = 0; delta < ne; ++delta) {
            for (int sg = 0; sg < 2; ++sg) {
                int cp = lo + ((sg == 0) ? delta : -delta);
                if (cp < 0 || cp >= ne) continue;
                int dup = 0;
                for (int i = 0; i < k_pre; ++i) {
                    if (chosen_e[i] == cp) {
                        dup = 1;
                        break;
                    }
                }
                if (!dup) {
                    last_e = cp;
                    break;
                }
            }
            if (last_e >= 0) break;
        }
        if (last_e < 0) continue;
        chosen_e[k_pre] = last_e;

        for (int i = 0; i < s; ++i) chosen_fb[i] = pg->elig_idx[chosen_e[i]];
        /* Insertion sort small array s <= 12 */
        for (int i = 1; i < s; ++i) {
            int key = chosen_fb[i];
            int j = i - 1;
            while (j >= 0 && chosen_fb[j] > key) {
                chosen_fb[j + 1] = chosen_fb[j];
                --j;
            }
            chosen_fb[j + 1] = key;
        }
        uint64_t h = comb_hash(s, chosen_fb);
        if (hashset64_insert(&pg->seen_hashes, h) == 1) {
            for (int i = 0; i < s; ++i) out_fb_idx[i] = chosen_fb[i];
            return 1;
        }
    }
    return 0;
}

/* ========================================================================= */
/* Compact GF(2) Solver: SGE + Sparsest-Column-First Top-Down OpenMP Gauss    */
/* ========================================================================= */

typedef struct {
    int idx;
    int cnt;
} ColStat;

static int cmp_colstat_desc(const void *a, const void *b) {
    /* Sort sparsest columns FIRST (ascending count -> placed in highest bit positions) */
    const ColStat *ca = (const ColStat *)a;
    const ColStat *cb = (const ColStat *)b;
    if (ca->cnt != cb->cnt) return (ca->cnt < cb->cnt) ? 1 : -1;
    return (ca->idx > cb->idx) ? 1 : -1;
}

static int solve_gf2_sparse_lanczos_and_factor(
    const mpz_t m,
    const uint32_t *fb,
    int fb_size,
    const RelItem *rels,
    int n_rels,
    int n_threads,
    mpz_t factor_out,
    double deadline
) {
    int n_rows = fb_size + 1;
    int32_t *col_ptr = (int32_t *)malloc((size_t)(n_rels + 1) * sizeof(int32_t));
    if (!col_ptr) return -1;
    size_t nnz = 0;
    for (int r = 0; r < n_rels; ++r) {
        col_ptr[r] = (int32_t)nnz;
        nnz += (size_t)rels[r].n_odd + (rels[r].sign ? 1ULL : 0ULL);
    }
    col_ptr[n_rels] = (int32_t)nnz;

    int32_t *col_rows = (int32_t *)malloc((nnz > 0 ? nnz : 1ULL) * sizeof(int32_t));
    uint64_t *deps_out = (uint64_t *)calloc((size_t)n_rels, sizeof(uint64_t));
    if (!col_rows || !deps_out) {
        free(col_ptr); free(col_rows); free(deps_out);
        return -1;
    }

    size_t pos = 0;
    for (int r = 0; r < n_rels; ++r) {
        if (rels[r].sign) col_rows[pos++] = 0;
        for (int32_t k = 0; k < rels[r].n_odd; ++k) {
            col_rows[pos++] = 1 + rels[r].odd_fb[k];
        }
    }

    GF2Stats gst;
    int nv = gf2_lanczos_solve(n_rows, n_rels, col_ptr, col_rows, n_threads, deps_out, &gst);
    free(col_ptr);
    free(col_rows);
    if (nv <= 0) {
        free(deps_out);
        return (nv < 0) ? -1 : 0;
    }

    int solved = 0;
    int *exp_sum = (int *)calloc((size_t)fb_size, sizeof(int));
    if (!exp_sum) {
        free(deps_out);
        return -1;
    }
    mpz_t x_prod, y_prod, p_pow, g_val, diff;
    mpz_init(x_prod); mpz_init(y_prod); mpz_init(p_pow); mpz_init(g_val); mpz_init(diff);

    int deps_limit = (nv < 48) ? nv : 48;
    for (int vi = 0; vi < deps_limit; ++vi) {
        if (omp_get_wtime() >= deadline) break;
        uint64_t vmask = 1ULL << vi;
        mpz_set_ui(x_prod, 1UL);
        mpz_set_ui(y_prod, 1UL);
        memset(exp_sum, 0, (size_t)fb_size * sizeof(int));
        int weight = 0;

        for (int r = 0; r < n_rels; ++r) {
            if ((deps_out[r] & vmask) == 0ULL) continue;
            ++weight;
            const RelItem *ri = &rels[r];
            mpz_mul(x_prod, x_prod, ri->x_mod);
            mpz_mod(x_prod, x_prod, m);
            if (mpz_cmp_ui(ri->y_extra, 1UL) != 0) {
                mpz_mul(y_prod, y_prod, ri->y_extra);
                mpz_mod(y_prod, y_prod, m);
            }
            for (int32_t k = 0; k < ri->n_odd; ++k) {
                exp_sum[ri->odd_fb[k]]++;
            }
        }
        if (weight < 1) continue;
        for (int fi = 0; fi < fb_size; ++fi) {
            int half_e = exp_sum[fi] >> 1;
            if (half_e > 0) {
                mpz_ui_pow_ui(p_pow, (unsigned long)fb[fi], (unsigned long)half_e);
                mpz_mul(y_prod, y_prod, p_pow);
                mpz_mod(y_prod, y_prod, m);
            }
        }

        mpz_sub(diff, x_prod, y_prod);
        mpz_gcd(g_val, diff, m);
        if (mpz_cmp_ui(g_val, 1UL) > 0 && mpz_cmp(g_val, m) < 0) {
            mpz_set(factor_out, g_val);
            solved = 1;
            break;
        }
        mpz_add(diff, x_prod, y_prod);
        mpz_gcd(g_val, diff, m);
        if (mpz_cmp_ui(g_val, 1UL) > 0 && mpz_cmp(g_val, m) < 0) {
            mpz_set(factor_out, g_val);
            solved = 1;
            break;
        }
    }

    mpz_clear(x_prod); mpz_clear(y_prod); mpz_clear(p_pow); mpz_clear(g_val); mpz_clear(diff);
    free(exp_sum);
    free(deps_out);
    return solved;
}

static int solve_gf2_and_factor(
    const mpz_t m,
    const uint32_t *fb,
    int fb_size,
    const RelItem *rels,
    int n_rels,
    int n_threads,
    mpz_t factor_out,
    double deadline
) {
    if (n_rels < 2) return 0;
    if (n_rels >= 2500) {
        return solve_gf2_sparse_lanczos_and_factor(m, fb, fb_size, rels, n_rels, n_threads, factor_out, deadline);
    }
    int n_cols = fb_size + 1; /* bit 0 = sign (-1), bit 1+fi = fb[fi] */

    int *row_active = (int *)malloc((size_t)n_rels * sizeof(int));
    int *col_deg = (int *)calloc((size_t)n_cols, sizeof(int));
    int *col_dead = (int *)calloc((size_t)n_cols, sizeof(int));
    if (!row_active || !col_deg || !col_dead) {
        free(row_active); free(col_deg); free(col_dead);
        return -1;
    }
    for (int r = 0; r < n_rels; ++r) row_active[r] = 1;

    /* Iterative sparse Singleton Pruning (SGE) */
    int n_act = n_rels;
    for (;;) {
        memset(col_deg, 0, (size_t)n_cols * sizeof(int));
        for (int r = 0; r < n_rels; ++r) {
            if (!row_active[r]) continue;
            if (rels[r].sign) col_deg[0]++;
            for (int32_t k = 0; k < rels[r].n_odd; ++k) {
                col_deg[1 + rels[r].odd_fb[k]]++;
            }
        }
        int found_single = 0;
        for (int c = 0; c < n_cols; ++c) {
            if (col_deg[c] == 1) {
                col_dead[c] = 1;
                found_single = 1;
            } else {
                col_dead[c] = 0;
            }
        }
        if (!found_single) break;
        int pruned = 0;
        for (int r = 0; r < n_rels; ++r) {
            if (!row_active[r]) continue;
            int hit = (rels[r].sign && col_dead[0]);
            if (!hit) {
                for (int32_t k = 0; k < rels[r].n_odd; ++k) {
                    if (col_dead[1 + rels[r].odd_fb[k]]) {
                        hit = 1;
                        break;
                    }
                }
            }
            if (hit) {
                row_active[r] = 0;
                --n_act;
                pruned = 1;
            }
        }
        if (!pruned || n_act == 0) break;
    }

    if (n_act == 0) {
        free(row_active); free(col_deg); free(col_dead);
        return 0;
    }

    int *act_rows = (int *)malloc((size_t)n_act * sizeof(int));
    int wi = 0;
    for (int r = 0; r < n_rels; ++r) {
        if (row_active[r]) act_rows[wi++] = r;
    }
    free(row_active);

    /* Compress & sort columns: highest degree at LOWEST bit pos (0..), sparsest at HIGHEST bit pos! */
    memset(col_deg, 0, (size_t)n_cols * sizeof(int));
    for (int ai = 0; ai < n_act; ++ai) {
        int r = act_rows[ai];
        if (rels[r].sign) col_deg[0]++;
        for (int32_t k = 0; k < rels[r].n_odd; ++k) {
            col_deg[1 + rels[r].odd_fb[k]]++;
        }
    }
    ColStat *cstats = (ColStat *)malloc((size_t)n_cols * sizeof(ColStat));
    int n_nz_cols = 0;
    for (int c = 0; c < n_cols; ++c) {
        if (col_deg[c] > 0) {
            cstats[n_nz_cols].idx = c;
            cstats[n_nz_cols].cnt = col_deg[c];
            ++n_nz_cols;
        }
    }
    /* Sort descending by count: densest -> bit 0.. ; sparsest -> bit (n_nz_cols-1) down to 0 */
    qsort(cstats, (size_t)n_nz_cols, sizeof(ColStat), cmp_colstat_desc);

    int *col_to_bit = (int *)malloc((size_t)n_cols * sizeof(int));
    for (int c = 0; c < n_cols; ++c) col_to_bit[c] = -1;
    for (int b = 0; b < n_nz_cols; ++b) col_to_bit[cstats[b].idx] = b;
    free(cstats);
    free(col_deg);
    free(col_dead);

    /* Sort surviving rows sparsest-first so pivots stay sparse */
    for (int ai = 1; ai < n_act; ++ai) {
        int r_key = act_rows[ai];
        int w_key = rels[r_key].n_odd + (rels[r_key].sign ? 1 : 0);
        int j = ai - 1;
        while (j >= 0 && (rels[act_rows[j]].n_odd + (rels[act_rows[j]].sign ? 1 : 0)) > w_key) {
            act_rows[j + 1] = act_rows[j];
            --j;
        }
        act_rows[j + 1] = r_key;
    }

    size_t m_words = (n_nz_cols > 0) ? (size_t)((n_nz_cols + 63) / 64) : 1;
    size_t c_words = (size_t)((n_act + 63) / 64);

    uint64_t *M = (uint64_t *)calloc((size_t)n_act * m_words, sizeof(uint64_t));
    uint64_t *C = (uint64_t *)calloc((size_t)n_act * c_words, sizeof(uint64_t));
    int *targets = (int *)malloc((size_t)n_act * sizeof(int));
    if (!M || !C || !targets) {
        free(act_rows); free(col_to_bit); free(M); free(C); free(targets);
        return -1;
    }

    for (int ai = 0; ai < n_act; ++ai) {
        int r = act_rows[ai];
        uint64_t *mrow = &M[(size_t)ai * m_words];
        if (rels[r].sign) {
            int b = col_to_bit[0];
            mrow[b >> 6] |= (1ULL << (b & 63));
        }
        for (int32_t k = 0; k < rels[r].n_odd; ++k) {
            int b = col_to_bit[1 + rels[r].odd_fb[k]];
            mrow[b >> 6] |= (1ULL << (b & 63));
        }
        C[(size_t)ai * c_words + (size_t)(ai >> 6)] |= (1ULL << (ai & 63));
    }
    free(col_to_bit);

    /* Top-down pivot Gaussian elimination from bit (n_nz_cols - 1) -> 0 (sparsest cols first!) */
    int n_piv = 0;
    int la_thr = (n_threads > 8) ? 8 : n_threads;
    if (la_thr < 1) la_thr = 1;

    if (n_act < 1500 || la_thr == 1) {
        for (int bit = n_nz_cols - 1; bit >= 0 && n_piv < n_act; --bit) {
            size_t w = (size_t)(bit >> 6);
            uint64_t mask = 1ULL << (bit & 63);
            int piv = -1;
            for (int ai = n_piv; ai < n_act; ++ai) {
                if (M[(size_t)ai * m_words + w] & mask) {
                    piv = ai;
                    break;
                }
            }
            if (piv < 0) continue;

            if (piv != n_piv) {
                uint64_t *m1 = &M[(size_t)n_piv * m_words];
                uint64_t *m2 = &M[(size_t)piv * m_words];
                for (size_t j = 0; j <= w; ++j) {
                    uint64_t t = m1[j]; m1[j] = m2[j]; m2[j] = t;
                }
                uint64_t *c1 = &C[(size_t)n_piv * c_words];
                uint64_t *c2 = &C[(size_t)piv * c_words];
                for (size_t j = 0; j < c_words; ++j) {
                    uint64_t t = c1[j]; c1[j] = c2[j]; c2[j] = t;
                }
            }

            uint64_t *mpiv = &M[(size_t)n_piv * m_words];
            uint64_t *cpiv = &C[(size_t)n_piv * c_words];
            size_t active_m_words = w + 1;
            for (int ai = n_piv + 1; ai < n_act; ++ai) {
                if (M[(size_t)ai * m_words + w] & mask) {
                    uint64_t *mrow = &M[(size_t)ai * m_words];
                    uint64_t *crow = &C[(size_t)ai * c_words];
                    for (size_t j = 0; j < active_m_words; ++j) mrow[j] ^= mpiv[j];
                    for (size_t j = 0; j < c_words; ++j) crow[j] ^= cpiv[j];
                }
            }
            ++n_piv;
        }
    } else {
        #pragma omp parallel num_threads(la_thr)
        {
            int my_n_targ = 0;
            size_t my_active_w = 0;
            int my_piv_row = 0;
            int my_stop = 0;

            for (int bit = n_nz_cols - 1; bit >= 0; --bit) {
                size_t w = (size_t)(bit >> 6);
                uint64_t mask = 1ULL << (bit & 63);
                #pragma omp single copyprivate(my_n_targ, my_active_w, my_piv_row, my_stop)
                {
                    my_n_targ = 0;
                    my_active_w = 0;
                    my_piv_row = 0;
                    my_stop = 0;
                    if (n_piv >= n_act) {
                        my_stop = 1;
                    } else {
                        int piv = -1;
                        for (int ai = n_piv; ai < n_act; ++ai) {
                            if (M[(size_t)ai * m_words + w] & mask) {
                                piv = ai;
                                break;
                            }
                        }
                        if (piv >= 0) {
                            if (piv != n_piv) {
                                uint64_t *m1 = &M[(size_t)n_piv * m_words];
                                uint64_t *m2 = &M[(size_t)piv * m_words];
                                for (size_t j = 0; j <= w; ++j) {
                                    uint64_t t = m1[j]; m1[j] = m2[j]; m2[j] = t;
                                }
                                uint64_t *c1 = &C[(size_t)n_piv * c_words];
                                uint64_t *c2 = &C[(size_t)piv * c_words];
                                for (size_t j = 0; j < c_words; ++j) {
                                    uint64_t t = c1[j]; c1[j] = c2[j]; c2[j] = t;
                                }
                            }
                            int n_targ = 0;
                            for (int ai = n_piv + 1; ai < n_act; ++ai) {
                                if (M[(size_t)ai * m_words + w] & mask) targets[n_targ++] = ai;
                            }
                            if (n_targ < 64) {
                                const uint64_t *mpiv = &M[(size_t)n_piv * m_words];
                                const uint64_t *cpiv = &C[(size_t)n_piv * c_words];
                                size_t aw = w + 1;
                                for (int ti = 0; ti < n_targ; ++ti) {
                                    int ai = targets[ti];
                                    uint64_t *mrow = &M[(size_t)ai * m_words];
                                    uint64_t *crow = &C[(size_t)ai * c_words];
                                    for (size_t j = 0; j < aw; ++j) mrow[j] ^= mpiv[j];
                                    for (size_t j = 0; j < c_words; ++j) crow[j] ^= cpiv[j];
                                }
                            } else {
                                my_piv_row = n_piv;
                                my_active_w = w + 1;
                                my_n_targ = n_targ;
                            }
                            ++n_piv;
                        }
                    }
                }
                if (my_stop) break;
                if (my_n_targ > 0) {
                    const uint64_t *mpiv = &M[(size_t)my_piv_row * m_words];
                    const uint64_t *cpiv = &C[(size_t)my_piv_row * c_words];
                    size_t aw = my_active_w;
                    int nt = my_n_targ;
                    #pragma omp for schedule(static)
                    for (int ti = 0; ti < nt; ++ti) {
                        int ai = targets[ti];
                        uint64_t *mrow = &M[(size_t)ai * m_words];
                        uint64_t *crow = &C[(size_t)ai * c_words];
                        for (size_t j = 0; j < aw; ++j) mrow[j] ^= mpiv[j];
                        for (size_t j = 0; j < c_words; ++j) crow[j] ^= cpiv[j];
                    }
                }
            }
        }
    }

    int solved = 0;
    int *exp_sum = (int *)calloc((size_t)fb_size, sizeof(int));
    mpz_t x_prod, y_prod, p_pow, g_val, diff;
    mpz_init(x_prod); mpz_init(y_prod); mpz_init(p_pow); mpz_init(g_val); mpz_init(diff);

    int deps_tried = 0;
    for (int ai = n_piv; ai < n_act && deps_tried < 40; ++ai) {
        if (omp_get_wtime() >= deadline) break;
        ++deps_tried;
        mpz_set_ui(x_prod, 1UL);
        mpz_set_ui(y_prod, 1UL);
        memset(exp_sum, 0, (size_t)fb_size * sizeof(int));

        const uint64_t *crow = &C[(size_t)ai * c_words];
        for (size_t cw = 0; cw < c_words; ++cw) {
            uint64_t word = crow[cw];
            while (word) {
                int bit = __builtin_ctzll(word);
                word &= word - 1ULL;
                int act_i = (int)(cw * 64 + (size_t)bit);
                if (act_i >= n_act) continue;
                int r_idx = act_rows[act_i];
                const RelItem *ri = &rels[r_idx];
                mpz_mul(x_prod, x_prod, ri->x_mod);
                mpz_mod(x_prod, x_prod, m);
                if (mpz_cmp_ui(ri->y_extra, 1UL) != 0) {
                    mpz_mul(y_prod, y_prod, ri->y_extra);
                    mpz_mod(y_prod, y_prod, m);
                }
                for (int32_t k = 0; k < ri->n_odd; ++k) {
                    exp_sum[ri->odd_fb[k]]++;
                }
            }
        }
        for (int fi = 0; fi < fb_size; ++fi) {
            int half_e = exp_sum[fi] >> 1;
            if (half_e > 0) {
                mpz_ui_pow_ui(p_pow, (unsigned long)fb[fi], (unsigned long)half_e);
                mpz_mul(y_prod, y_prod, p_pow);
                mpz_mod(y_prod, y_prod, m);
            }
        }

        mpz_sub(diff, x_prod, y_prod);
        mpz_gcd(g_val, diff, m);
        if (mpz_cmp_ui(g_val, 1UL) > 0 && mpz_cmp(g_val, m) < 0) {
            mpz_set(factor_out, g_val);
            solved = 1;
            break;
        }
        mpz_add(diff, x_prod, y_prod);
        mpz_gcd(g_val, diff, m);
        if (mpz_cmp_ui(g_val, 1UL) > 0 && mpz_cmp(g_val, m) < 0) {
            mpz_set(factor_out, g_val);
            solved = 1;
            break;
        }
    }

    mpz_clear(x_prod); mpz_clear(y_prod); mpz_clear(p_pow); mpz_clear(g_val); mpz_clear(diff);
    free(exp_sum);
    free(act_rows);
    free(M);
    free(C);
    free(targets);
    return solved;
}

/* ========================================================================= */
/* Public Entry Point: siqs_turbo_factor_c                                   */
/* ========================================================================= */

static void select_siqs_params(int nk_bits, int *fb_target_out, int *m_out, int *s_out, int *skip_out, double *lp1_m_out, double *lp2_m_out) {
    double fb_d;
    int m_val = 65536;
    int s_val = 0;
    int skip = 31;
    double lp1m = 40.0;
    double lp2m = 450.0;

    if (nk_bits <= 64) {
        fb_d = 90.0; m_val = 8192;
    } else if (nk_bits <= 96) {
        fb_d = 90.0 + (180.0 - 90.0) * (nk_bits - 64) / 32.0;
        m_val = 16384;
    } else if (nk_bits <= 120) {
        fb_d = 180.0 + (340.0 - 180.0) * (nk_bits - 96) / 24.0;
        m_val = 32768;
    } else if (nk_bits <= 144) {
        fb_d = 340.0 + (850.0 - 340.0) * (nk_bits - 120) / 24.0;
        m_val = 65536;
    } else if (nk_bits <= 160) {
        fb_d = 850.0 + (1650.0 - 850.0) * (nk_bits - 144) / 16.0;
        m_val = 131072;
        skip = 37; lp1m = 50.0; lp2m = 500.0;
    } else if (nk_bits <= 176) {
        fb_d = 1650.0 + (3200.0 - 1650.0) * (nk_bits - 160) / 16.0;
        m_val = 131072;
        skip = 41; lp1m = 60.0; lp2m = 600.0;
    } else if (nk_bits <= 192) {
        fb_d = 3200.0 + (6200.0 - 3200.0) * (nk_bits - 176) / 16.0;
        m_val = 196608;
        skip = 43; lp1m = 60.0; lp2m = 450.0;
    } else if (nk_bits <= 208) {
        fb_d = 5800.0 + (10500.0 - 5800.0) * (nk_bits - 192) / 16.0;
        m_val = 262144;
        skip = 43; lp1m = 65.0; lp2m = 550.0;
    } else if (nk_bits <= 224) {
        fb_d = 10500.0 + (17500.0 - 10500.0) * (nk_bits - 208) / 16.0;
        m_val = 262144;
        skip = 47; lp1m = 75.0; lp2m = 700.0;
    } else if (nk_bits <= 240) {
        fb_d = 17500.0 + (26000.0 - 17500.0) * (nk_bits - 224) / 16.0;
        m_val = 327680;
        skip = 47; lp1m = 85.0; lp2m = 850.0;
    } else if (nk_bits <= 256) {
        fb_d = 26000.0 + (36000.0 - 26000.0) * (nk_bits - 240) / 16.0;
        m_val = 393216;
        skip = 53; lp1m = 95.0; lp2m = 1000.0;
    } else {
        fb_d = 36000.0 + (double)(nk_bits - 256) * 1000.0;
        if (fb_d > 56000.0) fb_d = 56000.0;
        m_val = 393216;
        skip = 53; lp1m = 105.0; lp2m = 1100.0;
    }
    int fb_i = (int)llround(fb_d);
    if (fb_i < 48) fb_i = 48;
    if (fb_i > 68000) fb_i = 68000;
    *fb_target_out = fb_i;
    *m_out = m_val;
    *s_out = s_val;
    *skip_out = skip;
    *lp1_m_out = lp1m;
    *lp2_m_out = lp2m;
}

int siqs_turbo_factor_c(
    const char *n_hex,
    int n_threads,
    double timeout_s,
    int fb_override,
    int m_override,
    char *factor_hex_out,
    size_t out_cap,
    double *stats_out
) {
    if (!n_hex || !factor_hex_out || out_cap < 4) return -1;
    double t0 = omp_get_wtime();
    double deadline = t0 + ((timeout_s > 0.05) ? timeout_s : 60.0);

    int max_thr = omp_get_max_threads();
    int thr = (n_threads > 0) ? n_threads : max_thr;
    if (thr < 1) thr = 1;
    if (thr > max_thr) thr = max_thr;

    if (stats_out) memset(stats_out, 0, 11 * sizeof(double));
    if (stats_out) stats_out[10] = (double)thr;

    mpz_t m, nk, factor_out;
    mpz_init(m);
    mpz_init(nk);
    mpz_init(factor_out);
    if (mpz_set_str(m, n_hex, 16) != 0 || mpz_cmp_ui(m, 4UL) < 0) {
        mpz_clear(m); mpz_clear(nk); mpz_clear(factor_out);
        return -2;
    }
    if (mpz_even_p(m)) {
        snprintf(factor_hex_out, out_cap, "2");
        mpz_clear(m); mpz_clear(nk); mpz_clear(factor_out);
        return 1;
    }

    int k = choose_ks_multiplier(m, 127, 150, factor_out);
    void (*gmp_free_fn)(void *, size_t);
    mp_get_memory_functions(NULL, NULL, &gmp_free_fn);
    if (k < 0) {
        char *hs = mpz_get_str(NULL, 16, factor_out);
        snprintf(factor_hex_out, out_cap, "%s", hs);
        gmp_free_fn(hs, strlen(hs) + 1);
        if (stats_out) stats_out[0] = (double)(-k);
        mpz_clear(m); mpz_clear(nk); mpz_clear(factor_out);
        return 1;
    }
    mpz_mul_ui(nk, m, (unsigned long)k);
    int nk_bits = (int)mpz_sizeinbase(nk, 2);

    int fb_target = 0, M = 0, s_ovr = 0, skip_cut = 31;
    double lp1_mult = 40.0, lp2_mult = 450.0;
    select_siqs_params(nk_bits, &fb_target, &M, &s_ovr, &skip_cut, &lp1_mult, &lp2_mult);
    if (fb_override > 0) fb_target = fb_override;
    if (m_override > 0) M = m_override;
    if (n_threads <= 0) {
        int auto_thr = fb_target / 70;
        if (auto_thr < 2) auto_thr = 2;
        if (auto_thr < thr) thr = auto_thr;
        if (stats_out) stats_out[10] = (double)thr;
    }

    /* Ensure 2*M fits BLOCK_SIZE=16384 and num_segments=8 alignment */
    const int BLOCK_SIZE = 16384;
    const int NUM_SEG = 8;
    int align = (nk_bits >= 112) ? BLOCK_SIZE : 4096;
    M = ((M + align - 1) / align) * align;
    if (M > 393216) M = 393216;
    int sieve_len = 2 * M;
    int seg_len = sieve_len / NUM_SEG;

    /* Build factor base + Tonelli-Shanks roots */
    uint32_t *fb = (uint32_t *)malloc((size_t)(fb_target + 8) * sizeof(uint32_t));
    uint32_t *fb_roots = (uint32_t *)malloc((size_t)(fb_target + 8) * sizeof(uint32_t));
    if (!fb || !fb_roots) {
        free(fb); free(fb_roots);
        mpz_clear(m); mpz_clear(nk); mpz_clear(factor_out);
        return -3;
    }
    fb[0] = 2U;
    fb_roots[0] = 1U;
    int fb_size = 1;
    int prime_lim = (int)fmax(500.0, (double)fb_target * fmax(10.0, 2.8 * log((double)fb_target + 10.0)));
    uint32_t *cand_pr = NULL;
    int n_cand_pr = sieve_primes_upto(prime_lim, &cand_pr);
    for (int pi = 1; pi < n_cand_pr && fb_size < fb_target; ++pi) {
        uint32_t p = cand_pr[pi];
        if (mpz_divisible_ui_p(m, p)) {
            if (mpz_cmp_ui(m, p) > 0) {
                snprintf(factor_hex_out, out_cap, "%x", p);
                free(cand_pr); free(fb); free(fb_roots);
                mpz_clear(m); mpz_clear(nk); mpz_clear(factor_out);
                return 1;
            }
            continue;
        }
        if ((k % (int)p) == 0) {
            fb[fb_size] = p;
            fb_roots[fb_size] = 0U;
            ++fb_size;
        } else if (legendre_mpz_p(nk, p) == 1) {
            fb[fb_size] = p;
            fb_roots[fb_size] = tonelli_shanks_mpz_p(nk, p);
            ++fb_size;
        }
    }
    free(cand_pr);
    while (fb_size < fb_target) {
        /* Rare extension if estimate fell slightly short */
        prime_lim *= 2;
        int prev_last = (int)fb[fb_size - 1];
        n_cand_pr = sieve_primes_upto(prime_lim, &cand_pr);
        for (int pi = 1; pi < n_cand_pr && fb_size < fb_target; ++pi) {
            uint32_t p = cand_pr[pi];
            if ((int)p <= prev_last) continue;
            if (mpz_divisible_ui_p(m, p) && mpz_cmp_ui(m, p) > 0) {
                snprintf(factor_hex_out, out_cap, "%x", p);
                free(cand_pr); free(fb); free(fb_roots);
                mpz_clear(m); mpz_clear(nk); mpz_clear(factor_out);
                return 1;
            }
            if ((k % (int)p) == 0) {
                fb[fb_size] = p; fb_roots[fb_size] = 0U; ++fb_size;
            } else if (legendre_mpz_p(nk, p) == 1) {
                fb[fb_size] = p; fb_roots[fb_size] = tonelli_shanks_mpz_p(nk, p); ++fb_size;
            }
        }
        free(cand_pr);
    }

    uint32_t B_bound = fb[fb_size - 1];
    uint64_t b_sq = (uint64_t)B_bound * (uint64_t)B_bound;
    uint64_t lp1_bound = (uint64_t)((double)B_bound * lp1_mult);
    if (lp1_bound >= b_sq) lp1_bound = b_sq - 1ULL;
    if (lp1_bound < (uint64_t)B_bound) lp1_bound = (uint64_t)B_bound;
    uint64_t lp2_bound = (uint64_t)((double)b_sq * lp2_mult);
    if (lp1_bound <= (1ULL << 31) && lp2_bound > lp1_bound * lp1_bound) lp2_bound = lp1_bound * lp1_bound;

    /* Separate small skipped FB primes (< skip_cut) vs sieved odd FB primes */
    int *small_fi = (int *)malloc((size_t)fb_size * sizeof(int));
    int n_small = 0;
    int *sieve_fi = (int *)malloc((size_t)fb_size * sizeof(int));
    uint32_t *sieve_p = (uint32_t *)malloc((size_t)fb_size * sizeof(uint32_t));
    uint32_t *sieve_r = (uint32_t *)malloc((size_t)fb_size * sizeof(uint32_t));
    uint8_t *sieve_logp = (uint8_t *)malloc((size_t)fb_size * sizeof(uint8_t));
    uint64_t *sieve_recip = (uint64_t *)malloc((size_t)fb_size * sizeof(uint64_t));
    int n_sieve_all = 0;

    const int LOG_SCALE = 1;
    double small_skip_bits = 1.0;
    for (int i = 1; i < fb_size; ++i) {
        uint32_t p = fb[i];
        if ((int)p < skip_cut) {
            small_fi[n_small++] = i;
            double mult = ((k % (int)p) == 0) ? 1.0 : 2.0;
            small_skip_bits += mult * log2((double)p) / (double)(p - 1U);
        } else {
            sieve_fi[n_sieve_all] = i;
            sieve_p[n_sieve_all] = p;
            sieve_r[n_sieve_all] = fb_roots[i];
            long lp_i = llround(log2((double)p));
            if (lp_i < 1L) lp_i = 1L;
            sieve_logp[n_sieve_all] = (uint8_t)lp_i;
            sieve_recip[n_sieve_all] = (1ULL << 43) / (uint64_t)p;
            ++n_sieve_all;
        }
    }
    if (n_sieve_all == 0) {
        n_small = 0;
        small_skip_bits = 1.0;
        for (int i = 1; i < fb_size; ++i) {
            uint32_t p = fb[i];
            sieve_fi[n_sieve_all] = i;
            sieve_p[n_sieve_all] = p;
            sieve_r[n_sieve_all] = fb_roots[i];
            long lp_i = llround(log2((double)p));
            if (lp_i < 1L) lp_i = 1L;
            sieve_logp[n_sieve_all] = (uint8_t)lp_i;
            sieve_recip[n_sieve_all] = (1ULL << 43) / (uint64_t)p;
            ++n_sieve_all;
        }
    }
    double extra_2lp = (nk_bits >= 176) ? fmin(11.5, 4.5 + 0.14 * (double)(nk_bits - 176)) : 0.8;
    double max_fudge_lp2 = small_skip_bits + log2((double)lp2_bound) - 2.0;
    double total_fudge_bits = small_skip_bits + log2((double)lp1_bound) + extra_2lp;
    if (total_fudge_bits > max_fudge_lp2) total_fudge_bits = max_fudge_lp2;

    mpz_t two_nk, a_target_z;
    mpz_init(two_nk);
    mpz_init(a_target_z);
    mpz_mul_ui(two_nk, nk, 2UL);
    mpz_sqrt(a_target_z, two_nk);
    mpz_tdiv_q_ui(a_target_z, a_target_z, (unsigned long)M);
    double a_target_d = mpz_get_d(a_target_z);
    if (a_target_d < 47.0) a_target_d = 47.0;
    mpz_clear(two_nk);
    mpz_clear(a_target_z);

    PolyGenState polygen;
    polygen_init(&polygen, fb, fb_size, k, a_target_d, 47, s_ovr);

    int oversamp = (nk_bits >= 160) ? 24 : 12;
    int target_rels = fb_size + 1 + oversamp;

    RelItem *full_rels = (RelItem *)malloc((size_t)(target_rels + 256) * sizeof(RelItem));
    int n_full_rels = 0;
    int cap_full_rels = target_rels + 256;
    HashSet64 seen_x;
    hashset64_init(&seen_x, 16384);
    LPGraph lpg;
    lpgraph_init(&lpg, m, fb, fb_size);

    int64_t n_polys_total = 0;
    int64_t n_full_direct = 0;
    volatile int stop_sieve = 0;
    int64_t early_gcd_flag = 0;

    double t_setup_end = omp_get_wtime();
    if (stats_out) {
        stats_out[0] = (double)k;
        stats_out[1] = (double)fb_size;
        stats_out[2] = (double)M;
        stats_out[7] = (t_setup_end - t0) * 1000.0;
    }

    int alloc_fail = 0;

    /* Main relation collection loop (handles re-run if all deps yield trivial gcd) */
    int attempt_goal = target_rels;
    int solved = 0;
    double total_linalg_ms = 0.0;

    while (!solved && omp_get_wtime() < deadline && !alloc_fail) {
        stop_sieve = (n_full_rels >= attempt_goal);

        #pragma omp parallel num_threads(thr) if(n_full_rels < attempt_goal)
        {
            /* Thread-local workspaces */
            mpz_t a_val, b_val, two_b, c_val, tmp1, tmp2, val_z, rem_z, X_mod, x_key;
            mpz_init(a_val); mpz_init(b_val); mpz_init(two_b); mpz_init(c_val);
            mpz_init(tmp1); mpz_init(tmp2); mpz_init(val_z); mpz_init(rem_z);
            mpz_init(X_mod); mpz_init(x_key);

            mpz_t B_vec[16];
            for (int i = 0; i < 16; ++i) mpz_init(B_vec[i]);

            uint32_t *act_p = (uint32_t *)malloc((size_t)n_sieve_all * sizeof(uint32_t));
            int32_t *act_fi = (int32_t *)malloc((size_t)n_sieve_all * sizeof(int32_t));
            int32_t *s1 = (int32_t *)malloc((size_t)n_sieve_all * sizeof(int32_t));
            int32_t *s2 = (int32_t *)malloc((size_t)n_sieve_all * sizeof(int32_t));
            int32_t *cur1 = (int32_t *)malloc((size_t)n_sieve_all * sizeof(int32_t));
            int32_t *cur2 = (int32_t *)malloc((size_t)n_sieve_all * sizeof(int32_t));
            uint8_t *act_lp = (uint8_t *)malloc((size_t)n_sieve_all * sizeof(uint8_t));
            uint64_t *act_recip = (uint64_t *)malloc((size_t)n_sieve_all * sizeof(uint64_t));
            int32_t *deltas = (int32_t *)malloc((size_t)15 * (size_t)n_sieve_all * sizeof(int32_t));
            uint8_t *buf = (uint8_t *)malloc((size_t)BLOCK_SIZE * sizeof(uint8_t));
            int32_t *td_odd = (int32_t *)malloc(256 * sizeof(int32_t));
            int32_t td_cap = 256;
            uint16_t seg_thresh[8];

            RelItem *local_rels = (RelItem *)malloc(64 * sizeof(RelItem));
            int n_local = 0;
            int cap_local = 64;
            int64_t local_polys = 0;

            int a_fb_idx[16];
            int s_cnt = polygen.s;

            while (!stop_sieve && omp_get_wtime() < deadline) {
                int got_poly = 0;
                #pragma omp critical(polygen_lock)
                {
                    if (!stop_sieve) got_poly = polygen_next(&polygen, a_fb_idx);
                }
                if (!got_poly) break;

                /* Construct a, B_vec, b0 */
                mpz_set_ui(a_val, 1UL);
                for (int i = 0; i < s_cnt; ++i) mpz_mul_ui(a_val, a_val, (unsigned long)fb[a_fb_idx[i]]);

                mpz_set_ui(b_val, 0UL);
                for (int i = 0; i < s_cnt; ++i) {
                    int fi = a_fb_idx[i];
                    uint32_t q = fb[fi];
                    mpz_divexact_ui(tmp1, a_val, (unsigned long)q);
                    uint64_t aq_mod = (uint64_t)mpz_fdiv_ui(tmp1, q);
                    uint64_t inv_aq = invmod_prime_u64(aq_mod, q);
                    uint64_t gam = ((uint64_t)fb_roots[fi] * inv_aq) % q;
                    if (gam > (q >> 1U)) gam = q - gam;
                    mpz_mul_ui(B_vec[i], tmp1, (unsigned long)gam);
                    mpz_add(b_val, b_val, B_vec[i]);
                }

                /* Filter out a-primes and compute s1, s2, deltas */
                int n_act = 0;
                for (int i = 0; i < n_sieve_all; ++i) {
                    int fi = sieve_fi[i];
                    int is_ap = 0;
                    for (int u = 0; u < s_cnt; ++u) {
                        if (a_fb_idx[u] == fi) {
                            is_ap = 1;
                            break;
                        }
                    }
                    if (is_ap) continue;
                    uint32_t p = sieve_p[i];
                    uint64_t a_mod = (uint64_t)mpz_fdiv_ui(a_val, p);
                    uint64_t a_inv = invmod_prime_u64(a_mod, p);
                    uint64_t b0_mod = (uint64_t)mpz_fdiv_ui(b_val, p);
                    uint64_t m_mod = (uint64_t)(M % (int)p);
                    uint64_t t = sieve_r[i];

                    act_p[n_act] = p;
                    act_fi[n_act] = fi;
                    act_lp[n_act] = sieve_logp[i];
                    act_recip[n_act] = sieve_recip[i];

                    uint64_t r1 = (((t + p - b0_mod) % p) * a_inv + m_mod) % p;
                    uint64_t r2 = (((p - t + p - b0_mod) % p) * a_inv + m_mod) % p;
                    s1[n_act] = (int32_t)r1;
                    s2[n_act] = (r2 != r1) ? (int32_t)r2 : -1;

                    for (int v = 0; v < s_cnt - 1; ++v) {
                        uint64_t two_bv = (2ULL * (uint64_t)mpz_fdiv_ui(B_vec[v], p)) % p;
                        deltas[(size_t)v * (size_t)n_sieve_all + (size_t)n_act] = (int32_t)((two_bv * a_inv) % p);
                    }
                    ++n_act;
                }

                int num_gray = 1 << (s_cnt - 1);
                int gray_prev = 0;

                for (int j = 0; j < num_gray && !stop_sieve && omp_get_wtime() < deadline; ++j) {
                    if (j > 0) {
                        int gray_curr = j ^ (j >> 1);
                        int diff_b = gray_prev ^ gray_curr;
                        int v = __builtin_ctz((unsigned int)diff_b);
                        const int32_t *dv = &deltas[(size_t)v * (size_t)n_sieve_all];
                        mpz_mul_2exp(tmp1, B_vec[v], 1);
                        if ((gray_curr >> v) & 1) {
                            mpz_sub(b_val, b_val, tmp1);
                            for (int i = 0; i < n_act; ++i) {
                                int32_t p = (int32_t)act_p[i];
                                int32_t d = dv[i];
                                int32_t x1 = s1[i] + d;
                                if (x1 >= p) x1 -= p;
                                s1[i] = x1;
                                if (s2[i] >= 0) {
                                    int32_t x2 = s2[i] + d;
                                    if (x2 >= p) x2 -= p;
                                    s2[i] = x2;
                                }
                            }
                        } else {
                            mpz_add(b_val, b_val, tmp1);
                            for (int i = 0; i < n_act; ++i) {
                                int32_t p = (int32_t)act_p[i];
                                int32_t d = dv[i];
                                int32_t x1 = s1[i] - d;
                                if (x1 < 0) x1 += p;
                                s1[i] = x1;
                                if (s2[i] >= 0) {
                                    int32_t x2 = s2[i] - d;
                                    if (x2 < 0) x2 += p;
                                    s2[i] = x2;
                                }
                            }
                        }
                        gray_prev = gray_curr;
                    }

                    mpz_mul(tmp1, b_val, b_val);
                    mpz_sub(tmp1, tmp1, nk);
                    mpz_divexact(c_val, tmp1, a_val);
                    mpz_mul_2exp(two_b, b_val, 1);
                    ++local_polys;

                    /* Per-segment threshold */
                    for (int seg = 0; seg < NUM_SEG; ++seg) {
                        long s0 = (long)seg * seg_len;
                        long s1_end = (seg == NUM_SEG - 1) ? sieve_len : ((long)(seg + 1) * seg_len);
                        long xs[3] = {s0 - M, ((s0 + s1_end - 1L) >> 1) - M, s1_end - 1L - M};
                        double max_log2 = 1.0;
                        for (int xi = 0; xi < 3; ++xi) {
                            mpz_mul_si(tmp1, a_val, xs[xi]);
                            mpz_add(tmp1, tmp1, two_b);
                            mpz_mul_si(tmp1, tmp1, xs[xi]);
                            mpz_add(tmp1, tmp1, c_val);
                            mpz_abs(tmp1, tmp1);
                            if (mpz_cmp_ui(tmp1, 2UL) > 0) {
                                signed long ex = 0;
                                double mn = mpz_get_d_2exp(&ex, tmp1);
                                double l2 = (double)ex + log2(fabs(mn));
                                if (l2 > max_log2) max_log2 = l2;
                            }
                        }
                        long th = llround((max_log2 - total_fudge_bits) * (double)LOG_SCALE);
                        if (th < 0L) th = 0L;
                        if (th > 65535L) th = 65535L;
                        seg_thresh[seg] = (uint16_t)th;
                    }

                    /* Copy initial offsets and run L1-cache-blocked C99 sieve */
                    memcpy(cur1, s1, (size_t)n_act * sizeof(int32_t));
                    memcpy(cur2, s2, (size_t)n_act * sizeof(int32_t));

                    for (int b_start = 0; b_start < sieve_len; b_start += BLOCK_SIZE) {
                        int blen = sieve_len - b_start;
                        if (blen > BLOCK_SIZE) blen = BLOCK_SIZE;

                        /* Find minimum segment threshold across this block for unsigned 0x80 SWAR fast-skip */
                        uint16_t blk_min_th = 65535U;
                        {
                            int off_s = 0;
                            while (off_s < blen) {
                                int sg_s = (b_start + off_s) / seg_len;
                                if (sg_s >= NUM_SEG) sg_s = NUM_SEG - 1;
                                if (seg_thresh[sg_s] < blk_min_th) blk_min_th = seg_thresh[sg_s];
                                int sg_end_s = (sg_s == NUM_SEG - 1) ? sieve_len : (sg_s + 1) * seg_len;
                                int chk_end_s = sg_end_s - b_start;
                                off_s = (chk_end_s > blen) ? blen : chk_end_s;
                            }
                        }
                        int clamped_th = (blk_min_th > 120U) ? 120 : (int)blk_min_th;
                        uint8_t init_val = (uint8_t)(128 - clamped_th);
                        memset(buf, init_val, (size_t)blen);

                        for (int i = 0; i < n_act; ++i) {
                            int32_t p = (int32_t)act_p[i];
                            uint8_t lp = act_lp[i];
                            int32_t pos = cur1[i];
                            if (pos < blen) {
                                do {
                                    buf[pos] += lp;
                                    pos += p;
                                } while (pos < blen);
                            }
                            cur1[i] = pos - blen;

                            int32_t pos2 = cur2[i];
                            if (pos2 >= 0) {
                                if (pos2 < blen) {
                                    do {
                                        buf[pos2] += lp;
                                        pos2 += p;
                                    } while (pos2 < blen);
                                }
                                cur2[i] = pos2 - blen;
                            }
                        }

                        /* Scan survivors in this block with 8-byte SWAR high-bit test and trial-divide */
                        int offset = 0;
                        while (offset < blen) {
                            int abs_p = b_start + offset;
                            int seg = abs_p / seg_len;
                            if (seg >= NUM_SEG) seg = NUM_SEG - 1;
                            int seg_end = (seg == NUM_SEG - 1) ? sieve_len : (seg + 1) * seg_len;
                            int chunk_end = seg_end - b_start;
                            if (chunk_end > blen) chunk_end = blen;
                            int need_val = (int)init_val + (int)seg_thresh[seg];

                            for (int jj = offset; jj < chunk_end; ++jj) {
                                if ((jj & 7) == 0 && jj + 8 <= chunk_end) {
                                    uint64_t w64;
                                    memcpy(&w64, buf + jj, 8);
                                    if ((w64 & 0x8080808080808080ULL) == 0ULL) {
                                        jj += 7;
                                        continue;
                                    }
                                }
                                if ((int)buf[jj] < need_val) continue;
                                int pos_abs = b_start + jj;
                                long x = (long)pos_abs - (long)M;

                                /* X_mod = (a*x + b) % m */
                                mpz_mul_si(tmp1, a_val, x);
                                mpz_add(tmp1, tmp1, b_val);
                                mpz_mod(X_mod, tmp1, m);

                                /* val_z = (a*x + 2*b)*x + c */
                                mpz_add(tmp2, tmp1, b_val);
                                mpz_mul_si(val_z, tmp2, x);
                                mpz_add(val_z, val_z, c_val);
                                if (mpz_sgn(val_z) == 0) continue;

                                mpz_t y_loc;
                                mpz_init_set_ui(y_loc, 1UL);
                                uint8_t sg = (mpz_sgn(val_z) < 0) ? 1U : 0U;
                                mpz_abs(rem_z, val_z);

                                int td_n = 0;
                                #define ADD_PAR(fi_v, ex_v) do {                        \
                                    int _cnt = (ex_v);                                  \
                                    int _halves = _cnt >> 1;                            \
                                    while (_halves-- > 0) {                             \
                                        mpz_mul_ui(y_loc, y_loc, (unsigned long)fb[(fi_v)]); \
                                        if (mpz_cmp(y_loc, m) >= 0) mpz_mod(y_loc, y_loc, m); \
                                    }                                                   \
                                    if (_cnt & 1) {                                     \
                                        if (td_n >= td_cap) {                           \
                                            td_cap *= 2;                                \
                                            td_odd = (int32_t *)realloc(td_odd, (size_t)td_cap * sizeof(int32_t)); \
                                        }                                               \
                                        td_odd[td_n++] = (fi_v);                        \
                                    }                                                   \
                                } while (0)

                                /* Extract 2-adic valuation */
                                mp_bitcnt_t tz = mpz_scan1(rem_z, 0);
                                if (tz > 0) {
                                    mpz_tdiv_q_2exp(rem_z, rem_z, tz);
                                    ADD_PAR(0, (int)tz);
                                }

                                /* Divide a-primes (always +1 parity from 1/a, plus any extra divisibility) */
                                for (int u = 0; u < s_cnt; ++u) {
                                    int fi = a_fb_idx[u];
                                    uint32_t p = fb[fi];
                                    int cnt = 1;
                                    while (mpz_divisible_ui_p(rem_z, p)) {
                                        mpz_divexact_ui(rem_z, rem_z, p);
                                        ++cnt;
                                    }
                                    ADD_PAR(fi, cnt);
                                }

                                /* Divide small skipped primes */
                                for (int si = 0; si < n_small && mpz_cmp_ui(rem_z, 1UL) > 0; ++si) {
                                    int fi = small_fi[si];
                                    uint32_t p = fb[fi];
                                    if (mpz_divisible_ui_p(rem_z, p)) {
                                        int cnt = 0;
                                        do {
                                            mpz_divexact_ui(rem_z, rem_z, p);
                                            ++cnt;
                                        } while (mpz_divisible_ui_p(rem_z, p));
                                        ADD_PAR(fi, cnt);
                                    }
                                }

                                /* Fast Barrett trial division across matched active primes */
                                uint64_t rem64 = 0ULL;
                                int in_u64 = 0;
                                if (mpz_sizeinbase(rem_z, 2) <= 62) {
                                    rem64 = (uint64_t)mpz_get_ui(rem_z);
                                    in_u64 = 1;
                                }

                                for (int i = 0; i < n_act; ++i) {
                                    if (in_u64) {
                                        if (rem64 == 1ULL) break;
                                    } else {
                                        if (mpz_cmp_ui(rem_z, 1UL) == 0) break;
                                    }
                                    uint32_t p = act_p[i];
                                    if (in_u64 && rem64 > (uint64_t)B_bound && rem64 < (uint64_t)p * (uint64_t)p) {
                                        break; /* remaining rem64 is strictly prime > B_bound */
                                    }
                                    uint64_t q = ((uint64_t)pos_abs * act_recip[i]) >> 43;
                                    int32_t r = (int32_t)((uint64_t)pos_abs - q * (uint64_t)p);
                                    if (r >= (int32_t)p) r -= (int32_t)p;
                                    if (r != s1[i] && r != s2[i]) continue;

                                    if (!in_u64) {
                                        if (mpz_divisible_ui_p(rem_z, p)) {
                                            int cnt = 0;
                                            do {
                                                mpz_divexact_ui(rem_z, rem_z, p);
                                                ++cnt;
                                            } while (mpz_divisible_ui_p(rem_z, p));
                                            ADD_PAR(act_fi[i], cnt);
                                            if (mpz_sizeinbase(rem_z, 2) <= 62) {
                                                rem64 = (uint64_t)mpz_get_ui(rem_z);
                                                in_u64 = 1;
                                            }
                                        }
                                    } else if (rem64 % p == 0ULL) {
                                        int cnt = 0;
                                        do {
                                            rem64 /= p;
                                            ++cnt;
                                        } while (rem64 % p == 0ULL);
                                        ADD_PAR(act_fi[i], cnt);
                                    }
                                }

                                if (!in_u64) {
                                    if (mpz_sizeinbase(rem_z, 2) <= 62) {
                                        rem64 = (uint64_t)mpz_get_ui(rem_z);
                                        in_u64 = 1;
                                    } else {
                                        mpz_clear(y_loc);
                                        continue;
                                    }
                                }
                                #undef ADD_PAR

                                if (rem64 > lp2_bound) {
                                    mpz_clear(y_loc);
                                    continue;
                                }

                                uint64_t u_val = 1ULL, v_val = 1ULL;
                                int accept = 0;
                                if (rem64 == 1ULL) {
                                    accept = 1;
                                } else if (rem64 <= lp1_bound) {
                                    if (rem64 < b_sq || mr64(rem64)) {
                                        u_val = 1ULL;
                                        v_val = rem64;
                                        accept = 1;
                                    }
                                } else if (rem64 >= b_sq) {
                                    if (!mr64(rem64)) {
                                        uint64_t sp = brent64(rem64, 240);
                                        if (sp > 1ULL && sp < rem64) {
                                            uint64_t q1 = sp, q2 = rem64 / sp;
                                            if (q1 > q2) { uint64_t t = q1; q1 = q2; q2 = t; }
                                            if (q1 <= lp1_bound && q2 <= lp1_bound &&
                                                (q1 < b_sq || mr64(q1)) && (q2 < b_sq || mr64(q2))) {
                                                u_val = q1;
                                                v_val = q2;
                                                accept = 1;
                                            }
                                        }
                                    }
                                }

                                if (!accept) {
                                    mpz_clear(y_loc);
                                    continue;
                                }

                                /* Buffer locally and flush if buffer full */
                                if (n_local >= cap_local) {
                                    cap_local *= 2;
                                    local_rels = (RelItem *)realloc(local_rels, (size_t)cap_local * sizeof(RelItem));
                                }
                                RelItem *dst = &local_rels[n_local++];
                                mpz_init_set(dst->x_mod, X_mod);
                                mpz_init_set(dst->y_extra, y_loc);
                                dst->sign = sg;
                                dst->n_odd = td_n;
                                dst->odd_fb = td_n ? (int32_t *)malloc((size_t)td_n * sizeof(int32_t)) : NULL;
                                if (td_n && dst->odd_fb) memcpy(dst->odd_fb, td_odd, (size_t)td_n * sizeof(int32_t));
                                dst->u = u_val;
                                dst->v = v_val;
                                mpz_clear(y_loc);
                            }
                            offset = chunk_end;
                        }
                    }

                    /* Flush local relations into shared pool & LP graph */
                    if (n_local > 0) {
                        #pragma omp critical(rel_commit)
                        {
                            for (int ri = 0; ri < n_local; ++ri) {
                                RelItem *item = &local_rels[ri];
                                mpz_sub(tmp2, m, item->x_mod);
                                if (mpz_cmp(item->x_mod, tmp2) <= 0) mpz_set(x_key, item->x_mod);
                                else mpz_set(x_key, tmp2);

                                uint64_t xh = mix64((uint64_t)mpz_get_ui(x_key) ^ ((uint64_t)mpz_sizeinbase(x_key, 2) << 40));
                                if (mpz_size(x_key) > 1) xh ^= mix64((uint64_t)mpz_getlimbn(x_key, 1));
                                if (hashset64_insert(&seen_x, xh) != 1) {
                                    mpz_clear(item->x_mod);
                                    mpz_clear(item->y_extra);
                                    free(item->odd_fb);
                                    continue;
                                }

                                if (item->u == 1ULL && item->v == 1ULL) {
                                    if (n_full_rels >= cap_full_rels) {
                                        cap_full_rels *= 2;
                                        full_rels = (RelItem *)realloc(full_rels, (size_t)cap_full_rels * sizeof(RelItem));
                                    }
                                    full_rels[n_full_rels++] = *item;
                                    n_full_direct++;
                                } else {
                                    RelItem full_emitted;
                                    int r_lp = lpgraph_add_partial(&lpg, item, &full_emitted);
                                    if (r_lp == 1) {
                                        if (n_full_rels >= cap_full_rels) {
                                            cap_full_rels *= 2;
                                            full_rels = (RelItem *)realloc(full_rels, (size_t)cap_full_rels * sizeof(RelItem));
                                        }
                                        full_rels[n_full_rels++] = full_emitted;
                                    } else if (r_lp < 0) {
                                        alloc_fail = 1;
                                    }
                                }
                            }
                            if (n_full_rels >= attempt_goal) stop_sieve = 1;
                        }
                        n_local = 0;
                    }
                }
            }

            /* Final flush of any remaining local relations + poly stats */
            #pragma omp critical(rel_commit)
            {
                n_polys_total += local_polys;
                for (int ri = 0; ri < n_local; ++ri) {
                    mpz_clear(local_rels[ri].x_mod);
                    mpz_clear(local_rels[ri].y_extra);
                    free(local_rels[ri].odd_fb);
                }
            }

            free(local_rels);
            free(act_p); free(act_fi); free(s1); free(s2); free(cur1); free(cur2);
            free(act_lp); free(act_recip); free(deltas); free(buf); free(td_odd);
            for (int i = 0; i < 16; ++i) mpz_clear(B_vec[i]);
            mpz_clear(a_val); mpz_clear(b_val); mpz_clear(two_b); mpz_clear(c_val);
            mpz_clear(tmp1); mpz_clear(tmp2); mpz_clear(val_z); mpz_clear(rem_z);
            mpz_clear(X_mod); mpz_clear(x_key);
        }

        if (n_full_rels < fb_size + 1) break;

        double t_la0 = omp_get_wtime();
        int rc_la = solve_gf2_and_factor(m, fb, fb_size, full_rels, n_full_rels, thr, factor_out, deadline);
        total_linalg_ms += (omp_get_wtime() - t_la0) * 1000.0;
        if (rc_la == 1) {
            solved = 1;
            break;
        }
        if (rc_la < 0) {
            alloc_fail = 1;
            break;
        }
        attempt_goal = n_full_rels + 16;
    }

    double t_end = omp_get_wtime();
    if (stats_out) {
        stats_out[3] = (double)n_polys_total;
        stats_out[4] = (double)n_full_direct;
        stats_out[5] = (double)lpg.n_1lp_cycles;
        stats_out[6] = (double)lpg.n_2lp_cycles;
        stats_out[8] = (t_end - t_setup_end) * 1000.0 - total_linalg_ms;
        stats_out[9] = total_linalg_ms;
    }

    int ret = 0;
    if (solved && mpz_cmp_ui(factor_out, 1UL) > 0 && mpz_cmp(factor_out, m) < 0) {
        char *hs = mpz_get_str(NULL, 16, factor_out);
        snprintf(factor_hex_out, out_cap, "%s", hs);
        gmp_free_fn(hs, strlen(hs) + 1);
        ret = 1;
    } else if (alloc_fail) {
        ret = -4;
    }

    for (int i = 0; i < n_full_rels; ++i) {
        mpz_clear(full_rels[i].x_mod);
        mpz_clear(full_rels[i].y_extra);
        free(full_rels[i].odd_fb);
    }
    free(full_rels);
    lpgraph_free(&lpg);
    hashset64_free(&seen_x);
    polygen_free(&polygen);
    free(small_fi);
    free(sieve_fi); free(sieve_p); free(sieve_r); free(sieve_logp); free(sieve_recip);
    free(fb); free(fb_roots);
    mpz_clear(m); mpz_clear(nk); mpz_clear(factor_out);
    (void)early_gcd_flag;
    return ret;
}
