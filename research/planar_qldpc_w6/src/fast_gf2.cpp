// Ultra-fast bit-packed GF(2) linear algebra and randomized QDistRnd distance upper-bounder.
// Compiled with: g++ -O3 -march=native -shared -fPIC src/fast_gf2.cpp -o src/libfast_gf2.so
//
// Strictly used for:
//   1. Exact GF(2) rank & logical dimension k = n - rank(H_X) - rank(H_Z).
//   2. Fast heuristic UPPER BOUND on code distance (never claims exactness; all survivors are
//      certified by exact SAT/MILP oracles in src/distance.py).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

static constexpr int MAX_WORDS = 16; // Supports up to 1024 physical qubits

struct BitRow {
    uint64_t w[MAX_WORDS];
    inline void zero(int nw) {
        for (int i = 0; i < nw; ++i) w[i] = 0ULL;
    }
    inline void set(int col) { w[col >> 6] |= (1ULL << (col & 63)); }
    inline int get(int col) const { return (int)((w[col >> 6] >> (col & 63)) & 1ULL); }
    inline void xor_with(const BitRow& o, int nw) {
        for (int i = 0; i < nw; ++i) w[i] ^= o.w[i];
    }
    inline int popcount(int nw) const {
        int s = 0;
        for (int i = 0; i < nw; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
};

// Exact GF(2) rank of an m x n binary matrix stored row-major as uint8_t.
int gf2_rank_impl(const uint8_t* mat, int m, int n) {
    int nw = (n + 63) >> 6;
    if (nw > MAX_WORDS) return -1;
    std::vector<BitRow> rows(m);
    for (int i = 0; i < m; ++i) {
        rows[i].zero(nw);
        const uint8_t* src = mat + i * n;
        for (int j = 0; j < n; ++j) {
            if (src[j] & 1) rows[i].set(j);
        }
    }
    int r = 0;
    for (int col = 0; col < n && r < m; ++col) {
        int piv = -1;
        for (int i = r; i < m; ++i) {
            if (rows[i].get(col)) {
                piv = i;
                break;
            }
        }
        if (piv < 0) continue;
        if (piv != r) std::swap(rows[r], rows[piv]);
        for (int i = r + 1; i < m; ++i) {
            if (rows[i].get(col)) rows[i].xor_with(rows[r], nw);
        }
        ++r;
    }
    return r;
}

// Fast randomized QDistRnd upper bound on min weight of v in (L_self + rowspace(H_self)) \ rowspace(H_self).
// H_self is r x n (linearly independent rows of stabilizer), L_self is k x n (basis of logicals).
int qdistrnd_one_impl(
    const uint8_t* H_self,
    int r,
    const uint8_t* L_self,
    int k,
    int n,
    int trials,
    uint64_t seed
) {
    if (k <= 0) return 0;
    int nw = (n + 63) >> 6;
    if (nw > MAX_WORDS) return -1;

    int tot = r + k;
    std::vector<std::vector<int>> supp(tot);
    int best = n;
    for (int i = 0; i < r; ++i) {
        const uint8_t* row = H_self + i * n;
        for (int j = 0; j < n; ++j) if (row[j] & 1) supp[i].push_back(j);
    }
    for (int i = 0; i < k; ++i) {
        const uint8_t* row = L_self + i * n;
        int wt = 0;
        for (int j = 0; j < n; ++j) {
            if (row[j] & 1) {
                supp[r + i].push_back(j);
                ++wt;
            }
        }
        if (wt < best) best = wt;
    }

    std::mt19937_64 rng(seed);
    std::vector<int> perm(n), inv_perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<BitRow> M(tot);
    BitRow tmp;

    for (int t = 0; t < trials; ++t) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int c = 0; c < n; ++c) inv_perm[perm[c]] = c;

        for (int i = 0; i < tot; ++i) {
            M[i].zero(nw);
            for (int orig_c : supp[i]) {
                M[i].set(inv_perm[orig_c]);
            }
        }

        int row = 0;
        for (int col = 0; col < n && row < r; ++col) {
            int piv = -1;
            for (int i = row; i < r; ++i) {
                if (M[i].get(col)) {
                    piv = i;
                    break;
                }
            }
            if (piv < 0) continue;
            if (piv != row) std::swap(M[row], M[piv]);
            // Eliminate in rows below row (including all logical rows r..r+k-1)
            for (int i = row + 1; i < tot; ++i) {
                if (M[i].get(col)) M[i].xor_with(M[row], nw);
            }
            // Also eliminate above row to keep RREF? Not even necessary for logical rows!
            // Wait: forward elimination of M[r..tot-1] against pivots 0..r-1 ALREADY eliminates
            // all pivot columns from the logical rows!
            ++row;
        }

        // Check individual reduced logical rows + pairwise sums
        for (int a = 0; a < k; ++a) {
            int wa = M[r + a].popcount(nw);
            if (wa > 0 && wa < best) best = wa;
        }
        if (k >= 2 && k <= 24) {
            for (int a = 0; a < k; ++a) {
                for (int b = a + 1; b < k; ++b) {
                    int w2 = 0;
                    for (int wi = 0; wi < nw; ++wi) {
                        w2 += __builtin_popcountll(M[r + a].w[wi] ^ M[r + b].w[wi]);
                    }
                    if (w2 > 0 && w2 < best) best = w2;
                }
            }
        }
        if (best <= 2) break;
    }
    return best;
}

} // namespace

extern "C" {

int fast_gf2_rank(const uint8_t* mat, int m, int n) {
    return gf2_rank_impl(mat, m, n);
}

int fast_qdistrnd_ub(
    const uint8_t* H_self,
    int r,
    const uint8_t* L_self,
    int k,
    int n,
    int trials,
    uint64_t seed
) {
    return qdistrnd_one_impl(H_self, r, L_self, k, n, trials, seed);
}

} // extern "C"
