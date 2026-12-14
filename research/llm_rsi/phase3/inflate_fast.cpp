// Exact four-piece dissections of a doubled polyomino.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace {
using U = uint64_t;
struct Placement { U cells; int tile; };
using Parts = std::array<Placement, 4>;
using Board = std::array<U, 32>;

struct Puzzle {
    int n;
    Board adj{};
    std::vector<Placement> by[32];
    std::unordered_map<U, int> catalog;
    Parts parts;
    std::unordered_map<U, Parts> found;

    explicit Puzzle(int n_) : n(n_) {}

    bool usable(U m) const {
        while (m) {
            U front = m & -m;
            int size = 0;
            while (front) {
                U u = front & -front;
                front -= u;
                m -= u;
                ++size;
                front |= adj[__builtin_ctzll(u)] & m;
            }
            if (size % n) return false;
        }
        return true;
    }

    static U key(const Parts &p) {
        int a[4];
        for (int j = 0; j < 4; ++j) a[j] = p[j].tile + 1;
        std::sort(a, a+4);
        U k = a[0];
        for (int i = 1; i < 4; ++i)
            if (a[i] != a[i-1]) k = (k << 16) | a[i];
        return k;
    }

    bool redundant(U k) const {
        U sub[16] = {};
        int m = 1;
        for (int s = 48; s >= 0; s -= 16) {
            U letter = (k >> s) & 65535;
            if (!letter) continue;
            for (int j = 0; j < m; ++j) sub[m+j] = letter | (sub[j] << 16);
            m *= 2;
        }
        for (int j = 1; j < m-1; ++j)
            if (found.count(sub[j])) return true;
        return false;
    }

    void search(U rest, int j) {
        for (auto p : by[__builtin_ctzll(rest)]) {
            if ((rest & p.cells) != p.cells) continue;
            U next = rest ^ p.cells;
            parts[j] = p;
            if (j == 2) {
                auto it = catalog.find(next);
                if (it == catalog.end()) continue;
                parts[3] = {next, it->second};
                found.emplace(key(parts), parts);
            } else if (usable(next)) {
                search(next, j+1);
            }
        }
    }

    void build(const int *board, int count, const int *forms) {
        int index[16][16];
        for (auto &col : index) std::fill(col, col+16, -1);
        for (int i = 0; i < 4*n; ++i)
            index[board[2*i]][board[2*i+1]] = i;
        for (int i = 0; i < 4*n; ++i) {
            int x = board[2*i], y = board[2*i+1];
            for (int j = 0; j < 4*n; ++j)
                if (std::abs(x-board[2*j])+std::abs(y-board[2*j+1]) == 1)
                    adj[i] |= U{1} << j;
            const int *form = forms;
            for (int r = 0; r < count; ++r, form += 1+2*n) {
                U mask = 0;
                for (int k = 1; k < 2*n; k += 2) {
                    int u = x+form[k], v = y+form[k+1];
                    if (unsigned(u) >= 16 || unsigned(v) >= 16 || index[u][v] < 0) {
                        mask = 0;
                        break;
                    }
                    mask |= U{1} << index[u][v];
                }
                if (mask) {
                    by[i].push_back({mask, form[0]});
                    catalog[mask] = form[0];
                }
            }
        }
        search((U{1} << (4*n))-1, 0);
    }
};
}

extern "C" int dissect(int n, const int *board, int count, const int *forms,
                       int space, uint64_t *dest) {
    Puzzle p(n);
    p.build(board, count, forms);
    int size = 0;
    for (auto &entry : p.found) {
        if (p.redundant(entry.first)) continue;
        if (size < space) {
            *dest++ = entry.first;
            for (auto q : entry.second) *dest++ = q.cells | (uint64_t(q.tile) << 32);
        }
        ++size;
    }
    return size;
}
