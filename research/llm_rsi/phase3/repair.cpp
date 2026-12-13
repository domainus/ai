// Fixed move interpreter. No generated machine code or access to planted colors.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {
uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
}

static int improve(int n, int m, const int *edges, int budget, uint64_t seed,
                   const int *code, int *best_colors, const int *start) {
    using Triple = std::array<int, 3>;
    std::vector<int> color(n), visits(n), last(n, -100000), degree(n), heat(m);
    std::vector<Triple> count(n), penalty(n), left(n, Triple{-100000,-100000,-100000});
    for (int k=0; k<6; ++k)
        if (unsigned(code[3*k+1])>=12 || unsigned(code[3*k+2])>=8 ||
            code[3*k]<-9 || code[3*k]>9) return -1;
    for (int v=0; v<n; ++v) color[v] = start ? start[v] : int(mix(seed + v) % 3);
    for (int j=0; j<2*m; ++j) ++degree[edges[j]];
    int best=m+1, stale=0;
    for (int t=0; t<budget; ++t) {
        std::fill(count.begin(), count.end(), Triple{});
        std::fill(penalty.begin(), penalty.end(), Triple{});
        int conflicts=0;
        for (int j=0; j<m; ++j) {
            int u=edges[2*j], v=edges[2*j+1], a=color[u], b=color[v];
            conflicts += a==b;
            heat[j] = std::min(16, heat[j] + (a==b));
            ++count[u][b]; ++count[v][a];
            penalty[u][b]+=heat[j]; penalty[v][a]+=heat[j];
        }
        if (conflicts<best) {
            best=conflicts;
            std::copy(color.begin(), color.end(), best_colors);
            stale=0;
        }
        // Continue the same fixed scan budget after a solution. Preserve the best witness.
        int64_t high=INT64_MIN;
        int chosen=0, paint=0;
        for (int v=0; v<n; ++v) {
            const int old=color[v], bad=count[v][old];
            const int age=std::min(t-last[v], 12);
            for (int c=0; c<3; ++c) {
                const int after=count[v][c], gain=bad-after;
                const uint64_t noise=mix(seed + n + (uint64_t(t)*n+v)*3+c);
                const int feature[] = {
                    1, gain, bad, after, degree[v], age, std::min(12,visits[v]),
                    int(t-left[v][c] <= 3+conflicts/2), int(t-left[v][c]<=1),
                    penalty[v][old]-penalty[v][c], int(noise%9)-4,
                    int(conflicts-gain<best)
                };
                const bool gate[] = {true, stale>=n/3, stale<n/3, gain<=0,
                                     gain>0, bad>=2, conflicts<=3, age<=2};
                int score=8*gain;
                for (int k=0; k<6; ++k)
                    score+=code[3*k]*feature[code[3*k+1]]*gate[code[3*k+2]];
                const int64_t priority=int64_t(score)*4294967296LL+int64_t(noise>>32);
                if (bad && c!=old && priority>high) {
                    high=priority; chosen=v; paint=c;
                }
            }
        }
#ifdef RSI_TRACE_STEP
        RSI_TRACE_STEP(t, n, conflicts, best, stale, last[chosen], visits[chosen]);
#endif
        if (conflicts) {
            left[chosen][color[chosen]]=t;
            last[chosen]=t;
            color[chosen]=paint;
            ++visits[chosen];
        }
        ++stale;
    }
    return best;
}

extern "C" int repair(int n, int m, const int *edges, int budget, uint64_t seed,
                      const int *code, int *best_colors) {
    return improve(n, m, edges, budget, seed, code, best_colors, nullptr);
}
