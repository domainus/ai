// One budget unit enters one attempted site-option assignment, including a failed one.
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
using Mask = uint64_t;
constexpr int maxSites = 24;
using State = std::array<Mask,maxSites>;

struct Dfs {
    int k, m, remaining;
    const Mask *links;
    const int *order;
    const int *priority;
    int *out;

    bool visit(const State &available, unsigned need) {
        if (!need) return true;
        int j = -1, best = 100000;
        for (unsigned s=need; s; s&=s-1) {
            int i = __builtin_ctz(s);
            int n = __builtin_popcountll(available[i]);
            int score = (n==1 ? 0 : 128*priority[i]+n);
            if (score<best) {
                j = i;
                best = score;
            }
        }
        unsigned todo = need ^ (1u<<j);
        for (int i=0; i<m && remaining; ++i) {
            int option = order[j*m+i];
            if (!(available[j] & (Mask(1)<<option))) continue;
            --remaining;
            const Mask *row = links+(j*m+option)*k;
            State next;
            bool ok = true;
            for (unsigned s=todo; s; s&=s-1) {
                int b = __builtin_ctz(s);
                next[b] = available[b] & row[b];
                if (!next[b]) {
                    ok = false;
                    break;
                }
            }
            if (ok && visit(next,todo)) {
                out[j] = option;
                return true;
            }
        }
        return false;
    }
};
}

extern "C" int network(int count,int k,int m,int starts,int budget,const Mask *links,
                       const int *order,const int *priority,int *results,int *used) {
    if (count<1 || k<2 || k>maxSites || m<2 || m>64 || starts<1 || budget<1)
        return -1;
    State initial;
    initial.fill(m==64 ? ~Mask(0) : (Mask(1)<<m)-1);
    for (int i=0; i<count; ++i) {
        for (int a=0; a<starts; ++a) {
            Dfs run{k,m,budget,links,order,priority,results};
            if (!run.visit(initial,(1u<<k)-1))
                std::fill_n(results,k,-1);
            *used++ = budget-run.remaining;
            order+=k*m;
            priority+=k;
            results+=k;
        }
        links+=k*m*k;
    }
    return 0;
}
