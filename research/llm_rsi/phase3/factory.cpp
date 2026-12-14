// Complete workshop obligations, then remove redundant types in price order.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using U = uint64_t;
constexpr int N = 370, K = 16;
using Mask = std::array<unsigned char, N>;

// At most four species IDs, one-based, sorted, least significant in front.
int first(U x) { return int(x & 65535); }
int size(U x) { return x ? 4 - __builtin_clzll(x) / 16 : 0; }
U missing(U x, const Mask &m) {
    U q = 0;
    int a = 0;
    for (; x; x >>= 16) {
        int j = first(x);
        if (!m[j]) {
            q |= U(j) << a;
            a += 16;
        }
    }
    return q;
}
struct Random {
    U seed;
    U word() {
        U z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double noise() { return -std::log(-std::log(((word()>>12)+0.5)*0x1p-52)); }
};

struct Call {
    U sources, works;
    bool ready(const Mask &m) const {
        for (U q=sources; q; q>>=16) if (!m[first(q)]) return false;
        return true;
    }
};

struct Stock {
    U site[N]{};
    std::vector<Call> rules[N];
    int ways[N][64]{};
    Stock(int n, const U *reach, int count, const int *index, const U *op) {
        std::copy(reach,reach+n,site+1);
        for (int j=0; j<count; ++j) {
            int i=index[j];
            U s=site[i];
            for (U q=op[j]; q; q>>=16) s &= site[first(q)];
            if (!s) continue;
            rules[i].push_back({op[j],s});
            for (; s; s &= s-1) ++ways[i][__builtin_ctzll(s)];
        }
    }
};

struct Builder {
    const Stock &stock;
    Random rng;
    Mask selected{};
    U status[N]{};
    std::vector<int> todo;
    std::vector<int> added;
    std::vector<U> moves;
    int visits=0, edits=0, decisions=0, prune=0;
    U checks=0;

    U gap(int i, U goal) {
        for (Call r : stock.rules[i]) {
            ++checks;
            if ((goal & r.works) && r.ready(selected)) {
                goal &= ~r.works;
                if (!goal) break;
            }
        }
        return goal;
    }

    void prepare(const unsigned char *need, int n) {
        for (int i=1; i<=n; ++i) selected[i]=need[i-1];
        for (int i=1; i<=n; ++i) if (selected[i]) {
            status[i]=gap(i,stock.site[i]);
            if (status[i]) todo.push_back(i);
        }
    }

    void menu() {
        int count=std::numeric_limits<int>::max(), root=0;
        U focus=0;
        for (int i : todo) {
            for (U x=status[i]; x; x &= x-1) {
                int d=stock.ways[i][__builtin_ctzll(x)];
                if (d<count) { count=d;root=i;focus=x & -x; }
            }
        }
        moves.clear();
        for (Call r : stock.rules[root]) {
            ++checks;
            if (focus & r.works) moves.push_back(missing(r.sources,selected));
        }
        std::sort(moves.begin(),moves.end());
        moves.erase(std::unique(moves.begin(),moves.end()),moves.end());
        // Among the candidates retain short additions plus varied alternatives.
        for (int start=0; start<int(moves.size());) {
            int end=start+1;
            while (end<int(moves.size()) && size(moves[start])==size(moves[end])) ++end;
            for (int j=start; j<end; ++j) std::swap(moves[j],moves[j+rng.word()%(end-j)]);
            start=end;
        }
        if (moves.size()>K) {
            for (int j=K/2; j<K; ++j) std::swap(moves[j],moves[j+rng.word()%(moves.size()-j)]);
            moves.resize(K);
        }
        assert(!moves.empty() && moves[0]);
    }

    void toggle(U q, int bit) {
        for (; q; q>>=16) selected[first(q)]=bit;
    }

    U choose(const double *cost) {
        if (moves.size()==1) return moves[0];
        ++decisions;
        U best=0;
        double value=-std::numeric_limits<double>::infinity();
        for (U option : moves) {
            double y=rng.noise();
            for (U x=option; x; x>>=16) y-=4*cost[first(x)-1];
            if (y>value) { best=option;value=y; }
        }
        return best;
    }

    void put(U q) {
        edits+=size(q);
        toggle(q,1);
        for (; q; q>>=16) {
            todo.push_back(first(q));
            added.push_back(first(q));
        }
        int k=0;
        for (int i : todo) {
            status[i]=gap(i,stock.site[i]);
            if (status[i]) todo[k++]=i;
        }
        todo.resize(k);
    }

    // Removing a non-required type may force further removals. Close under
    // these implications, retaining each request or rejecting the deletion.
    void shrink(const unsigned char *need, int n) {
        for (auto it=added.rbegin(); it!=added.rend(); ++it) {
            int j=*it;
            if (!selected[j]) continue;
            ++prune;
            Mask last=selected;
            selected[j]=0;
            bool change=true;
            while (change) {
                change=false;
                for (int i=1; i<=n; ++i) if (selected[i] && gap(i,stock.site[i])) {
                    if (need[i-1]) {
                        selected=last;
                        change=false;
                        break;
                    }
                    selected[i]=0;
                    change=true;
                }
            }
        }
    }
};
}

extern "C" Stock *inventory(int n, const uint64_t *reach, int rules,
                            const int *index, const uint64_t *op) {
    return new Stock(n,reach,rules,index,op);
}
extern "C" void release(Stock *stock) { delete stock; }

extern "C" void assemble(const Stock *stock, int n, int jobs, const unsigned char *requested,
                         const unsigned char *basis, const uint64_t *key,
                         const double *prices, unsigned char *witness, int64_t *stats) {
    for (int l=0; l<jobs; ++l) {
        Builder b{*stock,{key[l]}};
        const unsigned char *need=requested+l*n;
        const auto *initial=basis+l*n;
        const auto *cost=prices+l*n;
        b.prepare(initial,n);
        for (int i=1; i<=n; ++i) if (initial[i-1] && !need[i-1]) b.added.push_back(i);
        while (!b.todo.empty()) {
            b.menu();
            ++b.visits;
            b.put(b.choose(cost));
        }
        std::stable_sort(b.added.begin(),b.added.end(),[&](int i, int j) {
            return cost[i-1] < cost[j-1];
        });
        b.shrink(need,n);
        std::copy(b.selected.begin()+1,b.selected.begin()+1+n,witness+l*n);
        int64_t *s=stats+5*l;
        s[0]=b.visits;s[1]=b.edits;s[2]=b.decisions;s[3]=b.prune;s[4]=b.checks;
    }
}
