// Certificate-carrying search for a typed embedding. Internal reasons are
// boxes of outside values with no completion on the remaining variables.
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
using Mask = uint64_t;
using Types = uint32_t;
constexpr int N = 32;
constexpr int events = 8;
int head(Types v) { return __builtin_ctz(v); }
int count(Mask v) { return __builtin_popcountll(v); }

struct Box { Mask keep[N]; };

struct Search {
    int n, width, fuel, method, reduction;
    bool root;
    const Mask *tables;
    const int *order;
    int *image, *trace, *activity;
    Mask all;
    Types neighbors[N] = {};
    int level[N] = {};
    Mask domain[N+1][N];

    Mask edge(int i, int j, int v) const { return tables[(i*n+j)*width+v]; }
    Mask selected(int i, int j) const { return edge(i, j, image[i]); }

    int pick(int depth, Types free) const {
        int at=-1, best=std::numeric_limits<int>::min();
        for (Types t=free; t; t&=t-1) {
            int i=head(t);
            int d=count(neighbors[i]&free);
            int score=-order[i]-2048*count(domain[depth][i]);
            if (depth || !root) score+=32*d;
            if (score>best) { best=score; at=i; }
        }
        return at;
    }

    // Cover exactly those values of j that the descendants have not yet excluded.
    void cover(Box &out, int j, Types free, Mask left) {
        if (!left) return;
        Types candidates=neighbors[j]&~free;
        if (reduction) {
            // Remove redundant restrictions, newest first (1) or oldest first (2).
            Types pool=candidates;
            while (pool) {
                int k=head(pool);
                for (Types t=pool; t; t&=t-1) {
                    int i=head(t);
                    if (reduction==1 ? level[i]>level[k] : level[i]<level[k]) k=i;
                }
                pool^=1U<<k;
                Mask test=left;
                for (Types t=candidates^(1U<<k); t && test; t&=t-1)
                    test&=selected(head(t),j);
                if (!test) candidates^=1U<<k;
            }
        }
        while (left && candidates) {
            int i=head(candidates);
            for (Types t=candidates; t; t&=t-1) {
                int k=head(t);
                if (level[k]<level[i]) i=k;
            }
            candidates^=1U<<i;
            Mask row=selected(i,j);
            Mask gap=left&~row;
            if (!gap) continue;
            left&=row;
            if (method==1) out.keep[i]&=Mask(1)<<image[i];
            else if (method==2) out.keep[i]&=edge(j,i,__builtin_ctzll(row));
            else {
                Mask unsafe=0;
                for (; gap; gap&=gap-1) unsafe|=edge(j,i,__builtin_ctzll(gap));
                out.keep[i]&=~unsafe;
            }
            ++activity[events*i+1];
            ++activity[events*j+2];
        }
        if (left) fuel=-1;
    }

    bool visit(int depth, Types free, Box& out) {
        if (!free) return true;
        int i=pick(depth,free);
        level[i]=depth;
        Types child=free^(1U<<i);
        std::fill_n(out.keep,n,all);
        Mask left=all, possible=domain[depth][i];
        while ((left&possible) && fuel>0) {
            int v=__builtin_ctzll(left&possible);
            image[i]=v;
            --fuel;
            ++trace[depth];
            ++activity[events*i+3];
            std::copy_n(domain[depth],n,domain[depth+1]);
            int empty=-1;
            Mask same=all;
            for (Types r=child&neighbors[i]; r; r&=r-1) {
                int j=head(r);
                Mask row=edge(i,j,v);
                if (!(domain[depth+1][j]&=row)) empty=j;
                same&=edge(j,i,__builtin_ctzll(row));
            }
            Box reason;
            if (empty<0) {
                if (visit(depth+1,child,reason)) return true;
                if (fuel<=0) return false;
            } else {
                ++activity[events*i];
                ++activity[events*empty+4];
                if (method) {
                    std::fill_n(reason.keep,n,all);
                    cover(reason,empty,child,all);
                }
            }
            if (!method) {
                left&=~same;
                continue;
            }
            Mask excluded=reason.keep[i];
            if (!(excluded&(Mask(1)<<v))) { fuel=-1; return false; }
            if (excluded==all) {
                ++activity[events*i+5];
                std::copy_n(reason.keep,n,out.keep);
                return false;
            }
            left&=~excluded;
            for (int k=0; k<n; ++k) {
                if (k==i) continue;
                out.keep[k]&=reason.keep[k];
            }
        }
        if (method && fuel>0) {
            cover(out,i,free,left);
            for (int k=0; k<n; ++k) if (out.keep[k]!=all) {
                ++activity[events*k+6];
                activity[events*k+7]+=count(all&~out.keep[k]);
            }
        }
        return false;
    }
};
}

extern "C" int explain(int n, int width, const Mask *tables, int fuel, int size,
                       const int *orders, const int *modes, int *images, int *traces,
                       int *hits, int *activity) {
    if (n<2 || n>N || width<2 || width>64 || fuel<1 || fuel>100000 || size<1) return -1;
    Mask all=~Mask(0)>>(64-width);
    for (int j=0; j<n*n; ++j) {
        bool present=tables[j*width]!=0;
        for (int k=0; k<width; ++k) {
            Mask v=tables[j*width+k];
            if (bool(v)!=present || (v&~all)) return -1;
        }
    }
    for (int t=0; t<size; ++t) {
        int offset=t*n;
        if (modes[t]<0 || modes[t]>=24) return -1;
        Search s{n,width,fuel,modes[t]%4,(modes[t]%12)/4,modes[t]>=12,tables,orders+offset,
                 images+offset,traces+offset,activity+events*offset,all};
        Types free=0;
        for (int i=0; i<n; ++i) {
            for (int j=0; j<n; ++j) if (tables[(i*n+j)*width]) s.neighbors[i]|=1U<<j;
            s.domain[0][i]=all;
            free|=1U<<i;
        }
        Box proof;
        hits[t]=s.visit(0,free,proof);
        if (s.fuel<0) return -1;
    }
    return 0;
}
