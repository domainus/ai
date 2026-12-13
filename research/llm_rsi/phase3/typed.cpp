// One vertex per type. Charge one node for each attempted assignment.
#include <algorithm>
#include <cstdint>

namespace {
constexpr int limit=32;
using Mask=uint64_t;
int first(unsigned x) {return __builtin_ctz(x);}
int count(Mask x) {return __builtin_popcountll(x);}

struct Job {
    int n, width, left;
    const Mask *rows;
    int *image, *trace;
    int flags;
    unsigned neighbors[limit]={};
    int ties[limit];
    Mask domains[limit+1][limit];

    Mask edge(int i,int j,int x) const {return rows[(i*n+j)*width+x];}
    int pick(int depth,unsigned free) const {
        int best=1000000, chosen=-1;
        for(unsigned rest=free;rest;rest&=rest-1) {
            int i=first(rest);
            int score=ties[i];
            if(flags&1) score+=count(domains[depth][i])*2048;
            if(flags&2) score-=count(free&neighbors[i])*32;
            if(score<best) {best=score; chosen=i;}
        }
        return chosen;
    }

    bool visit(int depth,unsigned free) {
        if(!free) return true;
        int i=pick(depth,free);
        unsigned child=free^(1U<<i);
        Mask candidates=domains[depth][i];
        while(candidates && left) {
            int v=__builtin_ctzll(candidates);
            candidates&=candidates-1;
            image[i]=v;
            --left;
            ++trace[depth];
            bool ok=true;
            std::copy_n(domains[depth],n,domains[depth+1]);
            Mask equivalent=~Mask(0);
            for(unsigned r=child&neighbors[i];r;r&=r-1) {
                int j=first(r);
                Mask options=edge(i,j,v);
                if((flags&4) && options) equivalent&=edge(j,i,__builtin_ctzll(options));
                if(!(domains[depth+1][j]&=options)) ok=false;
            }
            // Every table is a union of disjoint complete bipartite blocks.
            // Values in the same block on all future edges have identical completions.
            if(flags&4) candidates&=~equivalent;
            if(ok && visit(depth+1,child)) return true;
        }
        return false;
    }
};
}

extern "C" int typed(int n, int width, const Mask *tables, int fuel, int size,
                     const int *orders, const int *modes, int *images, int *traces, int *hits) {
    if(n<2 || n>limit || width<1 || width>64 || fuel<1 || size<1) return -1;
    for(int t=0;t<size;++t) {
        int offset=t*n;
        if(modes[t]<0 || modes[t]>7) return -1;
        Job job{n,width,fuel,tables,images+offset,traces+offset,modes[t]};
        unsigned seen=0;
        for(int j=0;j<n;++j) {
            int i=orders[offset+j];
            if(i<0 || i>=n || (seen&(1U<<i))) return -1;
            job.ties[i]=j;
            for(int k=0;k<n;++k) if(tables[(i*n+k)*width]) job.neighbors[i]|=1U<<k;
            job.domains[0][i]=~Mask(0)>>(64-width);
            seen|=1U<<i;
        }
        hits[t]=job.visit(0,seen);
    }
    return 0;
}
