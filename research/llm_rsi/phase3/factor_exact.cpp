// Exact minimum cover when a job has at most 64 output rows.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
using namespace std;
using Bits=uint64_t;

struct Proof {
    const int *rows;
    vector<Bits> cover;
    int64_t calls=0;
    int path[64];
    int *best;
    int limit=0;

    Proof(const int *options, int n, int m): rows(options),cover(n*n) {
        for(int i=0;i<m;i++)
            for(int p=0;p<3;p++) cover[rows[3*i+p]] |= Bits(1)<<i;
    }

    void visit(Bits open,int d) {
        ++calls;
        while(open && d<limit) {
            Bits todo=open;
            // Branch on a row that has few useful owners after discarding
            // singleton alternatives. Break ties by maximum incidence.
            int size=4, power=-1, action[3]={};
            while(todo) {
                const int *q=rows+3*__builtin_ctzll(todo);
                todo &= todo-1;
                int ids[3],count=0,top=-1;
                for(int i=0;i<3;i++) {
                    int u=q[i];
                    int deg=__builtin_popcountll(cover[u]&open);
                    if(deg>1) ids[count++]=u;
                    top=max(top,deg);
                }
                if(count<=1) { size=1;action[0]=count ? ids[0] : q[0];break; }
                if(count<size || (count==size && top>power)) {
                    copy_n(ids,count,action);
                    power=top;
                    size=count;
                }
            }
            if(size==1) {
                path[d++]=action[0];
                open &= ~cover[action[0]];
                continue;
            }
            // A disjoint family of option sets gives a lower bound.
            int bound=d;
            todo=open;
            while(todo) {
                if(++bound>=limit) return;
                const int *r=rows+3*__builtin_ctzll(todo);
                todo &= ~(cover[r[0]]|cover[r[1]]|cover[r[2]]);
            }
            for(int i=0;i<size;i++) {
                for(int j=i+1;j<size;j++)
                    if(__builtin_popcountll(cover[action[j]]&open)>
                       __builtin_popcountll(cover[action[i]]&open))
                        swap(action[i],action[j]);
                path[d]=action[i];
                visit(open & ~cover[action[i]],d+1);
                if(limit==bound) break;
            }
            return;
        }
        if(d<limit) {
            limit=d;
            copy_n(path,d,best);
        }
    }
};
}

extern "C" void cover_size(const int *rows,int n,int m,const int *force,int k,
                            int *ans,int *words,int64_t *nodes) {
    Proof p(rows,n,m);
    const Bits full=~Bits(0)>>(64-m);
    for(int i=0;i<k;i++) {
        p.limit=m+1;
        p.best=words+i*m;
        p.calls=0;
        if(force[i]<0) p.visit(full,0);
        else {
            p.path[0]=force[i];
            p.visit(full & ~p.cover[force[i]],1);
        }
        ans[i]=p.limit;
        nodes[i]=p.calls;
    }
}
