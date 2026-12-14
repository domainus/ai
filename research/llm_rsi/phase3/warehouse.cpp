// Middle-out public schedule generator. Never send its witness to a solver.
#include "pallet.cpp"
#include <cmath>

namespace {
struct Layout {
    int n,back,forward,tries=0;
    U rng;
    int path[K][T]{},len[K]{},budget;
    U used[K]{};
    uint8_t answer[64]{};
    int robot;

    // A bounded backtracking sampler, not uniform over feasible jobs.
    bool walk(U free,int start,int left,bool pull) {
        if(!left) {
            if(pull) robot=start;
            return true;
        }
        if(--budget<0) return false;
        U room=reach(bit(start),free);
        struct Choice {int i,q,s; double rank;};
        Choice opt[4*K];
        int size=0;
        for(int i=0;i<n;i++) {
            int l=len[i],p=path[i][l-1];
            if(l==T) continue;
            for(int d:{-8,-1,1,8}) {
                int q=p+d,r=pull?q+d:p-d;
                if(q<0 || q>=64 || r<0 || r>=64) continue;
                if((d==1 || d==-1) && (p/8!=q/8 || p/8!=r/8)) continue;
                if((used[i]&bit(q)) || !(room&bit(r)) || !(free&bit(q))) continue;
                double a=(draw(rng)>>11)*0x1p-53;
                opt[size++]={i,q,pull?r:p,l==1?a:a*a*a};
            }
        }
        std::sort(opt,opt+size,[](Choice a, Choice b){return a.rank>b.rank;});
        for(int j=0;j<size && budget>0;j++) {
            auto [i,q,s,rank]=opt[j];
            int p=path[i][len[i]-1];
            path[i][len[i]++]=q;
            used[i]|=bit(q);
            answer[pull?left-1:back+forward-left]=i;
            if(walk(free^bit(p)^bit(q),s,left-1,pull)) return true;
            used[i]^=bit(q);
            len[i]--;
        }
        return false;
    }
    bool generate(int walls,U *raw,uint8_t *solution) {
        int cells[64];
        for(int i=0;i<64;i++) cells[i]=i;
        while(++tries<=10000) {
            for(int i=0;i<n+walls+1;i++) std::swap(cells[i],cells[i+draw(rng)%(64-i)]);
            U floor=~U(0);
            for(int i=n+1;i<n+1+walls;i++) floor^=bit(cells[i]);
            U free=floor;
            for(int i=0;i<n;i++) {
                len[i]=1; path[i][0]=cells[i];
                used[i]=bit(cells[i]); free^=used[i];
            }
            budget=back+96;
            if(!walk(free,cells[n],back,true)) continue;
            for(int i=0;i<n;i++) std::reverse(path[i],path[i]+len[i]);
            budget=forward+96;
            if(!walk(free,cells[n],forward,false)) continue;
            raw[0]=floor; raw[1]=robot;
            for(int i=0;i<n;i++) {
                U *t=raw+2+i*(T+1);
                t[0]=len[i];
                std::copy_n(path[i],len[i],t+1);
            }
            std::copy_n(answer,back+forward,solution);
            return true;
        }
        return false;
    }
};
}
extern "C" int layouts(int b,int n,int h,int split,int walls,const U *keys,
                       U *raw,uint8_t *solution,int *tries) {
    for(int i=0;i<b;i++) {
        Layout gen{n,split,h-split,0,keys[i]};
        if(!gen.generate(walls,raw+i*W,solution+i*64)) return i;
        tries[i]=gen.tries;
    }
    return -1;
}
