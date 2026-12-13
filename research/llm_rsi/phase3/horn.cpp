// An inference needs a displayed embedding of a previously certified premise.
#include "branch.cpp"

namespace {
constexpr int arity=63, span=4+2*arity, row=1+arity;

uint64_t adjacent(const int *p,int i) {
    return uint32_t(p[4+2*i]) | (uint64_t(uint32_t(p[5+2*i]))<<32);
}

struct Match {
    const Graph &g;
    const int *pattern;
    int &fuel;
    int image[arity];
    Mask eligible[arity]={};

    bool extend(int i,Mask free) {
        if(i==pattern[0]) {
            int a=image[pattern[1]], b=image[pattern[2]];
            return pattern[3] || !(g.adj[a]&bit(b));
        }
        Mask left=eligible[i]&free;
        for(uint64_t m=adjacent(pattern,i)&((uint64_t(1)<<i)-1);m && left;m&=m-1)
            left&=g.adj[image[__builtin_ctzll(m)]];
        for(;left && fuel;left&=left-1) {
            image[i]=first(left);
            --fuel;
            if(extend(i+1,free^bit(image[i]))) return true;
        }
        return false;
    }

    bool find() {
        if(count(g.alive)<pattern[0]) return false;
        Mask degrees[arity]={};
        for(Mask s=g.alive;s;s&=s-1) {
            int a=first(s);
            degrees[std::min(arity-1,count(g.adj[a]))]|=bit(a);
        }
        for(int i=arity-2;i>=0;--i) degrees[i]|=degrees[i+1];
        for(int i=0;i<pattern[0];i++) eligible[i]=degrees[__builtin_popcountll(adjacent(pattern,i))];
        return extend(0,g.alive);
    }
};
}

// Output the applied rule indices and their variable assignments, even for open goals.
extern "C" int derive(int n,int m,const int *edges,int goal,int equality,
                      int length,const int *program,int fuel,int cap,int *proof,int *counts) {
    Graph g;
    if(!load(g,n,m,edges) || length<0 || fuel<0 || cap<0) return -2;
    for(int i=0;i<length;i++) {
        const int *p=program+span*i;
        if(p[0]<2 || p[0]>arity || p[1]<0 || p[2]<0 || p[1]>=p[0] || p[2]>=p[0] ||
           p[1]==p[2] || (p[3]!=0 && p[3]!=1)) return -2;
        for(int j=0;j<p[0];++j) {
            uint64_t mask=adjacent(p,j);
            if(mask>>p[0] || ((mask>>j)&1)) return -2;
        }
    }
    if(goal>=0) {
        int a=goal/limit,b=goal%limit;
        if(a>=b || b>=n || g.adj[a]&bit(b)) return -2;
        if(equality) g.add(a,b);
        else g.merge(a,b);
    }
    int used=0, start=fuel;
    for(;;) {
        int state=goal==-2 ? 0 : g.close();
        counts[0]=used;
        counts[1]=start-fuel;
        counts[2]=count(g.alive);
        if(state || used==cap || !fuel) return state;
        int i=0;
        for(;i<length && fuel;++i) {
            const int *p=program+span*i;
            Match attempt{g,p,fuel,{}};
            if(!attempt.find()) continue;
            int *r=proof+row*used++;
            r[0]=i;
            std::copy_n(attempt.image,p[0],r+1);
            int a=attempt.image[p[1]], b=attempt.image[p[2]];
            if(p[3]) {
                if(g.adj[a]&bit(b)) {
                    counts[0]=used;
                    counts[1]=start-fuel;
                    return 1;
                }
                if(a>b) std::swap(a,b);
                g.merge(a,b);
            } else g.add(a,b);
            break;
        }
        if(i==length || counts[0]==used) {
            counts[1]=start-fuel;
            return 0;
        }
    }
}
