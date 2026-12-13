// Binary conflicts between probe outcomes. The checker enumerates worlds instead.
#include "shortlist.cpp"

namespace {
using Bits=uint16_t;
constexpr int forks=2*width;
static_assert(forks==16);
Bits flag(int i) {return 1u<<i;}
Bits negate(Bits mask) {return ((mask & 0x5555)<<1) | ((mask & 0xaaaa)>>1);}

struct Condition {
    Bits equal=0,different=0;
};

struct Links : Intersection {
    using Intersection::Intersection;
    Condition log[limit*limit]={};
    Bits closed=0, reach[forks]={};
    uint16_t touched[limit*(limit-1)/2];
    int size=0;

    void record(int p,bool equal,int side) {
        auto &mark=log[p];
        if(!(mark.equal|mark.different)) touched[size++]=p;
        Bits &e=equal?mark.equal:mark.different;
        e|=flag(side);
        if(e&flag(side^1)) productive[side/2]=true;
    }

    void scan(int side,int a,int b,const Graph &h,int code,int *parent) {
        record(limit*a+b,side%2,side);
        if(code==1) {
            closed|=flag(side);
            productive[side/2]=true;
            return;
        }
        // Representatives decrease. Only changed classes can add a fact
        // other than the tested literal. Ignore vertices peeled in this fork.
        Mask changed=0;
        for(Mask s=g.alive;s;s&=s-1) {
            int u=first(s);
            parent[u]=parent[parent[u]];
            if(parent[u]!=u) changed|=bit(u);
        }
        if(!changed) return;
        for(Mask s=g.alive;s;s&=s-1) {
            int u=first(s);
            // Edges to a surviving representative can change even when
            // that representative kept its old name.
            for(Mask t=(s&(s-1))&~g.adj[u];t;t&=t-1) {
                int v=first(t);
                int kind=relation(h,parent[u],parent[v]);
                if(kind) record(limit*u+v,kind>0,side);
            }
        }
    }

    void probe(int i,bool,int a,int b,const Graph &e,const Graph &q,int ec,int qc,
               int *ep,int *qp) override {
        scan(2*i,a,b,e,ec,ep);
        scan(2*i+1,a,b,q,qc,qp);
    }

    void connect(Bits a,Bits b) {
        while(a) {
            int k=__builtin_ctz(a);
            reach[k]|=b;
            a&=a-1;
        }
    }

    void close_paths() {
        for(int j=0;j<forks;++j)
            reach[j]=flag(j) | ((closed&flag(j)) ? flag(j^1) : 0);
        for(int j=0;j<size;++j) {
            Condition m=log[touched[j]];
            if(m.equal && m.different) {
                connect(m.equal,negate(m.different));
                connect(m.different,negate(m.equal));
            }
        }
        for(int k=0;k<forks;++k) for(auto &r:reach) if(r&flag(k)) r|=reach[k];
        for(int i=0;i<forks;i+=2)
            if((reach[i]&flag(i+1)) && (reach[i+1]&flag(i))) done=true;
    }

    bool covers(Bits sides) const {
        for(Bits b=negate(sides);b;b&=b-1)
            if(reach[__builtin_ctz(b)]&sides) return true;
        return false;
    }

    static bool direct(Bits sides) {return sides&negate(sides);}

    void finish(int mode) {
        if(direct(closed)) {done=true;return;}
        if(mode==5) close_paths();
        if(done) return;
        for(int j=0;j<size;++j) {
            int p=touched[j];
            auto emit=[&](Bits sides,int relation) {
                if(!sides) return;
                if(direct(sides)) add(p/limit,p%limit,relation,shared);
                else if(direct(sides|closed) || (mode==5 && covers(sides)))
                    add(p/limit,p%limit,relation,forced);
            };
            emit(log[p].equal,1);
            emit(log[p].different,-1);
        }
    }
};
}

extern "C" int linked(int n,int m,const int *edges,const int *tactics,const int *w,int cap,
                      uint64_t key,const int *program,const int *lookup,int mode,
                      int *rows,int *stats,int *trace,int *shortlist) {
    Graph g;
    if(!load(g,n,m,edges) || (mode!=4 && mode!=5) || cap<1 || cap>96) return -1;
    for(int i=0;i<terms_count;i++) {
        const int *p=lookup+stride*i;
        if(p[0]<0 || p[0]>=features || p[1]<0 || p[1]>=features) return -1;
        for(int j=2;j<stride;j++) if(p[j]<-32768 || p[j]>32768) return -1;
    }
    std::fill_n(shortlist,width*width,-1);
    Graduate learner(program,trace,key,lookup,true,shortlist);
    ProofSearch<Links> d{tactics,w,mode,cap,key,rows,stats,0,&learner};
    bool success=d.visit(g);
    return learner.round!=d.used ? -1 : success?d.used:cap+1;
}

// Exercise the same inference engine on explicit clauses, with no graph search.
extern "C" int certain(int n,const int *pairs,int closed,int mode,int *out) {
    if(n<0 || n>limit*(limit-1)/2 || closed<0 || closed>65535 ||
       (mode!=4 && mode!=5)) return -2;
    Graph g;
    Links engine(g,true);
    engine.closed=closed;
    for(int j=0;j<n;++j) {
        int p=j;
        engine.log[p]={Bits(pairs[2*j]),Bits(pairs[2*j+1])};
        engine.touched[engine.size++]=p;
    }
    engine.finish(mode);
    if(engine.done) return -1;
    for(int j=0;j<n;++j)
        out[j]=int(bool(engine.same[j/limit]&bit(j%limit)))+
                2*int(bool(engine.different[j/limit]&bit(j%limit)));
    return 0;
}
