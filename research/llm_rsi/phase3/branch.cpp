// Bounded case proofs for graph three-coloring. All node numbers survive contractions.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace {
using Mask = __uint128_t;
constexpr int limit=128, features=10;
Mask bit(int v) {return Mask(1)<<v;}
int first(Mask m) {
    uint64_t low=m;
    return low ? __builtin_ctzll(low) : 64+__builtin_ctzll(uint64_t(m>>64));
}
int count(Mask m) {return __builtin_popcountll(uint64_t(m))+__builtin_popcountll(uint64_t(m>>64));}
Mask above(int v) {return ~(bit(v)|(bit(v)-1));}

struct Graph {
    Mask alive=0;
    Mask adj[limit]={};

    void add(int a,int b) {
        adj[a]|=bit(b);
        adj[b]|=bit(a);
    }

    void drop(int b) {
        for (Mask s=adj[b];s;s&=s-1) adj[first(s)]&=~bit(b);
        alive&=~bit(b);
        adj[b]=0;
    }

    void merge(int a,int b) {
        for(Mask s=adj[b];s;s&=s-1) add(a,first(s));
        drop(b);
    }

    // 1 = contradiction. -1 = colorable. 0 = needs a split.
    int close(int *parent=nullptr) {
        while (alive) {
            bool change=false;
            for (Mask s=alive;s;s&=s-1) {
                int v=first(s);
                if(count(adj[v])<3) {drop(v); change=true; break;}
            }
            if(change) continue;
            for(Mask s=alive;s && !change;s&=s-1) {
                int u=first(s);
                for(Mask t=adj[u]&above(u);t;t&=t-1) {
                    Mask common=adj[u]&adj[first(t)];
                    if(!(common & (common-1))) continue;
                    int a=first(common), b=first(common&(common-1));
                    if(adj[a]&bit(b)) return 1;
                    if(parent) parent[b]=a;
                    merge(a,b);
                    change=true;
                    break;
                }
            }
            if(!change) return 0;
        }
        return -1;
    }
};

struct Stream {
    uint64_t state;
    uint64_t next() {
        state+=0x9e3779b97f4a7c15ULL;
        uint64_t a=state;
        a=(a^(a>>30))*0xbf58476d1ce4e5b9ULL;
        a=(a^(a>>27))*0x94d049bb133111ebULL;
        return a^(a>>31);
    }
};

struct Selector {
    const Graph &g;
    int deg[limit], triangles[limit], low[limit];

    explicit Selector(const Graph &state): g(state) {
        for (Mask s=g.alive;s;s&=s-1) {
            int i=first(s);
            deg[i]=count(g.adj[i]); triangles[i]=low[i]=0;
            for(Mask t=g.adj[i];t;t&=t-1) {
                Mask a=g.adj[first(t)];
                triangles[i]+=count(a & g.adj[i]);
                low[i]+=count(a)==3;
            }
            triangles[i]/=2;
        }
    }

    std::array<int,features> data(int a,int b) const {
        int c=count(g.adj[a]&g.adj[b]), paths=0;
        for(Mask t=g.adj[a];t;t&=t-1) paths+=count(g.adj[first(t)]&g.adj[b]);
        int d=deg[a]+deg[b], m=std::min(deg[a],deg[b]);
        return {c,d,m,d-2*m,paths,triangles[a]+triangles[b],low[a]+low[b],
                int(c>1),int(paths>0),std::min(triangles[a],triangles[b])};
    }

};
constexpr int width=8, dims=20;
struct Offer {
    int move=-1;
    std::array<int,dims> f{};
};

// An optional consumer gets the already-paid reductions before they are discarded.
struct Observer {
    virtual void revise(int, Offer *) {}
    virtual void probe(int i, bool leading, int a, int b, const Graph &left, const Graph &right,
                       int ec, int qc, int *edge_parent, int *equal_parent)=0;
};

struct Bias {
    virtual int score(int a, int b, const std::array<int,features> &x) const=0;
    virtual bool nominate(const Graph &, const int *, uint64_t, Offer *) const {return false;}
};

struct Alternatives {
    Offer items[width];
    int winner=-1;

    void first_choices(const Graph &g,const int *tactics,uint64_t key,const Bias *bias) {
        Selector sel(g);
        int best[width];
        std::fill_n(best,width,std::numeric_limits<int>::min());
        uint64_t ties[width]={};
        for(Mask s=g.alive;s;s&=s-1) {
            int a=first(s);
            for(Mask t=(s&(s-1))&~g.adj[a];t;t&=t-1) {
                int b=first(t), move=limit*a+b;
                auto x=sel.data(a,b);
                int shift=bias ? bias->score(a,b,x) : 0;
                Stream rng{key ^ uint64_t(move)};
                for(int i=0;i<width;++i) {
                    const int *w=tactics+i*features;
                    int score=shift;
                    for(int j=0;j<features;++j) score+=x[j]*w[j];
                    uint64_t coin=rng.next();
                    if(score>best[i] || (score==best[i] && coin>ties[i])) {
                        items[i].move=move;
                        best[i]=score;
                        ties[i]=coin;
                        std::copy(x.begin(),x.end(),items[i].f.begin());
                    }
                }
            }
        }
    }

    Alternatives(const Graph &g, const int *tactics, const int *values, uint64_t key,
                 Observer *observer=nullptr, const Bias *bias=nullptr) {
        if(!bias || !bias->nominate(g,tactics,key,items)) first_choices(g,tactics,key,bias);
        int64_t high=std::numeric_limits<int64_t>::min();
        for(int i=0;i<width;++i) {
            if(observer) observer->revise(i,items);
            int move=items[i].move;
            if(move<0) return;
            int a=move/limit, b=move%limit, n=count(g.alive);
            Graph edge=g,equal=g;
            edge.add(a,b);
            equal.merge(a,b);
            int ep[limit], qp[limit];
            if(observer) {
                for(int j=0;j<limit;++j) ep[j]=qp[j]=j;
                qp[b]=a;
            }
            int ec=edge.close(observer ? ep : nullptr),qc=equal.close(observer ? qp : nullptr);
            int left=ec==1?n:n-count(edge.alive);
            int right=qc==1?n:n-count(equal.alive);
            int closed=(ec==1)+(qc==1);
            int extra[]={left,right,std::min(left,right),std::max(left,right),left*right,
                         int(ec==1),int(qc==1),int(closed==2),std::min(left,3)*std::min(right,3),
                         int(i==0)};
            std::copy_n(extra,10,items[i].f.begin()+features);
            int64_t score=0;
            for(int j=0;j<dims;++j) score+=int64_t(items[i].f[j])*values[j];
            if(score>high) {high=score; winner=i;}
            if(observer) observer->probe(i,winner==i,a,b,edge,equal,ec,qc,ep,qp);
        }
    }
};

struct Guided {
    const int *tactics;
    const int *value;
    uint64_t key;
    int cap;
    int *output;
    int used=0;

    bool branch(Graph &g,int move) {
        int a=move/limit, b=move%limit;
        output[used++]=move;
        Graph child=g;
        child.merge(a,b);
        g.add(a,b);
        return visit(g) && visit(child);
    }
    bool visit(Graph &g) {
        int status=g.close();
        if(status) return status==1;
        if(used>=cap) return false;
        Alternatives menu(g,tactics,value,key);
        if(menu.winner<0) return false;
        return branch(g,menu.items[menu.winner].move);
    }
};

bool load(Graph &g, int n,int m,const int *edges) {
    if(n<1 || n>limit || m<0) return false;
    g.alive=bit(n-1)|(bit(n-1)-1);
    for (int j=0;j<m;++j) {
        int a=edges[2*j], b=edges[2*j+1];
        if (a<0 || a>=b || b>=n || g.adj[a]&bit(b)) return false;
        g.add(a,b);
    }
    return true;
}
}

extern "C" int decide(int n,int m,const int *edges,const int *tactics,const int *values,
                      int cap,uint64_t key,int *output) {
    Graph g;
    if(!load(g,n,m,edges) || cap<1 || cap>300) return -1;
    Guided run{tactics,values,key,cap,output};
    return run.visit(g) ? run.used : cap+1;
}

// One call forces every offered first split and teaches from whole proof lengths.
// An incomplete proof costs cap+1. Its lower bound cannot settle two timeouts.
extern "C" int experiment(int n,int m,const int *edges,const int *tactics,const int *values,
                           int cap,uint64_t key,int *features_out,int *costs,int *proofs) {
    Graph g;
    if(!load(g,n,m,edges) || cap<1 || cap>300) return -1;
    if(g.close()) return -2;
    Alternatives menu(g,tactics,values,key);
    if(menu.winner<0) return -1;
    for(int i=0;i<width;++i) {
        const auto &a=menu.items[i];
        std::copy_n(a.f.begin(),dims,features_out+i*dims);
        Graph r=g;
        Guided p{tactics,values,key,cap,proofs+cap*i};
        costs[i]=p.branch(r,a.move)?p.used:cap+1;
    }
    return menu.winner;
}
