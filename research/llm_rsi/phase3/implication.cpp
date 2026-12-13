// Shared menu and branch normalizer. Record parent maps only for the deduction arms.
#include "branch.cpp"

namespace {
struct Intersection : Observer {
    const Graph &g;
    bool full, winner_only;
    Mask same[limit]={}, different[limit]={};
    bool productive[width]={};
    int forced=0, shared=0;
    bool done=false;

    Intersection(const Graph &state, bool both, bool single=false, const Bias * = nullptr):
        g(state),full(both),winner_only(single) {}

    static int relation(const Graph &h, int u, int v) {
        if(!(h.alive&bit(u)) || !(h.alive&bit(v))) return 0;
        if(u==v) return 1;
        return (h.adj[u]&bit(v)) ? -1 : 0;
    }

    void add(int a,int b,int rel,int &counted) {
        Mask &mask=(rel>0?same:different)[a];
        counted+=!(mask&bit(b));
        mask|=bit(b);
    }

    void probe(int slot, bool leading, int a,int b,const Graph &e,const Graph &q,int ec,int qc,
               int *ep,int *qp) override {
        if(winner_only) {
            if(!leading) return;
            // Replace the provisional leader. No child is evaluated twice.
            std::fill_n(same,limit,0);
            std::fill_n(different,limit,0);
            forced=shared=0;
            done=false;
        }
        productive[slot]=ec==1 || qc==1;
        if(ec==1 && qc==1) {done=true;return;}
        if(ec==1 || qc==1) {
            add(a,b,ec==1?1:-1,forced);
            return;
        }
        if(!full) return;
        // Representatives always decrease. Without a merge the edge child has
        // no new fact except the edge itself, which the other child equates.
        bool any=false;
        for(Mask s=g.alive;s;s&=s-1) {
            int i=first(s);
            any|=ep[i]!=i;
            ep[i]=ep[ep[i]];
            qp[i]=qp[qp[i]];
        }
        if(!any) return;
        for(Mask s=g.alive;s;s&=s-1) {
            int i=first(s);
            for(Mask t=(s&(s-1))&~g.adj[i];t;t&=t-1) {
                int j=first(t);
                int rel=relation(e,ep[i],ep[j]);
                if(rel && rel==relation(q,qp[i],qp[j])) {
                    productive[slot]=true;
                    add(i,j,rel,shared);
                }
            }
        }
    }

    void finish(int) {}

    bool combine(Graph &out) const {
        for(Mask s=out.alive;s;s&=s-1) {
            int i=first(s);
            for(Mask t=different[i];t;t&=t-1) out.add(i,first(t));
        }
        int parent[limit];
        for(int i=0;i<limit;++i) parent[i]=i;
        for(Mask s=out.alive;s;s&=s-1) {
            int i=first(s),a=i;
            while(parent[a]!=a) a=parent[a];
            for(Mask t=same[i];t;t&=t-1) {
                int b=first(t);
                while(parent[b]!=b) b=parent[b];
                if(a==b) continue;
                if(out.adj[a]&bit(b)) return true;
                if(a>b) std::swap(a,b);
                parent[b]=a;
                out.merge(a,b);
            }
        }
        return false;
    }
};

struct Learner : Bias {
    virtual void update(const Alternatives &menu,const Intersection &facts)=0;
};

template<class Evidence>
struct ProofSearch {
    const int *tactics,*w;
    int mode,cap;
    uint64_t key;
    int *rows,*stats;
    int used=0;
    Learner *learner=nullptr;

    // -2 = refuted. -1 = more facts. Otherwise return the branching move.
    int step(Graph &g) {
        Evidence facts(g,mode>=2,mode==3,learner);
        Alternatives menu(g,tactics,w,key,mode?&facts:nullptr,learner);
        facts.finish(mode);
        if(learner) learner->update(menu,facts);
        int *row=rows+(width+1)*used++;
        for(int i=0;i<width;++i) row[i+1]=menu.items[i].move;
        if(mode && (facts.done || facts.forced || facts.shared)) {
            row[0]=mode>=4 ? width+mode-2 : width+(mode>=2);
            if(mode==3) std::fill_n(row+1,width,menu.items[menu.winner].move);
            if(facts.done) {++stats[0];return -2;}
            stats[1]+=facts.forced;
            stats[2]+=facts.shared;
            ++stats[3];
            return facts.combine(g)?-2:-1;
        }
        ++stats[4];
        row[0]=menu.winner;
        return menu.items[menu.winner].move;
    }

    bool visit(Graph &g) {
        for(;;) {
            int status=g.close();
            if(status) return status==1;
            if(used>=cap) return false;
            int move=step(g);
            if(move==-2) return true;
            if(move==-1) continue;
            Graph equal=g;
            equal.merge(move/limit,move%limit);
            g.add(move/limit,move%limit);
            return visit(g) && visit(equal);
        }
    }
};
using Deduce=ProofSearch<Intersection>;
}

extern "C" int agree(int n,int m,const int *edges,const int *tactics,const int *w,
                     int cap,uint64_t key,int mode,int *rows,int *stats) {
    Graph g;
    if(!load(g,n,m,edges) || mode<0 || mode>3 || cap<1 || cap>96) return -1;
    Deduce d{tactics,w,mode,cap,key,rows,stats};
    return d.visit(g)?d.used:cap+1;
}
