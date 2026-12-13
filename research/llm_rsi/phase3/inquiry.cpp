// Acquire one probe at a time. Query advice can never change the proof rule.
#include "links.cpp"
#include <vector>

namespace {
constexpr int structural=12, regions=12, routes=5, instr=8;
constexpr int header=structural+1;

struct Questioner : Graduate {
    const int *config, *tactics;
    uint64_t tie_key;
    Questioner(const int *program,int *trace,uint64_t key,const int *lookup,int *out,
               const int *instructions,const int *rules):
        Graduate(program,trace,key,lookup,true,out),config(instructions),tactics(rules),tie_key(key) {}
};

struct Proposal {
    int a,b,prior;
    Mask common;
    int64_t q[width];
};

struct Interactive : Links {
    const Questioner &actor;
    const int *rule;
    Selector sel;
    std::vector<Proposal> options;
    Mask zones[width][regions]={};
    Mask used[limit]={};
    Interactive(const Graph &g,bool both,bool single,const Bias *learner):
        Links(g,both,single),actor(*static_cast<const Questioner *>(learner)),
        rule(actor.config),sel(g) {}

    void prepare(Offer *original) {
        Mask ring[limit]={};
        for(Mask s=g.alive;s;s&=s-1) {
            int a=first(s);
            for(Mask t=g.adj[a];t;t&=t-1)
                if(g.adj[a]&g.adj[first(t)]) ring[a]|=bit(first(t));
        }
        for(Mask s=g.alive;s;s&=s-1) {
            int a=first(s);
            for(Mask t=(s&(s-1))&~g.adj[a];t;t&=t-1) {
                int b=first(t), move=limit*a+b;
                Mask common=g.adj[a]&g.adj[b];
                int x=count(common&ring[a]), y=count(common&ring[b]);
                bool trigger=x || y || (common&(common-1));
                bool keep=trigger;
                for(int k=0;k<width;k++) keep|=original[k].move==move;
                if(!keep) continue;
                auto f=sel.data(a,b);
                int z[]={int(trigger),f[0],f[1],f[2],f[3],f[4],f[5],f[6],
                         x+y,count(common&ring[a]&ring[b]),int(x&&y),f[7]};
                auto &p=options.emplace_back();
                p.a=a; p.b=b; p.common=common;
                int v=actor.score(a,b,f);
                for(int j=0;j<structural;++j) v+=rule[j]*z[j];
                p.prior=unit*v+actor.bonus(f);
                for(int i=0;i<width;++i) {
                    int total=0;
                    for(int j=0;j<features;j++) total+=actor.tactics[i*features+j]*f[j];
                    p.q[i]=total;
                }
            }
        }
    }

    void probe(int i,bool leading,int a,int b,const Graph &e,const Graph &q,int ec,int qc,
               int *ep,int *qp) override {
        Links::probe(i,leading,a,b,e,q,ec,qc,ep,qp);
        used[a]|=bit(b);
        auto &z=zones[i];
        z[0]=bit(a)|bit(b);                 // endpoints
        z[1]=g.adj[a]&g.adj[b];             // intersection
        z[2]=g.adj[a]|g.adj[b];             // union
        if(productive[i]) z[3]=z[0];
        else z[4]=z[0];
        if(ec==1 || qc==1) z[5]=z[0];
        Bits mine=flag(2*i)|flag(2*i+1);
        for(int j=0;j<size;++j) {
            int p=touched[j];
            if(p==limit*a+b) continue;
            auto m=log[p];
            if(!((m.equal|m.different)&mine)) continue;
            Mask ends=bit(p/limit)|bit(p%limit);
            z[6]|=ends;                     // any new relation
            if(m.equal&mine) z[7]|=ends;
            if(m.different&mine) z[8]|=ends;
            if(direct((m.equal|closed)&mine) || direct((m.different|closed)&mine))
                z[9]|=ends;                 // unconditional in this experiment
            if(m.equal && m.different) z[10]|=ends;
        }
        z[11]=z[6]&~z[9];
    }

    void revise(int i,Offer *offers) override {
        if(rule[0]==-1000) return; // parity with the frozen shortlist
        if(!i) prepare(offers);
        int score[limit]={}, pair_terms[instr]={}, common_terms[instr]={};
        Mask zone[instr]={};
        for(int k=0;k<instr;k++) {
            auto term=rule+header+3*k;
            int j=term[0], route=term[1], w=term[2];
            if(!w) continue;
            for(int l=0;l<i;l++) {
                Mask group=zones[l][j];
                zone[k]|=group;
                if(route==0) for(Mask s=group;s;s&=s-1) score[first(s)]+=w;
            }
            if(route==1) for(Mask s=zone[k];s;s&=s-1) score[first(s)]+=w;
            if(route==2) common_terms[k]=w;
            if(route==3) pair_terms[k]=w;
            if(route==4) {
                Mask near=0;
                for(Mask s=zone[k];s;s&=s-1) near|=g.adj[first(s)];
                for(Mask s=near;s;s&=s-1) score[first(s)]+=w;
            }
        }
        int64_t best=std::numeric_limits<int64_t>::min();
        int chosen=-1;
        uint64_t high=0;
        for(int j=0;j<int(options.size());++j) {
            const Proposal &p=options[j];
            int a=p.a,b=p.b;
            Stream tie{(actor.tie_key ^ uint64_t(limit*a+b)) + uint64_t(i)*0x9e3779b97f4a7c15ULL};
            uint64_t coin=tie.next();
            if(used[a]&bit(b)) continue;
            int64_t v=score[a]+score[b]+rule[structural]*p.q[i];
            Mask ends=bit(a)|bit(b);
            for(int k=0;k<instr;++k) {
                if(common_terms[k]) v+=common_terms[k]*count(zone[k]&p.common);
                if(pair_terms[k] && (zone[k]&ends)==ends) v+=pair_terms[k];
            }
            int64_t value=p.prior+unit*v;
            if(value>best || (value==best && coin>high)) {
                best=value; high=coin; chosen=j;
            }
        }
        if(chosen<0) return;
        const auto &p=options[chosen];
        offers[i].move=limit*p.a+p.b;
        auto f=sel.data(p.a,p.b);
        std::copy(f.begin(),f.end(),offers[i].f.begin());
    }
};
}

extern "C" int inquire(int n,int m,const int *edges,const int *tactics,const int *w,int cap,
                       uint64_t key,const int *program,const int *lookup,int mode,
                       int *rows,int *stats,int *trace,int *shortlist) {
    Graph g;
    if(!load(g,n,m,edges) || mode!=5 || cap<1 || cap>96) return -1;
    const int *config=lookup+terms_count*stride;
    for(int k=0;k<header;k++)
        if((k || config[0]!=-1000) && (config[k]<-32 || config[k]>32)) return -1;
    for(int k=0;k<instr;k++) {
        const int *p=config+header+3*k;
        if(p[0]<0 || p[0]>=regions || p[1]<0 || p[1]>=routes || p[2]<-256 || p[2]>256) return -1;
    }
    for(int i=0;i<terms_count;i++) {
        const int *p=lookup+stride*i;
        if(p[0]<0 || p[0]>=features || p[1]<0 || p[1]>=features) return -1;
        for(int j=2;j<stride;j++) if(p[j]<-32768 || p[j]>32768) return -1;
    }
    std::fill_n(shortlist,width*width,-1);
    Questioner learner(program,trace,key,lookup,shortlist,config,tactics);
    ProofSearch<Interactive> d{tactics,w,5,cap,key,rows,stats,0,&learner};
    bool success=d.visit(g);
    return learner.round!=d.used ? -1 : success?d.used:cap+1;
}
