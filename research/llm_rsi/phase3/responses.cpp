// A transported rule has no state at birth. Only observations change its scores.
#include "implication.cpp"

namespace {
struct Lesson : Learner {
    int pair[limit*limit]={}, vertex[limit]={}, shape[4*6*6*6]={};
    const int *terms;
    int control;
    int *trace;
    int round=0;
    Stream stream;

    Lesson(const int *program, int kind, int *output, uint64_t key):
        terms(program),control(kind),trace(output),stream{key ^ 0x3d1a40f9ULL} {}

    template<size_t n>
    static int bucket(const std::array<int,n> &f) {
        int k=std::min(f[0],3);
        for(int i:{2,4,5}) k=6*k+std::min(f[i],5);
        return k;
    }

    int score(int a,int b,const std::array<int,features> &f) const override {
        return pair[limit*a+b]+vertex[a]+vertex[b]+shape[bucket(f)];
    }

    void write(const Offer &item, const Graph &graph, int where, int delta) {
        int a=item.move/limit,b=item.move%limit;
        switch(where) {
            case 0: pair[item.move]+=delta; break;
            case 1: vertex[a]+=delta;vertex[b]+=delta;break;
            case 2:
            case 3: {
                Mask cover=where==2 ? (graph.adj[a]&graph.adj[b]) : (graph.adj[a]|graph.adj[b]);
                for(Mask v=cover;v;v&=v-1) vertex[first(v)]+=delta;
                break;
            }
            case 4: shape[bucket(item.f)]+=delta;break;
        }
    }

    void update(const Alternatives &menu,const Intersection &facts) override {
        // Six diagnostic bits and one unconditional bit per attempted probe.
        int labels[width], distinct[width], count=0;
        for(int j=0;j<width;++j) {
            const auto &item=menu.items[j];
            bool first=true;
            for(int k=0;k<j;++k) if(menu.items[k].move==item.move) first=false;
            if(first) distinct[count++]=j;
            bool hit=facts.productive[j], closed=item.f[15] || item.f[16];
            bool left=item.f[10]>0,right=item.f[11]>1;
            labels[j]=1+(!hit<<1)+(hit<<2)+(closed<<3)+((hit && !closed)<<4)
                     +((!left && !right)<<5)+((left && right)<<6);
            *trace++=item.move;
            *trace++=labels[j];
        }
        ++round;
        if(control==3) return;
        int offset=control==2 && count>1 ? 1+int(stream.next()%(count-1)) : 0;
        for(int i=0;i<count;++i) {
            const auto &item=menu.items[distinct[i]];
            // Blind feedback records the attempted pair as a fruitless, unreduced probe.
            int mask=control==1 ? 35 : labels[distinct[(i+offset)%count]];
            if(control==4) mask=1;
            for(int k=0;k<7;++k) {
                const int *term=terms+3*k;
                if(term[2] && (mask & (1<<term[0]))) write(item,facts.g,term[1],term[2]);
            }
        }
    }
};
}

extern "C" int respond(int n,int m,const int *edges,const int *tactics,const int *w,int cap,
                       uint64_t key,const int *terms,int control,int *rows,int *stats,int *trace) {
    Graph g;
    if(!load(g,n,m,edges) || cap<1 || cap>96 || control<0 || control>4) return -1;
    for(int k=0;k<21;k+=3)
        if(terms[k]<0 || terms[k]>6 || terms[k+1]<0 || terms[k+1]>4 ||
           terms[k+2]<-256 || terms[k+2]>256) return -1;
    Lesson learner(terms,control,trace,key);
    Deduce d{tactics,w,2,cap,key,rows,stats,0,&learner};
    bool success=d.visit(g);
    return learner.round!=d.used ? -1 : success?d.used:cap+1;
}
