// Score candidates before buying either fork. All arms see the same eight per slot.
#include "responses.cpp"

namespace {
constexpr int terms_count=6, bins=8, stride=2+bins*bins, unit=128;

struct Candidate {
    int move, value;
    uint64_t coin;
    bool better(const Candidate &x) const {
        return value>x.value || (value==x.value && coin>x.coin);
    }
};

struct List {
    int n=0;
    Candidate top[width];

    void insert(Candidate value) {
        if(n==width && !value.better(top[width-1])) return;
        int pos=n<width ? n++ : width-1;
        while(pos>0 && value.better(top[pos-1])) {
            top[pos]=top[pos-1];
            --pos;
        }
        top[pos]=value;
    }
};

struct Graduate : Lesson {
    const int *lookup;
    bool distinct;
    int *first_round;
    Graduate(const int *program, int *tape, uint64_t key, const int *tables, bool unique, int *out):
        Lesson(program,0,tape,key),lookup(tables),distinct(unique),first_round(out) {}

    int bonus(const std::array<int,features> &x) const {
        int total=0;
        for(int k=0;k<terms_count;k++) {
            const int *p=lookup+stride*k;
            int a=std::min(x[p[0]],bins-1), b=std::min(x[p[1]],bins-1);
            total+=p[2+a*bins+b];
        }
        return total;
    }

    bool nominate(const Graph &g,const int *rules,uint64_t key,Offer *items) const override {
        Selector sel(g);
        List lists[width];
        for(Mask s=g.alive;s;s&=s-1) {
            int a=first(s);
            for(Mask t=(s&(s-1))&~g.adj[a];t;t&=t-1) {
                int b=first(t), move=limit*a+b;
                auto x=sel.data(a,b);
                int prior=score(a,b,x);
                Stream rng{key ^ uint64_t(move)};
                for(int i=0;i<width;i++) {
                    int value=prior;
                    for(int j=0;j<features;j++) value+=rules[i*features+j]*x[j];
                    lists[i].insert({move,value,rng.next()});
                }
            }
        }
        for(int i=0;i<width;++i) {
            int best=std::numeric_limits<int>::min();
            bool fresh=false;
            for(int j=0;j<lists[i].n;j++) {
                const Candidate &c=lists[i].top[j];
                int move=c.move;
                if(!round) first_round[width*i+j]=move;
                auto x=sel.data(move/limit,move%limit);
                int value=unit*c.value+bonus(x);
                bool next=true;
                if(distinct) for(int l=0;l<i;l++) next&=items[l].move!=move;
                // Ties preserve unmodified nomination order. Exhausted slots may repeat.
                if((next && !fresh) || (next==fresh && value>best)) {
                    best=value;
                    fresh=next;
                    items[i].move=move;
                    std::copy(x.begin(),x.end(),items[i].f.begin());
                }
            }
        }
        return true;
    }
};
}

extern "C" int graduate(int n,int m,const int *edges,const int *tactics,const int *w,int cap,
                        uint64_t key,const int *program,const int *lookup,int distinct,int *rows,
                        int *stats,int *trace,int *shortlist) {
    Graph g;
    if(!load(g,n,m,edges) || cap<1 || cap>96 || (distinct!=0 && distinct!=1)) return -1;
    for(int i=0;i<21;i+=3)
        if(program[i]<0 || program[i]>6 || program[i+1]<0 || program[i+1]>4 ||
           program[i+2]<-256 || program[i+2]>256) return -1;
    for(int i=0;i<terms_count;i++) {
        const int *p=lookup+stride*i;
        if(p[0]<0 || p[0]>=features || p[1]<0 || p[1]>=features) return -1;
        for(int j=2;j<stride;j++) if(p[j]<-32768 || p[j]>32768) return -1;
    }
    std::fill_n(shortlist,width*width,-1);
    Graduate learner(program,trace,key,lookup,distinct,shortlist);
    Deduce d{tactics,w,2,cap,key,rows,stats,0,&learner};
    bool success=d.visit(g);
    return learner.round!=d.used ? -1 : success?d.used:cap+1;
}
