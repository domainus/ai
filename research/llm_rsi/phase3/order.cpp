// A teacher can only affect continuation after the two assigned root edits.
#include "gap.cpp"

namespace {
struct Literal {int a,b,ctx;};
int context(const Roll &r,int a,int b,bool closes) {
    const Job &j=r.j;
    int t=r.time[b];
    const Frame &f=r.state[t];
    U room=reach(f.robot,f.free);
    int need=count(j.prior[a]&f.left);
    int status=need?1+std::min(need,2):!(j.options(f,room)&bit(a));
    const Frame &g=r.state[t+1];
    int change=1+sign(count(reach(g.robot,g.free))-count(room));
    int distance=dist(j.push[a].to,j.push[b].to);
    int delay=r.time[a]==64?2:(r.time[a]-t>3);
    int k=closes;
    k=4*k+status;
    k=3*k+change;
    k=3*k+(distance>1)+(distance>3);
    k=3*k+delay;
    k=2*k+(b+1==j.end[j.push[b].box]);
    k=2*k+bool(j.touches[j.push[b].to]&bit(a));
    return k;
}
struct Menu {
    Literal edit[MAX_EDITS];
    int len=0;
    explicit Menu(const Roll &run,bool strong) {
        Cut c=run.diagnose(strong);
        if(c.pivot<0) return;
        for(int d:{0,1}) for(U mask=d?c.earlier:c.later;mask;) {
            int e=take(mask), a=d?e:c.anchor, b=d?c.anchor:e;
            edit[len++]={a,b,context(run,a,b,d)};
        }
    }
    int select(const double *score,U key,int depth,int skip=-1) const {
        int best=-1;
        double high=-INFINITY;
        for(int i=0;i<len;i++) if(i!=skip) {
            auto [a,b,ctx]=edit[i];
            // Separate streams for depth, edge and attempt. No dependence
            // on the positions of competing literals in this clause.
            double z=(score?score[ctx]:0)+noise(key,4096*depth+64*a+b,0);
            if(z>high) {high=z; best=i;}
        }
        return best;
    }
};
struct Walk {
    const double *policy;
    bool strong;
    int depth;
    U key;
    uint8_t *word;
    int *stats;
    int16_t *log;
    void finish(Job &j,U tape,Literal change) {
        for(int k=1;k<=depth;k++) {
            auto [a,b,ctx]=change;
            log[3*(k-1)]=a; log[3*(k-1)+1]=b; log[3*(k-1)+2]=ctx;
            if(!install(j,a,b)) {stats[4]=1; return;}
            Roll r{j,tape};
            r.play(word);
            stats[1]++;
            stats[2]+=r.length;
            stats[3]+=r.choices;
            if(r.length==j.h) {stats[0]=k; return;}
            if(k==depth) return;
            Menu menu(r,strong);
            stats[5]+=menu.len;
            if(!menu.len) {stats[4]=1; return;}
            change=menu.edit[menu.select(policy,key,k)];
        }
    }
};
}
extern "C" int improve(int n,int strong,int depth,int branches,int teaching,
                       const U *raw,const U *tapes,const U *keys,const double *policy,
                       int16_t *roots,int *stats,uint8_t *words,int16_t *log) {
    for(int i=0;i<n;i++) {
        const U *row=raw+W*i;
        if(!shape_ok(row)) return i;
        Job base(row);
        if(!base.h || !base.minimal(base.root,false,base.prior)) return i;
        Roll start{base,tapes[i]};
        uint8_t temp[64];
        start.play(temp);
        if(start.length==base.h) return i;
        Menu root(start,strong);
        if(!root.len) return i;
        int16_t *names=roots+MAX_EDITS*i;
        for(int m=0;m<root.len;m++) names[m]=root.edit[m].ctx;
        int first=-1;
        for(int j=0;j<branches;j++) {
            int p=i*branches+j;
            int m=teaching?root.select(nullptr,keys[i*branches],0,first)
                          :root.select(policy,keys[p],0);
            if(m<0) {stats[6*p]=-1; continue;}
            first=m;
            Job job=base;
            Walk path{policy,bool(strong),depth,keys[p],words+64*p,stats+6*p,log+3*depth*p};
            path.stats[5]=root.len;
            path.finish(job,tapes[i],root.edit[m]);
        }
    }
    return -1;
}
