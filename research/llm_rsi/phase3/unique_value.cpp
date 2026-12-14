// Counterfactual continuation value for querying one unresolved group at a time.
#include "unique_orbit.cpp"

namespace {
using Cost=int64_t;
struct State {
    int left,cert,open,group;

    int limit() const { return group ? group-1 : open; }

    State child(int s,bool positive) const {
        int m=positive ? s : group ? group-s : 0;
        return {left-1,cert+(m==1),open-(positive ? 0 : s)-(m==1),m==1 ? 0 : m};
    }

    int answer() const { return cert+(group>0); }
    int guess() const {
        return group ? group/2 : std::min(7,(open+1)/2);
    }
};

struct Values {
    const Cost *value;
    int w;

    int index(State s) const {
        return ((s.left*(LIMIT+1)+s.cert)*w+s.open)*w+s.group;
    }
    Cost operator()(State s) const {
        return s.answer()>LIMIT ? 0 : value[index(s)];
    }
    Cost split(State x,int s) const {
        return (*this)(x.child(s,false))+(*this)(x.child(s,true));
    }
};

struct SizePolicy {
    const Layout &l;
    const Values v;
    const int method=-1;
    const int tie;
    const int width;

    W operator()(const Pupil &p,const Stars &,U key,int left) const {
        State x{left,pop(p.known),pop(p.open),p.count ? pop(p.clause[0]) : 0};
        Cost price[56]={};
        for(int s=1;s<=x.limit();s++) price[s]=v.split(x,s);
        Cost hi=-1;
        int secondary=-1000,ties=0;
        W winner[2048];
        const U active=x.group ? p.clause[0] : p.open;
        auto record=[&](W f) {
            U e=l.inside[f];
            if(e&p.known) return;
            int s=pop(e&active);
            if(!s || s>x.limit()) return;
            int z=tie==1 ? -s : tie==2 ? s : -std::abs(2*s-(x.group ? x.group : std::min(14,x.open)));
            if(price[s]<hi || (price[s]==hi && z<secondary)) return;
            if(price[s]>hi || z>secondary) {
                hi=price[s];
                secondary=z;
                ties=0;
            }
            winner[ties++]=f;
        };
        if(!x.group && width) {
            Menu m(p,l);
            for(int i=0;i<width;i++) record(m.offer(mix(key+i),i));
        } else {
            W pool=endpoints(l,active);
            for(W f=pool;f;f=(f-1)&pool) record(f);
        }
        return ties ? winner[mix(key+2048)%ties] : 0;
    }
};
}

// Exactly one backward sweep. An incoming policy can be fixed or improved.
extern "C" void counts(int pairs,int horizon,const Cost *pay,const ID *prior,
                       Cost *value,ID *choices,Cost *work) {
    Values v{value,pairs+1};
    for(int t=0;t<=horizon;t++) for(int j=0;j<=LIMIT;j++)
    for(int o=0;o<=pairs-j;o++) for(int m=0;m<=o;m++) {
        State x{t,j,o,m};
        if(m==1 || x.answer()>LIMIT) continue;
        int pos=v.index(x);
        if(t==0 || o==0) {
            value[pos]=pay[x.answer()];
            continue;
        }
        int old=prior[pos];
        Cost best=-1;
        int win=0;
        for(int s=1;s<=x.limit();s++) {
            if(old && old!=s) continue;
            Cost z=v.split(x,s);
            ++work[0];
            if(z>best || (z==best && std::abs(s-x.guess())<std::abs(win-x.guess()))) {
                best=z;
                win=s;
            }
        }
        value[pos]=best;
        choices[pos]=win;
    }
}

extern "C" void improve(int pairs,int horizon,const Cost *value,const ID *old,
                        ID *updated,Cost *work) {
    Values v{value,pairs+1};
    for(int t=1;t<=horizon;t++) for(int j=0;j<=LIMIT;j++)
    for(int o=1;o<=pairs-j;o++) for(int m=0;m<=o;m++) {
        State x{t,j,o,m};
        if(m==1 || x.answer()>LIMIT) continue;
        int pos=v.index(x);
        int win=old[pos] ? old[pos] : x.guess();
        if(old[pos]) {
            Cost best=v(x);
            for(int s=1;s<=x.limit();s++) {
                Cost z=v.split(x,s);
                ++work[0];
                if(z>best) { best=z; win=s; }
            }
        }
        updated[pos]=win;
    }
}

extern "C" int deploy_size(int n,int b,int t,int tie,int width,const Cost *v,
                           const U *truth,const U *tape,W *log,U *results) {
    Layout l(n,.1);
    SizePolicy plan{l,Values{v,l.m+1},-1,tie,width};
    for(int i=0;i<b;i++) {
        Pupil p(l.full);
        int step=0;
        for(;step<t && p.open;step++) {
            W f=plan(p,Stars{},mix(tape[i]+step),t-step);
            if(!f || !Menu(p,l).useful(l.inside[f])) return 1;
            bool hit=l.inside[f]&truth[i];
            log[t*i+step]=f+(W(hit)<<n);
            p.teach(l.inside[f],hit);
            if(p.count>1) return 2;
        }
        results[4*i]=p.complete(mix(tape[i]+T));
        results[4*i+1]=p.known;
        results[4*i+2]=p.open;
        results[4*i+3]=step;
    }
    return 0;
}

extern "C" int size_census(int n,int t,int tie,int width,U tape,const Cost *value,
                           const ID *classes,U *hist,U *stats) {
    Layout l(n,.1);
    Index ix(l.m);
    SizePolicy plan{l,Values{value,l.m+1},-1,tie,width};
    Census<SizePolicy> c{l,ix,plan,classes,tape,t,hist,stats};
    return c.visit(Pupil(l.full),Stars{},0) ? 0 : 1;
}
