// Public SQL migration. The student sees row-pair probes and one collision bit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
using U=uint64_t;
using W=uint32_t;
constexpr int D=20, T=32, R=16;
using Row=std::array<double,D>;

U mix(U x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}

int pop(U x) { return __builtin_popcountll(x); }
U pick(U s,U x) {
    int i=x%pop(s);
    while(i--) s&=s-1;
    return s&-s;
}

struct Layout {
    int n,m=0,len[12]={};
    U full,inside[2048]={};
    W fields[55],by_size[12][512];
    double free_p[56];
    Layout(int n,double rate):n(n) {
        for(int j=1;j<n;j++) for(int i=0;i<j;i++) fields[m++]=(1u<<i)|(1u<<j);
        full=(U(1)<<m)-1;
        for(int j=0;j<=m;j++) free_p[j]=std::pow(1-rate,j);
        for(W s=0;s<(1u<<n);s++) {
            for(int e=0;e<m;e++) if((s&fields[e])==fields[e]) inside[s]|=U(1)<<e;
            int k=pop(s);
            by_size[k][len[k]++]=s;
        }
    }
    W pair(U edge) const { return fields[__builtin_ctzll(edge)]; }
};

struct Pupil {
    U open,known=0,clause[T]={};
    int count=0;
    explicit Pupil(U all):open(all) {}

    // Preserve a minimal antichain of outstanding positive observations.
    void add(U set) {
        for(int i=0;i<count;i++) if((set&clause[i])==clause[i]) return;
        int k=0;
        for(int i=0;i<count;i++)
            if((set&clause[i])!=set) clause[k++]=clause[i];
        clause[k++]=set;
        count=k;
    }
    void teach(U probe,bool collision) {
        U set=probe&open;
        if(collision) add(set);
        else {
            open&=~set;
            auto prev=*this;
            count=0;
            for(int i=0;i<prev.count;i++) add(prev.clause[i]&open);
        }
        for(int i=0;i<count;i++) if(pop(clause[i])==1) known|=clause[i];
        open&=~known;
        int k=0;
        for(int i=0;i<count;i++) if(!(clause[i]&known)) clause[k++]=clause[i];
        count=k;
    }
    U complete(U key) const {
        U ans=known;
        while(true) {
            U pool=0;
            for(int i=0;i<count;i++) if(!(ans&clause[i])) pool|=clause[i];
            if(!pool) return ans;
            U best=0;
            int high=-1;
            for(U s=pool;s;s&=s-1) {
                U bit=s&-s;
                int v=0;
                for(int i=0;i<count;i++) v+=!!(bit&clause[i]) && !(ans&clause[i]);
                if(v>high) { high=v; best=bit; }
                else if(v==high) best|=bit;
            }
            ans|=pick(best,key);
            key=mix(key);
        }
    }
};

struct Menu {
    const Pupil &s;
    const Layout &l;
    U union_pos=0,small=0;
    W seen=0;
    int size[T];
    double inv[T];
    Menu(const Pupil &s,const Layout &l):s(s),l(l) {
        for(U v=s.known;v;v&=v-1) seen|=l.pair(v);
        for(int i=0;i<s.count;i++) {
            union_pos|=s.clause[i];
            size[i]=pop(s.clause[i]);
            inv[i]=1./size[i];
            if(!i || size[i]<pop(small)) small=s.clause[i];
        }
    }
    bool useful(U edges) const {
        if(!(edges&s.open) || (edges&s.known)) return false;
        for(int i=0;i<s.count;i++) if((edges&s.clause[i])==s.clause[i]) return false;
        return true;
    }
    W offer(U key,int j) const {
        if(j<2) return l.pair(pick(j==1 && small ? small : s.open,key));
        for(int trial=0;trial<6;trial++) {
            int k=3+key%(l.n-3);
            W a=l.by_size[k][(key>>16)%l.len[k]];
            if(useful(l.inside[a])) return a;
            key=mix(key);
        }
        return l.pair(pick(s.open,key));
    }
    Row cues(W fields,int left) const {
        U q=s.open&l.inside[fields];
        int a=pop(q),hit=0,single=0;
        double miss=1,split=0,frac=0,covers=0;
        for(int i=0;i<s.count;i++) {
            int h=pop(q&s.clause[i]);
            double t=h*inv[i];
            miss*=1-t;
            hit+=(h>0);
            single+=(h+1==size[i]);
            frac+=t;
            split=std::max(split,4*t*(1-t));
            if(h==a) covers=std::max(covers,1-t);
        }
        double p=miss*l.free_p[pop(q&~union_pos)];
        double n=pop(fields);
        return {4*p*(1-p),p,1./a,miss,split,frac/(1+s.count),p*single,(a==1)*(1-p),
                hit/(1.+s.count),covers,pop(fields&seen)/n,n/l.n,
                p*a/10.,pop(q&union_pos)/double(a),pop(s.open)/double(l.m),
                pop(s.known)/6.,s.count/6.,left/24.,small?1./pop(small):0.,1.};
    }
};

struct Rule {
    const double *coef;
    const int *terms;
    int width;
    double score(const Row &x) const {
        double z=0;
        for(int j=0;j<D;j++) z+=coef[j]*x[j];
        for(int j=0;j<width;j++) z+=coef[D+j]*x[terms[2*j]]*x[terms[2*j+1]];
        return z;
    }
};
}

// An incoming teacher controls the prefix. At cut, optionally intervene with
// a specified offer. Only the continuation rule changes the later curriculum.
extern "C" int study_keys(int n,int b,int horizon,int width,double rate,
                         const U *truth,const U *seed,const int *edits,
                         const int *terms,const double *prior,const double *post,
                         W *probes,U *record,double *snapshot) {
    Layout l(n,rate);
    Rule before{prior,terms,width},after{post,terms,width};
    for(int i=0;i<b;i++) {
        Pupil pupil(l.full);
        const int cut=edits[2*i],slot=edits[2*i+1];
        U secret=truth[i],key=seed[i];
        int step=0;
        for(;step<horizon && pupil.open;step++) {
            Menu menu(pupil,l);
            const Rule &policy=step<=cut ? before : after;
            U tape=mix(key+step);
            double best=-1e300;
            W proposal=0;
            int index=-1;
            for(int j=0;j<R;j++) {
                W trial=menu.offer(mix(tape+j),j);
                Row x=menu.cues(trial,horizon-step);
                double v=policy.score(x);
                if(step==cut) {
                    double *out=snapshot+(i*R+j)*(D+1);
                    std::copy(x.begin(),x.end(),out);
                    out[D]=trial;
                }
                if((step==cut && slot>=0) ? j==slot : v>best) {
                    best=v;
                    proposal=trial;
                    index=j;
                }
            }
            if(index<0 || !menu.useful(l.inside[proposal])) return 1;
            U query=l.inside[proposal];
            const bool collision=!!(secret&query);
            probes[i*horizon+step]=proposal+(W(collision)<<n);
            pupil.teach(query,collision);
            if((pupil.known&~secret) || (secret&~(pupil.open|pupil.known))) return 2;
            if(step==cut) record[5*i+4]=index+1;
        }
        record[5*i]=pupil.complete(mix(key+T));
        record[5*i+1]=pupil.known;
        record[5*i+2]=pupil.open;
        record[5*i+3]=step;
    }
    return 0;
}
