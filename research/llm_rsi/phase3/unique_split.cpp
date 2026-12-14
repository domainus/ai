// The existing pupil handles all outcomes. Only the test writer changes.
#include "unique.cpp"

namespace {
template<class Bits> int size_log(Bits x) {
    int n=0;
    for(--x;x;x>>=1) ++n;
    return n;
}
W endpoints(const Layout &l,U edges) {
    W out=0;
    for(;edges;edges&=edges-1) out|=l.pair(edges);
    return out;
}

// Order candidate pairs into nonincreasing stars by removing max-degree centers.
struct Stars {
    U groups[11]={};
    int n=0;
    void build(const Layout &l,U graph,U key) {
        n=0;
        while(graph) {
            int d[11]={};
            for(U e=graph;e;e&=e-1) {
                W v=l.pair(e);
                ++d[__builtin_ctz(v)];
                ++d[__builtin_ctz(v&(v-1))];
            }
            int largest=*std::max_element(d,d+l.n);
            W centers=0;
            for(int j=0;j<l.n;j++) if(d[j]==largest) centers|=1u<<j;
            W center=pick(centers,key);
            U rest=graph&l.inside[((1u<<l.n)-1)^center];
            groups[n++]=graph^rest;
            graph=rest;
            key=mix(key);
        }
    }

    int volume(U active) const {
        int result=0;
        for(int j=0;j<n;j++) if(U z=active&groups[j]) result+=1<<size_log(pop(z));
        return result;
    }

    W split(const Layout &l,U active,U key) const {
        int total=volume(active);
        int half=1<<(size_log(total)-1);
        int gap=pop(active)+1,weight=0;
        U left=0,right=0;
        for(int j=0;j<n;j++) {
            U block=groups[j]&active;
            if(!block) continue;
            if(block==active) {
                // Inside one star, no two remaining leaves form a possible pair.
                for(int i=0;i<pop(active)/2;i++) {
                    right|=pick(active^right,key);
                    key=mix(key);
                }
                break;
            }
            weight+=1<<size_log(pop(block));
            left|=block;
            if(weight>half) break;
            int v=std::abs(2*pop(left)-pop(active));
            if(total-weight<=half && v<gap) {
                gap=v;
                right=active^left;
            }
        }
        return endpoints(l,right);
    }
};

// Two controls drawing from every column subset or only the original 16 offers.
W query(const Menu &m,U key,bool all,int &count) {
    W best[2048];
    int high=-1000000,ties=0;
    int limit=all ? 1<<m.l.n : R;
    int a=pop(m.small);
    int goal=std::min(14,pop(m.s.open));
    for(int j=0;j<limit;j++) {
        W trial=all ? W(j) : m.offer(mix(key+j),j);
        U edges=m.l.inside[trial];
        if(all && !m.useful(edges)) continue;
        ++count;
        U q=edges&m.s.open;
        int v=-std::abs(2*pop(q)-goal);
        if(a) {
            int h=pop(q&m.small);
            v=8*h*(a-h)-a*a*pop(q&~m.small);
        }
        if(v>high) { high=v; ties=0; }
        if(v==high) best[ties++]=trial;
    }
    return ties ? best[mix(key+2048)%ties] : 0;
}
}

extern "C" int split_keys(int n,int b,int horizon,int method,const U *truth,const U *noise,
                          W *log,U *summary) {
    Layout l(n,.1);
    const bool code=method>=2,all=(method&1);
    for(int i=0;i<b;i++) {
        Pupil p(l.full);
        Stars plan;
        int seen=0,step=0,groups=0,splits=0,maxdepth=0,raw=0;
        for(;step<horizon && p.open;step++) {
            U k=mix(noise[i]+step);
            W fields;
            bool focus=code && p.count;
            if(focus) {
                if(p.count!=1) return 1;
                fields=plan.split(l,p.clause[0],k);
                ++splits;
                ++seen;
                ++raw;
            } else {
                fields=query(Menu(p,l),k,all,seen);
                raw+=all ? (1<<n) : R;
            }
            U edges=l.inside[fields];
            if(!Menu(p,l).useful(edges)) return 2;
            int depth=0;
            if(focus) {
                if((edges&p.open)&~p.clause[0]) return 3;
                depth=size_log(plan.volume(p.clause[0]));
            }
            bool failed=truth[i]&edges;
            log[i*horizon+step]=fields+(W(failed)<<n);
            p.teach(edges,failed);
            if(focus && p.count && size_log(plan.volume(p.clause[0]))>=depth) return 4;
            if(code && !focus && p.count) {
                plan.build(l,p.clause[0],k);
                maxdepth+=size_log(plan.volume(p.clause[0]));
                ++groups;
            }
        }
        U *row=summary+9*i;
        row[0]=p.complete(mix(noise[i]+T));
        row[1]=p.known;
        row[2]=p.open;
        row[3]=step;
        row[4]=seen;
        row[5]=groups;
        row[6]=splits;
        row[7]=maxdepth;
        row[8]=raw;
    }
    return 0;
}

// Exhaust a single known-positive focus for parity tests of the depth guarantee.
extern "C" int one_key(int n,int b,const U *active,const U *truth,const U *noise,
                       W *log,U *summary) {
    Layout l(n,.1);
    for(int i=0;i<b;i++) {
        Stars plan;
        U r=active[i];
        plan.build(l,r,noise[i]);
        summary[3*i]=plan.volume(r);
        int depth=0;
        while(pop(r)>1) {
            W s=plan.split(l,r,mix(noise[i]+depth));
            U cover=l.inside[s]&r;
            if(!cover || cover==r || depth>=7) return 1;
            bool failed=truth[i]&l.inside[s];
            log[i*7+depth]=s+(W(failed)<<n);
            r=failed ? cover : r^cover;
            if(!(r&truth[i])) return 2;
            ++depth;
        }
        summary[3*i+1]=depth;
        summary[3*i+2]=r;
    }
    return 0;
}
