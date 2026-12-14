// Invert an arbitrary permutation and compare network. A gate's four bits
// are the permitted pairs 00, 01, 10, 11. Each wire joins at most two gates.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace preimage {
constexpr int ones[4]={12,10,8,14};
constexpr int bit(int j,int b) {return b ? ones[j&3] : 15^ones[j&3];}
constexpr bool free_port(int m,int j) {return (m&ones[j&3]) && (m&~ones[j&3]);}

struct Job {
    int n,d,gates;
    std::vector<int> mate;
    const int *perm;
    std::vector<double> prior;
    void forward() {
        prior.resize(2*gates);
        for(int i=0;i<2*gates;i+=2) {
            int t=(i/n-1)*n;
            double p=t<0?.5:prior[t+perm[i]],q=t<0?.5:prior[t+perm[i+1]];
            prior[i]=p*q;
            prior[i+1]=p+q-p*q;
        }
    }
    Job(int n,int d,const int *w):n(n),d(d),gates(n*d/2),mate(4*gates,-1),perm(w) {
        for(int i=n;i<n*d;++i) {
            int j=(i/n-1)*n+w[i];
            int a=i/2*4+i%2,b=j/2*4+2+j%2;
            mate[a]=b;
            mate[b]=a;
        }
    }
};

struct Change {int g,before;};
struct Search {
    const Job &job;
    std::mt19937_64 rng;
    std::vector<int> mask;
    std::vector<Change> trail;
    std::vector<std::pair<int,int>> queue;
    int64_t calls=0,reads=0,backs=0,peak=0;
    Search(const Job &j,uint64_t key):job(j),rng(key),mask(j.gates,15) {}

    bool impose(int port,int value) {
        queue.clear();
        queue.emplace_back(port,value);
        while(!queue.empty()) {
            auto [j,b]=queue.back();
            queue.pop_back();
            ++reads;
            int g=j/4,m=mask[g],h=m&bit(j,b);
            if(h==m) continue;
            if(!h) return false;
            trail.push_back({g,m});
            mask[g]=h;
            for(int k=4*g;k<4*g+4;++k) {
                int l=job.mate[k];
                if(l>=0 && free_port(m,k) && !free_port(h,k))
                    queue.emplace_back(l,(h&ones[k&3])!=0);
            }
        }
        return true;
    }
    bool start(const int *y) {
        for(int i=0;i<job.n;++i)
            if(!impose(4*(job.gates-job.n/2+i/2)+2+i%2,y[i])) return false;
        return true;
    }
    void restore(size_t length) {
        while(trail.size()>length) {
            auto [g,m]=trail.back();
            mask[g]=m;
            trail.pop_back();
        }
    }
    // Late picks the last unresolved level. Tight prefers constrained neighbors.
    int pivot(int order) {
        int best=-1,port=-1,count=0;
        for(int u=job.d-2;u>=0;--u) {
            int t=order==3?job.d-2-u:u;
            for(int i=0;i<job.n;++i) {
                int j=4*(t*job.n/2+i/2)+2+i%2;
                if(!free_port(mask[j/4],j)) continue;
                int v=0;
                if(order==4) v=int(1e6*std::abs(job.prior[t*job.n+i]-.5));
                if(order==1) v=8-__builtin_popcount(mask[j/4])
                                 -__builtin_popcount(mask[job.mate[j]/4]);
                if(v>best) {count=0;best=v;}
                if(v==best && rng()%++count==0) port=j;
            }
            if((order==0 || order==3) && port!=-1) break;
        }
        return port;
    }
    // -1 for timeout, 0 for a closed subtree, 1 for a verified assignment.
    int solve(int limit,int order,int rule,int depth=0) {
        peak=std::max<int64_t>(peak,depth);
        int j=pivot(order);
        if(j==-1) return 1;
        size_t saved=trail.size();
        int first=rule==0 ? rng()%2 : j%2;
        if(rule>=2) {
            int a=j/4*2+j%2;
            double p=job.prior[a];
            int k=job.mate[j]^1,other=job.mate[k];
            if(order==0 && mask[k/4]==6) {
                double q=job.prior[other/4*2+other%2];
                if(p!=q) p=p*(1-q)/(p*(1-q)+q*(1-p));
                else p=.5;
            }
            if(rule==2) first=p==.5?rng()%2:p>.5;
            else first=std::generate_canonical<double,53>(rng)<p;
        }
        for(int a=0;a<2;++a) {
            if(calls==limit) return -1;
            ++calls;
            if(impose(j,first^a)) {
                int v=solve(limit,order,rule,depth+1);
                if(v) return v;
            }
            restore(saved);
            ++backs;
        }
        return 0;
    }
    void write(int *x) const {
        for(int i=0;i<job.n;++i)
            x[job.perm[i]]=(mask[i/2]&ones[2+i%2])!=0;
    }
};
}

extern "C" void inverse(int n,int d,const int *w,const int *y,int runs,
    const uint64_t *keys,int limit,int order,int rule,int *x,int64_t *c) {
    preimage::Job job(n,d,w);
    if(rule>=2 || order==4) job.forward();
    for(int t=0;t<runs;++t) {
        preimage::Search s(job,keys[t]);
        int status=s.start(y) ? s.solve(limit,order,rule) : 0;
        if(status==1) s.write(x+n*t);
        c[0]=status;
        c[1]=s.calls;
        c[2]=s.reads;
        c[3]=s.backs;
        c[4]=s.peak;
        c+=5;
    }
}
