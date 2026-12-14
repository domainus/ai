// Six instrumented trials. The requested command is withheld from the writer.
#include "stream_posterior.cpp"
#include <cmath>

namespace {
constexpr int ROUNDS=6;
Device draw(const std::vector<Bank>& beliefs,Rng& rng) {
    Device model;
    for(size_t j=0;j<beliefs.size();++j) beliefs[j].draw(rng,model,j);
    return model;
}

struct School {
    int d,cap;
    std::vector<Bank> bank;
    std::vector<std::array<int,K>> seen;
    School(int depth,int width) : d(depth),cap(width),bank(d),seen(d+1) {}
    bool teach(const Tape& t,const std::vector<int>& z) {
        for(int j=0;j<d;++j) {
            bank[j].see(t,z,j);
            if(!bank[j].mass) return false;
        }
        for(size_t i=0;i<t.size();++i)
            for(int j=0;j<=z[i];++j) ++seen[j][t[i]];
        return true;
    }
    int target(int strategy,int round) const {
        switch(strategy) {
            case 0:return 0;                   // raw
            case 1:return d;                   // full
            case 2:return d/2;
            case 3:return (round+1)*d/ROUNDS;
        }
        int threshold=strategy==4?1:strategy==5?64:1024;
        for(int j=0;j<d;++j)
            if(strategy==4 ? bank[j].rows.size()>1 || ambiguous(bank[j].rows[0])
                           : bank[j].mass>threshold) return j;
        return d;
    }
    static bool ambiguous(const Row& r) {
        int a=0,b=0;
        for(int j=0;j<K;++j) {
            a+=r.weight(j,SET,HIGH)>0;
            b+=r.weight(j,CLEAR,LOW)>0;
        }
        for(int j=0;j<K;++j) if(__builtin_popcount(r.allow[j])>1 &&
            !(a==1 && r.weight(j,SET,HIGH)) && !(b==1 && r.weight(j,CLEAR,LOW)))
            return true;
        return false;
    }
    Tape ask(const Device& model,int stage,int pattern,Rng& rng) const {
        std::array<int,K> order;
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),rng);
        std::array<int,K> n=seen[stage];
        // A cyclic list of all ordered pairs, including equal ports.
        Tape cycle;
        for(int i=0;i<K;++i) {
            cycle.push_back(order[i]);
            for(int j=i+1;j<K;++j) {
                cycle.push_back(order[i]);
                cycle.push_back(order[j]);
            }
        }
        int offset=pick(rng,K*K);
        int goal=-1,num=0;
        U q=0;
        Tape t;
        while(int(t.size())<cap) {
            if(goal<0) {
                switch(pattern) {
                    case 0:goal=pick(rng,K);break;
                    case 1:goal=order[num%K];break;
                    case 2:goal=order[(num/2)%K];break;
                    case 3:goal=cycle[(offset+num)%(K*K)];break;
                    case 4:goal=*std::min_element(order.begin(),order.end(),
                            [&](int x,int y){return n[x]<n[y];});break;
                    default:goal=order[0];
                }
                ++num;
            }
            int x=route(model,q,goal,stage,order);
            t.push_back(x);
            if(model.action[x].step(q,d)>=stage) {
                ++n[x];
                goal=-1;
            }
        }
        return t;
    }
};


// Independent posterior replicas. For a given trajectory both hypotheses
// receive the first model's arrivals at each stage, even after a mismatch.
constexpr int OPTIONS=12, PAIRS=6, CUES=16;
using Vector=std::array<double,CUES>;
using Models=std::array<Device,PAIRS>;
struct Ideas {
    Tape choices[OPTIONS];
    Vector score[OPTIONS]={};
    static constexpr int ports[OPTIONS][2]={
        {0,3},{1,0},{1,3},{1,4},{2,0},{2,3},
        {3,0},{3,2},{4,3},{5,0},{6,0},{6,3}};
    void signals(const School& c,const Tape& tape,const Device& a,const Device& b,Vector& f) {
        U u=0,v=0,until=0,ever=0,initial=0,local[K]={},events[K]={};
        U all=(1u<<c.d)-1;
        int cover=0;
        for(int x:tape) {
            const Port &p=a.action[x],&q=b.action[x];
            U m=(p.on&~u)|(p.off&u);
            U alt=(q.on&~v)|(q.off&v);
            U active=(2*(m&-m)-1)&all;
            U diff=(m^alt)&active;
            initial|=diff&~until;
            until|=active;
            ever|=diff;
            local[x]|=diff;
            events[x]|=active;
            f[3]+=__builtin_popcount(diff);
            f[7]+=__builtin_popcount(active);
            if(!m) cover|=1<<x;
            u=(u|(p.up&active))&~(p.down&active);
            v=(v|(q.up&active))&~(q.down&active);
        }
        f[0]+=__builtin_popcount(ever);
        f[5]+=__builtin_popcount(initial);
        f[10]+=__builtin_popcount(cover);
        f[11]+=top(until);
        f[12]+=top(ever);
        for(int j=0;j<c.d;++j) {
            U bit=1u<<j;
            if(ever&bit) {
                f[1]+=j+1;
                f[2]+=c.d-j;
            }
        }
        for(int i=0;i<K;++i) {
            f[4]+=__builtin_popcount(local[i]);
            f[13]+=__builtin_popcount(events[i]);
            for(U t=events[i];t;t&=t-1) {
                int j=__builtin_ctz(t);
                int n=c.seen[j][i];
                f[6]+=1./(1+n);
                f[8]+=n==0;
                f[9]+=((local[i]>>j)&1)/(1.+n);
                f[14]+=j+1;
                f[15]+=c.d-j;
            }
        }
    }
    Ideas(const School& c,int r,Rng& rng) {
        Models p;
        for(auto& dev:p) dev=draw(c.bank,rng);
        for(int i=0;i<OPTIONS;++i) {
            auto& tape=choices[i];
            int place=c.target(ports[i][0],r);
            tape=c.ask(draw(c.bank,rng),place,ports[i][1],rng);
            for(int j=0;j<PAIRS;++j) signals(c,tape,p[j],p[(j+1)%PAIRS],score[i]);
        }
    }
    int select(const double* weights,int keep,Rng& rng) const {
        Vector avg={},norm={};
        for(auto& f:score) for(int j=0;j<CUES;++j) avg[j]+=f[j]/OPTIONS;
        for(auto& f:score) for(int j=0;j<CUES;++j) norm[j]+=std::pow(f[j]-avg[j],2)/OPTIONS;
        for(double& x:norm) x=1/std::sqrt(x+1.e-8);
        std::array<int,OPTIONS> order;
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),rng);
        auto rank=[&](int count,const double* coeff) {
            double value[OPTIONS]={};
            for(int i=0;i<OPTIONS;++i) for(int j=0;j<CUES;++j)
                value[i]+=(score[i][j]-avg[j])*norm[j]*coeff[j];
            std::stable_sort(order.begin(),order.begin()+count,
                             [&](int i,int k){return value[i]>value[k];});
        };
        rank(OPTIONS,weights);
        rank(keep,weights+CUES);
        return order.front();
    }
};

struct Audit {
    int64_t* counters;
    int* out;
    void tape(const Tape& word) {
        std::copy(word.begin(),word.end(),out);
        out+=word.size();
    }
};

int campaign(School& c,const Device& target,const int* programs,const uint64_t* keys,
             const double* rules,Audit& audit) {
    std::vector<int> z;
    for(int r=0;r<ROUNDS;++r) {
        Rng rng(keys[r]);
        int h=programs[2*r];
        Tape tape;
        if(h<0) {
            Ideas menu(c,r,rng);
            int k=h==-1 ? menu.select(rules+2*CUES*r,programs[2*r+1],rng) : -2-h;
            tape=menu.choices[k];
            h=-(k+1);
        } else {
            h=c.target(h,r);
            Device model=draw(c.bank,rng);
            tape=c.ask(model,h,programs[2*r+1],rng);
        }
        audit.tape(tape);
        listen(target,tape,c.d,z);
        if(!c.teach(tape,z)) return 1;
        int64_t* v=audit.counters+3*r;
        v[0]=h;
        v[1]=c.target(4,r);
        double bits=0;
        for(auto& b:c.bank) bits+=std::log2(196830./b.mass);
        v[2]=std::llround(1000*bits);
    }
    // No test transcript or writer code passes to the solver. Grade all
    // possible port requests after the last update, sharing BFS prefixes.
    Rng a(keys[ROUNDS]),b(keys[ROUNDS+1]);
    Device fitted=draw(c.bank,a);
    Device grade=draw(c.bank,b);
    int64_t* result=audit.counters+3*ROUNDS;
    std::array<int,K> order;
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),a);
    Plan search(c.d);
    search.queue.push_back(0);
    search.parent[0]=0;
    std::array<Tape,K> answers;
    int pending=K;
    for(size_t i=0;i<search.queue.size() && pending;++i) {
        ++search.nodes;
        U q=search.queue[i];
        for(int x:order) {
            U after=q;
            if(fitted.action[x].step(after,c.d)==c.d) {
                if(!answers[x].empty()) continue;
                Tape& t=answers[x];
                t.push_back(x);
                for(U j=q;j!=0;j=search.parent[j]) t.push_back(search.letter[j]);
                std::reverse(t.begin(),t.end());
                --pending;
            } else if(search.parent[after]<0) {
                search.parent[after]=q;
                search.letter[after]=x;
                search.queue.push_back(after);
            }
        }
    }
    if(pending) return 2;
    result[0]=search.nodes;
    for(int port=0;port<K;++port) {
        auto& sol=answers[port];
        result[1+port]=sol.size();
        if(int(sol.size())>c.cap) sol.resize(c.cap);
        std::copy(sol.begin(),sol.end(),audit.out+port*c.cap);
        result[1+K+port]=listen(fitted,sol,c.d,z)==port;
        result[1+2*K+port]=listen(grade,sol,c.d,z)==port;
        result[1+3*K+port]=listen(target,sol,c.d,z)==port;
    }
    return 0;
}
} // namespace

extern "C" int teach(int n,int d,int cap,const U* devices,
                     const uint64_t* keys,const int* programs,const double* rules,int64_t* counters,int* tapes) {
    if(n<1 || d<1 || d>MAXD || cap<1) return 1;
    for(int i=0;i<n;++i) {
        School c(d,cap);
        Audit audit{counters+(3*ROUNDS+1+4*K)*i,tapes+size_t(i)*(ROUNDS+K)*cap};
        int k=campaign(c,input(devices+4*K*i),programs,keys+i*(ROUNDS+2),rules,audit);
        if(k) return 1+k;
    }
    return 0;
}
