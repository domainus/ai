// Public test generation for a cascade. No latch states enter inference.
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace {
using U = uint32_t;
using Rng = std::mt19937_64;
using Tape = std::vector<int>;
constexpr int K=6, MAXD=18;
constexpr U HOLD=0, SET=1, CLEAR=2;
constexpr U ALL=1, HIGH=2, LOW=4;
int pick(Rng& rng,int count) {
    return std::uniform_int_distribution<int>(0,count-1)(rng);
}

struct Port {
    U up=0,down=0,on=0,off=0;
    int step(U& q,int depth) const {
        U stop=(on&~q)|(off&q);
        U active=2*(stop&-stop)-1;
        q=(q|(up&active))&~(down&active);
        return stop ? __builtin_ctz(stop) : depth;
    }
};
struct Device {
    Port action[K];
    void put(int j,int x,U w,U test) {
        Port& t=action[x];
        if(w==SET) t.up |= 1u<<j;
        if(w==CLEAR) t.down |= 1u<<j;
        if(test==HIGH) t.on |= 1u<<j;
        if(test==LOW) t.off |= 1u<<j;
    }
};

struct Row {
    uint8_t write[K],allow[K];
    int total;
    int weight(int x,U type,U gate) const {
        return (write[x]==type && (allow[x]&gate)) ? 6/__builtin_popcount(allow[x]) : 0;
    }
    void count() {
        int a=0,b=0,n=1;
        for(int x=0;x<K;++x) {
            n*=__builtin_popcount(allow[x]);
            a+=weight(x,SET,HIGH);
            b+=weight(x,CLEAR,LOW);
        }
        total=n*a*b/36;
    }
    int anchor(Rng& rng,U w,U gate) const {
        int n=0;
        for(int x=0;x<K;++x) n+=weight(x,w,gate);
        int r=pick(rng,n);
        for(int x=0;x<K;++x) if((r-=weight(x,w,gate))<0) return x;
        return -1;
    }
    void sample(Rng& rng,Device& dev,int j) const {
        int a=anchor(rng,SET,HIGH),b=anchor(rng,CLEAR,LOW);
        for(int x=0;x<K;++x) {
            U f=allow[x];
            int r=pick(rng,__builtin_popcount(f));
            while(r-->0) f&=f-1;
            dev.put(j,x,write[x],x==a?HIGH:x==b?LOW:f&-f);
        }
    }
};
const std::vector<Row> prior=[]{
    std::vector<Row> v;
    for(int k=0;k<729;++k) {
        Row r;
        int digits=k;
        for(int x=0;x<K;++x) {
            r.write[x]=digits%3;
            digits/=3;
            r.allow[x]=ALL|HIGH|LOW;
        }
        r.count();
        if(r.total) v.push_back(r);
    }
    return v;
}();

struct Bank {
    std::vector<Row> rows=prior;
    int mass=196830; // ordered anchors and four independent roles
    void see(const Tape& tape,const std::vector<int>& depths,int j) {
        if(std::none_of(depths.begin(),depths.end(),[=](int z){return z>=j;})) return;
        int n=0;
        mass=0;
        for(Row r:rows) {
            bool q=false,ok=true;
            for(size_t i=0;i<tape.size();++i) {
                if(depths[i]<j) continue;
                int x=tape[i];
                r.allow[x] &= depths[i]>j ? ALL|(q?HIGH:LOW) : q?LOW:HIGH;
                if(!r.allow[x]) { ok=false;break; }
                if(r.write[x]) q=(r.write[x]==SET);
            }
            if(!ok) continue;
            r.count();
            if(r.total) {
                rows[n++]=r;
                mass+=r.total;
            }
        }
        rows.resize(n);
    }
    void draw(Rng& rng,Device& dev,int j) const {
        int t=pick(rng,mass);
        for(auto& r:rows) if((t-=r.total)<0) {
            r.sample(rng,dev,j);
            return;
        }
    }
};

struct Plan {
    std::vector<int> parent,letter;
    std::vector<U> queue;
    int64_t nodes=0;
    explicit Plan(int d) : parent(1<<d,-1),letter(1<<d) {}
    Tape shortest(const Device& dev,int d,int goal,Rng& rng) {
        std::array<int,K> order;
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),rng);
        for(U t:queue) parent[t]=-1;
        queue.clear();
        parent[0]=0;
        queue.push_back(0);
        for(size_t i=0;i<queue.size();++i) {
            ++nodes;
            U q=queue[i];
            for(int x:order) {
                U after=q;
                if(dev.action[x].step(after,d)==d) {
                    if(x!=goal) continue;
                    Tape ans={x};
                    while(q!=0) {
                        ans.push_back(letter[q]);
                        q=parent[q];
                    }
                    std::reverse(ans.begin(),ans.end());
                    return ans;
                }
                if(parent[after]<0) {
                    parent[after]=q;
                    letter[after]=x;
                    queue.push_back(after);
                }
            }
        }
        return {};
    }
};

// Write the desired output at level d. Before the highest closed gate,
// prepare a silent state change. The next subgoal is strictly shallower.
int top(U z) { return z ? 32-__builtin_clz(z) : 0; }
U blocked(const Port& p,U q,int d) {
    return ((p.on&~q)|(p.off&q))&((1u<<d)-1);
}
int route(const Device& dev,U q,int x,int d,const std::array<int,K>& order) {
    int z;
    while((z=top(blocked(dev.action[x],q,d)))) {
        d=z-1;
        U mask=1u<<d;
        int best=d+1;
        for(int i:order) {
            auto& p=dev.action[i];
            U anchors=(q&mask)?(p.off&p.down):(p.on&p.up);
            if(!(anchors&mask)) continue;
            int cost=top(blocked(p,q,d));
            if(cost<best) {
                x=i;
                best=cost;
            }
        }
    }
    return x;
}
Tape drive(const Device& dev,int d,int goal,int cap,Rng& rng,bool more) {
    std::array<int,K> order;
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),rng);
    Tape t;
    U q=0;
    for(int i=0;i<cap;++i) {
        int x=route(dev,q,goal,d,order);
        t.push_back(x);
        if(dev.action[x].step(q,d)==d) {
            if(!more) break;
            goal=pick(rng,K);
        }
    }
    return t;
}

Device input(const U* a) {
    Device dev;
    for(Port& p:dev.action) {
        p={a[0],a[1],a[2],a[3]};
        a+=4;
    }
    return dev;
}
int listen(const Device& dev,const Tape& tape,int d,std::vector<int>& depths) {
    U q=0;
    int first=-1;
    depths.clear();
    for(int x:tape) {
        int z=dev.action[x].step(q,d);
        depths.push_back(z);
        if(z==d && first<0) first=x;
    }
    return first;
}
struct Lab {
    int d,cap,goal;
    Plan search;
    std::vector<Bank> knowledge;
    Rng rng;
    Lab(int depth,int width,int port,uint64_t key) :
        d(depth),cap(width),goal(port),search(d),knowledge(d),rng(key) {}
    Tape sample(int method) {
        Device hypothesis;
        for(int j=0;j<d;++j) knowledge[j].draw(rng,hypothesis,j);
        if(method>=5) return drive(hypothesis,d,goal,cap,rng,method==6);
        return search.shortest(hypothesis,d,goal,rng);
    }
    bool learn(const Tape& t,const std::vector<int>& levels) {
        for(int j=0;j<d;++j) {
            knowledge[j].see(t,levels,j);
            if(!knowledge[j].mass) return false;
        }
        return true;
    }
    Tape choose(int method,int round) {
        Tape t;
        if(method==0 || (method==1 && round>0) || method>=5) {
            t=sample(method);
            if(t.empty()) return t;
            if(int(t.size())>cap) t.resize(cap);
        }
        while(int(t.size())<cap) {
            int j=t.size();
            bool target=method==2 ? pick(rng,5)<2 :
                        method==3 ? j%3<2 : method==4 ? true : false;
            int x=method==3 ? pick(rng,K-1) : pick(rng,K);
            if(method==3 && x>=goal) ++x;
            t.push_back(target?goal:x);
        }
        return t;
    }
};
} // namespace

extern "C" int filters(int n,int d,int cap,int probes,int method,
                       const U* masks,const int* goals,const uint64_t* keys,
                       int* when,int64_t* cost,int* words) {
    if(d<1 || d>MAXD || cap<1 || n<1 || probes<1 || method<0 || method>6) return 1;
    for(int i=0;i<n;++i) {
        Device dev=input(masks+4*K*i);
        Lab lab(d,cap,goals[i],keys[i]);
        std::vector<int> levels;
        when[i]=0;
        for(int r=0;r<probes;++r) {
            Tape t=lab.choose(method,r);
            if(t.empty()) return 2;
            std::copy(t.begin(),t.end(),words+(i*probes+r)*cap);
            if(listen(dev,t,d,levels)==goals[i]) {
                when[i]=r+1;
                break;
            }
            if((method<=1 || method>=5) && !lab.learn(t,levels)) return 3;
        }
        cost[i]=lab.search.nodes;
    }
    return 0;
}

extern "C" int inspect(int d,int cap,const U* masks,const int* words,int* levels,
                       int* mass) {
    if(d<1 || d>MAXD || cap<1) return -1;
    std::vector<int> v;
    Tape t(words,words+cap);
    int x=listen(input(masks),t,d,v);
    std::copy(v.begin(),v.end(),levels);
    for(int j=0;j<d;++j) {
        Bank b;
        b.see(t,v,j);
        mass[j]=b.mass;
    }
    return x;
}
