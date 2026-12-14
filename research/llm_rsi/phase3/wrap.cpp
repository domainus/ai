// Two pulses per condition on the gap of a commutator. First pulse is outermost.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using U = uint64_t;
using bits = uint32_t;
constexpr int D = 24, MaxDepth = 12, MaxOffer = 128;
int pop(bits u) { return __builtin_popcount(u); }

struct Move {
    uint8_t a,b,c,d;

    void normalize() {
        if (a>b) std::swap(a,b);
        if (c>d) std::swap(c,d);
        if (a>c) { std::swap(a,c); std::swap(b,d); }
    }
    bits mask() const { return (1u<<a)|(1u<<b)|(1u<<c)|(1u<<d); }
    bits first() const { return (1u<<a)|(1u<<b); }
    bits id() const { return a+(b<<5)+(c<<10)+(d<<15); }
    uint8_t apply(uint8_t p) const {
        return p==a ? b : p==b ? a : p==c ? d : p==d ? c : p;
    }
    Move send(Move s) const {
        Move out{apply(s.a),apply(s.b),apply(s.c),apply(s.d)};
        out.normalize();
        return out;
    }
    bool valid(int n) const {
        return a<n && b<n && c<n && d<n && a<b && a<c && c<d && b!=c && b!=d;
    }
};
struct Pair {
    Move x,y;
    U id() const { return (U(x.id())<<20)|y.id(); }
    Pair send(Pair p) const { return {x.send(p.x),y.send(p.y)}; }
    bool ok() const {
        bits s=x.mask(), t=y.mask(), both=s&t;
        if (!both || s==t) return true;
        auto edge=[both](Move m){ return m.first()==both || (m.mask()^m.first())==both; };
        return edge(x) && edge(y);
    }
};
static_assert(sizeof(Pair)==8);
const Pair root{{0,1,2,3},{0,4,1,5}};

struct Random {
    U x;
    U draw() {
        U z=(x+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return z^(z>>31);
    }
    int pick(U n) {
        U z=draw(), cutoff=(-n)%n;
        while (z<cutoff) z=draw();
        return int(z%n);
    }
    Move choose(int n) {
        uint8_t a=pick(n), b,c,d;
        do b=pick(n); while (b==a);
        do c=pick(n); while (c==a || c==b);
        do d=pick(n); while (d==a || d==b || d==c);
        Move m{a,b,c,d};
        m.normalize();
        return m;
    }
    Pair fresh(int n) {
        while (true) {
            Pair p{choose(n),choose(n)};
            if (p.send(root).ok()) return p;
        }
    }
};

struct State {
    std::vector<Pair> y{root};

    bool accepts(Pair t, U& tests) const {
        for (int j=1; j<int(y.size()); ++j) {
            ++tests;
            if (!t.send(y[j]).ok()) return false;
        }
        return true;
    }

    void advance(Pair t, State& out) const {
        out.y=y;
        for (Pair p:y) out.y.push_back(t.send(p));
        auto first=out.y.begin()+1;
        std::sort(first,out.y.end(),[](Pair a,Pair b){return a.id()<b.id();});
        out.y.erase(std::unique(first,out.y.end(),[](Pair a,Pair b){return a.id()==b.id();}),out.y.end());
    }

    void describe(int n, double* dst) const {
        bits sx=0,sy=0,ix=~0u,iy=~0u;
        bits from[32]={},to[32]={};
        bits x0=root.x.mask(),y0=root.y.mask();
        int disjoint=0,equal=0,high=0,fx=0,fy=0,xf=0,yf=0;
        int k=int(y.size())-1;
        double l=1./k;
        for (int j=1;j<=k;++j) {
            Pair p=y[j];
            bits x=p.x.mask(),z=p.y.mask();
            sx|=x; sy|=z; ix&=x; iy&=z;
            disjoint+=!(x&z); equal+=x==z;
            high+=pop((x|z)&~63u);
            fx+=pop(x&x0); fy+=pop(z&y0);
            xf+=p.x.id()==root.x.id(); yf+=p.y.id()==root.y.id();
            for (bits t=x;t;t&=t-1) from[__builtin_ctz(t)]|=z;
            for (bits t=z;t;t&=t-1) to[__builtin_ctz(t)]|=x;
        }
        int count=0, diag=0, base=0, points=0, common=0, square=0, corner=0;
        for (int j=0;j<n;++j) {
            const bits r=from[j], c=to[j];
            count+=pop(r); diag+=int(r>>j&1);
            base+=j<6?pop(r&63):0;
            points+=j<2 ? pop(r)+pop(c) : 0;
            common+=pop(r&c);
            square+=pop(r)*pop(r)+pop(c)*pop(c);
            corner+=pop(r|c)==n;
        }
        auto mean=[](int a,int b){return .5*(a+b);};
        auto minor=[](int a,int b){return double(std::min(a,b));};
        double values[D]={
            std::log2(1+k),double(pop(sx|sy)),double(pop(sx&sy)),double(pop((sx|sy)&~63u)),
            mean(pop(sx),pop(sy)),minor(pop(sx),pop(sy)),mean(pop(ix),pop(iy)),minor(pop(ix),pop(iy)),
            disjoint*l,equal*l,high*l,mean(fx,fy)*l,minor(fx,fy)*l,mean(xf,yf)*l,minor(xf,yf)*l,
            double(count)/n,double(diag),double(base)/6,double(points)/4,double(common)/n,
            double(square)/(n*n),double(corner),double(pop(ix&iy)),double(pop((sx&sy)&3u))
        };
        std::copy(values,values+D,dst);
    }
};
}

extern "C" void routes(int n,int count,U key,Pair* out) {
    Random r{key};
    for(int i=0;i<count;++i) out[i]=r.fresh(n);
}

namespace {
struct Weights {
    double linear[D], quad[D][D];
    double operator()(const double* v) const {
        double total = 0;
        for(int i=0;i<D;++i) {
            double w=linear[i];
            for(int j=i;j<D;++j) w+=quad[i][j]*v[j];
            total+=w*v[i];
        }
        return total;
    }
};

struct Search {
    State current, child, best;
    U tests=0, offers=0, evaluations=0, shadow=0;

    int choose(int n,int m,const Pair* deck,const Weights& rule,
               int sample,U key,int force,int* info,double* values) {
        // Optional independent lookahead. No access to later offers.
        Random rng{key};
        Pair future[MaxOffer];
        for(int i=0;i<sample;++i) future[i]=rng.fresh(n);
        int win=-1, count=0;
        double high=0;
        for(int i=0;i<m;++i) {
            if(force>=0 && i!=force) continue;
            ++offers;
            auto p=deck[i];
            if(!p.x.valid(n) || !p.y.valid(n) || !p.send(root).ok()) return -2;
            if(!current.accepts(p,tests)) continue;
            ++evaluations;
            if (count<2) info[1+count]=i;
            ++count;
            current.advance(p,child);
            double x[D];
            child.describe(n,x);
            double score=rule(x);
            for(int j=0;j<sample;++j) {
                ++shadow;
                score+=child.accepts(future[j],tests);
            }
            if(win<0 || score>high) {
                high=score;
                win=i;
                std::swap(child,best);
                std::copy(x,x+D,values);
            }
        }
        info[0]=win;
        info[3]=count;
        if(win>=0) std::swap(current,best);
        return win;
    }
};
}

extern "C" int run(int n,int b,int h,int m,const Pair* deck,const double* weights,
                   int sample,const U* keys,const int* force,int* info,double* values,U* work) {
    if (n<6 || n>31 || b<1 || h<1 || h>MaxDepth || m<1 || m>MaxOffer || sample<0 || sample>MaxOffer)
        return -1;
    Weights rule;
    std::copy(weights,weights+D,rule.linear);
    for(int i=0;i<D;++i) std::copy(weights+D*(1+i),weights+D*(2+i),rule.quad[i]);
    for(int i=0;i<b;++i) {
        Search s;
        for(int j=0;j<h;++j) {
            int t=h*i+j;
            int z=s.choose(n,m,deck+m*t,rule,sample,keys[t],force[t],info+4*t,values+D*t);
            if(z<0) {
                if(force[t]>=0 || z!=-1) return -2;
                break;
            }
        }
        work[4*i]=s.offers;
        work[4*i+1]=s.evaluations;
        work[4*i+2]=s.tests;
        work[4*i+3]=s.shadow;
    }
    return 0;
}
