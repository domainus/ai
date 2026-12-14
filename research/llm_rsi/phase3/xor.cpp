// Synthesize a short linear reversible circuit. Only the target is input.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using U=uint32_t;
using Key=uint64_t;
constexpr int N=32, D=32;
int count(U a) { return __builtin_popcount(a); }
int low(U a) { return __builtin_ctz(a); }
U bit(int i) { return U(1)<<i; }

Key mix(Key x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}

struct State {
    int n;
    // M, inverse transpose, transpose, inverse
    U x[4][N]={};
    bool init(int size,const U* rows) {
        n=size;
        U a[N];
        for(int i=0;i<n;i++) {
            x[0][i]=a[i]=rows[i];
            x[3][i]=bit(i);
        }
        for(int j=0;j<n;j++) {
            if(!(a[j]&bit(j))) {
                int p=j+1;
                while(p<n && !(a[p]&bit(j))) p++;
                if(p==n) return false;
                a[j]^=a[p]; x[3][j]^=x[3][p];
            }
            for(int i=0;i<n;i++) if(i!=j && (a[i]&bit(j))) {
                a[i]^=a[j]; x[3][i]^=x[3][j];
            }
        }
        for(int v:{0,3}) for(int i=0;i<n;i++)
            for(U a=x[v][i];a;a&=a-1) x[v^2][low(a)]|=bit(i);
        return true;
    }
    bool done() const {
        for(int i=0;i<n;i++) if(x[0][i]!=bit(i)) return false;
        return true;
    }
    void add(int v,int i,int j) {
        x[v][i]^=x[v][j];
        for(U a=x[v][j];a;a&=a-1) x[v^2][low(a)]^=bit(i);
    }
    // Left step adds row j to i. Right step adds column j to i.
    void apply(int side,int i,int j) {
        add(2*side,i,j);
        add(2*side+1,j,i);
    }
};

// Compare adjacent pivot priorities before inserting the target into the basis.
struct Flags {
    int save[2][N][2]={};
    int gap[2][N][2]={};
    int cost=0;
    Key drops[2]={}, rise[2]={};

    template<bool up>
    static int pivot(U u) { return up?31-__builtin_clz(u):low(u); }

    template<bool up>
    void scan(const U* x,int n,int side) {
        U basis[N]={}, used=0;
        auto reduce=[&](U u) {
            while(basis[pivot<up>(u)]) u^=basis[pivot<up>(u)];
            return u;
        };
        U a=x[up?0:n-1];
        for(int r=0;r<n;r++) {
            int i=up?r:n-1-r;
            int p=pivot<up>(a);
            int k=up?n-1-p:p;
            if(side==0) cost+=count(used&(bit(k)-1));
            used|=bit(k);
            if(r+1==n) break;
            U b=reduce(x[up?i+1:i-1]);
            int q=pivot<up>(b);
            int d=up?p-q:q-p;
            basis[p]=a;
            a=reduce(b);
            save[side][i][up]=d==0?1:d<0?-1:0;
            Key token=Key(1)<<(2*i+int(up));
            if(d==0) drops[side]|=token;
            if(d<0) rise[side]|=token;
            gap[side][i][up]=std::abs(p-pivot<up>(a));
        }
    }

    Flags(const State& s) {
        for(int side=0;side<2;side++) {
            scan<true>(s.x[2*side],s.n,side);
            scan<false>(s.x[2*side],s.n,side);
        }
    }
};

using Row=std::array<double,D>;
void view(Row& f,const U* x,const U* xt,int i,int j) {
    U u=x[i], v=x[j], w=u^v;
    int a=count(u), b=count(v), c=count(w);
    int p=bool(u&bit(i)), q=bool(w&bit(i));
    int d=a-c;
    f[0]+=d;                              // weight saved
    f[1]+=q-p;                            // diagonal repaired
    f[2]+=(w==bit(i))-(u==bit(i));        // correct row gained
    f[3]+=(c==1)-(a==1);                  // singleton gained
    f[4]+=double(d)/b;
    f[5]+=double(a-c)/(a+c);
    f[6]+=1.0/c-1.0/a;
    f[7]+=bool(u&bit(j));
    f[8]+=bool(v&bit(j));
    f[9]+=b==1;
    f[10]+=count(xt[i]);
    f[11]+=count(xt[j]);
    f[12]+=c;
    f[13]+=b;
    f[14]+=d>0;
    f[15]+=bool(u&bit(j)) && bool(v&bit(i));
    int l=low(u),r=31-__builtin_clz(u),s=low(w),t=31-__builtin_clz(w);
    f[16]+=std::max(i,r)-std::max(i,t)+std::min(i,s)-std::min(i,l);
    f[17]+=(r-l)-(t-s);
    f[18]+=(r>i)+(l<i)-(t>i)-(s<i);
    f[19]+=std::abs(r-i)+std::abs(l-i)-std::abs(t-i)-std::abs(s-i);
    U toward=j<i?bit(j)|(bit(j)-1):~(bit(j)-1);
    f[20]+=count(u&toward)-count(w&toward);
    f[21]+=!(v & ~toward);
    f[22]+=bool(u & toward);
    f[23]+=bool(u & toward) && (v & toward)==(u & toward);
}

int size(Key k) { return __builtin_popcountll(k); }

void menu(const State& a,const Flags& flags,int side,int i,int j,Row& f) {
    int r=2*side;
    view(f,a.x[r],a.x[r^2],i,j);
    view(f,a.x[r+1],a.x[(r+1)^2],j,i);
    f[24]=flags.gap[side][i][j>i];
    f[25]=flags.save[side][j][i>j]==1;
    State b=a;
    b.apply(side,i,j);
    Flags after(b);
    for(int k=0;k<2;k++) {
        int l=k^side;
        f[26+2*k]=size(after.drops[l]&~flags.drops[l]);
        f[27+2*k]=size(flags.drops[l]&~after.drops[l])-(k==0);
        f[30+k]=size(after.rise[l])-size(flags.rise[l]);
    }
}

int decide(const State& a,const Flags& flags,Key key,const double* w,double* all) {
    int chosen=-1;
    double best=-1e100;
    for(int side=0;side<2;side++) {
        for(Key pool=flags.drops[side];pool;pool&=pool-1) {
            int k=__builtin_ctzll(pool), i=k/2, j=i+2*(k%2)-1;
            int id=side*2*a.n+k;
            Row f={};
            menu(a,flags,side,i,j,f);
            if(all) {
                std::copy(f.begin(),f.end(),all+D*id);
                continue;
            }
            double z=0;
            for(int r=0;r<D;r++) z+=w[r]*f[r];
            double u=((mix(key+id)>>12)+.5)*0x1p-52;
            z-=std::log(-std::log(u));
            if(z>best) { chosen=id; best=z; }
        }
    }
    return chosen;
}
}

extern "C" int synth(int n,int batch,int cap,const U* rows,const Key* keys,
                     const double* w,int* paths,int* lengths) {
    for(int b=0;b<batch;b++) {
        State a;
        if(!a.init(n,rows+n*b)) return b+1;
        int t=0;
        while(t<cap && !a.done()) {
            Flags f(a);
            if(f.cost>cap-t) break;
            int m=decide(a,f,mix(mix(keys[b])+t),w,nullptr);
            if(m<0) break;
            paths[b*cap+t++]=m;
            int i=m/2%n;
            a.apply(m/(2*n),i,i+2*(m%2)-1);
        }
        lengths[b]=a.done()?t:-1;
    }
    return 0;
}

extern "C" int inspect(int n,int b,const U* x,int* vals,double* all) {
    for(int j=0;j<b;j++) {
        State a;
        if(!a.init(n,x+n*j)) return j+1;
        Flags f(a);
        *vals++=f.cost;
        for(int side=0;side<2;side++)
            for(int i=0;i<n;i++) for(int u=0;u<2;u++) *vals++=f.save[side][i][u];
        if(all) decide(a,f,0,nullptr,all+4*n*D*j);
    }
    return 0;
}

// Merge equal matrices across parents at each depth. An expansion evaluates
// one Flags object per drop, just as the stochastic single-path solver does.

namespace {
int options(const State& a,const Flags& f,bool unique) {
    int total=size(f.drops[0])+size(f.drops[1]);
    if(!unique) return total;
    // A row and column update agree exactly when both toggle the same bit.
    for(Key p=f.drops[0];p;p&=p-1) {
        int k=__builtin_ctzll(p), i=k/2, j=i+2*(k%2)-1;
        U row=a.x[0][j];
        if(count(row)!=1) continue;
        int u=low(row);
        for(int v:{u-1,u+1}) {
            if(v>=0 && v<a.n && a.x[2][v]==bit(i)) --total;
        }
    }
    return total;
}

constexpr int WIDTH=16;
struct Link { int parent,move; };
struct Child {
    Link link;
    std::array<U,N> bits;
    int score;
    Key tie;
    bool operator<(const Child& b) const {
        if(score!=b.score) return score>b.score;
        if(tie!=b.tie) return tie>b.tie;
        return bits<b.bits;
    }
};

int search(int n,int t,int width,bool unique,const U* rows,Key key,int* out,int* work) {
    State lists[2][WIDTH];
    if(!lists[0][0].init(n,rows)) return -1;
    std::vector<Link> back(t*width);
    std::vector<Child> pool;
    int active=1;
    for(int depth=0;depth<t;depth++) {
        auto& now=lists[depth%2];
        auto& next=lists[1-depth%2];
        work[0]+=active;
        pool.clear();
        for(int r=0;r<active;r++) {
            Flags f(now[r]);
            if(f.cost!=t-depth) return -1;
            for(int s=0;s<2;s++) for(Key p=f.drops[s];p;p&=p-1) {
                int k=__builtin_ctzll(p), i=k/2;
                State a=now[r];
                a.apply(s,i,i+2*(k%2)-1);
                ++work[1];
                Key hash=mix(key+depth);
                for(int j=0;j<n;j++) hash=mix(hash^a.x[0][j]);
                Child child={{r,s*2*n+k},{},options(a,Flags(a),unique),hash};
                std::copy_n(a.x[0],n,child.bits.begin());
                pool.push_back(child);
            }
        }
        std::sort(pool.begin(),pool.end());
        active=0;
        for(size_t j=0;j<pool.size() && active<width;j++) {
            if(j && pool[j].bits==pool[j-1].bits) continue;
            Link p=back[depth*width+active]=pool[j].link;
            State& a=next[active++];
            a=now[p.parent];
            int i=p.move/2%n;
            a.apply(p.move/(2*n),i,i+2*(p.move%2)-1);
        }
        if(!active) return 0;
    }
    if(!lists[t%2][0].done()) return -1;
    int r=0;
    for(int j=t-1;j>=0;j--) {
        Link a=back[j*width+r];
        out[j]=a.move;
        r=a.parent;
    }
    return 1;
}
}

extern "C" int beam(int n,int b,int t,int width,int unique,const U* rows,
                     const Key* keys,int* ok,int* paths,int* work) {
    if(width<1 || width>WIDTH) return -1;
    for(int i=0;i<b;i++) {
        ok[i]=search(n,t,width,unique,rows+n*i,keys[i],paths+t*i,work+2*i);
        if(ok[i]<0) return i+1;
    }
    return 0;
}

// Rebuild each program from identity with scalar gates, independent of
// the solver's four-view updates. A spot check tests one binary input.
extern "C" int replay(int n,int b,int t,const U* rows,const int* paths,
                      const U* tests,int* stats) {
    for(int i=0;i<b;i++) {
        const int* p=paths+t*i;
        U a[N];
        for(int j=0;j<n;j++) a[j]=bit(j);
        int h=0;
        while(h<t && p[h]>=0) h++;
        for(int j=h;j<t;j++) if(p[j]!=-1) return i+1;
        for(int right:{1,0}) for(int j=0;j<h;j++) {
            int k=p[right?j:h-j-1];
            if(k>=4*n) return i+1;
            if(k/(2*n)!=right) continue;
            int u=k/2%n,v=u+2*(k%2)-1;
            if(v<0 || v>=n) return i+1;
            if(right) std::swap(u,v);
            a[u]^=a[v];
        }
        U bad=0,seen=0;
        for(int j=0;j<n;j++) {
            U diff=a[j]^rows[n*i+j];
            bad|=diff;
            seen|=__builtin_parity(diff&tests[i]);
        }
        stats[3*i]=!bad;
        stats[3*i+1]=!seen;
        stats[3*i+2]=h;
    }
    return 0;
}
