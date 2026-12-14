// A separate build keeps the matrix and replay kernels used for 42A/B unchanged.
#include "xor.cpp"

namespace {
Key token(int i,int up) { return Key(1)<<(2*i+2-up); }
Key both(int i) { return Key(3)<<(2*i+1); }
struct Reads {
    Key gates[2]={};
    void include(Reads r) {
        gates[0]|=r.gates[0];
        gates[1]|=r.gates[1];
    }
};

struct Cut {
    int side,left,right;
    Key choices;
};
struct Cuts {
    int count=0;
    Cut block[2*N];
    int pivot[2][2][N];
    Key active[2]={};

    // Record which neighboring boundaries could interfere before the first
    // use of i. Both permutations use the unreversed wire coordinates.
    template<bool up>
    void mark(const U* rows,int n,int side,Key& left,Key& right) {
        int* p=pivot[side][up];
        int hi=-1,lo=n;
        U basis[N]={};
        for(int k=0;k<n;k++) {
            int i=up?k:n-1-k;
            U x=rows[i];
            int r=Flags::pivot<up>(x);
            while(basis[r]) {
                x^=basis[r];
                r=Flags::pivot<up>(x);
            }
            p[i]=r;
            basis[r]=x;
        }
        for(int i=0;i<n-1;i++) {
            Key h=token(i,up);
            hi=std::max(hi,p[i]);
            if(hi>i) {
                active[side]|=h;
                if(hi>p[i]) left|=h;
            }
        }
        for(int i=n-2;i>=0;i--) {
            Key h=token(i,up);
            lo=std::min(lo,p[i+1]);
            if((active[side]&h) && lo<p[i+1]) right|=h;
        }
    }

    Cuts(const State& a,const Flags& f) {
        for(int s=0;s<2;s++) {
            Key left=0,right=0;
            mark<true>(a.x[2*s],a.n,s,left,right);
            mark<false>(a.x[2*s],a.n,s,left,right);
            int begin=-1;
            bool incoming=false;
            Key part=0;
            // A sink interval has two-way internal links and no outgoing link.
            for(int i=0;i<a.n-1;i++) {
                Key h=both(i);
                bool l=left&h,r=right&h;
                if(!incoming || !l) {
                    part=0;
                    begin=l?-1:i;
                }
                part|=active[s]&h;
                if(begin>=0 && part && !r)
                    block[count++]={s,begin,i,part&f.drops[s]};
                incoming=r;
            }
        }
    }

    Reads depends(int n,Cut c) const {
        Reads out;
        Key& row=out.gates[c.side];
        Key& col=out.gates[1-c.side];
        for(int i=c.left;i<=c.right;i++) {
            row|=both(i);
            col|=both(i);
            for(int u=0;u<2;u++) if(active[c.side]&token(i,u)) {
                if(i) row|=token(i-1,u);
                if(i+2<n) row|=token(i+1,u);
                for(int j:{i,i+1}) {
                    int p=pivot[c.side][u][j];
                    if(p) col|=token(p-1,1-u);
                    if(p+1<n) col|=token(p,1-u);
                }
            }
        }
        return out;
    }
    Cut first() const {
        Cut c=block[0];
        for(int i=1;i<count;i++)
            if(size(block[i].choices)<size(c.choices)) c=block[i];
        return c;
    }
};
void apply_move(State& a,int m) {
    int i=m/2%a.n;
    a.apply(m/(2*a.n),i,i+2*(m%2)-1);
}
}
extern "C" int fences(int n,int b,const U* rows,Key* out,int* counts) {
    for(int i=0;i<b;i++) {
        State a;
        if(!a.init(n,rows+n*i))return i+1;
        Cuts s(a,Flags(a));
        counts[i]=s.count;
        for(int j=0;j<s.count;j++) {
            Cut c=s.block[j];
            Reads used=s.depends(n,c);
            Key* dst=out+6*j;
            dst[0]=c.side;
            dst[1]=c.left;
            dst[2]=c.right;
            dst[3]=c.choices;
            dst[4]=used.gates[0];
            dst[5]=used.gates[1];
        }
        out+=12*n;
    }
    return 0;
}

namespace {
struct Arc {
    int move;
    double value;
    bool operator<(const Arc& b) const {
        return value==b.value?move<b.move:value>b.value;
    }
};
struct Frame {
    State a;
    Key hash;
    Reads proof;
    Arc arc[4*N];
    int next,length;
};
enum { DEAD=-1,LIMITED=0,SOLVED=1 };
struct Budget {
    int visits=0,actions=0,forced=0,failures=0,jumps=0,hits=0;
};

// Direct-mapped failed-state cache. A collision only evicts an entry.
struct Entry {
    int generation=0;
    U rows[N];
    Reads proof;
};
Key signature(const State& a) {
    Key z=0;
    for(int i=0;i<a.n;i++) z=mix(z^a.x[0][i]);
    return z;
}

struct Search {
    Budget work;
    Key key;
    const double* w;
    bool restricted,jump,ordered;
    int epoch;
    std::vector<Entry>& table;

    void expand(Frame& node) {
        const State& a=node.a;
        Flags f(a);
        Key mask[2]={f.drops[0],f.drops[1]};
        node.next=node.length=0;
        node.proof={};
        if(restricted) {
            Cuts s(a,f);
            Cut c=s.first();
            node.proof=s.depends(a.n,c);
            mask[1-c.side]=0;
            mask[c.side]=c.choices;
        }
        int total=size(mask[0])+size(mask[1]);
        ++work.visits;
        if(!total) ++work.failures;
        if(total==1) ++work.forced;
        work.actions+=total;
        Key tape=mix(key^node.hash);
        for(int k=0;k<2;k++) for(Key p=mask[k];p;p&=p-1) {
            int j=__builtin_ctzll(p),i=j/2,m=2*a.n*k+j;
            double value=0;
            if(total>1 && !ordered) {
                Row cues={};
                menu(a,f,k,i,i+2*(j%2)-1,cues);
                double u=((mix(tape+m)>>12)+.5)*0x1p-52;
                value=-std::log(-std::log(u));
                for(int r=0;r<D;r++) value+=cues[r]*w[r];
            }
            node.arc[node.length++]={m,value};
        }
        std::sort(node.arc,node.arc+node.length);
    }

    bool known(Frame& child) {
        if(table.empty()) return false;
        const Entry& e=table[child.hash%table.size()];
        const U* x=child.a.x[0];
        if(e.generation!=epoch || !std::equal(x,x+child.a.n,e.rows)) return false;
        ++work.hits;
        child.proof=e.proof;
        return true;
    }

    void reject(Frame& parent,const Frame& child,int id) {
        int slots=2*parent.a.n;
        if(jump && !(child.proof.gates[id/slots]&(Key(1)<<(id%slots)))) {
            // The same contradiction holds before the branch move.
            work.jumps+=parent.length-parent.next;
            parent.next=parent.length;
            parent.proof=child.proof;
        } else parent.proof.include(child.proof);
    }

    int run(Frame* stack,int t,int cap,int* path) {
        int d=0;
        stack[0].hash=signature(stack[0].a);
        expand(stack[0]);
        for(;;) {
            Frame& node=stack[d];
            if(node.next<node.length) {
                int m=node.arc[node.next++].move;
                Frame& child=stack[d+1];
                child.a=node.a;
                apply_move(child.a,m);
                path[d]=m;
                if(d+1==t) return child.a.done()?SOLVED:-2;
                child.hash=signature(child.a);
                if(known(child)) {
                    reject(node,child,m);
                    continue;
                }
                if(work.visits==cap) return LIMITED;
                ++d;
                expand(child);
            } else {
                if(!d) return DEAD;
                if(!table.empty()) {
                    Entry& e=table[node.hash%table.size()];
                    e.generation=epoch;
                    std::copy_n(node.a.x[0],node.a.n,e.rows);
                    e.proof=node.proof;
                }
                --d;
                reject(stack[d],node,path[d]);
            }
        }
    }
};
}
extern "C" int prove(int n,int b,int t,int cap,int mode,int cache,int ordered,
                     const U* rows,const Key* keys,const double* w,
                     int* paths,int* obs,Key* proof) {
    std::vector<Frame> stack(t+1);
    std::vector<Entry> table(cache);
    for(int i=0;i<b;i++) {
        State& root=stack[0].a;
        root=State{};
        if(!root.init(n,rows+n*i) || Flags(root).cost!=t) return i+1;
        Search s{{},keys[i],w,mode>0,mode==2,ordered!=0,i+1,table};
        int result=s.run(stack.data(),t,cap,paths+t*i);
        if(result<-1) return i+1;
        *obs++=result;
        *obs++=s.work.visits;
        *obs++=s.work.actions;
        *obs++=s.work.forced;
        *obs++=s.work.failures;
        *obs++=s.work.jumps;
        *obs++=s.work.hits;
        for(int k=0;k<2;k++) *proof++=result==DEAD && mode?stack[0].proof.gates[k]:0;
    }
    return 0;
}
