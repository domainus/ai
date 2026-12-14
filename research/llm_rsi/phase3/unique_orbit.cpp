// Label graph orbits under column relabeling. Offsets separate key counts.
#include "unique_split.cpp"
#include <vector>

namespace {
constexpr int LIMIT=6;
using ID=uint8_t;

struct Index {
    int choose[56][LIMIT+1]={},offset[LIMIT+2]={};
    explicit Index(int m) {
        for(int i=0;i<=m;i++) {
            choose[i][0]=1;
            for(int j=1;j<=i && j<=LIMIT;j++)
                choose[i][j]=choose[i-1][j]+choose[i-1][j-1];
        }
        for(int k=0;k<=LIMIT;k++) offset[k+1]=offset[k]+choose[m][k];
    }

    // Among k-subsets in numeric order, sum the sizes of earlier last-edge blocks.
    int rank(U mask) const {
        int p=0,j=0;
        for(;mask;mask&=mask-1) p+=choose[__builtin_ctzll(mask)][++j];
        return offset[j]+p;
    }
};

int label(const Layout &l,const Index &ix,ID *classes,U *records) {
    U cycle[55],swap[55];
    for(int e=0;e<l.m;e++) {
        W a=l.fields[e];
        W b=((a<<1)&((1u<<l.n)-1))|(a>>(l.n-1));
        W c=(a&~3u)|((a&1)<<1)|((a&2)>>1);
        cycle[e]=l.inside[b];
        swap[e]=l.inside[c];
    }
    int id=0;
    std::vector<U> queue;
    for(int k=0;k<=LIMIT;k++) {
        U mask=(U(1)<<k)-1;
        for(int row=ix.offset[k];row<ix.offset[k+1];row++) {
            if(!classes[row]) {
                if(++id>=256 || row!=ix.rank(mask)) return -1;
                classes[row]=id;
                queue.clear();
                queue.push_back(mask);
                for(size_t i=0;i<queue.size();i++) {
                    U b=0,c=0;
                    for(U s=queue[i];s;s&=s-1) {
                        int e=__builtin_ctzll(s);
                        b|=cycle[e];
                        c|=swap[e];
                    }
                    for(U t:{b,c}) {
                        ID &j=classes[ix.rank(t)];
                        if(j==id) continue;
                        if(j) return -2;
                        j=id;
                        queue.push_back(t);
                    }
                }
                records[2*id]=mask;
                records[2*id+1]=queue.size();
            }
            if(row+1<ix.offset[k+1]) {
                U low=mask&-mask;
                U x=mask+low;
                mask=x|(((mask^x)>>2)/low);
            }
        }
    }
    return id;
}

// A deterministic strategy with a fixed tape. Its only external input is a bit.
struct Baseline {
    const Layout &l;
    const int method;
    const Rule score;

    W operator()(const Pupil &p,const Stars &plan,U key,int left) const {
        Menu m(p,l);
        if(method>=0) {
            if(method>=2 && p.count) return plan.split(l,p.clause[0],key);
            int count=0;
            return query(m,key,method&1,count);
        }
        W result=0;
        double best=-1e300;
        for(int j=0;j<R;j++) {
            W a=m.offer(mix(key+j),j);
            double z=score.score(m.cues(a,left));
            if(z>best) { best=z; result=a; }
        }
        return result;
    }
};

template<class Strategy> struct Census {
    const Layout &l;
    const Index &ix;
    const Strategy &policy;
    const ID *classes;
    U tape;
    int budget;
    U *hist, *stats;

    bool visit(const Pupil &p,const Stars &plan,int depth) const {
        if(pop(p.known)+(p.count!=0)>LIMIT) return true;
        if(depth==budget || !p.open) {
            U word=p.complete(mix(tape+T));
            if(pop(word)<=LIMIT) {
                ID id=classes[ix.rank(word)];
                if(!id) return false;
                ++hist[id];
            }
            ++stats[1];
            return true;
        }
        ++stats[0];
        U key=mix(tape+depth);
        W fields=policy(p,plan,key,budget-depth);
        if(fields>=(1u<<l.n) || !Menu(p,l).useful(l.inside[fields])) return false;
        U edges=l.inside[fields];
        for(bool failed:{false,true}) {
            Pupil child=p;
            child.teach(edges,failed);
            Stars next=plan;
            if(policy.method>=2 && !p.count && child.count)
                next.build(l,child.clause[0],key);
            if(!visit(child,next,depth+1)) return false;
        }
        return true;
    }
};
}

extern "C" int orbit_labels(int n,ID *classes,U *records) {
    Layout l(n,.1);
    return label(l,Index(l.m),classes,records);
}

extern "C" int orbit_census(int n,int horizon,int method,int width,U tape,
                            const double *coef,const int *terms,const ID *classes,
                            U *hist,U *stats) {
    Layout l(n,.1);
    Index ix(l.m);
    Baseline policy{l,method,Rule{coef,terms,width}};
    Census<Baseline> c{l,ix,policy,classes,tape,horizon,hist,stats};
    return c.visit(Pupil(l.full),Stars{},0) ? 0 : 1;
}
