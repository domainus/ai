// Find a depth-bounded decision program exactly fitting a partial truth table.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace treefit {
using Bits = uint64_t;
constexpr int D=32;
using Data = std::array<double,D>;
inline int size(Bits x) {return __builtin_popcountll(x);}

struct Cell {
    int n,m;
    double gini,entropy;
    Cell(int a=0,int b=0):n(a+b),m(std::min(a,b)),gini(0),entropy(0) {
        if(m>0) {
            gini=2.*a*b/n;
            entropy=n*std::log2(n)-a*std::log2(a)-b*std::log2(b);
        }
    }
};
struct Table {
    Cell entry[65][65];
    double easy[65],shallow[65];
    Table() {
        for(int i=0;i<=64;i++) {
            easy[i]=std::exp2(-i);
            shallow[i]=std::exp2(-.5*i);
            for(int j=0;j<=64-i;j++) entry[i][j]=Cell(i,j);
        }
    }
};
static const Table table{};
struct Choice {
    int feature;
    Data x;
    double score;
};
// A learned solver orders alternatives by the vote of executable trees.
// Predicates act on percentile ranks within the current nonconstant options.
struct Program {
    const int *tests,*trees;
    int count,length;
    double gain;
    int predict(const Data &x) const {
        int total=0;
        for(int k=0;k<count;++k) {
            const int *tree=trees+k*length;
            int j=0;
            while(tree[j]>=0) {
                const int *op=tests+5*tree[j];
                double a=x[op[1]],b=x[op[2]],c=x[op[3]];
                double value=op[0]==0?a:op[0]==1?std::min(a,b):
                    op[0]==2?std::max(a,b):op[0]==3?(a+b)/2:
                    op[0]==4?a-b:op[0]==5?std::abs(a-b):
                    op[0]==6?std::min(a,b)-c:op[0]==7?std::max(a,b)-c:(a+b)/2-c;
                j=2*j+1+int(value>op[4]/100.+1e-10);
            }
            total+=(-1-tree[j]);
        }
        return total;
    }
};
struct Engine {
    Program program{};
    int w;
    const Bits *f;
    Bits target;
    int limit,rule;
    std::mt19937_64 rng;
    std::unordered_map<Bits,int> bad;
    int nodes=0,probes=0,cache=0,children=0;
    int *out;
    bool retry=false;

    Engine(int w,const Bits *f,Bits y,int limit,int rule,uint64_t seed,int *out):
        w(w),f(f),target(y),limit(limit),rule(rule),rng(seed),out(out) {}

    Cell stats(Bits set) const {
        return table.entry[size(set&target)][size(set&~target)];
    }
    // Best available second split in each child, independently by criterion.
    Data look(Bits set,const Cell &c) {
        Data z={c.entropy,c.gini,double(c.m),0.,0.};
        if(!c.m) {
            z[5]=z[6]=z[7]=z[8]=z[9]=z[10]=z[11]=w;
            return z;
        }
        z[12]=c.n;
        for(int j=0;j<w;++j) {
            ++probes;
            Cell a=stats(set&f[j]),b=stats(set&~f[j]);
            z[0]=std::min(z[0],a.entropy+b.entropy);
            z[1]=std::min(z[1],a.gini+b.gini);
            z[2]=std::min(z[2],double(a.m+b.m));
            double gain=c.gini-a.gini-b.gini;
            z[3]+=gain;
            z[4]+=gain*gain;
            if(!a.n || !b.n) continue;
            // For a mixed grandchild with q rows, a fresh fair column
            // fits it up to sign with probability 2^(1-q).
            int l=a.m?a.n:0,r=b.m?b.n:0;
            double qa=l?std::min(1.,2*w*table.easy[l]):1.;
            double qb=r?std::min(1.,2*w*table.easy[r]):1.;
            z[5]+=qa*qb;
            z[6]+=std::min(qa,qb);
            z[7]+=table.easy[a.m+b.m];
            z[8]+=table.shallow[a.m+b.m];
            z[9]+=table.easy[std::max(a.m,b.m)];
            z[10]+=(!a.m || !b.m);
            z[11]+=a.m+b.m<=1;
            z[12]=std::min(z[12],double(std::max(l,r)));
            z[13]+=1;
            z[14]+=double(a.m+b.m)/c.n;
        }
        return z;
    }
    Data cue(Bits set,Bits left,const Cell &parent,bool deep) {
        Cell a=stats(left),b=stats(set^left);
        Data x={parent.entropy-a.entropy-b.entropy,
                parent.gini-a.gini-b.gini,
                double(parent.m-a.m-b.m),double(std::min(a.n,b.n)),
                -std::max(a.entropy,b.entropy),-std::max(a.gini,b.gini),
                -double(std::max(a.m,b.m)),double(!a.m || !b.m)};
        if(deep) {
            auto u=look(left,a),v=look(set^left,b);
            x[8]=parent.entropy-u[0]-v[0];
            x[9]=parent.gini-u[1]-v[1];
            x[10]=parent.m-u[2]-v[2];
            x[11]=-std::max(u[0],v[0]);
            x[12]=-std::max(u[1],v[1]);
            x[13]=-std::max(u[2],v[2]);
            x[14]=u[3]+v[3];
            x[15]=u[4]+v[4];
            x[16]=u[5]*v[5];
            x[17]=std::min(u[5],v[5]);
            x[18]=u[6]*v[6];
            x[19]=std::min(u[6],v[6]);
            x[20]=u[7]*v[7];
            x[21]=std::min(u[7],v[7]);
            x[22]=u[8]*v[8];
            x[23]=std::min(u[8],v[8]);
            x[24]=u[9]*v[9];
            x[25]=std::min(u[9],v[9]);
            x[26]=u[10]+v[10];
            x[27]=u[11]+v[11];
            x[28]=-std::max(u[12],v[12]);
            x[29]=u[13]+v[13];
            x[30]=-std::max(u[14],v[14]);
            x[31]=std::min(u[4],v[4]);
        }
        return x;
    }

    int last(Bits set,int node) {
        Bits plus=set&target,minus=set&~target;
        if(!plus || !minus) {out[node]=plus?-2:-1;return 1;}
        for(int j=0;j<w;j++) {
            ++probes;
            Bits a=set&f[j];
            if(a==plus || a==minus) {
                out[node]=j;
                out[2*node+1]=a==plus?-1:-2;
                out[2*node+2]=a==plus?-2:-1;
                return 1;
            }
        }
        return 0;
    }
    void rank(std::vector<Choice> &rows) {
        std::shuffle(rows.begin(),rows.end(),rng);
        for(auto &c:rows) c.score=rule<0?0:c.x[rule];
        if(program.count) {
            std::vector<Data> features(rows.size());
            std::vector<std::pair<double,int>> order(rows.size());
            for(int j=0;j<D;++j) {
                for(size_t k=0;k<rows.size();++k) order[k]={std::nearbyint(1e7*rows[k].x[j]),k};
                std::sort(order.begin(),order.end());
                for(size_t a=0,b;a<rows.size();a=b) {
                    b=a+1;
                    while(b<rows.size() && order[b].first==order[a].first) ++b;
                    for(size_t k=a;k<b;++k)
                        features[order[k].second][j]=(a+b)*.5/rows.size();
                }
            }
            for(size_t k=0;k<rows.size();++k) {
                rows[k].score=features[k][rule]+program.gain*program.predict(features[k])/program.count;
            }
        }
        if(rule>=0) std::stable_sort(rows.begin(),rows.end(),[](auto &l,auto &r) {
            return std::round(1e7*l.score)>std::round(1e7*r.score);
        });
    }
    // -1 fuel exhausted, 0 complete refutation, 1 program returned.
    int search(Bits set,int depth,int index,int first=-1) {
        if(!(set&target) || !(set&~target)) {
            out[index]=(set&target)?-2:-1;
            return 1;
        }
        if(!depth) return 0;
        auto found=bad.find(set);
        if(found!=bad.end() && found->second>=depth) {++cache;return 0;}
        if(nodes==limit) return -1;
        ++nodes;
        std::vector<Choice> menu;
        Cell parent=stats(set);
        for(int j=0;j<w;++j) {
            if(first>=0 && j!=first) continue;
            ++probes;
            Bits left=set&~f[j];
            if(!left || left==set) continue;
            if(left==(set&target) || left==(set&~target)) {
                out[index]=j;
                out[2*index+1]=(left&target)?-2:-1;
                out[2*index+2]=(left&target)?-1:-2;
                return 1;
            }
            if(depth==2) {
                if(last(left,2*index+1) && last(set^left,2*index+2)) {
                    out[index]=j;
                    return 1;
                }
            } else if(depth>2) {
                auto x=cue(set,left,parent,true);
                if(x[10]==parent.m && last(left,2*index+1) && last(set^left,2*index+2)) {
                    out[index]=j;
                    return 1;
                }
                menu.push_back({j,x,0});
            }
        }
        rank(menu);
        if(retry && menu.size()>1 && (rng()&7)==0)
            std::swap(menu.front(),menu[1+rng()%(menu.size()-1)]);
        for(auto &c:menu) {
            ++children;
            Bits l=set&~f[c.feature],r=set^l;
            bool right=stats(l).m<stats(r).m;
            int a=search(right?r:l,depth-1,2*index+1+right);
            if(a<0) return -1;
            if(!a) continue;
            int b=search(right?l:r,depth-1,2*index+2-right);
            if(b<0) return -1;
            if(b) {out[index]=c.feature;return 1;}
        }
        bad[set]=depth;
        return 0;
    }
};
}

extern "C" void synthesize(int w,const uint64_t *cols,uint64_t rows,uint64_t y,
                          int depth,int limit,int rule,int root,int n,
                          const uint64_t *keys,int *out,int64_t *counts,
                          const int *ops,const int *trees,int count,int width,double gain,int retry) {
    for(int a=0;a<n;++a) {
        treefit::Engine e(w,cols,y,limit,rule,keys[a],out);
        e.program={ops,trees,count,width,gain};
        e.retry=retry;
        int status=e.search(rows,depth,0,root);
        counts[0]=status;counts[1]=e.nodes;counts[2]=e.probes;counts[3]=e.children;counts[4]=e.cache;
        out+=(2<<depth)-1;
        counts+=5;
    }
}
extern "C" void features(int w,const uint64_t *cols,uint64_t rows,uint64_t y,double *out) {
    treefit::Engine e(w,cols,y,0,0,0,nullptr);
    for(int j=0;j<w;j++,out+=treefit::D) {
        auto info=e.cue(rows,rows&~cols[j],e.stats(rows),true);
        std::copy(info.begin(),info.end(),out);
    }
}
