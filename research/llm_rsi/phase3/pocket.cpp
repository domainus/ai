// Exact L-tetromino cover with local certificates for earlier failures.
// The 16th column is a permanent zero, so shifts by one cannot wrap.
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace pocket {
using Bits=std::bitset<256>;
using Mask=uint32_t;
using Word=uint64_t;
constexpr int D=8;
constexpr int CHARGE=12;
enum {HIT, NODE, CALL, SCAN, CUT, READ, MATCH, PART, CACHE, EXTRACT, LINK, STALL};
struct Cell {int x,y;};
struct Mark {int p; Mask allowed;};
struct Proof {
    int size=0;
    Word links=0;
    Mark rows[D];
    void add(int p,Mask choices) {
        if(size<0)return;
        for(int i=0;i<size;++i) if(rows[i].p==p) {
            rows[i].allowed&=choices;
            return;
        }
        if(size==D){size=-1;return;}
        rows[size++]={p,choices};
    }
};
struct Tile {
    Cell cell[4];
    Mask effect[9][9]={};
    std::vector<Mark> hits;
};
using Domains=std::array<Mask,256>;

inline Word permute(Word x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
inline bool inside(int x,int y) {return unsigned(x)<15 && unsigned(y)<16;}
inline int loc(int x,int y) {return x+(y<<4);}

struct Grid {
    Tile tile[32];
    Bits odd,black;
    std::array<Bits,256> dots;
    Grid(const int *forms) {
        for(int p=0;p<256;++p) {
            dots[p].set(p);
            if((p/16)%2)odd.set(p);
            if(((p%16)+(p/16))%2)black.set(p);
        }
        for(auto &u:tile)for(auto &a:u.cell) {
            a={forms[0],forms[1]};
            forms+=2;
        }
        for(auto &u:tile) {
            // At offset q, which rooted forms meet the selected tile?
            for(auto a:u.cell)for(int i=0;i<32;++i)for(auto b:tile[i].cell)
                u.effect[4+a.y-b.y][4+a.x-b.x]|=Mask(1)<<i;
            for(int y=-4;y<=4;++y)for(int x=-4;x<=4;++x) {
                Mask m=u.effect[4+y][4+x];
                if(m)u.hits.push_back({(y+4)*16+(x+4),m});
            }
        }
    }
    bool sections(Bits b) const {
        while(b.any()) {
            int i=0;
            while(!b[i])++i;
            Bits w=dots[i],old;
            do {
                old=w;
                w|=b&((w<<1)|(w>>1)|(w>>16)|(w<<16));
            } while(w!=old);
            int n=int(w.count());
            if((n%4)||2*(w&black).count()!=unsigned(n)||((w&odd).count()^(n/4))%2)return false;
            b^=w;
        }
        return true;
    }
    void init(const Bits &b,Domains &a) const {
        for(int p=0;p<256;++p) if(b[p]) {
            Mask z=0;
            for(int i=0;i<32;++i) {
                bool ok=true;
                for(auto u:tile[i].cell) {
                    int x=p%16+u.x,y=p/16+u.y;
                    if(!inside(x,y) || !b[loc(x,y)]) {ok=false;break;}
                }
                if(ok)z|=Mask(1)<<i;
            }
            a[p]=z;
        }
    }
};
struct Rule {
    int size;
    int slot;
    Cell delta[D];
    Mask allowed[D];
};
struct Bank {
    std::unordered_map<Mask,std::vector<Rule>> index;
    Bank(int n,const int64_t *v) {
        for(int j=0;j<n;++j,v+=2+3*D) {
            Rule c{};
            c.size=int(v[0]);
            c.slot=int(v[1]);
            for(int i=0;i<c.size;++i) {
                c.delta[i]={int(v[2+3*i]),int(v[3+3*i])};
                c.allowed[i]=Mask(v[4+3*i]);
            }
            Mask m=c.allowed[0];
            for(Mask s=m;s;s=(s-1)&m)index[s].push_back(c);
        }
    }
};
struct Search {
    const Grid &g;
    const Bank &bank;
    int cap,extent;
    Word key;
    int *solution;
    int64_t *work,*log,*uses;
    int limit,policy;
    std::unordered_map<Bits,Proof> dead;

    bool shortcut(int p,const Bits &b,const Domains &a,Proof &out) {
        auto bucket=bank.index.find(a[p]);
        if(bucket==bank.index.end())return false;
        for(auto &r:bucket->second) {
            int j=1;
            for(;j<r.size;++j) {
                ++work[READ];
                int x=p%16+r.delta[j].x,y=p/16+r.delta[j].y;
                if(!inside(x,y))break;
                int h=loc(x,y);
                if(!b[h] || (a[h]&~r.allowed[j]))break;
            }
            if(j==r.size) {
                ++uses[r.slot];
                ++work[MATCH];
                for(j=0;j<r.size;++j) {
                    int h=p+r.delta[j].x+16*r.delta[j].y;
                    out.add(h,r.allowed[j]);
                }
                out.links=Word(1)<<std::min(62,r.slot);
                return true;
            }
        }
        return false;
    }
    void emit(const Proof &c,int p) {
        if(c.size<=1 || work[EXTRACT]>=limit)return;
        auto dst=log+(2+3*D)*work[EXTRACT]++;
        dst[0]=c.size;
        dst[1]=c.links;
        work[LINK]+=!!c.links;
        for(int i=0;i<c.size;++i) {
            dst[2+3*i]=c.rows[i].p%16-p%16;
            dst[3+3*i]=c.rows[i].p/16-p/16;
            dst[4+3*i]=c.rows[i].allowed;
        }
    }
    struct Step {int tag; Word rank; Bits mask;};
    int visit(Bits b,const Domains &a,int depth,Proof &out) {
        if(!b.any())return 1;
        ++work[CALL];
        auto it=dead.find(b);
        if(it!=dead.end()) {++work[CACHE];out=it->second;return 0;}
        // Every miss, including a table lookup, pays the same entry charge.
        if(work[NODE]>=cap)return -1;
        ++work[NODE];
        if(!(policy&4) && !g.sections(b)) {
            ++work[PART];
            return 0;
        }
        int root=-1,best=33;
        for(int p=0;p<extent;++p) if(b[p]) {
            ++work[SCAN];
            int z=__builtin_popcount(a[p]);
            if(z<best) {
                root=p;
                best=z;
                if(!z)break;
            }
        }
        if(best && !bank.index.empty() && shortcut(root,b,a,out)) {
            dead.emplace(b,out);
            return 0;
        }
        out.add(root,a[root]);
        if(!best)return 0;
        Word state=permute(key^std::hash<Bits>{}(b));
        Step tries[32];
        int n=0;
        for(Mask m=a[root];m;m&=m-1) {
            int j=__builtin_ctz(m);
            Bits mask;
            for(auto q:g.tile[j].cell)mask.set(root+q.x+16*q.y);
            int sides=0;
            if(!(policy&1)) {
                Bits rest=b^mask;
                sides=int((rest&(mask<<16)).count()+(rest&(mask>>16)).count()
                          +(rest&(mask<<1)).count()+(rest&(mask>>1)).count());
            }
            tries[n++]={j,(Word(sides)<<56)|(permute(state+j)>>8),mask};
        }
        std::sort(tries,tries+n,[](auto &x,auto &y){return x.rank<y.rank;});
        for(int i=0;i<n;++i) {
            auto &t=g.tile[tries[i].tag];
            Domains child=a;
            int stopped=-1;
            for(auto item:t.hits) {
                int x=root%16+item.p%16-4,y=root/16+item.p/16-4;
                if(!inside(x,y))continue;
                int h=loc(x,y);
                child[h]&=~item.allowed;
                if((policy&2) && a[h] && !child[h] && !tries[i].mask[h])stopped=h;
            }
            work[CUT]+=t.hits.size();
            solution[depth]=32*root+tries[i].tag;
            Proof r{};
            if(stopped>=0) {
                ++work[STALL];
                r.add(stopped,0);
            } else {
                int status=visit(b^tries[i].mask,child,depth+1,r);
                if(status)return status;
            }
            if(r.size<1)out.size=-1;
            if(out.size==-1)continue;
            // Restore exactly those options blocked by this move.
            // A tiling using it cannot choose any of them on a remaining mark.
            out.links|=r.links;
            for(int j=0;j<r.size;++j) {
                int h=r.rows[j].p;
                int x=h%16-root%16,y=h/16-root/16;
                Mask dropped=(x>=-4 && x<=4 && y>=-4 && y<=4)?t.effect[y+4][x+4]:0;
                out.add(h,r.rows[j].allowed|dropped);
            }
        }
        if(log)emit(out,root);
        dead.emplace(b,out);
        return 0;
    }
};
}

extern "C" void cover(const int *forms,int n,const int64_t *rules,int jobs,
                      const uint8_t *boards,const uint64_t *keys,int cap,int policy,
                      int *solution,int64_t *work,int64_t *log,int limit,int64_t *uses) {
    using namespace pocket;
    Grid g(forms);
    Bank bank(n,rules);
    for(int j=0;j<jobs;++j,boards+=256,solution+=60,work+=CHARGE) {
        Bits board;
        int extent=0;
        for(int p=0;p<256;++p) if(boards[p]) {board.set(p);extent=p+1;}
        Domains a{};
        g.init(board,a);
        Search s{g,bank,cap,extent,keys[j],solution,work,limit?log:nullptr,uses,limit,policy,{}};
        Proof out{};
        work[HIT]=s.visit(board,a,0,out);
        log+=limit*(2+3*D);
    }
}
