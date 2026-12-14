// Phase III public warehouse pilot. The schedule is the entire witness.
#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace {
using U = uint64_t;
constexpr int K=16, T=12, W=2+K*(T+1);
constexpr U WEST = ~U(0)/255, EAST = WEST<<7;
inline U bit(int i) {return U(1)<<i;}
inline int take(U &b) {int j=__builtin_ctzll(b); b&=b-1; return j;}
inline U reach(U a,U floor) {
    for (;;) {
        U b=(a | (a<<8) | (a>>8) | ((a&~WEST)>>1) | ((a&~EAST)<<1)) & floor;
        if(a==b) return a;
        a=b;
    }
}

U draw(U &s) {
    U z=(s+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}
struct Frame {
    U left, free, robot;
    uint8_t at[K];
};
struct Event {int box, from, to, behind;};
struct Interval {int use, in, out;};
struct Job {
    int k=0,h=0;
    int path[K][T], start[K], end[K];
    Event push[64];
    U prior[64]{}, touches[64]{};
    bool stuck=false;
    std::vector<Interval> conflicts;
    Frame root{};
    explicit Job(const U *x) {
        root.free=x[0]; root.robot=bit(x[1]);
        for(int i=0;i<K;i++) {
            const U *row=x+2+(T+1)*i;
            if(!row[0]) break;
            k++;
            root.free^=bit(row[1]);
            root.at[i]=start[i]=h;
            for(int j=0;j<int(row[0]);j++) {
                int p=path[i][j]=int(row[1+j]);
                if(j==int(row[0])-1) break;
                int q=int(row[2+j]);
                push[h]={i,p,q,p+p-q};
                touches[q]|=bit(h); touches[p+p-q]|=bit(h);
                if(j) prior[h]=bit(h-1);
                h++;
            }
            end[i]=h;
        }
        root.left=h==64?~U(0):bit(h)-1;
        for(int i=0;i<k;i++) for(int j=start[i];j<=end[i];j++) {
            U users=touches[path[i][j-start[i]]];
            while(users) {
                int e=take(users);
                if(push[e].box==i) continue;
                if(j==start[i] && j==end[i]) stuck=true;
                else if(j==start[i]) prior[e]|=bit(j);
                else if(j==end[i]) prior[j-1]|=bit(e);
                else conflicts.push_back({e,j-1,j});
            }
        }
    }

    // Keep the two indicated routes, the parked loads and the walls.
    // At each progress pair, back is the set of robot cells from which the
    // suffix can finish. Forward reach then prices every complete crossing.
    bool pair(Frame f,int a,int b,U clear,U *pre,bool &changed) const {
        int u=f.at[a],v=f.at[b],m=end[a]-u,n=end[b]-v;
        const int *s=path[a]+u-start[a], *t=path[b]+v-start[b];
        U back[T][T],seen[T][T]{}, la[T]{},lb[T]{};
        for(int i=m-1;i>=0;i--) la[i]=la[i+1]|bit(u+i);
        for(int j=n-1;j>=0;j--) lb[j]=lb[j+1]|bit(v+j);
        U use[T][T][2]{};
        for(int i=m;i>=0;i--) for(int j=n;j>=0;j--) {
            U p=bit(s[i]),q=bit(t[j]),space=clear&~(p|q);
            back[i][j]=0;
            if(p==q || (clear&(p|q))!=(p|q)) continue;
            if(i==m && j==n) {back[i][j]=space; continue;}
            if(i<m && !(pre[u+i]&lb[j]) && (back[i+1][j]&p) && (space&bit(push[u+i].behind)))
                use[i][j][0]=reach(bit(push[u+i].behind),space);
            if(j<n && !(pre[v+j]&la[i]) && (back[i][j+1]&q) && (space&bit(push[v+j].behind)))
                use[i][j][1]=reach(bit(push[v+j].behind),space);
            back[i][j]=use[i][j][0]|use[i][j][1];
        }
        if(!(back[0][0]&f.robot)) return false;
        U need_a[T],need_b[T];
        std::fill_n(need_a,m,lb[0]);
        std::fill_n(need_b,n,la[0]);
        seen[0][0]=f.robot;
        for(int i=0;i<=m;i++) for(int j=0;j<=n;j++) {
            U z=seen[i][j];
            if(z&use[i][j][0]) {need_a[i]&=~lb[j]; seen[i+1][j]|=bit(s[i]);}
            if(z&use[i][j][1]) {need_b[j]&=~la[i]; seen[i][j+1]|=bit(t[j]);}
        }
        for(int i=0;i<m;i++) if(need_a[i]&~pre[u+i]) {changed=true; pre[u+i]|=need_a[i];}
        for(int j=0;j<n;j++) if(need_b[j]&~pre[v+j]) {changed=true; pre[v+j]|=need_b[j];}
        return true;
    }

    // Final positions are known, but the robot's final room is unknown.
    // Try each component adjacent to a last push, removing each released
    // crate for free. After all releases the robot must reach its start.
    bool back_peel(Frame f) const {
        if(!f.left) return true;
        U open=f.free,last=0,starts=0,goals=0;
        for(int i=0;i<k;i++) if(f.at[i]<end[i]) {
            int e=end[i]-1;
            open|=bit(push[f.at[i]].from);
            last|=bit(e); starts|=bit(push[e].from);
            U g=bit(push[e].to);
            if(goals&g) return false;
            goals|=g;
        }
        if(goals&~open) return false;
        open^=goals; starts&=open;
        while(starts) {
            U free=open, room=reach(starts&-starts,free), todo=last;
            starts&=~room;
            for(;;) {
                U prev=todo;
                for(U z=todo;z;) {
                    int e=take(z);
                    if((room&bit(push[e].from)) && (free&bit(push[e].behind))) {
                        free|=bit(push[e].to); todo^=bit(e);
                    }
                }
                if(todo==prev) break;
                room=reach(room,free);
            }
            if(!todo && (room&f.robot)) return true;
        }
        return false;
    }

    // For an internal occupancy [in,out], a foreign use must precede in
    // or follow out. Propagate implications until the partial order settles.
    U minimal(const Frame &f,bool pairs=false,U *learned=nullptr) const {
        U left=f.left;
        if(stuck) return 0;
        U pre[64];
        for(U t=left;t;) {int e=take(t); pre[e]=prior[e]&left;}
        for(;;) {
            for(U t=left;t;) {
                int m=take(t);
                for(U v=left;v;) {int e=take(v); if(pre[e]&bit(m)) pre[e]|=pre[m];}
            }
            U picked=0;
            for(U t=left;t;) {
                int e=take(t);
                if(pre[e]&bit(e)) return 0;
                if(!pre[e]) picked|=bit(e);
            }
            bool changed=false;
            for(auto [e,a,b]:conflicts) {
                if(!(left&bit(e)) || !(left&bit(b)) || (pre[e]&bit(b))) continue;
                if(!(left&bit(a)) || (pre[e]&bit(a))) {
                    pre[e]|=bit(b); changed=true;
                } else if((pre[b]&bit(e)) && !(pre[a]&bit(e))) {
                    pre[a]|=bit(e); changed=true;
                }
            }
            if(changed) continue;
            if(pairs) {
                U clear=f.free;
                for(int i=0;i<k;i++) if(f.at[i]<end[i]) clear|=bit(push[f.at[i]].from);
                for(int i=0;i<k;i++) if(f.at[i]<end[i])
                    for(int j=i+1;j<k;j++) if(f.at[j]<end[j] && !pair(f,i,j,clear,pre,changed))
                        return 0;
            }
            if(!changed) {
                if(learned) for(U t=left;t;) {int e=take(t); learned[e]=pre[e];}
                return picked;
            }
        }
    }

    // Delete a crate after its first physical push. This can only make
    // future pushes easier. Never delete a crate with no moves left.
    bool peel(Frame f) const {
        U first=0;
        for(int i=0;i<k;i++) if(f.at[i]<end[i]) first|=bit(f.at[i]);
        while(first) {
            U moving=options(f,reach(f.robot,f.free))&first;
            if(!moving) return false;
            first^=moving;
            while(moving) f.free|=bit(push[take(moving)].from);
        }
        return true;
    }

    // Keep one mobile package and every parked one. After its first push
    // the robot position is known, even with all other mobile loads removed.
    bool solo(Frame f) const {
        U clear=f.free;
        for(int i=0;i<k;i++) if(f.at[i]<end[i]) clear|=bit(push[f.at[i]].from);
        for(int i=0;i<k;i++) {
            U robot=f.robot;
            for(int e=f.at[i];e<end[i];e++) {
                auto [b,p,q,r]=push[e];
                if(!(clear&bit(q)) || !(reach(robot,clear^bit(p))&bit(r))) return false;
                robot=bit(p);
            }
        }
        return true;
    }

    Frame move(Frame f,int e) const {
        auto [i,p,q,r]=push[e];
        f.left^=bit(e); f.at[i]++;
        f.free^=bit(p)|bit(q); f.robot=bit(p);
        return f;
    }
    U options(const Frame &f,U region) const {
        U choices=0;
        for(int i=0;i<k;i++) if(f.at[i]<end[i]) {
            int e=f.at[i];
            if((f.free&bit(push[e].to)) && (region&bit(push[e].behind))) choices|=bit(e);
        }
        return choices;
    }
};
struct Id {
    U left, room;
    bool operator==(const Id &t) const {return left==t.left && room==t.room;}
};
struct Hash {
    size_t operator()(const Id &t) const {U s=t.left, v=draw(s)^t.room; return draw(v);}
};
enum {PARK=1, CLEAR=2, ORDER=4, PEEL=8, SOLO=16, LOOK=32, STRICT=64,
      ROOM=128, REVERSE=256, PAIRS=512, FULL=1024};
struct Search {
    const Job &j;
    U rng;
    int mode, cap, used=0, checked=0;
    uint8_t *answer;
    std::unordered_set<Id,Hash> dead;
    int visit(Frame f,int depth) {
        if(!f.left) return 1;
        if(j.stuck && (mode&ORDER)) return 0;
        if(used==cap) return -1;
        used++;
        U room=reach(f.robot,f.free);
        Id id{f.left,room};
        if(dead.count(id)) return 0;
        U avail=j.options(f,room);
        if((mode&PEEL) && avail && !j.peel(f)) avail=0;
        if((mode&SOLO) && avail && !j.solo(f)) avail=0;
        if((mode&ORDER) && avail) avail&=j.minimal(f,mode&FULL);
        U heads=0;
        for(int i=0;i<j.k;i++) if(f.at[i]!=j.end[i]) heads|=bit(f.at[i]);
        struct Choice { double score; int e; };
        Choice choice[K];
        int n=0;
        while(avail) {
            int e=take(avail);
            auto [i,p,q,r]=j.push[e];
            bool final=e+1==j.end[i];
            if((mode&PARK) && final && (j.touches[q]&f.left&~bit(e))) continue;
            double score=(draw(rng)>>11)*0x1p-53;
            if(mode&CLEAR) {
                int off=__builtin_popcountll(j.touches[p]&heads&~bit(e));
                int on=__builtin_popcountll(j.touches[q]&heads&~bit(e));
                score+=off-on;
            }
            if(mode&(LOOK|ROOM|REVERSE)) {
                Frame g=j.move(f,e);
                if((mode&LOOK) && (!j.peel(g) || !j.solo(g))) continue;
                if((mode&STRICT) && g.left && !j.minimal(g)) continue;
                if((mode&REVERSE) && !j.back_peel(g)) continue;
                if(mode&ROOM) score+=0.5*__builtin_popcountll(reach(g.robot,g.free));
            }
            choice[n++]={score,e};
        }
        checked+=n;
        std::sort(choice,choice+n,[](Choice a,Choice b){return a.score>b.score;});
        for(int l=0;l<n;l++) {
            int e=choice[l].e;
            answer[depth]=j.push[e].box;
            int r=visit(j.move(f,e),depth+1);
            if(r) return r;
        }
        dead.insert(id);
        return 0;
    }
};
}
extern "C" void inspect_plan(const U *raw,U *out) {
    Job j(raw);
    Frame f=j.root;
    out[0]=j.options(f,reach(f.robot,f.free));
    out[1]=j.peel(f);
    out[2]=j.solo(f);
    out[3]=j.back_peel(f);
    out[4]=j.minimal(f);
    out[5]=j.minimal(f,true,out+6);
}
extern "C" void pallet(int b,const U *jobs,int tries,const U *keys,int mode,int cap,
                       uint8_t *out,int *stats) {
    for(int i=0;i<b;i++) {
        Job j(jobs+i*W);
        if((mode&PAIRS) && j.h && !j.minimal(j.root,true,j.prior)) j.stuck=true;
        if((mode&REVERSE) && !j.back_peel(j.root)) j.stuck=true;
        for(int k=0;k<tries;k++) {
            int t=i*tries+k;
            Search search{j,keys[t],mode,cap,0,0,out+64*t,{}};
            stats[3*t]=search.visit(j.root,0);
            stats[3*t+1]=search.used;
            stats[3*t+2]=search.checked;
        }
    }
}
