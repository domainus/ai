// Public laboratory. Log the same bounded tree once for every search rule.
#include "order.cpp"

namespace {
int margin(const Job &j, const Frame &f, U room, int e) {
    auto [i,p,q,r]=j.push[e];
    U heads=0;
    for(int k=0;k<j.k;k++) if(f.at[k]<j.end[k]) heads|=bit(f.at[k]);
    int traffic=count(j.touches[q]&heads&~bit(e))-count(j.touches[p]&heads&~bit(e));
    Frame g=j.move(f,e);
    return std::clamp(count(reach(g.robot,g.free))-count(room),-8,8)-2*traffic;
}

// Inspect only the failed trace and its order closure. Before running
// the child, we know exactly when the old plan must change.
void describe(const Roll &r, Literal edit, const Job &child, int *out) {
    auto [a,b,c]=edit;
    const Job &j=r.j;
    const auto &x=j.push[a], &y=j.push[b];
    int t=r.time[b], k=0, added=0, forced=0;
    while(!(child.prior[r.step[k]]&r.state[k].left)) k++;
    for(int i=0;i<j.h;i++) {
        U delta=child.prior[i]&~j.prior[i];
        added+=count(delta);
        forced+=bool(delta);
    }
    const Frame &f=r.state[k];
    U room=reach(f.robot,f.free);
    int best=-64, ways=0, relevant=0, dep=-64;
    for(U set=j.options(f,room);set;) {
        int e=take(set);
        if(child.prior[e]&f.left) continue;
        int gain=margin(j,f,room,e);
        ways++;
        best=std::max(best,gain);
        if(child.prior[r.step[k]]&bit(e)) {relevant++; dep=std::max(dep,gain);}
    }
    int latest=-1, score=-64;
    for(int s=t;s>=0;s--) {
        const Frame &u=r.state[s];
        if(j.prior[a]&u.left) break;
        U area=reach(u.robot,u.free);
        if(j.options(u,area)&bit(a)) {latest=s; score=margin(j,u,area,a); break;}
    }
    const Frame &g=r.state[t];
    int v[]={score, latest<0, latest==t, latest<0?0:t-latest, margin(j,g,reach(g.robot,g.free),b),
             k, t-k, r.length-t, r.time[a]==64?0:r.time[a]-t, ways,relevant,best,dep,
             count(child.prior[r.step[k]]&f.left), added,forced,
             count(j.prior[a]&g.left), count(j.touches[x.to]&g.left),
             count(j.touches[y.to]&g.left), count(j.touches[x.from]&g.left),
             count(j.touches[y.from]&g.left), dist(x.to,y.to),
             j.end[x.box]-a,j.end[y.box]-b, a-j.start[x.box],b-j.start[y.box]};
    static_assert(sizeof(v)==26*sizeof(int));
    std::copy_n(v,26,out);
}

struct Branches {
    bool strong;
    int cap,used;
    int *rows,*values;
    uint8_t *words;
    bool add(const Job &j, U tape, int i, int parent, Literal e, int depth) {
        Roll r{j,tape};
        r.play(words+64*i);
        int *row=rows+10*i;
        int v[]={parent,e.a,e.b,e.ctx,depth,r.length==j.h,r.length,r.choices,0,0};
        std::copy_n(v,10,row);
        if(row[5] || depth==3) return true;
        Menu menu(r,strong);
        row[8]=menu.len;
        for(int k=0;k<menu.len;k++) {
            Job child=j;
            auto edit=menu.edit[k];
            if(!install(child,edit.a,edit.b)) {row[9]++; continue;}
            if(used>=cap) return false;
            int id=used++;
            describe(r,edit,child,values+26*id);
            if(!add(child,tape,id,i,edit,depth+1)) return false;
        }
        return true;
    }
};
}

extern "C" int parcel(int n,int cap,int strong,const U *raw,const U *tapes,
                      int *rows,int *values,uint8_t *words) {
    Branches states{bool(strong),cap,n,rows,values,words};
    for(int i=0;i<n;i++) {
        const U *x=raw+W*i;
        if(!shape_ok(x)) return -1;
        Job j(x);
        if(!j.h || !j.minimal(j.root,false,j.prior)) return -1;
        if(!states.add(j,tapes[i],i,-1,{-1,-1,-1},0)) return -2;
        if(rows[10*i+5]) return -1;
    }
    return states.used;
}

// Policy gets candidate features on opening a menu. No other node is
// observable before spending a replay, including the selected node.
extern "C" void courier(int n,int tries,const U *keys,const int *rows,
                        const int *ends,const int *order,const double *logit,int *path) {
    for(int s=0;s<n*tries;s++) {
        int active[3*MAX_EDITS], size=0, now=s/tries;
        for(int step=0;step<3;step++) {
            for(int j=ends[now];j<ends[now+1];j++) active[size++]=order[j];
            if(!size) break;
            int best=0;
            double high=-INFINITY;
            for(int i=0;i<size;i++) {
                int q=active[i];
                double score=logit[q]+noise(keys[s],q,step);
                if(score>high) {best=i; high=score;}
            }
            now=active[best];
            active[best]=active[--size];
            path[3*s+step]=now;
            if(rows[10*now+5]) break;
        }
    }
}
