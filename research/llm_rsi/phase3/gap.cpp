// Cut a failed warehouse trace into a disjunction of precedence repairs.
#include "dock.cpp"

namespace {
constexpr int MAX_EDITS=2*(K-1);
struct Cut {
    int depth, pivot, anchor;
    U keep, later, earlier;
};
struct Roll {
    const Job &j;
    U key;
    Frame state[65];
    int step[64],time[64],length=0;
    int choices=0;

    void play(uint8_t *word) {
        std::fill_n(time,64,64);
        state[0]=j.root;
        for(;length<j.h;length++) {
            auto &f=state[length];
            U room=reach(f.robot,f.free), mask=j.options(f,room), heads=0;
            for(int i=0;i<j.k;i++) if(f.at[i]<j.end[i]) heads|=bit(f.at[i]);
            double best=-INFINITY;
            int e=-1;
            while(mask) {
                int a=take(mask);
                if(j.prior[a]&f.left) continue;
                auto [i,p,q,r]=j.push[a];
                Frame g=j.move(f,a);
                int area=count(reach(g.robot,g.free))-count(room);
                int traffic=count(j.touches[q]&heads&~bit(a))-count(j.touches[p]&heads&~bit(a));
                double score=5*std::clamp(area,-8,8)-10*traffic+noise(key,length,i);
                if(score>best) {best=score; e=a;}
                choices++;
            }
            if(e<0) break;
            word[length]=j.push[e].box;
            step[length]=e; time[e]=length;
            state[length+1]=j.move(f,e);
        }
    }

    // Cleared boxes are absent, including parked loads. Keep necessary
    // precedences between surviving events, even those inferred at root.
    Frame erase(Frame f,int i) const {
        f.free|=bit(j.path[i][f.at[i]-j.start[i]]);
        for(int e=f.at[i];e<j.end[i];e++) f.left^=bit(e);
        f.at[i]=j.end[i];
        return f;
    }
    bool blocked(const Frame &f,bool strong) const {
        if(!f.left) return false;
        U opts=j.options(f,reach(f.robot,f.free));
        while(opts) {
            int e=take(opts);
            if(!(j.prior[e]&f.left)) return strong && (!j.peel(f) || !j.solo(f));
        }
        return true;
    }
    Cut diagnose(bool strong) const {
        int t=length;
        if(strong) for(int k=1;k<t;k++) if(blocked(state[k],true)) {t=k; break;}
        Frame small=state[t];
        U keep=bit(j.k)-1;
        for(int i=0;i<j.k;i++) {
            Frame f=erase(small,i);
            if(blocked(f,strong)) {keep^=bit(i); small=f;}
        }
        int pivot=t-1;
        while(pivot>=0 && !(keep&bit(j.push[step[pivot]].box))) pivot--;
        if(pivot<0) return {t,-1,-1,keep,0,0};
        int e=step[pivot];
        U later=0,earlier=0;
        for(U s=keep^bit(j.push[e].box);s;) {
            int i=take(s), a=small.at[i];
            if(a>j.start[i] && !(j.prior[e]&bit(a-1))) later|=bit(a-1);
            if(a<j.end[i] && !(j.prior[a]&bit(e))) earlier|=bit(a);
        }
        return {t,pivot,e,keep,later,earlier};
    }
};

// An order is a strict edge before -> after. Close under all existing
// precedence and occupancy implications before replaying the schedule.
bool install(Job &j,int before,int after) {
    j.prior[after]|=bit(before);
    return j.minimal(j.root,false,j.prior)!=0;
}

bool shape_ok(const U *row) {
    for(int t=0;t<K;t++) {
        const U *r=row+2+t*(T+1);
        for(int a=1;a<int(r[0]);a++) {
            int p=r[a], q=r[a+1], behind=2*p-q;
            if(behind<0 || behind>=64 || dist(p,q)!=1 || dist(p,behind)!=1) return false;
        }
    }
    return true;
}
}
extern "C" int diagnose(int b,int strong,int probe,const U *raw,const U *keys,
                        U *info,uint8_t *words,int16_t *scores,uint8_t *edits) {
    for(int i=0;i<b;i++) {
        const U *row=raw+W*i;
        if(!shape_ok(row)) return i;
        Job j(row);
        if(!j.h || !j.minimal(j.root,false,j.prior)) return i;
        Roll run{j,keys[i]};
        run.play(words+64*i);
        U *out=info+8*i;
        out[0]=run.length; out[1]=run.choices;
        if(run.length==j.h) continue;
        Cut c=run.diagnose(strong);
        if(c.pivot<0 || !(c.earlier|c.later)) return i;
        out[2]=c.depth; out[3]=c.pivot; out[4]=c.anchor;
        out[5]=c.keep; out[6]=c.later; out[7]=c.earlier;
        if(!probe) continue;
        int slot=i*MAX_EDITS;
        for(int d:{0,1}) for(U t=d?c.earlier:c.later;t;slot++) {
            int f=take(t);
            Job m=j;
            if(!install(m,d?f:c.anchor,d?c.anchor:f)) continue;
            Roll alt{m,keys[i]};
            alt.play(edits+64*slot);
            scores[slot]=alt.length;
        }
    }
    return -1;
}
