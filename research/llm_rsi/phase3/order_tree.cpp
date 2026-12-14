// Three edits. Keep a flat proof tree rooted at each assigned question.
#include "order.cpp"

namespace {
struct Forest {
    int room, used;
    int *log;
    uint8_t *words;
    bool branch(const Job &j, U tape, int parent, int depth, Literal edit) {
        if (used==room) return false;
        int i=used++;
        int *out=log+6*i;
        auto [a,b,c]=edit;
        out[0]=parent; out[1]=depth;
        out[2]=a; out[3]=b; out[4]=c;
        out[5]=4;
        Job k=j;
        if (!install(k,a,b)) return true;
        Roll r{k,tape};
        r.play(words+64*i);
        if (r.length==k.h) {out[5]=depth; return true;}
        if (depth==3) return true;
        Menu q(r,true);
        if (q.len) out[5]=0;
        for (int h=0;h<q.len;h++)
            if (!branch(k,tape,i,depth+1,q.edit[h])) return false;
        return true;
    }
};
}

extern "C" int expand(int n, int room, const U *raw, const U *tapes,
                      const int16_t *roots, int *log, uint8_t *words) {
    Forest tree{room,0,log,words};
    for (int i=0;i<n;i++) {
        const U *row=raw+W*i;
        if (!shape_ok(row)) return -1;
        Job base(row);
        if (!base.h || !base.minimal(base.root,false,base.prior)) return -1;
        for (int t=2*i;t<2*i+2;t++) {
            const int16_t *e=roots+3*t;
            if (e[0]<0) continue;
            if (e[0]>=base.h || e[1]<0 || e[1]>=base.h) return -1;
            if (!tree.branch(base,tapes[i],-1-t,1,{e[0],e[1],e[2]})) return -2;
        }
    }
    return tree.used;
}
