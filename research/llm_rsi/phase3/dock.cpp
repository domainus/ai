// Policy traces and exact per-action score gradients for the dock pilot.
#include "warehouse.cpp"

namespace {
constexpr int D=16;
inline int count(U x) {return __builtin_popcountll(x);}
inline int sign(int x) {return (x>0)-(x<0);}
inline int dist(int p,int q) {return abs(p/8-q/8)+abs(p%8-q%8);}
struct Act {
    int e, change, traffic;
    bool opened, final;
    double z,x[D];
    void make(const Job &j,const Frame &f,U heads,U room,int event,const double *w) {
        e=event;
        auto [i,p,q,r]=j.push[e];
        int left=j.end[i]-e-1;
        Frame g=j.move(f,e);
        U region=reach(g.robot,g.free);
        change=count(region)-count(room);
        traffic=count(j.touches[q]&heads&~bit(e))-count(j.touches[p]&heads&~bit(e));
        opened=(region & ~room & ~bit(p))!=0;
        final=left==0;
        int more=count(j.touches[q]&g.left), freed=count(j.touches[p]&g.left);
        int index=0;
        x[index++]=std::clamp(change,-8,8)*0.5;
        x[index++]=sign(change);
        x[index++]=traffic;
        x[index++]=(freed-more)*0.5;
        x[index++]=final;
        x[index++]=left*0.25;
        x[index++]=opened;
        x[index++]=(count(room&~region&~bit(q))>0);
        U options=j.options(g,region);
        x[index++]=std::min(8,count(options))*0.25;
        x[index++]=!final && (options&bit(e+1));
        x[index++]=0.25*dist(__builtin_ctzll(f.robot),r);
        x[index++]=(e==j.start[i]);
        x[index++]=std::min(5,more)*0.4;
        x[index++]=std::min(5,freed)*0.4;
        x[index++]=0.25*(std::min({q/8,q%8,7-q/8,7-q%8})-std::min({p/8,p%8,7-p/8,7-p%8}));
        x[index++]=0.25*(e-j.start[i]);
        z=0;
        for(int d=0;d<D;d++) z+=x[d]*w[d];
    }
};

// A fresh Gumbel for every (attempt, decision, load). No dependence on
// how many other loads were available in the counterfactual trajectory.
inline double noise(U key,int t,int i) {
    U k=(U(t)*K+i);
    k=draw(k)^key;
    return -std::log(-std::log(((draw(k)>>12)+0.5)*0x1p-52));
}
struct Course {
    Job &j;
    U key;
    const double *w;
    uint8_t *order;
    int *result;
    int16_t *types;
    double *grad,*likelihood;
    bool strong,dynamic;
    Act log[64];

    int step(Frame &f,int t) {
        U room=reach(f.robot,f.free),heads=0,mask=j.options(f,room);
        if(dynamic && mask) mask&=j.minimal(f);
        for(int i=0;i<j.k;i++) if(f.at[i]<j.end[i]) heads|=bit(f.at[i]);
        Act cand[K];
        double best=-INFINITY,high=-INFINITY;
        int n=0,win=-1;
        while(mask) {
            int e=take(mask);
            if(!dynamic && (j.prior[e]&f.left)) continue;
            Act &a=cand[n];
            a.make(j,f,heads,room,e,w);
            double pay=a.z+noise(key,t,j.push[e].box);
            if(pay>best) {best=pay; win=n;}
            high=std::max(high,a.z);
            n++;
        }
        if(!n) return 0;
        Act &chosen=log[t]=cand[win];
        if(grad) {
            double denom=0,mean[D]{};
            for(int a=0;a<n;a++) {
                double m=std::exp(cand[a].z-high);
                denom+=m;
                for(int d=0;d<D;d++) mean[d]+=m*cand[a].x[d];
            }
            for(int d=0;d<D;d++) grad[t*D+d]=chosen.x[d]-mean[d]/denom;
            likelihood[t]=chosen.z-high-std::log(denom);
        }
        order[t]=j.push[chosen.e].box;
        f=j.move(f,chosen.e);
        return n;
    }

    void run() {
        Frame f=j.root,alarm=f;
        int end=0,first=-1,tried=0;
        for(;end<j.h;end++) {
            int n=step(f,end);
            if(!n) break;
            tried+=n;
            if(strong && first<0 && (!j.peel(f) || !j.solo(f))) {
                alarm=f; first=end+1;
            }
        }
        result[0]=end; result[1]=tried; result[2]=first;
        if(!grad || end==j.h) return;
        if(first<0) {alarm=f; first=end;}
        U heads=0,seen=0;
        for(int i=0;i<j.k;i++) if(alarm.at[i]<j.end[i]) heads|=bit(alarm.at[i]);
        for(int t=first-1;t>=0;t--) {
            const Act &a=log[t];
            auto [i,p,q,r]=j.push[a.e];
            int delay=first-1-t;
            int idx=(delay>0)+(delay>2)+(delay>6);
            idx=idx*2+bool(seen&bit(i));
            idx=idx*3+1+sign(a.change);
            idx=idx*3+1+sign(a.traffic);
            idx=idx*2+a.final;
            idx=idx*2+(!(seen&bit(i)) && (j.touches[q]&heads));
            idx=idx*2+a.opened;
            types[t]=idx;
            seen|=bit(i);
        }
    }
};
}
extern "C" int courses(int b,int tries,const U *raw,const U *keys,const double *weights,
                       int strong,int dynamic,uint8_t *words,int *stats,
                       int16_t *types,double *grad,double *ll) {
    for(int i=0;i<b;i++) {
        const U *row=raw+W*i;
        for(int t=0;t<K;t++) {
            const U *r=row+2+t*(T+1);
            for(int a=1;a<int(r[0]);a++) {
                int p=r[a], q=r[a+1], behind=2*p-q;
                if(behind<0 || behind>=64 || dist(p,q)!=1 || dist(p,behind)!=1) return i;
            }
        }
        Job j(row);
        if(j.h && !j.minimal(j.root,false,j.prior)) return i;
        for(int a=0;a<tries;a++) {
            int r=i*tries+a;
            Course c{j,keys[r],weights+i*D,words+64*r,stats+3*r,
                     types?types+64*r:nullptr,grad?grad+64*D*r:nullptr,ll?ll+64*r:nullptr,
                     bool(strong),bool(dynamic),{}};
            c.run();
        }
    }
    return -1;
}
