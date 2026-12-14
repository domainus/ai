// The score of a complete attempt under the same Gumbel draws as xor.cpp.
#include "xor.cpp"

namespace {
int scored(const State& a,const Flags& flags,Key key,const double* w,double* out,double* stats) {
    Row features[4*N];
    int ids[4*N], count=0, win=-1;
    double z[4*N], best=-1.e100, peak=-1.e100;
    for(int side=0;side<2;side++) {
        for(Key p=flags.drops[side];p;p&=p-1) {
            int k=__builtin_ctzll(p), i=k/2, id=side*2*a.n+k;
            Row& f=features[count];
            f.fill(0);
            menu(a,flags,side,i,i+2*(k%2)-1,f);
            double v=0;
            for(int j=0;j<D;j++) v+=w[j]*f[j];
            z[count]=v;
            ids[count]=id;
            peak=std::max(peak,v);
            double u=((mix(key+id)>>12)+.5)*0x1p-52;
            v-=std::log(-std::log(u));
            if(v>best) { best=v; win=count; }
            count++;
        }
    }
    if(!count) return -1;
    double sum=0;
    for(int i=0;i<count;i++) sum+=(z[i]=std::exp(z[i]-peak));
    for(int i=0;i<count;i++) {
        double scale=(i==win)-z[i]/sum;
        for(int j=0;j<D;j++) out[j]+=scale*features[i][j];
    }
    if(stats) {
        stats[0]=count;
        stats[1]=z[win]/sum;
        for(int i=0;i<count;i++) {
            double p=z[i]/sum;
            if(p>0) stats[2]-=p*std::log(p);
            stats[3]+=p*p;
        }
    }
    return ids[win];
}
}

extern "C" int trace_score(int n,int batch,int cap,const U* rows,const Key* keys,
                           const double* w,int* paths,int* lengths,double* grad,double* aux) {
    for(int b=0;b<batch;b++) {
        State a;
        if(!a.init(n,rows+n*b)) return b+1;
        int t=0;
        while(t<cap && !a.done()) {
            Flags f(a);
            if(f.cost>cap-t) break;
            int m=scored(a,f,mix(mix(keys[b])+t),w,
                         grad+(aux?(b*cap+t):b)*D,aux?aux+4*(b*cap+t):nullptr);
            if(m<0) break;
            paths[b*cap+t++]=m;
            int i=m/2%n;
            a.apply(m/(2*n),i,i+2*(m%2)-1);
        }
        lengths[b]=a.done()?t:-1;
    }
    return 0;
}
