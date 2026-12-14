// Public repair experiment. Restart on a suffix, optionally excluding one pair.
#include "factor_bp.cpp"

namespace {
using namespace std;

void observe(const Graph &g, int len, int p, double beta, double *x) {
    int better=0,alive=0;
    double runner=-INFINITY;
    for(int q:g.pairs) if(g.count[q] && q!=p) {
        better+=g.z[q]>g.z[p];
        runner=max(runner,g.z[q]);
        ++alive;
    }
    x[0]=len;
    x[1]=alive+1;
    x[2]=g.count[p];
    x[3]=g.z[p]-beta;
    x[4]=g.z[p]-runner;
    x[5]=better;
    x[6]=INFINITY;
    x[7]=-INFINITY;
    x[8]=0;
    x[9]=0;
    for(int t=0;t<len;t++){
        int l=g.active[t];
        for(int j=0;j<3;j++) if(g.rows[l+j]==p) {
            int a=g.rows[l+(j+1)%3], b=g.rows[l+(j+2)%3];
            x[6]=min(x[6],g.hint[l+j]);
            x[7]=max(x[7],g.hint[l+j]);
            x[8]=max(x[8],double(max(g.count[a],g.count[b])));
            x[9]+=min(g.count[a],g.count[b])==1;
        }
    }
}

// work = (free, scored, messages, row visits during propagation/peeling/removal).
int compile(Graph &g, uint64_t key, int ban, int *word, double *trace,
            int64_t *work, int ticks, int first, double beta, double alpha,
            double gain, double init) {
    int len=g.m,t=0;
    g.reset(init);
    while(len){
        int best=-1;
        for(int i=0;i<len&&best<0;i++){
            work[3]++;
            const int *row=g.rows+g.active[i];
            int shared=-1, count=0;
            for(int j=0;j<3;j++) if(row[j]!=ban){
                int last=row[j];
                if(g.count[last]>1){shared=last;count++;}
            }
            if(count<=1){
                // As in the original solver take the first if all are singletons.
                best=count?shared:(row[0]==ban?row[1]:row[0]);
            }
        }
        if(best<0){
            int rounds=work[0]?ticks:first;
            g.collect(len);
            for(int i=0;i<rounds;i++){
                if(ban>=0) g.z[ban]=-INFINITY;
                g.message(len,beta,alpha);
                g.collect(len);
            }
            work[0]++;
            work[2]+=3*len*rounds;
            work[3]+=(2*rounds+1)*len;
            double hi=-INFINITY;
            for(int p:g.pairs) if(p!=ban && g.count[p]){
                work[1]++;
                double u=gain*g.z[p]+perturb(key,t,p);
                if(u>hi){best=p;hi=u;}
            }
            if(trace){
                observe(g,len,best,beta,trace+t*10);
                work[3]+=len;
            }
        }
        word[t++]=best;
        work[3]+=len;
        int n=0;
        for(int i=0;i<len;i++){
            int r=g.active[i];
            const int *row=g.rows+r;
            if(row[0]==best||row[1]==best||row[2]==best){
                for(int j=0;j<3;j++) g.count[row[j]]--;
            }else g.active[n++]=r;
        }
        len=n;
    }
    return t;
}
}

extern "C" int repair(const int *rows,int n,int m,uint64_t key,int ban,
                      int *word,double *trace,int64_t *work,
                      int ticks,int first,double beta,double alpha,double gain,double init) {
    Graph g(rows,m,n);
    return compile(g,key,ban,word,trace,work,ticks,first,beta,alpha,gain,init);
}
