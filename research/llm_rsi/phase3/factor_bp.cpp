#include "factor.cpp"

namespace {
// One real bonus per (requested row, proposed shared addition).
// z[p] sums its bonuses. Remove a row's own message before querying
// that pair for evidence about this row.
struct Graph {
    const int *rows;
    int m,e;
    std::vector<int> active,count,pairs;
    std::vector<double> hint,z;
    Graph(const int *r,int size,int n):rows(r),m(size),e(n*n),active(m),count(e),
                                  hint(3*m),z(e) {}
    void message(int len,double beta,double alpha) {
        for(int j=0;j<len;j++){
            int l=active[j];
            double u[3];
            for(int i=0;i<3;i++) u[i]=exp(std::min(300.,z[rows[l+i]]-hint[l+i]-beta));
            for(int i=0;i<3;i++){
                double a=u[(i+1)%3],b=u[(i+2)%3];
                hint[l+i] += alpha*(log1p(1/(a+b+a*b))-hint[l+i]);
            }
        }
    }
    void collect(int len) {
        for(int p:pairs) z[p]=0;
        for(int j=0;j<len;j++){
            int l=active[j];
            for(int i=0;i<3;i++) z[rows[l+i]]+=hint[l+i];
        }
    }
    void reset(double init) {
        std::fill(count.begin(),count.end(),0);
        for(int j=0;j<3*m;j++) count[rows[j]]++;
        for(int j=0;j<m;j++)active[j]=3*j;
        pairs.clear();
        for(int i=0;i<e;i++)if(count[i])pairs.push_back(i);
        std::fill(hint.begin(),hint.end(),init);
    }
    int run(uint64_t key,int *word,double *stat,int ticks,int first,
            double beta,double alpha,double gain,double init) {
        reset(init);
        int len=m,steps=0,free=0;
        while(len) {
            int best=-1;
            for(int i=0;i<len&&best<0;i++){
                const int *a=rows+active[i];
                for(int j=0;j<3;j++)
                    if(count[a[(j+1)%3]]==1 && count[a[(j+2)%3]]==1) {best=a[j];break;}
            }
            if(best<0){
                collect(len);
                int rounds=free?ticks:first;
                for(int j=0;j<rounds;j++){
                    message(len,beta,alpha);
                    collect(len);
                }
                stat[0]+=1;
                stat[2]+=3*len*rounds;
                free++;
                double mx=-INFINITY;
                for(int p:pairs){
                    if(count[p]){
                        stat[1]++;
                        double value=gain*z[p]+perturb(key,steps,p);
                        if(value>mx){best=p;mx=value;}
                    }
                }
            }
            word[steps++]=best;
            int j=0;
            for(int i=0;i<len;i++) {
                const int *a=rows+active[i];
                if(a[0]==best||a[1]==best||a[2]==best){
                    for(int h=0;h<3;h++)count[a[h]]--;
                }else active[j++]=active[i];
            }
            len=j;
        }
        return steps;
    }
};
}
extern "C" void bp(const int *rows,int n,int m,int ntry,const uint64_t *keys,int *words,
                   int *sizes,double *stats,int ticks,int first,double beta,double alpha,double gain,double init) {
    Graph g(rows,m,n);
    for(int i=0;i<ntry;i++)
        sizes[i]=g.run(keys[i],words+size_t(m)*i,stats+3*i,ticks,first,beta,alpha,gain,init);
}

extern "C" void beliefs(const int *rows,int n,int m,int rounds,double beta,double alpha,
                        double init,double *result) {
    Graph g(rows,m,n);
    g.reset(init);
    g.collect(m);
    for(int j=0;j<rounds;j++){
        g.message(m,beta,alpha);
        g.collect(m);
    }
    for(int p:g.pairs) result[p]=g.z[p]-beta;
}
