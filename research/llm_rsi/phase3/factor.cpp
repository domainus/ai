// Repeated factoring of three-term sums. Only local occurrence counts are visible.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using namespace std;

uint64_t mix(uint64_t x) {
    x = (x ^ (x>>30))*0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x>>27))*0x94d049bb133111ebULL;
    return x ^ (x>>31);
}

double perturb(uint64_t key, int step, int p) {
    uint64_t tape = uint64_t(step)<<32 | unsigned(p);
    double u = ((mix(tape ^ key)>>12)+0.5)*0x1p-52;
    return -log(-log(u));
}

struct Solver {
    const int *rows;
    const double *weights;
    const int *ids;
    int k, e, cap;
    bool peel;
    vector<int> left, degree, candidates, term;
    vector<double> score;
    vector<char> used;

    Solver(const int *src, const double *w, const int *map, int size, int n, int limit, bool greedy)
        : rows(src), weights(w), ids(map), k(size), e(n*n), cap(limit), peel(greedy),
          left(size), degree(e), term(3*size), score(e), used(e) {}

    int compile(uint64_t tape, int *word, double *grad, double *info, int stride) {
        int count=0, len=k;
        fill(degree.begin(), degree.end(), 0);
        for (int r=0; r<k; r++) {
            left[r]=3*r;
            for(int j=0; j<3; j++) degree[rows[3*r+j]]++;
        }
        while (len) {
            candidates.clear();
            int forced=-1;
            for (int i=0; i<len; i++) {
                const int *a=rows+left[i];
                for (int j=0; j<3; j++) {
                    int p=a[j], u=degree[a[(j+1)%3]], v=degree[a[(j+2)%3]];
                    if (peel && u==1 && v==1 && forced<0) forced=p;
                    int h=(min(degree[p],cap)*(cap+1)+min(u,cap))*(cap+1)+min(v,cap);
                    int id=ids[h];
                    term[3*i+j]=id;
                    if (!used[p]) { candidates.push_back(p); used[p]=1; }
                    score[p]+=weights[id];
                }
            }
            int best=forced;
            if (best<0) {
                double hi=-INFINITY, peak=-INFINITY;
                for (int p:candidates) {
                    double s=score[p]+perturb(tape,count,p);
                    if (s>hi) {best=p;hi=s;}
                    peak=max(peak,score[p]);
                }
                info[0]++;
                info[1]+=candidates.size();
                if (grad) {
                    double *dst=grad+size_t(count)*stride;
                    double z=0;
                    for (int p:candidates) z+=score[p]=exp(score[p]-peak);
                    info[2]+=log(score[best]/z);
                    if (stride) dst[stride-1]=score[best]/z;
                    for (int p:candidates) score[p]=(best==p)-score[p]/z;
                    for (int i=0; i<len; i++)
                        for (int j=0; j<3; j++)
                            dst[term[3*i+j]]+=score[rows[left[i]+j]];
                }
            }
            word[count++]=best;
            for (int p:candidates) { score[p]=0; used[p]=0; }
            int now=0;
            for (int i=0; i<len; i++) {
                const int *a=rows+left[i];
                if (a[0]==best || a[1]==best || a[2]==best) {
                    for (int j=0; j<3; j++) degree[a[j]]--;
                } else left[now++]=left[i];
            }
            len=now;
        }
        return count;
    }
};
}

extern "C" void factor(const int *rows, const double *table, const int *ids, int cap, int dim,
                       int n, int k, int count, int peel, int detailed, const uint64_t *keys, int *words,
                       int *lengths, double *grads, double *info) {
    Solver s(rows,table,ids,k,n,cap,peel!=0);
    int stride=detailed ? dim+1 : 0;
    size_t width=detailed ? size_t(k)*stride : dim;
    for (int i=0; i<count; i++)
        lengths[i]=s.compile(keys[i],words+size_t(i)*k,grads ? grads+i*width : nullptr,
                             info+size_t(i)*3,stride);
}
