// Exact cover with a fixed branch budget. Every run returns its row witness for rechecking.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using std::vector;

namespace {
struct Stream {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    // Uniform except for the negligible modulo bias of one 64-bit draw.
    int pick(int n) { return int(next() % n); }
};

struct Solver {
    const int n, m, r, turns;
    const int* rows;
    const double* weight;
    Stream rng;
    int cap, steps=0, scans=0, forks=0;
    int* witness;
    int* trace=nullptr; // Optional (depth, worker, dead job) per selection.
    vector<int> degree, ties, used;
    vector<double> msg, sums, out, logs;
    Solver(int n, int m, int r, int turns, const int* rows, const double* weight,
           uint64_t key, int cap, int* witness)
        : n(n), m(m), r(r), turns(turns), rows(rows), weight(weight), rng{key}, cap(cap), witness(witness),
          degree(n), ties(n), used(n), msg(m*r), sums(n), out(m*r), logs(m+1) {
        for (int i=0; i<=m; i++) logs[i] = std::log(std::max(i,1));
    }
    // A pass sends every remaining worker's mass to each of its jobs.
    // The return message is the inverse total from competing workers.
    void sweep(const vector<int>& alive) {
        std::fill(sums.begin(),sums.end(),0.);
        for (int i:alive) {
            double prod=weight[i];
            for (int j=i*r; j<(i+1)*r; j++) prod*=msg[j];
            for (int j=i*r; j<(i+1)*r; j++) {
                out[j]=prod/msg[j];
                sums[rows[j]]+=out[j];
            }
        }
        double scale=0;
        for (int i:alive) for (int j=i*r; j<(i+1)*r; j++) {
            double u=1./std::max(sums[rows[j]]-out[j],1e-6);
            scale += (msg[j]=std::min(u,1e6));
        }
        // The product rule is homogeneous in this regular worker width.
        double factor=alive.size()*r/scale;
        for (int i:alive) for (int j=i*r; j<(i+1)*r; j++)
            msg[j]=std::clamp(msg[j]*factor,1e-3,1e3);
    }
    double score(int i) {
        double x=std::log(weight[i]);
        for (int j=i*r; j<(i+1)*r; j++) {
            int d=degree[rows[j]];
            if (turns==-2) x-=logs[d-1];
            if (turns==-1) x-=d;
            if (turns>0) x+=std::log(msg[j]);
        }
        return x;
    }
    bool solve(const vector<int>& alive, int depth) {
        if (depth*r==n) return true;
        if (steps>=cap) return false;
        scans+=alive.size();
        std::fill(degree.begin(),degree.end(),0);
        for (int i:alive) for (int j=i*r; j<(i+1)*r; j++) degree[rows[j]]++;
        int best=m+1,len=0;
        for (int a=0; a<n; a++) if (!used[a]) {
            if (!degree[a]) {
                if (trace && steps) trace[3*steps-1]=a;
                return false;
            }
            if (degree[a]<best) { best=degree[a]; len=0; }
            if (degree[a]==best) ties[len++]=a;
        }
        int job=ties[rng.pick(len)];
        if (best>1) {
            forks++;
            if (turns>0) {
                std::fill(msg.begin(),msg.end(),1.);
                for (int s=0; s<turns; s++) sweep(alive);
            }
        }
        vector<std::pair<std::pair<double,uint64_t>,int>> order;
        for (int i:alive) for (int j=i*r; j<(i+1)*r; j++) if (rows[j]==job)
            order.push_back({{best>1 ? -std::round(score(i)*1e8) : 0.,rng.next()},i});
        std::sort(order.begin(),order.end());
        vector<int> child;
        child.reserve(alive.size());
        for (auto option:order) {
            if (steps>=cap) return false;
            int i=option.second;
            if (trace) {
                trace[3*steps]=depth;
                trace[3*steps+1]=i;
                trace[3*steps+2]=-1;
            }
            steps++;
            witness[depth]=i;
            for (int j=i*r; j<(i+1)*r; j++) used[rows[j]]=1;
            child.clear();
            for (int g:alive) {
                bool valid=true;
                for (int j=g*r; j<(g+1)*r; j++) valid &= !used[rows[j]];
                if (valid) child.push_back(g);
            }
            if (solve(child,depth+1)) return true;
            for (int j=i*r; j<(i+1)*r; j++) used[rows[j]]=0;
        }
        return false;
    }
};
}

extern "C" int crews(int n, int m, int r, int count, const int* rows, const double* weight, int turns,
                      int cap, const uint64_t* keys, int* result, int* meta, int* trace) {
    if (r<2 || r>6 || n<r || n>512 || n%r || m<1 || m>8192 ||
        cap<0 || cap>100000 || count<1 || turns < -2 || turns>16 || (trace && count!=1)) return 1;
    for (int i=0; i<m; i++) if (!(weight[i]>0.0001 && weight[i]<10000.)) return 2;
    for (int i=0; i<m; i++) for (int j=i*r; j<(i+1)*r; j++) {
        if (rows[j]<0 || rows[j]>=n || (j>i*r && rows[j]<=rows[j-1])) return 2;
    }
    vector<int> all(m);
    std::iota(all.begin(),all.end(),0);
    for (int k=0; k<count; k++) {
        Solver s(n,m,r,turns,rows,weight,keys[k],cap,result+k*(n/r));
        s.trace=trace;
        meta[4*k]=s.solve(all,0);
        meta[4*k+1]=s.steps;
        meta[4*k+2]=s.scans;
        meta[4*k+3]=s.forks;
    }
    return 0;
}
