// Public lab simulator. Policies read topology and prior return flags only.
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
constexpr int N = 18, E = 44, G = 6, T = 10, K = 6, D = 16;
using Cues = std::array<double,D>;
using Goals = std::array<double,G>;

struct State {
    bool tried[E]{};
    bool known[N]{true};
    double confidence[N]{1.};
    double value() const {
        double total = 0.;
        for (int j=1; j<=G; ++j) total += confidence[j];
        return total;
    }
};

struct Edges {
    const int16_t *pairs, *kind;
    const double *s, *r;
    int a(int i) const { return pairs[2*i]; }
    int b(int i) const { return pairs[2*i+1]; }
    int origin(const State &x,int i) const { return x.known[a(i)] ? a(i) : b(i); }
    int next(const State &x,int i) const { return x.known[a(i)] ? b(i) : a(i); }
    double rate(int i) const { return s[kind[i]]; }
    double trust(const State &x,int i) const { return x.confidence[origin(x,i)]*r[kind[i]]; }
    void step(State &x,int i,bool valid) const {
        x.tried[i] = true;
        if (valid) {
            int u = next(x,i);
            x.confidence[u] = trust(x,i);
            x.known[u] = true;
        }
    }
};

struct Menu {
    int n=0, index[E];
    Cues cue[E];
    Menu(const Edges &h,const State &x,int left) {
        // Max discounted paths from unknown vertices, excluding known intermediates.
        int more[E], m=0;
        double degree[N]{};
        for (int i=0; i<E; ++i) if (!x.tried[i]) {
            if (x.known[h.a(i)]!=x.known[h.b(i)]) index[n++] = i;
            else if (!x.known[h.a(i)]) {
                more[m++] = i;
                degree[h.a(i)]++;
                degree[h.b(i)]++;
            }
        }
        if (!n) return;
        std::array<Goals,N> path{};
        int missing = 0;
        for (int j=1; j<=G; ++j) if (!x.known[j]) {
            path[j][j-1] = 1.;
            ++missing;
        }
        for (int t=1; t<left; ++t) {
            auto next = path;
            bool changed = false;
            for (int l=0; l<m; ++l) {
                int i=more[l], a=h.a(i), b=h.b(i);
                double d=.75*h.rate(i)*h.r[h.kind[i]];
                for (int j=0; j<G; ++j) {
                    double u = d*path[a][j], v = d*path[b][j];
                    if (u>next[b][j]) { next[b][j] = u; changed = true; }
                    if (v>next[a][j]) { next[a][j] = v; changed = true; }
                }
            }
            if (!changed) break;
            path = next;
        }
        // First and second best routes, by target and by destination.
        double top[G]{}, second[G]{}, best[N]{}, backup[N]{};
        auto update = [](double q, double &a, double &b) {
            if (q>a) { b=a; a=q; } else if (q>b) b=q;
        };
        for (int l=0; l<n; ++l) {
            int i=index[l], v=h.next(x,i);
            double q=h.trust(x,i)*h.rate(i);
            update(q,best[v],backup[v]);
            for (int j=0; j<G; ++j) update(q*path[v][j],top[j],second[j]);
        }
        for (int l=0; l<n; ++l) {
            int i=index[l], v=h.next(x,i);
            double c=h.trust(x,i), s=h.rate(i), q=s*c, target=v<=G;
            double alt=q==best[v] ? backup[v] : best[v];
            double peak=0., sum=0., margin=0., overlap=0.;
            for (int j=0; j<G; ++j) {
                double f=q*path[v][j];
                peak=std::max(peak,f);
                sum+=f;
                if (f==top[j]) margin+=f-second[j];
                overlap+=f*(f==top[j] ? second[j] : top[j]);
            }
            cue[l] = {c,s,q,target,q*target,peak,sum,margin,alt,overlap,
                      degree[v]/10.,missing/6.,left/10.,s*(1-c),sum-q*target,s*std::max(0.,alt-c)};
        }
    }
};

// Rule 0 Easy, 1 Greedy, 2 Path, 3 Share. Otherwise a fitted polynomial.
struct Policy {
    int code, terms;
    const int16_t *pairs;
    const double *weight;
    double score(const Cues &x) const {
        double value=0.;
        for (int i=0; i<D; ++i) value+=weight[i]*x[i];
        for (int i=0; i<terms; ++i)
            value+=weight[D+i]*x[pairs[2*i]]*x[pairs[2*i+1]];
        return value;
    }
    int pick(const Menu &m) const {
        int best=-1;
        double value=0., tie=0.;
        for (int j=0; j<m.n; ++j) {
            const auto &x=m.cue[j];
            double a=code<2 ? x[3] : code<4 ? x[code+3] : score(x);
            double b=code==0 ? x[1] : x[2];
            if (best<0 || a>value || (a==value && b>tie)) {
                best=m.index[j];
                value=a;
                tie=b;
            }
        }
        return best;
    }
};

void run(const Edges &h, const uint8_t *valid, const Policy &pi, State &x,
         int start, int end, int16_t *log=nullptr) {
    for (int t=start; t<end; ++t) {
        int i=pi.pick(Menu(h,x,T-t));
        if (i<0) return;
        if (log) log[t]=i;
        h.step(x,i,valid[i]);
    }
}
}

// The Python entry point checks all dimensions and ranges. When learning,
// return a slate of paired action values at one common prefix, never the prefix receipt.
extern "C" void acquire(int count, int code, int terms, int learn,
                        const int16_t *edges, const int16_t *kind,
                        const double *s, const double *r, const uint8_t *valid,
                        const int16_t *pairs, const double *weight, const int16_t *phases,
                        int16_t *log, double *output) {
    Policy pi{code,terms,pairs,weight};
    for (int z=0; z<count; ++z) {
        const Edges h{edges+2*z*E,kind+z*E,s,r};
        auto flags = valid+z*E;
        State x;
        if (!learn) {
            run(h,flags,pi,x,0,T,log+T*z);
            for (int j=0; j<G; ++j) output[z*G+j]=x.confidence[j+1];
            continue;
        }
        int t=phases[3*z], prefix=phases[3*z+1], shift=phases[3*z+2];
        run(h,flags,Policy{prefix,0,nullptr,nullptr},x,0,t);
        Menu m(h,x,T-t);
        for (int l=0; l<std::min(K,m.n); ++l) {
            int j=(l+shift)%m.n, i=m.index[j];
            log[z*K+l]=i;
            double *out=output+(z*K+l)*(D+1);
            std::copy(m.cue[j].begin(),m.cue[j].end(),out);
            // Integrate the chosen edge. Remaining erasures are sampled once per graph.
            for (int ok=0; ok<=1; ++ok) {
                State counter=x;
                h.step(counter,i,ok);
                run(h,flags,pi,counter,t+1,T);
                out[D]+=(ok ? h.rate(i) : 1.-h.rate(i))*counter.value();
            }
        }
    }
}
