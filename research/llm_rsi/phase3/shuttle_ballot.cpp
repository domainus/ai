// Present a verified exchange set in a legal order. Each recorded ballot
// contains every candidate considered by the deployment search.
#include "shuttle_walk.cpp"
#include <cmath>

extern "C" int shuttle_ballots(int n, int cells, int k, int m, int steps, int stride,
        shuttle::Word key, const shuttle::Fact *facts, const int *first,
        const int *last, const shuttle::Event *ops, const uint64_t *rows,
        const int *ids, const double *z, const int *marked, int *record) {
    using namespace shuttle;
    Table tab(n,cells,k,m,facts,first,last,ops,rows,steps,ids,stride,true);
    State s(tab);
    Work w;
    Cut cut(s,w);
    std::mt19937_64 rng(key);
    std::vector<int> seen(m,0);
    while (s.pos!=tab.final) {
        if (w.nodes>=steps) return -1;
        int *out=record+w.nodes*(1+2*cells);
        auto ballot=cut.run();
        if (ballot.size()>size_t(2*cells)) return -1;
        int chosen=-1;
        double high=0;
        for (int i=0;i<int(ballot.size());i++) {
            int e=ballot[i].id;
            out[i+1]=e;
            if (!marked[e]) continue;
            double u=(double(rng()>>12)+.5)/4503599627370496.0;
            double value=z[e]-std::log(-std::log(u));
            if (chosen<0 || value>high) {
                chosen=i;
                high=value;
            }
        }
        if (chosen<0) return -1;
        out[0]=ballot[chosen].id;
        if (seen[out[0]]++) return -1;
        s.change(ballot[chosen],true);
    }
    return w.nodes==steps ? 0 : -1;
}
