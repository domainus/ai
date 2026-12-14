// Branch twice at every contest of a randomized presentation of a known solution.
// The branch solver gets only the prefix, assignment and tape.
#include "shuttle_cover.cpp"

namespace paired {
using namespace cover;

void take(Search &r, int d, int e) {
    r.assign(e,e);
    r.level[e]=d;
    r.path[d]=e;
    for (int b=0;b<r.t.width;b++) r.alive[(d+1)*r.t.width+b]=r.row(d)[b]&r.allow(e)[b];
}

void play(const Search &spine, int d, int e, Word seed, int64_t *stats, int *out) {
    Search branch=spine;
    branch.stats=stats;
    branch.cap=2*(branch.t.h-d);
    branch.rng.seed(seed);
    take(branch,d,e);
    stats[1]++;
    ++branch.stamp;
    if (branch.cycle(e,e,branch.why.data())) {
        ++stats[6];
        stats[0]=-1;
    } else if (branch.visit(d+1,out)) stats[0]=1;
    else if (stats[1]<branch.cap && !stats[0]) stats[0]=-1;
}
}

extern "C" int questions(int h, int m, const int *rank, const int *next,
        const uint64_t *rows, const uint64_t *keys, const int *known,
        int64_t *stats, int *items, int *out, int *path) {
    using namespace cover;
    Board t(h,m,rank,nullptr,next,rows);
    std::vector<double> base(m,0.);
    Search spine(t,h,2,0.,base.data(),keys[0],stats);
    int n=0;
    for (int d=0;d<h;d++) {
        int k=spine.select(d);
        if (k<0) return -1;
        int e=known[k];
        if (e<0 || e>=m || !Search::has(spine.row(d),e)) return -1;
        List others;
        for (int f:t.options[k])
            if (f!=e && Search::has(spine.row(d),f)) others.push_back(f);
        if (!others.empty()) {
            int f=others[std::uniform_int_distribution<int>(0,others.size()-1)(spine.rng)];
            paired::play(spine,d,e,keys[d+1],stats+14*n,out+2*n*h);
            paired::play(spine,d,f,keys[d+1],stats+14*n+7,out+(2*n+1)*h);
            items[3*n]=d;
            items[3*n+1]=e;
            items[3*n+2]=f;
            ++n;
        }
        path[d]=e;
        paired::take(spine,d,e);
    }
    return n;
}
