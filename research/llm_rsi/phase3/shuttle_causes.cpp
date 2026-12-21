// Trace 54H's rank search. Each empty rank or selected cycle gives a
// contradiction. Explain it by voluntary choices on the active branch.
#include "shuttle_cover.cpp"

namespace causes {
using namespace cover;

struct Trace : Search {
    static constexpr int fields=7;
    int *counts, *log;
    int used=0;
    std::vector<Word> one, every, common, direct, loop;
    List decision;

    Trace(Board &t, int cap, const double *score, Word key, int64_t *stats, int *counts, int *log,
          const double *order)
        : Search(t,cap,2,0.,score,key,stats), counts(counts), log(log),
          one(why.size()), every(why.size()), common(blocks), direct(blocks), loop(blocks),
          decision(t.h) {
        if (order) std::stable_sort(agenda.begin(),agenda.end(),
                                    [&](int a,int b){return order[a]>order[b];});
    }

    void record(int depth, int slot, int e) {
        if (!log) return;
        log[3*used]=depth;
        log[3*used+1]=slot;
        log[3*used+2]=e;
        ++used;
    }

    void clear(int d) {
        std::fill_n(one.data()+d*blocks,blocks,0);
        std::fill_n(every.data()+d*blocks,blocks,0);
    }

    // A forced choice needs every rival ruled out. For one explanation
    // use its first blocker. For necessity intersect over all blockers.
    void infer(int d, int slot, int except) {
        clear(d);
        std::fill(direct.begin(),direct.end(),0);
        for (int f:t.options[slot]) {
            if (f==except) continue;
            bool first=true;
            std::fill(common.begin(),common.end(),~Word(0));
            for (int j=0;j<d;j++) if (!has(allow(path[j]),f)) {
                if (first) {
                    mark(direct.data(),j);
                    for (int b=0;b<blocks;b++) one[d*blocks+b]|=one[j*blocks+b];
                    first=false;
                }
                bool any=false;
                for (int b=0;b<blocks;b++) {
                    common[b]&=every[j*blocks+b];
                    any|=bool(common[b]);
                }
                if (!any) break;
            }
            for (int b=0;b<blocks;b++) every[d*blocks+b]|=common[b];
        }
    }

    void conflict(int d) {
        int last=-1;
        for (int i=0;i<d;i++) {
            int *s=counts+fields*path[i];
            if (decision[i]) last=i;
            s[2]+=decision[i];
            s[3]+=has(direct.data(),i);
            s[4]+=has(one.data()+d*blocks,i);
            s[5]+=has(every.data()+d*blocks,i);
        }
        if (last>=0) ++counts[fields*path[last]+6];
    }

    void cycle_conflict(int d) {
        clear(d);
        direct=loop;
        for (int j=0;j<d;j++) if (has(loop.data(),j))
            for (int b=0;b<blocks;b++) {
                one[d*blocks+b]|=one[j*blocks+b];
                every[d*blocks+b]|=every[j*blocks+b];
            }
        conflict(d);
    }

    // Same traversal and backjump as Search::visit. The additional
    // annotations never enter the score or undo a choice.
    bool visit(int d, int *out) {
        if (d==t.h) return schedule(out);
        Word *proof=why.data()+d*blocks;
        std::fill_n(proof,blocks,0);
        int k=select(d);
        if (k<0) { stats[0]=-2; return false; }
        std::vector<std::pair<double,int>> menu;
        for (int e:t.options[k]) {
            if (has(row(d),e)) menu.push_back({0.,e});
            else explain(d,e,proof);
        }
        decision[d]=menu.size()>1;
        if (decision[d]) {
            ++stats[2];
            for (auto &choice:menu) choice.first=-priority(d,choice.second);
            std::sort(menu.begin(),menu.end());
            clear(d);
            mark(one.data()+d*blocks,d);
            mark(every.data()+d*blocks,d);
        } else {
            infer(d,k,menu.empty() ? -1 : menu.front().second);
            if (menu.empty()) {
                ++stats[3];
                record(d,k,-1);
                conflict(d);
            }
        }
        for (size_t i=0;i<menu.size();i++) {
            if (stats[1]>=cap) return false;
            ++stats[1];
            int e=menu[i].second;
            for (int j=2*e;j<=2*e+1;j++) if (chosen[t.rank[j]]>=0) {
                stats[0]=-2;
                return false;
            }
            path[d]=e;
            assign(e,e);
            level[e]=d;
            ++counts[fields*e+decision[d]];
            ++stamp;
            std::fill(loop.begin(),loop.end(),0);
            if (cycle(e,e,loop.data())) {
                ++stats[6];
                record(d,k,-2-e);
                cycle_conflict(d+1);
                for (int b=0;b<blocks;b++) proof[b]|=loop[b];
            } else {
                record(d,k,e);
                for (int b=0;b<t.width;b++)
                    alive[(d+1)*t.width+b]=row(d)[b]&allow(e)[b];
                if (visit(d+1,out)) return true;
                if (stats[0]<0 || stats[1]>=cap) return false;
                Word *child=proof+blocks;
                if (!has(child,d)) {
                    stats[4]+=menu.size()-i-1;
                    std::copy_n(child,blocks,proof);
                    assign(e,-1);
                    return false;
                }
                for (int b=0;b<blocks;b++) proof[b]|=child[b];
            }
            proof[d/64]&=~(Word(1)<<(d%64));
            assign(e,-1);
        }
        return false;
    }
};
}

extern "C" int shuttle_causes(int h, int m, int tries, int cap,
        const int *rank, const int *next, const uint64_t *compatible,
        const uint64_t *keys, const double *scores, int64_t *stats, int *out,
        int *counts, int *log, const double *order) {
    using namespace causes;
    Board t(h,m,rank,nullptr,next,compatible);
    if (log && tries!=1) return -1;
    int size=0;
    for (int i=0;i<tries;i++) {
        Trace r(t,cap,scores,keys[i],stats,counts,log,order);
        bool solved=r.visit(0,out);
        if (!stats[0]) stats[0]=solved ? 1 : stats[1]>=cap ? 0 : -1;
        size=r.used;
        stats+=7;
        out+=h;
        counts+=m*Trace::fields;
        scores+=m;
        if (order) order+=2*h;
    }
    return size;
}
