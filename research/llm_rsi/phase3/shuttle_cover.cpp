// A token rank needs exactly one incident swap. Assign in any order,
// then topologically sort the selected swaps to produce a literal route.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace cover {
using Word = uint64_t;
using List = std::vector<int>;

struct Board {
    int h, m, width;
    const int *rank, *axis, *next;
    const Word *compatible;
    std::vector<List> options;

    Board(int steps, int count, const int *r, const int *a, const int *n, const Word *rows)
        : h(steps), m(count), width((m+63)/64), rank(r), axis(a), next(n), compatible(rows),
          options((axis ? 4 : 2)*h) {
        for (int i=0;i<2*m;i++) {
            options[rank[i]].push_back(i/2);
            if (axis) options[axis[i]].push_back(i/2);
        }
    }
};

struct Search {
    Board &t;
    int cap, mode, blocks, stamp=0;
    double gain;
    const double *score;
    std::mt19937_64 rng;
    int64_t *stats;
    List chosen, level, tag, agenda, indegree, path;
    std::vector<Word> alive, why;

    Search(Board &t, int cap, int mode, double gain, const double *score, Word seed, int64_t *s)
        : t(t), cap(cap), mode(mode), blocks((t.h+63)/64), gain(gain), score(score),
          rng(seed), stats(s), chosen(t.options.size(),-1), level(t.m), tag(t.m),
          agenda(t.options.size()), indegree(t.m), path(t.h),
          alive((t.h+1)*t.width,~Word(0)), why((t.h+1)*blocks) {
        std::iota(agenda.begin(),agenda.end(),0);
        std::shuffle(agenda.begin(),agenda.end(),rng);
    }

    static bool has(const Word *row, int e) { return (row[e/64]>>(e%64))&1; }
    static void mark(Word *row, int d) { row[d/64]|=Word(1)<<(d%64); }
    const Word *row(int d) const { return alive.data()+d*t.width; }
    const Word *allow(int e) const { return t.compatible+e*t.width; }

    // Before the insertion the selected graph was acyclic. Only a path
    // returning to the new event can refute it. Mark exactly that cycle.
    bool cycle(int start, int e, Word *proof) {
        tag[e]=stamp;
        for (int j=0;j<2;j++) {
            int k=t.next[t.rank[2*e+j]];
            if (k<0 || chosen[k]<0) continue;
            int f=chosen[k];
            if (f==start || (tag[f]!=stamp && cycle(start,f,proof))) {
                mark(proof,level[e]);
                return true;
            }
        }
        return false;
    }

    bool schedule(int *out) {
        ++stats[5];
        int end=0;
        for (int e:path) {
            int d=0;
            for (int j=0;j<2;j++) {
                int k=t.rank[2*e+j];
                d+=k>0 && t.next[k-1]==k;
            }
            indegree[e]=d;
            if (!d) out[end++]=e;
        }
        for (int i=0;i<end;i++) {
            for (int j=0;j<2;j++) {
                int k=t.next[t.rank[2*out[i]+j]];
                if (k>=0 && --indegree[chosen[k]]==0) out[end++]=chosen[k];
            }
        }
        if (end<t.h) ++stats[6];
        return end==t.h;
    }

    int select(int d) {
        int best=t.m+1, slot=-1;
        for (int k:agenda) {
            if (chosen[k]>=0) continue;
            int size=0;
            for (int e:t.options[k])
                if (has(row(d),e) && ++size>=best) break;
            if (size<best) {
                best=size;
                slot=k;
                if (size<=1) break;
            }
        }
        return slot;
    }

    void assign(int e, int value) {
        for (int j=2*e;j<=2*e+1;j++) {
            chosen[t.rank[j]]=value;
            if (t.axis) chosen[t.axis[j]]=value;
        }
    }

    // The first move that ruled out e lies between prefix lengths lo and hi.
    void explain(int d, int e, Word *proof) {
        int lo=0, hi=d;
        while (hi>lo+1) {
            int mid=(hi+lo)/2;
            if (has(row(mid),e)) lo=mid;
            else hi=mid;
        }
        mark(proof,lo);
    }

    double priority(int d, int e) {
        double u=(double(rng()>>12)+.5)/4503599627370496.;
        double z=score[e]-std::log(-std::log(u));
        if (gain) {
            for (int b=0;b<t.width;b++)
                z+=gain*__builtin_popcountll(row(d)[b]&allow(e)[b]);
        }
        return z;
    }

    bool visit(int d, int *out) {
        if (d==t.h) return schedule(out);
        Word *proof=why.data()+d*blocks;
        std::fill_n(proof,blocks,0);
        const auto &q=t.options[select(d)];
        std::vector<std::pair<double,int>> menu;
        for (int e:q) {
            if (has(row(d),e)) menu.push_back({0.,e});
            else if (mode==2) explain(d,e,proof);
        }
        if (menu.size()>1) {
            ++stats[2];
            for (auto &choice:menu) choice.first=-priority(d,choice.second);
            std::sort(menu.begin(),menu.end());
        }
        if (menu.empty()) ++stats[3];
        for (size_t i=0;i<menu.size();i++) {
            if (stats[1]>=cap) return false;
            ++stats[1];  // Pay even for a cycle closed immediately.
            int e=menu[i].second;
            // The reverse closure already excludes rank and boundary
            // conflicts. Fail closed if given an inconsistent table.
            for (int j=2*e;j<=2*e+1;j++) {
                if (chosen[t.rank[j]]>=0 || (t.axis && chosen[t.axis[j]]>=0)) {
                    stats[0]=-2;
                    return false;
                }
            }
            assign(e,e);
            level[e]=d;
            path[d]=e;
            ++stamp;
            if (mode && cycle(e,e,proof)) ++stats[6];
            else {
                for (int b=0;b<t.width;b++)
                    alive[(d+1)*t.width+b]=row(d)[b]&allow(e)[b];
                if (visit(d+1,out)) return true;
                if (stats[0]<0 || stats[1]>=cap) return false;
                if (mode==2) {
                    Word *child=proof+blocks;
                    if (!has(child,d)) {
                        // The child proves the prefix impossible without e.
                        stats[4]+=menu.size()-i-1;
                        std::copy_n(child,blocks,proof);
                        assign(e,-1);
                        return false;
                    }
                    for (int b=0;b<blocks;b++) proof[b]|=child[b];
                }
            }
            proof[d/64]&=~(Word(1)<<(d%64));
            assign(e,-1);
        }
        return false;
    }
};
}

extern "C" void shuttle_cover(int h, int m, int tries, int cap, int mode, double gain,
        const int *rank, const int *axis, const int *next, const uint64_t *compatible,
        const uint64_t *keys, const double *score, int64_t *stats, int *out) {
    cover::Board t(h,m,rank,axis,next,compatible);
    for (int i=0;i<tries;i++) {
        cover::Search r(t,cap,mode,gain,score,keys[i],stats);
        bool solved=r.visit(0,out);
        if (!stats[0]) stats[0]=solved ? 1 : stats[1]>=cap ? 0 : -1;
        stats+=7;
        out+=h;
    }
}
