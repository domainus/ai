// Explain an empty search subtree by a subset of the chosen swaps.
// The subset carries every predecessor on the two sites of each marked swap.
#include "shuttle_walk.cpp"
#include <cmath>

namespace shuttle {
using Set = std::vector<unsigned char>;
struct Choice {
    std::vector<Move> moves;
    std::vector<int> sites;
    Set failed;
    int next=0;
    Move selected() const {return moves[next-1];}
};
using History = std::vector<Choice>;

struct Proof {
    State &s;
    const History &path;
    Set site, used;
    Proof(State &s, const History &path)
        : s(s),path(path),site(s.pos.size()),used(s.pending.depth) {}

    // Retain a single complete explanation of an empty obligation. Events
    // killed by the proposed exchange itself need no previous witness.
    bool missing(Move m) {
        Pending &f=s.pending;
        Clauses &p=f.p;
        for (int i=0;i<p.size;i++) {
            Word after=p.allowed(m.id,m.c,m.d,i);
            Word z=after&f.possible.row(f.depth)[i];
            Word full=((z|p.high[i])-p.low[i])|z;
            Word bad=f.needed.row(f.depth)[i]&~p.exempt(m.id,i)&~full;
            if (!bad) continue;
            Word high=bad&-bad;
            Word below=p.low[i]&(high|(high-1));
            Word low=Word(1)<<(63-__builtin_clzll(below));
            Word left=after&((high-low)|high);
            for (int j=0;left && j<f.depth;j++) {
                auto v=path[j].selected();
                Word next=left&p.allowed(v.id,v.c,v.d,i);
                if (left!=next) used[j]=1;
                left=next;
            }
            return true;
        }
        return false;
    }

    void explain(Move m) {
        if (!s.t.check) {
            missing(m);
            return;
        }
        int width=s.t.enabled.stride;
        auto l=s.t.check+width*m.c, r=s.t.check+width*m.d;
        if (!(l[m.d/64]&Rows::bit(m.d))) return;
        for (int i=0;i<width;i++) {
            Word bad=s.current[i]&~(l[i]&r[i]);
            if (i==m.a/64) bad&=~Rows::bit(m.a);
            if (i==m.b/64) bad&=~Rows::bit(m.b);
            if (bad) {
                site[s.t.facts[64*i+__builtin_ctzll(bad)].site]=1;
                return;
            }
        }
        missing(m);
    }

    Set justify(const std::vector<int> &cut, int *trace) {
        for (int x:cut) {
            site[x]=1;
            int a=s.pos[x];
            for (int c:s.t.targets[a]) {
                int y=s.t.facts[c].site, b=s.pos[y];
                site[y]=1;
                if (x>=y || b==s.t.final[y] || !s.t.enabled.has(a,b)) continue;
                for (int d:s.t.targets[b]) if (s.t.facts[d].site==x)
                    explain({x,y,a,b,c,d,s.t.clauses.event(a,b)});
            }
        }
        Set direct=site;
        for (int i=int(used.size())-1;i>=0;i--) {
            auto v=path[i].selected();
            if (trace) {
                int *t=trace+7*v.id;
                ++t[2];
                if (used[i] || direct[v.u] || direct[v.v]) ++t[4];
                direct[v.u]=direct[v.v]=0;
            }
            if (used[i] || site[v.u] || site[v.v]) {
                used[i]=site[v.u]=site[v.v]=1;
                if (trace) ++trace[7*v.id+3];
            }
        }
        return std::move(used);
    }
};

struct Guided {
    State state;
    Work w;
    std::vector<int> sites;
    Cut cut;
    History path;
    std::mt19937_64 rng;
    const double *score;
    int *trace, *first;
    Counts leaves=0, skipped=0, crossed=0, checks=0;

    Guided(Table &t, Word key, const double *score, int *trace, int *first)
        : state(t),cut(state,w,&sites),rng(key),score(score),trace(trace),first(first) {}

    void order(std::vector<Move> &moves) {
        if (moves.size()<=1) return;
        std::vector<std::pair<double,int>> rank;
        for (int i=0;i<int(moves.size());i++) {
            double u=(double(rng()>>12)+.5)/4503599627370496.0;
            rank.emplace_back(std::log(-std::log(u))-score[moves[i].id],i);
        }
        std::sort(rank.begin(),rank.end());
        auto old=moves;
        for (int i=0;i<int(rank.size());i++) moves[i]=old[rank[i].second];
    }

    // Incoming child reasons use the same prefix indices. Drop an
    // independent branch outright. Otherwise resolve after all its
    // alternatives have failed, justifying the ballot at that prefix.
    bool retry(Set reason, bool jump) {
        while (!path.empty()) {
            Choice &f=path.back();
            auto m=f.selected();
            state.change(m,false);
            if (jump && !reason.back()) {
                skipped+=f.next<int(f.moves.size());
                ++crossed;
                reason.pop_back();
                path.pop_back();
                continue;
            }
            if (jump) {
                if (trace) ++trace[7*m.id+5];
                reason.pop_back();
                if (f.failed.empty()) f.failed=std::move(reason);
                else for (size_t i=0;i<reason.size();++i) f.failed[i]|=reason[i];
            }
            if (f.next<int(f.moves.size())) return true;
            if (jump) {
                ++checks;
                reason=Proof(state,path).justify(f.sites,nullptr);
                for (size_t i=0;i<reason.size();i++) reason[i]|=f.failed[i];
            }
            path.pop_back();
        }
        return false;
    }

    int run(int cap, bool jump, int *word) {
        while (state.pos!=state.t.final) {
            if (w.nodes>=cap || int(path.size())>=state.t.steps) return 0;
            auto moves=cut.run();
            if (moves.empty()) {
                Set reason;
                if (jump || trace || first) {
                    ++checks;
                    reason=Proof(state,path).justify(sites,trace);
                    if (first && !leaves) for (size_t i=0;i<path.size();i++) {
                        int id=path[i].selected().id+1;
                        first[i]=reason[i] ? id : -id;
                    }
                }
                ++leaves;
                if (!retry(std::move(reason),jump)) return -1;
            } else {
                order(moves);
                if (trace) for (auto m:moves) ++trace[7*m.id];
                path.push_back({std::move(moves),std::move(sites),{},0});
            }
            auto &f=path.back();
            auto m=f.moves[f.next++];
            if (trace) ++trace[7*m.id+1];
            state.change(m,true);
        }
        if (int(path.size())!=state.t.steps) return -1;
        for (size_t i=0;i<path.size();i++) {
            auto m=path[i].selected();
            if (trace) trace[7*m.id+6]=1;
            word[2*i]=m.u;
            word[2*i+1]=m.v;
        }
        return 1;
    }
};
}

void run_guides(shuttle::Table &t, int m, int steps, int cap, int tries, int jump,
                const uint64_t *keys, int *words, int64_t *counts, const double *score,
                int *trace, int *leaf) {
    for (int i=0;i<tries;++i) {
        shuttle::Guided g(t,keys[i],score+i*m,trace ? trace+i*m*7 : nullptr,
                          leaf ? leaf+i*steps : nullptr);
        auto *o=counts+10*i;
        o[0]=g.run(cap,jump,words+2*i*steps);
        o[1]=g.w.nodes; o[2]=g.w.offered; o[3]=g.w.rejected;
        o[4]=g.w.branches; o[5]=g.w.children; o[6]=g.leaves;
        o[7]=g.skipped; o[8]=g.crossed; o[9]=g.checks;
    }
}

extern "C" void shuttle_guided(int n, int cells, int k, int m, int steps, int cap,
        int tries, int stride, int joint, int jump, const shuttle::Fact *facts,
        const int *first, const int *last, const shuttle::Event *ops,
        const uint64_t *rows, const uint64_t *keys, int *words,
        int64_t *counts, const int *ids, const double *score, int *trace, int *leaf) {
    shuttle::Table t(n,cells,k,m,facts,first,last,ops,rows,steps,ids,stride,joint);
    run_guides(t,m,steps,cap,tries,jump,keys,words,counts,score,trace,leaf);
}
