// Reuse the filtered events and backward co-occurrence matrix at every node.
#include "shuttle_step.cpp"
#include <array>
#include <random>

namespace shuttle {
struct Move { int u,v,a,b,c,d,id; };
struct Table {
    Clauses clauses;
    int steps;
    const Fact *facts;
    std::vector<int> initial, final;
    std::vector<std::vector<int>> targets;
    Rows enabled;
    const Word *check;
    Table(int n, int cells, int k, int m, const Fact *f, const int *x, const int *y,
          const Event *e, const Word *p, int steps, const int *ids, int words, bool joint=false,
          const Word *order=nullptr)
        : clauses(n,k,m,x,y,e,ids,words,joint,order), steps(steps), facts(f), initial(cells,-1), final(cells,-1), targets(n), enabled(n), check(p) {
        for (int j=0;j<k;++j) {
            initial[f[x[j]].site]=x[j]; final[f[y[j]].site]=y[j];
        }
        for (int j=0;j<m;++j) {
            auto [a,b,c,d]=e[j];
            enabled.put(a,b);
            enabled.put(b,a);
            targets[a].push_back(c);
            targets[b].push_back(d);
        }
        for (auto &t:targets) {
            std::sort(t.begin(),t.end());
            t.erase(std::unique(t.begin(),t.end()),t.end());
        }
    }
};

struct State {
    Pending pending;
    Table &t;
    std::vector<int> pos;
    std::vector<Word> current;
    explicit State(Table &table) : pending(table.clauses,table.steps),t(table),pos(t.initial),current(t.enabled.stride) {
        for (int a:pos) if (a>=0) flip(a);
    }
    void flip(int a) { current[a/64]^=Rows::bit(a); }
    void change(Move m, bool forward) {
        if (m.id>=0) {
            if (forward) pending.advance(m.id,m.c,m.d);
            else --pending.depth;
        }
        flip(m.a); flip(m.b); flip(m.c); flip(m.d);
        pos[m.u]=forward ? m.d : m.a;
        pos[m.v]=forward ? m.c : m.b;
    }
    bool compatible(Move m) {
        if (m.id>=0 && !pending.accepts(m.id,m.c,m.d)) return false;
        if (!t.check) return true;
        int k=t.enabled.stride;
        const Word *l=t.check+k*m.c, *r=t.check+k*m.d;
        if (!(l[m.d/64] & Rows::bit(m.d))) return false;
        for (int i=0;i<k;++i) {
            Word bad=current[i] & ~(l[i]&r[i]);
            if (i==m.a/64) bad &= ~Rows::bit(m.a);
            if (i==m.b/64) bad &= ~Rows::bit(m.b);
            if (bad) return false;
        }
        return true;
    }
};

struct Work {
    Counts nodes=0, offered=0, rejected=0, branches=0, children=0;
};

struct Cut {
    State &s;
    Work &w;
    std::vector<int> num, low, stack, part;
    int clock=0;
    bool found=false;
    std::vector<Move> best;
    std::vector<int> *sites;
    Cut(State &s, Work &w, std::vector<int> *sites=nullptr)
      : s(s),w(w),num(s.pos.size()),low(num),part(num),sites(sites) {}
    // A sink component suffices. A smaller one discards more commuting orders.
    void visit(int u) {
        num[u]=low[u]=++clock;
        stack.push_back(u);
        for (int c:s.t.targets[s.pos[u]]) {
            int v=s.t.facts[c].site;
            if (s.pos[v]==s.t.final[v]) continue;
            if (!num[v]) {
                visit(v);
                low[u]=std::min(low[u],low[v]);
            } else if (!part[v]) low[u]=std::min(low[u],num[v]);
        }
        if (low[u]!=num[u]) return;
        int begin=int(stack.size());
        do { part[stack[--begin]]=num[u]; } while (stack[begin]!=u);
        // Establish closure before doing the more expensive move checks.
        for (int i=begin;i<int(stack.size());++i) {
            for (int c:s.t.targets[s.pos[stack[i]]]) {
                int y=s.t.facts[c].site;
                if (s.pos[y]!=s.t.final[y] && part[y]!=num[u]) {
                    stack.resize(begin);
                    return;
                }
            }
        }
        std::vector<Move> ballot;
        for (int i=begin;i<int(stack.size());++i) {
            int x=stack[i], a=s.pos[x];
            for (int c:s.t.targets[a]) {
                int y=s.t.facts[c].site, b=s.pos[y];
                if (b==s.t.final[y]) continue;
                if (x>=y || !s.t.enabled.has(a,b)) continue;
                for (int d:s.t.targets[b]) if (s.t.facts[d].site==x) {
                    Move m{x,y,a,b,c,d,s.t.clauses.event(a,b)};
                    ++w.offered;
                    if (s.compatible(m)) ballot.push_back(m);
                    else ++w.rejected;
                }
            }
        }
        if (!found || ballot.size()<best.size()) {
            if (sites) sites->assign(stack.begin()+begin, stack.end());
            best=std::move(ballot);
            found=true;
        }
        stack.resize(begin);
    }
    std::vector<Move> run() {
        ++w.nodes;
        std::fill(num.begin(),num.end(),0);
        std::fill(part.begin(),part.end(),0);
        clock=0; found=false; best.clear();
        for (int i=0;i<int(num.size());++i)
            if (!num[i] && s.pos[i]!=s.t.final[i]) visit(i);
        w.branches += best.size()>1;
        w.children += best.size();
        return std::move(best);
    }
};

struct Frame { std::vector<Move> menu; int next=0; };
int walk(Table &table, int steps, int cap, Word key, int *word, Work &w) {
    State s(table);
    Cut cut(s,w);
    std::mt19937_64 rng(key);
    std::vector<Frame> path;
    while (true) {
        if (s.pos==table.final) return int(path.size())==steps ? 1 : -1;
        if (w.nodes>=cap || int(path.size())>=steps) return 0;
        auto moves=cut.run();
        if (moves.size()>1) std::shuffle(moves.begin(),moves.end(),rng);
        path.push_back({std::move(moves),0});
        while (path.back().next==int(path.back().menu.size())) {
            path.pop_back();
            if (path.empty()) return -1;
            const Frame &last=path.back();
            s.change(last.menu[last.next-1],false);
        }
        auto &f=path.back();
        auto m=f.menu[f.next++];
        int i=2*(int(path.size())-1);
        word[i]=m.u; word[i+1]=m.v;
        s.change(m,true);
    }
}
}

extern "C" void shuttle_walk(int n, int cells, int k, int m, int steps, int cap,
        int tries, int stride, const shuttle::Fact *facts, const int *first, const int *last,
        const shuttle::Event *ops, const uint64_t *rows, const uint64_t *keys, int *words,
        int64_t *counts, const int *ids) {
    shuttle::Table t(n,cells,k,m,facts,first,last,ops,rows,steps,ids,stride);
    for (int i=0;i<tries;++i) {
        shuttle::Work w;
        int r=shuttle::walk(t,steps,cap,keys[i],words+2*i*steps,w);
        int64_t *o=counts+6*i;
        o[0]=r; o[1]=w.nodes; o[2]=w.offered; o[3]=w.rejected;
        o[4]=w.branches; o[5]=w.children;
    }
}
