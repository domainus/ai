// Pair closure. A set bit means "not ruled out", never "verified".
#include <algorithm>
#include <cstdint>
#include <vector>

namespace shuttle {
using Word = uint64_t;
using Counts = int64_t;
struct Event { int a, b, c, d; };
struct Fact { int token, site; };

struct Rows {
    int stride;
    std::vector<Word> data;
    explicit Rows(int n) : stride((n+63)/64), data(n*stride) {}
    Word *row(int i) { return data.data() + i*stride; }
    bool has(int i, int j) { return (row(i)[j/64] >> (j%64)) & 1; }
    static Word bit(int i) { return Word(1) << (i%64); }
    void put(int i, int j) { row(i)[j/64] |= bit(j); }

    bool apply(int a, int b, int c, int d, const Word *keep) {
        if (!has(a,b)) return false;
        bool changed = !has(c,d);
        if (changed) {
            put(c,c); put(c,d); put(d,c); put(d,d);
        }
        Word *x=row(a), *y=row(b), *u=row(c), *v=row(d);
        for (int t=0; t<stride; ++t) {
            Word fresh = (x[t] & y[t]) & ~(u[t] & v[t]);
            if (keep) fresh &= keep[t];
            if (t==a/64) fresh &= ~bit(a);
            if (t==b/64) fresh &= ~bit(b);
            if (!fresh) continue;
            changed=true;
            u[t] |= fresh;
            v[t] |= fresh;
            while (fresh) {
                int j=t*64 + __builtin_ctzll(fresh);
                put(j,c); put(j,d);
                fresh &= fresh-1;
            }
        }
        return changed;
    }
};

// A swap needs a simultaneous placement of all other tokens.
// Fact rows use dense indices, while token and site labels can include holes.
struct Support {
    const Fact *facts;
    std::vector<int> labels, owner;
    std::vector<Counts> tag, occupied, mark;
    std::vector<std::vector<int>> choices;
    Counts epoch=0, turn=0;
    Support(int cells, int k, const int *start, const Fact *facts)
      : facts(facts), owner(cells), tag(cells), occupied(cells), mark(cells), choices(cells) {
        for (int i=0;i<k;++i) labels.push_back(facts[start[i]].token);
    }
    bool augment(int i) {
        for (int u:choices[i]) {
            if (mark[u]==turn) continue;
            mark[u]=turn;
            if (owner[u]<0 || augment(owner[u])) {
                owner[u]=i;
                return true;
            }
        }
        return false;
    }
    // Each placement in the frame needs a coexisting location for
    // each of the other tokens. One round is sound, even using stale
    // domains. The outer closure revisits every changed intersection.
    void restrict_frame(Event e, Rows &f, Rows &b, Word *mask, bool &changed) {
        for (int x:labels) choices[x].clear();
        for (int t=0;t<f.stride;t++) {
            Word z=mask[t];
            while (z) {
                int i=64*t+__builtin_ctzll(z);
                choices[facts[i].token].push_back(i);
                z &= z-1;
            }
        }
        for (int x:labels) {
            if (x==facts[e.a].token || x==facts[e.b].token ||
                choices[x].empty() || choices[x].size()>4) continue;
            for (int t=0;t<f.stride;t++) {
                Word ok=0;
                for (int i:choices[x]) ok|=f.row(i)[t]&b.row(i)[t];
                if (mask[t]&~ok) {
                    mask[t] &= ok;
                    changed=true;
                }
            }
        }
    }
    bool exists(Event e, Rows &f, Rows &b, bool match, const Word *mask) {
        ++epoch;
        int i=facts[e.a].token, j=facts[e.b].token;
        int u=facts[e.a].site, v=facts[e.b].site;
        if (match) {
            std::fill(owner.begin(),owner.end(),-1);
            for (int x:labels) choices[x].clear();
        }
        const Word *p=f.row(e.a), *q=f.row(e.b), *r=b.row(e.c), *s=b.row(e.d);
        for (int t=0;t<f.stride;++t) {
            Word both=mask ? mask[t] : (p[t]&q[t]&r[t]&s[t]);
            while (both) {
                auto [x,y]=facts[64*t+__builtin_ctzll(both)];
                both &= both-1;
                if (x==i || x==j || y==u || y==v) continue;
                tag[x]=epoch;
                occupied[y]=epoch;
                if (match) choices[x].push_back(y);
            }
        }
        for (int x:labels) {
            if (x!=i && x!=j && tag[x]!=epoch) return false;
            if (x!=u && x!=v && occupied[x]!=epoch) return false;
        }
        if (match) for (int x:labels) if (x!=i && x!=j) {
            ++turn;
            if (!augment(x)) return false;
        }
        return true;
    }
};

struct Filter {
    int n, k;
    const int *start, *end;
    const Event *moves;
    std::vector<int> live;
    Rows pairs;
    std::vector<Word> keep;
    std::vector<char> seen;
    Counts passes=0, visits=0, checks=0;
    Filter(int n, int k, int m, const int *x, const int *y, const Event *e)
        : n(n), k(k), start(x), end(y), moves(e), pairs(n), seen(n) {
        for (int j=0; j<m; ++j) live.push_back(j);
    }
    bool test(int a, int b, int width) {
        return width==2 ? pairs.has(a,b) : (seen[a] && seen[b]);
    }
    bool sweep(bool reverse, int width) {
        const int *x = reverse ? end : start, *y = reverse ? start : end;
        if (width==2) {
            std::fill(pairs.data.begin(),pairs.data.end(),0);
            for (int i=0; i<k; ++i)
                for (int j=0; j<k; ++j) pairs.put(x[i],x[j]);
        } else {
            std::fill(seen.begin(),seen.end(),0);
            for (int i=0; i<k; ++i) seen[x[i]]=1;
        }
        bool changed=true;
        while (changed) {
            ++passes;
            visits += live.size();
            changed=false;
            for (int id:live) {
                auto [a,b,c,d]=moves[id];
                if (reverse) { std::swap(a,c); std::swap(b,d); }
                if (width==2) changed |= pairs.apply(a,b,c,d,keep.empty()?nullptr:keep.data()+id*pairs.stride);
                else if (seen[a] && seen[b] && !(seen[c] && seen[d])) {
                    changed=true; seen[c]=seen[d]=1;
                }
            }
        }
        for (int i=0; i<k; ++i)
            for (int j=(width==2 ? 0 : i); j<=i; ++j)
                if (!test(y[i],y[j],width)) return false;
        live.erase(std::remove_if(live.begin(), live.end(), [&](int id) {
            auto [a,b,c,d]=moves[id];
            return !(reverse ? test(c,d,width) : test(a,b,width));
        }),live.end());
        return true;
    }
    bool persist(Support &s, int width) {
        Rows forward(n);
        if (width>=5) keep.assign((live.empty()?0:live.back()+1)*pairs.stride,~Word(0));
        for (;;) {
            auto before=live.size();
            if (!sweep(false,2)) return false;
            forward.data.swap(pairs.data);
            if (!sweep(true,2)) return false;
            bool changed=false;
            live.erase(std::remove_if(live.begin(), live.end(), [&](int id) {
                ++checks;
                if (width<5) return !s.exists(moves[id],forward,pairs,width==4,nullptr);
                auto [a,b,c,d]=moves[id];
                Word *ptr=keep.data()+id*pairs.stride;
                for (int t=0;t<pairs.stride;++t) {
                    Word z=forward.row(a)[t]&forward.row(b)[t]&pairs.row(c)[t]&pairs.row(d)[t];
                    if (ptr[t]&~z) {ptr[t]&=z;changed=true;}
                }
                if (width==6) s.restrict_frame(moves[id],forward,pairs,ptr,changed);
                return !s.exists(moves[id],forward,pairs,false,ptr);
            }),live.end());
            if (!changed && before==live.size()) {
                if (width>=5) for (size_t i=0;i<pairs.data.size();i++)
                    pairs.data[i]&=forward.data[i];
                return true;
            }
        }
    }
    bool narrow(int width) {
        for (;;) {
            auto before=live.size();
            if (!sweep(false,width) || !sweep(true,width)) return false;
            if (before==live.size()) return true;
        }
    }
};
}

extern "C" int shuttle_filter(int n, int k, int m, int width, int cells,
        const shuttle::Fact *facts, const int *start,
        const int *end, const shuttle::Event *ops, int *ids, uint64_t *out, int64_t *work) {
    shuttle::Filter f(n,k,m,start,end,ops);
    shuttle::Support s(cells,k,start,facts);
    bool ok=width>=3 ? f.persist(s, width) : f.narrow(width);
    work[0]=f.passes; work[1]=f.visits; work[2]=f.checks;
    if (!ok) return -1;
    std::copy(f.live.begin(), f.live.end(), ids);
    if (width>=2) std::copy(f.pairs.data.begin(),f.pairs.data.end(),out);
    return int(f.live.size());
}
