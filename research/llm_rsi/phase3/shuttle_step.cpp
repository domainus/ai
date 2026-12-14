// A clause contains alternative events. At least one must occur in every solution.
#include "shuttle_fast.cpp"
#include <utility>

namespace shuttle {
struct Bits {
    int size;
    std::vector<Word> data;
    Bits(int n, int size) : size(size), data(size_t(n)*size) {}
    Word *row(int i) { return data.data()+size_t(i)*size; }
    void put(int i, int j) { row(i)[j/64] |= Rows::bit(j); }
    bool joint(int i, int j, int a, int b) {
        bool changed=false;
        Word *x=row(i), *y=row(j), *left=row(a), *right=row(b);
        for (int w=0;w<size;w++) {
            Word fresh=left[w]&right[w]&~(x[w]&y[w]);
            if (fresh) {changed=true; x[w]|=fresh; y[w]|=fresh;}
        }
        return changed;
    }
    bool add(int i, int j) {
        bool changed=false;
        Word *x=row(i), *y=row(j);
        for (int b=0;b<size;b++) {
            Word fresh=y[b]&~x[b];
            if (fresh) {changed=true; x[b]|=fresh;}
        }
        return changed;
    }
};

struct Clauses {
    int size;
    std::vector<Word> low, high;
    Bits can, done;
    const Word *future;
    std::vector<std::vector<std::pair<int,int>>> index;

    Clauses(int n, int k, int m, const int *x, const int *y, const Event *e,
            const int *ids, int words, bool joint=false, const Word *order=nullptr)
        : size(words), low(size), high(size), can(order ? 0 : n,size), done(m,size), future(order), index(n) {
        if (!size) return;
        // Each clause is a contiguous bit interval within one machine word.
        // Negative entries end a clause (~event) or pad the word (INT_MIN).
        std::vector<std::vector<int>> copies(m);
        for (int j=0;j<64*size;) {
            if (ids[j]==INT32_MIN) {j=(j/64+1)*64; continue;}
            int begin=j;
            low[j/64]|=Rows::bit(j);
            while (ids[j]>=0) {
                copies[ids[j]].push_back(j);
                ++j;
            }
            copies[~ids[j]].push_back(j);
            high[j/64]|=Rows::bit(j);
            for (int i=begin;i<=j;i++) done.put(i==j ? ~ids[i] : ids[i],j);
            ++j;
        }
        for (int i=0;i<m;i++) {
            index[e[i].a].emplace_back(e[i].b,i);
            index[e[i].b].emplace_back(e[i].a,i);
        }
        if (future) return;
        Filter filter(n,k,m,x,y,e);
        filter.sweep(false,2);
        Rows forward(n);
        forward.data.swap(filter.pairs.data);
        filter.sweep(true,2);
        for (int i=0;i<m;i++) {
            auto [a,b,c,d]=e[i];
            if (copies[i].empty()) continue;
            auto mark=[&](int fact) {for (int j:copies[i]) can.put(fact,j);};
            mark(a); mark(b);
            for (int w=0;w<forward.stride;w++) {
                Word possible=forward.row(a)[w]&forward.row(b)[w]
                              &filter.pairs.row(c)[w]&filter.pairs.row(d)[w];
                while (possible) {
                    mark(64*w+__builtin_ctzll(possible));
                    possible&=possible-1;
                }
            }
        }
        // An earlier swap puts both outputs on the way to the future event.
        // The weaker check follows only one of the two paths at a time.
        bool more=true;
        while (more) {
            more=false;
            for (int i=0;i<m;i++) {
                auto [a,b,c,d]=e[i];
                if (joint) more |= can.joint(a,b,c,d);
                else {
                    more |= can.add(a,c);
                    more |= can.add(b,d);
                }
            }
        }
    }

    Word allowed(int event, int c, int d, int i) {
        return future ? future[size_t(size)*event+i] : can.row(c)[i]&can.row(d)[i];
    }
    // With a reflexive order row the proposed swap must itself still be
    // possible. The older fact-based test sees only strictly later steps.
    Word exempt(int event, int i) {return future ? 0 : done.row(event)[i];}

    int event(int a, int b) const {
        for (auto [j,i]:index[a]) if (j==b) return i;
        return -1;
    }
};

struct Pending {
    Clauses &p;
    Bits possible, needed;
    int depth=0;
    Pending(Clauses &p, int steps)
        : p(p), possible(steps+1,p.size), needed(steps+1,p.size) {
        if (!p.size) return;
        std::fill_n(possible.row(0),p.size,~Word(0));
        std::copy(p.high.begin(),p.high.end(),needed.row(0));
    }
    void advance(int event, int c, int d) {
        Word *left=possible.row(depth), *req=needed.row(depth);
        Word *hit=p.done.row(event);
        for (int i=0;i<p.size;i++) {
            left[i+p.size]=left[i]&p.allowed(event,c,d,i);
            req[i+p.size]=req[i]&~hit[i];
        }
        ++depth;
    }
    bool accepts(int event, int c, int d) {
        Word *left=possible.row(depth), *req=needed.row(depth);
        for (int i=0;i<p.size;i++) {
            Word z=left[i]&p.allowed(event,c,d,i);
            // Set every high bit to stop borrows spilling into the next
            // clause. Subtract one per clause, then restore real high bits.
            Word nonempty=((z|p.high[i])-p.low[i])|z;
            if (req[i]&~p.exempt(event,i)&~nonempty) return false;
        }
        return true;
    }
};
}
