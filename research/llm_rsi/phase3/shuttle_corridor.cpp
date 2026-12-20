// For every proposed order i <= j, can each token fit its whole path
// before, between and after the two events? Run all j in parallel.
#include "shuttle_fast.cpp"

namespace corridor {
using namespace shuttle;

struct Arc { int u, v, event, layer; };
struct Path {
    int size=0, start, goal;
    std::vector<Arc> arcs;
    std::vector<Word> dirty;
};

struct Sweep {
    int m, w;
    Rows later, earlier, transpose;
    std::vector<Word> live, pending, same, state;
    Counts groups=0, visits=0, work=0;

    explicit Sweep(int m): m(m), w((m+63)/64), later(m), earlier(m), transpose(m),
        live(w), pending(w), same(w) {}

    void load(const Word *r) {
        std::fill(live.begin(),live.end(),0);
        std::fill(earlier.data.begin(),earlier.data.end(),0);
        std::copy_n(r,m*w,later.data.data());
        for (int i=0;i<m;i++) {
            if (later.has(i,i)) live[i/64]|=Rows::bit(i);
            for (int b=0;b<w;b++) {
                Word x=later.row(i)[b];
                while (x) {
                    earlier.put(64*b+__builtin_ctzll(x),i);
                    x&=x-1;
                }
            }
        }
    }

    Word *masks(int u) { return state.data()+3*w*u; }

    // The three masks allow a prefix to end in stage <= 0, <= 1, <= 2.
    // All pivots with identical permissions on this token share the result.
    template<bool reverse>
    void apply(const Path &p, Word *out, bool all) {
        pending=all ? live : p.dirty;
        state.resize(3*w*p.size);
        for (int first=0;first<w;first++) while (pending[first]) {
            int i=first*64+__builtin_ctzll(pending[first]);
            ++groups;
            same=pending;
            std::fill(state.begin(),state.end(),0);
            std::fill_n(masks(reverse ? p.goal : p.start),3*w,~Word(0));
            for (size_t k=0;k<p.arcs.size();k++) {
                auto arc=p.arcs[reverse ? p.arcs.size()-1-k : k];
                int g=arc.event;
                if (!later.has(g,g)) continue;
                ++visits;
                const Word *hi=reverse ? earlier.row(g) : later.row(g);
                const Word *lo=reverse ? later.row(g) : earlier.row(g);
                Word early=-Word(bool(hi[first]&Rows::bit(i)));
                Word late=-Word(bool(lo[first]&Rows::bit(i)));
                const Word *a=masks(reverse ? arc.v : arc.u);
                Word *b=masks(reverse ? arc.u : arc.v);
                for (int j=0;j<w;j++) {
                    same[j]&=~((hi[j]^early)|(lo[j]^late));
                    Word left=a[j]&early&hi[j];
                    Word middle=left|(a[j+w]&late&hi[j]);
                    b[j]|=left;
                    b[j+w]|=middle;
                    b[j+2*w]|=middle|(a[j+2*w]&late&lo[j]);
                }
            }
            const Word *support=masks(reverse ? p.start : p.goal)+2*w;
            for (int b=first;b<w;b++) {
                pending[b]&=~same[b];
                for (Word x=same[b];x;x&=x-1) {
                    Word *row=out+w*(64*b+__builtin_ctzll(x));
                    for (int j=0;j<w;j++) row[j]&=support[j];
                    ++work;
                }
            }
        }
    }

    void check(Path &p, Word *out) {
        int changed=0, total=0;
        for (int b=0;b<w;b++) {
            p.dirty[b]&=live[b];
            changed+=__builtin_popcountll(p.dirty[b]);
            total+=__builtin_popcountll(live[b]);
        }
        if (!changed) return;
        // An unchanged pair at this token already has a surviving path.
        // Revisit changed pivots on both ends, or all rows if that's cheaper.
        bool all=2*changed>=total;
        apply<false>(p,out,all);
        if (!all) apply<true>(p,transpose.data.data(),false);
        std::fill(p.dirty.begin(),p.dirty.end(),0);
    }

    Counts finish(Word *r, std::vector<Path> &paths, const int *owner, const Event *ops) {
        for (int i=0;i<m;i++) for (int b=0;b<w;b++) {
            Word gone=earlier.row(i)[b]&~transpose.row(i)[b];
            for (Word x=gone;x;x&=x-1)
                r[(64*b+__builtin_ctzll(x))*w+i/64]&=~Rows::bit(i);
        }
        for (int i=0;i<m;i++)
            if (!(r[i*w+i/64]&Rows::bit(i))) live[i/64]&=~Rows::bit(i);
        Counts lost=0;
        auto changed=[&](int e, int b, Word x) {
            paths[owner[ops[e].a]].dirty[b]|=x;
            paths[owner[ops[e].b]].dirty[b]|=x;
        };
        for (int i=0;i<m;i++) {
            bool keep=live[i/64]&Rows::bit(i);
            for (int b=0;b<w;b++) {
                r[i*w+b]&=keep ? live[b] : 0;
                Word gone=later.row(i)[b]^r[i*w+b];
                if (!gone) continue;
                lost+=__builtin_popcountll(gone);
                changed(i,b,gone);
                for (Word x=gone;x;x&=x-1) {
                    int j=64*b+__builtin_ctzll(x);
                    changed(j,i/64,Rows::bit(i));
                    earlier.row(j)[i/64]&=~Rows::bit(i);
                }
            }
        }
        std::copy_n(r,m*w,later.data.data());
        return lost;
    }
};
}

extern "C" int corridor_sweeps(int n, int m, int k, int count, int limit,
        const int *owner, const int *depth, const int *start, const int *goal,
        const shuttle::Event *ops, const int *order, uint64_t *r, int64_t *stats) {
    using namespace corridor;
    std::vector<Path> paths(k);
    std::vector<int> id(n);
    for (int i=0;i<n;i++) id[i]=paths[owner[i]].size++;
    for (int j=0;j<k;j++) {
        paths[j].start=id[start[j]];
        paths[j].goal=id[goal[j]];
    }
    for (int g=0;g<m;g++) {
        auto [a,b,c,d]=ops[g];
        paths[owner[a]].arcs.push_back({id[a],id[c],g,depth[a]});
        paths[owner[b]].arcs.push_back({id[b],id[d],g,depth[b]});
    }
    for (auto &p:paths)
        std::sort(p.arcs.begin(),p.arcs.end(),[](Arc a, Arc b){return a.layer<b.layer;});
    Sweep s(m);
    s.load(r);
    for (auto &p:paths) p.dirty=s.live;
    for (int it=0;it<limit;it++) {
        s.transpose.data=s.earlier.data;
        for (int j=0;j<count;j++) s.check(paths[order[j]],r);
        *stats++=s.groups;
        *stats++=s.visits;
        *stats++=s.work;
        Counts lost=s.finish(r,paths,owner,ops);
        *stats++=lost;
        if (!lost) return it+1;
    }
    return limit;
}
