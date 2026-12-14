// R[i,j] means event i may precede j, including equality on the diagonal.
// A deletion is a proof. A surviving bit is never a claim of feasibility.
#include "shuttle_jump.cpp"

namespace shuttle {
using Group = std::vector<int>;
struct Order {
    int m, words;
    const Event *events;
    Rows left, right;
    std::vector<Group> pred, succ;
    Set start, goal;
    std::vector<Word> lo, hi;
    Counts tests=0, joins=0, lost=0;

    Order(int n, int k, int m, const int *x, const int *y, const Event *e)
        : m(m), words((m+63)/64), events(e), left(m), right(m), pred(n), succ(n),
          start(n), goal(n), lo(words), hi(words) {
        // Use 54D's reverse closure once for every possible arrival event.
        Group ids(64*words,INT32_MIN);
        for (int i=0;i<m;i++) ids[i]=~i;
        Clauses base(n,k,m,x,y,e,ids.data(),words,true);
        for (int i=0;i<k;i++) {
            start[x[i]]=1;
            goal[y[i]]=1;
        }
        for (int i=0;i<m;i++) {
            auto [a,b,c,d]=events[i];
            succ[a].push_back(i);
            succ[b].push_back(i);
            pred[c].push_back(i);
            pred[d].push_back(i);
            for (int b=0;b<words;b++) {
                Word s=base.can.row(c)[b]&base.can.row(d)[b];
                right.row(i)[b]=s;
                while (s) {
                    left.put(64*b+__builtin_ctzll(s),i);
                    s&=s-1;
                }
            }
            right.put(i,i);
            left.put(i,i);
        }
    }

    void restrict_row(int i, Rows &r, Rows &transpose, const Word *allowed) {
        Word *row=r.row(i);
        for (int b=0;b<words;b++) {
            Word gone=row[b]&~allowed[b];
            row[b]&=allowed[b];
            lost+=__builtin_popcountll(gone);
            while (gone) {
                transpose.row(64*b+__builtin_ctzll(gone))[i/64]&=~Rows::bit(i);
                gone&=gone-1;
            }
        }
    }

    // Given i, some g in the clause must occur. For a predecessor, g<=i
    // is mandatory. A successor uses the same routine with time reversed.
    void require(int i, const Group &clause, bool prior, bool ordered, Rows &before, Rows &after) {
        ++tests;
        std::fill(lo.begin(),lo.end(),0);
        std::fill(hi.begin(),hi.end(),0);
        for (int g:clause) {
            bool early=before.has(i,g), late=!prior && after.has(i,g);
            if (!early && !late) continue;
            ++joins;
            Word *l=before.row(g), *r=after.row(g);
            for (int b=0;b<words;b++) {
                // If g must precede i, it must also precede every j after i.
                lo[b]|=l[b]|((early || !ordered) ? r[b] : 0);
                hi[b]|=r[b]|((late || !ordered) ? l[b] : 0);
            }
        }
        restrict_row(i,before,after,lo.data());
        restrict_row(i,after,before,hi.data());
    }

    void links(bool ordered) {
        for (int i=0;i<m;i++) {
            if (!right.has(i,i)) {
                std::fill(lo.begin(),lo.end(),0);
                restrict_row(i,left,right,lo.data());
                restrict_row(i,right,left,lo.data());
                continue;
            }
            auto [a,b,c,d]=events[i];
            for (int f:{a,b}) if (!start[f]) require(i,pred[f],true,ordered,left,right);
            for (int f:{c,d}) if (!goal[f]) require(i,succ[f],true,ordered,right,left);
        }
    }

    void report(Counts *out) {
        int live=0;
        Counts pairs=0;
        for (int i=0;i<m;i++) live+=right.has(i,i);
        for (auto v:right.data) pairs+=__builtin_popcountll(v);
        out[0]=live;
        out[1]=pairs;
        out[2]=tests;
        out[3]=joins;
    }
};
}

extern "C" int shuttle_order(int n, int k, int m, int ordered, int limit, int groups,
        const int *x, const int *y, const shuttle::Event *e,
        const int *indices, const int *bounds, int64_t *report, uint64_t *out) {
    shuttle::Order o(n,k,m,x,y,e);
    std::vector<shuttle::Group> clauses;
    for (int j=0;j<groups;j++) clauses.emplace_back(indices+bounds[j],indices+bounds[j+1]);
    o.report(report);
    int count=0;
    while (count<limit) {
        auto was=o.lost;
        o.links(ordered);
        for (int i=0;i<m;i++) if (o.right.has(i,i))
            for (auto &q:clauses) o.require(i,q,false,ordered,o.left,o.right);
        o.report(report+4*(++count));
        if (o.lost==was) break;
    }
    std::copy(o.right.data.begin(),o.right.data.end(),out);
    return count;
}

// Keep one row per surviving event with columns repeated in clause order.
extern "C" void shuttle_pack(int size, int k, int stride, const int *ids, const int *keep,
                            const uint64_t *rows, uint64_t *packed) {
    for (int b=0;b<size;b++) {
        int column[64], off[64], n=0;
        for (int l=0;l<64;l++) {
            int j=ids[64*b+l];
            if (j==INT32_MIN) break;
            int v=keep[j<0 ? ~j : j];
            column[l]=v/64;
            off[l]=v%64;
            ++n;
        }
        for (int i=0;i<k;i++) {
            const uint64_t *r=rows+keep[i]*stride;
            uint64_t z=0;
            for (int j=0;j<n;j++) z|=((r[column[j]]>>off[j])&1)<<j;
            packed[i*size+b]=z;
        }
    }
}

extern "C" void shuttle_ordered(int n, int cells, int k, int m, int steps, int cap,
        int tries, int stride, int jump, const shuttle::Fact *facts,
        const int *first, const int *last, const shuttle::Event *ops, const uint64_t *rows,
        const uint64_t *keys, int *words, int64_t *counts, const int *ids, const double *score,
        const uint64_t *future) {
    shuttle::Table t(n,cells,k,m,facts,first,last,ops,rows,steps,ids,stride,true,future);
    run_guides(t,m,steps,cap,tries,jump,keys,words,counts,score,nullptr,nullptr);
}
