// Public short-run instruments. Ordinary construction and scoring omit this hook.
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
// First and best clashes, sum of best, sum of current, time of last
// record, moves, distinct vertices, recent repeats and uphill steps.
thread_local std::array<int, 9> trace;
thread_local int previous;

void record_step(int t, int n, int bad, int best, int stale, int last, int visits) {
    if (!t) trace[0]=bad;
    trace[1]=best;
    trace[2]+=best;
    trace[3]+=bad;
    if (!stale) trace[4]=t;
    trace[5]+=bad>0;
    trace[6]+=bad && !visits;
    trace[7]+=bad && t-last<=3;
    trace[8]+=(t>0 && bad>previous);
    previous=bad;
}
}
#define RSI_TRACE_STEP record_step
#include "construct.cpp"

extern "C" int telemetry(int n, int m, const int *edges, int budget,
                         uint64_t seed, const int *code, int *out) {
    if (budget<1 || budget>n || n>2000 || m>20000) return -1;
    trace.fill(0);
    int bad=construct(n, m, edges, budget, seed, code, out);
    std::copy(trace.begin(),trace.end(),out+n);
    return bad;
}
