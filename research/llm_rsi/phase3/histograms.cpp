// Conditional rank counts for all kernels in a permutation profile.
#include <cstdint>
#include <vector>

extern "C" int histograms(int n, const int32_t* masks, int64_t* hist) {
    if (n < 1 || n > 12) return -1;
    const int full = (1 << n) - 1;
    std::vector<int64_t> pre(full + 1), post(full + 1);
    pre[0] = post[full] = 1;
    for (int s = 0; s < full; ++s) {
        if (pre[s] == 0) continue;
        int i = __builtin_popcount(s);
        for (int rest = masks[i] & (full ^ s); rest; rest &= rest - 1)
            pre[s | (rest & -rest)] += pre[s];
    }
    for (int s = full - 1; s >= 0; --s) {
        if (pre[s] == 0) continue;
        int i = __builtin_popcount(s);
        for (int rest = masks[i] & (full ^ s); rest; rest &= rest - 1) {
            int j = __builtin_ctz(rest);
            auto ways = post[s | (1 << j)];
            post[s] += ways;
            hist[i*n+j] += pre[s] * ways;
        }
    }
    return pre[full] == post[0] && pre[full] > 0 ? 0 : -1;
}
