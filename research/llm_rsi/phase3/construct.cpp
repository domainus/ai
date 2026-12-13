// Construct one assignment before calling the same fixed repair loop.
#include "repair.cpp"

namespace {
int weighted(const int *code, const int *values) {
    return code[0]*values[code[1]] + code[2]*values[code[3]] + code[4]*values[code[5]];
}
}

extern "C" int construct(int n, int m, const int *edges, int budget, uint64_t seed,
                         const int *code, int *out) {
    for (int k=0; k<6; ++k)
        if (unsigned(code[2*k+1])>=7 || code[2*k]<-9 || code[2*k]>9) return -1;
    std::vector<std::vector<int>> adj(n);
    for (int j=0; j<m; ++j) {
        int u=edges[2*j], v=edges[2*j+1];
        adj[u].push_back(v); adj[v].push_back(u);
    }
    std::vector<int> color(n, -1), sat(n), seen(n);
    std::array<int,3> population{};
    std::vector<std::array<int,3>> clash(n);
    const uint64_t key=mix(seed ^ 0x2c5bef19f084a1d3ULL);
    for (int t=0; t<n; ++t) {
        int chosen=-1;
        int64_t high=INT64_MIN;
        for (int v=0; v<n; ++v) {
            int degree=int(adj[v].size()), tight=0, touched=0;
            for (int u:adj[v]) {
                tight+=color[u]==-1 && sat[u]==2;
                touched+=color[u]==-1 && sat[u]>=1;
            }
            const int vertex[] = {sat[v], degree, seen[v], degree-seen[v], tight, touched,
                                  int(sat[v]==2)};
            const int64_t rank=int64_t(weighted(code,vertex))*4294967296LL+
                               int64_t(mix(key+uint64_t(t)*n+v)>>32);
            if (color[v]==-1 && rank>high) {
                high=rank; chosen=v;
            }
        }
        int paint=-1;
        high=INT64_MIN;
        const auto &bad=clash[chosen];
        const int least=std::min({bad[0],bad[1],bad[2]});
        for (int c=0; c<3; ++c) {
            int kills=0, forces=0, blocks=0, reused=0, shared=0;
            for (int u:adj[chosen]) {
                const bool loses=color[u]==-1 && !clash[u][c];
                kills+=loses && sat[u]==2;
                forces+=loses && sat[u]==1;
                blocks+=loses;
                reused+=color[u]==-1 && clash[u][c]>0;
                if (color[u]==-1) shared+=clash[u][c];
            }
            const int hue[] = {kills, forces, blocks, reused, shared, population[c],
                               int(population[c]==0)};
            const int64_t rank=int64_t(weighted(code+6,hue))*4294967296LL+
                               int64_t(mix(key+uint64_t(n)*n+3*t+c)>>32);
            if (bad[c]==least && rank>high) {
                high=rank; paint=c;
            }
        }
        ++population[paint];
        color[chosen]=paint;
        for (int v:adj[chosen]) {
            ++seen[v];
            sat[v]+=clash[v][paint]++==0;
        }
    }
    return improve(n,m,edges,budget,seed,code+12,out,color.data());
}
