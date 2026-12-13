// Enumerate two-vertex separators. Reject cuts that cannot have equal mass.
// The checker separately validates the partition, edges and child images.
#include <algorithm>
#include <vector>

namespace {
struct Sweep {
    const int n, m;
    std::vector<std::vector<int>> adj;
    std::vector<int> time, end, seen;
    int step = 0, excluded = -1;
    std::vector<int> candidates;

    Sweep(int n, int m, const int *edges):
        n(n),m(m),adj(n),time(n),end(n),seen(n) {
        for (int j=0; j<m; ++j) {
            int u = edges[2*j], v = edges[2*j+1];
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
    }

    // After removing a vertex of a two-connected graph, DFS articulations
    // in the remainder are exactly its possible partners.
    int dfs(int v, int parent) {
        time[v]=++step;
        int low=time[v], components=0;
        for (int w:adj[v]) {
            if (w==parent || w==excluded) continue;
            if (time[w]) {
                low=std::min(low,time[w]);
            } else {
                int back=dfs(w,v);
                if (back>=time[v]) ++components;
                low=std::min(low,back);
            }
        }
        if (v>excluded && components==(parent<0 ? 2 : 1)) candidates.push_back(v);
        return low;
    }

    int find(int *out, int cap) {
        int total=0;
        for (int u=0; u<n-1; ++u) {
            excluded=u;
            candidates.clear();
            std::fill(time.begin(),time.end(),0);
            step=0;
            dfs(u==0 ? 1 : 0, -1);
            if (step!=n-1) return -1;  // use the general implementation
            for (int v:candidates) {
                if (std::find(adj[u].begin(),adj[u].end(),v)!=adj[u].end()) continue;
                std::fill(seen.begin(),seen.end(),0);
                seen[u]=seen[v]=2;
                int start=0;
                while (seen[start]) ++start;
                int head=0, tail=0, vol=0, links=0;
                end[tail++]=start;
                seen[start]=1;
                while (head<tail) {
                    int x=end[head++];
                    vol+=int(adj[x].size());
                    for (int w:adj[x]) {
                        if (seen[w]==2) ++links;
                        if (!seen[w]) {
                            seen[w]=1;
                            end[tail++]=w;
                        }
                    }
                }
                for (int side=0; side<=1; ++side) {
                    int k=side ? tail : n-2-tail;
                    int e=side ? (vol+links)/2 : m-(vol+links)/2;
                    if (k<2 || n-2-k<3 || 2*(2*k+2-e)!=2*n-1-m) continue;
                    if (total>=cap) return -2;
                    int *row=out+(n+2)*total++;
                    row[0]=u; row[1]=v;
                    for (int i=0; i<n; ++i) row[2+i]=int(seen[i]==side);
                }
            }
        }
        return total;
    }
};
}

extern "C" int partitions(int n, int m, const int *edges, int *out, int cap) {
    if (n<7 || n>3000 || m<1 || cap<1) return -1;
    for (int j=0; j<2*m; ++j)
        if (edges[j]<0 || edges[j]>=n) return -1;
    return Sweep(n,m,edges).find(out,cap);
}
