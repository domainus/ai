// Offline search over bounded proof prefixes. Reuse the frozen interpreter.
#include "branch.cpp"

namespace {
struct Prefix {
    const int *tactics;
    const int *policies;
    int count;
    uint64_t key;
    int64_t expanded = 0;

    // cap+1 means infeasible. Any smaller number is exact.
    int best(Graph state, int depth, int cap, int *out) {
        int status=state.close();
        if(status || cap==0) return status==1 ? 0 : cap+1;
        int least=cap+1;
        int work[96];
        if(!depth) {
            for(int i=0;i<count && least>1;++i) {
                Guided attempt{tactics, policies+i*dims, key, least-1, work};
                Graph g=state;
                bool closed=attempt.visit(g);
                expanded+=attempt.used;
                if(closed) {
                    least=attempt.used;
                    std::copy_n(work,least,out);
                }
            }
            return least;
        }
        Alternatives menu(state,tactics,policies,key);
        ++expanded;
        if(menu.winner<0) return least;
        for(int i=0;i<width && least>1;++i) {
            int move=menu.items[i].move;
            bool repeat=false;
            for(int j=0;j<i;++j) if(menu.items[j].move==move) repeat=true;
            if(repeat) continue;
            Graph edge=state,equal=state;
            int a=move/limit,b=move%limit;
            edge.add(a,b);
            equal.merge(a,b);
            work[0]=move;
            int left=best(edge,depth-1,least-2,work+1);
            if(left>least-2) continue;
            int right=best(equal,depth-1,least-2-left,work+1+left);
            if(1+left+right<least) {
                least=1+left+right;
                std::copy_n(work,least,out);
            }
        }
        return least;
    }
};
}

extern "C" int prefix(int n,int m,const int *edges,const int *tactics,const int *values,
                      int cap,uint64_t key,int policies,int depth,int *output,int64_t *used) {
    Graph g;
    if(!load(g,n,m,edges) || depth<0 || depth>3 || policies<1 || cap<1 || cap>96) return -1;
    Prefix p{tactics,values,policies,key};
    int cost=p.best(g,depth,cap,output);
    *used=p.expanded;
    return cost;
}
