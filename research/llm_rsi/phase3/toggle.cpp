// Exact first and second differences for toggling optional rewrite rules.
#include "rewrite.cpp"

namespace {
// Terminal rule ids >= count are visible to the observer but not installed.
// This also handles alternatives that are suffixes of one another.
struct Switches {
    Trie trie;
    int count,base;
    std::vector<int> terminals,touched;
    std::vector<int64_t> hits;
    std::vector<Byte> scratch,todo;
    int64_t* work;

    Switches(int m,int r,int k,const Byte* rules,int b,int width,const Byte* active,int64_t* work)
      :trie(m,k,rules), count(r),base(b),hits(2*r,0),scratch(width),work(work) {
        for(int j=0;j<count;++j) {
            trie.add(j);
            if(j<base) continue;
            const Byte* u=trie.left(j);
            int last=u[0],anchor=u[last]/m,p=0;
            for(int h=last;h>0;--h) p=trie.nodes[p].next[trie.link(u[h],anchor)];
            terminals.push_back(p);
            if(!active[j-base]) flip(j-base);
        }
    }
    int size() const { return count-base; }
    void flip(int i) {
        auto& id=trie.nodes[terminals[i]].match;
        id=id<count?id+count:id-count;
    }
    int run(const Byte* word,int n,int order,std::vector<Byte>* seen=nullptr) {
        ++work[order];
        work[3+order]+=n;
        // For the final pair replay there is no need to observe firings.
        if(!seen) return compile(trie,count,2*count,word,n,scratch.data(),todo,touched,hits.data());
        int result=compile(trie,count,-1,word,n,scratch.data(),todo,touched,hits.data());
        for(int i=0;i<size();++i) {
            int j=base+i;
            (*seen)[i]=hits[j] || hits[count+j];
            hits[j]=hits[count+j]=0;
        }
        return result;
    }
};
}

extern "C" int toggle(int m,int r,int k,const Byte* rules,int b,const Byte* active,
                      int batch,int width,const Byte* words,int64_t* one,int64_t* two,
                      int64_t* opened,int64_t* work) {
    Switches bank(m,r,k,rules,b,width,active,work);
    int d=r-b;
    std::vector<Byte> seen(d),newly(d);
    std::vector<int> length(d);
    for(int row=0;row<batch;++row) {
        const Byte* word=words+row*width;
        int n=0;
        while(n<width && word[n]!=255) ++n;
        int start=bank.run(word,n,0,&seen);
        if(start<0) return row+1;
        work[6]+=start;
        for(int i=0;i<d;++i) {
            length[i]=start;
            if(!seen[i]) continue;
            bank.flip(i);
            int a=bank.run(word,n,1,&newly);
            if(a<0) return row+1;
            one[i]+=start-a;
            length[i]=a;
            for(int j=0;j<d;++j) {
                // Both seen: use the larger index as the first toggle.
                if((seen[j] && j>=i) || (!seen[j] && !newly[j])) continue;
                int joint=a;
                if(newly[j]) {
                    bank.flip(j);
                    joint=bank.run(word,n,2);
                    bank.flip(j);
                    if(joint<0) return row+1;
                }
                int diff=a+(seen[j]?length[j]:start)-start-joint;
                two[i*d+j]+=diff;
                two[j*d+i]+=diff;
                if(!seen[j]) opened[i*d+j]+=diff;
            }
            bank.flip(i);
        }
    }
    return 0;
}

extern "C" int ballots(int m,int r,int k,const Byte* rules,int b,int choices,
                       const Byte* masks,int batch,int width,const Byte* words,
                       int64_t* results) {
    int64_t work[7]={};
    Switches bank(m,r,k,rules,b,width,masks,work);
    for(int q=0;q<choices;++q) {
        if(q) {
            const Byte* mask=masks+q*(r-b);
            for(int i=0;i<r-b;++i) if(mask[i]!=mask[i-(r-b)]) bank.flip(i);
        }
        for(int row=0;row<batch;++row) {
            const Byte* word=words+row*width;
            int n=0;
            while(n<width && word[n]!=255) ++n;
            int result=bank.run(word,n,2);
            if(result<0) return row+1;
            results[q*batch+row]=result;
        }
    }
    return 0;
}
