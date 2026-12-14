// Compare two deterministic reducers with a common mandatory prefix.
// Use the same suffix priority and translation table as the main compiler.
#include "rewrite.cpp"

namespace {
struct Cursor {
    std::vector<Byte> out,todo;
    int steps=0;
    void start(const Byte* word,int n) {
        steps=0;
        out.clear();
        todo.assign(word,word+n);
        std::reverse(todo.begin(),todo.end());
    }
    void apply(const Trie& trie,int id) {
        const auto* u=trie.left(id);
        const auto* v=u+trie.k;
        int shift=out.back()-u[u[0]];
        out.resize(out.size()-u[0]);
        for(int h=v[0];h>0;--h) todo.push_back(v[h]+shift);
        ++steps;
    }
};

struct Pair {
    const Trie& trie;
    int total;
    std::vector<int> touch;

    int choice(const Cursor& s,int limit) {
        // admit=total is out of range and disables opportunity logging.
        return trie.match(s.out.data(),s.out.size(),limit,total,nullptr,touch);
    }
    int pop(Cursor& s,int limit) {
        s.out.push_back(s.todo.back());
        s.todo.pop_back();
        return choice(s,limit);
    }

    int finish(Cursor& s,int limit) {
        // Only continue from the unconsumed input. Never re-read the stack.
        while(!s.todo.empty()) {
            int id=pop(s,limit);
            if(id>=0) s.apply(trie,id);
            if(s.steps>1000000) return -1;
        }
        return s.out.size();
    }
};
}

// gain and events each have two rows. In the first replace the next full
// action with a skip on the small reducer's path. In the second do the dual.
extern "C" int credit(int m,int r,int k,const Byte* rules,int active,int batch,int width,
                      int first,const Byte* words,int64_t* gain,int64_t* events,int64_t* stats) {
    Trie trie(m,k,rules);
    for(int i=0;i<r;++i) trie.add(i);
    Pair model{trie,r,{}};
    Cursor s,temp;
    std::vector<Byte> visible(r);
    for(int row=0;row<batch;++row) {
        int64_t* counts=stats+row*10;
        const Byte* word=words+row*width;
        int n=0;
        while(n<width && word[n]!=255) ++n;
        std::fill(visible.begin(),visible.end(),Byte(0));
        for(int dir=first;dir<2;++dir) {
            int opposite=dir?active:r;
            s.start(word,n);
            int value=model.finish(s,opposite);
            if(value<0) return row+1;
            counts[1-dir]=value;
            counts[2+dir]+=s.steps;
            s.start(word,n);
            while(!s.todo.empty()) {
                int id=model.pop(s,r);
                if(id<0) continue;
                int pick=(id<active || dir)?id:model.choice(s,active);
                if(pick>=0) s.apply(trie,pick);
                if(s.steps>1000000) return row+1;
                if(id<active) continue;
                // Terminal value if we switch policies after this decision.
                temp=s;
                int after=model.finish(temp,opposite);
                if(after<0) return row+1;
                int d=dir?value-after:after-value;
                counts[2+dir]+=temp.steps-s.steps;
                counts[4+dir]+=s.todo.size();
                int i=dir*(r-active)+id-active;
                gain[i]+=d;
                ++events[i];
                if(!dir) visible[id]=1;
                if(dir && first==0 && !visible[id]) {
                    ++counts[6];
                    counts[7]+=d;
                }
                if(!dir && trie.left(id)[0]==trie.left(id)[k]) {
                    ++counts[8];
                    counts[9]+=d;
                }
                value=after;
            }
            if(first==1) counts[1]=value;
            if(value!=int(s.out.size())) return row+1;
        }
    }
    return 0;
}
