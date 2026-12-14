// Suffix search indexed by offsets from the last gate. One trie covers
// every translation along the wire array. No speculative rewriting.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {
using Byte=uint8_t;
constexpr int SPAN=32, SYMBOLS=5;
struct Node {
    int next[(2*SPAN-1)*SYMBOLS]={};
    int match=-1;
};
struct Trie {
    int m,k;
    const Byte* rules;
    std::vector<Node> nodes{1};

    Trie(int m,int k,const Byte* rules):m(m),k(k),rules(rules) {}
    int link(int gate,int anchor) const { return (SPAN-1-anchor)*m+gate; }
    const Byte* left(int j) const {return rules+2*k*j;}
    void add(int j) {
        const Byte* u=left(j);
        int last=u[0],anchor=u[last]/m;
        int p=0;
        for(int h=last;h>0;--h) {
            int a=link(u[h],anchor);
            if(!nodes[p].next[a]) {
                nodes[p].next[a]=int(nodes.size());
                nodes.emplace_back();
            }
            p=nodes[p].next[a];
        }
        nodes[p].match=j;
    }
    int match(const Byte* out,int end,int active,int admit,
              int64_t* hits,std::vector<int>& touched) const {
        int p=0,anchor=out[end-1]/m;
        while(end) {
            p=nodes[p].next[link(out[--end],anchor)];
            if(!p) break;
            int id=nodes[p].match;
            if(id<0) continue;
            if(id<active || id==admit) return id;
            if(admit<0) {
                ++hits[id];
                if(admit==-2) touched.push_back(id);
            }
        }
        return -1;
    }
};

int compile(const Trie& trie,int active,int admit,const Byte* word,int n,Byte* out,
            std::vector<Byte>& todo,std::vector<int>& touched,int64_t* hits) {
    todo.assign(word,word+n);
    std::reverse(todo.begin(),todo.end());
    int end=0,steps=0;
    while(!todo.empty()) {
        out[end++]=todo.back();
        todo.pop_back();
        int id=trie.match(out,end,active,admit,hits,touched);
        if(id<0) continue;
        if(++steps>1000000) return -1;
        if(admit<0) ++hits[id];
        const Byte* u=trie.left(id);
        const Byte* v=u+trie.k;
        int shift=out[end-1]-u[u[0]];
        end-=u[0];
        for(int h=v[0];h>0;--h) todo.push_back(v[h]+shift);
    }
    return end;
}
}

extern "C" int normalize(int m,int r,int k,const Byte* rules,int batch,int width,
                         Byte* words,int64_t* hits,int active,int replay,int64_t* gain) {
    Trie trie(m,k,rules);
    for(int i=0;i<r;++i) trie.add(i);
    std::vector<Byte> todo,original(width),scratch(width);
    std::vector<int> touched;
    for(int row=0;row<batch;++row) {
        Byte* out=words+row*width;
        int n=0;
        while(n<width && out[n]!=255) ++n;
        if(replay) std::copy(out,out+n,original.begin());
        touched.clear();
        int end=compile(trie,active,replay?-2:-1,out,n,out,todo,touched,hits);
        if(end<0) return row+1;
        std::fill(out+end,out+width,Byte(255));
        // With one more rule the two runs coincide until its first match.
        if(touched.empty()) continue;
        std::sort(touched.begin(),touched.end());
        touched.erase(std::unique(touched.begin(),touched.end()),touched.end());
        for(int id:touched) {
            int alt=compile(trie,active,id,original.data(),n,scratch.data(),todo,touched,hits);
            if(alt<0) return row+1;
            gain[id-active]+=end-alt;
            ++gain[r-active];  // actual word replays
        }
    }
    return 0;
}
