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
    int match(const Byte* out,int end) const {
        int p=0,anchor=out[end-1]/m;
        while(end) {
            p=nodes[p].next[link(out[--end],anchor)];
            if(!p || nodes[p].match>=0) return nodes[p].match;
        }
        return -1;
    }
};
}

extern "C" int normalize(int m,int r,int k,const Byte* rules,int batch,int width,
                         Byte* words,int64_t* hits) {
    Trie trie(m,k,rules);
    for(int i=0;i<r;++i) trie.add(i);
    std::vector<Byte> todo;
    for(int row=0;row<batch;++row) {
        Byte* out=words+row*width;
        int n=0;
        while(n<width && out[n]!=255) ++n;
        todo.assign(out,out+n);
        std::reverse(todo.begin(),todo.end());
        int end=0,steps=0;
        while(!todo.empty()) {
            out[end++]=todo.back();
            todo.pop_back();
            int id=trie.match(out,end);
            if(id<0) continue;
            if(++steps>1000000) return row+1;
            ++hits[id];
            const Byte* u=trie.left(id);
            const Byte* v=u+k;
            int shift=out[end-1]-u[u[0]];
            end-=u[0];
            for(int h=v[0];h>0;--h) todo.push_back(v[h]+shift);
        }
        std::fill(out+end,out+width,Byte(255));
    }
    return 0;
}
