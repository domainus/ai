"""Count all binary witnesses through a prefix of at most two matchings."""


def mul(x,y):
    a,b,c,d=x
    e,f,g,h=y
    return (a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h)


def count_two(p):
    if len(p.layers)>2:
        raise ValueError("at most two layers")
    y=p.target
    first,last=p.layers+((),)*(2-len(p.layers))
    # One binary intermediate variable per wire. Gates join two such variables.
    adj=[[] for _ in y]
    pinned=[True]*len(y)
    def connect(i,j,m):
        tag=2*i+len(adj[i])
        adj[i].append((j,tag,m))
        a,b,c,d=m
        adj[j].append((i,tag,(a,c,b,d)))
    for i,j in first:
        connect(i,j,(1,2,0,1))
    for i,j in last:
        if y[i]>y[j]:
            return 0
        m=int(y[i]!=y[j])
        connect(i,j,(1-y[j],m,m,y[i]))
        pinned[i]=pinned[j]=False
    todo=[i for i,e in enumerate(adj) if len(e)<2]+list(range(p.n))
    visited=set()
    total=1
    for start in todo:
        if start in visited:
            continue
        path=(1,0,0,1)
        i=start
        tag=-1
        while i not in visited:
            visited.add(i)
            if pinned[i]:
                path=mul(path,(1-y[i],0,0,y[i]))
            edge=next((e for e in adj[i] if e[1]!=tag),None)
            if edge is None:
                total*=sum(path)
                break
            i,tag,m=edge
            path=mul(path,m)
        else:
            total*=path[0]+path[3]
    return total
