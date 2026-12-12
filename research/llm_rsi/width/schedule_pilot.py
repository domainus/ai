"""Exploratory float64 design pilots on artificial permutations. No test family or checkpoints."""

import numpy as np

from research.llm_rsi.permutation.matching import graph


def weights(logits):
    w = np.exp(logits-logits.max(-1, keepdims=True))
    def forward(v):
        data = [np.ones((len(w), 1))]
        for i, (edges, _) in enumerate(graph(8)):
            left = data[-1][:, edges[:, :, 0]]
            data.append((left*v[:, i, edges[:, :, 1]]).sum(2))
        return data
    left, right, out = forward(w), forward(w[:, ::-1]), []
    for i, (_, link) in enumerate(graph(8)):
        z = left[i][:, link[:, :, 0]]*right[7-i][:, link[:, :, 1]]
        out.append(w[:, i]*z.sum(2))
    return np.stack(out, 1)/left[-1][:, None]


def simulate(arm, n=128, seed=180312, v=30, *, original=False, pressure=False):
    rng = np.random.default_rng(seed)
    y = np.arange(8)
    truth = rng.permuted(np.tile(y, (n, 1)), axis=1)
    counts = np.array([0, 216, 216, 216, 216, 192, 192, 192])
    post = np.full((n, 8, 8), 1/8)
    history = np.zeros_like(post)
    curve = []
    for g in range(1, 7):
        c = 20+(150 if arm=='fast' else v)*(g-1)
        agg = np.tile(counts,n)
        A = post.reshape(-1,8)
        B = np.repeat(post[:, 0],8,axis=0)
        idx = np.arange(n*8)
        cyclic = (idx[:,None]+y)%8
        a = (idx+A[idx[:,None],cyclic].argmax(1))%8
        w = np.where(y==a[:,None], -1, B).argmax(1)
        low = np.where((y==a[:,None]) | (y==w[:,None]), 99, A+B)
        h = (idx+low[idx[:,None],cyclic].argmin(1))%8
        if original:
            a = A.argmax(1)
            w = np.where(y==a[:,None], -1, B).argmax(1)
            h = np.where((y==a[:,None]) | (y==w[:,None]), 99, A+B).argmin(1)
            cold = (A.max(1)+B.max(1) < float(arm[8:]) if arm.startswith("adaptive")
                    else np.full(n*8, arm.startswith("cold") and g<=int(arm[4:])))
        elif arm=="adaptive":
            cold = A.max(1)+B[idx,w] < .8
        elif arm in ("switch","separate","fast","accept"):
            cold = np.full(n*8, g<=2)
        else:
            cold = np.full(n*8, arm == "broad")
        width = {"triple":3,"wide":8,"six":6}.get(arm,2)
        z = np.where(cold, np.where(agg==216,1,4),0)
        z[agg==0] = 0
        t = np.where(cold,(agg-6*z)//7,0)
        p = np.where(cold,0,agg//width)
        rcount = z+t+p
        rows = np.repeat(np.arange(n*8),rcount)
        ix = np.arange(len(rows))
        rank = ix-np.repeat(np.cumsum(rcount)-rcount,rcount)
        size = np.where(rank<t[rows],7,np.where(rank<(z+t)[rows],6,width))
        if original:
            size = np.where(rank<z[rows],6,np.where(rank<(z+t)[rows],7,width))
        a,w,h = a[rows],w[rows],h[rows]
        if arm == 'rotor' or arm == 'static':
            if arm == 'rotor':
                a,w,h=rng.permuted(np.tile(y,(len(rows),1)),axis=1)[:,:3].T
            else:
                a,w=rows%8, np.zeros(len(rows),int)
                h=1+(a%7)
        T = truth.ravel()[rows]
        mask = np.zeros((len(rows),8),bool)
        if size.max()>=6:
            # Include h and sample t-1 other distinct labels uniformly.
            noise = rng.random((len(rows),8))
            noise[ix,h] = -1
            mask = noise.argsort(1).argsort(1)<np.minimum(size[:,None],8 if original else 7)
        d = rng.integers(3,size=len(rows))
        trio = (size==3)[:,None]
        triad = (y==h[:,None]) & (trio | (d!=0)[:,None])
        triad |= (y==a[:,None]) & (trio | (d!=2)[:,None])
        triad |= (y==w[:,None]) & (trio | (d!=1)[:,None])
        mask = np.where((size<=3)[:,None],triad,mask)
        rest = (size<=3)&(rng.integers(64*g*g,size=len(rows))==0)
        mask[rest] = h[rest, None]==y
        J = np.where(mask[ix,h,None], h[:,None]!=y, mask)
        ell = J.sum(1)
        mult = np.where(J[ix,T],840,840+1680//ell)
        coin = rng.integers(840*(10+c),size=len(rows))
        choice = coin//mult
        private = np.where(choice<8,choice,np.where(choice<10,T,h))
        hit = mask[ix,private]
        obs = np.where(hit[:,None], private[:,None]==y, ~mask)
        score = (obs.sum(1)[:,None]+2*obs)*(ell[:,None]+2*(~J))
        informative = ~obs[ix,h]
        if pressure and g == 6:
            W=truth[rows//8,0]
            def charge(cell):
                active = cell.any(1)&~cell[ix,h]
                p = (cell.sum(1)+2*cell[ix,T])*(ell+2)/(ell+2*J[ix,T])
                q = (cell.sum(1)+2*cell[ix,W])*(ell+2)/(ell+2*J[ix,W])
                return p*np.log(np.where(active, p/np.maximum(q,1.e-12),1))
            lifted=charge(~mask)
            for col in range(8):
                lifted += charge(mask & (y==col))
            factor = np.log(score[ix,T]/score[ix,W])*(~obs[ix,h])
            budget = 1440*n
            print(arm, lifted.sum()/budget, factor.sum()*(10+c)/budget, ((h!=T)&(h!=W)).mean())
        if arm=="accept":
            informative &= hit
        np.add.at(history.reshape(-1,8),rows[informative],np.log(score[informative]))
        post = weights(history)
        if arm=="separate":
            z = np.exp(history-history.max(2,keepdims=True))
            post=z/z.sum(2,keepdims=True)
        if np.max(abs(post.sum(2)-1))>1e-10:
            raise ArithmeticError("normalization")
        good = np.take_along_axis(post,truth[:,:,None],axis=2)[:,:,0]
        curve.append([good[:,1:].mean(),good[:,0].mean(),
                      (post[:,0].argmax(1)==truth[:,0]).mean(),
                      (good[:,0]<.01).mean(), (1-(1-good[:,0])**64).mean(),
                      hit.mean(),cold.reshape(n,8)[:,1:].mean()])
    return np.array(curve)


if __name__ == "__main__":
    for v in (150, 30):
        for name in ("pair", "rotor", "triple", "wide", "six", "static", "accept",
                     "cold1", "cold2", "cold3", "cold6", "adaptive0.8", "adaptive1.2"):
            result = simulate(name,n=192,seed=180201,v=v,original=True)
            print(v, name, *np.round(result[-1], 5), "visits", *np.round(result[:,1], 5), flush=True)
    for name in ("switch","pair","broad","triple","wide","adaptive","rotor","static","separate","accept","fast"):
        result = np.mean([simulate(name,seed=180312+i) for i in range(8)], axis=0)
        print(name,*np.round(result[-1],6),"omitted",*np.round(result[:,1],6),flush=True)
    for key in ("switch","pair","triple","broad","wide"):
        simulate(key,n=512,seed=182002,pressure=True)
