"""52F. A post-hoc intervention audit on the public 52E handoff."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import softplus

from . import factor_lora as lora, order as o, order_model as om, order_teach as t
from . import order_tree as f, order_trial as trial
from . import pallet_check as pc, warehouse
from .domain import HERE

KEY = 9353
SIGN = np.array([1.,0.,-1.])


def gram(head,key,ids):
    """Frobenius Gram of initial LoRA score differences, before multiplying by 1/2."""
    with torch.no_grad():
        a,_ = head.init(key)
        x = (head.residual@a)*(16/a.size(1))
        h = head.core
        r = torch.sqrt(h.square().mean(1,keepdims=True)+head.eps)
        v = (head.read-(h@head.read)[:,None]*h/(r.square()*h.size(1)))/r
        k = ((x.double()@x.double().T)*(v.double()@v.double().T)).numpy()
    left,right = ids.T
    diff = k[left]-k[right]
    result = diff[:,left]-diff[:,right]
    result[left<0,:] = result[:,left<0] = 0.
    result[right<0,:] = result[:,right<0] = 0.
    return result

def fit(head, ids, prob):
    """Optimize mean pair loss under the expected retained measure."""
    a, b = torch.from_numpy(np.maximum(ids,0).astype(np.int64)).T
    w = head.init(KEY)
    opt = torch.optim.Adam(w,lr=.002)
    left, right = torch.from_numpy(prob[:,[0,2]].astype('f')).T
    if not (left+right).sum()>0:
        raise ValueError("empty book")
    for _ in range(16):
        z = head(w)-head.base
        d = z[a]-z[b]
        loss = (left@softplus(-d)+right@softplus(d))/(left+right).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return 3*(head(w)-head.base).detach().double().numpy(), lora.digest(w)


def audit(tree, data, head):
    policy = {k[4:]:np.frombuffer(bytes.fromhex(v),'<f8') for k,v in data["policies"].items()
              if k.startswith("src_")}
    policy.update({k+"_fixed":t.FIXED[k] for k in ("advance","prior")})
    laws = {k: tree.law(v) for k,v in policy.items()}
    laws["short"] = tree.min_cost()
    first = laws["g0"].copy()
    first[:,:,3] += first[:,:,1:3].sum(2)
    first[:,:,1:3] = 0.
    laws["one"] = first
    ids = tree.roots[:,:,2]
    m = gram(head,KEY,ids)
    pref = {k:f.preference(law) for k,law in laws.items()}
    choices = pref["g0"]>0
    code = choices@np.array([4,2,1])
    counted = lambda x: np.bincount(x,minlength=8).tolist()
    report = dict(count=counted(code), equal=counted(code[ids[:,0]==ids[:,1]]),
                  nodes=np.bincount(tree.log[:,1]).tolist(), bounds={}, teachers={})
    base = pref["g0"]@SIGN
    unit = m@base/(base@m@base)
    n, hi = f.extremum(choices,unit)
    _, lo = f.extremum(choices,-unit)
    scale = pref["g0"][:,[0,2]].sum()
    report["bounds"] = dict(first_n=int(n[0]), last_n=int(n[-1]),
                            low=float(-lo.max()*scale), high=float(hi.max()*scale),
                            low_n=int(n[lo.argmax()]), high_n=int(n[hi.argmax()]))
    for k, p in pref.items():
        y = p@SIGN
        noise = np.diag(m)@(p[:,0]+p[:,2]-y*y)
        row = dict(solved=float(laws[k][:,:,:3].sum()), count=float(p[:,[0,2]].sum()),
                   signs=p.sum(0).tolist(), dispersion=float(np.sqrt(noise/(base@m@base))))
        for ref in ("g0","uniform","early","g6"):
            z = pref[ref]@SIGN
            row[ref] = [float(y@m@z/np.sqrt((y@m@y)*(z@m@z))),
                        float(np.sqrt((y-z)@m@(y-z)/(base@m@base)))]
        if k in data["reset"]:
            old = data["reset"][k]
            cost = np.frombuffer(bytes.fromhex(old["costs"]),np.uint8).reshape(-1,2)
            used = cost>0
            assert np.all(np.isclose(laws[k].sum(2),used))
            c = np.where(cost>1,cost-1,4)
            assert np.all(np.take_along_axis(laws[k],c[...,None]-1,axis=2)[used]>0)
            win = c[:,0]<c[:,1]
            keep = used.all(1)&(c[:,0]!=c[:,1])
            pairs = np.where(win[:,None],ids,ids[:,::-1])[keep]
            assert pairs.astype("<i2").tobytes().hex()==old["pairs"]
        report["teachers"][k] = row
    report["support"] = np.packbits(laws["g0"]>0).tobytes().hex()
    return report, pref


def deploy(models, data):
    # Recreate each public job from its key and bind the result to the old panel.
    out = []
    for old in data["transfer"]:
        n,h = old["size"]
        key = KEY+1,n
        panel = o.mistakes(key,trial.SIZE,n,h,5,h*2//5)
        row = dict(panel=t.info(panel),size=[n,h])
        assert row["panel"]==old["panel"]
        jobs = warehouse.unpack(panel.raw)
        checked = [set() for _ in jobs]
        for name, rule in models.items():
            start = perf_counter()
            result = o.run(panel,key,rule,strong=True,tries=trial.TRIES,depth=t.DEPTH)
            elapsed = perf_counter()-start
            result.verify(jobs,checked)
            row[name] = dict(**pc.rates(result.hits),**t.record(result),seconds=elapsed,
                             bits=np.packbits(result.hits).tobytes().hex())
        row["unique"] = sum(map(len,checked))
        out.append(row)
    return out


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    torch.set_num_threads(1)
    data = json.loads((HERE/"order-9354.json").read_text())
    for k,v in data["sources"].items():
        assert sha256((HERE/k).read_bytes()).hexdigest()==v
    head = lora.Head(om.CACHE, contexts=om.CONTEXT)
    assert head.meta==data["model"]
    room = t.Classroom(KEY,1024,19,55,True)
    assert t.info(room.panel)==data["reset"]["panel"]
    f.native()
    start = perf_counter()
    tree = f.expand(room.panel,KEY)
    seconds = perf_counter()-start
    assert sha256(tree.roots.tobytes()).hexdigest()==data["reset"]["g0"]["questions"]
    checks = tree.verify(room.panel)
    out, pref = audit(tree,data,head)
    out.update(seconds=seconds, verified=checks, tree=sha256(tree.log.tobytes()).hexdigest())
    models, snapshots = {}, {}
    for name in ("advance","prior"):
        labels, receipt = room.ask(t.FIXED[name])
        assert np.array_equal(room.questions,tree.roots)
        w = t.Writer(head,KEY)
        models[name] = w.fit(labels,16)
        snapshots[name] = dict(**receipt, weights=lora.digest(w.w))
    for name in ("one","short","g0","g6","uniform","early"):
        models[name], digest = fit(head,tree.roots[:,:,2],pref[name])
        snapshots[name] = dict(weights=digest)
    out["pupils"] = snapshots
    out["transfer"] = deploy(models,data)
    out["stats"] = trial.score(out["transfer"])
    out["sources"] = {k:sha256((HERE/k).read_bytes()).hexdigest() for k in
                      ("order_tree.cpp","order_tree.py","order_audit.py","order-9354.json")}
    print(out["nodes"], out["count"], out["bounds"])
    for name, s in out["stats"].items():
        print(name,np.round(s["pass_k"],4))
    with (HERE/"order-audit-9354.json").open("x") as fd:
        print(json.dumps(out,allow_nan=False,separators=(",",":")),file=fd)


if __name__ == "__main__":
    main()
