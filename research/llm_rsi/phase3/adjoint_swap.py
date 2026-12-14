"""41A diagnostics. Reassign the same lesson weights to different edge orders."""

import json

import numpy as np
import torch

from . import adjoint_trial as u

a,e,m,s,q = u.a,u.e,u.m,u.s,u.q


def reorder(weights,rank):
    if rank.shape!=weights.shape or rank.ndim!=1:
        raise ValueError("incompatible lessons")
    out = np.empty_like(weights)
    out[np.argsort(rank,kind="stable")] = np.sort(weights)
    return out


def source(graph,program):
    z = graph.start
    for w in program:
        z = graph.features(z)@m.real(w)
    return z.numpy()


@torch.no_grad()
def swap(menu,graph,w,v):
    raw = dict(start=[w]*6,end=[v]*6,tail=[w]*5+[v],prefix=[v]*5+[w],
               scale=[w*(np.linalg.norm(v)/np.linalg.norm(w))]*6)
    z = {k:source(graph,tape) for k,tape in raw.items()}
    mass = {k:m.book(m.real(v),a.c.LESSONS).numpy() for k,v in z.items()}
    mass["old_order"] = reorder(mass["end"],z["start"])
    mass["new_order"] = reorder(mass["start"],z["end"])
    return mass,{}


def sharper(menu,graph,w,v):
    mass,models = {},{}
    for name,row in (("g0",w),("g6",v)):
        z = source(graph,[row]*6)
        mass[name+"_twice"] = m.book(m.real(2*z),a.c.LESSONS).numpy()
        models[name+"_hard"],indices = a.c.teach(menu,z)
        b = np.zeros_like(z)
        b[indices] = 1.
        mass[name+"_hard"] = b
    return mass,models


def check(item,inputs,rooms,cases,cal,scheme=swap):
    scores,books = {},{}
    for j,(menu,y) in enumerate(rooms):
        graph = m.Graph(menu)
        correct = s.collide(y,menu.left,menu.right)
        scores[str(j)] = data = {}
        books[str(j)] = stats = {}
        w,v = (np.array(item["programs"][k]) for k in ("g0","g6"))
        mass,models = scheme(menu,graph,w,v)
        for k,b in mass.items():
            if k in models:
                model = models[k]
            else:
                g = graph.matrix(m.real(b))
                model = a.t.Rule(graph.words(g).numpy(),graph.context(g).numpy())
            stats[k] = dict(precision=float(b@correct/b.sum()),effective=float(b.sum()**2/(b@b)))
            if k in ("start","end"):
                name = "g0" if k=="start" else "g6"
                for mat,field in ((model.terms,"terms"),(model.context,"context")):
                    assert s.checksum(mat)==item["books"][str(j)][name][field]
                data[k] = item["scores"][str(j)][name]
            else:
                data[k] = e.test(model,inputs,cases,cal)
                u.heir.shared.glossary_check.deployment(data[k],str(j)+k,model,inputs,False,cases)
    summary = a.combine(scores)
    print(item["mode"],{k:np.round(v["hit"],4).tolist() for k,v in summary.items()},flush=True)
    return dict(parent=q.enc.digest(u.path(item["mode"],True)),books=books,scores=scores,stats=summary)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("no assertions")
    torch.set_num_threads(1)
    inputs = a.t.inputs()
    reset = a.group(inputs,[5,6],u.RESET)
    cal = e.panel(inputs[0],u.CAL,e.N_CAL,4,1)
    cases = e.panel(inputs[0],u.DEPLOY,q.VENDORS,7,64)
    for name,scheme in (("swap",swap),("sharp",sharper)):
        q.write(q.HERE/f"adjoint-{name}-9168.json",
                {mode:check(json.loads(u.path(mode,True).read_text()),inputs,reset,cases,cal,scheme)
                 for mode in s.EPS})
