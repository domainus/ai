"""33A. Competing optimizers receive the same Qwen edits and the same solved exercises."""

import json
from time import perf_counter

import numpy as np

from . import curator as c, hyper as h
from .domain import HERE
from .offspring import start
from .patches import Author

KEY, K = 8903, 6
OUT = HERE/f"hyper-fit-{KEY}.json"
ARMS = ("live","fixed","first","sign","adam","diagonal","natural")
SWAPS = ("swap0","swap1")
SIZES = (0.,.125,.25,.5,1.)
STRENGTHS = (6,12,24)*4
SCRIPT = "BCDE"


class Writer(Author):
    batch, window = 1, 512
    grammar = ("XYZ",SCRIPT,"123456")*4+("|",)
    distinct = (SCRIPT,)

    def propose(self, g, previous):
        text = f"""Design four features for an optimizer on noisy gradients. It will apply the same update to learn the reliability of sources, and to learn the coefficients of the optimizer itself. A small number of coordinates may need large changes. Others may be pure noise. A later fit chooses the weights of these features.
First choose a signal z. X raw gradient. Y gradient divided by the square root of local curvature. Z gradient divided by local curvature. Each scaled to root mean square one.
Second choose a transform. B multiply z by min(abs(z)/t,1) squared. C soft threshold, keep sign and reduce magnitude by t down to zero. D saturate at t via t*tanh(z/t). E multiply z by z squared divided by (t squared plus z squared).
Third choose threshold t via digit times 0.5, 1 lowest, 6 highest.
Round {g+1} of six. Previous features and estimated gain in thousandths on independent public practice checks when used alone at unit scale, higher better:
{previous or "none"}
Explore promising new variants, particularly suppression of noise. Use each transform once. Write four triples, each signal then transform then digit, then |."""
        trace = self.draw(KEY,g,text)[1]
        raw, = trace["raw"]
        if len(raw)!=13 or raw[-1]!="|":
            raise ValueError("model output")
        return [raw[j:j+3] for j in range(0,12,3)],trace


def utility(rows, theta, mode):
    return float(np.mean([row.utility(theta,mode) for row in rows]))


def derivatives(rows, theta, mode):
    gs, gsq = zip(*(row.derivative(theta,mode) for row in rows),strict=True)
    return np.mean(gs,axis=0),np.mean(gsq,axis=0)


def direction(algorithm, terms, theta, grad, gram, momentum, teacher):
    if algorithm in ("live","fixed","first","swap0","swap1"):
        step = h.design(terms,grad,gram)@teacher
    elif algorithm=="sign":
        step = np.sign(grad)
    elif algorithm=="adam":
        m,v = momentum
        m[:],v[:] = .9*m+.1*grad, .999*v+.001*grad**2
        step = m/(np.sqrt(v)+1.e-12)
    elif algorithm in ("natural","diagonal"):
        ridge = max(1.e-12,.02*np.diag(gram).mean())
        if algorithm=="diagonal":
            step = grad/(np.diag(gram)+ridge)
        else:
            step = np.linalg.solve(gram+ridge*np.eye(len(theta)),grad)
    else:
        raise ValueError("outer optimizer")
    return c.unit(step)


def update(rows, mode, theta, step, sizes=SIZES):
    offers = [theta+a*step for a in sizes]
    scores = [utility(rows,x,mode) for x in offers]
    i = int(np.argmax(scores))
    return offers[i],dict(step=step.tolist(), **record(offers[i],i,scores))


def record(theta,i,scores):
    return dict(selected=i, scores=scores, coeff=theta.tolist())


def pad(v,n):
    return np.pad(v,(0,n-len(v)))


def run(panels, menus, mode):
    initial = np.array([.32])
    states = dict.fromkeys(ARMS,initial)
    first = initial
    momentum = np.zeros((2,1))
    terms, history, archive = [h.BASE], [], []
    for g,(batch,menu) in enumerate(zip(panels,menus,strict=True),1):
        terms.extend(menu)
        archive.extend(batch)
        rows = [data.compile(terms) for data in archive]
        momentum = np.pad(momentum,((0,0),(0,len(menu))))
        base, once = pad(initial,len(terms)), pad(first,len(terms))
        info = {}
        for a in ARMS+(SWAPS if g>=3 else ()):
            if a in ARMS:
                x = pad(states[a],len(terms))
                grad,H = derivatives(rows,x,mode)
                if a=="live":
                    current = (x,grad,H)
            else:
                x,grad,H = current
            teacher = dict(fixed=base, first=once, swap0=base, swap1=once).get(a,x)
            step = direction(a,terms,x,grad,H,momentum,teacher)
            new,info[a] = update(rows,mode,x,step)
            if a in ARMS:
                states[a] = new
        if g==1:
            first = states["live"]
        history.append(info)
    # Give a fixed analyst the final feature set immediately and the entire archive.
    for algo in ("fixed","natural"):
        key = "batch_"+algo
        x = base
        for _ in range(K):
            grad,H = derivatives(rows,x,mode)
            step = direction(algo,terms,x,grad,H,None,base)
            x,info[key] = update(rows,mode,x,step)
    choices = np.vstack((base,*(np.eye(len(terms))*a for a in (.4,.8,1.6,3.2))))
    scores = [utility(rows,x,mode) for x in choices]
    i = int(np.argmax(scores))
    info["single"] = record(choices[i],i,scores)
    return history


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    clock = perf_counter()
    meta = start(["HYPER.md"])
    model = Writer()
    topics = ""
    panels, menus, log = [],[],[]
    for g in range(K):
        menu, trace = model.propose(g,topics)
        tasks = [h.episode((KEY,g,i),active=k) for i,k in enumerate(STRENGTHS)]
        panel, receipts = zip(*tasks,strict=True)
        rows = [z.compile(menu) for z in panel]
        base = utility(rows,np.zeros(len(menu)),"blind")
        gains = [utility(rows,a,"blind")-base for a in np.eye(len(menu))]
        topics += " ".join(f"{m} {round(1000*u):+d}" for m,u in zip(menu,gains,strict=True))+"\n"
        panels.append(panel)
        menus.append(menu)
        log.append(dict(trace=trace,gains=gains,receipts=receipts))
        print("features",g+1,menu,round(perf_counter()-clock,2),flush=True)
    results = {}
    for mode in ("strong","blind"):
        results[mode] = run(panels,menus,mode)
        print(mode,{a:round(max(r["scores"]),4) for a,r in results[mode][-1].items()},flush=True)
    sources = {k:v for k,v in meta["sources"].items()
               if k in ("hyper.py","hyper_fit.py","hyper_reset.py","belief.py","curator.py",
                        "symmetry.py","curator_reset.py","clinic.py","network.py","network.cpp",
                        "domain.py","proposer.py","patches.py","editor.py","offspring.py","HYPER.md")}
    data = dict(key=KEY,weights=meta["weights"],temperature=meta["temperature"],setup=model.setup,
                menus=menus,decisions=log,results=results,sources=sources,seconds=perf_counter()-clock)
    with OUT.open("x") as dest:
        print(json.dumps(data,allow_nan=False,separators=(",",":")),file=dest)


if __name__=="__main__":
    main()
