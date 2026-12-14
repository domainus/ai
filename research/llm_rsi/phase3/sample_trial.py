"""45B. Estimate how much a proposal helps on new problems and in a fresh fit."""

from functools import cache
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import deletion_trial as bench, radius, sample_proof as r, suffix as p, xor as x
from .domain import HERE, seed

TRAIN, RESET, EVAL = 9223, 9224, 9225
OUT = HERE / f"sample-proof-{EVAL}.json"
FILES = ("SAMPLER.md","sample_proof.py","sample_trial.py","suffix.py","xor.cpp","xor.py",
         "domain.py","radius.py","radius_menu.py","radius-menu-9181.json",
         "radius-reset-9183.json","deletion_trial.py")
LADDER = ((10,28),(10,36),(12,32),(12,40),(12,48),(16,64))
FIXED = ("g0","g1","passive","active","clone","raw","hot","demo")


@cache
def pupil_basis():
    return radius.bank("second")


def initial(scale=1., raw=False):
    return r.Proposal.start(.2*scale*p.demo(), None if raw else p.bank())


def sample(name, key, a, h, q, source):
    t = perf_counter()
    coin = np.random.default_rng(seed("sample-coin",key)).random(len(a))
    law = dict(passive=0.,active=1.,mixed=.5,clone=1.,pupil=.5)
    data = r.rollout(a,h,.2*p.demo(),q,key,coin < law[source])
    z = data.ratios()
    v = data.trials
    weights = np.zeros_like(z) if source=="clone" else r.feedback(z,source)
    pick = weights[v.hit]
    audit = dict(collection=source, draws=int((coin<law[source]).sum()),
                 hits=int(v.hit.sum()), states=v.states, actions=v.actions,
                 trajectory_ess=float(np.exp(2*np.logaddexp.reduce(pick)-np.logaddexp.reduce(2*pick))),
                 maximum=float(np.exp(pick.max())), seconds=perf_counter()-t)
    if source=="pupil":
        q = r.Proposal.start(.2*p.demo(),pupil_basis())
    learner, stats = r.fit(data,q,weights,1. if source=="pupil" else .5)
    audit.update(fit=stats,total_seconds=perf_counter()-t,fit_weights=learner.extra.tolist())
    if not np.isfinite(audit["trajectory_ess"]):
        raise ArithmeticError(name)
    return learner, audit


def train():
    out = dict(g0=initial(),hot=initial(1.25),demo=initial(5))
    history = {}
    for g in range(1,7):
        a = x.tight((TRAIN,g),8,32,1024)
        for name in ("mixed","passive","active","clone","raw"):
            if g==1 and name not in ("mixed","raw"):
                out[name] = out["g1"]
                continue
            last = out[f"g{g-1}"] if name=="mixed" else out.get(name,initial(raw=name=="raw"))
            label = f"g{g}" if name=="mixed" else name+str(g)
            source = "mixed" if name=="raw" else name
            out[label if name=="mixed" else name], history[label] = sample(
                name,(TRAIN,g),a,32,last,source)
        print("round",g,history[f"g{g}"]["hits"],flush=True)
    return out,history


def monitor(teachers):
    """Bounded paired C(m)-C(p) estimate with a single common p panel."""
    start = perf_counter()
    a = x.tight((RESET,"cost"),10,44,4096)
    base = teachers["g0"]
    data = r.rollout(a,44,base.base,base,(RESET,"cost"),np.zeros(len(a),bool))
    hit = data.trials.hit
    kept = np.repeat(hit[data.case],np.diff(np.r_[data.first,len(data.cues)]))
    cut = hit[data.case]
    size = np.diff(np.r_[data.first,len(kept)])[cut]
    first = size.cumsum()-size
    choice = (data.choice-data.first)[cut]+first
    menus = data.cues[kept]

    def prob(q):
        score = q.scores(menus)
        return np.bincount(data.case[cut],score[choice]-np.logaddexp.reduceat(score,first),
                           minlength=len(a))

    ref = prob(base)
    delta = {}
    for name,q in teachers.items():
        z = prob(q)-ref
        d = np.exp(r.feedback(z,"pupil"))-1
        d[~hit] = 0
        delta[name] = dict(delta=float(d.mean()),se=float(d.std(ddof=1)/np.sqrt(len(a))),
                           relative=float((hit.mean()+d.mean())/hit.mean()))
    return dict(b=len(a),hits=int(hit.sum()),actions=data.trials.actions,
                seconds=perf_counter()-start,compare=delta)


def gate(result, costs):
    val = [result[f"g{g}"]["mean"][0] for g in range(7)]
    records = [g for g in range(1,7) if val[g] >= max(val[:g])+.005]
    last = result["g6"]
    controls = FIXED+("plain","prior")
    gain = np.array(last["mean"]) - np.max([result[k]["mean"] for k in controls],0)
    factor = costs["compare"]["g6"]["relative"]
    checks = dict(growth=len(records)>=3 and records[-1]>=4,
                  win=bool((gain>=[.02,.02,0]).all()),
                  frontier=any(d>max(result[k]["stars"][n] for k in controls)
                               for n,d in last["stars"].items()),
                  sampling=factor <= .95*min(costs["compare"][k]["relative"] for k in FIXED),
                  exact=all(c["replay_gap"]==0 for v in result.values() for c in v["cells"]))
    return dict(records=records,gain=gain.tolist(),checks=checks,passed=all(checks.values()))


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    teachers, history = train()
    costs = monitor(teachers)
    print("relative", {k:round(v["relative"],4) for k,v in costs["compare"].items()},flush=True)
    a = x.tight((RESET,"teach"),10,44,1536)
    reset, pupils, scores = {},{},{}
    for name,q in teachers.items():
        pupils[name], reset[name] = sample(name,(RESET,"teach"),a,44,q,"pupil")
    for name,q in {**pupils,"plain":initial(),"prior":initial(5)}.items():
        scores[name] = bench.summary([bench.score(q,n,h,32,EVAL) for n,h in LADDER])
        print(name,np.round(scores[name]["mean"],4),scores[name]["stars"],flush=True)
    decision = gate(scores,costs)
    print(decision,flush=True)
    payload = dict(keys=[TRAIN,RESET,EVAL],history=history,costs=costs,reset=reset,
                   scores=scores,decision=decision,elapsed=perf_counter()-start,
                   hashes={f:sha256((HERE/f).read_bytes()).hexdigest() for f in FILES})
    with OUT.open("x") as out:
        print(json.dumps(payload,allow_nan=False,separators=(",",":")),file=out)


if __name__=="__main__":
    run()
