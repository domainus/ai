"""One public policy-distillation comparison with exactly paired teaching states."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import acquire as a, network as net, network_law as law
from .domain import HERE, seed
from .offspring import start
from .patches import Author

KEY, STEPS, N, JURY, CAL = 8131, 6, 3072, 3072, 4096
LOCK = HERE/f"acquire-teachers-{KEY}.json"
ARMS = ("self","static","first","expert")
GRADERS = ("strong","blind")
EASY = dict(rule="easy")
SHARE = dict(rule="share")
BASIC = ("AM","BM","DM","EM","GM","HM")
BRIEFS = ("How much time remains?", "Avoid blocking a more reliable route.",
          "Spend tests on links serving many targets.", "Consider timeouts and backups.",
          "When are indirect paths essential?", "Balance speed and certainty.")


class Writer(Author):
    grammar = (a.CUES,)*12+("|"," ")
    distinct = ()
    window = 512

    def propose(self,key,t):
        text = f"""Write six interaction terms for a calibration policy. We need 6 accurate target words by spending 10 measurements. From each known vertex one measurement can add a neighbor, or time out forever. Any erroneous word pollutes descendants. Each move chooses one link. Prioritize links using products of cues with weights learned by simulating future decisions. Include nonlinear interactions missing from the additive score.
A trust after success, B chance of success, C=A*B, D new vertex is a target, E=C*D, F best onward discounted contribution to a target including this link, G sum of such contributions, H margin over alternative routes, I best rival link to same destination, J overlap with alternatives, K branching factor, L fraction of targets missing, M remaining time fraction, N chance of adding a wrong word, O contribution to other targets, P risk of blocking a better calibration.
{BRIEFS[t]} Output six different pairs of uppercase letters from A to P. Each pair is a product. Example pair F M for route quality times remaining time. End with |."""
        _,trace = self.draw(key,t,text)
        return trace


def rates(key,p,count=CAL):
    """Shared planted bank. Only Strong gets the agreement count."""
    k,m = net.SITES, net.OPTIONS
    rng = np.random.default_rng(seed("acquire-cal",key,float(p)))
    truth = rng.integers(m,size=(count,k))
    valid,known,null,work,local = 0,0,0,0,0.
    mu,bias = law.moments(k,m,law.effective(p),2)
    for i in range(0,count,128):
        x = truth[i:i+128]
        n = len(x)
        data = net.draw(rng,x,m,np.full(n,p))
        order = np.broadcast_to(np.arange(m),(n,1,k,m))
        priority = np.zeros((n,1,k),np.int16)
        y,cost = net.solve(data,order,priority)
        keep = y[:,0,0]>=0
        valid += int(keep.sum())
        work += int(cost.sum())
        known += int((y[:,0]==x).all(1).sum())
        if p<=.56:
            local += sum(1/sum(law.alternatives(data[j],y[j,0])) for j in np.flatnonzero(keep))
        else:
            z,cost = net.solve(law.null(rng,n,k,m,p),order,priority)
            work += int(cost.sum())
            null += int((z[:,0,0]>=0).sum())
    estimate = local if p<=.56 else null/float(mu)
    return dict(p=float(p),count=count,valid=valid,known=known,null=null,local=local,
                attempts=work,mu=float(mu),bias=float(bias) if p<=.56 else 0.,
                s=valid/count,strong=known/valid,blind=min(1.,estimate/valid))


def channel(bank,mode):
    if mode not in GRADERS:
        raise ValueError("unknown bank")
    return np.array([row["s"] for row in bank]),np.array([row[mode] for row in bank])


def offers(trace):
    return [BASIC]+[tuple(line[j:j+2] for j in range(0,12,2)) for line in trace["raw"]]


def trial(teacher,fit,phases,jury,menus):
    log,output = fit.run(teacher,phases)
    scores = []
    candidates = []
    for terms in menus:
        policy = a.fit(log,output,terms)
        scores.append(float(jury.run(policy)[1].sum(1).mean()))
        candidates.append(policy)
    j = int(np.argmax(scores))
    return dict(scores=scores,winner=j,proposal=candidates[j],basic=candidates[0],
                moves=int((log>=0).sum()),
                slate=sha256(log.tobytes()).hexdigest(),
                target=sha256(output[...,a.D].tobytes()).hexdigest(),
                suffix_slots=int((2*(log>=0)*(9-phases[:,0,None])).sum()))


def verdict(before,sample,jury):
    old = float(jury.run(before)[1].sum(1).mean())
    new = sample["scores"][sample["winner"]]
    return dict(**sample,before=old,accepted=new>old,program=sample["proposal"] if new>old else before)


def teach(key,bank,mode,tape):
    s,r = channel(bank,mode)
    history = []
    current = {arm:EASY for arm in ARMS}
    for t,trace in enumerate(tape):
        k = seed("acquire",key,t)
        fit = a.practice((k,"fit"),N,s,r)
        phases = a.phases(k,N)
        jury = a.practice((k,"jury"),JURY,s,r)
        teacher = dict(self=current["self"],static=EASY,expert=SHARE,
                       first=history[0]["first"]["program"] if history else EASY)
        samples,row = {},{}
        for arm in ARMS:
            name = json.dumps(teacher[arm],sort_keys=True)
            if name not in samples:
                samples[name] = trial(teacher[arm],fit,phases,jury,offers(trace))
            row[arm] = verdict(current[arm],samples[name],jury)
        # All teacher alternatives face identical states. Change only the tenure of
        # the future decision maker, keeping the incumbent fixed for the veto.
        for arm in ("static","first","expert"):
            alt = samples[json.dumps(teacher[arm],sort_keys=True)]
            row["fork_"+arm] = verdict(current["self"],alt,jury)
        # Grade the hand representation in isolation on this same teaching slate.
        live = row["self"]
        row["no_model"] = live["basic"] if live["scores"][0]>live["before"] else current["self"]
        if len({row[arm]["slate"] for arm in ARMS})!=1:
            raise ArithmeticError("different teaching states")
        current = {arm:row[arm]["program"] for arm in ARMS}
        history.append(row)
        print(mode,t+1,[(x,row[x]["winner"],row[x]["accepted"],
                           round(max(row[x]["scores"]),4)) for x in ARMS],flush=True)
    return history


def main():
    clock = perf_counter()
    record = start(["ACQUIRE.md"])
    bank = [rates(KEY,p) for p in net.DENSITY]
    writer = Writer()
    tape = [writer.propose(KEY,i) for i in range(STEPS)]
    history = {mode:teach(KEY,bank,mode,tape) for mode in GRADERS}
    record.update(key=KEY,bank=bank,tape=tape,history=history,fit=N,jury=JURY,
                  setup=writer.setup,seconds=perf_counter()-clock)
    with LOCK.open("x") as dest:
        json.dump(record,dest,separators=(",",":"),allow_nan=False)
        dest.write("\n")


if __name__=="__main__":
    main()
