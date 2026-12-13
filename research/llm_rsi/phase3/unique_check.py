"""Public diagnostic thresholds. Read the first response path of each schema."""

import json
from hashlib import sha256
import numpy as np

from . import unique_screen as s


def report():
    r=json.loads(s.OUT.read_bytes())
    if any(sha256((s.u.HERE/f).read_bytes()).hexdigest()!=v for f,v in r["hashes"].items()):
        raise ValueError("study changed")
    for prefix,winner in r["selection"].items():
        if winner!=max((name for name in r["dev"] if name.startswith(prefix)),
                       key=lambda name:s.mean(r["dev"][name])[0]):
            raise ValueError("tuning")
    checks={}
    for name,series in r["monitor"].items():
        if len(series)!=4:
            raise ValueError("rungs")
        misses=[]
        for row in series:
            hist=np.array(row["hist"])
            hits=np.arange(16)<np.repeat(np.arange(17),hist)[:,None]
            if len(hits)!=1024 or s.rates(hits)["value"]!=row["value"]:
                raise ValueError("pass estimator")
            misses.append(abs(row["successes"]/1024-row["mean_posterior"][0]))
        print(name,100*s.mean(series),"maximum conditional miss",max(misses))
        checks[name]=max(misses)<.06
    b=r["monitor"]["balance"]
    p=[t["value"][0] for t in b]
    checks["rung"]=p[1]>.89 and .30<p[2]<.48 and p[3]<.10
    v,w=b[2]["mean_posterior"]
    checks["completion"]=v+.03<w<.55
    winner=r["selection"]["lm"]
    def difference(i):
        return s.mean(r["monitor"][winner])[i]-s.mean(b)[i]
    checks["fixed"]=difference(0)<.02 or difference(1)<.02
    return checks


if __name__=="__main__":
    print(report())
