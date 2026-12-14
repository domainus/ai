"""Replay public bit paths and swap inputs. No second training pass."""

import json
import numpy as np

from . import harvest_trial as study

t, h, d = study.t, study.h, study.d


def check(panel, trace, eps, budget=h.B):
    ref, _, y, coins = panel
    if "book" in trace:
        n = budget//4
        ok = t.binary(y[:n],coins[:n],eps) @ (1 << np.arange(4))
        assert np.array_equal(trace["book"],ok)
        return budget, n, int((ok!=y[:n]).sum()), 0
    i, j, size, bits = [np.asarray(trace[k]) for k in ("ids","proposals","sizes","answers")]
    assert i.dtype.kind in "iu" and len(set(i))==len(i) and i.min()>=0 and i.max()<len(ref)
    assert j.shape==i.shape and j.dtype.kind in "iu" and j.min()>=0 and j.max()<ref.shape[1]
    assert size.shape==bits.shape==(budget,) and size.min()>=1 and size.max()<=h.WIDTH
    assert size.sum()==len(i) and size.dtype.kind in "iu"
    wrong = (y[i]!=j)
    errors = np.add.reduceat(wrong.astype(int),size.cumsum()-size)
    assert np.array_equal(bits,(errors==0)^(coins[:budget,0]<eps))
    return len(i),int(size@bits),int(errors@bits),int((errors>0)@bits)


def audit(data):
    assert data["sources"]==study.sources()
    assert data["keys"]==[study.KEY,study.RESET,study.VENDORS]
    eps = t.MODES[data["mode"]]
    assert set(data["runs"])==set(study.ARMS)
    assert data["forecasts"]==study.predictions(data["urns"])
    for entries in data["urns"].values():
        for e in entries:
            assert np.argmax(e["yields"])+1 == e["best"]
    live = data["runs"]["live"]["log"]
    first = data["runs"]["first"]["log"]
    assert live[0]==first[0] and live[1]==dict(first[1],verifier=live[1]["verifier"])
    assert data["transfer"]["anchor"]==data["runs"]["all"]["log"][1]["checkpoint"]
    assert data["reset"]["hashes"]["active"]==data["reset"]["hashes"]["g0"]
    assert data["direct"]["hashes"]["one3"]==data["runs"]["first"]["log"][2]["checkpoint"]
    for kind, panels in (("direct",study.practice()),("reset",study.transfer())):
        payload = data[kind]
        external = kind=="reset"
        logs = (data["transfer"]["traces"] if external else
                {k:v["log"] for k,v in data["runs"].items()})
        for name, events in logs.items():
            counts = []
            for panel, record in zip(panels,events,strict=True):
                counts.append(check(panel,record,eps,h.B*(h.WIDTH if name=="extra" else 1)))
            if name=="live" or (external and name=="g6"):
                print(kind,"[tests, examples, wrong rows, false approvals]",counts)
            if not external:
                label = "g6" if name=="live" else name
                assert payload["hashes"][label]==events[-1]["checkpoint"]
        for g,panel in enumerate(panels,1):
            if external:
                assert len({ls[g-1]["slate"] for ls in logs.values() if "slate" in ls[g-1]})==1
            elif g in t.FORK:
                for key in ("zero","one")+(("lag",) if g>3 else ()):
                    alt = live[g-1][key]
                    assert live[g-1]["slate"]==alt["slate"]
                    check(panel,alt,eps)
        for scale in ("raw","adjusted"):
            assert set(payload[scale])==set(payload["hashes"])
            for metrics in payload[scale].values():
                d.check_rates(metrics)
            assert study.screen(payload[scale],external)==data["gates"][kind][scale]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for mode in t.MODES:
        path = d.HERE/f"groups-{mode}-{study.KEY}.json"
        data = json.loads(path.read_bytes())
        assert data["mode"]==mode
        audit(data)
        print(mode,"passed",d.enc.digest(path))
