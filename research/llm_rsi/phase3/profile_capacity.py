"""After closure, bound reranking on the recorded student outcomes alone."""
import json
import numpy as np

from .domain import HERE
from .pilot import digest, measure
from .profile_trial import RUNGS


def audit(record,test):
    if digest(record)!=test["lock"]:
        raise ValueError("wrong menu")
    counts={}
    for name,k in record["labels"].items():
        x=np.array([r["scores"][k]["work"] for r in test["rows"]])
        if (measure(x[:,:,0].tolist(),RUNGS)!=test["summary"][k]["passes"] or
                x.sum((0,1)).tolist()!=test["summary"][k]["work"]):
            raise ValueError(name)
        counts[name]=x[:,:,0]
    result={}
    for mode in ("ceiling","checked"):
        tag="rebuild/"+mode+"/"
        kids=[k for k in counts if k.startswith(tag) and not k.endswith("/extra")]
        hits=np.stack([counts[k] for k in kids])
        static=counts[tag+"static"]
        best=hits.max(0)
        result[mode]=dict(distinct=len({record["labels"][k] for k in kids}),
                          invariant=int((hits.max(0)==hits.min(0)).sum()),
                          better=int((best>static).sum()),
                          global_max=int(hits.sum((1,2)).max()),
                          static=int(static.sum()),max_per_task=int(best.sum()),
                          upper_rungs=best.sum(0).tolist(),
                          upper=measure(best.tolist(),RUNGS),
                          direct_start=counts[f"direct/{mode}/G0"].sum(0).tolist())
    return result


if __name__=="__main__":
    print(json.dumps(audit(*(json.loads((HERE/f"{p}-7502.json").read_text())
                             for p in ("profiles","profile-counts"))),indent=2))
