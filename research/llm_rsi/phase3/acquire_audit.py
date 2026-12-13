"""Post hoc public recount separating protection from productive teacher changes."""
from hashlib import sha256
import json

import numpy as np

from . import acquire_reset as run, acquire_teach as t, clinic


def classify(parent,live,other,accepted):
    if live==other:
        return "tie"
    if live<other:
        return "loss"
    if not accepted:
        return "veto"
    return "productive" if live>parent else "limited loss"


def audit():
    data = json.loads(run.DEST.read_bytes())
    teachers = json.loads(t.LOCK.read_bytes())
    if data["lock"]!=sha256(t.LOCK.read_bytes()).hexdigest():
        raise ArithmeticError("lock changed")
    for record in data["clients"].values():
        probe = clinic.summarize(data["rungs"],record["counts"])
        if any(record[k]!=v for k,v in probe.items()):
            raise ArithmeticError("recount")
    summary = {}
    for mode,history in teachers["history"].items():
        routes = data["paths"][mode]
        rows = {k:data["clients"][v["solver"]] for k,v in routes.items()}
        if run.screen(rows,history)!=data["gates"][mode]:
            raise ArithmeticError("screen")
        result = []
        for j,trial in enumerate(history,1):
            parent,live = rows[f"G{j-1}"],rows[f"G{j}"]
            before,after = np.array(parent["counts"])>0,np.array(live["counts"])>0
            delta = live["hits"]-parent["hits"]
            step = dict(revision=j,step=delta,gained=int((after&~before).sum()),
                        lost=int((before&~after).sum()),hit=live["hits"],
                        model_effect=live["hits"]-rows[f"hand{j}"]["hits"])
            for name in ("static","first","expert"):
                alt = rows[f"vs_{name}{j}"]["hits"]
                step[name] = (live["hits"]-alt,classify(
                    parent["hits"],live["hits"],alt,trial["self"]["accepted"]))
            result.append(step)
        summary[mode] = result
    return summary


if __name__=="__main__":
    for mode,rows in audit().items():
        for row in rows:
            print(mode,row)
