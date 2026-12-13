"""Replay public 17B counters, including failure to transmit revisions."""
import json

from . import swap_monitor as mon, swap_teaching as coach
from .domain import HERE
from .pilot import digest


def read(key):
    lesson, score = [json.loads((HERE/f"swap-{kind}-{key}.json").read_bytes())
                     for kind in ("lesson", "transfer")]
    if digest(lesson) != score["freeze"] or key != lesson["seed"] or key != score["seed"]:
        raise ValueError("unmatched records")
    data = score["data"]
    if score["checks"] != {role+"/"+mode: mon.gate(data, role, mode)
                            for role in ("direct", "double") for mode in coach.GRADES}:
        raise ValueError("changed gate")
    return lesson, score


def different(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def changes(lesson, mode):
    results = [item["results"] for item in lesson["history"]]
    rates = {}
    for arm in coach.TEACHERS:
        rows = [record[mode+"/"+arm] for record in results]
        changes = [different([x[0] for x in row["trace"]],
                             [x[0] for x in record[mode+"/self"]["trace"]])
                   for row, record in zip(rows, results, strict=True)]
        distinct = [different([sorted(x[:2]) for x in row["trace"]],
                              [sorted(x[:2]) for x in record[mode+"/self"]["trace"]])
                    for row, record in zip(rows, results, strict=True)]
        direct, double, lessons = 0, 0, 0
        for school in lesson["schools"]:
            self, control = [school["trials"][school["ids"][mode+"/"+k+str(coach.STEPS)]]
                             for k in ("self", arm)]
            direct += different(self["direct_choices"], control["direct_choices"])
            double += different(self["double_choices"], control["double_choices"])
            lessons += self["pair_digest"] != control["pair_digest"]
        rates[arm] = dict(promotions="".join(str(int(row["promote"])) for row in rows),
                          choices=changes, distinct=distinct, lessons=lessons, direct=direct, double=double)
    return rates


def forecasts(lesson, data, mode):
    shifts = changes(lesson, mode)
    path = "double/"+mode+"/"
    own, ref = (int(mon.counts(data, path+k+str(coach.STEPS))[0].sum()) for k in ("self", "static"))
    return dict(bought=10*sum(shifts["static"]["choices"][1:]) >= (coach.STEPS-1)*coach.LAB,
                pupils=shifts["first"]["double"] >= 12, delay=100*own <= 98*ref)


def report(lesson, score):
    data = score["data"]
    print("Seconds", round(lesson["seconds"], 2), round(score["seconds"], 2),
          "Unique platforms", sum(p["size"] == 1 for p in data["panels"]))
    for mode in coach.GRADES:
        print(mode, changes(lesson, mode), forecasts(lesson, data, mode))
    print("policy    delay issued valid false+ false− pass@1,4,16 in %, D*")
    names = ["local", "load", "restart"]
    for mode in coach.GRADES:
        for role in ("direct", "double"):
            arm = role+"/"+mode+"/"
            keys = ["g0"]+["self"+str(g) for g in range(1, coach.STEPS+1)]
            keys += [k+str(coach.STEPS) for k in coach.TEACHERS[1:]]+["last_self", "last_static"]
            names.extend(arm+k for k in keys)
    for name in names:
        r = mon.summarize(data, name)
        print(name, *[r[k] for k in ("delay", "issued", "valid", "fp", "fn")],
              *[round(r["passes"][k]["mean"]*100, 3) for k in ("1", "4", "16")],
              r["passes"]["1"]["d"])


if __name__ == "__main__":
    report(*read(coach.KEY))
