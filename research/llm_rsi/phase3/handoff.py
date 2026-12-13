"""Post-hoc intervention on every possible 16B intermediate teacher."""
from concurrent.futures import ProcessPoolExecutor
import json

from . import committee, query_trial as trial, teach_queries as tq
from .domain import HERE, seed
from .inquiry_rule import BASE
from .pilot import digest


def lesson(job):
    key, i, (a, b) = job
    possible = [BASE]+[committee.revise(BASE, d) for d in tq.patches(a)]
    bank = [BASE]+[committee.revise(BASE, d) for d in tq.patches(b)]
    rows = {}
    for mode in tq.REGIMES:
        mapping = []
        for teacher in possible:
            program, trace = tq.lesson(BASE, tq.patches(b), teacher, seed(key, "reset", i, 1), mode == "four")
            assert program == bank[trace["pick"]]
            mapping.append(trace["pick"])
        rows[mode] = mapping
    return bank, rows


def totals(rows, index):
    return sum(sum(r[0] for r in row["outcomes"][row["trials"][index][1]]) for row in rows)


def run():
    d = json.loads((HERE/"query-trial-7202.json").read_bytes())
    assert d["freeze"] == digest([d[k] for k in ("offers", "histories", "schools")])
    key = d["seed"]
    result = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        courses = list(pool.map(lesson, [(key, i, draws) for i, draws in enumerate(d["offers"]["new"])]))
        work = [(key, i, j, programs) for i, (programs, _) in enumerate(courses)
                for j in range(trial.PLATFORMS)]
        rows = list(pool.map(trial.platform, work))
    checked = 0
    for i, (programs, mapping) in enumerate(courses):
        batch = [r for r in rows if r["i"] == i]
        counts = [totals(batch, k) for k in range(len(programs))]
        for mode in tq.REGIMES:
            school = d["schools"][i]["records"][mode]
            for name, pair in school["keys"].items():
                a, b = school["pairs"][pair]
                assert mapping[mode][a["pick"]] == b["pick"]
                index = d["data"]["mapping"][i]["ids"][mode+"/double/"+name]
                for new, old in zip(batch, (r for r in d["data"]["rows"] if r["i"] == i), strict=True):
                    m, q, h = old["trials"][index]
                    u, v, z = new["trials"][b["pick"]]
                    assert (u, z) == (m, h) and new["outcomes"][v] == old["outcomes"][q]
                    checked += 1
        result.append(dict(mapping=mapping, issued=counts))
    print(json.dumps(dict(schools=result, compared=checked), separators=(",", ":")))


if __name__ == "__main__":
    run()
