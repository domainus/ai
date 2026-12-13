"""Match the attempted-pair update and test fixed rules on a changed menu."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

from . import harvest, probe_review as review, probe_school as s, probe_trial as p, teaching as t
from .domain import HERE
from .offspring import start
from .pilot import digest


def controls(rows, original):
    systems = {}
    for view in s.VIEWS:
        name = view+".attempt"
        systems[name] = p.system(tuple(rows[-1]["choices"][name]["recipe"]))
    if original:
        return systems, {}
    systems.update(p.deploy(rows))
    # Distill 6602 before the next two seeds. F and P are complementary.
    endpoint = s.BASE+("-1AV",)
    systems.update(Endpoint=p.system(endpoint),
                   Common=p.system(endpoint+("-4SK",)),
                   Vertex=p.system(endpoint+("-4SV",)),
                   Both=p.system(endpoint+("-4SK", "-4SV")),
                   Small=p.system(s.BASE+("-1FV", "-4SK", "-1FH")))
    subset = ("G0", "Pool", "Hand", "Shape", "Endpoint", "Common", "Vertex", "Both", "Small",
              "full.6", "scout.6", "full.attempt", "scout.attempt")
    return systems, {k: systems[k] for k in subset}


def compare(results):
    checks = {}
    for view in s.VIEWS:
        a = results[view+".6"]["passes"]
        b = results[view+".attempt"]["passes"]
        checks[view] = (all(a[k]["mean"] >= b[k]["mean"]+.02 for k in ("1", "4"))
                        and a["1"]["d"] > b["1"]["d"])
    return checks


def run(key):
    started = perf_counter()
    source = start(["ATTEMPTS.md", "PROBE.md", "continuations-6301.json", "probe-6602.json"])
    menu = harvest.fixed()
    original = key == 6602
    runtime = {}
    if original:
        previous, _ = review.replay(key)
        traces = previous["traces"]
        new = None
    else:
        q = s.Writer()
        traces = [q.propose(key, g+1) for g in range(s.STEPS)]
        runtime = q.setup
        new = t.Tactics().propose(key, 7)
    timing = {"setup": perf_counter()-started}
    print("Fixed before classrooms", digest([traces, new]), flush=True)
    arms = ("attempt",) if original else (*s.ARMS, "attempt")
    with ProcessPoolExecutor(10) as pool:
        mid = perf_counter()
        practice = p.school(key, menu, traces, pool, arms)
        if original:
            assert practice["graphs"] == previous["practice"]["graphs"]
        systems, changed = controls(practice["rows"], original)
        lock = dict(source=source, menu=menu, traces=traces, new=new, practice=practice,
                    systems=systems, changed=changed, seed=key, charges=p.charges())
        bound = digest(lock)
        print("Fixed before public transfer", bound, flush=True)
        timing["practice"] = perf_counter()-mid
        mid = perf_counter()
        monitor = p.monitor(key, menu, systems, pool)
        timing["monitor"] = perf_counter()-mid
        swap = None
        if original:
            assert monitor["graphs"] == previous["monitor"]["graphs"]
        else:
            mid = perf_counter()
            swap = p.monitor(key, t.roster(new), changed, pool)
            assert swap["graphs"] == monitor["graphs"]
            timing["swap"] = perf_counter()-mid
    timing["elapsed"] = perf_counter()-started
    out = dict(plan=lock, digest=bound, monitor=monitor, swap=swap, runtime=runtime, seconds=timing)
    with (HERE/f"attempt-{key}.json").open("x") as f:
        json.dump(out, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def replay(key):
    record = json.loads((HERE/f"attempt-{key}.json").read_bytes())
    plan, panel = record["plan"], record["monitor"]
    assert digest(plan) == record["digest"] and plan["seed"] == key
    assert plan["charges"] == p.charges() and digest(plan["menu"]) == digest(harvest.fixed())
    rows = plan["practice"]["rows"]
    original = key == 6602
    review.school(rows, plan["traces"], ("attempt",) if original else (*s.ARMS, "attempt"))
    assert digest(controls(rows, original)) == digest([plan["systems"], plan["changed"]])
    results = panel["results"].copy()
    hits = review.examine(panel, plan["systems"])
    if original:
        old, old_hits = review.replay(key)
        assert old["traces"] == plan["traces"] and old["monitor"]["graphs"] == panel["graphs"]
        assert old["practice"]["graphs"] == plan["practice"]["graphs"]
        results.update(old["monitor"]["results"])
        hits.update(old_hits)
        rows = old["practice"]["rows"]
    else:
        assert record["swap"]["graphs"] == panel["graphs"]
        review.examine(record["swap"], plan["changed"])
    return results, hits, p.gate(results, rows), compare(results)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--seed", type=int, choices=[6602, 6603, 6604], required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        run(args.seed)
    summary, paired, gate, matched = replay(args.seed)
    print("10B", gate, "Attempt test", matched)
    for group in s.VIEWS:
        print(group, review.compare(paired[group+".6"], paired[group+".attempt"]))
