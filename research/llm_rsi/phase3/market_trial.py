"""18C single-pass Tier 1 trial. No test interface."""
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

from . import crew, market_monitor as monitor, market_school as school
from .domain import HERE
from .market_program import label
from .offspring import start
from .pilot import digest


def save(path, data):
    with path.open("x") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)


def motion(history, rebuilt, ids, mode):
    changed = 0
    for h in history[1:]:
        cols = [h["practice"][h["rules"][mode+"/"+a]["actor"]]["outcomes"] for a in ("self", "static")]
        changed += sum(x != y for x, y in zip(*cols, strict=True))
    own, early = [rebuilt[ids[mode+"/"+a][-1]] for a in ("self", "first")]
    delivered = sum(x != y for x, y in zip(own["outcomes"], early["outcomes"], strict=True))
    return dict(practice_vs_static=changed, replacement_vs_first=delivered,
                actual_replacement=own["child"] != early["child"])


def run(key, output):
    lock = output/f"market-rules-{key}.json"
    dest = output/f"market-hits-{key}.json"
    if lock.exists() or dest.exists():
        raise FileExistsError("spent run")
    t = perf_counter()
    record = start(["MARKET_TRIAL.md", "CREW_SCREEN.md"])
    crew.kernel()
    traces = school.proposals(key)
    print("Qwen", round(perf_counter()-t, 2))
    with ThreadPoolExecutor(max_workers=8) as pool:
        history, snapshots = school.training(pool, key, traces)
        ids = {"/".join(k): list(map(label, seq)) for k, seq in snapshots.items()}
        children, rebuilt = school.replace(pool, key, snapshots, traces)
        moves = {m: motion(history, rebuilt, ids, m) for m in school.GRADE}
        record.update(seed=key, draws=traces, snapshots=ids, history=history, rebuilt=rebuilt,
                      movement=moves, seconds=perf_counter()-t)
        save(lock, record)
        print("Locked", digest(record), moves, record["seconds"])
        t1 = perf_counter()
        scores = monitor.evaluate(pool, key, snapshots, children)
    checks = {p+"/"+m:monitor.gate(scores, p, m) for m in school.GRADE for p in ("direct", "rebuild")}
    for m in school.GRADE:
        move = moves[m]
        checks[m] = dict(practice=move["practice_vs_static"] >= 24,
                          replacement=move["replacement_vs_first"] >= 7 and move["actual_replacement"])
    print("All gates", all(all(d.values()) for d in checks.values()))
    save(dest, dict(seed=key, lock=digest(record), **scores, checks=checks, seconds=perf_counter()-t1))
    print("Total seconds", perf_counter()-t)


if __name__ == "__main__":
    run(school.KEY, HERE)
