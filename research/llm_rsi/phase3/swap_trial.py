"""Phase III 17B. Public-only trial and frozen, paired transfer."""
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

from . import swap_teaching as coach, swap_monitor as monitor
from .domain import HERE
from .offspring import start
from .pilot import digest


def persist(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def run(key, output):
    lock, score = output/f"swap-lesson-{key}.json", output/f"swap-transfer-{key}.json"
    if lock.exists() or score.exists():
        raise FileExistsError("spent development seed")
    start_time = perf_counter()
    environment = start(["SWAP_TRIAL.md", "SWAP_SCREEN.md", "SCHEDULING.md"])
    draws = coach.propose(key)
    print("Qwen proposals", round(perf_counter()-start_time, 2))
    with ProcessPoolExecutor(max_workers=8) as pool:
        history, actors = coach.train(key, draws, pool)
        print("Frozen teachers", digest(actors), round(perf_counter()-start_time, 2))
        schools = list(pool.map(coach.reset, [(key, i, draw, actors)
                                              for i, draw in enumerate(draws["transfer"])]))
        lesson = dict(seed=key, **environment, draws=draws, history=history, schools=schools,
                      actors=digest(actors), seconds=perf_counter()-start_time)
        persist(lock, lesson)
        frozen = digest(lesson)
        print("Frozen students", frozen, round(perf_counter()-start_time, 2))
        data = monitor.evaluate(key, schools, pool)
    gates = {role+"/"+mode: monitor.gate(data, role, mode)
             for mode in coach.GRADES for role in ("direct", "double")}
    print("Gates", gates)
    persist(score, dict(seed=key, freeze=frozen, data=data, checks=gates, seconds=perf_counter()-start_time))


if __name__ == "__main__":
    run(coach.KEY, HERE)
