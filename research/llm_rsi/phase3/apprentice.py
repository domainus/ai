"""One public pass with a fresh practice block for every update. Seed 6101."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import curriculum as t, relay, instruments as ins
from .assembly import options, decode
from .offspring import Author, start, tokens
from .relearn import AuditedBuilder
from .reviewer import signals

e = t.e
SCHOOL = 24
ROLES = dict(practice=t.STEPS*t.GROUP, school=SCHOOL, relay=SCHOOL, application=SCHOOL)


def menu_key(seed, role, i):
    return e.seed(seed, "apprentice", role, i)


def collect(seed, role, writer, bench, probe):
    rows = []
    for i in range(ROLES[role]):
        key = menu_key(seed, role, i)
        proposals, trace = writer.write(key, "donor")
        menu = options(key, proposals)
        raw = ins.measure(probe, bench.pool, key, menu, "probe")
        rng = np.random.default_rng(e.seed(key, "order"))
        record = dict(trace=trace, order=rng.permutation(t.WIDTH).tolist(),
                      flat=int(rng.integers(len(t.I))), scores=signals(raw[None])[0].tolist(),
                      starts=raw.size//ins.WIDTH, hits=int((raw[..., 1] == 0).sum()),
                      probes_sha=sha256(raw.astype("<i4").tobytes()).hexdigest())
        if role != "application":
            for name in (("source", "effect") if role == "practice" else ("source",)):
                data = bench.run(menu, e.panel(key, name, 3), 1, role+"-"+name)
                record[name] = [(data[q][:, 0] == 0).astype(int).tolist() for q in menu]
        rows.append(record)
        if (i+1) % t.GROUP == 0:
            print(role, i+1)
    return rows


def monitor(seed, bench, application):
    answers = []
    for i, row in enumerate(application):
        key = menu_key(seed, "application", i)
        menu = options(key, decode(row["trace"]))
        data = bench.run(menu, e.panel(key, "monitor", 2), e.ATTEMPTS, "monitor")
        answers.append([(data[menu[j]] == 0).sum(1).tolist() for j in row["order"]])
        if (i+1) % t.GROUP == 0:
            print("monitor", i+1)
    return answers


def grade(paths, choices, counts, matrix):
    return relay.grade(paths, choices, counts, matrix[0][1] == matrix[1][0] == 0)


def recount(trial):
    seed = trial["seed"]
    blocks = trial["blocks"]
    for role, n in ROLES.items():
        assert len(blocks[role]) == n
        for i, row in enumerate(blocks[role]):
            key = menu_key(seed, role, i)
            rng = np.random.default_rng(e.seed(key, "order"))
            assert row["order"] == rng.permutation(t.WIDTH).tolist()
            assert row["flat"] == rng.integers(len(t.I))
            assert row["starts"] == 648 and 0 <= row["hits"] <= row["starts"]
    paths = t.train(blocks["practice"])
    assert e.digest([blocks["practice"], paths]) == trial["frozen"]
    choices = relay.ready(paths, blocks["school"], blocks["relay"], blocks["application"])
    assert e.digest([blocks, paths, choices]) == trial["fixed"]
    assert paths == trial["paths"] and choices == trial["choices"]
    checks = grade(paths, choices, trial["monitor"], trial["certificates"])
    assert checks == trial["checks"] and trial["tokens"] == tokens(sum(ROLES.values()), 0)
    assert sum(row["runs"]*row["starts"] for row in trial["costs"]) == sum(map(sum, trial["certificates"]))
    return checks


def run(seed):
    dest = e.HERE/f"lesson-{seed}.json"
    if dest.exists():
        raise FileExistsError(dest)
    clock = perf_counter()
    record, writer = start({"LESSON.md"}), Author()
    with ThreadPoolExecutor(6) as pool:
        bench = e.Bench(AuditedBuilder(), pool)
        probe = ins.Recorder()
        def gather(role):
            return collect(seed, role, writer, bench, probe)
        practice = gather("practice")
        paths = t.train(practice)
        frozen = e.digest([practice, paths])
        print("frozen", frozen, round(perf_counter()-clock, 1))
        school, later, serve = gather("school"), gather("relay"), gather("application")
        blocks = dict(practice=practice, school=school, relay=later, application=serve)
        choices = relay.ready(paths, school, later, serve)
        fixed = e.digest([blocks, paths, choices])
        print("fixed", fixed, round(perf_counter()-clock, 1))
        counts = monitor(seed, bench, serve)
    matrix = bench.engine.matrix
    checks = grade(paths, choices, counts, matrix)
    trial = dict(seed=seed, **record, runtime=writer.setup, tokens=tokens(sum(ROLES.values()), 0),
                 blocks=blocks, paths=paths, choices=choices, frozen=frozen, fixed=fixed,
                 costs=bench.cost, certificates=matrix, monitor=counts, checks=checks,
                 seconds=perf_counter()-clock)
    with dest.open("x") as f:
        print(json.dumps(trial, separators=(",", ":"), sort_keys=True, allow_nan=False), file=f)
    for label, item in checks.items():
        print(label, item["claims"], item["gates"], round(trial["seconds"], 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, default=6101)
    run(cli.parse_args().seed)
