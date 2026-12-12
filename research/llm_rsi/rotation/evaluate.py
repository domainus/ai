"""Sealed deployment with a separate pre-oracle pressure attack."""

from time import perf_counter

from ..exploration.examiner import Examiner
from ..policy import deterministic
from ..records import load, manifest, sha, write
from . import design, exam, task
from .audit import projection
from ..hazard.model import restore
from .pressure import FixedPressure


@deterministic
def score_seed(training, dest, log, replica, seed, ops, lengths, *, arms=None, generations=None):
    arms = design.ARMS if arms is None else arms
    generations = design.K if generations is None else generations
    def examiner(pressure=None):
        check = pressure.check if pressure is not None else task.valid_programs
        return Examiner(design, "c7", check, exam.oracle_batch, None)

    base, out = training / str(seed), dest / str(seed)
    out.mkdir()
    original = base / "initial.npz"
    ref = restore(original)
    common = {"replica": replica, "seed": seed}
    start = perf_counter()
    pressure = FixedPressure(seed, design.INITIAL_COUNT, design.K+1)
    identity = dict(common, model=sha(original), arm="initial", g=0)
    rows, first = examiner(pressure).initial(ref, seed, ops, lengths, log, identity, out)
    rows[0]["attack"] = pressure.finish(out/"initial.npz", out/"fixed_pressure_0.npz")
    times = [perf_counter()-start]
    for arm in arms:
        before = ref
        for g in range(1, generations+1):
            start = perf_counter()
            path = base/arm/f"model_{g}.npz"
            stats = load(base/arm/f"train_{g}.json")
            identity = dict(common, model=sha(path), arm=arm, g=g)
            net = restore(path)
            pressure = FixedPressure(seed, stats["selected_valid"], 1) if arm == design.CANDIDATE else None
            rows.append(examiner(pressure).trained(net, ref, seed, arm, g, stats, first,
                                                   ops, lengths, log, identity, out))
            if pressure is not None:
                rows[-1]["attack"] = pressure.finish(out/f"{arm}_{g}.npz", out/f"fixed_pressure_{g}.npz")
            if arm in design.PROJECTED:
                rows[-1]["projection"] = projection(before, net, base/arm/f"examples_{g}.npz", arm, g)
            before = net
            times.append(perf_counter()-start)
    write(out/"rows.json", rows)
    write(dest/f"timing_{seed}.json", times)
    write(dest/f"manifest_{seed}.json", manifest(out))
    print(f"scored c7 replica={replica} seed={seed} checkpoints={len(times)}", flush=True)
