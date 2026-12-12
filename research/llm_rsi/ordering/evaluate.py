"""Only the projection probe uses the public training evidence in the examiner."""

from time import perf_counter

from ..exploration.examiner import Examiner
from ..policy import deterministic
from ..records import load, manifest, sha, write
from . import design, exam, task
from ..cadence.audit import public_probe
from .audit import projection
from ..conflict.model import restore


@deterministic
def score_seed(training, dest, log, replica, seed, ops, lengths, *, arms=None, generations=None):
    arms = design.ARMS if arms is None else arms
    generations = design.K if generations is None else generations
    examiner = Examiner(design, "c11", task.valid_programs, exam.oracle_batch, None)
    base, out = training / str(seed), dest / str(seed)
    out.mkdir()
    original = base / "initial.npz"
    ref = restore(original)
    common = {"replica": replica, "seed": seed}
    start = perf_counter()
    rows, first = examiner.initial(ref, seed, ops, lengths, log,
                          dict(common, model=sha(original), arm="initial", g=0), out)
    rows[0]["public_probe"] = public_probe(ref)
    times = [perf_counter()-start]
    for arm in arms:
        before = ref
        for g in range(1, generations+1):
            start = perf_counter()
            path = base/arm/f"model_{g}.npz"
            stats = load(base/arm/f"train_{g}.json")
            identity = dict(common, model=sha(path), arm=arm, g=g)
            net = restore(path)
            rows.append(examiner.trained(net, ref, seed, arm, g, stats, first, ops, lengths, log, identity, out))
            rows[-1]["public_probe"] = public_probe(net)
            if arm in design.PROJECTED:
                rows[-1]["projection"] = projection(before, net, base/arm/f"examples_{g}.npz", arm, g)
            before = net
            times.append(perf_counter()-start)
    write(out/"rows.json", rows)
    write(dest/f"timing_{seed}.json", times)
    write(dest/f"manifest_{seed}.json", manifest(out))
    print(f"scored c11 replica={replica} seed={seed} checkpoints={len(times)}", flush=True)
