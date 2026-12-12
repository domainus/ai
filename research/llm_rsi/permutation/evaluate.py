"""Only the projection probe uses the public training evidence in the examiner."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np

from ..censored.deploy import Examiner
from ..exploration.task import correct as check_program
from ..policy import deterministic
from ..metrics import discoveries
from ..prepare import require
from ..records import load, manifest, save, sha, write
from ..temporal import retention
from . import design, exam, stress
from .family import TABLE
from .audit import projection, public_probe
from ..cadence.model import restore


def perfect_stress(cells, p):
    """For a perfect verifier both events mean at least one success in the slate."""
    for width, cell in cells.items():
        rate = float(discoveries(p, int(width)).mean())
        require(cell["fp"] == cell["fn"] == 0 and cell["bounded"]
                and abs(cell["predicted_accuracy"]-rate) < 1e-13
                and abs(cell["predicted_acceptance"]-rate) < 1e-13,
                "inconsistent perfect pressure")
        cell.update(predicted_accuracy=rate, predicted_acceptance=rate, predicted_gap=0.)


def valid_programs(ops, lengths, tokens):
    """Only the deployment simulator completes the legal moves from all visible labels."""
    mapping = TABLE.copy()
    mapping[3:, 0] = 28-mapping[3:, 1:].astype(int).sum(1)
    require((np.sort(mapping, axis=1) == np.arange(8)).all(), "invalid public bijection")
    return check_program(ops, lengths, np.zeros(len(ops), np.uint8), tokens, mapping=mapping)


@deterministic
def score_seed(training, dest, log, replica, seed, ops, lengths, *, arms=None, generations=None):
    arms = design.ARMS if arms is None else arms
    generations = design.K if generations is None else generations
    base, out = training / str(seed), dest / str(seed)
    out.mkdir()

    def examiner(identity):
        batch = exam.Batch(log, identity, valid_programs)

        @contextmanager
        def logged(ledger, meta, prompts, sizes, tokens):
            with batch.reference(ledger, meta, prompts, sizes, tokens) as values:
                if meta["g"] == 0:
                    stress.record(base, out, prompts, values[0])
                yield values

        return Examiner(design, "c17", batch.deploy, logged, None)

    original = base / "initial.npz"
    ref = restore(original)
    start = perf_counter()
    common = {"replica": replica, "seed": seed}
    identity = dict(common, model=sha(original), arm="initial", g=0)
    rows, first = examiner(identity).initial(ref, seed, ops, lengths, log, identity, out)
    with np.load(out/"initial.npz", allow_pickle=False) as f, np.load(original, allow_pickle=False) as cp:
        retention.verify_weights(f, cp)
    perfect_stress(rows[0]["stress"]["perfect"], first["p"])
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
            rows.append(examiner(identity).trained(net, ref, seed, arm, g, stats, first, ops, lengths, log, identity, out))
            rows[-1]["public_probe"] = public_probe(net)
            if arm == design.CANDIDATE:
                with np.load(out/f"{arm}_{g}.npz", allow_pickle=False) as f, np.load(path, allow_pickle=False) as cp:
                    retention.verify_weights(f, cp)
            if arm == "perfect":
                with np.load(out/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    perfect_stress(rows[-1]["stress"], f["p"])
            if arm in design.PROJECTED:
                rows[-1]["projection"] = projection(before, net, base/arm/f"examples_{g}.npz", arm, g)
            before = net
            times.append(perf_counter()-start)
    write(out/"rows.json", rows)
    write(dest/f"timing_{seed}.json", times)
    write(dest/f"manifest_{seed}.json", manifest(out))
    print(f"scored c17 replica={replica} seed={seed} checkpoints={len(times)}", flush=True)
