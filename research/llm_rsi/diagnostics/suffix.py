"""Independent continuation replay on retired signed and timing training replicas.

This reads public training records only. No test programs, exam keys or grade reconstruction.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..policy import deterministic
from ..records import load, sha, write
from ..prepare import require, CORES
from ..parity import suffix


@deterministic
def check(cycle, seed):
    if cycle == 12:
        from ..signed import design, model, prepare
    elif cycle == 13:
        from ..temporal import design, model, prepare
    else:
        raise ValueError("retired cycles only")
    producer = prepare.producer
    record = load(producer.RESULTS/"training.json")
    root = producer.TRAINING

    def bound(name):
        name = f"{seed}/{name}"
        require(sha(root/name) == record["files"][name], "changed training input")
        return root/name

    initial = model.restore(bound("initial.npz"))
    visited = 0
    worst = 0.
    for arm in design.ARMS:
        if arm in design.SFT:
            continue
        for g in range(1, design.K+1):
            source = initial if g == 1 or arm == "frozen" else model.restore(bound(f"{arm}/model_{g-1}.npz"))
            with np.load(bound(f"{arm}/examples_{g}.npz"), allow_pickle=False) as f:
                data = {k: f[k] for k in ("tokens", "starts", "ops", "semantic_logp", "alias_logp",
                                          "logp", "behavior_logp", "entropy")}
            error = suffix.verify(data, source, f"c{cycle}", seed, g)
            worst = max(worst, error)
            visited += len(data["tokens"])*8*9
    return dict(cycle=cycle, seed=seed, continuation_tokens=visited, max_log_or_entropy_error=worst)


def audit():
    from ..signed import design as signed
    from ..temporal import design as timing
    jobs = [(c, s) for c, d in ((12, signed), (13, timing)) for s in d.SEEDS]
    records = {}
    with ProcessPoolExecutor(max_workers=CORES, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(check, c, s) for c, s in jobs]
        for job, future in zip(jobs, futures, strict=True):
            row = future.result()
            print(job, row["max_log_or_entropy_error"], flush=True)
            records[str(job[1])] = row
    return dict(issued_by=sha(Path(__file__)), kernel=sha(Path(suffix.__file__)), results=records,
                training={name: sha(Path(__file__).parents[1]/name/"results"/"training.json")
                          for name in ("signed", "temporal")})


if __name__ == "__main__":
    result = audit()
    dest = Path(__file__).with_name("suffix12to13.json")
    if dest.exists():
        require(load(dest) == result, "retrospective mismatch")
    else:
        write(dest, result)
