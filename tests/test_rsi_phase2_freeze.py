import json

import numpy as np
import pytest

from research.llm_rsi.phase2 import custody, dryrun, freeze, public
from research.llm_rsi.phase2.runtime import save, sha


def one():
    log = dict(seconds=12.34, bytes=1000)
    return {"3101": dict(training="a"*64, audit="b"*64, spectra="c"*64,
                         log=dict(fit=log, repeat=log))}


def test_distinct_producer_receipts():
    finished = f"complete 3101 {'a'*64} seconds 12.34 reserved 1000"
    lines = ["runtime {'x':1}", "training 3101 start", finished,
             "clean process 3101 start", finished, "matched 3101 finish"]
    freeze.fit_stream(lines, one(), {"x": 1})
    with pytest.raises(ValueError):
        freeze.fit_stream(lines[:-1], one(), {"x": 1})
    lines[4] = finished.replace("aa", "ba", 1)
    with pytest.raises(ValueError):
        freeze.fit_stream(lines, one(), {"x": 1})
    logs = [f"audited 3101 {'a'*64} {'b'*64}", f"spectra 3101 1651 {'c'*64}"]
    freeze.audit_stream(logs, one())
    with pytest.raises(ValueError):
        freeze.audit_stream(logs[::-1], one())


def test_require_all_restored_and_same_worker():
    item = dict(seeds=[dict(seed=3101, training="a"*64, restored=49)],
                runner=sha(custody.HERE/"preflight.sh"), inference=sha(custody.HERE/"blind.sh"),
                runtime=dict(sources=custody.worker_sources()), bytes_free=[52 << 30, 6 << 30])
    screen = ["loaded 3101 49", json.dumps(item)]
    assert freeze.gpu_screen(screen, one(), {}) == 49
    for change in (dict(bytes_free=[48 << 30, 8 << 30]), dict(bytes_free=[60 << 30, 4 << 30]),
                   dict(runtime={}), dict(seeds=[]),
                   dict(inference="a"*64), dict(runner="f"*64)):
        with pytest.raises(ValueError):
            freeze.gpu_screen([screen[0], json.dumps({**item, **change})], one(), {})


def test_dry_schedule_never_uses_trial_problems_or_trial_noise():
    tasks = dryrun.fixtures()
    assert tasks.shape == (96, 9) and public.development(tasks).all()
    assert ((tasks[:, 1:] > 10).sum(1) == 1).all()
    assert not set(dryrun.SCHEDULE) & set(dryrun.opening.SCHEDULE)
    assert dryrun.STREAM not in dryrun.p.RUNS


def test_same_rehearsal_grader_as_trial(tmp_path, monkeypatch):
    seed = dryrun.STREAM
    tasks = dryrun.fixtures()[:2]
    folder = tmp_path/f"blind/{seed}"
    folder.mkdir(parents=True)
    z = np.full((len(tasks), 128, 15), 12, dtype=np.uint8)
    target = folder/"early_1.npz"
    save(target, z=z, greedy=z[:, 0])
    (folder/"manifest.json").write_text(json.dumps({target.name: sha(target)}))
    mock = lambda _: (tasks, {}, "dev", "digest")
    monkeypatch.setattr(dryrun, "validate", mock)
    monkeypatch.setattr(dryrun, "LABELS", ("early_1",))
    monkeypatch.setattr(dryrun, "SCHEDULE",
                        tuple(f"{s}/{seed}/early_1" for s in ("execute", "reference")))
    dryrun.grade("execute", tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        dryrun.receipts(tmp_path, "dev")
    dryrun.grade("reference", tmp_path)
    records, _ = dryrun.receipts(tmp_path, "dev")
    assert records["early_1"]["outcomes"] == 258
    with pytest.raises(ValueError, match="spent"):
        dryrun.grade("reference", tmp_path)
