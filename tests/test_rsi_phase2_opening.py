import numpy as np
import pytest

from research.llm_rsi.phase2 import examiner, journal, opening, protocol
from research.llm_rsi.phase2.runtime import save, sha


def test_phase_schedule_and_duplicate_receipts(tmp_path, monkeypatch):
    assert sum(len(v) for v in opening.PHASES.values()) == len(opening.SCHEDULE) == 1511
    assert len(opening.BATCHES) == 16*46
    assert opening.bounds("reference")[0] == opening.bounds("execute")[1]
    # No test seed or private key. Hand the batch boundary a public eight-card fixture.
    x = examiner.problems(np.random.default_rng(228), (8,), 3, 1)
    invalid = np.full((3, 128, 15), 12, dtype=np.uint8)
    path = tmp_path/"blind/3101/early_1.npz"
    path.parent.mkdir(parents=True)
    save(path, z=invalid, greedy=invalid[:, 0])
    first = "execute/3101/early_1"
    second = "reference/3101/early_1"
    monkeypatch.setattr(opening, "SCHEDULE", (first, second))
    receipt = tmp_path/"access.jsonl"
    for i, kind in enumerate(("execute", "reference")):
        with journal.enter(receipt, "dry", opening.SCHEDULE, i, i+1) as book:
            output = opening.execute_batch(book, tmp_path, kind, x, 3101, "early_1", sha(path))
            assert output["outcomes"] == 3*129
    items, _ = journal.parse(receipt.read_bytes(), "dry")
    assert items[0]["details"] == items[2]["details"]
    assert items[1]["details"] == items[3]["details"]
    with pytest.raises(ValueError):
        opening.execute_batch(None, tmp_path, "execute", x, 3101, "early_1", "tampered")


def test_fixed_pair_labels_and_metadata_order():
    assert len(protocol.RUNS) == 16
    assert opening.SCHEDULE[0] == "construct" and opening.SCHEDULE[-1] == "retire"
    assert opening.SCHEDULE.count("execute/3101/early_3") == 1


def test_existing_execution_marker_survives_journal_rollback(tmp_path):
    stage = tmp_path/"execute"
    opening.reserve_directory(stage)
    # Even if a tracked file was restored, the grading directory is outside the Git tree.
    with pytest.raises(FileExistsError):
        opening.reserve_directory(stage)


def test_complete_precheck_rejects_damage_at_last_seed(tmp_path, monkeypatch):
    from research.llm_rsi.phase2.runtime import manifest, write
    monkeypatch.setattr(protocol, "RUNS", (3101, 3116))
    monkeypatch.setattr(opening, "panels", lambda: [("initial", "x")])
    sources = {}
    for seed in protocol.RUNS:
        folder = tmp_path/f"blind/{seed}"
        folder.mkdir(parents=True)
        for name in ("initial.npz", "noise.npz", "config.json"):
            (folder/name).write_bytes(b"test")
        write(folder/"manifest.json", manifest(folder))
        sources[str(seed)] = sha(folder/"manifest.json")
    opening.precheck(tmp_path, sources)
    (folder/"initial.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        opening.precheck(tmp_path, sources)
    assert not (tmp_path/"execute").exists()
