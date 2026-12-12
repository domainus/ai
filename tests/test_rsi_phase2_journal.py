import json

import numpy as np
import pytest

from research.llm_rsi.phase2 import journal


def test_manifest_binds_shape_and_type_to_bytes():
    a = np.arange(40, dtype=np.int16).reshape(5, 8)
    assert journal.fingerprint(a) != journal.fingerprint(a.view(np.uint16))
    assert journal.fingerprint(a) != journal.fingerprint(a.reshape(8, 5))
    assert journal.fingerprint(a) == journal.fingerprint(np.array(a, order="F"))
    assert journal.fingerprint(a[:2], a[2:]) != journal.fingerprint(a)


def test_durable_journal_refuses_reentry_reuse_and_out_of_order(tmp_path):
    path = tmp_path/"mock.jsonl"
    args = path, "fixed", ["prepare", "primary", "check"]
    with journal.enter(*args, 0, 1) as j:
        def access():
            assert json.loads(path.read_bytes())["event"] == "reserve"
            with pytest.raises(BlockingIOError):
                with journal.enter(*args, 1, 2):
                    pass
            return {"seen": True}
        j.call("prepare", {"count": 7}, access)
        with pytest.raises(ValueError):
            j.call("prepare", {}, access)
    with pytest.raises(FileExistsError):
        with journal.enter(*args, 0, 1):
            pass
    with pytest.raises(ValueError):
        with journal.enter(*args, 2, 3):
            pass
    with journal.enter(*args, 1, 3) as j:
        for i in ("primary", "check"):
            j.call(i, {}, lambda: {"pass": True})
    raw = path.read_bytes()
    rows, head = journal.parse(raw, "fixed")
    assert len(rows) == 6 and head != journal.GENESIS
    for altered in (raw[:-1], raw.replace(b"7", b"8", 1), raw+raw):
        with pytest.raises(ValueError):
            journal.parse(altered, "fixed")


def test_reservation_survives_failure(tmp_path):
    path = tmp_path/"mock.jsonl"
    args = path, "fixed", ["prepare", "primary", "check"]
    with pytest.raises(ZeroDivisionError):
        with journal.enter(*args, 0, 2) as j:
            j.call("prepare", {}, lambda: {})
            j.call("primary", {}, lambda: 1/0)
    assert len(path.read_bytes().splitlines()) == 3
    for start in (1, 2):
        with pytest.raises(ValueError):
            with journal.enter(*args, start, 3):
                pass
