import pytest

from research.llm_rsi.phase2 import custody
from research.llm_rsi.phase2.runtime import manifest, sha, write


def test_no_hidden_content_in_code_index():
    code = custody.code_index()
    assert all("/artifacts/" not in k and "/private/" not in k for k in code)
    assert "tests/test_rsi_phase2_custody.py" in code
    assert "research/llm_rsi/phase2/trial1/commitment.json" in code
    assert "examiner.py" not in custody.worker_sources()
    freeze = dict(code=code, worker=custody.worker_sources(),
                  seeds={str(seed): {} for seed in custody.p.RUNS})
    custody.verify_code(freeze)
    with pytest.raises(ValueError, match="changed"):
        custody.verify_code({**freeze, "worker": {}})


def test_refuse_changed_member_extra_file_and_alias(tmp_path):
    folder = tmp_path/"archive"
    folder.mkdir()
    member = folder/"main"
    member.write_bytes(b"ok")
    write(folder/"manifest.json", manifest(folder))
    expected = sha(folder/"manifest.json")
    assert custody.archive(folder, ["main"]) == expected
    member.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        custody.archive(folder, ["main"])
    member.unlink()
    outside = tmp_path/"real"
    outside.write_bytes(b"ok")
    member.symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic"):
        custody.archive(folder, ["main"])
    with pytest.raises(ValueError):
        custody.archive(folder, ["../real"])


def test_independent_inference_receipts():
    lines = [f"receipt {tag} inference {seed} {str(seed)*16} 1234"
             for seed in custody.p.RUNS for tag in ("primary", "repeat")]
    assert len(custody.inference_receipts(lines)) == 16
    for bad in (lines[:-1], lines+lines[:1], [lines[0].replace("31013101", "01234567")]+lines[1:]):
        with pytest.raises(ValueError):
            custody.inference_receipts(bad)


def test_only_file_metadata_checked_before_reservation(tmp_path, monkeypatch):
    path = tmp_path/"opaque"
    path.write_bytes(b"x"*32)
    path.chmod(0o600)
    tmp_path.chmod(0o700)
    with monkeypatch.context() as guard:
        guard.setattr(type(path), "open", lambda *a, **kw: pytest.fail("read secret file"))
        custody.key_metadata(path)
    path.chmod(0o644)
    with pytest.raises(ValueError):
        custody.key_metadata(path)
    path.chmod(0o600)
    alias = tmp_path/"link"
    alias.symlink_to(path)
    with pytest.raises(ValueError):
        custody.key_metadata(alias)
    path.write_bytes(b"x"*31)
    with pytest.raises(ValueError):
        custody.key_metadata(path)
    with pytest.raises(FileNotFoundError):
        custody.key_metadata(tmp_path/"absent")
