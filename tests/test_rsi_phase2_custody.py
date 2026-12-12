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
