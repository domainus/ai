"""Run the actual shell launchers in scratch with fabricated processes. No model or remote I/O."""

from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess

import pytest

BASE = Path(__file__).resolve().parents[1]/"research/llm_rsi/phase2"


def launcher(work, env, script, *args):
    return subprocess.run(["bash", str(BASE/script), *args], cwd=work, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)


@pytest.mark.parametrize("trial", [False, True])
@pytest.mark.parametrize("duplicate", [False, True])
def test_stderr_after_valid_receipt_and_extra_stdout(tmp_path, trial, duplicate):
    home = tmp_path/"fake-host"
    root = home/"Documents/projects/ai/research/llm_rsi/artifacts/phase2"
    run = root/"trial1"
    place = run/"issued" if trial else run/"development"
    place.mkdir(parents=True)
    (place/"prompts.npz").write_bytes(b"invented")
    (place/"ticket.json").write_bytes(b"fixture")
    tools = tmp_path/"commands"
    tools.mkdir()

    def command(name, body):
        path = tools/name
        path.write_text("#!/bin/bash\nset -eu\n"+body+"\n")
        path.chmod(0o700)

    command("hostname", "echo bazzite")
    command("stat", "echo 700")
    command("df", "echo 'volume 0 0 120000000 0 /'")
    if not shutil.which("sha256sum"):
        command("sha256sum", 'exec shasum -a 256 "$@"')
    command("python", """
if [[ "$2" == "-" ]]; then cat >/dev/null; exit 0; fi
if [[ "$2" == "-c" ]]; then echo layout; exit 0; fi
[[ "$3" == "-m" && "$4" == "research.llm_rsi.phase2.deploy" ]]
mkdir "$6"
echo fixture > "$6/manifest.json"
hash="$(sha256sum "$6/manifest.json" | cut -d' ' -f1)"
echo "inference $7 $hash 1000"
if [[ "$DUP" == 1 ]]; then echo "inference $7 $hash 1000"; fi
echo "late stdout"
echo "teardown warning" >&2
""")
    env = dict(os.environ, HOME=str(home), TMPDIR=str(tmp_path), TMP=str(tmp_path), TEMP=str(tmp_path),
               RSI_ROOT=str(root), PATH=str(tools)+":"+os.environ["PATH"], DUP=str(int(duplicate)))
    if trial:
        seed = "3101"
        result = launcher(tmp_path, env, "blind.sh", sha256(b"fixture").hexdigest(), seed)
    else:
        run = place
        seed = "2902"
        result = launcher(tmp_path, env, "rehearse.sh", "public", "bound")
    if duplicate:
        assert result.returncode != 0 and "receipt " not in result.stdout
        return
    assert result.returncode == 0, result.stderr
    digest = sha256(b"fixture\n").hexdigest()
    for tag in ("primary", "repeat"):
        assert result.stdout.count(f"receipt {tag} inference {seed} {digest} 1000") == 1
        assert (run/f"blind-logs/{seed}.{tag}.err").read_text() == "teardown warning\n"
    assert (run/f"blind-repeat/{seed}.json").read_bytes() == b"fixture\n"
