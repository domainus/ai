"""Local provenance checks. The training and inference processes never import this module."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from . import design as d
from . import protocol as p
from . import spectrum
from .deploy import panels
from .runtime import sha

HERE = Path(__file__).resolve().parent
TRIAL = HERE/"trial1"
STORE = HERE/"artifacts"/"trial1"
RECEIPTS = ("fit-stdout.txt", "audit-stdout.txt", "preflight.txt", "rehearsal.json")
WORKER = ("__init__", "design", "protocol", "deploy", "model", "runtime", "syntax", "views")


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def key_metadata(path):
    """Preflight file metadata only. The sole reader is the reserved constructor."""
    parent, info = path.parent.lstat(), path.lstat()
    require(stat.S_ISDIR(parent.st_mode) and stat.S_ISREG(info.st_mode)
            and info.st_size == 32 and info.st_nlink == 1
            and parent.st_uid == info.st_uid == os.getuid() and (info.st_mode & 0o400)
            and not ((parent.st_mode | info.st_mode) & 0o077)
            and os.access(path, os.R_OK), "key file metadata")


def archive(root, expected):
    """Reject altered contents, extra files, traversal and link substitutions."""
    actual = {str(x.relative_to(root)) for x in root.rglob("*") if x.is_file()}
    require(not root.is_symlink() and not any(x.is_symlink() for x in root.rglob("*")),
            "symbolic link in evidence")
    require(actual == set(expected) | {"manifest.json"}, "evidence membership")
    ledger = root/"manifest.json"
    entries = read(ledger)
    require(set(entries) == set(expected), "manifest membership")
    for name, digest in entries.items():
        require(sha(root/name) == digest, "changed "+name)
    return sha(ledger)


def read_fit_log(root, seed, tag, digest):
    path = root/"logs"/f"{seed}.{tag}"
    text = path.read_text().splitlines()
    last = text[-1].split()
    require(last[:4] == ["complete", str(seed), digest, "seconds"] and last[5] == "reserved",
            "incomplete GPU record")
    require([l.split()[1:3] for l in text if l.startswith("visit ")] ==
            [[a, str(g)] for a in p.STUDY for g in p.HISTORY], "visit sequence")
    return dict(sha256=sha(path), seconds=float(last[4]), bytes=int(last[6]))


def weight_ranks(root, digest, training, seed):
    loc = root/"spectra"/str(seed)
    require(archive(loc, {"ranks.json", "spectra.npz"}) == digest, "spectrum digest")
    summary = read(loc/"ranks.json")
    require(summary["seed"] == seed and summary["training"] == training, "weight binding")
    matrices = {}
    for name, _, layers, outputs in spectrum.checkpoints():
        matrices[name] = spectrum.matrices(layers, outputs)
    require(set(summary["ranks"]) == set(matrices), "checkpoint roster")
    with np.load(loc/"spectra.npz", allow_pickle=False) as arrays:
        keys = {f"{label}/{k}" for label, m in matrices.items() for k in m}
        require(set(arrays.files) == keys and len(keys) == 1651, "matrix roster")
        for label, names in matrices.items():
            require(set(summary["ranks"][label]) == set(names), "matrix membership")
            for k, size in names.items():
                v = arrays[f"{label}/{k}"]
                r = summary["ranks"][label][k]
                require(v.shape == (min(size),) and v.dtype == np.float64 and 0 < r <= min(size)+1e-8
                        and abs(spectrum.effective(v)-r) < 1e-9, "singular values or entropy")
    return summary["ranks"]


def fit_record(root, seed, locked):
    source = root/"trained"/str(seed)
    primary = source/"manifest.json"
    digest = sha(primary)
    require(sha(root/f"repeats/{seed}.json") == digest, "training replay mismatch")
    members = read(primary)
    require(sha(source/"config.json") == members["config.json"], "training configuration")
    spec = read(source/"config.json")
    require(spec["runtime"] == locked["runtime"] and spec["seed"] == seed
            and spec["design"] == json.loads(json.dumps(d.config())), "training runtime")
    log = {k: read_fit_log(root, seed, k, digest) for k in ("fit", "repeat")}
    path = root/f"audit/{seed}.json"
    audit = read(path)
    inputs, visits = audit["public"], audit["visits"]
    require(audit["config"] == members["config.json"] and audit["seed"] == seed
            and audit["manifest"] == digest and audit["files"] == len(members) == 312,
            "incomplete census")
    require(len(inputs["intersections"]) == 6 and not any(inputs["intersections"].values())
            and inputs["draws"] == 786432 and inputs["max_lp_delta"] < 1e-12
            and visits["max_lp_delta"] < 1e-12 and visits["draws"] == 215040
            and visits["updates"] == 45 and visits["optimizer_steps"] == 720
            and visits["flops"] == 3518360369233920 and audit["setup"] == 22517506363097088,
            "audit totals")
    spectra = sha(root/f"spectra/{seed}/manifest.json")
    weight_ranks(root, spectra, digest, seed)
    return dict(training=digest, audit=sha(path), spectra=spectra, log=log,
                census=audit, members=members)


def code_index():
    """Only source, test and protocol paths. Never walk private directories."""
    sources = sorted(HERE.glob("*.py"))+sorted(HERE.glob("*.sh"))
    docs = [HERE/n for n in ("TRIAL1.md", "PREFIT.md", "SEARCH.md", "EXAM.md", "ORDER.md",
                             "TURNOVER.md", "COUPLING.md", "SHUFFLE.md", "AUDIT.md", "EVIDENCE.md")]
    locks = [TRIAL/n for n in ("producer.json", "commitment.json")]
    repo = HERE.parents[2]
    tests = sorted((repo/"tests").glob("test_rsi_phase2*.py"))
    return {str(x.relative_to(repo)): sha(x) for x in sources+docs+locks+tests}


def worker_sources():
    return {f"{name}.py": sha(HERE/f"{name}.py") for name in WORKER}


def verify_code(freeze):
    require(freeze["code"] == code_index(), "changed frozen code")
    require(freeze["worker"] == worker_sources(), "changed GPU staging")
    lock = read(TRIAL/"producer.json")
    for key, expected in {**lock["runtime"]["sources"], **lock["extra"]}.items():
        require(sha(HERE/key) == expected, "changed producer "+key)
    require(set(freeze["seeds"]) == set(map(str, p.RUNS)), "incomplete seeds")


def committed(path):
    """A previous local milestone pins the preceding stage independently of the GPU volume."""
    repo = HERE.parents[2]
    name = str(path.relative_to(repo))
    prior = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=repo)
    require(path.read_bytes() == prior, f"uncommitted or rolled-back evidence {name}")
    return prior


def local_runtime():
    return dict(python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__),
                platform=sys.platform, byteorder=sys.byteorder)


def validate_lock(lock):
    verify_code(lock)
    require(lock["local"] == local_runtime() and lock["restored"] == 49*len(p.RUNS)
            and lock["receipts"] == {k: sha(TRIAL/k) for k in RECEIPTS}, "changed preflight")
    committed(TRIAL/"freeze.json")


def inference_receipts(lines):
    """Use the captured local stdout stream, independently of files sent later."""
    captures = {}
    for line in lines:
        if not line.startswith("receipt "):
            continue
        _, tag, mode, seed, digest, peak = line.split()
        require(tag in ("primary", "repeat") and mode == "inference" and len(digest) == 64
                and set(digest) <= set("0123456789abcdef")
                and int(peak) > 0 and (tag, seed) not in captures, "invalid worker receipt")
        captures[tag, seed] = digest
    require(set(captures) == {(tag, str(i)) for tag in ("primary", "repeat") for i in p.RUNS},
            "incomplete worker receipts")
    for s in p.RUNS:
        require(captures["primary", str(s)] == captures["repeat", str(s)], "worker mismatch")
    return {str(i): captures["primary", str(i)] for i in p.RUNS}


def deployment(root, seed, freeze, prompts):
    path = root/"blind"/str(seed)
    files = {"config.json", "noise.npz"} | {f"{name}.npz" for name, _ in panels()}
    digest = archive(path, files)
    roster = read(path/"manifest.json")
    require(roster["early_1.npz"] == roster["recent_1.npz"] == roster["frozen_1.npz"],
            "equal policies produced different traces")
    require(sha(root/f"blind-repeat/{seed}.json") == digest, "different inference passes")
    for tag in ("primary", "repeat"):
        log = root/f"blind-logs/{seed}.{tag}"
        lines = [s.split() for s in log.read_text().splitlines() if s.startswith("inference ")]
        require(len(lines) == 1 and len(lines[0]) == 4
                and lines[0][:3] == ["inference", str(seed), digest] and int(lines[0][3]) > 0
                and (log.parent/(log.name+".err")).is_file(), "GPU log membership")
    env = {**read(TRIAL/"producer.json")["runtime"], "sources": freeze["worker"]}
    record = dict(seed=seed, training=freeze["seeds"][str(seed)]["training"], prompts=prompts,
                  design=d.config(), runtime=env)
    require(read(path/"config.json") == json.loads(json.dumps(record)), "deployment configuration")
    return digest
