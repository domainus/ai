"""Bind both clean processes before any public score is computed."""

import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(3101, 3117))
PASSES = ("primary", "repeat")


def digest(blob):
    return sha256(blob).hexdigest()


def read_receipts(root):
    files = {f"{s}.{t}" for s in SEEDS for t in PASSES}
    if {p.name for p in (root/"receipts").iterdir()} != files:
        raise ValueError("missing or extra process")
    return dict(log=(root/"run.log").read_bytes().decode("ascii"),
                outputs={f: (root/"receipts"/f).read_bytes().decode("ascii") for f in sorted(files)})


def matched(raw):
    """Reject incomplete or reordered logs, malformed receipts and unpaired manifests."""
    lock = digest((HERE/"lock.json").read_bytes())
    names = {f"{s}.{t}" for s in SEEDS for t in PASSES}
    if set(raw) != {"log", "outputs"} or raw["outputs"].keys() != names:
        raise ValueError("process roster")
    events = [f"{stage} {s}" for s in SEEDS for stage in ("start", "primary", "matched")]
    last = datetime.min
    for prefix, line in zip([*events, "complete"], raw["log"].splitlines(keepends=True), strict=True):
        now = datetime.strptime(line.split()[-1], "%Y-%m-%dT%H:%M:%SZ")
        if now < last or line != f"{prefix} {now:%Y-%m-%dT%H:%M:%SZ}\n":
            raise ValueError("worker event order or stderr")
        last = now
    manifests = {}
    for s in SEEDS:
        for t in PASSES:
            value = raw["outputs"][f"{s}.{t}"]
            _, _, h, memory = value.split()
            if (len(h) != 64 or bytes.fromhex(h).hex() != h or int(memory) <= 0
                    or value != f"{s} {lock} {h} {int(memory)}\n"):
                raise ValueError("invalid worker receipt")
            if manifests.setdefault(s, h) != h:
                raise ValueError("fresh-process mismatch")
    if len(set(manifests.values())) != len(SEEDS):
        raise ValueError("duplicate manifests")
    return manifests


def pinned():
    return json.loads((HERE/"receipts.json").read_bytes())


if __name__ == "__main__":
    import sys
    data = read_receipts(Path(sys.argv[1]))
    matched(data)
    print(json.dumps(data, indent=2, sort_keys=True))
