"""Reproduce the public deployment allowlist from the retired study's public hashes."""

import json
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent/"trial1"
WORKER = ("PLAN.md", "__init__.py", "fit.py", "run.sh")
CHECKPOINTS = ("policy_4096.npz", "judge0.npz", "judge1.npz", "judge2.npz")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def binding():
    freeze = TRIAL/"freeze.json"
    if digest(freeze) != "68fe07abfccc1c614c45a6b937dc4a6e10c831236ffe7624b7a216eaf8973416":
        raise ValueError("unexpected source study")
    seeds = json.loads(freeze.read_bytes())["seeds"]
    if set(seeds) != {str(s) for s in range(3101, 3117)}:
        raise ValueError("generator roster")
    runtime = json.loads((TRIAL/"producer.json").read_bytes())["runtime"]
    if any(digest(HERE.parent/name) != h for name, h in runtime["sources"].items()):
        raise ValueError("changed public producer")
    inputs = {f"{s}/{k}": row["members"][k] for s, row in seeds.items() for k in CHECKPOINTS}
    if len(set(inputs.values())) != 64:
        raise ValueError("duplicated starting asset")
    return dict(runtime=runtime, inputs=inputs, worker={k: digest(HERE/k) for k in WORKER})


if __name__ == "__main__":
    print(json.dumps(binding(), sort_keys=True, indent=2))
