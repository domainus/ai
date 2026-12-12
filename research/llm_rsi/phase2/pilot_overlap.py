"""Count public task overlap from the four original pilot archives."""

import json
import os
from pathlib import Path

import numpy as np

from .public import key


def keys(files, field="tasks"):
    data = []
    for name in sorted(files):
        with np.load(name, allow_pickle=False) as f:
            data.append(key(f[field]))
    return np.concatenate(data)


def overlap(root):
    src = root/"rehearsal-2401"
    q = keys(src.glob("public_*.npz"))
    a = keys(src.glob("public_*.npz"), "anchors").reshape(5, 8192)
    t = keys((root/"teacher-2101").glob("examples_*.npz"))
    j = np.stack([np.isin(q, keys((root/"judges-2201").glob(f"judge{i}_examples_*.npz")))
                  for i in range(3)])
    x = keys((root/"profile-2301").glob("dev_*.npz"))
    y = keys([src/"dev/warm/dev.npz"])
    return dict(query_total=len(q), query_distinct=len(np.unique(q)), teacher=int(np.isin(q, t).sum()),
                any_judge=int(j.any(0).sum()), all_judges=int(j.all(0).sum()),
                sft=int(np.isin(q, a).sum()), anchor=int(np.isin(q, a[:, :1024]).sum()),
                rehearsal_dev=len(y), profile_dev=len(x), profile_overlap=int(np.isin(y, x).sum()))


if __name__ == "__main__":
    print(json.dumps(overlap(Path(os.environ["RSI_ROOT"])/"public"), sort_keys=True, indent=2))
