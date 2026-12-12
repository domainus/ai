"""Ten updates with fixed prompt difficulty, continuous weights and verifier history."""

import copy
from fractions import Fraction
from pathlib import Path
import sys
from time import perf_counter

from ..policy import BUDGET, Meter, checkpoint, deterministic
from ..records import manifest, save, write
from ..train import as_arrays, distill, supervised, warm
from .design import ARMS, K, SEEDS, WARM_STEPS, mode


@deterministic
def train_seed(root, seed, *, arms=ARMS, generations=K):
    folder = root / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    net0, stats, data = warm(seed, WARM_STEPS)
    checkpoint(net0, folder / "initial.npz")
    save(folder / "warm.npz", **as_arrays(data))
    write(folder / "warm.json", stats)
    times = {"warm": perf_counter() - start}
    offset = seed % len(arms)
    for arm in arms[offset:] + arms[:offset]:
        old_fraction = Fraction(1, 2)
        dest = folder / arm
        dest.mkdir()
        net = copy.deepcopy(net0)
        times[arm] = []
        for g in range(1, generations + 1):
            start = perf_counter()
            meter = Meter()
            out = dest / f"examples_{g}.npz"
            selector = mode(arm, g)
            if arm == "sft":
                stats = supervised(net, meter, seed, g, 5, out)
            else:
                stats = distill(net, net0, meter, seed, selector, g, 5, old_fraction, out)
                old_fraction = Fraction(stats["selected_valid"], 900)
            stats.update(seed=seed, arm=arm, generation=g, length=5, mode=selector,
                         cost=meter.report(BUDGET))
            checkpoint(net, dest / f"model_{g}.npz")
            write(dest / f"train_{g}.json", stats)
            times[arm].append(perf_counter() - start)
    write(root / f"timing_{seed}.json", times)
    write(root / f"manifest_{seed}.json", manifest(folder))
    print(f"trained seed={seed} arms={len(arms)} generations={generations}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[2])
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    train_seed(Path(sys.argv[1]), seed)
