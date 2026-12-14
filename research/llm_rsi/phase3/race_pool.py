"""One public bank of changes for learning how to test proposed upgrades."""

from hashlib import sha256
import json
from time import perf_counter

from . import patches as p
from .domain import HERE
from .offspring import start

KEY = 9320
FILE = HERE/f"race-pool-{KEY}.json"
THEMES = ("use saturation and high degree to choose the vertex",
          "anticipate the loss of a neighbor's final option",
          "escape plateaus with an anti-cycle rule",
          "spread repairs around frequently conflicting edges",
          "prioritize the most constrained vertex, try to preserve color choices",
          "choose light diversification only when stuck")


class Builder(p.Author):
    batch = 16


def bank():
    data = json.loads(FILE.read_bytes())
    return [[p.unpack(raw, True) for raw in trace["raw"]] for trace in data["draws"]]


def main():
    if FILE.exists():
        raise FileExistsError(FILE)
    clock = perf_counter()
    origin = start([])
    writer = Builder()
    draws = []
    for slot, theme in enumerate(THEMES*2):
        prompt = p.QUESTION+"\nSpecific goal for this batch. "+theme+"."
        rules, trace = writer.write(KEY, slot, prompt)
        print(slot, len(set(rules)), trace["unpadded"], round(trace["seconds"], 3), flush=True)
        draws.append(trace)
    files = ["race_pool.py", "domain.py", "proposer.py", "editor.py", "patches.py", "offspring.py"]
    value = dict(key=KEY, model=origin["weights"], setup=writer.setup, window=writer.window,
                 sources={k: origin["sources"][k] for k in files}, temperature=origin["temperature"],
                 seconds=perf_counter()-clock, draws=draws)
    payload = json.dumps(value, sort_keys=True, allow_nan=False)
    with FILE.open("x") as out:
        print(payload, file=out)


if __name__ == "__main__":
    main()
