"""Check a published nahiyan/sha256-data SAT witness and both compression traces.

Run python -m research.sha256_cryptanalysis.verify_published CNF LOG
with files from the same step count. Both files are read as data.
"""

import argparse
from pathlib import Path

from .sha256_ref import STD_IV, compress_trace


def read_model(path):
    model = set()
    sat = False
    with path.open() as stream:
        for line in stream:
            if line.strip() == "s SATISFIABLE":
                sat = True
            if line.startswith("v "):
                model.update(int(x) for x in line.split()[1:] if x != "0")
    if not sat:
        raise ValueError("Missing SATISFIABLE status")
    return model


def check_witness(cnf, log):
    model = read_model(log)
    names = {}
    count = 0
    with cnf.open() as stream:
        header = stream.readline().split()
        if header[:2] != ["p", "cnf"] or len(header) != 4:
            raise ValueError("Expected a DIMACS CNF header")
        nvars, nclauses = map(int, header[2:])
        if len(model) != nvars or {abs(lit) for lit in model} != set(range(1, nvars + 1)):
            raise ValueError("Expected exactly one polarity per variable")
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "c":
                if len(fields) == 3 and fields[2].isdigit():
                    names[fields[1]] = int(fields[2])
                continue
            # This artifact writes one complete clause per line.
            clause = list(map(int, fields))
            count += 1
            if clause[-1] != 0 or any(not 1 <= abs(lit) <= nvars for lit in clause[:-1]):
                raise ValueError(f"Malformed clause {count}")
            if model.isdisjoint(clause[:-1]):
                raise ValueError(f"Unsatisfied clause {count}")
    if count != nclauses:
        raise ValueError(f"Expected {nclauses} clauses, found {count}")

    def word(start):
        if not 1 <= start <= nvars - 31:
            raise ValueError(f"Word outside model at {start}")
        return sum(1 << i for i in range(32) if start + i in model)

    steps = names["order"]
    inputs = []
    outputs = []
    for side in ("f", "g"):
        cv = names[f"cv_{side}"]
        iv = tuple(word(cv + i * 32) for i in range(8))
        message = tuple(word(names[f"W_{i}_{side}"]) for i in range(16))
        inputs.append((iv, message))
        trace = compress_trace(message, steps, iv)
        outputs.append(trace.digest)
        for name, history in (("A", trace.a_hist), ("E", trace.e_hist), ("W", trace.w)):
            for i, expected in enumerate(history):
                key = f"{name}_{i}_{side}"
                if word(names[key]) != expected:
                    raise ValueError(f"Reference and assignment differ at {key}")
    (iv, m), (iv_prime, m_prime) = inputs
    if iv != iv_prime or iv == STD_IV or m == m_prime or outputs[0] != outputs[1]:
        raise ValueError("Expected distinct messages and a semi-free-start collision")
    digest = "".join(f"{x:08x}" for x in outputs[0])
    return f"{steps} steps, {nvars} variables, {count} clauses satisfied, output {digest}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cnf", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(check_witness(args.cnf, args.log))
