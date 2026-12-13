"""Independent Walsh-character audit of which update directions still survive."""

import json

import numpy as np

from . import symmetry_fit as fit, symmetry_reset as reset


def response(program):
    """One hard disagreement discards a character. Each soft one halves it."""
    power = np.ones(1024)
    for mask,sign,hard in program:
        wrong = [(-1)**((j&mask).bit_count())!=sign for j in range(1024)]
        power[wrong] *= 0 if hard else .5
    return power


def inspect(data):
    target = response(data["hidden"])>0
    references = target.nonzero()[0]
    print("True coordinates", references.tolist())
    for name, controls in data["controls"].items():
        print(name, "correct direct programs",
              sum(np.array_equal(target,response(p)) for p in controls.values()), "/", len(controls))
        for g,row in enumerate(data["history"],1):
            cell = row["modes"][name]["live"]
            m = response(cell["program"])
            expected_sign = {}
            for label,mask in zip(fit.LETTER,cell["choices"],strict=True):
                b = {(-1)**((mask&int(j)).bit_count()) for j in references}
                if len(b)==1:
                    expected_sign[label] = "P" if b.pop()==1 else "N"
            viable = [word for word in cell["words"] if expected_sign.get(word[0])==word[1]]
            selected = cell["selected"]
            word = cell["words"][selected-1] if selected else "-"
            print(g,len(expected_sign),len(viable),word, int((m[target]>0).sum()),
                  float(m[target]@m[target]),float(m@m))


def recount(data, result):
    for name, program in result["programs"].items():
        if name!=reset.tag(program):
            raise ValueError("program identification")
    for mode in data["controls"]:
        if reset.gate(mode,data,result["clients"])!=result["screens"][mode]:
            raise ValueError("gate discrepancy")
    for cell in result["clients"].values():
        hits = np.array(cell["valid"])
        if (hits.shape!=(7,48) or hits.sum()!=cell["hits"] or
                not np.allclose(hits.mean(1)/16,cell["rung"][0],rtol=0,atol=1e-14) or
                not np.allclose((hits>0).mean(1),cell["rung"][2],rtol=0,atol=1e-14)):
            raise ValueError("recount")
        n = 16-hits
        if not np.allclose(1-(n*(n-1)*(n-2)*(n-3)).mean(1)/(16*15*14*13),
                           cell["rung"][1],rtol=0,atol=1e-14):
            raise ValueError("pass@4")


if __name__=="__main__":
    raw = json.loads(fit.OUT.read_bytes())
    inspect(raw)
    recount(raw,json.loads(reset.OUT.read_bytes()))
