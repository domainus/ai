"""Post-run diagnosis. Rank of the word differences in approved questions."""

import json

import numpy as np

from . import glossary_trial as trial
from .scope_validate import unpack

t = trial.t


def dimension(d):
    singular = np.linalg.svd(d,compute_uv=False)
    if np.any((1.e-9 <= singular) & (singular <= 1.e-4)):
        raise ArithmeticError("ambiguous numerical rank")
    return int((singular>1.e-4).sum())


def rates():
    from .sieve_law import exponent
    rho,l,f,c = .96,.075,.04,22.
    out = []
    for a in (.1,1.):
        rate = l*a + (1-l)*f
        p = l*a/rate
        val = exponent(rho,p,c*rate)
        formula = np.pi*rho*p*(1-p)**2/((c*(1-l)*f)**2*(p+(1-p)*np.sqrt(1-rho))**3)
        np.testing.assert_allclose(val,formula)
        np.testing.assert_allclose(exponent(rho,p,.1*c*rate),100*val)
        out.append((p,val))
    print("vary sensitivity",out)
    assert out[0][0]<out[1][0] and out[0][1]>out[1][1]


def study():
    bow,_,idf = t.ph.load()
    ids,y = t.s.exercise(range(4),t.SOURCE)
    z = bow[ids]*(idf>np.log(25))
    groups = z[np.argsort(y)].reshape(-1,t.ph.enc.ALIASES,z.shape[1])
    allrows = (groups-groups[:,:1]).reshape(-1,z.shape[1])
    print("privileged source dimension",dimension(allrows))
    for mode in t.s.EPS:
        data = json.loads(trial.path(mode).read_bytes())
        for name,book in sorted(data["first"].items()):
            out = []
            for g in range(1,t.STEPS+1):
                a = np.flatnonzero(unpack(book,"answers")[:t.BLOCK*g])
                b = np.asarray(book["questions"])[a]
                out.append((len(a),dimension(z[a]-z[b])))
            print(mode,name,out)


if __name__=="__main__":
    rates()
    study()
