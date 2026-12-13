"""Post hoc response recount. The original twelve tests stay unchanged."""
from hashlib import sha256
import json
from math import log, inf, isclose

from .network_forecast import HERE, LOCK


def divergence(x,y):
    def term(a,b):
        return 0 if a==0 else a*log(a/b) if b>0 else inf
    return term(x,y)+term(1-x,1-y)


def band(row):
    n = row["n"]
    scale = 1. if row["method"]=="local" else row["mu"]
    sample = scale*row["estimate"]
    cut = log(4800)/n
    def bound(limit):
        a,b = sample,limit
        for _ in range(64):
            mid = (a+b)/2
            if divergence(sample,mid)<=cut:
                a = mid
            else:
                b = mid
        return b/scale
    lo = max(0.,bound(0.)-row["bias"])
    hi = min(1.,bound(1.))
    feasible = [i for i in range(n+1)
                if divergence(i/n,min(hi,max(lo,i/n)))<=cut]
    return min(feasible),max(feasible)


def check():
    lock = json.loads(LOCK.read_bytes())
    obs = json.loads((HERE/"network-response-8122.json").read_bytes())
    if (sha256(LOCK.read_bytes()).hexdigest()!=obs["forecast"] or
            obs["sources"]!=lock["sources"] or len(obs["rows"])!=12):
        raise ArithmeticError("response binding")
    outputs = []
    for forecast,result in zip(lock["rows"],obs["rows"],strict=True):
        if any(result[k]!=forecast[k] for k in ("n","density","cap")):
            raise ArithmeticError("panel")
        if forecast["method"]=="null" and not isclose(
                forecast["estimate"]*forecast["mu"],forecast["valid"]/forecast["n"]):
            raise ArithmeticError("predicted mean")
        bounds = band(forecast)
        rate = result["correct"]/result["n"]
        original = forecast["band"][0]<=rate<=forecast["band"][1]
        if result["inside"]!=original:
            raise ArithmeticError("original band")
        outputs.append((result["density"],result["cap"],result["correct"],bounds,
                        original,bounds[0]<=result["correct"]<=bounds[1]))
    return outputs


if __name__=="__main__":
    for row in check():
        print(*row)
