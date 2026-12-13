"""Bound the claimed crossings for ideal p using independent interval arithmetic."""
from mpmath import iv

from . import nomination as law


def check():
    old = iv.dps
    try:
        iv.dps = 36
        p = iv.mpf(203)/200*iv.mpf(16)**(-iv.mpf(2)/15)
        def bracket(left,delta):
            a,b = iv.mpf(left)/10**8,iv.mpf(left+1)/10**8
            if not (delta(a)<0 and delta(b)>0):
                raise ArithmeticError(left)
        degree = law.census(p=p)
        row = law.panel(p=p)
        bracket(24704775,lambda h:law.rate(row,h)-degree)
        bracket(21996059,lambda h:law.rate([g**4 for g in row],h)-degree**4)
        for charge,left in zip((0,20,59,100,200,400),
                               (6293615,23370969,34081260,40287745,49147870,58410226),
                               strict=True):
            def gain(h):
                def info(r):
                    return law.information(16,h,p,r,iv.log,sum)
                return (16+charge)*info(1)-(1+charge)*info(16)
            bracket(left,gain)
        return str(degree)
    finally:
        iv.dps = old


if __name__=="__main__":
    print(check())
