"""Scalar log-odds dynamics for an arbitrator trained on its own certificates."""

from dataclasses import dataclass
from math import atanh,exp,isfinite,log,sqrt,tanh


def logistic(z):
    e=exp(-abs(z))
    return (1 if z>=0 else e)/(1+e)


@dataclass(frozen=True)
class Mass:
    # Joint masses including the label, not normalized within each true class.
    a: float
    b: float
    c: float
    d: float

    def __post_init__(self):
        if not (0<self.b<=self.a and 0<self.d<=self.c and isfinite(max(self.a,self.c))):
            raise ValueError("require positive monotone exposure")

    def logit(self,q):
        if not 0<=q<=1:
            raise ValueError("action probability")
        return log((1-q)*self.b+q*self.a)-log((1-q)*self.c+q*self.d)

    @property
    def constants(self):
        u=log(self.a/self.b)
        v=log(self.c/self.d)
        return (self.logit(0)+self.logit(1))/2,(v-u)/2,tanh((u+v)/4)

    @property
    def floor(self):
        if self.logit(.5)<=0:
            raise ValueError("balanced experiment must favor new")
        if self.b>=self.c:
            return 0.
        return (self.c-self.b)/((self.a-self.b)+(self.c-self.d))

    def explore(self,floor):
        if not 0<=floor<=.5:
            raise ValueError("floor")
        def mix(a,b):
            return (1-floor)*a+floor*b
        return Mass(mix(self.a,self.b),mix(self.b,self.a),mix(self.c,self.d),mix(self.d,self.c))

    def gain(self,k):
        """Three fixed points if positive. With k*rho > 1, zero is tangency."""
        if not 0<k or not isfinite(k):
            raise ValueError("sharpness")
        beta,m,rho=self.constants
        if k*rho<=1:
            return -abs(beta-m/k)
        t=sqrt((k*rho-1)/(k*rho-rho*rho))
        return 2*(atanh(rho*t)-atanh(t)/k)-abs(beta-m/k)

    def critical(self):
        """First positive fold threshold when the midpoint shift never changes sign."""
        beta,m,rho=self.constants
        if not self.logit(0)<0<self.logit(1) or beta*(beta-m*rho)<0:
            raise ValueError("use gain for the general test")
        lo=1/rho
        if beta==m==0:
            return lo
        if beta==m*rho:
            raise ValueError('singular endpoint')
        hi=lo
        for _ in range(45):
            if self.gain(hi)>0:
                break
            hi*=2
        else:
            raise ArithmeticError("no numerical bracket")
        for _ in range(48):
            x=(lo+hi)/2
            if self.gain(x)>0:
                hi=x
            else:
                lo=x
        return hi

    def trace(self,initial,k,n):
        value=initial
        out=[]
        for _ in range(n):
            value=self.logit(logistic(k*value))
            out.append(value)
        return out

    def boundary(self,k):
        """Middle fixed point, bracketed by the extrema of F(x)-x."""
        beta,m,rho=self.constants
        if self.gain(k)<=0:
            raise ValueError("three fixed points required")
        d=2*atanh(sqrt((k*rho-1)/(k*rho-rho*rho)))
        lo,hi=(m-d)/k,(m+d)/k
        for _ in range(48):
            x=(lo+hi)/2
            if self.logit(logistic(k*x))<x:
                lo=x
            else:
                hi=x
        return lo

    def pulse(self,initial,k):
        """One-visit exploration threshold given a lower-basin start."""
        boundary=self.boundary(k)
        if initial>=boundary or self.logit(.5)<=boundary:
            raise ValueError("need a feasible crossing from below")
        q=logistic(k*initial)
        threshold=logistic(k*boundary)
        return (threshold-q)/(1-2*q)
