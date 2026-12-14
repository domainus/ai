"""39A. Population selection of the easiest approved lesson in a spiked model."""

from math import atan2, cos, exp, hypot, isfinite, pi, sin, sqrt
from numbers import Integral

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import erf


def _check(rho, precision, m, refresh, angle):
    if (not 0 < rho < 1 or not 0 < precision <= 1 or not 0 <= refresh <= 1
            or not 0 <= angle <= pi/2 or type(m) is bool
            or not isinstance(m, Integral) or not 1 <= m <= 10**8):
        raise ValueError("selection model")


def moments(rho, precision, m, refresh, angle):
    """Rows are false, true. Columns are mass, projected second moment, difference.

    Condition on a particular nominee's class, multiply its winner expectation
    by m. The caller still has to multiply by the class probabilities.
    """
    _check(rho,precision,m,refresh,angle)
    if m == 1 or refresh == 1:
        return np.array([[1.,1.,0.],[1.,1.,0.]])
    sigma = np.sqrt([1., 1.-rho*cos(angle)**2])
    prob = np.array([1.-precision, precision])
    rate = sqrt(2/pi)
    # t is m times the absolute raw projection, in units of inverse density at 0.
    density = rate*(prob @ (1/sigma))

    def integrand(t):
        z = t/(m*density*sigma)
        tail = prob @ erf(z/sqrt(2))
        if tail >= 1:
            return np.zeros((2,3))
        log_survival = np.log1p(-tail)
        pdf = rate*np.exp(-z*z/2)/sigma
        weight = exp((m-1)*log_survival)*pdf/density
        # Positive integration-by-parts form avoids subtracting almost equal moments.
        slope = ((m-1)/m)*(prob @ pdf)*exp((m-2)*log_survival)*pdf*t/density**2
        return np.column_stack([weight,weight*z*z,slope])

    out, err = quad_vec(integrand,0.,np.inf,epsrel=1.e-11,epsabs=1.e-12)
    if (not isfinite(err) or err > 1.e-8 or abs(prob @ out[:,0]-1.)>1.e-9
            or np.max(abs(out[:,0]-out[:,1]-out[:,2]))>1.e-9):
        raise ArithmeticError("selection integral")
    return (1-refresh)*out + refresh*np.array([1.,1.,0.])


def terms(rho, precision, m, refresh, angle):
    data = moments(rho,precision,m,refresh,angle)
    a = precision*rho*data[1,1]
    b = ((1-precision)*data[0,2] +
         precision*(1-rho)/(1-rho*cos(angle)**2)*data[1,2])
    return float(a),float(b)


def step(rho, precision, m, refresh, angle):
    a,b = terms(rho,precision,m,refresh,angle)
    if angle == pi/2:
        if abs(a-b) < 1.e-11:
            raise ArithmeticError("orthogonal tie within quadrature tolerance")
        return pi/2 if a<b else 0.
    return .5*atan2(b*sin(2*angle),a+b*cos(2*angle))


def retain(rho, precision, m, refresh, angle, gap):
    """Return the next angle and cumulative plane gap for an interior start."""
    if angle >= pi/2 or not isfinite(gap) or gap < 0:
        raise ValueError("interior trajectory")
    a,b = terms(rho,precision,m,refresh,angle)
    x,y = a+(gap+b)*cos(2*angle), (gap+b)*sin(2*angle)
    return .5*atan2(y,x), hypot(x,y)


def ratio(rho, precision, angle):
    """Full refresh removes selection bias. No refresh, large m, returns lim m² A/B."""
    _check(rho,precision,1,0.,angle)
    s = 1.-rho*cos(angle)**2
    c = 1.-precision + precision/sqrt(s)
    b = (1.-precision + precision*(1-rho)/s**1.5)/c
    return pi*rho*precision/(s**1.5*c**3*b)


def exponent(rho, precision, width):
    if not isfinite(width) or width <= 0:
        raise ValueError("width constant")
    return ratio(rho,precision,0.)/width**2


def precision_peak(rho):
    _check(rho,1.,1,0.,0.)
    x = sqrt(1-rho)
    return min(1.,x/(2*(1-x))) if x < 1 else 1.


def success(rho, angle):
    _check(rho,1.,1,0.,angle)
    return 2*atan2(1.,sqrt(1-rho*cos(angle)**2))/pi
