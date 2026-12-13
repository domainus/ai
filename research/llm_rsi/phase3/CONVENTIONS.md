# 23A · Does learning the reporting convention help on fresh assignments?

Public design calculation, key 7901. No model, training history or sealed data.
Use the [same assignments](gradient_trial.py) and put an independent random
orientation \(s_i\) on each of 48 sources at each school. This represents an
unfamiliar convention for which alternative a positive comparison favors.
No reliable source identity across schools. Within a school it persists
between practice and fresh lessons.

Five practice probes with known target +1 travel through L successive
binary recodings apiece. Each probe has independent sign noise of mean .9.
Estimate the convention by majority of the decoded probes. Each of these
48 sources then judges a single new comparison in the original local
convention. Observe \(x_i y_i\), for independent standard Gaussian \(x_i\)
and \(y_i=s_i e_i\,\mathrm{sign}(x_i^\top u)\). Noise e has mean .9.
The unknown unit direction u is fresh and independent of practice. Average
the 48 messages after multiplying each by its estimated convention, then
normalize. The same fixed search uses this one direction on six fresh
assignments. A successful transfer must teach the school to calibrate
sources, it cannot reuse an earlier solver.

## Prediction before any assignments

Simulate a decoder with independent correctness probability a at each
recoding. Later a learned program will have repeated errors and can
violate this assumption. The signed mean of a product is the product
of independent signed means. The probability of an accurate probe
is \(p=(1+.9(2a-1)^L)/2\). The probability r of getting a convention
right is the sum of the probabilities of 3, 4 and 5 successes in
five independent Bernoulli(p) trials.

Resolving x along u, the absolute projection has mean
\(2\int_0^\infty z\exp(-z^2/2)\,dz/\sqrt{2\pi}=\sqrt{2/\pi}\).
The corrected observation has mean \(\mu u\) with
\(\mu=.9(2r-1)\sqrt{2/\pi}\). Its outer product is unchanged by
the signs. Independence gives variance \((1-\mu^2)/48\) along u
and expected squared perpendicular length 11/48 for the raw average.
With a convention learner independent of this school, each corrected
sign is fair by the independent s, so the observations revert jointly
to standard normals. This last statement is for sign predictions from
practice alone. A solver that also reads the assignment matrix can
still do well.

Use a=50,80,90,95,98,100% with paired uniforms and L=4,6,8 with
48 new schools per L. Add the actual signs, the whole decoded set
from the preceding school (cyclic within L, a=100%), no adjustment
to the local search field and that local search at double the step
cap. Search 16 starts, multipliers 16,20,24,27,30,32. Check all
successes. Proceed with a learning experiment if 98% beats swapped
and double local by at least five percentage points each at @1 and
@4 with a higher @1 D*. This is a headroom test. Even a pass tells
us nothing about whether a learner can attain the decoder accuracy.
