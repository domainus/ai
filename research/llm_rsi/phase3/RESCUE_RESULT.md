# 44B · A productive collector can teach a poor replacement

[Public design](RESCUE.md) · [results and programs](rescue-9215.json).
The six-round teacher found three extra moves over the passive fit
on 2,001 eligible problems. Its pupil found five extra on 3,023.
**The teaching screen failed**. No deployment or sealed run.

| Collector | 9214 gain | Search nodes | Pupil 9215 gain | Search nodes |
|---|---:|---:|---:|---:|
| g0 | 2,273 | 408,722 | 3,753 | 893,967 |
| g1 | 2,349 | 386,514 | 3,778 | 825,019 |
| g2 | 2,337 | 391,858 | 3,811 | 815,059 |
| g3 | 2,380 | 373,944 | 3,846 | 804,292 |
| g4 | 2,415 | 374,282 | 3,803 | 823,578 |
| g5 | 2,391 | 384,641 | 3,794 | 821,770 |
| g6 | 2,415 | 373,424 | 3,806 | 821,549 |
| random | 2,023 | 415,908 | 3,732 | 800,356 |
| options | 2,255 | 370,895 | 3,666 | 894,691 |
| passive | 2,412 | 343,352 | 3,801 | 814,157 |
| frozen | 2,375 | 362,553 | 3,786 | 800,240 |
| fixed | 2,351 | 365,150 | 3,772 | 849,904 |
| echo | 2,380 | 368,626 | 3,803 | 832,355 |
| optimal | 3,402 | 210,399 | 2,963 | 846,715 |

Each gain counts additional distinct proven first moves on that task
set. Compare within columns because the problems change. The
teacher on 9214 got 7,257 offered moves spread across 2,001 eligible
roots. It selected one per root. There were 4,333 viable moves beyond
the supplied proofs, of which even the best single question per
problem could recover 3,402. On 9215 the corresponding upper bound
was 5,415. Search costs here charge selected questions only, including
retries. Hindsight (`optimal`) **sees the table**. Its displayed work
does not pay to find the best question. That row is infeasible as
a matched control.

Live and Passive used exactly the same number of questions at each
source step. Live spent 510,058 nodes and Passive 560,109. Live
set the required direct records at G1, G3 and G4 and beat Echo.
It missed the .02 margin over Passive. At reset the records at G2
and G3, the .00165 margin over Passive and the .00099 margin over
Echo all missed. G4 and G6 have identical aggregate counts on
9214, yet their pupils differ. Sample accumulation alone was enough
to match most of the gain. One source draw cannot resolve the
remaining small difference.

## Why matching the winners' counts is risky

The best immediate collector led to the **worst replacement**.
A pupil trained to regress the winning count sees outcomes conditional
on selection. It does not get the verdicts on the losing choices.
This effect can reverse the ranking in the population.

Suppose a safe question always returns a positive integer a. A risky
one returns b>a with probability p in (0,a/b) and zero otherwise.
A uniform teacher gives the student conditional means a and pb. A
hindsight teacher gives a and b. Least squares on one binary cue and
an intercept therefore switches to the worse question. Positive
ridge on the slope shrinks it without changing the sign. If an
independent fraction f of teachers use hindsight and the rest choose
uniformly, the apparent risky mean is

    pb(1+f) / (1-f+2pf).

The switch is at f=(a-pb)/(a+pb-2pa), strictly between zero and one.
The hindsight teacher gains p(b-a) over always choosing safe. Its
replacement loses a-pb. With a fixed, b large and p tiny, the
teaching loss can approach the entire safe return. This example
assumes arbitrary one-question rewards. It gives a possible reason
for the observed inversion, without identifying its size on XOR.
The actual proof outcomes share a problem, and their counts have
structural constraints. Live does not see the outcomes before choosing.
