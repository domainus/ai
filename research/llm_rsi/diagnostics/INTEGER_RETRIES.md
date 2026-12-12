# Integer retry budgets on a retired ladder

This diagnostic compares two **fixed** probability tables. It is
post hoc. No verifier is called, the stored model does not change,
and independent draws with replacement are assumed within a prompt.
In particular this does not price search or justify extrapolating
the trained model to another task family.

## A complete sign test

Take the exact real complements of the saved binary64 success
probabilities. Sort each list of misses in descending order,
$x$ for the candidate and $y$ for the control. The mean advantage
of the candidate in at least one successful draw in $k$ attempts is

$$D_k=\frac{Y_k-X_k}{n},\qquad X_k=\sum_i x_i^k,\quad Y_k=\sum_i y_i^k.$$

The fixed-point integer [implementation](crossings.py) starts with
a shared dyadic denominator large enough to represent every input
and at least $2^{160}$. After each multiplication or squaring it
rounds the two endpoints outwards. For nonnegative factors this
encloses the exact product by induction. No subtraction is rounded.

On an integer interval $[l,h]$, $Y_h-X_l\le nD_k\le Y_l-X_h$.
For an unresolved interval, apply the same test to

$$n(D_{k+1}-D_k)=\sum_i x_i^k(1-x_i)-\sum_i y_i^k(1-y_i).$$

Each unsigned sum decreases. If the first difference has a fixed
sign, strict endpoint signs that agree certify the entire interval.
Otherwise bisect and check both pieces. An ambiguous singleton or
an inconclusive tail causes failure. Exact ties are outside this
strict sign test.

For the tail starting at $K$, suppose all sorted prefix sums of
$u=x^K$ exceed or equal their counterparts in $v=y^K$, with
strict inequality for the total. For any $t\ge0$,

$$\sum_i(u_i-t)_+=\max_{0\le j\le n}\left(\sum_{i\le j}u_i-jt\right).$$

Thus the positive part sum dominates at every $t$, strictly near
zero by continuity. For $r>1$, integrating the two linear terms
separately on $[0,z]$ gives
$z^r=r(r-1)\int_0^\infty (z-t)_+t^{r-2}\,dt$.
Using $r=k/K$ proves $D_k<0$ for every $k>K$. Swapping the
rows proves the positive version. The code checks the worst
rounded prefix at each index, with the signed total also strict.

## Cycle 14

For quota minus unit the [enclosures](crossings14.json) on all
1,008 seed–prompt pairs use 198 distinct moments below $K=2^{29}$
and 102 pieces including the tail. The [simpler check](resolution14.json)
had eight runs of sorted signs and made no single-crossing claim.

| First budget | Last budget | Higher mean |
|---:|---:|---|
| 1 | 46 | Quota |
| 47 | 44,161,796 | Unit |
| 44,161,797 | 115,103,827 | Quota |
| 115,103,828 | Unbounded | Unit |

The advantage changes from +.00046449 at 46 to −.00048392 at
47. Each of the other four boundary values has magnitude below
$2\times10^{-11}$. Only 128 ordinary samples per pair were
collected. The million-scale crossings describe the extreme
low-probability tail of the fitted laws only.

A separate GPT 6.3 Astra checker used directed decimal powers,
300 finite intervals and a different infinite-tail argument.
At one billion attempts the largest quota miss term alone is
about .21917 against .12242 for the entire unit sum. All unit
miss bases are smaller, so each ratio to this one quota term
decreases thereafter.

In the [sensitivity check](sensitivity14.json), simultaneous
independent relative perturbations of at most $2^{-42}$ preserve
all the integer signs. It suffices to test opposite extremes for
the arms because success is increasing in each mass. The script
brackets those extremes by outward adjacent floats and checks the
rounding direction with exact rational arithmetic. This is a
sensitivity radius, not a bound on error in model fitting.

Dropping one seed at a time preserves quota's advantage at 1
in 16 of 16 omissions. It preserves unit's advantage at 64 in
15 of 16. Even the first reversal is sensitive to which seeds
enter the mean. There is no new significance test here.

Run from the project root with the original retired score archives.

```sh
python -m research.llm_rsi.diagnostics.crossings parity quota signed 536870912
python -m research.llm_rsi.diagnostics.sensitivity parity quota signed 536870912
```
