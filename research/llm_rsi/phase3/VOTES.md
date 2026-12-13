# When can a noisy reviewer recognize a better reviewer?

[Public 5A](CROSS.md) asks how to fund a single revision. Two
failure modes differ. Reusing the outcomes on which the incumbent
selected its own solver gives the incumbent an automatic advantage.
Demanding the same solver on two fresh panels can reward a stable
mistake. The following laws separate these effects in small models.
They do not assume that our real graphs obey either model.

## A reuse threshold for recognizing a better binary decision

Each task has two choices, one correct. Write S,T as signs, +1 when
incumbent A and challenger B are correct on one panel X. Let

    a = Pr(S=1), b = Pr(T=1), δ = b−a, q = Pr(S≠T).

The pair may be dependent. A new panel Y draws an independent pair
with the **same law relative to truth**. A reviewer awards a unit
for matching its answer. With probability ρ, independently, reuse
X for judging. Otherwise judge with Y. The expected advantage of
B over A on this proxy is exactly

    (1−ρ)(2a−1)δ − ρq.                                           (1)

Indeed the fresh difference is S_Y(T_X−S_X)/2 and the reused one
is −1 on disagreement and zero otherwise. For a > 1/2 and δ > 0
strict improvement therefore requires and suffices that

    ρ < (2a−1)δ / [q+(2a−1)δ] ≤ (2a−1)/(2a).

The inequality follows from q ≥ δ. It is tight for nested errors
where B keeps every success of A, in particular for perfect B.
An incumbent with accuracy at most 1/[2(1−ρ)] cannot recognize
any strict improvement by positive **mean** advantage when
0 ≤ ρ < 1. This includes below-chance incumbents directly by (1).
At ρ=1 all strict promotions fail. For example a=3/4, b=7/8,
independent decisions within X give q=5/16. The exact cutoff is
1/6 even though a perfect successor could be recognized up to 1/3.

More generally, under independent decisions within X,

    q = 2a(1−a) − (2a−1)δ.

If each update can remove at most a fraction γ in (0,1] of remaining
errors, the best permissible candidate at b=a+γ(1−a), **if offered**,
has positive expected margin exactly when ρ < γ(2a−1)/(2a), for
1/2 < a < 1. At any positive ρ, each accepted successor under the
strict population test must cut remaining errors by a factor strictly
below 1−2ρ, since δ > 2ρa(1−a)/(2a−1) ≥ 2ρ(1−a). Thus a sequence
of increasingly small *relative* gains cannot keep passing the same
test at fixed positive reuse. These are stagewise bounds, requiring
the hypotheses anew at every stage conditional on past history.
A noisy finite comparison can pass in either direction.

**Removing reuse bias.** With two panels available, average the two
crossed differences, exchanging X and Y. This preserves the fresh
mean. Each difference has second moment q. Their product is one
on two disagreements and zero otherwise, with mean q². Thus the
variance reduction from averaging is q(1−q)/2. The doubly disagreeing
term has mean −2δ² in the **sum** of the two crossed differences
by independence across panels. In fact such an observation gives
no information about which reviewer is better in the symmetric
binary experiment below.

## Exact test with hidden truth and K choices

Let the true label be uniform among K ≥ 2 candidates. Given truth
the two panels independently draw the same ordered pair (A,B).
The law is invariant to any relabeling of the K−1 wrong answers.
Let the five event probabilities on one panel be

| Probability | Event |
|---|---|
| u | Both correct |
| v | Both choose the same wrong answer |
| w | A alone correct |
| z | B alone correct |
| t | Distinct wrong answers |

They sum to one. At K=2 require t=0. Each event is uniform on its
possible outcomes by symmetry. Here a=u+w, b=u+z, δ=z−w. Test
this specified law against the law interchanging A and B.
The observer sees the two pairs of choices,
with anonymous candidate IDs but no true label or auxiliary score.

A positive vote means B repeats its solver across panels and A
switches. A negative vote means A repeats alone. Separate votes
according to whether the reviewers agreed on one panel (class 1)
or disagreed on both (class 2). Their positive probabilities are

    P₁⁺ = 2 [u z + v(w+t)/(K−1)],
    P₂⁺ = [(K−2) z² + 2wt + t²(K−3)/(K−2)] / (K−1).

Use P₂⁺=0 at K=2. Exchange w,z for P₁⁻ and P₂⁻. For class 1 count
either ordering. A correct consensus requires B alone correct on
the other panel. With a wrong consensus, B must hit that particular
wrong label without agreement. For class 2, if B repeats truth,
the independently wrong A choices must differ. That contributes
z²(K−2)/(K−1). If B repeats a particular wrong label, the two
A choices must differ. Sum over the K−1 such labels to get
[(w+t)²−w²−t²/(K−2)]/(K−1). This yields the formula.

**Sufficiency.** Within a class and sign all possible observations
are equivalent by relabeling and exchanging panels. For instance
a positive class 2 vote has one repeated B label and two distinct A
labels, neither equal to B. On a tied vote, swapping the reviewers
preserves the equality pattern up to relabeling and a possible panel
swap. If both repeat, this follows by swapping their labels. If
neither repeats there can be zero, one or two equalities between
the A and B lists, forming a partial matching of two positions.
Transposition of this matching preserves it up to exchanging both
panels. Hence tied votes have equal likelihood under both hypotheses.
For a class j vote the likelihood ratio is Pⱼ⁺/Pⱼ⁻ or its reciprocal
according to sign. Compare products across independent tasks under
a common hypothesis. Use exact products if a mass vanishes and skip
impossible observations. Choosing the higher likelihood with fair
ties minimizes equal-prior error by minimizing the error contribution
at each observation. The two conditional error rates are equal by
exchange symmetry, so the test also minimizes worst-case error
between these two laws. The same risk holds for every fixed vector
of true labels since the rule ignores the labels' identities.
Averaging over independent uniform labels lower-bounds the worst
fixed-label risk of any rule, establishing minimaxity over those
nuisance labels as well. The two laws must be specified. Inferring
unknown likelihoods on the same sample is a different problem.

**Direction.** Subtraction gives

    P₁⁺−P₁⁻ = 2δ [u−v/(K−1)],
    P₂⁺−P₂⁻ = δ [(K−2)(w+z)−2t] / (K−1).

Thus a consistent answer can count *against* the better reviewer.
At K=3 and (u,v,w,z,t)=(21,1,2,6,20)/50 the accuracies are 46%
and 54%. Class 1 favors B by 82/1250 while class 2 favors A by
32/1250. At K=2 only class 1 remains. For common binary laws,
if a+b>1 and δ>0 the simple net count is the optimal statistic
(up to a positive factor for finite nonzero odds). This proves
why removing doubly disagreeing terms can help in the binary case.

Adding the two differences gives δ[K(a+b)−2]/(K−1). This also
follows by subtracting the two marginal repeat probabilities
p²+(1−p)²/(K−1). A higher repeat rate identifies the better member
when the accuracies sum to more than 2/K. In general a stable
wrong choice breaks the uniform-error model. Heterogeneous
accuracy gaps can also change the direction after pooling.
The actual public task has graded success rates, equivalent programs,
shared problems, candidate ties and no guarantee of a unique
optimal label. The [forecast](PEER_TEST.md) is a stress test of
transfer. Its votes are neither likelihood ratios under an
established graph model nor independent tests of significance.
[Exact enumeration and empirical comparison](agreement.py).
