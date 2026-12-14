# 38A · Does a learned update rule improve its own next update?

One public run. Qwen3-4B-Instruct-2507, fixed [37A](SCOPE.md)
layer 12, the [37B](lesson_rule.py) 128 source directions and no
additional model calls. The proposed change is in how the system
learns. No new language model training or sealed evaluation.

## Make an old answer useless

A company imports n tables and n key scopes. The old manual shows
which table goes with which scope. Both sets use **new descriptions**
in the new release. We have to reinstall all n constraints, one
scope per table. A wrong link has the same two-insert SQLite
counterexample as in 37A.

For each vendor choose 2n distinct roles without replacement and a
uniform map between the two sets. Publish paired old descriptions A,B.
Draw a distinct alias for each role, independently permute each new
list X,Z and conceal the links. The new word is the permutation mapping
X rows to Z rows. Even knowing every new role, without the old links
the target is uniform on n! possibilities. Any r guesses independent of
the old map succeed with probability at most min(1,r/n!) by counting.
This bound needs a fresh random map and no target replies. It says
nothing about a program given the old manual.

Assign a temporary class to each old pair. Start **two zero linear
heads** per vendor. With one example per class, the derivative of
summed log softmax for head A at zero is A' C, C=I−11'/n.
For any gradient H the learned rule U_P(H)=P H changes the weights.
Do this once. The student now has the two heads P A' C and P B' C.
Discard P and score new descriptions. The two maximum-weight matchings
to the temporary classes give a permutation by composition. A fixed
bilinear retrieval engine computing X P A' and Z P B' also implements
this student since column-centering across classes just offsets rows.
A success here cannot identify recursive learning by itself.

## Put the same rule in the feedback path

P is symmetric positive definite with Frobenius norm √d, d=128.
Represent it as √d exp(L)/‖exp(L)‖ for symmetric traceless L, initially
zero. P starts at I. For each eight-pair practice vendor, a table has
three two-insert SQL replies encoding its new scope index. The
Strong reply is exact. In Blind each bit is independently flipped
with probability .04. No reply labels a temporary class.

For scores U,V on X,Z, take row softmaxes S,T at inverse temperature
12. Set B=ST'. For binary reply likelihood E at each candidate scope,
optimize the surrogate

    sum_i log[(sum_j B_ij E_ij) / (sum_j B_ij)].

This is a row model. It ignores assignment dependence. Differentiating
with respect to B gives E/(B·E) − 1/(B·1) rowwise. Multiply by T on
the right for S, and by S after transposing for T. The softmax
pullback of f is 12 s (f−s·f) entrywise. This gives the raw
P gradient G in [carry_rule.py](carry_rule.py), tested against a
separate PyTorch graph in both channels. Define sym by averaging with
the transpose and unit by Frobenius normalization. Accumulate
M ← .75 M + unit(sym G), starting at zero. Let H be unit M after
removing the trace. This is a chosen ascent field. It need not be
the gradient with respect to L.

Live applies **the student's U_P to the direction for updating P
itself**, symmetrizes, and expresses the result in log coordinates.
For L eigenvalues l_i, write x=(l_i−l_j)/2. Its update is

    T_L(H)_ij = [x / tanh x] H_ij       (factor 1 at equality)
    L ← L + 2.5 unit(T_L(H)).

All subscripts here use the L eigenbasis. To derive this, differentiate
each power in exp(L). The ij multiplier on dL is the divided difference
(exp(l_i)−exp(l_j))/(l_i−l_j), by the geometric sum, and exp(l_i)
at equality. The multiplier for sym(exp(L) H) is instead
(exp(l_i)+exp(l_j))/2. Their ratio gives T. Normalizing exp(L) drops the
radial component in both calculations. T preserves the trace. This
matches the tangent direction. The finite update uses a fresh matrix
exponential after the step.

**Identifiability limit.** A fixed log accumulator with direction H
has exactly the same step when H commutes with L. Equivalence extends
by induction from L=0 when all incoming gradients share a basis.
Commutation is sufficient. It is unnecessary if H lives entirely
on one nonzero gap. In general put R=x/tanh(x) for x half the spectral
width. All multipliers lie in [1,R] because sinh(2x)≥2x for x≥0.
For a unit H, assign probability H_ij² to multiplier m_ij. If
u=E m, then E m²≤(R+1)u−R by the chord through 1,R. Thus

    cos(H,T_L H) ≥ u / √((R+1)u−R) ≥ 2√R/(1+R).

Squaring and clearing denominators leaves ((R+1)u−2R)²≥0.
At positive width equality occurs with squared mass R/(1+R)
on a traceless diagonal direction and the rest on a symmetric pair
between the extreme eigenvalues. This bounds distance by
√(2/(1+R))(√R−1). It bounds a single log step conditional on the
same state and momentum. It supplies no guarantee about accuracy.

## Interventions, controls and forecasts

* Source key 9130, folds 0–3. Six panels of 32 independent vendors,
  replayed once in the same order. 4,608 distinct reply bits. Twelve
  gradient evaluations, two per generation. Replay buys no replies.
* Log uses the identical normalized H step with the fixed G0 rule.
  Long uses step four with that rule. Plain removes its momentum.
  Flat uses projected Euclidean momentum on P, step 1.6 followed
  by renormalization. Static uses a fixed T from the trace-free
  covariance of all centered support vectors scaled to norm 12.
  Early freezes Live's T at G2. Inverse and Stress change the
  multiplier power to −1 and 2, respectively, as diagnostics.
* At G3, G5 and G6, replace only T on the second step with T at G0,
  G1 or exactly two steps ago. The incoming L, G, M, data and step
  length stay identical. Positive differences favor self-application.
* **Second reset** on key 9131. Four fresh learners, folds 5–6,
  each with two new 32-vendor panels. Each starts at L=M=0.
  Transplant only the frozen T from each source snapshot or log-space
  control for both updates. The recipient must use its own new P
  to train the two temporary heads at deployment. Flat has no L.
  Applying T_0 amounts to ordinary log training. This intervention
  removes even direct use of the source bilinear metric in the heads.
  The four resets are blocks of one pilot, not four fit seeds.
* Key 9132, public fold 7. Freeze all arms before measuring 192
  fresh vendors at each n=4,6,8,12,16,20,24. Give successive groups
  of 48 to successive recipients. Normalize each score array to the
  centered Frobenius norm of that vendor's G0 array before adding
  independent .01-scale Gumbels. Paired 16 attempts, greedy also
  recorded. D* is the largest rung with pass@1 ≥ .5. Estimate
  pass@r by 1−choose(16−hits,r)/choose(16,r) within vendor.
  Internal approval requires agreement of both sampled maps with
  every noiseless row maximum. Record approval minus exact success
  and the frequency of approving a wrong word. This checker sees
  no SQL feedback during deployment.
* Data and update budgets match across trained arms. Live and
  Static have the same dense shapes, eigensolves and basis rotations
  per step. Static also fits one covariance. Log skips a rotation
  and eigensolve. Untrained G0 additionally gets an oracle envelope
  with 64 paired proposals, evaluated at 4,16,64 against 1,4,16.
  It has no practice or changing state. Matching proposal and learning
  budgets here does not equate wall time or total machine FLOPs.
  Retain the full method and proxy controls even if they win.

Development on public key 9111 and fold 4 explored left and bilateral
updates, angular steps, momentum, exponential accumulators, one-step
lookahead and independent renaming lists. Separate assignment beat
direct crosswalk scoring. The log accumulator was particularly strong.
We chose the left rule and a smaller log step to avoid late overshoot.
The two role lists now cannot overlap. The new test also extends
beyond 16 tables and uses a different reset. Retire draft keys
9127–29 used for a smoke test with random 12-D features and eight
vendors on the two smallest rungs. No Qwen pilot used those keys.

**Forecast before execution.** In each channel the final incoming
log width will be 6–9.5 and unit direction distance .18–.40. Despite
that visible turn, expect the absolute G6 versus Log pass@1 difference
below .035. Direct G6 will exceed G0 by over .30. The second reset
will gain less than .05 signed over its G0. The latter two forecasts
distinguish a learned metric from a transferable update procedure.

**Screen.** Require all six increases in pass@1 and pass@4, final
margins ≥ .02/.01/0 at 1/4/16 against every applicable control through
Early, a strict D* win, and absolute pooled gap ≤ .15 at every
generation, for both direct and second reset. Require all three
direct replacements to cost at least .005 against the best swap at
each visit and beat the extra G0 envelope. Both channels must pass
before another public seed can justify escalation. Predictions are
diagnostics. No private exam.

Run `carry_trial` then `carry_check` in `research.llm_rsi.phase3` with
the 37B environment. Use one BLAS thread. Preserve the two receipts
outside the working copy for a clean reproduction.

## What the 37D review changes

Gemini 4 Neon High reviewed e878f9f3. Its checks support the discrete
grouping and private homogeneous bounds. The difficulty discount used
in Live was a proxy probability. A true weighted utility would multiply
the sum of instructional values by the joint probability, and charge
wrong guesses separately. For p=.92 and pupil confidence .95 the proxy
can switch an anonymous group of four to singletons. The reviewer’s
claim that Robust always chose singles does not hold for the recorded
pilot. It used 109 / 66 pairs. The accuracy forecasts tested anonymous
groups only. Learned approval likelihoods can be nonconvex. Blind
students treated approved guesses as clean. At G1 the verifier had
only seen the base solver and could not fit its change features. No
six-panel passive verifier was transferred. Keep the failed gate and
the observed G3 intervention. Neither establishes recursive causation.
