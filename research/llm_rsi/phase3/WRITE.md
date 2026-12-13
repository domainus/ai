# 34F · A test writer edits its own instructions

Tier 1, one training seed. The [panel tradeoff](PANEL.md) motivates
transferring the full experiment to the editor, including the code
that picks the next trials. We now submit actual SQL fixture choices.
No omissions, free calibration bits or independently assigned fallback
after training. Both the solver and each program it can revise are
binary strings. Each order, bit and test response of another program
is available only through the same aggregate task interface.

## What changes

[Qwen3-4B](write-menu-9051.json) wrote 64 gated two-term programs
for Live and an independent 64 for new recipients. The latter set
has two repeated draws. Keep all slots. Every optimizer has a
64-bit enable mask on one such collection, starting from independent
fair bits. No pretrained weight change or executable model code.
Each generation revises this mask with the optimizer it encodes.

1. [SQL](write_sql.py). Each installation has private NULL choices
   for each stream, common across 32 practice and 32 disjoint client
   reports drawn as in 34C. Submit all fixture bits. For each practice
   report with d wrong streams, Strong gives 2⁻ᵈ and Blind gives
   1[d=0]. Return their average only. Every client uses exact pass.
   Erase the previous installation, fixtures and feedback between
   solves. At transfer check samples against live SQLite.
2. [Propose experiments](write_rule.py). Start at a random SQL
   word or the incoming optimizer. Four rounds of 12 probes. Each
   bit is one when standard Gaussian noise plus 1.25 times its
   recommendation is positive. Sum all enabled terms at each bit,
   then divide by RMS across bits (zero below threshold). At the end
   take the sign with initial bit breaking exact ties.
   [Language](write_menu.py). Covariance, rank, recent and ridge
   use within-round centering. Ridge penalty t/4 on signed features
   for t observations. Best quarter includes ties. Improvement
   compares the last round's maximum with all earlier maxima,
   unavailable until two rounds finish. Weak means absolute
   standardized cumulative covariance below .5. The first round
   has zero data features.
3. [Revise](write_fit.py). Train six generations on key 9052.
   Test each proposed optimizer on 24 new installations per
   generation, 52 streams, four per size 3–8. The optimizer sees
   practice feedback. Its editor sees just its mean client pass rate.
   Same 48 proposals per editor in count, paired random numbers.
   Promote its recommendation only by strict client gain over
   incumbent on a fresh 24-installation bank. Live can change
   both its next experimental design and its next interpretation.
   Carry only the installed mask. Run Strong then Blind.

Keep full paths replacing the editor throughout with G0, G1, fixed
ridge, fixed covariance, choosing best of 48 random programs, or
fitting ridge once to those random programs. All have 48 + 2
candidate evaluations of 24 installations at each generation,
each with 48 scores and one client check. Equal per-arm logical
budget of 64 model programs, each 384 input and 11 output tokens,
physically generated once per role, no shared prefixes. Realized
wall times can differ. At each of G3–6 also branch from Live's
unchanged incoming mask and substitute G0, G1, only G0 readout
or only G0 probes. Recompute readouts including the previous
recommendations on the fixed probe transcript. Do not continue
the forks.

## Independent test of what was learned

Lock both paths before using 9053. Evaluate on 12 new recipients
with the second code collection independently permuted in each.
Each receives one full edit on 24 new 56-stream installations,
then a matched 24-installation jury. Clear every planner.
For both a direct deployment of each editor as solver and these
edited recipients use the same fresh 64-stream installations,
one per recipient per size 3–10, 16 restarts each. Independent
warm starts, perturbations and no client feedback between attempts.
Compare G0 through G6, all six full rivals at G6, all late forks,
plus standalone covariance and ridge as planner and as editor.
Include doing nothing on recipients. Report 34D's unbiased @1/4/16,
D* and practice minus client gap. At the end measure practice by
the exact fraction firing on the returned answer, even in Strong.

Prediction. Live as an editor at G6 will improve fresh recipients
over G0 and at least two later revisions will benefit from new
probes holding readout fixed. Require joint gains at @1,4 of
at least one point over all terminal controls (including G0,
standalone and G6 interventions), D* strictly above G0 and all
full controls, retain G0 @16 and three new .2-point @1 records,
both jobs in both modes. Require two later edited recipients'
aggregate @1 gains ≥ .2 points over all four same-history
substitutions per mode. Reject any erroneous SQL check or Live
practice gap above .15 in absolute value. A failure closes this
public screen. No sealed test or significance claim.

Known before the fit. On public 9050, a single flip per stream
can read every nonzero field direction from the smooth reward at
a common base in n+1 tests. This exceeds the new budget. Under
pass feedback a field can tie when the rest of each report fails.
On 56 streams adaptive ridge achieved 53.6% / 30.7% Strong / Blind
and covariance 42.5% / 31.3%. The sampled Live mixtures were weaker.
All slots on the second menu got 32.3% / 23.1%, and individual random
masks could be much worse. Only the reset workloads and outcomes
are new. No claim of transfer to a confidential program language.
