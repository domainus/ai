# 25C · Can a better calibration procedure train its own replacement?

**One public development pass.** Keep the [25A labs and clients](NETWORK.md).
A solver is the set of words it learns. Throw it away between labs.
Only a procedure for spending the next ten measurements survives.
Ask whether that procedure helps construct the next one by teaching
which initial action paid off **after its own subsequent decisions**.
Ordinary improvement over the initial solver is insufficient.

## Training signal

Draw 4,096 new planted probes per density for key 8131. Count valid
returns. Strong also knows how many were the preferred assignment.
Blind uses [25B](CALIBRATION_RESULT.md), with radius two through .56
and 4,096 extra null probes per higher density. Divide estimated
correct returns by valid returns, clipping to [0,1]. Give each arm
the same bank within a mode. The simulator knows all labels. In
Blind the fitter receives only validity rates s and these estimated
precisions r. It cannot use true agreement or a client task.

A simulated success multiplies the origin's confidence by r. Reward
the sum of final confidences over the six roles. With the **true**
rates the conditional expectation of the number of roles acquired
over error-free paths equals this sum by [25B](CALIBRATION.md).
This ignores cancellations and partial credit. Estimated rates
introduce model error. Even Strong has sampling error and proxy error.

Each revision draws 3,072 public networks and independent erasure
flags at these rates. In each network apply Easy, Greedy, Path or
Share, uniformly, for a uniform prefix length 0–9. Choose up to six
available links in input order starting at a fresh 15-bit number
modulo menu size. The same prefixes, direct actions and erasures
go to every teacher. For action i integrate both outcomes. Score
success with weight s_i and failure with 1−s_i. In each case the
teacher spends all remaining slots, observing the erasures as they
arrive. It replans from the altered state at every step. This is
a one-step intervention with one paired suffix simulation per
outcome. No future flags enter the controller.

## Rewriting the procedure

The [controller](acquire.cpp) scores links using 16 public cues.
They include the best and total discounted contributions from 25A,
how much each exceeds its best alternative, and how much will be
lost if another route to the same node is blocked. The path
recursion runs backward from each target. Floating-point tie
resolutions can differ from the earlier forward Python version.
Use the same implementation in every arm.

The [teacher](acquire_teach.py) requests six programs per revision
from frozen Qwen3-4B. Each program adds six pair products of cues
to a linear score. Use 512 padded input positions, twelve generated
letters, delimiter and space per draw. Repeated terms are legal.
Include a seventh hand design multiplying six cues by time left.
An early scratch comparison with approximate rates and different
keys showed time interactions helped the Easy teacher. Share was
already hard to beat. No response data from keys 8131–32 informed
these choices.

Fit each score from scratch by least squares after subtracting
within-slate means of features and outcomes. Use summed squared
error plus four times squared coefficient norm. All contestants
get the same six model proposals in the same order. Keep the best
of seven by reward on 3,072 fresh jury networks each revision.
The old policy vetoes a tie or loss. A new slate never includes
past products by default. The *only* connection from an adopted
score to new regression labels is its role as a future teacher.

Start with Easy. Six revisions per mode. Self teaches with its
current policy. Static always teaches with Easy. First freezes
its teacher after the first decision. Expert always teaches with
Share. All retain the best student by the same jury procedure.
All receive the same number of model tokens, regression slots,
attempted prefix and suffix slots, and complete jury episodes.
Give dead ends zero-cost absorbing transitions. Shared calls
are charged in full. This matches logical opportunities, not
wall time or machine instructions.

## Transfer and falsification

[Reset](acquire_reset.py) to 256 new public labs, key 8132, after
writing the entire history. Use real capped probe responses and
new client boards. Search and verification are unchanged. Also
run Easy, Greedy, Path, Share with the common rate estimates and
Direct with all calibration branches spent on client search.
The latter controls cost less in discovery. Compare paired starts
at pass@1,4,16, D* at @1, false declarations and training-word
precision. Score all live revisions. Hold each live incumbent
fixed and replace only its teaching decisions by each other arm's
teacher. Also test the hand terms alone with the same veto. These
forks cannot enter selection.

In **each** of Strong and Blind require at least three increases
at @1 and three at @4, final @1 and @4 at least .02 above every
control, no @16 regression against any control, higher D*, zero
invalid certificates and adoption of a model proposal. Against
each of the Static and First teacher substitutions require positive
mean @1 effect and at least three positive effects in revisions
2–6. Report Expert as a further stress test. A single successful
public pass can only authorize replication. The independent checker
aborts on any false declaration. No sealed data or private key.
