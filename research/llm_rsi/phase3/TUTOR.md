# 27G · Can better lessons train a better learning procedure?

Public diagnostic, one lineage per arm. [27F](CONSENSUS_RESULT.md)
measured how many labels a procedure could produce. Here the labels
are the **only** teaching signal for a learner that must fit a new law
after deployment. No sealed draws or Tier 2 promotion. No new model
samples. We use the archived [Qwen-assisted procedures](split-fit-8311.json)
as teachers and isolate what transfers through their labels alone.

## Primary contrasts before generating the study

1. At a common blank initialization, train for six revisions with a
   fixed procedure. Predict increasing final transfer in the order
   G0, G1, G3, G6 from 27D, **and** G6 ahead of First6. Also predict
   joint labels beat separate labels from the same G0 and G6.
2. Starting from scratch, let the learner replace the teacher after
   each revision. Predict at least three strict increases and two
   later revisions beating *both* teacher reversions from the exact
   same student state. Compare the full history to permanently
   freezing the teacher after the first revision and to G0.
3. Use reset pass@1 and pass@4 jointly for each directional test.
   Report all differences. A tie or reversal on either fails.
   Separately report pass@16, largest width with pass@1 at least
   .5 (zero if absent), transfer cosine, teaching accuracy and
   resource use. Directional checks in a pilot, no p-values.

## What can feed back

Fit key 8341. Each revision has four steps on fresh batches of four
independent public worlds, each with 48 new practice boards from
[27D](SPLIT.md) at the original link density. For the entire revision
the teacher procedure is frozen. In each world run it from blank
state on those boards to produce a matrix. For each of 16 fresh
source vectors in that world, generate 48 independent reference
sites and four target sites, 16 options per site. The correct
option maximizes projection of its Gaussian descriptor on the same
latent target direction as on the practice boards. The teacher
chooses one option per reference using its fitted direction.
A service reveals just the corresponding column of compatibility
bits at each target site. Same law as 27F. Pair underlying
descriptors and unforced bits across arms. Score before seeing
target descriptors. No access to the other columns.

Each decoded answer supplies its descriptor minus the site mean.
Sum over four sites to get a row per source. Train to maximize
the inner product of the student matrix with the sum of outer
products of sources and these rows. The update uses the same
gradient clipping and Adam equations as [27D](split_fit.py);
only the linear target changes. Keep every step in this
diagnostic, without reusing public measurements to select or
veto steps. The service may record true accuracy but the learner
cannot read the intended labels, teacher matrix or reference scores.
Run full matrix supervision and correct target labels as separate
privileged references. Call them Matrix and True. Both use the
same drills and optimizer. They need not be optimal on a finite run.

**Signal check.** Conditional on the target direction $y$, practice
history, reference choices and which answers are intended, the
decoder sees only bits independent of descriptor magnitudes and
orthogonal components. Let $\mu$ be the expected maximum of 16
standard normals. Symmetry gives the expected winning descriptor
$\mu y$ and each other descriptor $-\mu y/15$ since the total
has zero conditional mean (the total is permutation invariant).
Thus a decoded descriptor after centering has conditional mean
$\mu(16r-1)y/15$ for conditional site recovery $r$, averaging over
the noisy links. This controls a mean teaching vector. Across
directions it changes the weighting of the gradient, and neither
Adam nor deployment is linear. Whole recovery alone does not
determine downstream learning.

## Interventions

* Matrix and True run first on each batch. G0, G1, G3, G6 and
  First6 refer to the archived Blind procedures as in 27E.
  Use joint scoring, plus separate G0 and G6. Source uses only
  $x$ for all nominations. All joint ties prefer the first word.
* Live uses its own current procedure as teacher. First permanently
  freezes that role after one revision but updates the learner on
  every batch. Independent uses its own procedure with separate
  scoring throughout. Forks re-run one revision of Live substituting
  G0 or the first Live teacher with learner state, optimizer moments
  and all public inputs kept fixed. Forks cannot feed back.
* Reset key 8342. Freeze **all** histories first. Use 64 new
  public worlds with 48 new boards each to train each transferred
  procedure from zero. Score 20-site clients, widths 12, 16, 20,
  24, 32, 48, 64 with 16 starts and 64 attempted assignments as
  in [27D](SPLIT_RESET.md). Compare every Live and fork, First
  at each revision, other endpoints and the unchanged initializer.
  Also time longer initializer search at 256 through 65,536 by
  factors of four. Count successes only after checking all pairs.
  Privileged controls and imported teacher histories do not get
  a compute-matched interpretation. The longer search sweep is a
  falsifier, not an exact matched-time claim. No client score can
  train these procedures.
