# 44B · Does a good proof collector train a better collector?

**Fast public screen.** Keep [44A](DELETION_RESULT.md)'s lesson
format. Ask one question at each problem with an unexposed drop.
The challenge names one such drop. If possible, a fixed solver
returns a shortest proof starting that way. Count all previously
unexposed actions certified by its single deletions. Grade that count
per eligible task twice. First measure the new collector directly.
Then use only the chosen features and observed counts to fit a
fresh collector. Erase the source policy, questions and replies
before the second grading. Can its replacement collect better proofs?

## Procedure

* On a public root supply one construction and its exposures. The
  same precomputed table supplies the answer to a given question in
  every arm. Unasked answers are for the hindsight comparator and
  checks only. [42C](FENCE.md) searches the child with Demo ordering
  and a fixed tape. Abort on unresolved searches. Check all positive
  witnesses independently. Count search visits, including retries,
  for requested actions. Match questions and tasks. Proof work varies.
* Input = the [44A cues](DELETION.md) for the challenge and the
  same transform on raw cues minus their per-problem mean among
  unexposed actions. The teacher program is a linear score. Fit
  by squared error on all chosen rows, center inputs and counts,
  divide inputs by SD + .02 and use ridge 80. Each score ranks
  questions at a new task. G0 ranks by Demo. Each generation uses
  the current program to choose the next practice questions with 20%
  uniform exploration and then replaces it with a cold refit.
* Six rounds of 384 fresh tasks on 9213, cycling twice through
  (8,26), (9,30), (10,32). Passive collects uniformly. Fixed
  collects with G0, Frozen with G1 after the common first round,
  Echo with the previous Live program (G0 on rounds 1 and 2).
  Each refits six times with the full history. Only Live lets
  its own new programs change later questions. Also include bare
  G0, uniform, and the fixed maximum next-drop count.
* On 9214 give each collector exactly the same 2,048 fresh (9,29)
  problems with no exploration except uniform's. Fit a new collector
  on its selected replies only. Score that replacement on 3,072 new
  (10,32) problems on 9215. Also run the infeasible best selection on
  9214 and evaluate its pupil on 9215. A hindsight parent maximizes
  immediate yield. Its pupil need not be optimal.
* Precondition for a larger test of this scheme. Require three new
  records of at least .01 extra actions per task over the previous best
  (one after G3), G6 at least .02 above each regular control and .01
  above Echo, both directly and after replacement. Skip deployment
  training on failure. Expect direct gains over G0 and small or
  negative gains after reset. A bare solver win cannot rescue a failed
  teaching test. No sealed data, no inference about another training
  seed. Development used a separate named public draw.

[Question table](rescue.py) · [learner and decisions](rescue_trial.py)
