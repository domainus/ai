# Public Cycle 1 · can the system learn where to edit?

## Motivation and commitment

The first Cycle 0 solver contained one unusually important instruction.
Deleting its reward for age since the last move dropped 40/96 successes
to 1/96 on fresh public problems. Deleting the degree term gave 46/96.
On a separate size check it solved 17/32 at 96 vertices, 11/32 at 144
and 4/32 at 192. See [the development probes](probes.json). These
exploratory observations motivate testing a new mechanism on new graphs.
No Cycle 0 graph or outcome enters a fitness function here.

Use public seed 5201. Start every arm with the same Cycle 0 first winner.
Add a construction phase with three vertex-order terms and three
color-choice terms. Initially both are neutral. Build one vertex per
step before six sweeps of repair. Among colors with the fewest immediate
clashes, score the cost of removing future choices. This supplies new
places to put useful code while retaining the six earlier repair slots.

**Test the editor itself.** On each visit, remove each of the twelve
instructions in turn from the incumbent and run paired public tests.
Candidate editors are three-term programs written by Qwen. Their inputs
are changes from deletion in hits, residual conflicts, solved regressions,
new solutions, progress on frontier cases, slot family and coefficient
magnitude. Score an editor on the number of pairwise deletion preferences
on the independent public jury it predicts from the scout suite. Replace
the current editor only on strict improvement, first best wins. It
changes which edits get tried **on the next visit**. Higher predicted
deletion utility makes a slot more likely to be rewritten. A useful
editor should learn to protect valuable clauses without freezing the
rest. Removal effects need not predict replacement effects.

## Single-pass comparison

For six visits, draw six complete programs plus six editors per arm per
visit. The same MLX model, fixed padding and grammar, paired innovations,
cache policy and scan budget apply to all arms. Recurrent proposals
replace 1, 2, 3, 4, 6 or 12 slots, sampled without replacement. The
editor multiplies relative sampling odds by up to 64 from bottom to top
rank, with ties sharing weight. A constant editor is uniform. Score
the parent, twelve deletions and six proposals on the same 36 scout
and 36 jury graphs (two starts each). Every arm tests all editors.
Show recursive proposers their incumbent and scout deletion impacts.
Use hits then fewer residual clashes, incumbent first on ties.

* **Strong** learns its editor and selects by the union of the two
  public suites. This is a high-information selection condition.
* **Flat G0** samples full programs from an unchanged prompt and keeps
  the best across all draws by the same union. Its retained winner
  cannot affect later proposals.
* **Static** uses uniform edits throughout, with the same public results
  available to the proposing model. It selects on scouts.
* **Adaptive** selects on scouts and learns its editor. Only the editor
  learns from the jury. A selected upgrade can fail on fresh graphs.

Sizes are 64, 88, 112, 136, 160 and 192. Score only after all histories
are fixed, on 12 shifted graphs per size and 16 fresh starts per graph.
Use the [same gate](DESIGN.md) with at least three positive transitions
out of six and a learned editor that changes the sampling distribution
used on a later visit. Keep the two-point pass@1 and pass@4 margins
over both controls, strict D* wins, pass@16 retention and exact
certificate checks. Also record loss of previously covered graphs
and proxy versus transfer changes. Stop here on a miss. A pass requires
a fresh public replication before any consideration of sealed work.
