# The searcher edited itself. Its students got worse.

**Public Tier 1 · seed 5801 · Cycle 4A · failed.**
[Protocol](RECURSE.md) · [record](selfplay-5801.json) ·
[mathematical control](ALIGNMENT.md). The word *worse* here compares
both final student cohorts with the unchanged student. The two
first-to-final changes have opposite signs.

One six-instruction program chose which changes to try. It acted
on Qwen3-4B solver code and on itself. Both levels called the same
[search function](autosearch.py) once per revision, with seven
scalar observations. A fixed outer searcher could still install
improved solvers and new inner search rules. Only control over the
next revision differed. Nothing carried over into evaluation except
the frozen search program.

## What changed because the searcher took control?

The fixed outer policy and Self saw the same 36 growing practice
projects. A [one-step substitution](geometry.py) also holds the
current program fixed on Self's path and changes only the controller.

* With 18 jury cases, Self changed the attempted revisions at all
  five visits after the first. It never changed the winner versus
  the fixed outer controller. G1 changed only the final query.
  G6 bought two more hits on practice, then lost 397 on transfer.
* With six jury cases, the substitution changed the winner at
  visits 2, 4 and 6. Gains on that visit's practice jury relative
  to the substitution were +3, +2 and −2. Keeping the first learned
  controller instead gave the same installed programs until visit
  six. At that fork their first six trials were identical. First
  probed mask 20 last and selected it. Self probed 43 last and
  selected 11. First earned 344 more shifted solves, including
  216 on one project. No later revision used the final rule.

Results on 18 new projects, 36 new two-community graphs per project
and 16 restarts per graph. D* was **64** for every final arm.

| Outer search | Jury | Hits / 10,368 | pass@1 / 4 / 16 (%) |
|---|---:|---:|---|
| Initial | — | 2,904 | 28.01 / 50.63 / 65.90 |
| Flat independent proposals | 18 | 2,645 | 25.51 / 48.46 / 66.20 |
| Static, First and Self | 18 | 2,589 | 24.97 / 46.45 / 63.89 |
| Flat independent proposals | 6 | 3,126 | 30.15 / 53.96 / 71.45 |
| Static | 6 | 3,006 | 28.99 / 53.23 / 69.91 |
| First | 6 | 3,074 | 29.65 / 54.26 / 71.30 |
| Self | 6 | 2,730 | 26.33 / 48.06 / 63.89 |

Self hit counts from G0 through G6 were
2,904 → 2,986 → 2,986 → 2,986 → 2,986 → 2,986 → 2,589 and
2,904 → 2,705 → 2,815 → 2,815 → 2,791 → 2,791 → 2,730.
The fixed mixed heuristic got 2,790. At 16 tries, strong Self
gained 28 covered cases and lost 41 versus G0. Noisy Self gained
29 and lost 42. The independent checker found no witness mismatch.
Final scout success exceeded shifted pass@1 by 5.89 and 5.46
points, respectively. These gaps mix search and distribution shift.

Even the best retrospective choice among the actually deployed
programs for each project and rung separately reaches at most
46.42% above size 64. This post hoc bound excludes the programs
nobody deployed. It does not prove a ceiling for the whole language.

## Would the rule improve a new student?

Start each student at uniform search. Each teacher receives the same
48 menus. The returned student then searches on new projects before
the independent one-start scores are observed. Totals use 48 × 6 × 18
exercise cases and 48 × 18 × 12 application cases. All menus share
projects. These are paired measurements on one trajectory.

| Teacher | Exercise / 5,184 | Application / 10,368 |
|---|---:|---:|
| Leave student unchanged | 1,248 | **3,024** |
| Uniform, exact expectation | 1,377.98 | 2,945.49 |
| Strong G1 → G6 | 1,391 → 1,375 | 2,905 → 2,918 |
| Noisy G1 → G6 | 1,387 → 1,401 | 2,963 → 2,939 |
| Best exercise score among all 64, first on ties | 1,447 | 2,993 |
| Fixed packing, seven offers | 1,381 | 2,951 |
| Sequential one-bit sweep | 1,372 | 3,016 |

The exact uniform comparator integrates over all six further
probes in random order without replacement. A single sampled
uniform controller earned 2,917 transfer hits. Comparing only to
that draw would have given the wrong sign twice. The sweep beat
packing and random on application, but lost to both on exercises.
The prediction for the exercise failed. On 199 of 288 exercise
coordinates and 235 of 288 application coordinates, changing a bit
had both positive and negative effects depending on the other bits.
The additive sign model fails as a description of these tables.

Knowing every application score and respecting seven probes and
first-best exercise selection would allow 3,198. Unconstrained
hindsight reaches 3,250. These are diagnostic ceilings. A useful
optimizer must predict which exercise gains will transfer before
seeing the answers. The current searcher knows only bit distances
and within-menu ranks. It has no way to recognize a beneficial
code substitution learned on a previous task by its content.

## Reproduction and cost

Run `python -B -m pytest -q tests/test_rsi_phase3_recursion.py` and
`python -B -m research.llm_rsi.phase3.geometry` for recorded decisions,
matched totals, exact random and packing controls and incremental
probe credit. The geometry diagnostics were added during the run
and the substitutions are retrospective. No rerun of inference.

The 60 model calls sampled 360 programs, 176,400 forward positions.
Wall time was 400.5 s. The 183,744 physical starts split into 82,944
practice, 13,824 exercise, 20,736 application scouts, 52,416 direct
monitor and 13,824 student monitor. The earlier [screen](surface.json)
used 10,368 more starts. Per live trajectory discovery charges
7 × 6 × (1+…+6) = 882 inner searches or 6,174 solver probes,
each with 18 scouts, plus 882 full 18-case jury allocations
(six revealed in noisy). The [common tables](selfplay.py) allow
paired replays. They are more expensive than a single sparse
search in some places and shared across arms in others.
No sealed evaluation, independent seed inference or promotion.

An independent GPT-6.3-astra reviewer reproduced all 48 live
searches and 672 teaching trajectories, both decision hashes,
the intervention, payoffs, random control and packing result.
That review used only public code and stored summaries. In
particular, the reporting layer sets `gap=0` unconditionally.
The evidence for validity is the upstream [run-time assertion](loop.py)
on every start. Witnesses were not retained for separate inspection.
