# 47C · Extract the controller without enumerating wirings

A fixed synthesis control for [47B](STREAM_FACTOR.md). Each event
port has one of nine jobs. It holds, sets or clears a latch, and
independently passes the event always, only when the *old* latch
is one, or only when it is zero. As before, empty ticks hold and
emit nothing. Require at least one A port (set, pass on one)
and one B (clear, pass on zero). These give a silent way to move
in either direction. The cell is complete. The latch starts clear.

[Code](stream_peel.py) · [development census](stream-peel-9263.json).
One word per port, chronological low bits first. Let U be the union
of all set ports, V of all clear ports. The incoming bit at every
position is the corresponding bit of $(V-U)\oplus V\oplus U$.
A mask per port yields all outgoing words. This is executable
branchless code for every width.

## Eliminate an entire wiring search

Given a complete minimal machine T for a service, find **every
possible distinct residual** after a first cell. With $k$ ports,
trying all $9^k$ wirings one at a time is unnecessary.

Fix candidate A and B ports $u,v$. Let $Q_b$ be the set of T states
reachable while the first latch has value $b$. The two sets can
overlap. A silent round trip recovers them.

1. From every state $i$ in $Q_0$, input $uv$ gives two silences
   and returns to $i$. Conversely every state with this behavior
   belongs to $Q_0$, since the last input clears the latch.
2. Pair each such $i$ with its destination $j$ on $u$. This is a
   bijection to $Q_1$ with inverse given by $v$. Both slices are
   copies of the same minimal residual. Indeed from any reachable
   residual state one can set the latch either way in silence.
   Two distinct residual states at a fixed latch value have
   distinguishable futures by completeness. The converse follows
   from determinism and minimality of T. The union covers T.
   State 0 is the clear copy of the initial residual state.
3. For each input port separately, try its nine jobs. A silent
   transition from either copy must have silent output and
   land on the specified side of the **same pair**. A passing
   transition must land in the specified slice. Read off the
   residual destination (pair index) and output. If both sides
   pass, the destination index and output must agree. Some side
   always passes. Group jobs giving the same residual column.

Conversely, pick one valid column per port and a job per column
including at least one A and B on different ports. Project the
product of the latch and the proposed residual to the specified
sides of the pairs. Each local check gives the required projection
of one transition, so induction proves equality to T. This also
allows reusing a layout found with different anchor names. The
residual is strictly smaller. Otherwise every state would lie in
$Q_0$ and the service would never emit $u$.

Trying anchor names and **listing the column options** takes
$O(k^3 |T|)$ elementary inspections. Distinct residuals can still
require a product of column counts. A first-choice search can
also fail if the selected residual cannot itself be compiled.
The argument guarantees the first-step characterization, not
a greedy choice theorem for whole programs.

## Result and qualification

A greedy control took the first admissible wiring and repeated.
It rebuilt all **5,040/5,040** public services with no extra stages.
Forward composition and minimization checked each. At the root
141 services admitted multiple candidate layouts and 35 admitted
different columns within a layout. This is a development set,
not an estimate of success on arbitrary firmware. Public key
9263 had already been used for scratch draws. One scratch option
omitted B from the search language by mistake and could not find
a first step. The saved run always searches the full nine jobs.
It includes 400 services per cell at 3–5 ports, depths 3 and 6,
for the restricted and full languages, plus 80 per depth at six
ports, depths 3, 5 and 7, full language. Two ports per stage
are forced to A and B and the others drawn uniformly with
replacement before shuffling.

The 2.31 seconds of aggregate solver time excludes generation
and replay. No learning or sealed access. Giving a model the
complete state graph leaves no measured headroom on this panel.
A different question is whether the system can invent better
ways of generating tests when it must expose a behavior by
sending concrete events.
