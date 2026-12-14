# 49C · When is a tool worth sharing?

**Public mechanism check, 9317.** Can an optimizer use the output of
its own last pass to improve compilation after a clean rebuild?

[49B](INFLATE.md) let a static planner resolve all 35 hexominoes.
The independent Gemini 4 Neon review confirmed the two capacity
thresholds. It also reports that two-step greedy hits the earliest
height on all 917 winning inventories of size at most three under
capacity three, and that a flat scale-four tiling already reaches
34 of 35 from HY. Keep the obstruction inside the stated hierarchy.
Here we change the problem to paying for shared tools under outages.

## What one program certifies

A workshop stocks some subset of all free n-cell shapes. The central
workshop has everything. A library B is valid when at **each** workshop
S every i in B ∩ S has a doubled dissection using four pieces from
B ∩ S. This certifies arbitrary depth by substitution in a fixed shop.
A shape absent locally imposes no obligation there. The grant covers
reusable types, with unlimited copies of stocked types.

Enumerate the irredundant input sets with one geometric proof each.
There are 15,358 recipes on 108 heptominoes and 98,275 on 369
octominoes. The focused test checks every proof against the original
shapes and the complete tables against the slow enumerator at n=5,6.
Every superset of a recipe still supports that output. Thus the union
of any two valid libraries is valid. Starting from all tools, delete
unsupported ones to convergence. No such deletion can touch a valid
subset, so the remainder K is the unique largest valid library. The
same algorithm inside any allowed set finds its largest valid subset.

Each i in K has its own precompiled B_i containing i. An order calls
r different roots in K. Link their libraries by union, paying p_j once
for every extra type j outside the order. This separate-compilation
constraint matters. Also measure what happens if a central optimizer
can delete tools after the order arrives.

## A price that makes parallel edits safe

Let m=|K| and c_j count the programs using j, including its own.
For a uniform r-subset the **exact expected extra bill** is

    F(B) = Σ_{j in K} p_j [1 - C(m-c_j,r)/C(m,r) - r/m].

A type is absent iff no user is called. Its own request guarantees
its presence. The bracket is increasing and discretely concave, with
right difference (r/m) times

    v_j / p_j = C(m-1-c_j,r-1) / C(m-1,r-1).

Use zero for an impossible numerator, including at c_j=m. The difference
counts orders containing one new user and none of the old users.
All leftward slopes are at least this large and all rightward slopes
at most this large. Thus for ANY simultaneous replacements

    F(B') - F(B) ≤ (r/m) Σ_i [v(B'_i) - v(B_i)],

where v(A) sums the old common prices on A. Each compiler can make
its own non-increasing edit independently. A strict total saving forces
progress. Even one step of lag can invalidate this bound. Every global
optimum minimizes each row at its own prices, and replacing any or all
rows there by tied minima preserves optimality, by the same inequality.

**A stable price can still be arbitrarily bad.** In the abstract
library model take two self-sufficient tools a,b and m-2 other roots
which each require either one. For 2 ≤ r < m-1 let all use a. Then
v_a=0 and v_b>0. Every row is already cheapest. Switching them all
to b multiplies the extra bill by p_b/p_a, arbitrarily small. This
example uses no gratuitous purchases. It need not be a polyomino system.
With correlated orders, a usage count alone can also lose information.
For orders {1,2} and {3,4} equally likely, a tool with users {1,2}
is called half the time, one with users {1,3} every time.

## Fixed screen before reading 9317

Development on 9316 suggested an early gain in modular cost, weak
separation from a frozen price and little benefit with joint cleanup.
Corrected an exploratory additive offset on tools outside K before the
screen. Use 12 new markets per n=7,8. Each has one full workshop and
4,6,8 or 10 others with independent .75 availability. Prices are
uniform powers of two from .25 to 8. Call r=12 or 20 roots respectively.
Redraw a market if m<2r. Same markets, keys and orders for all arms.

Start with a list-price compiler. Fill the unmet local obligation
with the fewest available recipes. Deduplicate missing sets and take
up to 16 options, keeping eight shortest and sampling the rest. Maximize
Gumbel noise minus four times the missing bill. Once valid, try deleting
nonrequired types in descending price order, propagating forced losses.
This gives the lexicographic minimum under that order inside the
constructed set, since each deletion is accepted iff some feasible
subset remains. A cheap score is no substitute for a valid program.
Replay every accepted row against the original stocks and recipe table.

At each of six passes compare old, fresh, and their re-pruned union
for every root. Keep ties at the old row. Live uses v above. Fixed
freezes v at initialization, List keeps purchase prices, Sqrt uses the
square root of the live discount, Inverse uses 1/(1+c_j). Whole prunes
directly from K once at the initial v. Report the five work counters
(obligations, added types, nonsingleton decisions, deletion attempts,
recipe probes) and elapsed compiler seconds excluding checking, common
setup and Python selection. Whole is an additional search comparator
with different work. Recheck terminal unions on 64 fresh orders with
one central list-price pruning pass. Also compile these orders directly
and prune from K.

**Price-only reset.** Discard all libraries and tapes. Give the same
factory's new compiler only the price vector. Rebuild all m programs
from scratch on 16 independent tapes. For each rebuild measure exact F.
On the same 64 orders estimate pass@1,4,16 by sampling k of the 16
builds without replacement. A success needs all proofs and extra bill
at most 36,28,22,17,13,10,7 respectively. D* is the last rung at half
success. Order rows share builds. Do not count them as training seeds.
Report direct exact pass, with any invalid library aborting the screen.

Compare prices after each Live pass with frozen initial v, List,
initial Sqrt, and v extracted from **every** terminal control. Require
three new mean F records of ≥0.5% including one in the last two passes,
≥2% cheaper than each control at the end, two points on pooled @1
and @4, no fall on @16 and higher @1 D*. One public key only. Even
passing would establish within-factory coordination by a fixed update
algorithm. It would still leave learning how to improve that algorithm
and transfer to new factories untested.
