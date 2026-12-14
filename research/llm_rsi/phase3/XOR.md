# 42A · When easy circuits hide a dead end

**Public exploratory domain.** A fixed search that counts its future options
has a sharp failure. One unsolvable first move wins even with arbitrarily
long fixed lookahead. Adding unrelated easy work makes the necessary depth
linear. A learner can instead try to recognize *local* evidence that a move
is bad. The result below gives no advantage over a control that already
knows how to separate independent tasks.

## Task and exact budget

Implement an invertible binary matrix M in place on n wires. One instruction
adds a neighboring bit into a target bit modulo two. No extra wires.
An independent checker starts with the identity, executes each ordered
instruction on the rows, and compares all n coefficient rows. This checks
all inputs by linearity. A reduction can add row j into row i on the left
or column j into column i on the right. To synthesize, run right operations
in chronological order with target j and source i, then the left operations
in reverse order with target i and source j. Each gate is an involution.

**Lower bound H.** Scan the rows from bottom up using leftmost pivots.
The pivot of each row is the first column where adding this row increases
the rank of the scanned suffix restricted to the columns so far. Count
earlier pivots *strictly to the left* of the new one. Sum these counts.
Add the result on M with both axes reversed. Each half ranges from zero
to n(n−1)/2. Both vanish on the identity.

Here is a proof of the gate increments. In the first scan an addition
from above can only change the order of the two adjacent pivots. All
other suffix spans agree. Reduce both rows separately modulo the already
scanned rows by clearing previous pivots in column order. Let p be the
leading position of the target and q that of the source. For p=q the
sum cancels its first bit and the old p becomes the second pivot. This
saves one. For p>q the pair swaps in the other direction, costing one.
For p<q it stays in order. An addition from below preserves every suffix
span. The other scan interchanges the two directions. In either case
exactly one scan can change. The rank table of bottom-left rectangles
transposes to the top-right table, so transposition interchanges the
two counts (an inversion and its inverse permutation have the same
length). This proves the same result for columns.

Each gate changes H by at most one. Start at identity and choose uniformly
among all moves increasing H, counting the two sides separately. Even the
row moves alone permit growth up to H=n(n−1). If a scan is below maximum,
its pivot list has an adjacent descending pair. In that scan the target pivot comes later
than the source in scan order (p>q in the first scan, p<q in the
reversed scan), hence a rise. At depth t the reversed path proves optimal
length exactly t. A solver must use only **drops**, operations reducing
H by one. No descent can cost less than one gate. Some drops make
completion impossible.

[xor.cpp](xor.cpp) computes the two orders by elimination, for M and its
transpose. [xor.py](xor.py) implements the public generator and the
separate witness checker. The bit implementation supports 2–32 wires.
The mathematics has no width cap. Tasks cover this tight subset of linear
synthesis. There is no claim about typical uniform invertible matrices.

## A precise obstruction to counting continuations

Let a legal prefix be an ordered string of drops. Count choices of
*operations*, even if two lead to the same matrix. A prefix can end in
a state with no tight completion. Put

    A = (1,5,3)     B = (1,6,10,9).

Each integer encodes one row, first column in the low bit. The budgets
are 4 and 8 respectively. For a state U let c_i(U) count legal i-step
prefixes and write P_U(x) = Σ c_i(U) x^i/i!. Start with c_0=1 and
sum the previous counts over drops. [xor_law.py](xor_law.py) uses only
rectangle ranks and row operations. It gives these exact counts.

| state | coefficients c₀,c₁,… |
|---|---|
| A | 1,4,8,16,32 |
| A after either good move | 1,3,8,16 |
| A after either bad move | 1,1,0,0 |
| B | 1,4,16,51,107,176,254,512,1024 |
| B₀, row 2 ← 2 XOR 1 | 1,3,10,21,39,59,128,256 |
| B₁, row 2 ← 2 XOR 3 | 1,4,14,35,53,69,128,256 |
| B₂, col 2 ← 2 XOR 1 | 1,5,14,17,14,0,0,0 |
| B₃, col 2 ← 2 XOR 3 | 1,4,13,34,70,126,256,512 |

Indices start at zero. **B₂ is dead.** A policy choosing uniformly among
drops solves B with probability 1561/6912. Greedily maximizing the number
of next options always fails. On A those probabilities are 1/2 and 1.

Consider m copies of A and one B on consecutive disjoint lines, represented
by their block diagonal sum. The first move maximizes the number of h-step
continuations *after* it. Let h_m be the first positive h at which B₂
strictly loses, with 1 ≤ h ≤ 4m+7.

**Theorem.** At all larger depths in that range B₂ still loses. Moreover

    h_m = α m + O(1),    1.20931341588 < α < 1.20931341589.

| m | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h_m | 4 | 5 | 7 | 12 | 22 | 41 | 80 | 157 |

**Proof.** Across a block boundary the pivots belong to disjoint ordered
column intervals. Either direction across the boundary is a rise. Thus
every drop stays local, H adds and prefix counts interleave by the
binomial rule. The P polynomials multiply. Write A,B also for their P's
and C for a good A child. A bad A child is dominated coefficientwise.
The four relevant gaps, divided by h!, are the x^h coefficients of

    A^(m−1) D,     D in {A B₂ − C B, A(B₂ − B_i) for i=0,1,3}.

Each D has zero constant, positive linear term, then a single change
to strictly negative coefficients. A has positive log-concave ordinary
coefficients (1,4,4,8/3,4/3). Convolving once with them preserves this
single crossing. Indeed for a positive source index i and negative
source index j>i, and l>k, we have
A[k−i] A[l−j] ≥ A[l−i] A[k−j] by the decreasing consecutive ratios,
with zeros outside support. Sum against D[i]|D[j]|. The ratio of the
positive to negative contributions cannot rise, and after a strict
loss the negative tail stays present through the final degree. Iterate.
The table uses integer convolutions.

For each D let z be its unique positive root. It is simple because dividing
by the last positive power leaves a strictly decreasing function. Tilt
the coefficients of A to probabilities A[i] z^i/A(z). More generally at
any positive r their mean u(r)=r A'(r)/A(r) increases strictly from 0
to 4 as its derivative in log r is the variance. For M=m−1 and h/M
near u(z), choose r with u(r)=h/M. Then uniformly in this neighborhood

    [x^h] A^M D / [x^h] A^M = D(r) + O(1/M).

For detail, the coefficient ratio at offset j is r^j times the ratio of
probabilities that M independent tilted draws sum to h−j or h. The
centered characteristic function φ has modulus at most exp(−c t²)
on [−π,π] by positive variance and span one, uniformly on a compact r
interval. Its imaginary part is O(|t|³). Fourier inversion at the mean
gives a probability of order M^(−1/2) by scaling t by 1/√M and Gaussian
domination. Shifting by fixed j changes it by O(M^(−3/2)). In the real
part of the integral bound the cosine difference by O(t²) and the sine
term by O(M |t|⁴) times the Gaussian envelope for M−1 factors. This
proves the estimate. The simple root and single crossing put each first
loss at M u(z)+O(1). The four slopes, in order, are 1.24906, 2.17903,
**1.20931**, 1.26693. Rational bisection in `bracket` certifies the
smallest, from B₁. This proves the result. It concerns the first action,
without guaranteeing eventual success after escape.

## A scalar temperature also loses

Use probability proportional to z raised to the number of next options,
z ≥ 1. Conditional on the chosen block its action law is exactly local.
Equivalently, pre-draw independent local action sequences and interleave
them. A stuck block can never recover. On m copies of A and b copies of B
success is therefore exactly p_A(z)^m p_B(z)^b, where

    p_A(z) = z²/(1+z²),    p_B(z) ~ 5/(3z) as z → ∞.

The second expression follows because greedy success from B₁ and B₃
is 2/3 and 1, and each is chosen with probability asymptotic to 1/z.
For fixed b≥1 the best common z is asymptotic to √(2m/b), giving

    max success ~ (5/3)^b (b/(2 e m))^(b/2).

Indeed z/√m in compact positive intervals gives uniform convergence
after scaling by m^(b/2). The tails vanish by p_B ≤ 3/z and
p_A^m ≤ exp(−m/(2z²)). Maximizing the limit proves both claims.
At fixed b this requires order m^(b/2) independent attempts for a
fixed nontrivial chance. A component-aware rule can use greedy on A
and uniform on B, obtaining (1561/6912)^b with one attempt.

## What if duplicate states count only once?

The independent Gemini 4 Neon review found a shortcut. B₂ has just
four distinct children. Greedy success on B rises to 2/3 after merging
duplicates. If scoring distinct states at depth h, B₂ loses already at
h=2 for every m≥1. The calculation above is for ordered gate strings.

**A stronger example.** Keep A and replace B with J=(2,15,5,9), H=9.
Use distinct children at each step. Either count paths in this simple
graph or count distinct matrices reachable in exactly h drops.
For either rule the first strict loss persists and

    h_m(distinct matrices) = 0.91560743526… m + O(1)
    h_m(distinct paths)    = 1.03339765851… m + O(1).

The following arrays are from [xor_unique.py](xor_unique.py). The first
J child is the unique greedy choice and is dead. Its five options are
all distinct. Even a perfect tie breaker fails.

| State | Distinct matrices by depth | Greedy success |
|---|---|---:|
| A | 1,4,6,3,1 | 1 |
| J | 1,5,12,18,21,23,21,14,6,1 | 0 |
| (2,13,5,9) | 1,5,8,8,6,4,1,0,0 | 0 |
| (2,15,12,9) | 1,4,9,12,13,14,12,6,1 | 1 |
| (2,15,5,12) | 1,4,7,7,8,9,8,6,1 | 2/3 |
| (2,11,5,13) | 1,4,7,11,17,18,13,6,1 | 1 |
| (2,7,13,9) | 1,3,5,4,1,1,1,0,0 | 0 |

**Proof.** For distinct matrices use ordinary generating functions.
The end matrix determines each block and its depth by the change in H.
Every combination of individually reachable blocks is attainable.
For paths use exponential generating functions since interleavings
are distinct. In both cases the two bad A children and the last J
child are dominated coefficientwise. For paths the last J child's
counts are (1,3,7,9,3,3,3,0,0) versus (1,5,14,22,20,24,24,0,0)
for the first. The A coefficients are (1,4,6,3,1) or (1,4,4,2,1/2),
both log concave. Apply the proof above, now comparing the first J
child with a good A move and J children two through four. The script
checks single crossings with integers. The four slopes, in that order,
are enclosed by the displayed truncations plus [0,10⁻¹¹].

| Count | A | second | third | fourth |
|---|---:|---:|---:|---:|
| Matrices | 1.07361858207 | 0.91560743526 | 1.45229174872 | 1.06027331086 |
| Paths | 1.03339765851 | 1.21732015540 | 2.51719037975 | 1.72202090103 |

The scalar result also persists. Choose a distinct child with weight
z raised to its own number of distinct children. On A the same p_A
holds. On J, uniform success is 36289/172800 and p_J(z) ~ 8/(3z),
since 1 + 2/3 + 1 = 8/3. The block product still holds and p_J ≤ 3/z.
Thus the same optimum follows replacing 5/3 by 8/3. This proves a
limitation of counting. Beam search retaining competing branches can
escape and is a separate control.

## What this motivates

Use mixed, overlapping random circuits in the actual learning test.
Use the fixed next-option heuristic and a solver trained directly on
optimal demonstrations as controls. Neither a victory on planted
copies of this counterexample nor improvement over uniform alone
establishes a better learning algorithm. No sealed cases here.

Development key 9180 was used to choose the family and the controls.
All-to-all gate trials were too easy. A preliminary line sweep also
printed unrestricted Gaussian elimination lengths, which are invalid
as nearest-neighbor witnesses. Discard that comparison. The retained
harness rejects non-neighbors and counts only certified programs.
On the tight line at n=12, t=48, 96 public maps × 16 attempts, a fixed
z=exp(8) scored about 55% pass@1. Fitting a linear model to the inverse
trace at n=8 and combining it with the count score reached about 70%.
These rounded, unblinded design observations have no independent status.
