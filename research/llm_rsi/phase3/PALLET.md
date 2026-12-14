# 52A · Testing a warehouse schedule by deleting loads

Public development, key 9340. This is the fixed control for learning to
validate promising pushes. The earlier [compiler](HINGE.md) is closed.

## What a certificate says

One robot walks on unblocked cells of a rectangular grid. Each load has
an ordered track of adjacent cells. To advance it from p to q, reach
2p−q on foot without crossing a load, and push into an empty q. The
robot ends on p. Delivered loads stay put. A schedule lists one load
index per push. A flood fill at each step suffices to verify the whole
thing. On h remaining pushes a failure to find a schedule in h search
nodes is **unknown**. Search may only call a state dead after a sound
refutation. A residual job with work left and no legal push is dead. This
certifies the residual only.

**Deletion lemma.** Remove any loads and their pushes, keeping the walls,
the robot and the remaining tracks. Every full schedule projects to a
schedule. Replay the old walks. Replace each deleted push by a step from
the support to the old load position. That position is now free. Thus a
dead projection refutes the job, and any order between retained pushes
that holds on every completion there holds here too.

The search state is the suffix index on each track and the robot's
connected component. The per-load suffix determines every obstacle, and
the robot can reach any starting point in its component before the next
push. Hence this state is sufficient for caching. Each operation reduces
the total remaining track length by one.

## Four ways to rule out an order

1. **Occupancy.** Order each track. Any foreign use of a destination or
   support must follow the initial occupant's departure and precede the
   terminal occupant's arrival. For an intermediate occupancy between
   arrival a and departure b, a foreign use e must satisfy e < a or b < e.
   Close transitively, forcing one alternative when the other becomes
   impossible. A cycle refutes. Otherwise consider only minimal events.
2. **Access.** In forward peeling delete a mobile load as soon as its
   first push is possible. Its original cell joins the robot's region,
   its destination stays free. All physical first pushes must eventually
   peel by the deletion argument, even if other loads need several moves
   in the real solution. In Solo retain all parked loads and one mobile
   load at a time. Both tests are necessary.
3. **Pair schedules.** Keep parked loads and a pair of mobile tracks. For
   every pair of suffix indices, work backwards to find the robot cells
   that can complete both tracks. With both finished these are all free
   cells. At earlier indices, for each possible next push check occupancy,
   predecessors on the opposite track and whether the push leaves the
   robot in the child's feasible set. Union the support components for
   all such pushes. Reject overlapping loads. By induction these sets
   are exact under the supplied pair precedences. A forward scan from
   the actual start now finds all transitions on complete schedules.
   For each event retain as predecessors the opposite load's moves
   completed before **every** reachable, completable occurrence. Add
   those edges back to the common order and repeat to stability. The
   sum of products of track sizes per pass is quadratic in the number
   of pushes plus loads. This counts progress pairs, each needing
   bounded board operations in this pilot.
4. **Reverse peeling.** Fix the delivered positions. The robot can end
   only in a component containing the origin p of some last push p → q.
   Try each such component. To undo a load's final push it must be
   possible to reach p with 2p−q free. Then remove that load entirely,
   growing the region through q. Require all still-mobile loads to peel
   and the original robot to be reachable. A real schedule backwards
   passes this relaxation. Once a load is removed all further undo moves
   of that load reduce to walking. Parked loads stay in every test.

## Even all proper projections can miss the deadlock

Give two separate rooms m doors each, m ≥ 2. Connect their outer faces
to a common hallway. Each load has exactly one push from inside to seal
its door. Along a face use alternating rows for doors, leaving a free
row between. The support cells are connected along the back wall. Each
open door gives access to all supports via a neighboring row. The robot
starts in the hallway. Closing the last door of either room traps the
robot inside, so it can never finish both rooms.

Deleting even one load leaves at most one room that can close. Serve
the incomplete room first. In fact **every pair of remaining events can
run in either relative order** in a successful schedule. If a room must
close, reserve one of its loads for last. To put x before y, choose
the reserve different from x. All other events can run in any order
with x before y if y was not reserved. If both rooms are incomplete no reserve is needed.
Thus even pooling all strict precedences from *all* proper projections
leaves the full contradiction invisible. This also defeats iterated
pair precedence propagation at the root. It does not defeat branching,
higher order clauses or reverse peeling. Reverse peeling cannot open the
other room from either inside component and the hallway cannot be last.

In [the four-load test](../../../tests/test_rsi_phase3_pallet.py) the
robot starts at the top right. Letters push one step to the right.
Hashes are walls. There are 4 schedules on each triple, 2 on each pair
and none on all four. All four choices pass the forward root tests.

    .a..R
    ...#.
    .b...
    ####.
    .c...
    ...#.
    .d...

## Pilot

Draw 96 jobs at each of 8, 10, 12, 14 and 16 loads. Use an 8 × 8 board
with four walls. In a random middle arrangement make 2n legal reverse
pulls, then separately 2n forward pushes from that middle. Favor unused
loads threefold, prohibit revisits within each track and cap each at
11 pushes. Restart generation if either half stalls. Some loads never
move. The generator supplies an existence witness for auditing. Only
the start, robot, floor and ordered tracks reach the search process.
See [generator and checker](pallet.py), [search](pallet.cpp) and
[screen](pallet_check.py). The construction gives a selected population
of feasible jobs. It does not sample all jobs uniformly.

All methods take one path per attempt, using independent pseudorandom
tie breaks and 16 attempts per job. Count hits by independent replay of
every distinct successful order for that job, pooling repeats by exact
byte equality. For k = 1, 4, 16 average 1−C(16−hits,k)/C(16,k) over
jobs. The largest sampled rung reaching 50% is D*. The search budget allows h expansions. Finding a solution requires
one straight path. A timeout can include backtracking. Inference work differs by arm,
so wall time includes the checks, setup and Python call, excludes shared
compilation, generation and replay. It is a single timing sample.

* Clear forbids docking on future uses and maximizes the number of
  other immediate requirements vacated minus those blocked. Space adds
  half the next reachable area. Random has no filters or scores.
* Order adds occupancy constraints to Clear. Air adds the area term to
  Order. Look uses Order plus forward peeling and solo on parent and
  children. Wind adds area to Look. Room checks child occupancy order too.
* Pairs adds reverse peeling and pair schedules at the root to Room,
  retaining the inferred edges and also reverse peeling each child.
  Full repeats pair schedules at each expanded state.

## Results

[Recorded jobs, paired hit masks and costs](pallet-9340.json). The
three percentages are for the largest rung. Seconds cover all 1,536
attempts at that rung on the local M5 Max. D* uses the full ladder.

| Rule | @1 | @4 | @16 | D*1 | D*4 | D*16 | s |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 0.13 | 0.52 | 2.08 | – | – | 10 | 0.022 |
| clear | 1.76 | 6.43 | 18.75 | 8 | 10 | 12 | 0.022 |
| order | 16.15 | 34.17 | 52.08 | 12 | 14 | 16 | 1.072 |
| look | 19.27 | 39.02 | 57.29 | 12 | 14 | 16 | 1.718 |
| space | 5.60 | 16.23 | 28.13 | 8 | 10 | 12 | 0.065 |
| air | 51.04 | 72.48 | 82.29 | 16 | 16 | 16 | 1.159 |
| wind | 58.33 | 78.27 | 86.46 | 16 | 16 | 16 | 1.864 |
| room | 58.33 | 78.27 | 86.46 | 16 | 16 | 16 | 8.455 |
| pairs | 63.61 | 83.72 | 90.63 | 16 | 16 | 16 | 5.209 |
| full | 70.96 | 89.08 | 95.83 | 16 | 16 | 16 | 10.728 |

All 42,817 claimed successes passed replay (15,721 distinct schedules
within jobs). No job was falsely refuted. Wind and Room gave identical
hit masks and successful schedules. There is little reason here to pay
for the extra order test on every alternative. Full has the best @1,
but on these jobs even four Air runs would have cost less on average
and reached a slightly higher pass rate at width 16. The ladder is too
short to distinguish the strongest methods by D*. The acceptance rate
of the generator falls from 96/188 at 8 loads to 96/18,406 at 16.
Both effects constrain any follow-up. No model, learning or sealed data
was used in this screen.
