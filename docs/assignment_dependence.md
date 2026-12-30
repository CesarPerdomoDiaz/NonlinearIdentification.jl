# Assignment magnitude and sensor innovations

This synthetic stress test was registered at `319cecf` on the design at
`269c419`. Seed 20270211 is now spent. See the [complete first
assessment](assignment_results.md). The question is
whether reference dependence can escape a linear moment or a directional
test even when both marginal processes look correct.

Evidence: **unresolved**. This page fixes the design and derives the moments. It reports no rejection rates.

## Frozen experiment

Use 256 paired panels from one fresh SplitMix64 state, one
`FeedbackBudget.sample` draw per panel in the original order. Use only
[weighted pilot](weighted_pilot.md) cell 7, with fast pole .75, independent
resets, held excitation and stationary sensor SD .4. This avoids confounding
the intervention with the [sensor transition](sensor_boundary.md).
The estimated binomial SE at 5% is 1.36 percentage points for 256 panels.
One design suffices for this mechanism check. Retain the original gates.

In each of four 1500-sample windows use zero-based indices. Preserve the
first 60 reference draws. Hold the raw value at each start h in 60:12:288
or 300:15:1485 for 12 or 15 samples respectively. The reference SD s is 1
in the first block and .1 thereafter. Write X = raw[h]/s and Y = raw[h+1]/s.
Y is an unused independent draw, **before holding**. Use the same raw
references and original innovations in all three arms.

* Clean keeps the original innovations.
* Negative sets the innovation at h+6 to −sign(|X|−|Y|) times its original
  absolute value. Positive uses the opposite sign. Compare raw magnitudes
  before division by the common s. On exact ties keep the original value
  in both arms. Change no other innovation.

Apply the sign change to all 100 dwells per window, including warm-up.
Simulate the complete closed loop separately in each arm. The original
innovation already has SD .4. Start the sensor at its first innovation,
then use the .8/.6 AR recursion. Preserve the applied actuator, clip,
controller, plant and zero initial states from the weighted pilot. Check
the true residual E[t] = e[t+1] − .65 e[t] on all 5664 origins 83:1498
and the shifted residual E[t] − .2 u[t]² in the clean arm.

## Why the sign matters

Evidence: **synthetic evidence**. The moments derived here were compared with [simulated ones](assignment_results.md).

In the ideal Gaussian generator the sign comparison is fair, independent
of the innovation magnitude and based on disjoint raw pairs. Hence the
innovation sequence remains marginally iid Gaussian and the reference law
is unchanged. The two processes are dependent. Conditional on the full
true residual, the original assignment symmetry need no longer hold.

Let λ be −1 or +1 for the two interventions. At t = h+5 put U = E[t]/.4.
Then U = .15 V + .6 λ sign(|X|−|Y|) |G|, where V is the preceding
standardized sensor state and G the original standardized innovation.
Both are standard normal and independent of X,Y and each other.
The population moments are

    E[X U] = 0
    E[(X²−1) U] = .6 λ sqrt(2/π) (2/π)
    E[U² | X] = .15² + .6² = .3825.

The first line follows from sign symmetry in X. For the second,
E[(X²−1) sign(|X|−|Y|)] = E|X²−Y²|/2 = 2/π because X+Y and X−Y
are independent N(0,2). Thus a feature even in the reference can have
a nonzero **signed** moment. Squaring the pooled moment removes direction.
Squaring each residual first loses this local mean signal. Zero moments
do not establish independence or validate a randomization test. Conditional
on the held references, the comparator mean at a dwell is
2 F(|X|) − 1, with F the standard half-normal CDF. Reassigning the
references while holding residuals fixed breaks this link.

The original projected score also contains an even feature. Six samples
into the dwell the clipped-reference filter equals .75⁶ times its initial
state plus (1−.75⁶) clip(sX). In its square, the initial-state term is
independent of the comparator and the cross term vanishes by symmetry.
The expected product of this square and sign(|X|−|Y|) is therefore

    (1−.75⁶)² E|clip(sX)² − clip(sY)²|/2 > 0.

This proves a direct contribution to the signed numerator at h+5.
Inherited noise, the simulated feedback feature and a random denominator
prevent inferring the full score's mean or rejection rate from that term.
At truth, negating all original innovations while swapping the two
interventions negates every projected signed score in law. Consequently
its square has the same marginal law in both interventions. Same-panel
decisions can differ. Report both directions without claiming equivalence.

## Scores and comparisons

For each of 20 diagonal rotations, condition on every prefix, rotate the
20 complete dwell units per block by the same index, and rebuild both
assignment filters from zero per window. Keep the realized residuals fixed.
Never rotate an innovation, the unused competitor Y, a response or an
applied command. Reject only for a unique identity maximum, with ties
conservative. Each score is tested separately.

1. Use the original signed K score S = −sum(w z E)/sqrt(sum(w z²)) and
   Q = S² on all 5664 rows. Here w = 1/.0612 and z uses the independently
   regenerated cell 7 fast pilot from 128 panels at seed 20270130.
   Freeze its coefficients across arms and panels. Score truth in all arms
   and the original +.2 departure in clean only.
2. At truth, retain just the prespecified h+5 origins in the score mask
   (18 high and 80 low per window, 392 total). The first two high dwells
   still participate in rotations. For rotated standardized levels x,
   compute the negative means L of x U, D of (x²−1) U, and H of
   (x²−1)(U²−.3825). Rank D, D², L² and H². These are targeted diagnostics
   at the known injection phase. They do not replace the full-row test.

Report all 18 true-vector and two clean detection counts and marginal
95% Wilson intervals. Apply the empirical 2–8% null screen to each clean
truth score and the ≥80% detection screen only to clean S and Q. Report
violations descriptively. A true-vector rejection under a violation is
neither valid size nor power against a changed coefficient.

Report paired rejection changes for each intervention minus clean at truth
for all six scores. Within each arm at truth report Q−S, D²−D, D²−L² and
D²−H². Also report clean shifted Q−S. Give discordances and the sample SD
of panel differences divided by √256. Report the identity means of S, D,
L and H with panel SE. Flag discrepancies larger than four SE from the
analytic targets. L and H have zero targets throughout. D has target
zero in clean and −.6 λ (2/π)^(3/2) in the interventions. No target for S. No
multiplicity claim, reselection, seed extension or tuning.

Require finite scores, positive finite projection norms and intact
assignments. Independently reconstruct the sign changes, true residuals,
assigned levels and first-panel scores for all 20 rotations. Require
absolute differences ≤1e−8 times one plus the absolute reference score and
identical decisions for all 400 scores and 20 decisions. Stop on arithmetic
or alignment failure. Preserve failed scientific screens. Require a second
implementation before qualification. No inference for observational
records, slow actuators, other timings or real equipment.

## Reproduction

`julia --startup-file=no --project=. -O1 examples/assignment_dependence.jl`
runs an invented fixture only. Tests are in `test/sensor_boundary.jl`.
The first execution used
`AssignmentDependence.study(Ref(UInt64(20270211)))`
with one Julia and one OpenBLAS thread. Any later execution of that
call is a replay.
