# Recovering friction when the controller changes

**13 of 16 synthetic devices passed the joint criterion.** The
preregistered threshold was 12. On the primary controller change,
median measured-position RMSE was 0.270 mm for the weakening law
and 1.951 mm for dry friction. The weakening law beat the passive
table in only eight paired comparisons. The criterion requires
competitiveness within 0.50 mm of the better table. It cannot
establish superiority to a flexible law.

Evidence: **synthetic evidence**. 16 simulated devices, assessed once under a registered protocol.

The [device protocol](greybox/docs/servo_friction_protocol.md)
deliberately generates a shoulder in every friction curve. The test
asks whether model structure helps recover that feature from noisy
position data and predict a new closed loop. It tells us nothing
about the prevalence of this mechanism in real machines.

## Primary comparison

Evidence: **synthetic evidence**. 16 simulated devices, 13 joint passes and three failures.

Force columns give RMSE in N on the 30 fixed speeds. Position columns
give RMSE in mm on all 240 future measured positions in arm B.
The decision uses unrounded values. Each failure column names every
missed margin. All 80 fits, 320 controller-driven predictions and
320 logged-force replays completed. No missing trajectory was removed.

A joint pass requires complete B trajectories and finite scores for
weakening, dry and both tables. Any missing required result fails the
device. Both weakening errors must be at most 80% of the corresponding
dry errors. In addition, dry minus weakening must reach 0.020 N for
force and 0.50 mm for position. The labels “Absolute force” and
“Absolute position” identify missed improvement margins. Weakening
position RMSE must also be no more than 0.50 mm above the smaller
table RMSE. Equality at any boundary passes.

| Device | Force weakening | Force dry | Position weakening | Position dry | Passive table | Signed table | Decision or missed margins |
|---|---:|---:|---:|---:|---:|---:|---|
| u01 | 0.0075 | 0.0258 | 0.1718 | 0.6919 | 0.1825 | 0.1825 | Absolute force |
| u02 | 0.0074 | 0.0668 | 0.5014 | 1.8963 | 0.3908 | 0.3908 | Pass |
| u03 | 0.0202 | 0.1079 | 0.4201 | 2.8780 | 0.3544 | 0.3544 | Pass |
| u04 | 0.0061 | 0.0396 | 0.1749 | 0.9111 | 0.1906 | 0.1906 | Pass |
| u05 | 0.0107 | 0.0289 | 0.2483 | 0.5316 | 0.3914 | 0.3914 | Absolute force, Absolute position |
| u06 | 0.0135 | 0.0916 | 0.4202 | 2.4559 | 0.4241 | 0.4241 | Pass |
| u07 | 0.0089 | 0.0611 | 0.1807 | 1.4208 | 0.1834 | 0.1834 | Pass |
| u08 | 0.0057 | 0.0748 | 0.2149 | 2.7358 | 0.2116 | 0.2116 | Pass |
| u09 | 0.0082 | 0.0997 | 0.3722 | 3.4533 | 0.3155 | 0.3155 | Pass |
| u10 | 0.0120 | 0.0566 | 0.2624 | 2.3816 | 0.1954 | 0.1954 | Pass |
| u11 | 0.0100 | 0.1100 | 0.3482 | 3.5365 | 0.4852 | 0.4852 | Pass |
| u12 | 0.0078 | 0.0744 | 0.2775 | 2.0062 | 0.3682 | 0.3682 | Pass |
| u13 | 0.0117 | 0.0602 | 0.2957 | 1.5616 | 0.2930 | 0.2930 | Pass |
| u14 | 0.0054 | 0.0829 | 0.3282 | 2.3302 | 0.3122 | 0.3122 | Pass |
| u15 | 0.0038 | 0.0399 | 0.1913 | 1.5172 | 0.1819 | 0.1819 | Pass |
| u16 | 0.0098 | 0.0395 | 0.2236 | 0.7065 | 0.2321 | 0.2321 | Absolute position |

At 13/16, the marginal Wilson 95% interval is 0.570–0.934.
The exact upper binomial tail against one half is 697/65,536
(0.01064). The probability of crossing the registered threshold of
12 or more under that null is 2,517/65,536 (0.03841). The calculation
assumes independent devices drawn from
this specified population. Time steps, controller arms and repeated
calibrations are dependent. No further hypothesis tests were used.

## Sensitivity to feedback and input information

Evidence: **synthetic evidence**. Medians over the same 16 simulated devices.

Medians across devices, in mm. A is the original controller, B changes
its gains, C raises the amplitude and D changes both. Each difference
is computed **within a device** before taking the median. The final
column uses future measured force in B. Only the first four columns
evaluate stand-alone predictions from the plan.

| Law | A | B | C | D | B−A | D−C | B logged force |
|---|---:|---:|---:|---:|---:|---:|---:|
| Viscous | 8.4444 | 6.0113 | 16.4896 | 14.3895 | −1.5622 | −2.1066 | 20.7331 |
| Dry | 2.6693 | 1.9512 | 1.8575 | 1.7311 | −0.8531 | −0.1699 | 4.1127 |
| Weakening | 0.2755 | 0.2700 | 0.4898 | 0.5614 | −0.0128 | −0.0219 | 0.6964 |
| Passive table | 0.3086 | 0.3026 | 0.7632 | 0.9935 | −0.0192 | 0.1604 | 0.8777 |
| Signed table | 0.3086 | 0.3026 | 0.7632 | 0.9935 | −0.0192 | 0.1604 | 0.8777 |

Logged-force replay had higher median B error for every method.
Feedback can correct an inaccurate simulated position, while replay
of a fixed force sequence removes that correction. This is one reason
to check force recovery separately. The measured controller clipped
1,615 of 15,296 new commands. The five simulated variants together
clipped 7,832 of 76,480. Maximum absolute initialization errors were
0.197 mm or less in position and 0.00402 m/s or less in mean speed.

## Force and support

Evidence: **synthetic evidence**. Errors against the known force laws of the same 16 devices.

The first three columns are medians in N. Low speed means the largest
absolute error at 0.04 through 0.20 m/s. Tail RMSE uses 1.1–1.5 times
each device's maximum absolute calibration speed. The last columns
count fitted laws on a bound and give the smallest reported ratio
of smallest to largest sensitivity singular value across fits.

| Law | Main RMSE | Low speed | Tail RMSE | Active fits | Min ratio |
|---|---:|---:|---:|---:|---:|
| Viscous | 0.262953 | 0.587369 | 0.646282 | 0 | 1 |
| Dry | 0.063973 | 0.113509 | 0.284286 | 15 | 0.04342 |
| Weakening | 0.008563 | 0.022273 | 0.096443 | 0 | 0.01381 |
| Passive table | 0.008160 | 0.023713 | 0.836240 | 0 | 0.07215 |
| Signed table | 0.008160 | 0.023713 | 0.836240 | 0 | 0.07215 |

The two tables agreed at the displayed precision. Both leveled off
above their final support point. The slightly smaller median main-grid
error of the tables did not carry over to the tail.

Calibration maxima ranged from 2.506 to 2.813 m/s. For each of the
four calibration runs per device, the centered speed uses positions
one tick before and after the centre, from centre 7 through the
penultimate tick. This gives 954 measurements per device and 15,264
across the panel. Counts of centered
measured absolute speeds in the nine registered bins were 1,195,
1,517, 1,639, 1,949, 2,169, 2,233, 2,162, 2,250 and 150. Only 397 of
15,360 latent target speeds exceeded their device maximum. This
occurred in eight C runs (176 samples) and ten D runs (221 samples).
No A or B latent target speed exceeded its device’s maximum absolute
calibration speed. Exceeding that maximum in C or D need not reach
the separate 1.1–1.5× evaluation grid.

All fitted laws met the coefficient-based passivity check, including
the unconstrained signed tables in this panel. There were no negative
power samples on the grids or replay steps. The largest absolute
discrete energy residual was below 1.66e−14 J. With zero drive the
[storage bound](greybox/docs/servo_friction.md) gives at most 0.371 m
for these starting histories. These checks do not prove stability
under arbitrary feedback or establish practical identifiability.

## Independent checks

Evidence: **numerically verified**. Two separate programs agreed on 76,800 pairs, and a verifier reproduced 19,153 scalar checks.

The [registration](registration.tsv) binds the source and the random draw. [Stage receipts](receipts.tsv)
record both independent fits before the plans were disclosed, both forecast
sets before the comparison, and numerical agreement before the single
scoring. The two paths agreed on 76,800 position and command pairs
at the primary coefficients. Each position at ticks 8–247 is paired
with the preceding applied force. The first is the known force at
tick 7. Only ticks 8–246 contribute new commands. Thus 320 trajectories
supply 76,800 pairs and 76,480 new simulated commands.

`summarize.py` checked the scored receipt,
chain, packet hashes, force grids, position and command errors,
separate implicit replay by bisection and all decision margins.
It reproduced 19,153 scalar checks and all 16 decisions. The full tables per run are not in this repository.
The training fixtures support the [two-solver rehearsal](test_interchange.jl)
without them. The device panel is used up.
