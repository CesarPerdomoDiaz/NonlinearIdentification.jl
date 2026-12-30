# Independent replay of assignment dependence

The first Julia assessment used the [protocol](assignment_dependence.md)
at `319cecf`. Seed 20270211 is spent. The independent
[Node implementation](../examples/assignment_dependence.js)
reconstructed the development fit and all 256 paired panels before the
first Julia report was inspected. This checks the same synthetic draws.
There are 256 independent panels per arm, even though each panel has
four resets, 392 diagnostic origins and 20 rotations.

Evidence: **numerically verified**. A second implementation reconstructed all 256 panels from the same synthetic draws.

## What changed when the reference influenced the sensor

Evidence: **synthetic evidence**. 256 simulated panels per arm, with a fast plant, independent resets and a stationary sensor.

Each entry gives true-vector rejections out of 256 with a marginal 95%
Wilson interval in percent. Only clean scores have a valid null screen.
S is the signed full-record projection and Q its square. The targeted
scores use the known intervention phase. D pairs centered squared
reference with signed residual, L uses linear reference and H uses
centered squared residual with centered squared reference. The superscript
squares the pooled moment.

| Score | Clean | Negative | Positive |
| --- | ---: | ---: | ---: |
| S | 15 (3.58–9.44) | 83 (26.98–38.38) | 1 (0.07–2.18) |
| Q | 13 (2.99–8.49) | 53 (16.19–26.08) | 41 (12.03–21.01) |
| D | 12 (2.70–8.01) | 256 (98.52–100.00) | 0 (0.00–1.48) |
| D² | 17 (4.19–10.38) | 256 (98.52–100.00) | 256 (98.52–100.00) |
| L² | 12 (2.70–8.01) | 5 (0.84–4.49) | 7 (1.33–5.54) |
| H² | 17 (4.19–10.38) | 10 (2.14–7.04) | 18 (4.49–10.84) |

All six clean rates met the 2–8% empirical screen. Their upper interval
endpoints exceed 8%. At the clean +0.2 departure S and Q both rejected
231/256 (90.23%, 85.98–93.30%), above the 80% target. Their paired change,
SE and discordance were all zero there. They disagreed on 14 clean
true-vector decisions. The intervention arms break assignment independence.
Their rejections cannot establish size or structural power.

The table gives mean moments at the observed assignment with panel SEs in
parentheses. All nine specified target comparisons were within four SE.
D had predicted means 0, +0.30477 and −0.30477. S had no prespecified
mean target.

| Moment | Clean | Negative | Positive |
| --- | ---: | ---: | ---: |
| S | 0.11330 (0.09788) | 1.39193 (0.09935) | −1.13681 (0.10074) |
| D | −0.00011 (0.00259) | 0.30490 (0.00249) | −0.30361 (0.00246) |
| L | 0.00067 (0.00187) | −0.00173 (0.00186) | 0.00300 (0.00180) |
| H | 0.00229 (0.00255) | 0.00286 (0.00249) | 0.00216 (0.00263) |

## Paired decisions

Evidence: **synthetic evidence**. The same 256 simulated panels, compared panel by panel.

Entries give the change in percentage points, paired SE in parentheses
and the number of discordant panel decisions. The first table compares
scores at the true vector within each arm.

| Score difference | Clean | Negative | Positive |
| --- | ---: | ---: | ---: |
| Q−S | −0.78 (1.46) / 14 | −11.72 (2.09) / 32 | 15.63 (2.34) / 42 |
| D²−D | 1.95 (1.29) / 11 | 0.00 (0.00) / 0 | 100.00 (0.00) / 256 |
| D²−L² | 1.95 (2.03) / 27 | 98.05 (0.87) / 251 | 97.27 (1.02) / 249 |
| D²−H² | 0.00 (2.14) / 30 | 96.09 (1.21) / 246 | 92.97 (1.60) / 238 |

The next table subtracts clean decisions from intervention decisions
at the true vector, keeping the score fixed.

| Score | Negative − clean | Positive − clean |
| --- | ---: | ---: |
| S | 26.56 (2.82) / 70 | −5.47 (1.42) / 14 |
| Q | 15.63 (2.59) / 50 | 10.94 (2.44) / 42 |
| D | 95.31 (1.32) / 244 | −4.69 (1.32) / 12 |
| D² | 93.36 (1.56) / 239 | 93.36 (1.56) / 239 |
| L² | −2.73 (1.51) / 15 | −1.95 (1.70) / 19 |
| H² | −2.73 (1.51) / 15 | 0.39 (1.30) / 11 |

Equal counts can conceal different decisions. For instance, D² and H²
each rejected 17 clean panels but disagreed on 30. A zero empirical SE
when all paired differences coincide does not imply zero population
uncertainty. Q has the same marginal law under the two interventions by
sign symmetry. The observed 53 and 41 rejections need not match because
the paired original innovations were held fixed. There was no selection
across scores or multiplicity claim.

## Implications for identification

Evidence: **synthetic evidence**. One known lag and one sign mechanism in simulation. Transfer to physical equipment needs separate evidence.

* Record how the reference was generated, what the controller saw, and
  when the measured actuator and sensor samples became available. Check
  that the proposed reassignment preserves the actual holds, prefixes,
  blocks and resets. Also check how reference generation could share
  disturbances with the sensor. Here both marginal processes are preserved
  even as the assignment loses independence from the structural residual.
* A small linear moment can miss dependence on assignment magnitude.
  The positive intervention also made the one-sided D test reject zero
  times. D² caught both directions here. Squaring each residual first
  lost that signal. A failed check calls for investigating the assignment,
  timing and structural equation. Passing one cannot certify exogeneity.
* The 256/256 D² results exploit a known lag and a specific sign mechanism.
  These experiments do not establish sensitivity at an unknown phase, to
  weaker coupling, or under a different controller. A prospective timing
  study could compare a phase chosen on a separate pilot with a maximum
  recomputed inside every rotation. Freezing the largest observed score
  after looking at the test record would change the null comparison.
* These are fixed-vector checks on the fast, reset, stationary-sensor
  design. The [slow-pole design](paired_studies.md) reached at most 126/512
  detections in the earlier ablation. That is far below the target of 80 %, so the
  slow actuator stays unsupported. Use the measured applied input.
  Substituting the requested input can miss actuator dynamics. Estimating
  nuisance coefficients on the tested record and transferring the test
  to physical equipment still need separate evidence.

## Numerical verification

Evidence: **numerically verified**. Node and Julia agreed on 102,400 scores within tolerance and on all 5,120 decisions.

The Node path uses SplitMix64 and a centered least-squares fit for the
constant-weight cell 7 pilot at seed 20270130. The Julia path uses pooled
QR. The maximum absolute pilot coefficient difference was 1.74e−15. Each
first-panel reconstruction checked 400 scores and 20 decisions.
Maximum internal absolute score differences were 1.315e−13 in Julia and
2.842e−13 in Node (rounded).

The original log contained summary values. Recomputing the frozen scores
with Julia 1.13.5 reproduced that summary exactly. All 102,400 Node scores
agreed with that recomputation within the original tolerance. The maximum absolute
difference was 1.9185e−12 (rounded). Dividing each difference by one plus
the absolute Julia score gave a maximum below 4.70e−14. All 5,120 decisions,
20 rejection counts, 25 discordances, changes, gates and diagnostic flags
agreed. Across the 3,072 panel-level identity moments, the maximum
difference was below 5.29e−14. The maximum differences over the 12 means,
40 Wilson endpoints and 25 paired SEs were respectively below 2.23e−15,
1.12e−16 and 3.47e−18.

The blind Node 24.16.0 report, formatted with two-space JSON indentation
and a final LF, had SHA-256
`98622a3a8f2f2d18a6d02e432caf555b09d836baf73d49f5981d59f082ea632b`.
The original Julia log had SHA-256
`dbf215bdb85023c4e2321e58b069dd799ffb67ff639885a093ffc9e88677594d`.
Hashes identify those particular artifacts. Compare scores numerically
on other runtimes.

Run from the package root with one Julia and one OpenBLAS thread.
The first command uses fixtures and development data only. The second
runs the [cross-language check](../examples/check_assignment_dependence.jl)
on the spent panels and prints the complete summary. Set `NODE` to
override the Node executable.

```sh
node examples/test_assignment_dependence.js
julia --startup-file=no --project=. -O1 examples/check_assignment_dependence.jl --replay
```
