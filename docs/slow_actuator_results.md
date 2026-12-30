# The slow actuator is testable in simulation with a longer design

**In simulation, with 24 windows, holds of 60 or 75 samples and 199 reassignments,
the test rejects an equation whose quadratic coefficient is 0.2 too large, behind an
actuator with pole 0.98.** The simulated plant has 0.08 and the wrong equation 0.28.
It rejected the wrong equation in 97.3% of panels with a stationary sensor and in
100% with a changing one, and the true equation in 5.5% and 4.3%. Both sensor
cases pass both gates of the [protocol](slow_actuator_protocol.md).

Evidence: **synthetic evidence**. The panels are simulated, and the tester
knows the applied actuator signal without error, every other coefficient and the
plant law behind the predictor. Nothing here is a test of physical equipment.

## Registered result

Evidence: **synthetic evidence**. 2,048 simulated panels per case, counted by two programs.

One run on 23 December 2026 at commit `6da022d`. 2,048 panels per case, 36,000
samples per panel. Brackets are 95% Wilson intervals.

| Sensor | True equation rejected | Gate 2–8% | Wrong equation rejected | Gate ≥ 80% |
| --- | ---: | --- | ---: | --- |
| Stationary | 112 (5.47% [4.56, 6.54]) | pass | 1,992 (97.27% [96.47, 97.89]) | pass |
| Changing | 88 (4.30% [3.50, 5.26]) | pass | 2,048 (100% [99.81, 100]) | pass |

The first gate checks the software and the draws, because the test is exact by
construction. The two programs were written separately, the second from
the protocol with an agreed output format, and they agree on all 14 counts and all 14 rank sums:
[Julia](results/slow_actuator_julia.csv), [NumPy](results/slow_actuator_python.csv).

## Sensitivity, without a gate

Evidence: **synthetic evidence**. 512 simulated panels per row.

512 panels each with a stationary sensor. The test keeps assuming pole 0.98. Each
row changes one setting. Joint changes were not tested.

| Change from the registered case | Wrong equation rejected |
| --- | ---: |
| Pole 0.97 | 508 (99.2% [98.0, 99.7]) |
| Wrong equation 0.15 too large instead of 0.2 | 457 (89.3% [86.3, 91.7]) |
| Sensor noise 25% larger | 447 (87.3% [84.1, 89.9]) |
| Noise correlation 0.9 instead of 0.8 | 435 (85.0% [81.6, 87.8]) |
| Pole 0.99 | **316 (61.7% [57.4, 65.8])** |

**A pole of 0.99 is not supported at this budget.** The study does not say where
between 0.98 and 0.99 the detection rate falls below 80%. The true equation was rejected
in 22 to 32 of 512 panels in these rows.

## What this changes, and what it does not

Evidence: **synthetic evidence**. It holds for the simulated plant only.

- The earlier finding stands. With 6,000 samples and holds of 12 or 15 samples no
  score reached 80%, and the best detected 126 of 512.
- The design changed in several ways at once, so the study does not say whether
  the holds, the amount of data or the number of reassignments matters most.
- 36,000 samples are 24 separate records that start at rest. The 512 pilot windows
  that fix the predictor come on top. They are simulated from the known law.
- The test looks only for a coefficient that is too large. It does not see a plant
  with more curvature than the candidate: a second simulator had a plant with 0.28 and
  tested 0.08, and none of 256 panels rejected it
  ([script](../examples/slow_actuator_direction.py), `plant_plus`). A rejection says that something in
  the candidate, the log or the assignment is wrong, not which.

## Reproduction

Evidence: **implemented**. The run times are those of one computer.

The draws are spent. A new run is a replay, not new evidence. The scripts that
planned the size of the study, and the probes quoted in the
protocol, are not part of this repository. The authors and the reviewer that the protocol names are [steps inside this project](EVIDENCE.md). Both programs keep the hashes fixed before the run, so their headers
still say that the second was written from the protocol alone.

```sh
julia --startup-file=no --threads=4 examples/slow_actuator.jl run
python examples/slow_actuator.py run
```

About half a minute and four minutes on a Ryzen 5 5500. `check`
uses the software seed and takes seconds. [slow_actuator_run.toml](slow_actuator_run.toml) holds the
hashes and versions fixed before the run.
