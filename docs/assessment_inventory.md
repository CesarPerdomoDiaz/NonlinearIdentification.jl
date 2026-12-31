# Recordings that are used up

A recording can be a fair test only once. When its result is known, every later choice could have been fitted to it. This page lists the recordings that this
project has used, so that nobody takes them for fresh evidence. Use other recordings to validate a model, best your own.

Evidence: **unresolved**. A list of what was read and what stays closed, not of claims. The linked pages give the results.

- **Used up:** the result is known. You may repeat it to check a program, but not choose or tune a method with it.
- **Regression only:** used during development. It may be used in tests of the software and says little about new recordings.
- **Closed:** do not open it for this package.

## Recordings of real equipment

Evidence: **unresolved**. A register. The times are forecast horizons, not results.

| Recording | What it was used for | Status |
|---|---|---|
| Silverbox, all excitations including the Schroeder record | [Benchmark](../benchmarks/README.md), [transfer](independent_transfer.md) | used up |
| Cascaded tanks, estimation and validation record | Benchmark, [20 s forecast](../examples/tank_forecast.jl) | used up |
| Wiener–Hammerstein benchmark | Benchmark | used up |
| EMPS servo axis, both records | Benchmark, [20 ms forecast](../examples/emps_forecast.jl) | used up |
| CubeSpec fine steering mirror, all three amplitudes | Benchmark, [change of amplitude](../examples/mirror_transfer.jl) | used up |
| F-16 ground vibration test, the eight training and six test recordings with multisines and sweeps | [Benchmark](../experiments/f16/README.md) | used up |
| The same archive, the three test recordings `SpecialOddMSine`, with a force from 1 to 60 Hz | [The same equations under another kind of force](../experiments/f16/other_force/README.md) | used up |
| The same archive, the other nine recordings per level of `SpecialOddMSine` | Only the names and sizes of the arrays were read | free for one new study with its own protocol, but its test needs other recordings than the three above |
| Series J gas furnace of Box and Jenkins | [27 s forecast](../examples/series_j.jl) | used up |
| Coupled electric drives, the two records with uniform input | [100 ms forecast](COUPLED_DRIVES.md) | used up |
| APMonitor temperature lab, two records | [12 s forecast](two_heater.md) | used up |
| TU/e pouch cell, identification and validation record | [4 s forecast](independent_transfer.md) | used up |
| TU/e pouch cell, drive cycle | Not used | closed |
| Oxford Brookes cells, Experiment I | [Forecast under a sustained load](../experiments/oxford/results.md) | used up |
| 279 battery cells of three laboratories, pulses at half charge | [Forecast and band](../experiments/cells/README.md) | used up |
| The same archive, everything else in it | Not used | closed |
| Kite flight of 8 October 2019, cycles 1 to 55 | [Flight study](../examples/kite/README.md), tests of the software | regression only |
| The same flight, cycles 56 to 87 | One frozen evaluation, [archived](../examples/kite/README.md) | closed |
| NEXTBMS battery cells | Stopped before any fit, because the clock of the first record failed the check | closed |
| Gas sensors of UCI archive 361 | Stopped before any fit, for the same reason | closed |

## Simulated studies

Every simulated study names its seeds. To repeat them checks the program and is no new evidence. Take new seeds for a new claim.

## What is still missing

- Recordings of other equipment than battery cells, from another laboratory **and** under an operating condition that the fit has not seen.
- Recordings under a controller with a documented reference, applied input, clock and independent restarts.
- Timing of a model on a target board, see [Time a model on its target device](device_timing.md).
