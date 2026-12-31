# The vibration of an F-16, a public benchmark

Evidence: **unresolved**. The equation was scored once on recordings that played no part in any choice. The comparison with published errors is unsafe, because a check of it missed its limit.

An F-16 stands on the ground, and a shaker under the right wing makes it vibrate. The payload at the wing tip sits loosely in its rail, which makes the vibration nonlinear. From the force alone, an equation has to simulate the acceleration at the shaker
over minutes, after a look at the first 50 of up to 108,477 readings.

This is the first public benchmark on which a search chose lags, terms and `refine` together. In the [earlier study](../../benchmarks/reference/JULIA.md) with short, fixed lags, published linear models won all nine tests.

## Results

Evidence: **independent experimental validation**. For our two equations and no vibration, scored once on recordings that had no say in the choice. The published columns were copied, and the next section says why the comparison with them is unsafe.

Root mean square error on the six test recordings, in the unit of the provider. Smaller is better.

| Test recording | No vibration | Our cubic equation | Our best linear equation | Published linear state space | Published linear ARX | Published polynomial NARX |
|:--|--:|--:|--:|--:|--:|--:|
| Multisine, level 2 | 0.452 | **0.096** | 0.225 | 0.225 | 0.289 | 0.289 |
| Multisine, level 4 | 0.983 | **0.218** | 0.276 | 0.279 | 0.494 | 0.498 |
| Multisine, level 6 | 1.340 | **0.321** | 0.348 | 0.346 | 0.634 | 0.643 |
| Sweep, level 2 | 0.263 | **0.062** | 0.126 | 0.128 | 0.177 | 0.178 |
| Sweep, level 4 | 0.619 | **0.129** | 0.137 | 0.134 | 0.297 | 0.298 |
| Sweep, level 6 | 0.935 | **0.218** | 0.273 | 0.258 | 0.404 | 0.408 |

The last value of the 50 given readings was no better than no vibration on any test.

## Is it better than the published models?

Evidence: **unresolved**. The check of the comparison missed its limit.

What the [protocol](PROTOCOL.md) had fixed before:

| Condition | Result | Met |
|:--|:--|:-:|
| 1. Smaller error than the published linear state space model on all six tests | 6 of 6 | yes |
| 2. Smaller error than the published polynomial NARX model on all six tests | 6 of 6 | yes |
| Check: the published linear ARX, fitted by us, comes within 5 % of its published errors on all six tests | ours are 5 to 11 % larger, 13 % with the other lags of the force | **no** |

**So the numbers are better on all six tests, but by our own rule the comparison with the published ones is unsafe.** The two were perhaps not calculated in the same way. We do not know where the 5 to 11 % come from. The margin over the linear state space model is 57 % and
52 % at level 2, 22 % and 4 % at level 4, and 7 % and 16 % at level 6. The one of 4 % and the one of 7 % are smaller than the mismatch, the others are larger. Our refit has the larger errors. If the same cause acted on the chosen equation, it would count against it, but that is a guess.

## What the equation looks like

Evidence: **implemented**. A description of the [saved model](models/chosen.toml).

It has 81 terms: 30 steps of the acceleration, 31 of the force, and 20 cubic products. A step is 8 readings, 20 ms, so it looks back 0.6 s. That is not a short equation, and nobody should read physics out of its coefficients. The aircraft has about ten resonances between 2 and 15 Hz.

## What it shows and what not

Evidence: **unresolved**. Observations from one aircraft and one sensor.

- **The cubic terms were worth it.** They beat our best linear equation on all six tests, by a half at level 2 and by 6 to 21 % at higher levels.
- **It is a test of a new strength, not of a new kind of force.** The forces of the multisine tests are nearly copies of training forces at another size, with correlations of 0.999 and more at levels 2 and 4 and 0.989 at level 6. The published models had the same advantage.
  With a force up to 60 Hz it [fails](other_force/README.md), as a later study showed. How it does with another sensor or another aircraft is unknown.
- **At high levels much is missing.** At level 6 the error is a quarter of the vibration. A part of it lies above 25 Hz and comes from the loose rail. A smooth polynomial suits such a hit badly, as the provider says too.
- **Better results may exist.** The six errors are also below those of all neural networks in the same table, but the authors of the table point to better results in the literature. We did not collect them.

## What helped, on the training recordings

Evidence: **unresolved**. Held-out errors at the levels 3 and 5 of the training recordings, after about 25 trials by hand on the same recordings.

| Choice | Mean error on held-out levels |
|:--|:--|
| 15, 20 or 30 steps, linear, best of each | 0.246, 0.239, 0.241 |
| 15, 20 or 30 steps, with cubic products and `refine`, best of each | 0.222, 0.216, 0.189 |
| The winner without `refine` | 0.245 |
| The winner with equal weight for each reading and not for each recording | 0.223 |

- **`refine` made the difference.** Without it the cubic products hardly helped, and in many cases they did harm.
- **Longer lags might still be better.** The winner has the longest lags in the list. The list was fixed, so we did not extend it.
- **`downsample` did not win.** Means of 8 readings looked much better as long as the error was taken on the means as well. The benchmark counts single readings, and there the two were equal within 0.005 after `refine`. The best linear equation came from means, the best cubic one from single readings.
- **`elags` with `ELS` did not win.** With 4 or 8 lags noise terms made linear equations better, 0.368 to 0.337 with 8 lags. Plain equations with 15 or 20 lags did much better, 0.267 and 0.261. Noise terms with so many lags were not tried, because the fits take too long.
  These four numbers are errors on means and cannot be compared with the table.

The files `candidates_rows.csv`, `candidates_records.csv` and `candidates_noise.csv` have every candidate. The 56 of the main comparison took 82 minutes of computing on a busy desktop computer.

## Looked at afterwards

Evidence: **unresolved**. These calculations opened the test recordings again, after the score. They changed neither the choice nor the score.

Could the published errors belong to another sensor? Hardly: with sensors 2 and 3 our ARX is 101 to 126 % off, with sensor 1 it is 5 to 11 %. Fitted to the sweeps alone it is 3 to 7 % off, to the multisines alone 6 to 15 %. So a part of the mismatch may come from the choice of
training samples, but we found no setting that reproduces the published numbers. [All numbers](afterwards.txt).

## Repeat it

Evidence: **numerically verified**. A second program without the package, with the error function of the official toolbox, gave the same 36 errors with a relative difference of at most 2.1e-16. It shares the saved simulations with the first.

A repeat checks the programs and is no new evidence, since these recordings are now [used up](../../docs/assessment_inventory.md). With Julia 1.13, in this folder:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # installs the version of the package that was used
julia --project=. fetch.jl data
julia --project=. select.jl data rows                 # these three can run side by side
julia --project=. select.jl data records
julia --project=. select.jl data noise
```

`select.jl data choose` and `score.jl data` refuse to run while `choice.toml` and `scores.csv` exist. Delete them in a copy to repeat these steps, then run `python -I verify.py data TOOLBOX`, where `TOOLBOX` is a folder with
[`error_metrics.py`](https://raw.githubusercontent.com/MaartenSchoukens/nonlinear_benchmarks/f9fb3883086870a27b31917ccde1f78c95d53cb2/nonlinear_benchmarks/error_metrics.py).

The order of the commits shows what was known when: `96d6a1e` fixed the protocol, `8bdc124` the choice, `649a68a` recorded the score.

## Sources

Evidence: **implemented**. References and terms.

- **Recordings:** J.P. Noël and M. Schoukens, *F-16 Aircraft Benchmark Based on Ground Vibration Test Data*, [doi.org/10.4121/12954911](https://doi.org/10.4121/12954911), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No recording is included here. We thinned them, fitted equations and calculated errors.
- **Published errors:** M. Schoukens, M.D. Champneys, G.I. Beintema and T.J. Rogers, *Benchmarking for nonlinear system identification*, Data-Centric Engineering 7 (2026), [doi.org/10.1017/dce.2026.10067](https://doi.org/10.1017/dce.2026.10067), Table 8. The numbers were copied and not calculated again.
