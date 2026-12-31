# Other tests

The examples in this manual are easy cases. This page lists what happened when we tried the package on recordings of real equipment, on simulated
systems and against a clock, successful or not. Read the rows that are close to your own case before you rely on the package. Each one links to
its study, with all numbers and limits.

All tests were made by this project. Nobody outside it has repeated one yet.

| Sign | Meaning |
|:-:|:--|
| ✅ | The equation did better than the simple forecasts beside it, or met the condition that was set before the test. |
| ➖ | It did so in one respect and not in another. |
| ❌ | It did worse than a simple forecast, or missed the condition. |

## Recordings of real equipment

The "last value" is the simplest forecast of all: the sensor will show what it shows now.

| | System and question | What happened | Evidence |
|:-:|:--|:--|:--|
| ✅ | Voltage of [279 battery cells](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/experiments/cells/README.md) from three laboratories, 10 s ahead | On 140 new cells the mean error was 2.54 mV, against 39.09 mV for the last value and 11.16 mV for a fitted resistance. In another laboratory the equation was better on average too. At 45 °C the resistance was better at half of the offsets. | independent experimental validation |
| ❌ | A 90 % band around the same forecast | It covered 114 of 140 new cells, too few to show even 80 %. In the other laboratory it covered 1 of 54 cells at the same temperature and none at two others. | independent experimental validation |
| ❌ | Battery voltage [under a sustained load](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/experiments/oxford/results.md), 1 s ahead, three new cells | The equation came from a fast drive. Its error was 235 to 278 mV, against 9 to 11 mV for the last value. It lost all 12 comparisons. | independent experimental validation |
| ❌ | Voltage of a [pouch cell](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/independent_transfer.md#battery-results), 4 s ahead | 22.4 and 22.6 mV for two equations, 21.6 mV for the last value. One cell. | independent experimental validation |
| ✅ | [Silverbox](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/independent_transfer.md#numerical-replay-of-the-locked-record), an electronic oscillator, with a new excitation | 35.4 mV, against 105.6 mV for the last value. A cubic term did not help. The circuit was the same. | independent experimental validation |
| ➖ | Speed of [two coupled drives](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/COUPLED_DRIVES.md#results-and-a-follow-up-on-excitation), 0.1 s ahead | Errors of 0.128 and 0.137, against 0.372 and 0.554 for the last value. At low input the average offset was larger. The test used later samples of the fitted recordings. | unresolved |
| ✅ | Level of [two water tanks](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/examples/tank_forecast.jl), 20 s ahead | 0.213 V, against 0.466 V for the last value. A linear equation was enough. Earlier studies had used these recordings. | unresolved |
| ➖ | Position of a [servo axis](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/examples/emps_forecast.jl) (EMPS), 20 ms ahead | 0.086 mm, against 0.124 mm for constant speed and 1.76 mm for the last value. The largest errors were larger than those of constant speed. Earlier studies had used these recordings. | unresolved |
| ✅ | Temperature beside [two heaters](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/two_heater.md#replay-and-evidence), 12 s ahead | 0.53 °C, against 0.91 °C for the last value. A squared term made the typical error a little smaller and the largest errors bigger. | unresolved |
| ➖ | CO₂ of a [gas furnace](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/examples/series_j.jl), 27 s ahead | 1.23 percentage points, against 1.92 for the last value. The average offset was larger, and the error was more than three times that on the training part. | unresolved |
| ✅ | A [steering mirror](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/examples/mirror_transfer.jl) at two and three times the amplitude, four samples ahead | 1.42 against 5.02 µm and 2.13 against 7.46 µm for the last value. The mirror was the same, and earlier studies had used these recordings. | unresolved |
| ❌ | [Five public benchmark systems](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/benchmarks/reference/JULIA.md), simulated without a look at the sensor | With short lags fixed in advance, published linear models beat the selected equations in all nine tests. Simpler equations were often better than the selected ones, and one cubic equation diverged. | unresolved |
| ➖ | Vibration of an [F-16 on the ground](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/experiments/f16/README.md), a public benchmark, simulated from the force alone | The search chose a cubic equation with 81 terms. Its error was smaller than the published ones of linear models and a polynomial NARX model on all six tests, 0.10 to 0.32 against 0.13 to 0.35 for the best linear one. But our refit of a published model missed its errors by 5 to 11 %, and we had allowed 5 %, so the comparison is not safe. The tests change the strength of the force, not its kind. | unresolved |
| ❌ | The same [F-16 equations under another kind of force](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/experiments/f16/other_force/README.md), 1 to 60 Hz instead of 2 to 15 Hz | They failed on all three recordings. The cubic equation had an error of 0.75 against 0.30 for no vibration at all, and ran away on the other two. The linear one was 4.0 to 4.6 times as far off as no vibration. It has a strong resonance at 24 Hz that the training could not reveal, because it had no force there. | independent experimental validation |
| ➖ | How a [kite turns](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/examples/kite/README.md), from steering and airspeed, on one flight | An equation with eight terms had an error 5.6 % below that of a linear one that scales with the speed. An equation that feeds back its own output was as good one step ahead, but alone its error rose from 0.16 to 0.40 rad/s. | unresolved |

Two more studies stopped before any fit, because their recordings failed the checks of the clock that were set beforehand. One had battery cells
of the NEXTBMS project, the other an array of gas sensors. They say nothing about the package. [The inventory](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/assessment_inventory.md) lists which
recordings are used up and cannot serve as a new test.

*Flight data:* M. Schelbergen et al., TU Delft and [Kitepower B.V.](https://thekitepower.com/), [8 October 2019](https://doi.org/10.4121/19376174),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study derives a heading rate and compares model simulations. This historical V3 setup
predates current commercial systems. See [credits and transformations](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/examples/kite/ATTRIBUTION.md).

## Simulated systems

Here the truth is known, so a study can count how often a method is right. It cannot show that a real machine behaves in the same way.

| | System and question | What happened | Evidence |
|:-:|:--|:--|:--|
| ✅ | [Actuators that saturate](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/experiments/latent/results.md), 20 devices | With the saturation in the equation the error was smaller than with a linear one on all 20. A structured state model did better still. On the same devices without saturation the linear equation won every time. | synthetic evidence |
| ✅ | [Friction of a servo](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/experiments/servo/results.md) after a change of the controller, 16 devices | 13 met the joint condition, and 12 were needed. The friction law predicted the position better than plain friction, with a median error of 0.27 against 1.95 mm, but beat a flexible table on only 8 of 16. | synthetic evidence |
| ✅ | [One band for two forecast horizons](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/partial_results.md) | It covered 924 of 1,024 new machines, 90.2 %. Two separate bands covered both horizons on only 843, 82.3 %. | synthetic evidence |
| ➖ | [A test of an equation inside a control loop](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/closed_loop_evidence.md) | With 6,000 samples it noticed a wrong coefficient behind a slow actuator in at most 126 of 512 cases. [With 36,000 samples](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/slow_actuator_results.md) it did in 1,992 of 2,048, for a pole of 0.98 but not for 0.99. | synthetic evidence |
| ➖ | [Standard errors of a fit with a noise model](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/innovations.md#how-well-are-the-coefficients-determined), 57 kinds of records | Intervals of 95 % held the true value of the process in 92.5 to 97.0 % of the fits that have them, also in control loops, after gaps and in many short runs. In three single short experiments, a step, a ramp and a cold start, it was 88.8 to 93.4 %. With many records and an input that repeats itself, or a controller that remembers, they fail. A warning says so, but it often misses a PI controller. | synthetic evidence |
| ✅ | [Terms that rounding cannot tell apart](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/equations.md#how-often-is-an-open-rank-missed) | A fit never kept such terms without a warning, in 0 of 5,508 designs. The price is warnings without need, and a function of your own that loses digits can still hide such a case. | synthetic evidence |

## Against a clock

| | System and question | What happened | Evidence |
|:-:|:--|:--|:--|
| ❌ | [A live fit with a sample every millisecond](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/paced_windows.md) on a Windows PC | Of 46,340 forecasts 3,277 came after the moment that they predicted. No target board was measured, so we make no claim about real time. | implemented |

## What the levels mean

Every page of this manual and every row above has one of five levels. They say what kind of check stands behind a statement, not how important it is.

| Level | Meaning | It does not mean |
|:--|:--|:--|
| **implemented** | The code does this, and tests exercise it. | That the method suits your data. |
| **numerically verified** | The result was compared with an exact or independently written calculation. | That the model describes a real system. |
| **synthetic evidence** | A simulation with known truth supports it. | That a real machine behaves in the same way. |
| **independent experimental validation** | It was scored on recordings of a real system that played no part in the fit or in any choice. | That it holds for other equipment. |
| **unresolved** | The evidence is missing or too weak to decide. | That the statement is false. |

## Where the studies are

The programs, protocols and results of all studies are on the branch
[`research`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/tree/research), frozen together with the version of the package that they used. The branch `main` holds only
the package. [An inventory](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/assessment_inventory.md) lists which recordings are used up and cannot
serve as a new test.

## Add your own

A result from your hardware helps more than another simulation, also if the model lost.
[This form](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/issues/new?template=validation.md) takes the report. Decide three things before you look at the results:
which runs are held back, which simple forecast you compare with, and what counts as a success.

!!! details "How well is this tested? (unresolved)"
    This is the level of the page as a whole. Every row of the tables has its own.
