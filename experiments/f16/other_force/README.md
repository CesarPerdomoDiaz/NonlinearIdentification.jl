# The same F-16 equations under another kind of force

Evidence: **independent experimental validation**. Two frozen equations, scored once on three recordings that played no part in any fit or choice. One aircraft and one sensor.

**No, the equations do not hold.** The [first study](../README.md) found equations that simulate the vibration of an F-16 well while a shaker pushes with 2 to 15 Hz. Here the same shaker pushes with 1 to 60 Hz, and both equations do worse than a forecast of no vibration at all, on
all three recordings. The cubic one, the winner of the first study, runs away on two of them.

## Results

Evidence: **independent experimental validation**. Scored once, by the [protocol](PROTOCOL.md) that was published before the recordings were opened.

Root mean square error over 123 s, after a look at the first 50 of 49,152 readings, in the unit of the provider. Smaller is better.

| Test recording | Force (RMS) | No vibration | Last value | Our cubic equation | Our best linear equation |
|:--|--:|--:|--:|--:|--:|
| Level 1 | 12.2 N | **0.298** | 0.368 | 0.753 | 1.198 |
| Level 2 | 49.0 N | **1.114** | 1.653 | ran away | 4.851 |
| Level 3 | 97.0 N | **2.046** | 2.523 | ran away | 9.465 |

| Condition of the protocol | Cubic equation | Linear equation |
|:--|:--|:--|
| 1. Better than both simple forecasts on all three recordings | no, on 0 of 3 | no, on 0 of 3 |
| 2. It holds: also at most half the error of no vibration | no, 2.5 times that error at level 1 | no, 4.0 to 4.6 times that error |
| 3. The cubic terms still help on all three recordings | no, on 1 of 3 | |

Over the last two periods alone, where the vibration is steady, the errors are the same within 0.3 % and the answers do not change.

It is not the recordings. Under the same force the vibration of the second and the third period differs by only about 1 % of its size.

## Where the errors lie

Evidence: **independent experimental validation**. Descriptions that the protocol had named before, from the last two periods. They do not change the answer.

| Below 15 Hz, where the equations were fitted | Level 1 | Level 2 | Level 3 |
|:--|--:|--:|--:|
| Measured vibration, which is the error of no vibration | 0.126 | 0.434 | 0.829 |
| Error of the linear equation | 0.082 | 0.204 | 0.309 |
| Error of the cubic equation | 0.151 | ran away | ran away |

- **About 99 % of the squared error of the linear equation lies between 15 and 60 Hz.** The fit had no force there. Three quarters of the squared force of this test lie there.
- **Below 15 Hz the linear equation is still of some use.** Its error there is 0.37 to 0.65 times the vibration.
- **The cubic equation fails below 15 Hz too.** Its products mix the frequencies, so what goes wrong above 15 Hz also reaches the vibration below.

## Why

Evidence: **unresolved**. We looked at the [saved simulations](afterwards.txt) after the score. This explains the linear equation. For the cubic one it is a guess.

- **The linear equation has a resonance that nobody asked for.** At 24.3 Hz it answers a force 17 times as strongly as at 7.25 Hz, its strongest point below 15 Hz. About 95 % of its squared simulated vibration lies between 20 and 30 Hz. Without a force there, the fit could not
  notice.
- **The expected cause was a small one.** The protocol had warned that a step of 20 ms confuses 43 Hz with 7 Hz. That happens, but only 0.6 % of the squared simulated vibration lies between 35 and 48 Hz. The same confusion does repeat the resonance of 24.3 Hz at 25.7 Hz.
- **The cubic equation ran away within the first second**, after 0.6 s at level 2 and 0.3 s at level 3. We suspect that a similar resonance drives its products to values far from the training.

## What to take from it

Evidence: **unresolved**. Advice from one case.

- **Do not use these two equations with a force that reaches above 15 Hz.** Neither the errors of the first study nor a stable free run there warned of this failure.
- **Fit with a force that covers all frequencies of the later use.** An equation can have any behavior at frequencies that the training did not contain.
- **It does not show that NARX equations cannot describe this aircraft.** An equation fitted to such a force, with shorter steps, was not tried. The nine other recordings per level would allow it, in a new study with its own protocol.
- **Two things changed at once:** the kind of signal and its frequencies. The test does not say how the equations do with another signal below 15 Hz.

## Repeat it

Evidence: **numerically verified**. A second program without the package simulated both equations again. Its 24 errors differ by at most 1.9e-16 of their value, and the same two runs failed.

These three recordings are now [used up](../../../docs/assessment_inventory.md), so a repeat checks the programs and is no new evidence. With Julia 1.13 and Python 3.12, in this folder:

```sh
julia --project=.. -e 'using Pkg; Pkg.instantiate()'
julia --project=.. ../fetch.jl data
julia --project=.. score.jl data        # refuses to run while scores.csv exists, so delete that file in a copy
python -I verify.py data TOOLBOX        # writes description.csv
python -I afterwards.py
```

`TOOLBOX` is a folder with
[`error_metrics.py`](https://raw.githubusercontent.com/MaartenSchoukens/nonlinear_benchmarks/f9fb3883086870a27b31917ccde1f78c95d53cb2/nonlinear_benchmarks/error_metrics.py).

The order of the commits shows what was known when: `8bdc124` froze the equations, `66113e2` fixed the protocol, `5c29258` recorded the score.

## Source

Evidence: **implemented**. Reference and terms.

J.P. Noël and M. Schoukens, *F-16 Aircraft Benchmark Based on Ground Vibration Test Data*, [doi.org/10.4121/12954911](https://doi.org/10.4121/12954911), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No recording is included here. We simulated the acceleration
from the force and calculated errors.
