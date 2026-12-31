# Protocol: the F-16 vibration test

Written on 31 December 2026, before any test recording was opened and before the comparison below was run. It stays as it is. The outcome is in [README.md](README.md).

## Question

Can NonlinearIdentification.jl find an equation that simulates a real, public benchmark better than the published linear models and the published polynomial NARX model do?

## Data

- **System.** An F-16 on the ground, shaken under the right wing. Input: the measured force in N. Output: the acceleration at the shaker, sensor 1 of 3, in the unit of the provider. 400 readings per second.
- **Source.** J.P. Noël and M. Schoukens, *F-16 Aircraft Benchmark Based on Ground Vibration Test Data*, version 1, [doi.org/10.4121/12954911](https://doi.org/10.4121/12954911), CC BY-SA 4.0. The recordings are not copied into this repository.
- **Archive.** `F16GVT_Files.zip`, 148,455,295 bytes, MD5 `56708cabb01c39f24722d297a48891e8` as stated by the provider, SHA-256 `2278429b1f15f15448e6f101d395a5587d58ac23d32052fd42f8b33a894c0afa`.
- **Status.** The [inventory](../../docs/assessment_inventory.md) does not list it, and no study of this project has opened it before.
- **Training.** `FullMSine_Level1`, `3`, `5`, `7` and `SineSw_Level1`, `3`, `5`, `7`.
- **Test.** `FullMSine_Level2`, `4`, `6` and `SineSw_Level2`, `4`, `6`, each with `_Validation` in its name. This is the split of the [official toolbox](https://github.com/MaartenSchoukens/nonlinear_benchmarks/tree/f9fb3883086870a27b31917ccde1f78c95d53cb2). Like the toolbox we leave out the recordings `SpecialOddMSine`, for training and for testing.

The six test levels lie between the training levels. The provider writes that a single realization of the multisine was used, so the test asks for a new amplitude and not for a new kind of force.

## What was seen before this protocol

The names in the archive, the description by the provider, the published errors, and the training recordings. On the training recordings about 25 settings were tried by hand. They showed:

- Looking back in steps of 8 readings (20 ms) is much better than in steps of one.
- `downsample` looked better than single readings only as long as the error was taken on the means. At the full rate it was not. The error is therefore always taken at the full rate.
- `refine`, which fits the free run, helped equations with cubic products and not the long linear ones. Squares did not help.
- `ELS` did not settle in short trials.
- At levels 5 and 7 a part of the vibration, 0.2 to 0.3, lies above 25 Hz, where there is no force. No linear equation can produce it.

These trials shaped the candidates. The held-out errors of the comparison are thus a little too good. The test errors are not affected.

## Candidates

All equations have a linear part with 15, 20 or 30 steps of the acceleration and of the force, the force of the same instant included. To this `FROLS` adds 0, 10, 20 or 30 of the 56 cubic products of the last four steps of the acceleration and the force now and one step
ago. They are fitted to every 8th reading, with equal weight per reading or per recording, and each once as fitted and once after `refine`. Equations of 20 steps are also fitted to means of 8 readings, `downsample(d, 8)`. That makes 56 candidates. Fitted are
two steady periods of each multisine and all of each sweep. `select.jl` has the details.

**Noise terms.** `tune` compares linear and cubic equations with `elags` and `ELS` with plain linear ones, on means of two periods of the multisines, leaving out one level at a time. If a candidate with noise terms wins there, it joins the comparison below.

## Choice

The levels 3 and 5 are held out in turn, multisine and sweep together, since they lie between other training levels as the test levels do. The loss is the mean of the four errors, computed as in the test. The smallest loss wins, and the winner is fitted
again to all eight training recordings in the same way. If it fails on one of them, the next one takes its place. The best linear candidate is chosen in the same way as a companion.

## Score

One free run on each test recording at the full rate. The model gets all forces and the first 50 accelerations. Before the recording both are taken as zero, because the aircraft hung still. The error is the root of the mean square over all later readings, which is the measure of the
benchmark and of the toolbox. A run that leaves ±1000 has failed and counts as infinite. The test recordings are opened once, by `score.jl`, after the choice is committed. Nothing is changed afterwards. `verify.py` calculates the errors a second time without the package.

Compared with:

- **zero**, no vibration at all, and **the last value** of the 50 given ones,
- our **best linear** equation,
- the **published** errors of [Schoukens, Champneys, Beintema and Rogers (2026)](https://doi.org/10.1017/dce.2026.10067), Table 8:

| Model | F16 1 | F16 2 | F16 3 | F16 4 | F16 5 | F16 6 |
|:--|--:|--:|--:|--:|--:|--:|
| Linear state space, 20 states | 0.225 | 0.279 | 0.346 | 0.128 | 0.134 | 0.258 |
| Linear ARX | 0.289 | 0.494 | 0.634 | 0.177 | 0.297 | 0.404 |
| Polynomial NARX | 0.289 | 0.498 | 0.643 | 0.178 | 0.298 | 0.408 |

**Is it the same test?** The paper names neither the sensor nor the order of the tests. We assume the defaults of the toolbox: sensor 1, and the names in alphabetical order. To check this we fit the published linear ARX (1 lag of the acceleration, 13 of the force) to
all training recordings and score it too, with the force lags 1 to 13 and with 0 to 12. If neither comes within 5 % of the published ARX errors on all six tests, the comparison with published numbers is reported as unsafe.

## What counts as a success

The chosen equation is compared with each published model on the six tests.

1. **Against the linear models:** a smaller error than the linear state space model on all six tests.
2. **Against the polynomial NARX model:** a smaller error than that model on all six tests.

Both met is a success, one of them a partial success, none a failure. The number of tests won and every error are reported in any case, and also whether the cubic terms beat our own best linear equation.
