# Protocol: the same equations under another kind of force

Written on 31 December 2026, before any recording named `SpecialOddMSine` was read. It stays as it is. The outcome is in [README.md](README.md).

## Question

The [first study](../README.md) fitted equations to an F-16 that shakes on the ground. Their tests used nearly the same force signal as the training, at another strength. Do the same equations, without any change, also simulate the vibration under another kind of force?

## Equations

`models/chosen.toml`, cubic with 81 terms, and `models/best_linear.toml`. They are frozen since commit `8bdc124`, and `score.jl` compares them with the SHA-256 in `choice.toml` before it opens a new recording. Nothing is fitted, tuned or chosen in this study.

## Data

- **Source.** The archive of the first study, `F16GVT_Files.zip`, SHA-256 `2278429b1f15f15448e6f101d395a5587d58ac23d32052fd42f8b33a894c0afa`. J.P. Noël and M. Schoukens, [doi.org/10.4121/12954911](https://doi.org/10.4121/12954911), CC BY-SA 4.0.
- **Test recordings.** `F16Data_SpecialOddMSine_Level1_Validation`, `Level2_Validation` and `Level3_Validation`. Input: the measured force in N. Output: the acceleration at the shaker, sensor 1 of 3.
- **The force**, as the provider describes it. A sum of sines at odd multiples of the base frequency from 1 to 60 Hz, a part of them left out at random. Its strength is 12.2, 49.0 and 97.1 N (RMS), about the range of the training multisines, 12.4 to 97.8 N. Those
  stayed between 2 and 15 Hz.
- **Length.** Three periods of 16,384 readings, 400 per second, 123 s in total. Only the last two periods are in steady state. The provider recorded 200 readings per second and calculated the others in between, one period at a time.
- **Not used.** The nine other realizations per level, in the files without `_Validation`, stay unread.

## What was seen before this protocol

The first study with all its results, the names in the archive, the provider's description and script `checkData.m`, and the names and sizes of the arrays in the three `SpecialOddMSine` files without `_Validation`. None of their readings was looked at.

The programs were tried on a made-up archive with the same layout, a force from 1 to 60 Hz and a simple invented vibration. There both equations did far worse than no vibration, and the cubic one ran away at levels 2 and 3. That says nothing about the aircraft, but it fits the expectation below.

## Expectation

**A failure is plausible.** The equations look back in steps of 20 ms and were fitted to forces below 15 Hz.

- Such an equation cannot tell a frequency f from 50 Hz − f. It answers a force at 43 Hz as strongly as one at 7 Hz, where the aircraft has a resonance. The first study could not notice, because it had no force there.
- The fit says nothing about resonances of the aircraft between 15 and 60 Hz.
- The cubic products get larger or other values than in the training, so the free run may leave every bound.

## Score

One free run on each test recording at the full rate, exactly as in the first study. The equation gets all forces and the first 50 accelerations, and both are taken as zero before the recording. A run that leaves ±1000 has failed and counts as infinite.

- **The error that counts** is the root of the mean square over all readings after the 50 given ones.
- **Beside it** stands the same error over the last two periods. Whether the aircraft hung still before the first period is not documented, and the first period contains a transient that the provider's calculation did not allow for. If the two errors lead to different answers below, the
  page says so, and the first one counts.

The simple forecasts are **no vibration** and **the last value** of the 50 given ones. We know of no published errors for these three recordings, so there is no comparison with other models.

`score.jl` opens the recordings once, after this protocol is published. First it repeats two errors of the first study, to show that the equations are read and run as they were then. If a recording has another layout, another rate or gaps, the study stops and says so.

## What counts as a success

For each of the two equations:

1. **Better than nothing:** a smaller error than both simple forecasts on all three recordings.
2. **It holds:** condition 1, and an error of at most half of that of no vibration on all three recordings. In the first study this ratio was 0.21 to 0.24 for the cubic equation and 0.22 to 0.50 for the linear one. Half is thus twice the worst value of the cubic equation, and
   the worst value of the linear one.

The answer to the question is that of the cubic equation: **yes** if it meets condition 2, **partly** if it meets only condition 1, **no** otherwise. The linear one is reported in the same way.

3. **Do the cubic terms still help?** Yes, if the cubic equation has the smaller error on all three recordings.

Every error is reported in any case. Afterwards nothing is refitted or scored in another way in this study.

## Descriptions

They explain the result and cannot change the answer. `verify.py` calculates them on the last two periods:

- the force, the vibration and the errors below 15 Hz, from 15 to 60 Hz and above 60 Hz,
- how much the vibration changes from the second to the third period, under the same force.

`verify.py` also simulates both equations again without the package and calculates all errors a second time. The two programs may differ by 1e-9 of an error.
