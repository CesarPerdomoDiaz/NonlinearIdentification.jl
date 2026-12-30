# From samples to a dynamical model

Suppose an actuator draws a repeatable pressure trace on one test stand.
You want to change the drive and predict the next trace. What makes that
a system identification problem? The next pressure depends on the state
left by earlier commands. Two samples at the same voltage can sit on
opposite sides of a turn. A static response curve averages those states
together.

A dynamical model makes that memory explicit. It also makes an assumption
about what you will know at the time you use it. Decide on that use before
looking at a fit. The [bench example](five_minutes.md) is a short
experiment you can run while reading this page.

Evidence: **implemented**. This page explains ideas and the functions that apply them. It reports no measured result.

## First choose a question

| Decision | Available information | Quantity to evaluate |
|:--|:--|:--|
| Raise an alarm now | History through the previous sample and the commands delivered by then | One-step prediction error and false alarms on new runs |
| Order material half a second ahead | History at the order time and any schedule already issued | Forecast error at the delivery lead, including missed forecasts |
| Try a different command sequence | Initial state or output history and a proposed sequence | Free response on a new experiment with that sequence |
| Estimate a physical coefficient | A justified equation, sufficient excitation and a defensible disturbance model | Parameter recovery, sensitivity and independent physical checks |

A replay can answer the third question conditionally on recorded inputs.
It cannot establish that the sequence was knowable in advance. With a
feedback controller the sequence would itself usually change under a
different response. Testing a new control law requires a closed-loop
model, constraints and separate safety analysis.

## Describe the experiment

Write `Ts` for the time between samples. Store one uninterrupted run in
an [`Experiment`](records.md), with channels in rows and time in columns.
Channel names, signs and units matter. A voltage request, a clipped
command and a measured valve opening describe different points in an
actuation chain. Pick the one that matches the question and record its
delay.

Before splitting the data, identify physical units, operating settings,
replicates and gaps. Separate the **final assessment units** now. Keep
fragments, repeated runs and channels from the same unit together if
the intended claim concerns a new unit. A new run can have an independent
history without being statistically independent of an earlier run.

Inspect development records for drift, clipping, repeated timestamps,
missing packets and changes in sampling period. Distinguish the time a
sensor measured a value from the time that value became available.
An interpolation between readings at 2 s and 4 s uses the later reading
even at 3 s. It can leak the future. Preserve missing decisions in an
audit. Restart lag histories across gaps. The [pump workflow](field_workflow.md)
shows these steps with two outputs.

## Build a candidate equation

Let `k` index the target sample, `y` the output and `u` the input.
A nonlinear autoregressive model with exogenous inputs (NARX) represents
the next output as a function of delayed signals. One example is

```math
y_k = c + a y_{k-1} + b u_{k-1} + d u_{k-1}^2
      + g y_{k-1}u_{k-2} + e_k .
```

The error `e` contains whatever the equation misses. The name NARX alone
does not establish that the input is exogenous in your experiment.

- `Y(1)` and `U(2)` mean one and two samples back. A delay of two at
  10 Hz is 0.2 s. A coefficient on `U(1)^2` has output units divided by
  squared input units.
- The effective response to an input can depend on its level or on the
  previous output. Products and powers express those effects. A signed
  input and its square can carry different information.
- Removing past outputs gives a finite-memory input model. Its errors do
  not recur through past outputs. The price can be a much longer input
  history.
- Keeping past outputs can represent long memory compactly. Even a small
  coefficient error can accumulate as predictions replace measurements.

For several outputs a deterministic equation can use lagged observations
of other outputs. During a simulation all equations read the same past.
Do not add a measured value at the target time merely because its column
is present in the file. The [equation guide](equations.md) explains lag
zero, channel order, custom terms and warm-up.

## What the fit estimates

For a fixed dictionary form one row of a matrix `X` per eligible target.
For the equation above the row is

```math
x_k^\mathsf{T} = (1,\ y_{k-1},\ u_{k-1},\ u_{k-1}^2,\ y_{k-1}u_{k-2}).
```

Stack rows after discarding the first two samples **of each run**. In the
unweighted case the objective is

```math
\hat\theta = \arg\min_\theta \sum_k (y_k-x_k^\mathsf{T}\theta)^2 .
```

The dynamics are nonlinear in signals. The coefficients enter linearly,
so a linear least-squares solver suffices. The objective uses measured
histories. It optimizes one-step squared error even if you eventually
evaluate simulation. Equal weight per sample lets a long run dominate.
Choose [record weighting](equations.md) when equal total weight per
record better describes the experiment. Keep physical unit scales and
validation weights explicit.

### Can the experiment distinguish the terms?

If a drive takes only the values zero and one, its square equals itself.
Only the sum `b+d` is visible. A fitted curve at 0.5 V can then depend
on the solver's choice of coefficients. No solver can recover that
missing information. Even without exact dependence, nearly parallel
columns amplify small measurement errors.

Use `design_report` on the development design. Inspect rank, singular
values, column ranges and similarities. Check new operating points for
extrapolation. Changing units can improve numerical conditioning.
Regularization can reduce sensitivity at the cost of bias. Neither
creates independent excitation. When practical, design a new safe
experiment covering the required amplitudes, time scales and combinations
of channels.

### Which terms deserve a place?

Start with a last-value baseline, a simple linear equation and any known
physics. A polynomial library can grow faster than the experiment.
Forward orthogonal least squares (`FROLS`) asks how much residual energy
each new direction explains after projection away from the terms already
chosen. It adds terms greedily. Correlated candidates can swap places when
a single run changes. Inspect `selectionpath` and compare selections
across folds. The underlying idea is developed by
[Chen, Billings and Luo (1989)](https://doi.org/10.1080/00207178908953472).

For a known saturation curve with an unknown scale inside it, the
parameters may enter nonlinearly. Use a [physical equation](optimization.md),
check multiple plausible initial values, inspect convergence and test
the parameterization on synthetic data with known truth.

## Choose a disturbance model

A structural interpretation of least squares needs a reason to expect
the regressor–error moments to vanish. For a single regressor with
nonzero second moment, the population slope without an intercept is

```math
\frac{\mathrm E[x y]}{\mathrm E[x^2]}
= \theta + \frac{\mathrm E[x e]}{\mathrm E[x^2]},
\qquad y = x\theta + e .
```

More rows need not remove the last term. Measurement error in a lagged
output, a missed actuator state or feedback from a noisy sensor can
produce this problem.

| Observation | Next check |
|:--|:--|
| Residuals have a repeating lag pattern | Check timing, delay and omitted dynamics. A lagged [innovation model](innovations.md) estimates its own error history iteratively. Verify convergence and [independent residuals](validation.md#Residuals-of-a-model-with-noise-terms), scored from a later sample on. |
| A controller selects the input from sensor readings | Document the assignment and [recover the applied signal](closed_loop_workflow.md). An [instrument](instrument_diagnostics.md) must predict the regressors and be orthogonal to the equation error. Strength alone cannot establish validity. |
| Error grows with operating level | Inspect sensor limits and fit residuals by regime. Check sensitivity to weighting and to omitted products. |
| Several terms interchange across folds | Check whether the experiments separate those effects before interpreting individual coefficients. |

[Forssell and Ljung's review of feedback identification](https://doi.org/10.1016/S0005-1098(99)00022-9)
discusses how dynamic and noise assumptions enter closed-loop estimation.
A larger uncertainty estimate cannot by itself remove feedback bias.

## Check the time direction

At forecast origin `o`, predict the target `k = o + h`. For a recursive
equation using `U(1)`, the last input read is `u[k-1]`. It lies `h-1`
samples ahead of the origin. A five-step evaluation therefore needs a
four-step command schedule unless the response is modeled differently.

| Method | Use of measured history | Input after the origin |
|:--|:--|:--|
| One-step with lag one | Restart at each origin | None |
| Recursive forecast at lead `h` | Substitute predictions after each origin | Supply a plan known by that origin if required |
| Direct forecast at lead `h` | Fit one equation from each origin straight to its target | None for the supported direct history model |
| Free simulation | Initialize once per run | Supply the entire forcing sequence |

In a [direct equation](direct.md), `Y(1)` and `U(1)` refer to the
most recent sample at the origin. They become lag `h` relative to the
target. A direct fit does not supply a new trajectory under a different
control policy. See [which forecasts were possible](choosing_forecasts.md)
for a worked comparison with delayed observations.

## Decide whether the result transfers

1. On development runs, choose the loss, horizon, safety margins, grouping
   and failure policy. Compare every candidate with the same information,
   initial history and targets. Fit centering, scaling and selection inside
   each training fold. [Tune and refit](validation.md) only after confirming
   every fold is usable.
2. Freeze the whole procedure. For the independent test report per-run
   errors, units, tail behavior, failures, eligible and issued counts.
   Compare to the baseline on the same samples. A failed simulation is
   an outcome. Plot the trace and errors against time, command and regime.
3. Match uncertainty to the question. [Fixed-equation standard errors](linear_inference.md)
   describe coefficient estimates under their assumptions. They do not
   account for searching many dictionaries. For prediction bands, reserve
   [separate calibration units](grouped.md) after selection. Distinguish
   coverage of one output at one lead from [coverage of the whole visit](joint_visit_bands.md).
   Report what happened when an instrument never delivered a value.
4. Save the [model and provenance](model_handoff.md), acquisition and
   availability rules, partitions, environment and predictions. Ask a
   second implementation to reproduce them. If a failure changes the
   design, the exposed test becomes development evidence. Use fresh units
   for a new claim.

A successful replay on one bench supports that recording and its stated
conditions. A claim about another device, a different controller or a
different input range needs a test designed for that change.
