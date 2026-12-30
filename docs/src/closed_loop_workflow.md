# Identify a plant from closed-loop logs

Start with the sensor output `y`, the **measured applied input** `u` after
limiting and actuator dynamics, and the separately logged reference `r`.
Draw their connections and mark when each value was available. If only a
controller request is recorded, a request-to-output equation includes the
actuator. It has a different physical interpretation.

Evidence: **implemented**. Tests run the example on simulated logs. This checks software behavior only.

Run the example from the repository root with
`julia --project=. examples/closed_loop_workflow.jl`. To inspect the fits
in Julia, use the following commands.

```julia
using NonlinearIdentification
include("examples/closed_loop_workflow.jl")
C = ClosedLoopWorkflow
logs = C.example_logs()
a = C.assess(logs; held="delay-0-12", horizon=8)
a.mse, a.selected
f = a.outer
f.train_ids, f.test_ids
f.result.x.columns, f.result.z.columns
f.result.iv.canonical_cosines, f.result.iv.projected_condition
f.strength
equation(f.result.models.iv)
input_requirements(f.result.models.iv; horizon=8)
filter(s -> s.model == "iv", f.targets)
```

## Map measurements to the example

One entry represents a contiguous record. For your own logs construct a
vector of entries like this one. Supply physical units and a clock in seconds.

```julia
function entry(controller, run, id, t, Ts, y, applied, reference)
    d = Experiment(y, permutedims(hcat(applied, reference)), Ts;
                   id, timestamps=t, ynames=["speed"], yunits=["rad/s"],
                   unames=["applied","reference"], uunits=["N m","rad/s"],
                   availability=[:measured,:measured])
    (; controller, run, record=d)
end
```

- Use distinct string IDs for controller versions, independent runs and
  fragments. Keep fragments of a run together. Use [split_gaps](records.md)
  at dropouts and clock resets. Start a new lag history for each fragment.
  If runs share a session, plant or random waveform, group at that level
  before splitting. A crossed design may require holding out more than one
  controller and removing overlapping sessions from development.
- Check polarity, units, calibration, clipping, actuator sensor bandwidth,
  sample alignment and receipt time. The example expects a common uniform
  grid and two logged channels in the order shown. Keep the assigned
  waveform and the delivery schedule. Reconstruct the received reference
  only from documented timing information. Leave measured actuation on its
  physical clock. Avoid estimating a lag on the assessment residuals.
- Reserve a complete controller before choosing features, scaling, lags,
  instrument strength requirements, the prediction horizon or a physical
  divergence limit. Supply at least two other controllers for development.
  Without these groups, restrict any validation claim to the runs available.

## Separate structural estimation from prediction

Evidence: **implemented**. Tests confirm that both logs of the negative control pass the rank checks and give different IV coefficients.

The example uses a one-sample plant delay, a measured lagged output,
an applied input and its square. Three initialization samples per record
put every fit on the same rows. Replace the model **and** instruments
together when the physics or timing changes.

```julia
dev = [x.record for x in logs if x.controller != "delay-0-12"]
plant = NARX([Y(1), U(1), U(1)^2]; warmup=3)
z = [U(1,2), U(2,2), U(3,2), U(1,2)^2, constant()]
dx = design_report(plant, dev; rtol=1e-10)
dz = design_report(NARX(z; warmup=3), dev; rtol=1e-10)
ls = fit(plant, dev, LeastSquares())
iv = fitiv(plant, dev; instruments=z, rtol=1e-10)
only(ls.equations).rank, only(ls.equations).condition
iv.instrument_rank, iv.strength, iv.nrows
```

These calls expose the calculations inside the example. Use `C.assess` for
the split and failure checks. The fits weight rows equally. Longer runs
therefore contribute more to estimation.

For the software fixture, the latent state satisfies
`x[k+1] = 0.65x[k] + 0.7u[k] + 0.08u[k]^2` and `y[k] = x[k] + e[k]`.
The measured equation has disturbance `e[k+1] - 0.65e[k]`. The controller
uses `y[k]` to choose `u[k]`, so both lagged output and actuation can share
noise with the disturbance. Least squares can predict well in that loop
while giving misleading plant coefficients.

For IV, justify a zero population cross-moment between **each** instrument
and the structural disturbance and full column rank of the population
instrument–regressor cross-moment. An external assignment independent of the
disturbance, with no other path to the output, can support that argument.
Check feedback into setpoint scheduling, shared sensor faults, disturbances
synchronized with the program and hidden feedforward paths. Orthogonality
of a raw reference alone says little about its square. For background see
[Gilson and Van den Hof on IV under feedback](https://publications.pvandenhof.nl/Paperfiles/Gilson%26vdHof_Automatica2005_final.pdf).

Two controls show where the argument can break.

- `linear_ls` and `linear_iv` omit the quadratic term. The resulting error
  contains `0.08u[k]^2`, which the assigned square can predict. Even a clean
  reference can then violate the required moment. Unmodeled memory or a
  noisy actuator measurement, especially after squaring, also needs analysis.
- `C.negative_control()` replays an existing pair with identical outputs and
  applied inputs. Its corrupted log adds `2e[k]` to the clean reference. In
  this constant-variance fixture the AR coefficient is 0.8 and sensor
  variance is 0.16. The added cross-moment with the disturbance is
  `2(0.8 - 0.65) × 0.16 = 0.048`. Compare the two IV coefficient vectors
  and cosines. Both logs pass the rank checks. Neither ranks nor a good
  prediction score can validate the design.

## Inspect effective instrument strength

1. Inspect column ranges and rank in both `design_report` results. A nearly
   constant reference or a square that duplicates the intercept needs a new
   design. Full row-space support on a held probe can coexist with extreme
   extrapolation. Examine actual operating ranges too.
2. Compare the unit-norm design diagnostics with the LS rank and the
   condition in physical units, the IV instrument rank and the peak-scaled projected condition.
   Read IV diagnostics from `iv` directly. The equation of the returned
   model carries only the coefficients and the warnings of the IV solve.
   The example uses `blockrows=0`. Both dense and blocked fits take
   peaks before compression. Near a numerical cutoff, compare them on
   a manageable subset and inspect the [instrument diagnostics](instrument_diagnostics.md).
   The example stops on a lost column or a saturated instrument space.
   If instruments span every row, projection reproduces LS exactly.
3. `iv.strength` is the smallest sample canonical cosine. Its square is
   the smallest fraction of **uncentered training energy** projected onto
   the instrument space across regressor combinations. Means, many
   instruments and repetitive trajectories can make this optimistic.
   A scalar projected condition can be one even for a near-zero projection.
   The Float64 cutoff here guards against roundoff. Vary it against sensor
   resolution and rescale extreme units before products or divisions.
4. Inspect `f.strength` per held record. Fit the first stage `Z G ≈ X` on
   training rows only. On the held record form `E = Xheld - Zheld G` and
   `B = Xheld - mean(Xtrain)` with a separate training mean per column.
   `by_term` reports `1 - ‖E[:,j]‖² / ‖B[:,j]‖²` in the order lagged
   output, actuator, actuator squared. `worst` minimizes the same score
   over nonzero linear combinations of columns using an SVD. A missing
   value flags a zero denominator or deficient comparison space. Negative
   values mean a training mean beats the transported first stage.
   A changed controller can change the first stage even when the plant
   stays fixed.

These descriptive checks provide no p-value or universal acceptance
threshold. They differ from the [effective F test of Montiel Olea and
Pflueger](https://doi.org/10.1080/00401706.2013.806694). Serial dependence,
multiple endogenous regressors and repeated runs need appropriate inference.
If a relevant direction is weak, report it and reconsider the experiment.
A prespecified `min_strength` can stop the fit. Do not select a threshold
from the held scores or silently drop a failed controller.

## Read the two validation tables

Evidence: **implemented**. Tests check the origins, targets and rolling predictions of both tables on the simulated logs.

Each inner fold withholds an entire development controller. For the
**predictive** decision only, compare the two LS dictionaries by one-step
mean squared error. Pool fragments by sample count within run, then weight
runs and controllers equally. Exact ties favor the linear equation.
A failed path gives the candidate infinite loss. If both fail, the
selection is `nothing`. Refit on all development runs and report all four
fixed comparisons for the untouched outer controller. The structural
choice stays fixed throughout.

| Table | What stays common | Information used |
| --- | --- | --- |
| `f.origins` | Rolling origins 3 through `n-H` | One step reads the actuator at the origin. Horizon `H` also reads the following `H-1` measured actuator samples. |
| `f.targets` | Targets `3+H` through `n` | Rolling predictions reset from observations. Free simulation starts once at 3 and consumes recorded inputs thereafter. |

For a common starting point `t`, check the endpoint directly.

```julia
d = last(logs).record
t, H = 60, 8
p = predict(iv.model, d; horizon=H)
s = simulate(iv.model, d.u[:,1:t+H]; history=prefix(d,t))
@assert p.values[1,t+H] ≈ s.values[1,end]
```

Repeating that reset produces rolling predictions. A single free trajectory
can accumulate error. Inspect `rmse`, `p95`, `status`, `nfinite`,
`first_invalid` and `warnings` by run. A recorded future actuator can encode
later sensor errors through feedback. Even one-step use requires that the
current actuator has arrived. For prospective operation use an available
[input plan](forecasting.md) or an explicit controller and actuator model.
Replaying logged actuation cannot establish stability under a new controller.

The runnable example reuses disjoint indices from the existing reference
latency fixtures. Four controller versions route the reference with 0 or
12 samples of delay before and after sample 60. The outer version switches
from 0 to 12. All use feedback gain 0.55 and the same limiter. Timing is
known and applied input is exact here. This checks software behavior only.
Different gains, unmeasured dynamics and physical transfer remain open.

## What if reference timing is unknown?

Evidence: **unresolved**. A sketch based on cited theory. This page reports no test of such a search.

For a fixed structural null and a prespecified grid of **instrument**
delays, the maximum projected residual energy is one possible omnibus
statistic. Use common rows, recompute the maximum for every admissible
assignment including the identity, and count ties conservatively. This
requires [invariance under the assignment group](https://arxiv.org/abs/1411.7565)
conditional on what is held fixed. Rotate at the actual assignment unit.
Freezing a winner chosen on the observed residuals omits the search from
calibration. Search can cost power and overlapping lag dictionaries can
detect a departure without locating its delay.

For example, write `Q(g,d)` for the squared projection at assignment `g`
and instrument delay `d`. With all 20 equiprobable shifts at 5%, retain
a coefficient vector if some alternative shift has
`max_d Q(g,d) ≥ max_d Q(identity,d)`. This difference of maxima generally
is piecewise quadratic even when every individual score is quadratic.
The single-quadratic Schur complement in `examples/feedback_projection.jl`
does not invert that search.

If timing changes the **plant equation**, each timing defines a different
null. For a finite set of possible true delays, retain the union of the
fixed-delay acceptance sets, or reject the union only if every admissible
delay rejects. Prefer an independent timing measurement. A deterministic
setpoint sweep alone supplies no randomization law.

## Screen public logs before proposing an assessment

Evidence: **unresolved**. Only descriptions and acquisition code were read. No measurements were inspected.

These are metadata and acquisition-code leads only. No raw measurements
were inspected. Check the exact firmware revision before treating current
source code as the historical implementation.

- [OpenMCT DC motor, version 2](https://data.mendeley.com/datasets/5xvg43r9r8/2).
  The [data article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13634765/)
  describes automatic reference steps alternating with zero for PI
  validation. Separate those records from open-loop identification.
  The [firmware](https://github.com/AlejoBSmith/DC_Motor/blob/main/src/main.cpp)
  has an automatic mode that draws an amplitude on each active phase and
  alternates with zero. Verify the mode, reset state and draw law of the
  actual acquisition before proposing any phase-level randomization test.
  The code distinguishes PWM output from sensed current. A current-to-speed study
  would need current calibration, filter delay, sign, clock and sample
  alignment checks. PWM alone does not measure torque. Controller and
  sampling-period changes can be confounded.
- [Two-tank system, version 2](https://zenodo.org/records/23529910).
  The [baseline acquisition script](https://github.com/pedropgg/TwoTank-Dataset-Code/blob/main/MATLAB_Control/DAQ_Baseline.m)
  assigns 10–90% levels in five-point increments for half an hour each,
  reads level and logs the controller output. The [write routine](https://github.com/pedropgg/TwoTank-Dataset-Code/blob/main/MATLAB_Control/DAQ_Write.m)
  converts the request to an eight-bit command. Independent delivered pump
  flow is unverified. Time trends can follow this ordered sweep. The
  [authors' version notes](https://github.com/pedropgg/TwoTank-Dataset-Code)
  describe corrected controller metadata and reconstructed firmware.

Both document assigned references. Neither establishes exchangeable
assignments, independent held controllers at a common clock, or a validated
measurement of the proposed plant input.
