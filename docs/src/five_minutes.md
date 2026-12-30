# Five minutes to a checked forecast

Can a pressure sensor's last reading beat a fitted equation half a
second ahead? Compare a last-value baseline, an affine equation and an
equation with one extra term. Use a second recording to find out.

Evidence: **synthetic evidence**. Two simulated recordings from one known equation. No real pressure sensor was used.

To work step by step, start `julia --startup-file=no --project=.` in the
checkout root or in your [analysis project](index.md) with the package
already installed. Paste the four numbered sections in order.

To run the whole example offline, choose one route.

* **Checkout root.** Run `julia --startup-file=no --project=. examples/five_minutes.jl`.
* **Existing analysis project.** In that project's fresh Julia session,
  locate the example shipped with the active package.

```julia
using NonlinearIdentification
include(pkgdir(NonlinearIdentification, "examples", "five_minutes.jl"))
FiveMinutes.show_results()
```

## 1. Make two recordings

This artificial bench has a scheduled drive in volts and measures
pressure in kPa every 0.1 s. The drive changes frequency and phase
between runs. The small sinusoid in the pressure equation is a repeatable
disturbance that the fitted models do not see.

```julia
using NonlinearIdentification

function bench(id, ω, phase)
    t = 0:239
    u = @. 0.8sin(ω*t + phase) + 0.45cos(0.31t)
    y = zeros(length(t))
    for k in 2:length(t)
        y[k] = 0.78y[k-1] + 0.4u[k-1] + 0.25u[k-1]^2 + 0.02sin(1.7k)
    end
    Experiment(y,u,0.1; id, ynames=["pressure"], yunits=["kPa"],
               unames=["drive"], uunits=["V"], availability=:scheduled)
end

train = bench("fit", 0.12, 0.0)
test = bench("check", 0.17, 0.7)
```

`Experiment` takes the output first. Give each run its own ID so
that the end of one run cannot supply initial conditions to the next.
Only `train` may inform the fit.

## 2. Choose terms and check the data

`Y(1)` is the last pressure reading and `U(1)` is the drive at the
same instant. `constant()` allows a nonzero offset. Squaring the drive
lets the response bend without adding an extra time delay.

```julia
affine = NARX([constant(), Y(1), U(1)])
curved = NARX([constant(), Y(1), U(1), U(1)^2])
report = design_report(curved, train)
@show report.nrows report.rank report.nterms
```

Expect 239 usable rows, rank 4 and 4 terms. One sample supplies the
first history. If the drive were constant, the intercept, drive and
squared drive columns would be proportional. More samples at that same
setting would not separate their effects. Full rank alone cannot tell
you if the next run will be predictable.

## 3. Fit two equations and keep a baseline

Evidence: **synthetic evidence**. The fit is compared with the known coefficients of the simulated bench.

```julia
models = (hold=fitted(NARX([Y(1)]), train, [1.0]),
          affine=fit(affine, train),
          quadratic=fit(curved, train))
println(equation(models.quadratic))
@show only(input_requirements(models.quadratic; horizon=5)).max_lead
```

`fitted` sets the hold coefficient to one. `fit` estimates the
other two models by least squares. The fitted quadratic has a small
offset and coefficients near 0.780, 0.400 and 0.250. They multiply
the previous pressure, the drive and its square, respectively.

The last line gives **4**. To forecast sample 45 from sample 40,
the recursive equation needs drives 40 through 44. Four of them are
still in the future at the origin.

## 4. Score the same 235 targets

Evidence: **synthetic evidence**. One simulated test run.

Both schedules were fixed before measurement. Here the recorded command
equals the issued schedule exactly, so we can use it in the plan.
On a real bench use the actual schedule and its issue times. Never turn
a later measurement into a plan by backdating it.

```julia
plan = InputPlan(test.u, test.Ts; id=test.id, issued_at=-Inf,
                 unames=test.unames, uunits=test.uunits)
rows = scorecard(models, test; horizons=[1, 5], plans=plan)
for s in rows
    if s.mode == :forecast || s.evaluation == :simulation
        @assert s.status == :ok && s.nfinite == s.n == 235
        println((s.model, s.evaluation, s.horizon, round(s.rmse; digits=5)))
    end
end
```

The table gives root mean square error in kPa. Lower is better.
A forecast with `status=:ok` completed its trajectory. When choosing
terms automatically, also inspect each fitted equation's `stop` and
the [fold and refit warnings](validation.md). A retained model can
make finite predictions after a numerical stop.

| Equation | 0.1 s ahead | 0.5 s ahead | Free simulation |
|:--|--:|--:|--:|
| Hold the last pressure | 0.20605 | 0.96649 | 1.11547 |
| Affine | 0.10598 | 0.32548 | 0.34249 |
| Quadratic | 0.01413 | 0.01257 | 0.01053 |

All three columns score samples 6 through 240. The forecasts restart
from a measured pressure at every origin. The free simulation starts
from sample 1 and feeds back only its own estimates. The scorecard also
keeps input replays. Their forecast counterparts agree here because
the schedule and delivered commands coincide.

## What did we learn?

Evidence: **synthetic evidence**. One known equation and one new drive.

The squared term helps on this second synthetic drive. The quadratic's
free simulation even has slightly lower error than its one-step
prediction. With this oscillating disturbance, errors can cancel as
the equation recurs. Error need not increase with horizon.

The result checks a known example. To choose a model on real equipment,
reserve new runs before fitting, set an error budget in physical units,
and compare on development runs first. If you change the equation after
looking at the test result, you need another test run.

- **No future command?** [Compare feasible forecasts](choosing_forecasts.md).
- **Uncertain delay?** [Check what the experiment identifies](delays.md).
- **Gaps, late packets or several rigs?** [Start from a pump log](field_workflow.md).
- **Interested in the mathematics?** [Follow the derivation](introduction.md).
