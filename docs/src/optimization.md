# Fitting a physical equation

A delayed actuator with a bounded response can be modelled as

```math
y_k = a y_{k-1} + b \tanh(c u_{k-2}) + e_k.
```

Evidence: **numerically verified**. Tests compare both fits with an independent SciPy solution for one synthetic system.

The gain inside the hyperbolic tangent affects the shape of the curve. A
linear regression on a fixed dictionary cannot directly estimate this gain.
Use a scalar function with a parameter tuple and an ordered list of inputs.
No callback receives the full time series.

Supply parameters and bounds in the same order as numeric vectors, tuples
or ranges. Parse text before calling the solver. Initial values must be
finite. A single start permits explicit infinite bounds.
For a current input such as `U(0,2)`, explicitly allow its channel with
`contemporaneous=[2]`. As in `NARX`, list channel numbers in an ordered
sequence. A Boolean mask is invalid.

```jldoctest
julia> using NonlinearIdentification

julia> law(p, y, u) = p[1]*y + p[2]*tanh(p[3]*u);

julia> spec = ParametricMap(:actuator, law, [Y(1), U(2)]);

julia> u = [1.4*sin(k/5) + 0.6*cos(k/2) for k in 1:160];

julia> y = zeros(length(u));

julia> for k in 3:length(y)
           y[k] = law((0.39, 1.4, 1.13), y[k-1], u[k-2])
       end

julia> training = Experiment(y, u, 0.05);

julia> fit1 = fitmap(spec, training, [0.2, 1.0, 0.8]; starts=3, seed=571820,
                     lower=[0.0, 0.5, 0.4], upper=[0.8, 2.0, 2.0]);

julia> fit1.converged && isapprox(fit1.parameters, [0.39, 1.4, 1.13]; atol=1e-5)
true

julia> model_loss(fit1.model, training; objective=:simulation) < 1e-10
true
```

Positive bounds on both gains remove the symmetry between `(b,c)` and
`(-b,-c)`. If every input lies close to zero, the data primarily determine
the product of those gains. Saturation and small-signal measurements both
help. The example uses an exactly specified process and noiseless samples.
Parameter recovery on real systems depends on excitation, omitted dynamics,
noise and feedback.

Both `fitmap` and `refine` evaluate finite differences and return model
coefficients in Float64. At a large signal offset, rounding a probe to
Float32 can erase the entire parameter perturbation and give a spurious
zero gradient. Preserve the incoming precision in your callback. The
original record and ordinary `fitted` models keep their channel precision.

Run `julia --project=. examples/saturation.jl` for two noisy training trials
and a separate evaluation trial. It reports both training criteria and
held-out errors. The model sees the complete measured input during replay.

An independent numerical check used Python 3.13.5, NumPy 2.4.6 and SciPy
1.17.1. These are reference targets for the Julia tests. They describe a
synthetic system. For this test, fitting the free run improves the held-out
simulation slightly and increases the one-step error.

| Training objective | Training MSE | Trial 3 one-step RMSE | Trial 3 free-run RMSE |
|---|---:|---:|---:|
| One step | 0.00338203 | 0.05789912 | 0.04295871 |
| Free run | 0.00180870 | 0.05821698 | 0.04244001 |

To reproduce the reference, generate the same records as the example using
one-based sample numbers 1 through 230. Stack the two training residual
vectors from sample 3 through 230 in trial order. Use
`scipy.optimize.least_squares` with its trust-region reflective solver,
the example's bounds, and `ftol=xtol=gtol=1e-12`. Start at
`[0.2, 1.0, 0.8]` for prediction, then use the fitted vector to initialize
simulation. Compare the mean squared residual and both errors on trial 3.
The ordinary Julia tests read fixed reference values and run entirely offline.

## What is minimized

Evidence: **numerically verified**. An independent 256-bit solver searched for lower losses from converged synthetic fits.

For `objective=:prediction`, the equation sees the measured output history
up to the preceding sample. For `objective=:horizon, horizon=5`, it takes
five recursive steps starting from each eligible origin. For
`objective=:simulation`, it uses only the measured initialization prefix
of each recording. The input sequence remains available in all modes.

`map_residuals(spec, training, p)` stacks predicted minus measured outputs.
With `weighting=:rows`, each entry is divided by the square root of the total
number of scored scalar observations. With `weighting=:records`, each
record's entries are divided by the square root of its own observation
count times the number of records. Thus `sum(abs2, r)` gives the corresponding
mean squared error. The same conventions apply to `map_loss`, `model_loss`,
`fitmap` and `refine`. In a multi-output model, all channels receive equal
weight in physical units. If a pressure in Pa and a flow in m^3/s share
parameters or feed each other, the pressure decides almost alone. Rescale unlike
units explicitly on training data. The solver does judge progress for each
output on its own, so `converged` is not a statement about the largest one
only. Two outputs without common parameters give the same fits together as
apart, also when one is 1e12 times smaller.

If one output feeds the other in a free run, the fit minimizes the sum. A much
larger output then hides where the smaller one has its minimum. The sum is right
to `1e-6` of its value, yet the squared error of the smaller output can be several
times its value at the minimum, with parameters off by a factor of two or more.
Such a fit still says `converged = true` and carries the warning
`:unresolved_output`, with the outputs in `identifiability.unresolved_outputs`. If
the sizes differ even more, some parameters no longer show in the sum at all and the
warning is `:unidentified`. Fit again in units in which the coupled outputs have
a similar size. Many fits of such outputs do not converge at all, and the remedy
is the same. Of the synthetic fits in which one output was more than 1000 times
larger 166 of 611 converged, and all 62 with outputs within a factor of 10. In the 133 fits
with one of these warnings the remedy gave a converged fit without a warning every time
(`julia --project=. perf/false_convergence.jl remedy`).

For comparisons across horizons, choose a common integer `start` from
`warmup + horizon` through the shortest record length, inclusive, for
every candidate. Use `start=2` to score from sample two when eligible.
Earlier simulated values still feed the recurrence. Only `objective=:horizon`
allows a horizon greater than one.

To improve a fitted linear-in-coefficients equation without changing its
support, use `refine(m, training; objective=:simulation)`. This works for
coupled outputs. It adjusts the outer coefficients in equation order.
For a parametric map use
`fitmap(spec, training, fit1.parameters; objective=:simulation)` to change the
internal parameters. The latter supports a single output. Both estimators
require deterministic equations. The numerical fit does not characterize
the covariance of the parameter estimates.

## Which objective suits which disturbance

Evidence: **synthetic evidence**. One linear loop and one curved law. Spectra and simulated records agree to within 0.003.

The objective decides which law a noisy record converges to. A wrong choice
is not visible in `converged` or in the training loss. The table shows the
pole and gain that each objective approaches with ever longer records of

```math
x_k = 0.7 x_{k-1} + u_{k-1}, \qquad u_k = r_k - F y_k,
```

where `r` is white with standard deviation 1, `F` is 0 or 0.5 and the noise
is 0.5. Equation noise enters the recursion, like a load change. Sensor
noise is only in the measurement `y`. The slow noise has a pole of 0.8. Bold
entries recover the true values 0.70 and 1.00.

| Disturbance | Feedback | One step, `:prediction` | Five steps, `:horizon` | Free run, `:simulation` |
|---|---|---:|---:|---:|
| white equation noise | no | **0.70, 1.00** | **0.70, 1.00** | **0.70, 1.00** |
| white equation noise | yes | **0.70, 1.00** | 0.64, 0.86 | 0.63, 0.86 |
| white sensor noise | no | 0.62, 1.00 | 0.69, 1.01 | **0.70, 1.00** |
| white sensor noise | yes | 0.57, 1.00 | 0.69, 1.00 | **0.70, 1.00** |
| slow sensor noise | no | 0.71, 1.00 | 0.71, 0.99 | **0.70, 1.00** |
| slow sensor noise | yes | 0.71, 1.00 | 0.67, 0.92 | 0.64, 0.91 |

- Use `:prediction` when the disturbance acts on the process and is white,
  with or without feedback. For a law that is linear in its coefficients,
  this is what `fit` already does.
- Use `:simulation` when the noise is only in the sensor. Under feedback
  this holds for white noise and a loop with at least one sample of delay.
- `refine` uses `:simulation` by default. In the second row it moves a
  correct least-squares fit from a gain of 1.00 to 0.86 and reports
  `converged = true` in 40 of 40 records.
- A plant that is unstable by itself and held only by its controller can look stable in
  a free run: from a stable start `refine` can return a stable pole with `converged = true`.
  Compare it with a one-step fit.
- In the last row no objective is right. Use
  [instruments](instrument_diagnostics.md), such as past values of the
  reference `r`. They need no model of the noise.
- Without feedback, the free run is safe in this linear loop. A curved law
  is different. For `x_k = 0.9 tanh(x_{k-1}) + u_{k-1}` with white equation
  noise and no feedback, the free run gives 0.81 instead of 0.90, and one
  step gives 0.90. With white sensor noise, one step gives 0.79 and the free
  run 0.90.

The table assumes the right terms and delays. The real loop may contain both
kinds of noise, and then neither column is exact. Compare fits on held-out
records with the task the model has to do.

Run `julia --project=. examples/training_objectives.jl` (about 30 seconds) to
repeat it. The script computes the entries in two ways: from the spectra of
the loop, without any record, and with `refine` on 40 simulated records of
4000 samples per row. The two differ by at most 0.003.

## Can the record identify the parameters?

Evidence: **numerically verified**. Singular values of synthetic fits were compared with those from 256-bit derivatives.

A small gradient does not mean that the parameters are known. If a law
contains only the product of two gains, every pair with the right product
fits equally well, and the start decides which pair is returned. Look at
`warnings` before using a parameter as a physical value:

```jldoctest
julia> using NonlinearIdentification

julia> u = [1.4*sin(k/5) + 0.6*cos(k/2) for k in 1:160];

julia> y = zeros(length(u));

julia> for k in 2:length(y)
           y[k] = 0.6*y[k-1] + 2.0*u[k-1]
       end

julia> record = Experiment(y, u, 0.05);

julia> spec = ParametricMap(:gains, (p, y, u) -> p[1]*y + p[2]*p[3]*u, [Y(1), U(1)]);

julia> pair = fitmap(spec, record, [0.1, 1.0, 1.0]);

julia> pair.converged, pair.warnings
(true, [:unidentified])

julia> pair.identifiability.unidentified
2-element Vector{Int64}:
 2
 3

julia> alone = fitmap(spec, record, [0.1, 1.0, 1.0];
                      lower=[-1.0, 1.0, -9.0], upper=[1.0, 1.0, 9.0]);

julia> isempty(alone.warnings) && isapprox(alone.parameters, [0.6, 1.0, 2.0]; atol=1e-6)
true
```

The second fit fixes one gain at a known value. Estimating the product as
one parameter is the other remedy. A threshold that the record never
reaches, too few samples, or regressors that always move together give the
same warning.

| Warning | Meaning |
|---|---|
| `:unidentified` | Some parameters can change, alone or together, without a visible first-order change in the scored output. `identifiability.unidentified` lists them. |
| `:rank_ambiguous` | The derivatives are not accurate enough to decide, or the decision is close. |
| `:unresolved_output` | A larger output hides the minimum of a smaller one. The errors of the derivatives can shift the squared error of the outputs in `identifiability.unresolved_outputs` by more than 1 percent. Rescale the outputs. |

Both `fitmap` and `refine` test the returned point, whatever the stop, and
report the numbers behind the warnings in `identifiability`:

| Field | Content |
|---|---|
| `rank` | Number of independent directions seen in the output. Compare it with the number of free parameters. It is `-1` if the derivatives could not be evaluated. |
| `singular_values`, `cutoff` | The rank counts the values above the cutoff. Their ratio shows how clear the decision is. |
| `condition` | Largest over smallest singular value. |
| `column_norms` | Change of the scored output per unit of each parameter. Zero means that the record does not respond to it. `NaN` marks a fixed parameter. |
| `weakest` | The combination of parameters with the smallest effect, in units of `1 / column_norms`. `weakest ./ column_norms` is the same direction in parameter units. |
| `unresolved_outputs` | Outputs behind the warning `:unresolved_output`. Always empty for one output. |

The test divides each column of the residual Jacobian by its norm, so the
choice of units does not matter, and computes the singular values. The
Jacobian comes from finite differences and is not exact. An error of norm
`e` moves each singular value by at most `e`, so a value below `e` could be
zero. The solver estimates `e` by repeating the differences with half the
step, counts at least `eps^(2/3)`, or `4e-11`, per parameter, and uses
`2e` as the cutoff. Values within ten times the cutoff give
`:rank_ambiguous`, and so do small values when the cutoff exceeds `1e-3`.
In 432 synthetic fits compared with 256-bit derivatives, no singular value
was wrong by more than 0.19 of the cutoff
(`julia --project=. perf/identifiability_cutoff.jl`, about one minute). Fits
at bounds and other laws can come closer to it. The
test normally evaluates the scored records four times per free parameter,
and more often for a parameter at zero.

Know the limits of this test:

- It is local. It says nothing about a different parameter vector that fits
  equally well elsewhere, such as the pair `(-b, -c)` above. A fit that
  ends where the law is flat carries the warning even if the record
  determines the parameter from another start. Try other starts for both.
- It is of first order. A parameter that enters only as a square has no
  first derivative at zero and is reported there.
- It is numerical, not statistical. Full rank does not make an estimate
  precise. With a condition number of `1e4`, small noise can still move
  the weakest combination far, see [below](optimization.md#How-precise-is-the-weakest-combination?).
- It does not tell a minimum from another flat point. A bump that starts
  exactly halfway between two equal peaks has no reason to move either way. It
  stays there with `converged = true` and no warning. Try a second start.
- A bound is not evidence. A gain stopped by its bound still counts, so the
  warning appears when the record cannot separate it from another gain.
  Only parameters with equal bounds are left out.

### How precise is the weakest combination?

Evidence: **synthetic evidence**. One simulated record.

If the residuals are white and `weighting` has its default, `identifiability` also tells how far noise can move the parameters along the `weakest`
combination. One standard deviation is `sqrt(loss/rows)/last(singular_values)`, in the units of `weakest ./ column_norms`. The record below comes from a
process with one pole. With two poles in the model, the second one and a zero can cancel, and the fit gives no warning:

```jldoctest
julia> using NonlinearIdentification, Random

julia> function sensor(seed; n=2000)          # one pole at 0.8, white sensor noise
           rng = Xoshiro(seed); u, x = randn(rng,n), zeros(n)
           for k in 2:n
               x[k] = 0.8x[k-1] + u[k-1]
           end
           Experiment(x .+ 0.5 .* randn(rng,n),u,1.0)
       end;

julia> function free_run(terms)
           d = sensor(1); r = refine(fit(NARX(terms),d),d; objective=:simulation)
           i, rows = r.identifiability, length(d) - r.model.warmup
           deviation = sqrt(r.loss/rows)/last(i.singular_values) .* abs.(i.weakest ./ i.column_norms)
           round.(r.parameters; digits=2), round.(deviation; digits=2), r.warnings
       end;

julia> free_run([Y(1),U(1)])
([0.8, 1.0], [0.0, 0.01], Symbol[])

julia> free_run([Y(1),Y(2),U(1),U(2)])
([0.29, 0.41, 1.01, 0.49], [0.39, 0.31, 0.0, 0.4], Symbol[])
```

The second model predicts as well as the first, and its second pole is not there. If the deviation is as large as the parameters, fit
again with one order less. [`ELS`](innovations.md#How-well-are-the-coefficients-determined?) has standard errors and a warning for this.

## Diagnostics and failure

Evidence: **numerically verified**. An independent 256-bit solver checked the converged synthetic fits. Some could still be improved, as stated below.

The Float64 solver uses finite differences of the scaled residual vector,
then a damped Gauss–Newton step from a QR factorization and the singular
values of its triangle.
At parameter bounds it uses feasible differences and excludes outward
descent directions. Fixed coordinates use identical lower and upper bounds.
Its default dense matrix size guard is 512 MiB (`max_bytes`). This estimate
does not bound allocations inside callbacks, time trajectories or work
buffers. Poor conditioning affects the solver. Use smooth functions.

The difference step is `6e-6` times the size of each parameter, so farads
work as well as picofarads. The size is the larger of the current
`abs(p[j])` and `typical[j]`, and `typical` defaults to `abs.(initial)`.
In a synthetic RC discharge of 10 pF, starts from 2 pF to 100 pF reach
the minimum in farads with default settings. So do 216 fits of three saturating laws with
gains from 1.5 down to 1.5e-12, started between 0.2 and 4 times the gain.

A start can be a poor guide to the size:

- At zero it gives none. The solver then lets the output decide. It widens
  the step until an output responds, as far as the box allows, and narrows
  it if the response is large. An elastic modulus of 2e11 Pa and a gain of
  1e-12 inside a hyperbolic tangent are both found from zero. The search
  costs a few extra runs of the model. If nothing responds, it goes up to
  `1e30`. Values that the law refuses count as too wide, even if the law
  throws an error. A box keeps the search among sensible values.
- Far below the true size, the effect of the step disappears in the
  rounding of the output. An offset of one started at `1e-12` is an
  example. The solver then widens the step in the same way, until its
  effect reaches about `1.5e-8` of the output.
- A weak effect on a large steady reading, such as 0.5 Hz on 5 MHz, disappears
  in the rounding too, although the start shows the right size. The solver
  widens the step to where rounding and curvature cost the same accuracy. It
  measures the curvature, because a law can bend on a much finer scale than the
  size of its parameter, as a narrow spectral line does. This takes more model
  runs. For lines a million times narrower than their centre many fits still
  fail. Subtract the steady reading and the known centre from such data first.
- Far above the true size, a step that follows the start would soon span
  the whole response. The solver narrows a step that changes the output by
  more than `1e-3`, down to `6e-6` times the current value. The RC law
  above succeeds from 1 microfarad with default settings. From
  1 millifarad the free run needs `maxiter=60`, and one-step training needs
  `typical=[1e-11]` as well. From one farad the one-step fit does not
  converge and warns with `:rank_ambiguous`. From 1000 farad the one-step
  prediction no longer changes with the capacitance, and no step size helps. The
  fit then returns the start with the warning `:unidentified`.

With `typical` given, the solver starts from that size. It widens the step
only if no output responds at all.

Use positive integer counts for `starts` and `max_bytes`. The seed and
iteration budget `maxiter` are nonnegative integers. The tolerances
`atol` and `rtol` lie in `[0,1)` and `limit` must be positive or `Inf`.
Pass numeric controls directly. Boolean flags are rejected.

Two equal probes on opposite sides of a parameter can land in the flat
tails of a narrow response. If both residual vectors differ from the
centre at nonzero loss, the solver tries up to five smaller pairs.
It also checks an apparently stationary column if a small drift splits
the two tails but the departure from the centre dominates the split.
A successful retry retains the smaller distance for that parameter.
It divides the half-width by 32 on each attempt and checks contraction
and changes in the estimated derivative. Unresolved pairs or a domain
hole during this check give `:invalid_jacobian` and preserve the last
accepted point. If all three values coincide, a finite-difference test
cannot distinguish a plateau from a missed feature. Express narrow
lengths in units of their characteristic width and check the solution
from other initial values.

At a lower or upper bound, one feasible difference can span a narrow
minimum and reverse the apparent direction of descent. At nonzero residual,
before dropping that coordinate, the solver tries up to five smaller inward
distances, dividing by 32 each time. It checks agreement of successive slopes
and their projections on the residual. A newly feasible direction keeps the
smaller probe distance for subsequent steps. An unresolved check returns
`:invalid_jacobian`. Agreement at sampled points cannot rule out a missed
feature. Check an inward perturbation in physical units at a reported bound.

The solver normalizes each nonzero Jacobian column before checking the
projected gradient and solving the damped system, and restores the physical
units before applying bounds. A small gradient, a small step or a small
decrease of the loss is not enough to stop:

- One second is a small step for a time stamp of 1.7e9 s, but not for the
  output that depends on it.
- Two inputs that share a large component are told apart by their small
  difference. Damping holds back a step in that direction, so the step and
  its gain are small even at a poor fit.
- A step can jump from one side of a steep minimum to the other and gain
  little.

So the solver also computes how much the squared residual of each output
would fall in a full, undamped Gauss-Newton step. Every output has to be
settled: this promise is at most `rtol` of its squared residual, or its
residual is at most `atol` times the variation of the measured output about
its mean. The three stops are then:

- `:gradient`: for each parameter the projected gradient is at most `rtol`
  times the residual, taken output by output, and the outputs are settled.
  An output within `atol` of its variation counts as reproduced and asks for
  no more. That can hide a real effect: a clock offset of 0.2 ms over 116 days
  is only `2e-11` of the range, and the start comes back unchanged. Use
  `atol=0` there, or subtract the known part first.
- `:step`: no free parameter moved by more than
  `atol + rtol * abs(new_parameter[j])` in its own unit, and the outputs
  are settled.
- `:loss`: the loss fell by at most `rtol` of its value and the outputs are
  settled. A step can also be rejected at the minimum, because the loss is a
  rounded number and the derivatives are not exact. If a nearly undamped
  step fails and the promise is below the rounding, or below `100 * rtol`
  of the squared residual, no smaller step can help.

A parameter without any effect at the current point, such as a threshold
that the record has not reached yet, stays where it is until another
parameter gives it an effect. It takes no part in these tests.

A step that more than doubles the residual of one output, beyond the size
of its signal, is rejected even if the sum falls.

Finite differences have a relative error of about `4e-11`. Along a nearly
dependent direction this error alone can promise a gain. The solver leaves
out what the error explains, and such a fit can stop short of the minimum.
`rtol` bounds what the next step can gain, not the distance to the minimum. A small
output whose distance shrinks by less than 2 percent per step can end a few percent above
without a warning. If a fit took more than 100 iterations, repeat it with a smaller
`rtol` and compare.
An independent solver in 256-bit arithmetic continued from the end of 34,200 random
fits with a known law. The table counts the converged fits in which it lowered the
loss of any output by more than `1e-6` of its value. The first command takes about
40 minutes. Repeat it with `NLI_SEED=7340000` and `NLI_SEED=8450000`, or name
single families to run them side by side
(`julia --project=. perf/false_convergence.jl`).

| Seed | Converged | One output, with a warning | Two outputs, with a warning | One output, no warning | Two outputs, no warning | Largest excess without a warning |
|---|---:|---:|---:|---:|---:|---:|
| 6120000 | 9408 of 11400 | 189 | 77 | 41 | 82 | 0.04 % |
| 7340000 | 9433 of 11400 | 171 | 73 | 39 | 82 | 0.06 % |
| 8450000 | 9394 of 11400 | 176 | 72 | 48 | 80 | 0.04 % |

- Rounding decides about a few fits. With `-O1` one or two fits fewer converged at the first seed.
- With two outputs the sum was at its minimum in every such fit, one output was not. Every converged
  fit with an output more than 1 percent above carried `:unresolved_output` or `:unidentified`.
- With one output, 125 of the 128 unwarned fits had two inputs that differ by `1e-5` to
  `1e-10` of their size. They ended at most 0.05 percent above the minimum. With their
  100 samples this moves the gains by less than a quarter of a standard error. The other three
  were less than `1e-5` of the loss above.
- The hardest group is 2,400 free runs that start from an unstable pole. Only 834 converged, and
  388 of them were not at the minimum. 233 were more than 1 percent above it, one by a factor of
  `8e9`. All 388 carried `:unidentified`, so do not use such a fit. 301 more ended with `:diverged`.
  Fit `:prediction` first and start the free run from there.
- In 6 other fits the way down to a lower point led over a hump. All carried `:unidentified`.
- In 63 more the independent solver did not finish. 60 carried `:unidentified`. The other three
  were within `2e-8` of the lowest point it found.

When an accepted step puts a free parameter on a bound, clipping can
make the step and loss decrease small even if another parameter still
needs to move. Both `fitmap` and `refine` defer the `:step` and `:loss`
stops whenever a movable parameter is on a bound. Even if that
parameter stayed put, a change in another gain can reverse the sign
of its gradient. The next iteration checks the projected gradient
at the new point and updates the free coordinates. If no iterations
remain, the fit retains the improved point and reports `:maxiter`.
Parameters held fixed during the solve do not trigger this extra check.

These checks do not resolve missing excitation. An unobservable parameter
can have zero derivative even far from its true value. The solver then
stops with `:gradient` and the result carries the warning `:unidentified`.

The first start is always supplied by the user. Extra starts draw from the
finite box using a local Mersenne Twister. Save the Julia version, seed and
initial vectors for exact replication. Inspect every `.runs[i].trace`.
Iteration zero is the initial point. Each subsequent entry records the
attempted loss, accepted loss, damping, step norm and retained parameters.
The best run has the lowest training loss, even if it did not converge.
With several outputs, differences within the rounding of a large output do
not count, so a small output can decide between two runs.

An absolute output above `limit`, a nonfinite path or a real-domain error
invalidates the entire trial. A failed trial produces infinite loss. The
optimizer rejects the step and increases damping. It never replaces failed
outputs by a threshold or scores only a convenient prefix.

A gradient tolerance controls stationarity in scaled coordinates.
The parameter error can be much larger when the columns are nearly
dependent. Check the differential signal in physical units, compare
against ordinary least squares for a linear objective and repeat with
tighter tolerances when the weak direction matters.

| Stop | Interpretation |
|---|---|
| `:gradient`, `:step`, `:loss` | Small projected gradient, small accepted step or small decrease, and no output promises a further gain. Read `warnings` and try other starts before trusting a parameter. |
| `:maxiter`, `:stalled` | Iteration limit or too many rejected steps. Inspect the trace and the parameter scales. |
| `:diverged` | The search came to rest, but the residual of an output is more than 1000 times its signal. A free run that grows without bound can do this. Start from a stable model or fit `:prediction` first. An output that only reads noise can also cause this if a bound keeps its gain up. Leave that output out. |
| `:invalid_start`, `:invalid_jacobian`, `:invalid_step` | The current point, local derivatives or trial direction could not be evaluated reliably. Check the function domain and bounds. |

Save a fitted map with `save_model(path, fit1.model)`. Loading requires
`load_model(path; registry=Dict(:actuator => law))`. The file carries the
numeric tuple and symbolic key. Keep the trusted implementation and its
revision alongside the experiment. Reusing the same key with changed code
changes the model's meaning. The file does not carry `identifiability` or
`warnings`. Keep them with the result.
