# Prediction and simulation

Give each experiment a distinct `id`. A prediction inherits its trial ID,
as does a simulation with a detached history. Both `metrics` and
`diagnostics` reject a different trial even if its timestamps match.
For input-only simulations without history the trial ID is unknown.
In that case you must check that the inputs and observations belong together.

Evidence: **implemented**. Tests cover these prediction rules. The example below can be checked by hand.

Mixed Float32 and Float64 records are evaluated at the wider precision
before constructing products. A Float64 input also widens a Float32
simulation, including when a table stores its entries as `Any` or `Real`.
An input that would become a false zero during conversion raises an
error. Scaling still matters for an all-Float32 experiment.

For a switch, the arithmetic can be part of the sensor specification.
With `a = 0.6f0` and `b = 0.1f0`, `a - b > 0.5` is false, while
`Float64(a) - Float64(b) > 0.5` is true. If the device subtracts
in Float32, write `Float32(a) - Float32(b) > 0.5f0` inside the
callback. Check both sides of the threshold after importing a table
or changing the model precision.

The same equation can give very different errors depending on which
measurements it is allowed to see. Consider a one-sample delay in both
the output and the input.

```math
\hat y_k = 0.5 y_{k-1} + 2 u_{k-1}.
```

```jldoctest
julia> using NonlinearIdentification

julia> d = Experiment([4., 8., -2., 7.], [1., 2., -1., 0.], 0.1);

julia> m = fitted(NARX(Term[Y(1), U(1)]), d, [0.5, 2.0]);

julia> p = predict(m, d); q = predict(m, d; horizon=2);

julia> s = simulate(m, d.u; history=prefix(d, 1));

julia> Tuple(p.values[1,p.valid])
(4.0, 8.0, -3.0)

julia> Tuple(q.values[1,q.valid])
(6.0, 2.0)

julia> Tuple(s.values[1,s.valid])
(4.0, 6.0, 1.0)
```

For sample 4 the one-step predictor sees the measured output at sample 3,
which is −2. The two-step predictor starts from the measured 8 at sample 2
and computes 8 at sample 3. Simulation starts from 4 at sample 1 and
computes 6 at sample 3. These three histories explain the three answers.

## What is available

| Evaluation | Last measured output used for sample k | First scored sample |
|---|---|---|
| `predict(m, d)` | k − 1 | warm-up + 1 |
| `predict(m, d; horizon=h)` | k − h | warm-up + h |
| `simulate(m, d.u; history=prefix(d, n))` | n | n + 1 |

Each rolling forecast advances from its own origin. All equations use
the same pre-step output history. The supplied input sequence is available
at every step. A trajectory using measured exogenous inputs is conditional
on those observations. A prospective forecast needs a scheduled or
forecast input trajectory or regressors delayed far enough to be known.
Pass an [`InputPlan`](@ref) to `predict` to score such a forecast. The
`availability` field records the declared information source for each
channel. The `:measured_inputs` warning appears when the equation read a
measured input after the forecast origin. See [What did the forecast know?](forecasting.md)
for a complete example.

Simulation accepts only the input sequence and a detached output prefix,
including its metadata. The input sequence includes the initialization
period. For an autonomous model pass the total sample count in place of
the input matrix. For a memoryless model, omitting history starts the time
grid at zero. Pass `prefix(d, 0)` to retain the observed time origin.

When every control is present, `simulate` accepts the `values` returned by
[`align_input`](@ref). A complete `Union{Missing,Float64}` array promotes a
Float32 calculation exactly as a Float64 array does. Actual gaps remain
errors. Split at gaps and restart with a valid measured prefix. Generated
times must advance on the sample grid, including the first time after
the prefix. Rebase large clocks before converting them to seconds.

## Reading the result

The columns of `values` retain the original one-based sample indices.
`timestamps`, `ynames` and `yunits` describe the time grid and output
channels. Use `valid` for alignment when plotting. The initialization
prefix contains NaNs. When comparing different orders, supply the same
guard at fitting time and use an identical scoring window.

An arithmetic failure or a value above `limit` in absolute magnitude
stops evaluation. The failed forecast and all later forecasts remain
NaN. The `status` changes to `:diverged`, `first_invalid` gives the failed
target sample and `failed_step` identifies where the arithmetic failed
inside a rolling forecast or prefix reconstruction. The earliest failure
applies to every output. Metrics report a failed path even when a finite
prefix was predicted accurately. The default `limit=Inf` catches nonfinite
values. Pick a physical bound in advance if a finite threshold is needed.

## Stochastic paths

Past innovations are inferred causally through the forecast origin or the
end of the measured prefix. The first warm-up innovations are zero. Future
innovations default to zero, which need not give the conditional mean of a
nonlinear system. Supply a post-prefix array of additive innovations or
generate independent Gaussian draws in output units.

```julia
h = prefix(d, m.warmup)
single = simulate(m, d.u; history=h, noise=[0.1, -0.1, 0.2])
paths = ensemble(m, d.u; history=h, seed=441, draws=100, sigma=0.1)
failures = count(path -> path.status === :diverged, paths)
```

Supplying `noise` adds `:supplied_innovations` to `warnings`, even
for an all-zero array. Each `ensemble` draw carries the flag. Keep the
origin and source of these innovations with the result. Reusing the
measured record's recovered innovations can reconstruct it exactly.
Use this as a recursion check. Measure free-running error with future
innovations set to zero by omitting `noise`. For a trajectory with
`horizon === nothing`, inspect `mode` to distinguish a single-origin
forecast path (`:forecast`) from simulation (`:replay`).

Each draw enters the current output and can enter later lagged innovation
terms. For multiple outputs, supply a scalar or one standard deviation
per output. For other noise distributions, including correlated outputs,
generate the innovation matrix independently and pass it to `simulate`.
All paths remain in the returned vector. Report the failure count alongside
any summaries. This simulation conditions on fitted coefficients and input
trajectories and does not propagate their uncertainty.

## Plot a prediction

The optional RecipesBase extension adds a recipe for Plots.jl. Install Plots in
your own analysis environment.

```julia
using NonlinearIdentification, Plots
p = predict(m, d; horizon=2)
plot(p, d)
```

Each output gets its own panel with the measurement and the prediction.
Initialization and failed samples appear as gaps. The legend states whether the
inputs were replayed or forecast.
