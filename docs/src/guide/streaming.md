# Follow a running process

[`OnlineQR`](@ref) updates a fit with every new sample. It does not store the history, so its memory stays the same however long the process runs.

```@example live
using NonlinearIdentification, Random, Plots

# After 600 samples the machine loses a third of its gain.
function plant(n; seed=1)
    rng = Xoshiro(seed)
    u = randn(rng, n)
    y = zeros(n)
    for k in 2:n
        y[k] = 0.8y[k-1] + (k <= 600 ? 1.5 : 1.0)*u[k-1] + 0.05randn(rng)
    end
    y, u
end
y, u = plant(1200)

# The names, the units and the sampling period, but no data:
layout = Experiment(y[1:1], u[1:1], 0.1; ynames="speed", unames="voltage")
state = OnlineQR(NARX([Y(1), U(1)]), layout; forgetting=0.98)

gain = Float64[]
for k in eachindex(y)
    push!(state, y[k], u[k])
    push!(gain, k > 20 ? coef(fit(state))[2] : NaN)
end
plot(gain; label="estimated gain", xguide="Sample")                              # hide
plot!([1, 600, 600, 1200], [1.5, 1.5, 1.0, 1.0]; label="truth", color=:gray50, linestyle=:dash)   # hide
```

`push!` takes one sample, `fit(state)` gives a model at any moment. `forgetting=0.98` makes older samples count less: a sample from 50 steps ago has about a third of the weight of the
newest one. With `forgetting=1`, the default, nothing is forgotten.

```@setup live
@assert abs(gain[600] - 1.5) < 0.05 && abs(gain[end] - 1.0) < 0.05
```

## Gaps

Pass the time of every sample, and the state notices when one is missing:

```@example live
state = OnlineQR(NARX([Y(1), U(1)]), layout; on_gap=:reset)
for t in (0.0, 0.1, 0.2, 0.5, 0.6)            # 0.3 and 0.4 are lost
    push!(state, 2.0, 1.0; timestamp=t)
end
state
```

After a gap the lags start afresh and the estimate stays. Without `on_gap=:reset` a gap is an error. Between two separate runs call
[`reset_history!`](@ref). For several models from the same stream, see [`OnlineSubset`](@ref).

## When to stop learning

Forgetting has a price. If nothing moves, the fit forgets what it knew and learns from noise. Three situations need care:

- **An input rests.** The gain of a closed valve fades and soon means nothing. The fit warns with `:ill_conditioned` when only rounding is left of it, but not when a little noise remains.
- **A controller holds its set point.** Input and output still move a little, but only because the controller answers the noise. The fit then learns the controller instead of the plant.
  In 200 simulated loops the median gain went from 0.5 to 3.6, without a warning and with a *smaller* one-step error.
- **A fill value slips in.** One `-9999` outweighs normal data for hundreds of samples, and without forgetting for ever. Remove such values before `push!`, or start a new state.

So stop updating when the response to the last change has settled, and keep the last good model.

## Before you trust it live

Compare each new sample with the prediction made *before* that sample entered the fit. Do not count on hard real-time behaviour: a garbage collection can take
longer than your sampling period. On a Windows PC with a sample every millisecond, 3,277 of 46,340 forecasts came too late.

!!! details "How well is this tested? (synthetic evidence)"
    The example and the loops are simulated. The timing was measured on one PC, not on a target board.
