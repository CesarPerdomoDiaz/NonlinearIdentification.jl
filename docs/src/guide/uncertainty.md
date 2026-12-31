# Say how sure you are

Two questions sound alike and need different tools. How well are the *coefficients* known? And how far off can a *forecast* be?

```@setup sure
using NonlinearIdentification, Random, Plots
```

## Coefficients

For an equation that you fixed before looking at the data:

| Situation | Tool |
|:--|:--|
| Errors without memory | [`ols_uncertainty`](@ref) |
| Errors with memory, in an equation **without** past outputs, or for a direct forecast | [`hac_uncertainty`](@ref) with `lags`, the length of the memory |
| Errors with memory beside past outputs | First add lags of `Y` and `U` until the leftover errors have no memory, then [`ols_uncertainty`](@ref) |
| Noisy sensor | [`ELS`](@ref), which brings its own standard errors |

```@example sure
using NonlinearIdentification, Random

function process(id, seed; n=400)
    rng = Xoshiro(seed)
    u, y = randn(rng, n), zeros(n)
    for k in 2:n
        y[k] = 0.7y[k-1] + 0.5u[k-1] + 0.2randn(rng)
    end
    Experiment(y, u, 1.0; id)
end
runs = [process("run $i", i) for i in 1:3]

ols_uncertainty(NARX([constant(), Y(1), U(1)]), runs)
```

For an interval of 95 % take about two standard errors to both sides, or the quantile of Student's t with `dof` degrees of freedom if there are few rows.

If the errors have a memory and the equation contains past outputs, the *coefficients* are wrong, and no standard error shows it. Look at the leftover errors first, see [Test a model](@ref). In a simulation with 200 recordings the intervals of
[`hac_uncertainty`](@ref) then never held the truth. One more lag of `Y` and `U` repairs it if the disturbance keeps a fixed share of its last value: in our simulations the intervals then held the truth in 76 of 80 fits, but with a noise term
`E(1)` instead in 1 of 80. The coefficients of the longer equation describe the process and its disturbance together.

**Three things that no standard error contains:** the error of a wrong equation, the choice among many equations on the same data, and shared trouble such as a sensor that was off by the same
amount in all runs. If you have several machines, fit each one alone and look at the spread. That is the most honest number.

## Forecasts

A band should contain the next run, not just the next point. The idea: fit on some runs, let the frozen model forecast other runs, and see how far off it was at worst in each of
them. If 19 machines were tested, a band as wide as the second largest of these errors covers a new machine with a probability of 90 %. It assumes only that the new machine is of the same kind as the 19.

```@example sure
function machine(i)
    rng = Xoshiro(500 + i)
    gain = 1 + 0.1randn(rng)                    # no two machines are equal
    u = 0.5randn(rng) .+ sin.((1:80) .* (0.13 + 0.002i))
    Experiment([0.0; 0.0; gain .* u[1:end-2]], u, 0.1; id="machine $i", yunits="V")
end
fitting, calibration, new = machine.(1:6), machine.(7:25), machine(26)

candidates = (linear=NARX([constant(), U(1)]), curved=NARX([constant(), U(1), U(1)^2]))
band = calibrate_runs(candidates, fitting, calibration; horizon=2, level=9//10)
band
```

```@example sure
run_interval(band, new; origin=12)              # one forecast with its limits
```

```@example sure
assess_run(band, new)                           # did the whole run stay inside?
```

[`calibrate_runs`](@ref) chooses and fits a direct model on the first runs only, see [Forecast](@ref). With `n` calibration runs the highest level is `n/(n + 1)`: 5 runs allow 83 %, 9 runs 90 %, 19 runs 95 %.

The band belongs to a direct model, which does not know later inputs. If yours are planned, much of its width can come from that, and the forecast of an ordinary model with an [`InputPlan`](@ref) is narrower. There is no
ready band for that case: look at the errors of the calibration runs yourself.

### When the band means something

- **The runs must be comparable.** Same kind of machine, same way of recording, same length. A band from one laboratory says nothing about another one.
- **One run per machine.** Several runs of one machine are not independent. Give [`calibrate_runs`](@ref) the machine labels and the number of visits, and it counts each machine once.
- **Do not drop failures.** A missing or failed calibration run belongs in the count, or the band becomes too narrow.
- **Do not adjust anything** after you have seen the calibration runs.

!!! warning "It has failed on real devices"
    In our only test on real devices, battery cells, a 90 % band covered 114 of 140 new cells, too few to show even 80 %. In another laboratory it covered 1 of 54. So test a band where you want to use it.

## How stable is the choice?

[`selection_stability`](@ref) repeats the whole selection on resampled sets of runs. If another candidate wins every other time, do not build a story on the winner:

```@example sure
selection_stability(candidates, fitting; horizon=2, draws=100)
```

!!! details "How well is this tested? (independent experimental validation)"
    This level belongs to the battery cells: the band was calibrated on 79 cells, planned and locked beforehand, and
    [tested on 194 others](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/experiments/cells/README.md). It did not reach its level. The examples on this page
    are simulated, and the statement about 90 % is a mathematical one that assumes exchangeable machines.
