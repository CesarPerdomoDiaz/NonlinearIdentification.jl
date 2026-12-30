# Which delay did we identify?

A command acts on a process after some transport delay, and its effect depends on
the current state. Which delay is it? And would the data even tell us?

Evidence: **synthetic evidence**. One simulated process with a known delay.

**On your own recordings, compare the delays by the one-step loss with a noise term.** Free simulation, the
default of `tune`, often names a wrong delay if a sensor is noisy, without a warning. What you find is the **dead time
plus the small lags** of valve, sensor and process: a sluggish sensor makes the result too long, and no check here
shows it. See [which loss finds a delay](#Which-loss-finds-a-delay).

This example searches six delays inside a nonlinear term, compares them with a
linear model and checks the winner on a new trial. The data are synthetic and
dimensionless, with a sample period of 0.1 s. Run it with

```sh
julia --project=. examples/delay_study.jl
```

## Write down the candidates

The baseline is a linear ARX model with all six input lags. Each nonlinear
candidate has one delay ``d`` and a product of command and response.

```math
y_k = a\,y_{k-1} + b\,u_{k-d} + c\,y_{k-1}u_{k-d} + e_k
```

```julia
linear = (NARX([Y(1); [U(d) for d in 1:6]]), LeastSquares())
nonlinear(d) = (NARX([Y(1), U(d), Y(1)*U(d)]), FROLS(max_terms=3))
candidates = [linear; nonlinear.(1:6)]
```

## Hold out whole sessions

Evidence: **synthetic evidence**. Six simulated trials in three groups.

Six development trials come from three sessions. Trials from one session share
conditions, so they stay in the same fold. The score is free simulation. It works
here because the command changes at every sample and the only noise is small and
inside the process.

```julia
cv = tune(candidates, trials; groups=[:a,:a,:b,:b,:c,:c], objective=:simulation)
```

![Mean simulation RMSE for the linear model and six candidate delays](assets/delay-search.svg)

The delay of three samples, 0.3 s, matches the simulated process. The other
single-delay models are worse than the linear model, which can combine all lags.
All candidates are scored on the same samples because `tune` applies the longest
warm-up to each of them.

## Confirm on a new trial

Evidence: **synthetic evidence**. One new simulated trial, 181 targets.

Refit the winner on all development trials. Then, and only then, open the new
one. Every row below covers the same 181 targets.

| Model | 1 step | 5 steps | Free run |
|---|---:|---:|---:|
| Linear ARX | 0.0968 | 0.0970 | 0.0970 |
| Selected, 0.3 s | 0.0105 | 0.0137 | 0.0136 |

The fitted product coefficient is 0.31998. The simulated value is 0.32. The
one-step error is close to the simulated noise of 0.01, and the one-step
residuals have autocorrelations below 0.1 at the first three lags.

The candidates include the true equation here, which is never guaranteed with
real measurements. Treat the result as a check of the workflow.

## Which loss finds a delay

Evidence: **synthetic evidence**. 160 simulated repeats per case, on seeds that played no part in the choice of the advice.

A least-squares fit to noisy measurements has a pole that is too small. In free simulation a wrong delay
can make up for that, and it then beats the right one. The one-step loss alone is not safe either once the noise is strong. Add the
noise term `E(1)`, fit with [`ELS`](@ref) and compare one-step losses:

```jldoctest
julia> using NonlinearIdentification

julia> function bench(i)  # the delay is 5, and the sensor is noisy
           y, u, x = zeros(500), zeros(500), 0.0
           for k in 1:500
               y[k] = x + 0.7cos(1.7k^2 + 2.3i*k)
               u[k] = sign(sin(0.05k*(1 + 0.1i) + i))
               x = 0.95x + (k > 4 ? 0.5u[k-4] : 0.0)
           end
           Experiment(y, u, 1.0; id=i)
       end;

julia> runs = bench.(1:4);

julia> plain = [(NARX([constant(), Y(1), U(d)]), LeastSquares()) for d in 1:8];

julia> noisy = [(NARX([constant(), Y(1), U(d), E(1)]), ELS()) for d in 1:8];

julia> (tune(plain, runs).best, tune(noisy, runs; objective=:prediction).best)
(4, 5)
```

How often each search found the true delay of a slow process, with six runs of 400 to 900 samples and a deviation of
the output of about 4:

| Noise | Least squares, free run | Least squares, one step | `ELS`, free run | `ELS`, one step | `ELS` of order 2, one step |
|---|---:|---:|---:|---:|---:|
| 0.25 inside the process, in a control loop | 85 | 160 | 85 | 160 | 160 |
| 0.1 in the sensor, in a loop | 160 | 160 | 160 | 160 | 160 |
| 0.25 in the sensor, in a loop | 0 | 160 | 160 | 160 | 160 |
| 0.5 in the sensor, in a loop | 0 | 24 | 160 | 160 | 160 |
| 0.5 in the sensor, no feedback | 0 | 117 | 160 | 160 | 159 |
| 0.05 in the sensor and a slow load that is not logged | 66 | 160 | 126 | 159 | 38 |
| 0.25 in the sensor, and a valve with a time constant of 2 samples | 6 | 15 | 0 | **0** | 107 |
| 0.25 in the sensor, and a sensor with one of 2.8 samples | 0 | 1 | 0 | **0** | 111 |

The columns with `ELS` were counted with an earlier version, whose fit ended with the refits described under
[Algorithm and interpretation](innovations.md#Algorithm-and-interpretation).

**A small second lag counts as delay.** In the last two rows the recommended search never named the true
delay. The result was one sample too long with the valve and two with the sensor in all of the 64 repeats that we looked at. In 159 and 153 of the 160 repeats all six folds agreed on it, and the residuals
were never correlated at lag one. Such data can hardly tell a short lag from a delay. Candidates of order 2, with `Y(1)`, `Y(2)`, `E(1)`
and `E(2)`, were right in two thirds of these repeats, but they failed with the slow load. So search with both. If they name
different delays, report the range. If they agree, the result can still contain small lags. For a forecast this does not
matter, but do not read it as the transport time of the plant.

**Log the command that reaches the plant.** If a controller often sits at a limit and the log has its request instead of the
limited command, the searches can agree on a delay that is shorter than the dead time.

The usual checks do not show the other errors reliably either. In 60 of the 160 searches with least squares and free runs in the third row all six folds
agreed on the same wrong delay. In the first row the residuals of the wrong winners were not correlated at lag one. If the two
losses or the two estimators name different delays, trust neither before you know why. The study has one linear
process with one input, and long records. Three runs of 100 samples were too short in a separate trial, where the searches disagreed.

`E(1)` needs a single output. With several, search one at a time: build the experiment with that output, and pass
the other ones as inputs.
`julia --project=. examples/delay_noise.jl 160 40` repeats the table. With the present version that takes most of a day on one core.

## When the data cannot tell

Evidence: **synthetic evidence**. A simulated command that never changes.

Now repeat the search with a command that never changes.

```julia
flat = tune(candidates, constant_trials; groups=[:a,:a,:b,:b,:c,:c])
flat.best  # 1 for this fixture
flat.ties  # [1, 2, 3, 4, 5, 6, 7]
```

A constant input looks identical at every delay. All seven losses are
indistinguishable at this precision. `best` gives the first index at the
smallest computed loss. `ties` includes every index within
`flat.tie_tolerance` of that minimum. Rounding can therefore put a
different index first in `ties`.

A tie has one meaning: these losses are numerically equal on these targets. The
cause can be an uninformative input, as here, but also two different models that
happen to fit equally well. The reverse does not hold either. A candidate that
stands alone may still be ahead by less than the noise, so a missing tie is no
proof that the delay was identified.

With noisy data, weakly excited delays give close rather than equal losses. Look
at `cv.history[i].folds` and check whether the same candidate wins in each fold.
If neighbouring delays trade places, report the range. Agreement is no proof, see the section above. A command with frequent,
irregular changes helps to separate the delays.

For a linear model, the `find_delay` function in
[ControlSystemIdentification.jl](https://github.com/JuliaControl/ControlSystemIdentification.jl)
sweeps the input delay directly.

## Use your own recordings

Load each recording as an [`Experiment`](@ref) with a unique `id`, as shown in
[Import experiments](records.md). Use [`split_gaps`](@ref) first if samples are missing.
Express the candidate delays in samples and multiply by the sample period to
report seconds. Use `objective=:prediction` and a noise term, as above, and choose the model for
your task afterwards. Keep at least one complete recording out of the search.
