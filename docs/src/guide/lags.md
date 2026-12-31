# Find lags and delays

How far back must the equation look, and how long does an input take to act? Both questions are answered by trying several
candidates and scoring them on runs that the fit has not seen.

## How many lags?

[`tune`](@ref) takes a list of candidates. Here they are linear models with one to four lags of the output and two to eight of the input:

```@example orders
using NonlinearIdentification, Random

function process(seed; n=500)     # two output lags, and the input acts after three samples
    rng = Xoshiro(seed)
    u, y = randn(rng, n), zeros(n)
    for k in 5:n
        y[k] = 1.5y[k-1] - 0.7y[k-2] + u[k-3] + 0.5u[k-4] + 0.1randn(rng)
    end
    Experiment(y, u, 0.05; id="run $seed")
end
runs = process.(1:4)

candidates = [(na, nb) for na in 1:4 for nb in 2:2:8]
linear(na, nb) = (NARX(ylags=1:na, ulags=1:nb), LeastSquares())
search = tune(["$na and $nb" => linear(na, nb) for (na, nb) in candidates], runs)
```

A name before each candidate, `"2 and 4" => ...`, makes the table easier to read. The best has two lags of the output and four of the input, which is right.

Several orders usually score almost the same. Take the shortest one that you cannot tell from the best. If the winner lies at the
edge of the list, extend the list. Finding the linear orders first is a good start, because a model with too few lags often loses to a longer linear one.

**With a noisy sensor plain least squares likes long equations,** since many old readings average the noise. It then picks more output lags than the process has, however long the list is. Search with noise terms instead, as in the next section.

```@setup orders
@assert candidates[search.best] == (2, 4)
```

## How long is the delay?

Now a slow process with a noisy sensor. The input acts after five samples:

```@example delay
using NonlinearIdentification, Random

function bench(seed; n=600)
    rng = Xoshiro(seed)
    u = repeat(rand(rng, -1:1, n ÷ 20), inner=20)
    x = zeros(n)
    for k in 6:n
        x[k] = 0.95x[k-1] + 0.5u[k-5]
    end
    Experiment(x + 0.5randn(rng, n), u, 1.0; id="run $seed")
end
runs = bench.(1:4)

with_delay(d) = (NARX([constant(), Y(1), U(d), E(1)]), ELS())
search = tune(["delay $d" => with_delay(d) for d in 1:8], runs; objective=:prediction)
```

A delay of 5 wins, in every fold, and it is right. Two details make this work:

- **`objective=:prediction`** scores one step ahead. The default is a free run, and in a free run a wrong delay can make up for other errors.
- **`E(1)` with [`ELS`](@ref)** takes the noise of the sensor into account, see [Correct for a noisy sensor](@ref).

A plain search without them often names the wrong delay, without a warning:

```@example delay
plain(d) = (NARX([constant(), Y(1), U(d)]), LeastSquares())
wrong = tune(["delay $d" => plain(d) for d in 1:8], runs)
wrong.names[wrong.best]
```

```@setup delay
@assert search.best == 5 && wrong.best != 5
```

## What the result means

- **It is the dead time plus every small lag.** A valve that needs a moment to open or a sluggish sensor makes the delay longer, and
  no check here can separate them. Search also with `Y(1)`, `Y(2)`, `E(1)` and `E(2)`. If the two searches differ, report the range.
- **Look at the winner of each fold,** the line under the table. If neighbouring delays trade places from fold to fold, the data do not decide.
- **An input that hardly changes cannot reveal a delay.** With a constant input all candidates tie. Frequent, irregular steps are best.
- **Log what really reached the plant.** If a controller asks for more than the valve can give, log the limited value.
- **For linear models** there is also `find_delay` in [ControlSystemIdentification.jl](https://github.com/baggepinnen/ControlSystemIdentification.jl).

In a study with 160 simulated repeats, this search found the delay of a slow process in all repeats with sensor noise,
in and out of a control loop. With an extra lag of about two samples in the valve or the sensor it never did, and nothing in the result showed it.

!!! details "How well is this tested? (synthetic evidence)"
    The examples are simulated. The study used one linear process, six runs of 400 to 900 samples and 160 repeats per case. Its search with `ELS` was
    counted with an earlier version of the estimator. The numbers are on the page
    [Which delay did we identify?](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/delays.md) of the branch `research`.
