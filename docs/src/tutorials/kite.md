# What turns a kite?

A kite of 25 m² flies on a rope and pulls a generator. A computer steers it in figures of eight by pulling one side of the
wing. This page looks for the law between the steering and the turning in a real recording, made by TU Delft and
[Kitepower](https://thekitepower.com/) on 8 October 2019.

Real data differ from the simulated motor in three ways, and you will meet all of them here: the true equation is unknown,
the output has to be computed first, and a better score does not always mean a better explanation.

## The recording

The file holds nine short flights of the kite away from the winch, sampled at 10 Hz: time, heading of the kite, steering
command as a fraction, and speed of the air at the kite.

```@example kite
using NonlinearIdentification, Plots, Statistics, DelimitedFiles

file = joinpath(pkgdir(NonlinearIdentification), "docs", "src", "assets", "kite.csv")
raw, names = readdlm(file, ',', Float64; header=true)
vec(names)
```

We want the turn rate, which no sensor measured. It is the change of the heading from one sample to the next. A heading
that passes from 359° to 0° must not look like a full turn, so we wrap each difference:

```@example kite
function flight(cycle)
    rows = raw[raw[:, 1] .== cycle, :]
    turn_rate = rem2pi.(diff(rows[:, 3]), RoundNearest) ./ 0.1
    inputs = permutedims(rows[2:end, 4:5])              # one row per input
    Experiment(turn_rate, inputs, 0.1; id="cycle $(round(Int, cycle))", ynames="turn_rate",
               yunits="rad/s", unames=["steering", "airspeed"], uunits=["", "m/s"])
end

flights = flight.(unique(raw[:, 1]))
train, test = flights[1:6], flights[7:9]
test[1]
```

```@example kite
seconds = test[1].timestamps
plot(plot(seconds, test[1].y[1, :]; label="turn rate (rad/s)", color=:gray60),
     plot(seconds, test[1].u[1, :]; label="steering", color=2, xguide="Time (s)");
     layout=(2, 1), size=(760, 380))
```

The kite turns while it is steered, one way and then the other. Six flights are for the fit, three for the test.

## A law with one number

A wing that moves faster turns faster for the same steering. In published models of steered wings the effect of the steering therefore grows with the airspeed
([Fagiano and others, 2014](https://doi.org/10.1109/TCST.2013.2279592)). That is one term, the product of the two, and we fit its coefficient:

```@example kite
law = fit(NARX([U(1, 1) * U(1, 2)]), train)
```

`U(1, 1)` is input 1, the steering, one sample ago, and `U(1, 2)` is input 2, the airspeed. How good is that on the three flights that the fit has not seen?

```@example kite
alone = simulate(law, test[1])
plot(alone, test[1])
```

```@example kite
error_of(model) = mean(only(metrics(simulate(model, d), d)).rmse for d in test)
(law=error_of(law), always_zero=mean(sqrt(mean(abs2, d.y)) for d in test))
```

One number explains most of the motion. Two things are off, though: the model turns a little too late, and it misses a small
steady turn to one side.

## Would the data have found it?

Now we forget the law. The library offers the steering at three delays, the airspeed, and all their squares and products, 15 terms in all.
[`FROLS`](@ref) may choose four:

```@example kite
library = NARX(ylags=Int[], ulags=[1:3, 1:1], basis=PolynomialBasis(2))
four = fit(library, train, FROLS(max_terms=4))
selectionpath(four)
```

**The first term that it picks is the published law,** steering times airspeed, without having been told. The second one is the steady turn, which grows with the
speed. The complete equation:

```@example kite
four
```

```@example kite
(law=error_of(law), four=error_of(four))
```

The error falls by about a quarter. The two terms with the steering of three samples ago have the opposite sign of the first one. Together they react to how fast the steering
*changes*, so the model answers earlier. Perhaps the steering reached the log a little late. Perhaps the kite turns for another reason too. The data cannot say, and the report shows why:

```@example kite
design_report(library, train)
```

The steering changes slowly, so its neighbouring samples are almost the same signal, with a cosine near 1. A sum of such terms can predict well while each coefficient means
nothing on its own. The law with one number is the better explanation, and the equation with four terms the better predictor.

```@setup kite
rms_zero = mean(sqrt(mean(abs2, d.y)) for d in test)
@assert error_of(law) < 0.4rms_zero
@assert 0.65 < error_of(four)/error_of(law) < 0.85
@assert [r.term for r in selectionpath(four)] == ["steering[k-1] * airspeed[k-1]", "airspeed[k-1]", "steering[k-3] * airspeed[k-1]", "steering[k-3]"]
@assert coef(four)[1] < 0 < coef(four)[3] && coef(four)[4] > 0
```

## What this does not show

- **It is a replay, not a forecast.** Both models read the measured steering and airspeed of the whole flight. To predict the turn
  rate one second ahead you would need the steering of the next second. [Forecast](@ref) shows how to keep the two apart.
- **It is one flight on one day.** The test flights came minutes after the others, with the same kite in the same wind.
  Whether the number −0.2 holds for another kite needs another recording.
- **A computer steered.** Steering and turning influence each other in a loop. See [Use recordings from a control loop](@ref).

!!! details "Evidence: unresolved"
    An illustration with recordings that were used while the package was developed. They are no fresh evidence for its quality. The full
    study of this flight, with its limits, is listed in [Other tests](@ref).

!!! details "Data and licence"
    M. Schelbergen, R. Schmehl, B. Buchholz, J. Breuer and J. Peschel, TU Delft and Kitepower B.V.,
    [Kite power flight data acquired on 8 October 2019](https://doi.org/10.4121/19376174),
    [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: nine traction phases (cycles 1 to 6 and 41 to 43), four of the columns, steering divided by 100, times
    counted from the start of each cycle, and all values rounded. The turn rate is computed on this page. The setup of 2019 does not represent today's Kitepower systems, and
    no endorsement is implied.
