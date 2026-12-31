# Load your recordings

An [`Experiment`](@ref) holds one uninterrupted recording with a fixed time between samples. Make one for every run.
The package never lets the end of one run act on the start of the next.

## From vectors and matrices

```@example records
using NonlinearIdentification

speed = [0.0, 0.1, 0.4, 0.6, 0.7]
throttle = [2, 3, 4, 5, 5]
Experiment(speed, throttle, 0.1; id="run 1",
           ynames="speed", yunits="m/s", unames="throttle", uunits="V")
```

First the output, then the input, then the time between samples in seconds. Names and units are optional, but they make every
printed equation easier to read.

- **Several channels:** pass matrices with one channel per row. If your matrix has one channel per *column*, as from a table or
  MATLAB, add `orientation=:samples`.
- **No input:** `Experiment(y, nothing, Ts)`.
- **A piece of a run:** `Experiment(d, 1:500)`.

## From a table

Load DataFrames.jl, CSV.jl or any other package that speaks [Tables.jl](https://github.com/JuliaData/Tables.jl), and name the columns:

```@example records
using DataFrames
table = DataFrame(t=[0.0, 0.5, 1.0], force=[1.0, 2.0, 3.0], position=[0.0, 0.1, 0.3])
from_table(table, 0.5; outputs=:position, inputs=:force, time=:t,
           yunits="m", uunits="N", id="press 1")
```

## Gaps, restarts and several runs in one log

[`split_gaps`](@ref) cuts a raw log at missing values, jumps of the clock and changes of the run, and tells you why:

```@example records
readings = [1.0, 2.0, NaN, 4.0, 5.0, 7.0, 8.0]
parts = split_gaps(readings, 1:7, 1.0; timestamps=[0, 1, 2, 3, 4, 6, 7], id="sensor")
```

Use `parts.records` for the fit. Set `min_samples` to drop pieces that are shorter than your largest lag. For a table with
several runs pass `run=:column`, and use `parts.groups` later to keep the pieces of one run together.

If the log is cut at almost every row, something is wrong with the clock, and a message says what:

- **Another unit.** The package expects seconds. Divide milliseconds by 1000.
- **Dates.** Count from the first row: `seconds = (table.time .- first(table.time)) ./ Dates.Second(1)`, after `using Dates`.
- **Jitter or rounded times.** Allow it with `atol`, in seconds. A camera with 30 pictures a second and times in whole milliseconds needs `atol=0.001`.

### One long log

Perhaps you have no separate runs, only one long log that falls into pieces. The pieces next to each other are alike, so do not test on every third one. Label them by time, for example by day or in
four blocks, and give these labels to every function that compares models:

```@example records
pieces = 12                                              # length(parts.records) of your log
blocks = [ceil(Int, 4i / pieces) for i in 1:pieces]      # to pass as groups=blocks
join(blocks, ", ")
```

## Look before you fit

A stuck sensor or a run in another unit gives no warning, and it can spoil a fit to all runs. Plot every run with `plot(record)`, and compare two numbers:

```@example records
longest_hold(v) = maximum(diff([0; findall(!iszero, diff(v)); length(v)]))

bar(i) = 5 .+ sin.(0.2i .* (1:50))
stuck = bar(2); stuck[30:end] .= stuck[30]
logs = [bar(1), stuck, 100 .* bar(3)]
[(range=round.(extrema(v); digits=1), longest_hold=longest_hold(v)) for v in logs]
```

The second sensor got stuck, and the third run is in kPa instead of bar.

## A sensor that reports late

If a reading reaches your computer later than it was measured, it has two clocks. Use each for its own job:

- **To learn how the plant works,** put every reading at the time it was *measured*. The plant responded to the real flow, not to the last packet.
- **To judge a forecast,** use only what had *arrived* at that moment. [`align_input`](@ref) works that out.

```@example records
decisions = 0.0:5.0
measured_at, readings = [0.0, 1.0, 2.0], [10.0, 20.0, 30.0]
align_input(decisions, measured_at, readings; received_at=[0.1, 3.0, 2.0], max_age=1.0)
```

[A messy log](@ref) uses this in a complete example. A model fitted to arrived values forecasts well, but its coefficients do not describe the plant.

## A slow sensor beside a fast input

A temperature is read every five seconds, and the heater is logged every second. Do not repeat the last temperature to fill the
rows, because that adds a delay that is not there. Make one row per *reading*, and give the heater of the last five seconds as five inputs:

```@example records
using Random

function furnace(seed; n=1500)                       # the heater acts after 4 s
    rng = Xoshiro(seed)
    x, heater = zeros(n), fill(30.0, n)
    for k in 2:n
        heater[k] = rand(rng) < 0.05 ? 100rand(rng) : heater[k-1]
        x[k] = 0.93x[k-1] + (k > 4 ? 0.1heater[k-4] : 0.0) + 0.02randn(rng)
    end
    read_at = 5:5:n                                  # one temperature every five seconds
    temperature = [21 + x[k] + 0.05randn(rng) for k in read_at]
    inputs = [heater[k - age] for age in 0:4, k in read_at]
    Experiment(temperature, inputs, 5.0; id="run $seed", ynames="temperature",
               unames=["heater $age s ago" for age in 0:4])
end
runs = furnace.(1:6)

# The heater `s` seconds before a reading. The newest five belong to the reading itself.
ago(s) = U(s ÷ 5, s % 5 + 1)
after(delay) = NARX([constant(); Y(1); ago.(delay:delay+4); E(1)]; contemporaneous=1:5)
tune(["$d s" => (after(d), ELS()) for d in 1:7], runs; objective=:prediction)
```

Two things matter here. `contemporaneous=1:5` allows the heater values since the last reading. Without it the model cannot see the last five seconds and finds a delay that is too long. And pick the heater values by their *time*, not by counting rows:
if the heater log has lost some rows, all later ones move, and the delay comes out wrong without a warning. `align_input(times .- age, t, heater; received_at=t, max_age=2.0).values` does it for one age, with `times` of the readings and `t` of the
heater rows.

## Numbers

- Pass the numbers as they were recorded. `Float32` signals stay `Float32`, and the package takes their coarser rounding into account.
- A small variation on a high level is hard for any fit, for example a temperature of 300 K that moves by 0.01 K. Subtract the level
  first, or let [`fit_scaling`](@ref) and [`apply_scaling`](@ref) do it with numbers from the training runs only.
- Seconds since 1970 are too coarse for fast signals. Count from the start of the run.

## Too many readings

A slow process and a fast logger give a hundred readings in which hardly anything happens. The noise is then larger than the movement from one reading to the next, and a fit sees little else. Take the mean of every fifty readings:

```@example records
seconds = 0:0.1:600
oven(t) = 25 - 5exp(-t / 200)
fast = Experiment(oven.(seconds) + 0.05randn(Xoshiro(1), length(seconds)), fill(60.0, length(seconds)), 0.1; ynames="temperature", unames="heater")
downsample(fast, 50)
```

A mean has less noise than a single reading. If you only pick every fiftieth reading, a fast vibration can look like a slow movement. In a mean it hardly can, if its period is shorter than the mean. Three rules:

- **Allow the input of the same instant** in the equation, `NARX(ylags=1:2, ulags=0:2, contemporaneous=1)`, because the means of the inputs cover the time in which the output moved.
- **Do not take too many readings.** Keep about ten means in the time that the output needs to react, and more than twenty in a swing. In a simulation with a time constant of 100 readings, means of 10 gave an error of 2 to 3 %, means of 50 one of 12 to 16 %.
- **Calculate squares and products first.** The heat of an alternating current follows the mean of its square, and not the square of its mean.

!!! details "How well is this tested? (implemented)"
    The examples run whenever this page is built, and tests cover import, splitting, alignment and rejected input.
