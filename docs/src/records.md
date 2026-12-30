# Import experiments

Each `Experiment` represents one uninterrupted recording. Build a separate
object for every run. Model fitting forms lagged rows independently in each
record, so the end of one run cannot supply history to the next.

Evidence: **implemented**. Tests cover import, splitting, alignment and the rejected inputs described here.

```jldoctest
julia> using NonlinearIdentification

julia> y = Float32[0, 0.1, 0.4, 0.6];

julia> samples = Float32[2 5; 3 6; 4 7; 5 8];

julia> d = Experiment(y, samples, 0.1; orientation=:samples, id="run-1",
                      ynames=:speed, yunits="m/s",
                      unames=[:drive, :load], uunits=["V", "N"],
                      availability=[:scheduled, :measured]);

julia> (length(d), size(d.u), eltype(d.y))
(4, (2, 4), Float32)

julia> h = prefix(d, 2);

julia> (size(h.y), h.timestamps)
((1, 2), [0.0, 0.1])
```

By default a matrix has one channel per row. Set `orientation=:samples` to
transpose both matrices at import. Vectors always represent one channel.
A column from a table or a MATLAB file is an `n × 1` matrix. Without that
keyword it becomes one sample of `n` channels, and the first fit reports a
trial that is too short.
Use `Experiment(y, nothing, Ts)` for a process without external inputs.
Float32 channels retain their type when all channels are Float32. Other
real inputs use Float64. In a table, one column of another type, such as a count, makes the record Float64. Each channel still remembers in what precision it came, because
[rank decisions](equations.md) depend on it. So pass the numbers as they were recorded, without
converting them first, and cut a record with `Experiment(d, 1:n)`.
Julia itself turns `[a'; n']` into `Float32` if `a` is, and a count `n` above 16,777,216 loses digits. Write
`Real[a'; n']`, or import a table, which keeps the number type of every column. The constructor copies data and metadata. Preserve
the recorded values and use a separate trial for any transformation.

Rescale signals before import if conversion would turn a nonzero sample
into zero or a finite sample into infinity. `Experiment`, `InputPlan` and
direct history arrays reject these values. `split_gaps` drops the row as
`:invalid_signal`. A fresh sample with this problem gets `:invalid` from
`align_input`. A representable subnormal remains a valid measurement.

Use the same sample period, channel names, order and units across trials.
Sample periods and timestamps are in seconds. Time defaults to a regular
grid starting at zero. Supply one timestamp per row to detect acquisition
gaps. The default tolerance accounts for rounding at the timestamp's
magnitude, and for 1e-8 of a period, since a clock with an offset keeps the rounding of it near zero. `atol` permits additional absolute jitter below half a period.
Choose a tolerance from the recorder's precision. For rounded times take the whole unit of rounding, since both ends of a step are rounded:
`atol=0.001` for a camera of 30 pictures a second with its times in whole milliseconds. A large value can hide
irregular sampling. Import checks the interval between consecutive samples
and the distance from the grid anchored at the first timestamp. For example,
with a 1 s period and `atol=0.01`, the samples at 0, 1.006 and 2.012 s
pass the interval test but the third sample is 0.012 s late. `Experiment`
rejects that record. `split_gaps` starts a new record at the third sample
and logs `:clock_drift`. Internal time splits use the parent grid for
validation. The original measurements and timestamps remain unchanged. A piece that you cut with `Experiment(d, samples)`
keeps its times too. Its `atol` can grow, to twice that of `d` at most, since its grid starts at another sample.

The timestamps also determine when an input plan becomes usable. A decision
rounded forward can admit a late packet. `Experiment`, `split_gaps` and
`align_input` therefore require finite timestamps to be exactly representable
in Float64 seconds. Subtract the same epoch from all clocks in the original
precision. If quantization is necessary, round decisions toward the past
and deliveries toward the future, then check the resulting grid. A tolerance
on the sampling grid does not authorize later deliveries.

The per-input availability labels are `:measured` (the default),
`:scheduled` and `:forecast`. These labels describe the supplied signal.
To perform a forecast, provide values that were available at the prediction
origin. Replaying a measured input trajectory gives a conditional simulation.
An input at lag zero still needs explicit permission in the specification.

## Detect interrupted records

```jldoctest
julia> using NonlinearIdentification

julia> audit = split_gaps([1., 2., NaN, 4., 5., 7., 8.], 1:7, 1.0;
                          timestamps=[0, 1, 2, 3, 4, 6, 7], id="sensor");

julia> [d.id for d in audit.records]
3-element Vector{String}:
 "sensor[1-2]"
 "sensor[4-5]"
 "sensor[6-7]"

julia> (only(audit.dropped).index, only(audit.breaks).reason)
(3, :irregular_step)
```

`split_gaps` removes invalid signal rows and nonfinite timestamps. A time
gap or clock reset starts a new record while retaining both valid endpoints.
Indices in `ranges`, `dropped` and `breaks` refer to the raw data. Set
`min_samples` to at least the largest candidate lag plus one for one-step
estimation. Shorter fragments appear as `:short_segment` in the drop log.
An entirely invalid input yields an empty record collection. Exclude it
explicitly and retain the audit. A table with a signal column of nothing but text
gives an error that names the column. No filtering, interpolation or sorting is
performed.

Look at the fields one by one, since printing the whole result writes every sample.
If every step is a break, or no record is left with `min_samples`, look at `breaks`
first. Either the clock is in milliseconds or another unit than seconds, or it jitters or is rounded and needs `atol`. For the second
case `split_gaps` and `Experiment` name a tolerance that is large enough.

## Look at each run before the first fit

The package cannot know that a sensor is stuck or that one run was logged in another
unit. Such a run gives no warning, and it can move the delay and the coefficients of a
fit to all runs. Two numbers per run show most cases: the range, and the longest stretch
of equal readings.

```jldoctest
julia> longest_hold(v) = maximum(diff([0; findall(!iszero, diff(v)); length(v)]));

julia> bar(i) = 5 .+ sin.(0.2i .* (1:50));

julia> stuck = bar(2); stuck[30:end] .= stuck[30];

julia> logs = [bar(1), stuck, 100 .* bar(3)];

julia> [(round.(extrema(v); digits=1), longest_hold(v)) for v in logs]
3-element Vector{Tuple{Tuple{Float64, Float64}, Int64}}:
 ((4.0, 6.0), 1)
 ((4.0, 6.0), 21)
 ((400.4, 600.0), 1)
```

The last run is in kPa. For the `records` of `split_gaps` use `vec(d.y)`. In a raw log one
empty cell makes the range `(NaN, NaN)`, so split first.

A long stretch can also be a sensor at its limit or a quiet process, so look at the
plot before you drop anything. After a fit the same faults show in the loss of one run
beside the others, in free simulation and in the residual correlations of
[`diagnostics`](@ref).

Set a distinct `id` per source log, including when a logger restarts at row 1.
When every entry of `runs` identifies one run, the default prefix is its label.
For example, importing six rows from `runs=fill(:rigA,6)` gives `"rigA[1-6]"`
if all six survive together. With several runs or no run labels the default
prefix remains `"trial"`. Pass `id="trial"` explicitly to preserve older IDs.
Reusing a prefix and row range across logs can make a swapped plan or score
look valid. Group fragments of the same acquisition together for validation.
`tune`, `compare_direct`, `selection_stability`, `calibrate_runs` and
`assess_direct` warn when several fragments share a prefix and no labels were
given. So do `assess_run` and `run_interval` when the new record
is a fragment of a run that trained or calibrated the band, and
`selection_stability` when its `probe` is one. With labels, as always in
`assess_unit`, nothing is checked: give every fragment the label of its run. They identify a fragment by an ID that ends in its row range, such as
`"rigA[1-6]"` on up to six samples. A piece that `Experiment(d, 1:n)` cuts from a run or a fragment
gets such an ID too. Renaming the records removes this protection. Two separate runs whose names
look like row ranges can warn without cause. Label the runs in every such case.

## Import a table

Load the optional Tables.jl package in your own analysis environment.
Use strings or symbols for output, input, time and run column names.
For example, `run="missing"` names a column while `run=missing` is invalid.
Select the columns in physical channel order. Each row represents one
sample and the time column must contain numeric seconds.

```julia
using NonlinearIdentification, Tables
table = (t=[0., 0.5, 1.0], force=[1., 2., 3.], position=[0., 0.1, 0.3])
d = from_table(table, 0.5; outputs=:position, inputs=:force,
               time=:t, yunits="m", uunits="N", id="experiment-1")
```

For a logger that stacks several acquisitions in one table, use
`split_gaps` directly. Supply `run` even if the recorder never resets
its clock. Here a lost measurement divides run A into two fragments.
Keep both fragments in the same validation fold.

```julia
using NonlinearIdentification, Tables
logger = (batch=repeat(["A","B","C"];inner=30), time=collect(0.:89.),
       drive=sin.(0.:89.), position=cos.(0.:89.))
logger.position[14] = NaN
a = split_gaps(logger,1.;run=:batch,time=:time,outputs=:position,inputs=:drive,
               yunits="m",uunits="N",min_samples=5)
# a.ranges == [1:13,15:30,31:60,61:90]
# a.groups == ["A","A","B","C"]
choices = (ar=NARX([Y(1)]), arx=NARX([Y(1),U(1)]))
r = compare_direct(choices,a.records;groups=a.groups,horizon=2)
```

Rows stay in acquisition order. Adjacent valid rows from different runs
start new histories with a `:run_change` entry. Dropped rows also break
the history. `a.ranges[i][k]` gives the original row of target `k` in
fragment `i`. The extra `groups` vector is returned when run identifiers
are supplied. If several acquisitions share equipment and the aim is
generalization to another machine, group by machine instead.

## Which clock to use when a channel arrives late

Evidence: **synthetic evidence**. One simulated tank with a known gain, one training record and one test record.

A late channel has two clocks: when the value was measured and when it reached
the computer. They answer different questions, so use each for its own job.

* **Estimate the plant on acquisition time.** The plant responded to the flow
  that acted on it, not to the last packet delivered. Put every measured value
  at the time it was acquired and fit there.
* **Judge a forecast on delivered values.** Rebuild with [`align_input`](@ref)
  what the predictor knew at each origin, and score the equation on that.

Fitting on delivered values instead treats an old measurement as the forcing. In
this example the flow has a gain of 0.3 and its packets arrive 0.13 s late on a
0.1 s grid.

```jldoctest
julia> using NonlinearIdentification, Random

julia> function tank(seed; n=800)
           rng = Xoshiro(seed)
           t = 0.1 .* (0:n-1)
           flow, level = zeros(n), zeros(n)
           for k in 2:n
               flow[k] = 0.9flow[k-1] + 0.4randn(rng)
               level[k] = 0.8level[k-1] + 0.3flow[k-1] + 0.02randn(rng)
           end
           delivered = align_input(t,t,flow;received_at=t .+ 0.13,max_age=0.3).values
           (; t,flow,level,delivered)
       end;

julia> record(x,signal,id) = only(split_gaps(x.level,signal,0.1;timestamps=x.t,id,min_samples=20).records);

julia> spec = NARX([Y(1),U(1)]);

julia> train, test = tank(1), tank(2);

julia> acquired = fit(spec,record(train,train.flow,"train"));

julia> delivered = fit(spec,record(train,train.delivered,"train"));

julia> gain(m) = round(m.equations[1].coefficients[2];digits=2);

julia> gain(acquired), gain(delivered)
(0.3, 0.16)

julia> arrived = record(test,test.delivered,"test");

julia> [round(r.rmse;digits=2) for r in scorecard(["acquired" => acquired,"delivered" => delivered],
                                                  arrived;horizons=[1],simulation=false)]
2-element Vector{Float64}:
 0.17
 0.16

julia> round(hac_uncertainty(spec,record(train,train.delivered,"train");lags=10).stderr[2];digits=2)
0.02

julia> [round(r.rmse;digits=2) for r in scorecard(["acquired" => acquired,"delivered" => delivered],
                                                  arrived;horizons=[5],simulation=false)]
2-element Vector{Float64}:
 0.33
 0.42
```

The delivered fit forecasts slightly better, because it learned to use old
values. That makes it a fair predictor, but its coefficients are not plant gains.
Neither the forecast error nor the standard error reveals the bias. The gain is
wrong by 0.14 with a standard error of 0.02.

For several steps ahead, fit the predictor on delivered values with
[`fitdirect`](@ref) at that horizon. It uses nothing that arrived after the origin.
Do not score an ordinary fit at `horizons=[5]` for this purpose: it reads the flow
delivered after each origin, and that can reverse the ranking, as the last two
numbers show.

This works when the acquisition time of every value is known. A constant unknown
delay is a different problem, see [Search for delays](delays.md).

## A sensor slower than the inputs

Evidence: **synthetic evidence**. Six simulated records of one furnace with a known delay.

A temperature may be read every 5 s beside a heater that is logged every second. `split_gaps` then cuts at every missing
reading and leaves records of one sample. Repeating the last reading fills the rows, but it adds a delay of its own
that no warning shows. Make one row per reading instead, and give the heater of the last five seconds as five input channels.

```jldoctest
julia> using NonlinearIdentification, Random

julia> function furnace(seed; n=1500)
           rng = Xoshiro(seed)
           x, heater = zeros(n), fill(30.0,n)
           for k in 2:n
               heater[k] = rand(rng) < 0.05 ? 100rand(rng) : heater[k-1]
               x[k] = 0.93x[k-1] + (k > 4 ? 0.1heater[k-4] : 0.0) + 0.02randn(rng)
           end
           read = 1:5:n
           (; heater, read, temperature=[21 + x[k] + 0.05randn(rng) for k in read])
       end;

julia> records = map(1:6) do i
           r = furnace(i)
           inputs = [r.heater[max(1,k-age)] for age in 0:4, k in r.read]
           Experiment(r.temperature,inputs,5.0; id="run $i")
       end;

julia> ago(seconds) = U(seconds ÷ 5, seconds % 5 + 1);

julia> after(d) = NARX([constant(); Y(1); ago.(d:d+4); E(1)]; contemporaneous=1:5);

julia> cv = tune([(after(d),ELS()) for d in 1:9],records; objective=:prediction,refit=true);

julia> cv.best
4

julia> b = only(cv.model.equations).coefficients;

julia> round.((b[2],sum(b[3:7])/(1-b[2])); digits=2)
(0.7, 1.43)
```

The delay of 4 s is right, and so are the pole over five seconds, ``0.93^5 = 0.70``, and the static gain, ``0.1/0.07 = 1.43``.
With the last reading repeated every second the same search named 6 s. The noise term and the one-step loss are there
for the reasons given in [Which loss finds a delay](delays.md#Which-loss-finds-a-delay): with free runs and least squares, a furnace in a control loop got a wrong delay
in 34 of 40 repeats of a separate check at a sensor noise of 5 % of the deviation, and in none with these. With more noise they fail too, in 7 of 40 at 14 % and in 25 of 40
at 22 %, so look if the folds agree.

- *A second input* gets the next five channels: `U(s ÷ 5, 5 + s % 5 + 1)`.
- *Lost readings:* give the rows with their times to `split_gaps`, with a period of 5 s.
- *Lost rows of the heater, or a log with a clock of its own:* the example counts rows, and every lost one shifts
  all later inputs. In four more examples, each of six runs with about 0.4 % of the rows lost, the delay came out as 6 to 8 s instead of 4, without a warning.
  Take each age by time instead, with one row of `inputs` from `align_input(times .- age, t, heater; received_at=t, max_age=2.0).values`. Here
  `times` are those of the readings and `t` those of the heater rows. Give the rows to `split_gaps`, which drops those without an input.
- *A forecast* needs the heater up to the next reading.

## What did the sensor deliver by the forecast origin?

Evidence: **numerically verified**. Tests compare the held values with a separate search over all packets, including reordered ones.

A logged acquisition timestamp can precede delivery. Replay a single input
separately for each run. Specify a maximum acceptable age measured since
acquisition. This limit is a physical assumption to document before model
selection. Here the second packet arrives after the third.

```jldoctest
julia> using NonlinearIdentification

julia> grid = collect(0.:5.);

julia> a = align_input(grid,[0.,1.,2.],[10.,20.,30.];received_at=[0.1,3.,2.],max_age=1.);

julia> isequal(a.values,[missing,10.,30.,30.,missing,missing])
true

julia> (a.status[1],a.source[4],a.age[4],a.status[5])
(:unavailable, 3, 1.0, :stale)

julia> split_gaps(1.:6.,a.values,1.;timestamps=grid).ranges == [2:4]
true
```

A packet received exactly at a decision is available. If processing must
finish first, supply the time when the value becomes usable. No time
tolerance admits a future packet. Use comparable seconds on a common
clock, rebasing very large timestamps before converting to floating point.
Keep `source`, `age` and `status` for the audit. The age limit is inclusive.
The comparison uses the supplied seconds before rounding the elapsed time.
A stale sample can therefore display an age equal to the limit. Use
`status` to decide whether a sample was usable. An invalid newer
measurement blocks the hold until another valid measurement arrives.
Use one call per independently timed channel. Split at acquisition
boundaries **before** alignment so a previous run cannot seed a new one.

Holding the latest available measurement describes the information
available to a predictor. A stale measurement can be a poor substitute
for the forcing that acted on a physical plant, so do not estimate plant
coefficients from the held values. This procedure does
not synchronize clocks, infer delays or reconstruct missing dynamics.
With Tables installed, run `examples/timed_sensors.jl` to compare this
workflow with premature access to sensor packets on identical targets.

```@docs
Experiment
History
prefix
split_gaps
align_input
from_table
```
