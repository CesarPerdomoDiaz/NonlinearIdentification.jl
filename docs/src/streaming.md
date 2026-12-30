# Fit a stream without storing its history

Evidence: **implemented**. Tests cover updates, resets and gaps. No hard real-time guarantee is implied.

```jldoctest
julia> using NonlinearIdentification

julia> s = NARX([U(1),U(1)^2]); d = Experiment([0.,2.,6.,12.],[1.,2.,3.,4.],0.1);

julia> state = OnlineQR(s,d);

julia> for k in 1:length(d)
           push!(state,d.y[1,k],d.u[1,k])
       end

julia> only(fit(state).equations).coefficients ≈ [1.,1.]
true

julia> reset_history!(state); push!(state,0.,20.); state.nrows
3
```

Use one vector per signal group for multiple channels. Passing an entire
`Experiment` to `push!` starts a separate trial. For consecutive chunks,
stream the individual samples. If a sample is lost, a lag can quietly
span the wrong physical delay. Pass acquisition times in seconds to
check each step and cumulative drift against the initial sample.

```jldoctest
julia> using NonlinearIdentification

julia> d = Experiment([0.],[0.],0.1);

julia> s = OnlineQR(NARX([U(1)]),d;on_gap=:reset);

julia> for t in (0.,0.1,0.2,0.5,0.6)
           push!(s,2.,1.;timestamp=t)
       end

julia> (s.nrows,s.gaps,s.seen)
(3, 1, 2)
```

By default a timestamp discontinuity throws before the update. The
optional `on_gap=:reset` restarts warm-up after a forward jump larger
than 1.5 sample periods, retaining fitted rows without aging them over
the gap. The count `gaps` records automatic restarts. A duplicate,
late packet or off-grid step within 1.5 periods still fails. Use
`reset_history!` at a known trial boundary or clock reset. Untimed input
requires explicit gap handling. Do not mix timed and untimed samples
within one history. A shared timestamp cannot detect delays between
sensors or prove that a value was available at forecast time. Check
these separately before forming a sample. A failed sample is excluded
from all outputs. A value that a basis function cannot take, such as a
negative input under `log`, stays in the lag history of a model with past
values. Later samples then fail too, until `reset_history!`. With timestamps and
`on_gap=:reset` the state starts a new history by itself.

Each new eligible observation inserts one augmented row by Givens rotations.
With `forgetting=λ`, the row from j eligible steps ago has weight
`λ^j`. A fixed ridge penalty therefore becomes relatively more important
as the effective history shortens. `fit(state)` extracts a snapshot.
`fit(state,FROLS(max_terms=5))` repeats selection on its compressed design.
Pass `horizon=h` to `OnlineQR` for direct forecasts. Compare the estimate
**before** incorporating a new observation when measuring online performance.
Storage does not grow with record length. Snapshot costs and numerical
drift still depend on dictionary size, conditioning and precision. No
hard real-time guarantee is implied.

### An input that stops moving

Evidence: **numerically verified**. Fits to 1,000 synthetic streams, compared with solutions in extended precision.

With forgetting, a closed valve or a heater that is off loses its information like
any other old row. Its last movement soon weighs almost nothing beside the new
rows, and their rounding can destroy what is left of its gain.

Each snapshot estimates this rounding error. It warns `:ill_conditioned` if some gain
may be off by more than 1 %, and its effect at the largest value of the term by more
than 1 % of the standard deviation of the output. The mean and the standard deviation are
weighted like the rows. The limit does not contain the level of the output, but the rounding
does. The warning therefore comes earlier if the output is far from zero. There is one exception. If the output varies by less than about 2e-10
of its level at `λ = 0.98`, or 4e-7 at `λ = 0.99999`, any rounding would count, so there is no warning. Without forgetting there is none at all.
An online fit of a frequency of 1e7 Hz that responds by 1e-6 Hz had a gain that was off by up to 14 % in a
separate check, while `fit` was right. Subtract such a level before you `push!`. The table holds for
a model with a constant, one past output and two inputs. With more terms or with powers the
warning comes earlier, for the square of a temperature near 293 after 6 to 13 instead of 22 to 25.
Without a constant, an input that rests away from zero gets no warning, because it acts as the
constant.

| The input rests | Output varies by 1.6 around | First warning, rows since the stop times `log(1/λ)` |
|---|---|---|
| at zero | 0 | 47 to 60 |
| at zero | 294 (kelvin) | 36 to 49 |
| at zero | 101,325 (pascal) | 24 to 37 |
| at a level like that of its earlier movement | 0 or 294 | 32 to 35 |
| at a level like that of its earlier movement | 101,325 (pascal) | 25 to 34 |
| at 293 after moving by 1 | any of these | 22 to 25 |

`julia --project=. perf/online_idle.jl onset` prints these ranges for `λ` from 0.5 to 0.999.
For `λ = 0.98` the rows with an output near 0 mean about 2,600, 1,600 and 1,100 samples. An input
at exactly zero is dropped after about `460/log(1/λ)` rows. Its coefficient is then 0, with
`:rank_deficient`. Both warnings end when the input moves again.

This is an estimate and **not a guarantee**. Do not rely on the gain of an input that
has stopped. Take it from an earlier snapshot, or fit without forgetting. The 1,000
random streams stop at zero and at levels, with ramps, glitches, fill values, load changes
and outputs near 0 to 100,000. None of 99,386 snapshots without a warning had a wrong gain
in the sense above. The largest error was 0.06 %. The warning concerns the whole model: in
251 of 7,174 full fits that had it, the gain of a *moving* input was wrong. In 4,906 of them
every gain was still right to 0.1 %. Two commands repeat these counts:

```sh
julia --project=. perf/online_idle.jl 11001 11500
julia --project=. perf/online_idle.jl 11501 12000 units
```

The warning concerns rounding only. A closed valve with a little sensor noise, or an
input that shrinks to nothing, gets the gain that fits its last tiny movements best. It
can have any size and has no warning. `FROLS` does not warn about a term that it leaves
out, and a resting input is easily left out.

**Remove fill values before `push!`, and start a new state if one got in.** One value `f` in a
term of degree `q` outweighs ordinary data near 1 for about `2q*log(abs(f))/log(1/λ)` rows. With
`λ = 0.98` and a linear term that is about 900 rows for -9999 and 4,600 for 1e20. In this time the
gain is close to 0, and the gains of other inputs can be wrong too. **The warning does not cover
this time.** It can be missing, and it ends long before the gain has recovered, because the
solution of the spoiled record is computed correctly.

An output that stays at exactly zero fades too. After about `700/log(1/λ)` such rows
`FROLS` stops with `:underflow`, and so does least squares while an input still moves.

### A control loop that holds its setpoint

Evidence: **synthetic evidence**. 200 simulated PI loops per row.

Stop updating once the response to the last setpoint move has settled. Input and output still move then,
but with sensor noise only, and the controller ties them together. With forgetting the fit soon describes
the controller and not the plant, although nothing has stopped. The table has the median input gain
of 200 simulated PI loops with sensor noise, by the number of samples since the setpoint stopped. The true gain is 0.5.

| Forgetting | 0 | 100 | 300 | 1,000 | 3,000 | One-step error at the end |
|---|---:|---:|---:|---:|---:|---:|
| 0.98 | 0.504 | 0.531 | 0.983 | 3.523 | 3.645 | 0.0203 |
| 0.995 | 0.503 | 0.505 | 0.514 | 0.775 | 3.322 | 0.0201 |
| 1 (none) | 0.503 | 0.503 | 0.504 | 0.505 | 0.509 | 0.0267 |

With white noise inside the process, and none in the sensor, the gain stays near the true one and mainly
spreads. A slow load disturbance can bias it the other way, and while the setpoint still moves. No loop
of the table had a warning, and the one-step error is *smaller* with the wrong gain, so neither shows the
fault. Keep the snapshot, and call [`reset_history!`](@ref) before you go on with the next move.
The [closed-loop page](closed_loop_workflow.md) explains the bias.
`julia --project=. perf/online_idle.jl setpoint` prints the table.

### Fit multiple supports from the same rows

Evidence: **implemented**. Tests cover separate fits from one joint factor.

Push samples as the sensor gave them, or whole records from [`standardize`](@ref), which remember
the level that they lost. A sample from which you subtracted a level yourself does not say so. Two
copies of one sensor on a high level can then count as two signals, without a warning.

Accumulate the union of the regressors once. Pass a smaller dictionary
to `fit` to obtain a separate snapshot. Use the same lag convention as
at construction, including for direct models.

```julia
d = Experiment(sin.((1:18)./3), cos.((1:18)./2), 0.1)
state = OnlineQR(NARX([constant(), U(1), Y(1), Y(4)]), d; horizon=3)
push!(state, d)
recent = fit(state, NARX([Y(1), U(1), constant()]; warmup=4))
older = fit(state, NARX([Y(4), U(1), constant()]))
```

For repeated extraction, resolve the columns once. Constructing the
plan does not require any eligible observations.

```julia
plan = OnlineSubset(state, NARX([Y(4), U(1), constant()]))
before = fit(plan)
push!(state, 0.1, 0.2)  # one more synchronous sample
after = fit(plan)
```

The plan follows the same estimator across updates and history resets.
Earlier snapshots remain detached. The column indices and permission
list add storage outside the estimator's `max_bytes` budget. A plan
keeps its estimator alive. Construct a fresh pair for each training fold.

Both supports discard six initial samples per segment. Without
the explicit warmup the recent model would use more rows and is
rejected. Solver indices refer to the requested order. Each output
must have a nonempty subset of its own terms, with identical basis
functions. Use pure functions and keep their parameters fixed.

The state fixes the horizon, resets, row weights and measured channels.
Use separate states for different masks or training folds. If scaling
is needed, estimate it on a training prefix and apply the same frozen
transform to all samples and forecast histories. Poor conditioning
can change forecasts even when numerical ranks agree. A larger joint
factor may make extraction slower and may use more space when there
is little overlap between dictionaries.

### Distinguish acquisition time and delivery time

Evidence: **synthetic evidence**. A paired simulation with a deliberate early-access control.

In `examples/delayed_online.jl`, commands are known immediately. The
sensor releases all outputs in a block at the last acquisition in that
block. At clock t the estimator can ingest only the first
`block * fld(t,block)` samples of the current record. Pass each delivered
output with the input and timestamp from its **acquisition**. Keep the
latest commands separately for forecasting. Score a stored forecast
only when its target arrives.

The input-only replay passes an empty output history and `output_age=3`
for its three-command window. The autoregressive example in
`examples/delayed_feedback.jl` instead feeds the measured output prefix
and the actual age into [direct forecasting](direct.md). Both assume
ordered delivery without missing packets. The clock determines which
equation can run, independently of any forecast errors. By default, separate QR
states train all eight lags. After including the example, use
`DelayedFeedback.study(;shared=true)` for the joint factor. Run
`examples/shared_feedback_qr.jl` for the gap and cost checks and
`python -B examples/verify_shared_feedback_qr.py` for independent
scaled forecast checksums.

Run the paired replay with a fresh CSV path and NumPy.

```sh
julia --project=. examples/delayed_feedback.jl feedback.csv
python -B examples/verify_delayed_feedback.py feedback.csv
```

The last prediction column intentionally uses output values before
delivery for a negative control. Its mean RMSE is 0.114 instead of 0.155.
That advantage is the effect of premature access. It is not deployable.


### Select delayed models before calibrating bands

Evidence: **implemented**. The example is a simulation. This page reports no coverage result.

For the synthetic example in `examples/feedback_selection.jl`, prepare
one subset for each output age. Force the intercept and delivered
output in the **subset's** order. FROLS selects three further terms
from the commands and their squares. The following assumes the example
has been included and `training` holds independent (output, input) pairs.

```julia
bank = DelayedFeedback.bank(true; prepared=true)
state = only(bank.states)
for (y, u) in training
    push!(state, Experiment(y, u, 1.0))
end
solver = FROLS(max_terms=5, forced=[1, 2])
models = [fit(plan, solver) for plan in bank.plans]
```

Freeze the models before calibration. Treat one complete unit as one
score by taking the maximum absolute error over all 24 rolling forecasts.
For 19 calibration units and 90% nominal coverage use the 18th smallest
maximum. A separate quantile at each origin controls a different event.
Calibration and test units must be exchangeable for the usual split
conformal interpretation. An offset appearing only at test time can
break that condition.

The example works in raw coordinates. If you center the input, a
squared standardized feature can represent a different candidate from
a raw square. The difference matters during sparse selection even if
the full polynomial dictionaries span the same space. The example
changes the command **log** while preserving the controller and outputs.

Run the paired simulation and its dense reference with

```sh
julia --project=. examples/feedback_selection.jl
OPENBLAS_NUM_THREADS=1 python -B examples/verify_feedback_selection.py
```
