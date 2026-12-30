# Fitting a model with innovations

Suppose the previous prediction error affects the next observation. In the
equation below, the input also changes the size of that effect.

Evidence: **implemented**. Tests cover the estimator, its stopping reasons and the probe. Building the manual checks the example.

```math
y_k = a y_{k-1} + b u_{k-1} + c u_{k-1}^2
    + d e_{k-1} + f u_{k-1} e_{k-1} + e_k .
```

An innovation is the difference between the observed output and its causal
one-step prediction. The unknown current innovation has unit coefficient.
Only lagged innovations can appear in the dictionary. Set each trial's
unavailable innovation prefix to zero and keep it out of the objective.
That is what a prediction does. A fit [estimates it](innovations.md#The-start-of-each-record).

## A complete fit

```jldoctest
julia> using NonlinearIdentification, Random

julia> rng = MersenneTwister(237);

julia> u = 2 .* rand(rng, 1200) .- 1;

julia> v = 0.025 .* randn(rng, 1200); v[1] = 0; y = zero(u);

julia> for k in 2:length(y)
           x = u[k-1]
           y[k] = 0.45*y[k-1] + 0.35*x + 0.20*x^2 +
                  (0.32 + 0.12*x)*v[k-1] + v[k]
       end

julia> trial = Experiment(y, u, 1.0);

julia> spec = NARX(Term[Y(1), U(1), U(1)^2, E(1), U(1)*E(1)]);

julia> result = fit(spec, trial, ELS());

julia> result.converged && last(result.trace).rank == 5
true

julia> first(innovations(result.model, trial)) == 0
true
```

Here `v` generates synthetic observations and stays outside the estimator.
Use `result.trace` to inspect the coefficients, step length, numerical rank,
condition number and stopping decision of every pass. An additive ARMAX model
uses only linear lag terms such as `Term[Y(1), U(1), E(1)]`. Several input
channels and multiple trials are supported. Each fit has one output.

## Products in the noise terms

Evidence: **synthetic evidence**. A registered count, `julia --project=. perf/noise_products.jl 239000001 1000`: nine simulated processes in three designs,
all 27 with the same 1,000 series of random numbers. The intervals count each model as one case.

With `U(1)*E(1)` an error of the innovation is multiplied at each sample by a gain that depends on the input. If the gain
is above one at some level and the input stays there, the one-step prediction runs away. The coefficients can look
right, and the training record need not show it if the input never rests at that level for long. Such terms are
not rare: a process whose pole depends on the input, measured with sensor noise, has them.

`ELS` therefore looks at the gain at every level that the training input has had, and gives `:possible_noninvertibility`
if one lets an error grow. Call `innovation_check(model, d)` for a new record `d`, since its input can reach other
levels. The field `level_gain` is the largest growth per sample while the inputs stay where they are. An input that
alternates between two sound levels can still let an error grow, which the call shows on a record with such an input.

In the count a model was bad if its one-step error on a new record, with the input held for 20 samples on average, was more than ten times
that of the true equation. For seven processes whose noise terms follow the input 1,678 of 20,924 models were bad, and 1,650 of these had the warning, 98.3 % (97.6 to 98.8 %). It is cautious: 5,648 of all 20,924 models had it, and 3,998 of these were not bad there. The true equation of these processes never got it. If the noise terms hold an
output or the square of an innovation, such as `Y(1)*E(1)`, the warning is less sure. It came for 63 of 87 bad models, 72.4 % (62.2 to 80.7 %), and for 263 of 2,913 others, 9.0 % (8.0 to 10.1 %). The true equation got it too, in 38 of 3,000 records, 1.3 % (0.9 to 1.7 %), and longer
records do not change that. Outliers in the noise raise that. Try such a model on several new records before you rely on it.

The warning speaks of the noise terms, not of the others. They have done their work once the bias is gone, so
you can leave them out. One step ahead the rest predicts from measured values only and cannot run away, at the price of a larger error.
If one step is all you need, a least-squares fit of the same terms is as good or better, since that is what it
minimizes. For several steps and for simulation the gains that `ELS` found are the better ones, without its noise terms. Such
forecasts feed on their own values, though, and can still run away if a nonlinear plant leaves the range of its record:

```jldoctest
julia> using NonlinearIdentification, Random

julia> function flow(seed; n=400)           # the pole follows the flow, and the sensor is noisy
           rng = Xoshiro(seed); x, u, level = zeros(n), zeros(n), 0.0
           for k in 1:n
               k > 1 && (x[k] = (0.8 + 0.15u[k-1])*x[k-1] + 0.3u[k-1] + 0.1)
               rand(rng) < 0.05 && (level = 2rand(rng) - 1)
               u[k] = level
           end
           Experiment(x .+ 0.25 .* randn(rng,n),u,1.0; id="flow $seed")
       end;

julia> plant, noise = [constant(),Y(1),U(1),U(1)*Y(1)], [E(1),U(1)*E(1)];

julia> d = flow(24); r = fit(NARX([plant;noise]),d,ELS());

julia> r.converged, r.warnings
(true, [:possible_noninvertibility])

julia> new = flow(101; n=2000);

julia> rmse(m) = round(only(metrics(predict(m,new),new)).rmse; sigdigits=2);

julia> without = fitted(NARX(plant),d,only(r.model.equations).coefficients[1:4]);

julia> rmse(r.model) > 100, rmse(without)
(true, 0.32)
```

Longer records are the other cure. If you need the noise terms, collect more data at the levels that the input will hold.

## How well are the coefficients determined?

Evidence: **synthetic evidence**. One count of simulated records, `julia --project=. perf/els_errors.jl 242000001 1000`. Its conditions were written down before it ran, and it met them.
A stricter form of one, a warning in each of ten designs of short runs, failed in one design, see below.

The result has a standard error for each coefficient in `stderr`, and their `covariance`. They are `NaN` if the fit warns
`:possible_noninvertibility`, which is common with products in the noise terms, or `:start_not_estimated`. They count that the
innovations respond to the coefficients. A regression that takes the innovations as known gives wrong ones, too large
for some models and far too small for others. An interval of 95 % reaches about 1.96 standard errors to both sides. It assumes that the equation is right, that the innovations are white
with one variance, and that the terms were fixed in advance, not chosen on the same data.

A model can predict well while its coefficients mean nothing. Take a process with one pole and give the model
two. The second pole and a zero of the noise model can then cancel, wherever they lie:

```jldoctest
julia> using NonlinearIdentification, Random

julia> function sensor(seed; n=2000)          # one pole at 0.8, white sensor noise
           rng = Xoshiro(seed); u, x = randn(rng,n), zeros(n)
           for k in 2:n
               x[k] = 0.8x[k-1] + u[k-1]
           end
           Experiment(x .+ 0.5 .* randn(rng,n),u,1.0; id="run $seed")
       end;

julia> one, two = NARX([Y(1),U(1),E(1)]), NARX([Y(1),Y(2),U(1),U(2),E(1),E(2)]);

julia> function second_pole(seed)            # coefficients of Y(1) and Y(2), and the loss beside that of the right model
           a, b = fit(one,sensor(seed),ELS()), fit(two,sensor(seed),ELS())
           ratio = last(b.trace).loss/last(a.trace).loss
           round.(only(b.model.equations).coefficients[1:2]; digits=1), round(ratio; digits=2), b.warnings
       end;

julia> second_pole(1)
([0.3, 0.4], 1.0, [:undetermined_coefficients])

julia> second_pole(2)
([0.6, 0.1], 1.0, [:undetermined_coefficients])

julia> second_pole(3)
([0.2, 0.5], 1.0, [:undetermined_coefficients])

julia> r = fit(one,sensor(1),ELS());

julia> round.(only(r.model.equations).coefficients; digits=3), round.(r.stderr; digits=3), r.warnings
([0.8, 0.998, -0.793], [0.002, 0.008, 0.014], Symbol[])
```

All three models have a pole near 0.8, a static gain near 5 and good one-step predictions. The second pole is not there.
Do not read a coefficient, and no pole either, of a model with `:undetermined_coefficients`. Fit again with one lag less of `Y`, `U` and `E`. If
the loss hardly rises, as here, keep the smaller model. More data does not help, since the term has nothing to
determine. In a search with `tune` the larger model can win by such a small margin. Then the warning is in `refit_warnings`.

The warning compares the model with a second fit that has one lag less of the output, the innovations and each input with several lags. If
that one describes the record nearly as well, and the last lags are loose or claim to be needed far more than they are, the warning comes.
In the count it came in 1 of 49,000 fits of 49 cases with the right terms, up to fourth order, with products, on high levels, in control loops, after gaps, in step tests and while something cools. In small sets of
short runs it came more often, at most in 57 of 1,000 for 10 runs of 30 samples. With needless lags it came in 99.7 to 100 % of the fits, in 24 cases with 200 samples or more. With 100 samples it missed 138 of 1,000, 13.8 % (11.8 to 16.1 %). In 121 of these misses the interval of a needless term leaves zero, so without the warning the needless lag looks real.

It also comes if the input has almost no effect or rarely moves. Then the model can be right, and the
record does not say so. For the poles 0.9 and 0.6 with an input that stays at each level for 20 samples that was so in 8.0 % (6.5 to 9.8 %) of the fits.

**An input that repeats itself, or a controller that remembers,** needs one long record. With many records or gaps the errors are then too small, often far too small. The fit warns `:start_follows_input`, but it often misses a controller, see [below](innovations.md#The-start-of-each-record). In the
count eight designs with square waves, sines and a square wave as the set point of a loop covered the pole in only 8.6 to 80.9 % of the fits, and two loops with a PI controller the coefficient of `U(1)` in 75.9 and 90.9 %. The warning came in 10,000 of these 10,000 fits, and in 1 of 56,999
with the other inputs. In ten designs of 10 to 100 runs of 14 to 40 samples with square waves and sines the pole was covered in 3.5 to 90.2 %, and the warning came in 90.6 to 100.0 % of the fits. With random inputs such
runs covered the coefficients of the process in 91.9 to 95.5 %, and the warning came in 0.1 to 2.8 %.

With one noise lag, intervals of 1.96 standard errors covered the coefficients of the process in 92.9 to 96.4 % of the fits that have them, and those of the noise in 88.5 to 99.3 %, in 34 cases. Many of them have records whose start
matters: several step tests, cooling, control loops, up to 200 short runs, and 1 or 2 % of the readings lost. Some have a signal on a high level, up to 2,000 times what it varies by, such as a pressure in pascal. With several noise lags it was 92.5 to 97.0 % for the process and 92.9 to 96.4 % for the noise. With products in the noise terms a right model often has
no standard errors, here in 173 and 427 of 1,000 fits of two cases. **Some single short experiments do worse:** a ramp and a cold start, and for the noise term a step test. Their errors come out somewhat too small, as the last three rows show:

| Poles, sensor noise | Record, input | `Y(1)` covered | `E(1)` covered |
|---|---|---:|---:|
| 0.8 | 2,000, white | 93.8 % (92.1 to 95.1 %) | 94.0 % (92.4 to 95.3 %) |
| 0.9 | 6,000 with 2 % lost, stays for 10 samples | 95.6 % (94.1 to 96.7 %) | 94.6 % (93.0 to 95.8 %) |
| 0.95 | 100 runs of 40, white | 94.3 % (92.7 to 95.6 %) | 92.9 % (91.1 to 94.3 %) |
| 0.95 | 6,000 with 2 % lost, control loop | 94.1 % (92.5 to 95.4 %) | 95.4 % (93.9 to 96.5 %) |
| 0.9 and 0.6 | 2,000, white | 95.7 % (94.3 to 96.8 %) | 95.0 % (93.5 to 96.2 %) |
| 0.98 and 0.7 | 2,000, white | 93.9 % (92.2 to 95.2 %) | 94.3 % (92.7 to 95.6 %) |
| 0.8, 0.7 and 0.6 | 2,000, white | 95.9 % (94.5 to 97.0 %) | 94.7 % (93.1 to 95.9 %) |
| 0.95 and 0.8 | 2,000, stays for 20 samples | 93.5 % (91.8 to 94.9 %) | 95.7 % (94.3 to 96.8 %) |
| 0.9 and 0.6 | 20 step tests of 100 | 94.2 % (92.6 to 95.5 %) | 93.9 % (92.2 to 95.2 %) |
| 0.9 | one step test of 200 | 93.4 % (91.7 to 94.8 %) | 90.1 % (88.1 to 91.8 %) |
| 0.95 | one cold start, 400 | 90.5 % (88.5 to 92.2 %) | 84.6 % (82.2 to 86.7 %) |
| 0.9 | one ramp in 200 | 89.1 % (87.0 to 90.9 %) | 86.9 % (84.7 to 88.9 %) |

So with one short experiment take an interval as somewhat too narrow, and repeat the experiment if a coefficient matters. All but 1 of the 57,000 fits with the right terms settled, and all but 7 of 22,500 with needless
ones. If only the last stage does not settle, the solution of the refits stands, with the warning `:start_not_estimated` and without standard errors. It predicts well, but its noise terms are biased. Then try fewer noise lags or longer records.

## Algorithm and interpretation

The method follows the extended least squares procedure of
[Billings and Chen (1989)](https://doi.org/10.1080/00207178908953473). It
differs in five ways.

* **Selection.** Their procedure selects noise terms again at every
  iteration, by error reduction ratio. Here every noise term you propose
  stays in the equation. Only the deterministic terms can be selected, once.
  Propose few noise terms and compare alternatives on held-out records.
* **When selection stops.** The selector compares `min_err` with the ratio of
  a single term. [Equations](equations.md) explains the difference.
* **Step rule.** They apply every refit in full. Here a pass can apply part
  of a refit or take a Newton step, as described below.
* **Convergence test.** It uses the two changes in step 4.
* **Last stage.** Once the refits have settled, with zeros before each record, the fit goes on to the maximum of the likelihood, see step 5.

1. Fit a deterministic one-step equation. By default this uses every
   deterministic term. With `ELS(selector=FROLS(max_terms=3))`, selection
   runs once on the deterministic subdictionary. Forced indices count only
   the deterministic terms. The full dictionary still determines the common
   warm-up. Save the initial residual sequence separately for each trial.
2. Keep the chosen terms and all proposed stochastic terms in original
   dictionary order. The indices in `result.support` refer to that original
   dictionary. Rebuild the design using the previous innovation sequences
   and refit the coefficients by ordinary least squares. The difference
   from the current coefficients is the correction. All of it is applied,
   unless full refits overshoot as described below.
3. Recompute the innovations causally using the new coefficients and the
   current iteration's earlier innovations. Record the resulting one-step
   mean squared error. This differs from the temporary regression loss.
4. Repeat steps 2 and 3. Stop when two changes, both divided by the RMS
   innovation, fall at or below `tol`. `parameter_change` is the RMS change
   in the one-step predictions if the complete correction were applied to
   the current regressors. `innovation_change` is the RMS change in the
   innovations, divided by the step length. RMS and MSE use the declared
   weighting. With `weighting=:records`, each trial contributes equally.
5. Go on from there to the maximum of the likelihood, in which the innovations before each record are unknown, see
   [below](innovations.md#The-start-of-each-record). The pass before has the reason `:settled` in the trace.

Both ratios are free of units, and so is the rank check in step 2.

### The start of each record

Evidence: **numerically verified**. The tests compare the maximum and the covariance with a likelihood of their own on dense matrices.

The noise terms of the first predicted samples need innovations from before the record. Nobody knows them. With zeros the first
innovations are wrong, and the error dies out like the noise model does. In one long record that hardly matters. But it comes again
in every record, always in the same direction, and a gap starts a new record.

The last stage therefore maximizes the likelihood of the outputs after the first ones, in which these innovations are unknown and as large as all others. A Kalman filter
gives it: at each sample it holds the best estimates of the last innovations and how sure they are.

One thing more is needed. The last output before the first prediction contains the last of the unknown innovations, and if a controller runs, the
input has answered it already. So the unknown innovations depend on the first values of the record. This link is the same for all records of
one experiment. The fit estimates it: the mean of the unknown innovations is linear in the first readings that the terms use, and a share of their
variance is left. For a random input and for a proportional controller that is right, and you need not know the controller. With few records weak priors hold these
numbers near zero. A record in which nothing happens, such as the zeros of a plant that is off, is left out of this stage.

**When the first readings say too little.** A square wave or a sine shows its phase only after a while, and with it where the process was when the record
began. A PI controller remembers outputs from before the record. The fit does not know that. With many short records, or after gaps, the standard errors then come
out too small, for a fast square wave far too small, and the coefficients a little wrong. Use one long record without gaps there, or an input that is random. An input that
is slow beside the process does no harm either.

With five records or more the fit looks for signs of this. It starts the recursion with zeros at up to 3,000 samples within the records and asks if the next ten inputs, or
five or three if there are few samples, explain the innovations before better than the outputs do. If they take away more than a twentieth of the variance that is left, it warns
`:start_follows_input`. With too few samples to look it says `:start_unchecked`.

That finds inputs that repeat themselves, except some that do little harm. **It often misses a controller that remembers.** Three simulated loops (synthetic evidence, counted with a version shortly before this one) had a PI controller tuned by the textbook, a dither of twice the sensor noise on the
set point, and 2 % of the readings lost. With a pole at 0.98 the interval of `U(1)` held the true value in 81 of 100 fits with 6,000 samples, 81.0 % (72.2 to 87.5 %), and in 46 of 60 with 20,000, 76.7 % (64.6 to 85.6 %). With a pole
at 0.99 and 20,000 samples it was 25 of 40, 62.5 % (47.0 to 75.8 %). No fit warned, and the interval of `Y(1)` was right. So if a PI controller ran and the recording has many gaps, take the
intervals as too narrow. The warning can also come without need, for a slow sine or by chance in very short runs.

With little data the likelihood of a noise model is often highest on the edge of invertibility. A weak prior, for a single noise lag `(1 - c^2)^1.5`, keeps it off
the edge if all noise terms are plain lags such as `E(1)`. On a long record it moves nothing. The stage starts from the refits, from
the noise terms of pure sensor noise, and from regressions with a given noise model, and keeps the highest maximum. Without the last one, fits in a loop around a slow process could end at a pole near zero.

**What it costs.** This stage and the standard errors take most of the time of a fit. Each coefficient and each number of the start needs several runs
through the data, and with several records there are more such numbers the longer the noise lags are. On a laptop with one thread, 3 terms and 10,000 samples took about 0.1 s, and 17 terms with 20 records of
500 samples 6 s. Hourly data with `Y(24)` and `E(24)`, 2,000 samples, took 1 s as one record and 9 s in eight pieces.

### How much can a converged fit still move?

Evidence: **numerically verified**. Float64 refits outside the package measured the moves on synthetic Float32 records.

With equal row weights and `n` rows, a complete refit with
`parameter_change` equal to `r` moves no coefficient by more than `r*sqrt(n)`
of its least-squares standard error.

The iteration also stops once a complete correction would move the
predictions by less than their rounding error. With `p` terms, that bound is
`p*eps(Float64)` times the RMS output. The change in the innovations does not
count then, because the inverse recursion can amplify rounding. The trace
reports both changes as measured. Its `limit` is the bound that applied,
divided by the RMS innovation. The coefficients that pass the test are the
ones returned, without another refit. The bound refers to them as they stand
in `last(result.trace).coefficients`, in Float64.

The iteration uses Float64 for Float32 records too. Near the solution a
complete refit can multiply an error by -2 to -110, depending on the process
(`perf/els_convergence.jl multiplier`). Coefficients rounded at
every pass would then never settle. The model of a Float32 record gets its
coefficients rounded once, at the end. The rank check still uses the
precision of the data, because that decides which columns it can tell apart. It takes the innovations as known, so it does
not see a pole and a zero that cancel, see [How well are the coefficients determined?](innovations.md#How-well-are-the-coefficients-determined?)

That last rounding matters only when the innovations are small beside the
output and the record is long. The table gives the largest shift by rounding
over four Float32 records of 100,000 samples with an output level of 1, in
standard errors:

| Poles | Sensor noise | Single coefficient | Worst combination of coefficients |
|---|---|---|---|
| 0.7 | 1e-2 | 1.2e-5 | 0.00051 |
| 0.7 | 1e-3 | 1.8e-5 | 0.012 |
| 0.7 | 1e-4 | 6.7e-6 | 0.054 |
| 0.95 and 0.8 | 1e-2 | 2.8e-5 | 0.0018 |
| 0.95 and 0.8 | 1e-3 | 2.6e-5 | 0.018 |
| 0.95 and 0.8 | 1e-4 | 2.6e-5 | 0.18 |

The last column describes quantities that depend on several coefficients, such
as the predicted level. Subtract the level from the output, or import the data
in Float64, when such a difference matters. Do not refit from the rounded
coefficients to check them. A refit multiplies the rounding. With the poles 0.95
and 0.8 and a noise of 1e-3 it moved a coefficient by up to 0.012 standard errors
and a combination by 1.8, and with a noise of 1e-4 a combination by 18. `perf/els_convergence.jl rounding` repeats all this.

### When a full refit overshoots

Evidence: **synthetic evidence**. Forty simulated records in each of eight cases.

Applying the whole correction can overshoot. White sensor noise on a slow
process is the common case. If `x[k] = a*x[k-1] + u[k-1]` is measured with
white noise, the equation in measured outputs has the noise term
`-a*e[k-1]`. For `a` above about 0.7, repeated full refits no longer settle.
At 0.9 they alternate between two wrong values of the pole.

The iteration compares each correction with the previous one through their
effect on the predictions. If a full refit leaves more than half of the
previous correction with the opposite sign, the next step is shortened to
the length that would have cancelled it, had the response been linear. The
length is computed again at every pass and never exceeds one. `step` in the
trace records the fraction applied. A short step cannot pass for
convergence, because the test uses the complete correction.

On synthetic records of 2,000 samples with a unit-variance white input, poles
of 0.5, 0.7, 0.8 and 0.9 and sensor noise of standard deviation 0.5 or 1, all
40 fits in each of the eight cases converged, in at most 41 passes over all stages.
The RMS error of the pole was 0.0009 at pole 0.9 with noise 0.5.

### When shortened refits fail

Evidence: **synthetic evidence**. One hundred simulated records in each row, and a separate solver on 20 of them.

One step length cannot serve two modes that need very different ones. A
correction can also turn to a new direction, be applied in full and land on
an unstable inverse recursion. The first attempt has failed when the design
loses rank after the first pass, when the innovations diverge, when their RMS
exceeds 100 times that of the deterministic start, or when all `maxiter` passes
are used and there were at least ten. The limit of 100 does not apply with a
finite `max_innovation`.

The fit then goes back to its deterministic start and tries once more, with
`maxiter` new passes. The pass that ended the first attempt has the reason
`:restart` in the trace. The second attempt adds three rules.

* It halves a step, up to ten times, while the step raises the RMS innovation
  by more than a factor of 1.5.
* If a correction is more than half as large as the previous one, it tries a
  Newton step. At a solution every regressor is orthogonal to the
  innovations. A refit solves this condition with the lagged innovations held
  fixed. The Newton step also counts how the innovations respond to the
  coefficients. If no Newton step makes enough progress, the pass applies a
  refit. `update` in the trace is `:newton` or `:refit` accordingly.
* A user function that raises an error or returns NaN or `Inf` at a trial step
  rejects that step. If it does so at every step of a pass, the fit ends with the
  warning `:failed_function` and prints a message, with the error if there was one.
  It blames the function only if its arguments were finite. If the innovations had
  exceeded the limit of 100 before that, the fit warns `:unstable_innovations` as well.
  Divergence under a finite `max_innovation` is final, also in the first attempt. That
  attempt takes no shorter steps, and growing innovations may have led the function out
  of its domain. An undefined value then ends it with both warnings.

Rounding can decide how a failing fit ends. On records with bursts of up to 10,000 times the noise
the same call stopped at `:maxiter` on one operating system and with `:diverged` on
another. Neither reported convergence.

An error that a function raises in the first attempt reaches the caller. Only a
`DomainError`, `OverflowError` or `DivideError` during the recursion counts as an undefined
value, and the fit goes on. So a function with a limited range, such as a table, should raise a
`DomainError` or return NaN outside it. A user function must return the same value for the same arguments. If it fails on some calls
only, the fit may report unstable innovations without naming the function.

An ordinary pass runs once over the data. With `p` terms, a pass of the second
attempt can take up to `p + 15` such runs. A pass of the last stage takes about `p + 5q`, from two starting points, and three passes from a third one check them. All of 300 records with poles at 0.8,
0.7 and 0.6 settled.

### Cost of a second attempt

Evidence: **implemented**. Timed on one Ryzen 5 5500 with Julia 1.13.5.

With 2,000 samples and third-order models a fit that settled in the first attempt took 79 ms, and one that
needed the second 172 to 405 ms, with a median of 196 (`perf/els_convergence.jl cost`).

Both attempts solve the same condition and pass the same convergence test.
The table gives 100 synthetic Float64 records per row, with a white input of
unit variance and white sensor noise. For a second-order process the noise terms
have the coefficients of the process with the opposite sign.

| Process | Noise sd | Samples | Needed the second attempt | Converged | Median passes |
|---|---|---|---|---|---|
| pole 0.9 | 2 | 2,000 | 23 | 100 | 30 |
| pole 0.9 | 3 | 8,000 | 56 | 100 | 27 |
| pole 0.95 | 2 | 2,000 | 53 | 100 | 33 |
| pole 0.98 | 4 | 2,000 | 83 | 100 | 33 |
| `x[k] = 1.5x[k-1] - 0.7x[k-2] + u[k-1]` | 0.5 | 2,000 | 100 | 100 | 27 |
| poles `0.9exp(±0.5i)` | 1 | 2,000 | 100 | 100 | 30 |
| poles 0.9 and 0.6 | 0.5 | 2,000 | 100 | 100 | 33 |
| poles 0.95 and 0.8 | 1 | 2,000 | 100 | 100 | 45 |
| poles 0.98 and 0.7 | 1 | 2,000 | 100 | 100 | 42 |
| poles 0.8, 0.7 and 0.6 | 1 | 2,000 | 100 | 100 | 43 |
| poles 0.9, 0.8 and 0.7 | 1 | 2,000 | 100 | 100 | 54 |
| poles 0.9 and `0.9exp(±0.4i)` | 1 | 2,000 | 100 | 100 | 60 |

The first two stages settled in all fits of the first eight rows, and in 99, 97, 93 and 85 of the last four. In the others the last stage started from the deterministic fit. It took
6 to 18 passes in the median, at most 75.

With pole 0.9, all 100 records also converged for each noise level of 1, 1.5, 2
and 3 with 500, 2,000 and 8,000 samples. The slowest fit of all needed 143
passes over all stages. 100 successes in 100 still allow a
true rate of 96%. The same records all converged in Float32 and on Julia 1.10.14 too. The table is from Julia 1.13.5 on Windows. Rounding can change the numbers of passes a
little on another version or processor.

As a check, a separate solver that applies 5% of every refit was run on 20
records of each process except the row with 8,000 samples and the last
two. It settled on all 20 for the first-order processes, on 18 to 20 for the
next three, and on only 8 to 11 for the other three. Wherever it settled, it
gave the coefficients of the pass `:settled` to within 1e-8. `perf/els_convergence.jl` repeats
these runs.

### Noise models that repel refits

Evidence: **synthetic evidence**. Thirty simulated records of one published counterexample.

Write the noise model as `C(q)e[k]`, with `C(q) = 1 + c1/q + c2/q^2 + ...`.
[Ljung (1977)](https://doi.org/10.1109/TAC.1977.1101552) relates the
convergence of the recursive form of this method to a **positive-real
condition**, that `1/C - 1/2` has a positive real part at every frequency.
This is the same as `abs(C - 1) < 1`. The noise terms must have a gain below
one at every frequency. White sensor noise on a first-order process with a
stable pole always satisfies it. The condition is sufficient, not necessary.
The second-order processes in the table break it at high frequencies. Yet
refits of 5% settled on 58 of 60 records from the first three of them.

If the real part of `C` is negative where the output has most of its power,
refits of any length can move away from the solution, even when the noise
model is invertible.
[Ljung, Söderström and Gustavsson (1975)](https://doi.org/10.1109/TAC.1975.1101078)
gave the first counterexamples. The process
`y[k] = -0.9y[k-1] - 0.95y[k-2] + e[k] + 1.5e[k-1] + 0.75e[k-2]` is of this
kind. The real part of `C` is negative over the frequencies that carry 86% of
the output power.

Newton steps do reach the solution. With 3,000 samples all 30 synthetic fits
converged, in 21 to 32 passes and without a warning. The coefficients were
within 0.039 of the true ones. One more complete refit of the first stage, computed outside the
package, moved the predictions by less than 1e-8 of the RMS innovation. Yet
refits of 5% that started 0.001 away from the solution moved further away in
all 30 records (`perf/els_convergence.jl repel`). A converged fit here therefore does not mean that repeated
refits, or a recursive estimator, would settle on the same data.

### Limits of the estimate

Evidence: **synthetic evidence**. Random simulated models. Physical records were not studied.

Finite-sample estimates can be biased, and too many lags leave some of them undetermined
([how to see it](innovations.md#How-well-are-the-coefficients-determined?)). Extended least squares can oscillate,
converge to a poor solution or become unstable, particularly under feedback.
The algorithm gives no maximum-likelihood guarantee. One-step error can rise
between iterations. The second attempt makes failure rarer and gives no
guarantee either.

Over random models of first and second order all 4,680 fits converged, with 25 to 2,500 samples (`perf/els_convergence.jl short`). That does not make their
coefficients right: a short record can have more than one solution, and little to say about any of them.

The last stage keeps noise terms that are plain lags invertible, with their zeros inside the unit circle. If it does not settle, the solution of the refits
stands, and on a short record that can have a zero outside. In 1,200 records it never came to that: a pole at 0.9 with sensor noise of standard
deviation 2 and 40 or 80 samples, and a pole at 0.98 with noise 4 and 80 or 200 samples (`perf/els_convergence.jl noninvertible`). Such a fit would carry
`:possible_noninvertibility`, so check `warnings` as well as `converged`.

### When a fit fails

Evidence: **numerically verified**. Tests compare the probe gains with the formula and provoke each reason in the table.

Check `result.reason` and `result.warnings` before using the fitted model.
A failed fit retains the last candidate for inspection. If initialization
itself diverges, `result.model` is the initial deterministic model, the trace
is empty and `result.initial` identifies the record and invalid sample.

| Reason | Meaning |
|---|---|
| `:converged` | Both changes satisfied the tolerance, or the complete correction fell below rounding. |
| `:maxiter` | The iteration budget ended first, in both attempts if `maxiter` is at least ten. |
| `:initial_divergence` or `:diverged` | An innovation exceeded the specified cap, grew too large for the next refit, or an arithmetic failure occurred during the causal update. With the warning `:failed_function` a user function raised an error or returned NaN or `Inf` for finite arguments. |
| `:rank_deficient` | The design with the noise terms lost rank. After the first pass this is often a sign of an unstable inverse recursion. Look for a jump of `loss` in the trace. |
| `:no_deterministic_terms` | The selector found no usable deterministic term, for example because the input is constant at zero. |

A finite `max_innovation` is your limit, so the first pass beyond it ends the
fit. There is no second attempt after that. A design that lacks rank on the
first pass also ends the fit, because no later pass can add the missing
information.

`innovation_check(model, trial)` probes the sensitivity of the inverse
recursion to a perturbation of a past innovation, holding the measured
inputs and outputs fixed. At up to three origins it applies a positive
impulse of size `cbrt(eps(T)) * maximum(abs, e)`, or `cbrt(eps(T))` output
units if every innovation is zero. The impulse follows the units of the
output, so a change of units leaves the gains alone. It reports the
largest normalized change across the probes and across their final
warm-up-length windows. If the latter gain is at least 0.99, inspect the
noise model for poor invertibility. The default probe spans up to 96 samples
and requires at least twice the warm-up. `level_gain` covers what the impulse misses if the gains of
the noise terms follow the inputs, see [Products in the noise terms](innovations.md#Products-in-the-noise-terms). If they follow outputs or
innovations, as with `Y(1)*E(1)` or `E(1)^2`, growth goes undetected more often. The result is a sensitivity diagnostic, never a proof of
invertibility. The estimator reports the same checks per trial.

The probe carries the signed change divided by the impulse separately
from the measured prediction. For `y[k] = b + c e[k-1] + e[k]`, the gain
at step `j` is `abs(c)^j`, independent of the output level `b`. This avoids
losing the change when a large deterministic term is added. Normalized
changes use Float64. Products retain the cross term of the finite
perturbation, even where a first derivative would be zero.

An `:underresolved` result has NaN gains and gives the affected sample in
`first_invalid`. `ELS` adds `:underresolved_probe` and keeps its stopping
reason. The screen checks for underflow, cancellation and poorly resolved
basis arguments or results. It tracks rounding in products and sums through
later lags. A cancellation within eight spacings of the largest contribution
is suspect if rounding or a user basis could have affected it. The guard
uses the coarsest precision involved. Exact zeros can still propagate
through a periodic response. A genuinely flat callback can look like
a lost response. Callbacks see arguments at the working
precision of `innovations`. The probe cannot verify their internal
arithmetic.

A sound noise model with a **function of an innovation**, such as
`basis(:sat, tanh, E(1))`, usually ends as `:underresolved` too. The response to the
impulse dies out, and after a few dozen samples it is smaller than the function can
resolve. The faster it decays, the surer the warning. Call
`innovation_check(model, d; steps=10)` then. `:decayed` means the same there as in a long probe: a
screen, no proof. `E(1)` alone and products of innovations are not affected.

### Callbacks that round a change away

Evidence: **synthetic evidence**. Twenty simulated records per case.

A callback that adds the output to a much smaller innovation
rounds the change away. With `basis(:s, (a, b) -> a+b, Y(1), E(1))`, a
coefficient of 0.97 and an output near 1, all 20 records with innovations of 1e-4
gave `:underresolved` in Float32, as did 5 of 20 with 1e-3. In Float64 it took
1e-10 for all 20 (`perf/els_convergence.jl callback`). Write such sums as
separate terms. Inspect the equation and its scaling before interpreting
small gains.

If the impulse moves a term outside its domain, such as a square root of a
negative number, the status is `:invalid_domain` and `first_invalid` gives the
sample. The gains are NaN because the diagnostic is unavailable. This says
nothing about stability. `ELS` adds the warning `:undefined_probe` and keeps its
own stopping reason. Any other error of a user function reaches the caller here too, even though the
iteration has ended. It usually means a mistake in the function.

One-step prediction uses the innovation history inferred from observed
outputs. Rolling forecasts set unknown future innovations to zero.
Simulation starts with zero innovations and needs only the supplied output
prefix and exogenous inputs. In nonlinear systems a zero-noise trajectory
can differ from the expected response.

## Reproducible recovery study

Evidence: **implemented**. The script runs on synthetic records with known coefficients. This page reports no result of it.

Run the following command at the package root, giving a new output directory.

```sh
julia --project=. examples/innovation_study.jl innovation-results
```

The script checks all 1,599 known innovations against the audit column,
estimates on rows 1–1,200 and restarts the held-out segment at row 1,201.
Its first output initializes the segment. The remaining 399 rows determine
the holdout one-step RMSE. The eight declared random seeds generate separate
experiments with the same split. The report lists each attempt and computes
bias and sample standard deviation over converged seeded fits only. The
fixed fixture does not enter these summaries.

The files `fits.csv`, `iterations.csv`, `recovery.csv` and `checks.csv` include
the coefficient estimates, iteration history, recovery statistics and failure
checks. The deliberate failures use the first 12 fixture rows with a finite
innovation cap and a separate MA(1) model whose noise coefficient is 1.20.
