# Equations and term selection

Choose lags in samples. `Y(2,1)` reads output 1 two samples ago and `U(3,2)` reads input 2 three samples ago. Current outputs and current innovations are forbidden. A measured input at lag zero requires `contemporaneous=[channel]` because that signal must be supplied at the time of evaluation.

Evidence: **implemented**. Tests cover these functions, and building the manual checks the printed output.

Use separate equations to specify different supports. Here two outputs share one input. At a given time step both equations use the same past output vector.

```jldoctest
julia> using NonlinearIdentification

julia> s = NARX([[Y(1), Y(1,2), U(1)], [Y(1,2), Y(1), U(1)^2]]);

julia> d = Experiment(zeros(2,5), [1.,0,0,0,0], 0.1);

julia> m = fitted(s, d, [[0.52,0.12,0.18],[0.35,-0.2,0.1]]);

julia> p = simulate(m, d.u; history=prefix(d,1));

julia> isapprox(p.values[:,3], [0.1056,-0.001]; atol=1e-12)
true
```

## Choose the linear orders first

Evidence: **synthetic evidence**. One simulated process. The benchmark figures are repeated from the linked page, which gives their level.

A model with too few lags loses to a longer linear one before any
nonlinearity matters. On the [public benchmarks](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/main/benchmarks/reference/JULIA.md)
the two-lag ARX here had 4.7 times the error of a published ARX with 6 output
and 12 input lags on Wiener–Hammerstein, but only 1.04 times on the tanks. You
cannot tell in advance which case is yours. Search the orders on training
records, then use the winner as the baseline that a nonlinear dictionary has to
beat.

This synthetic process has four output lags, eight input lags and two samples
of dead time. `tune` leaves out one record at a time and compares free simulation.

```jldoctest orders
julia> using NonlinearIdentification, Random

julia> rng = Xoshiro(8); b = [0, 0, 0.5, 1.0, 0.6, 0.2, -0.3, -0.4];

julia> function trial(id; n=500)
           u = randn(rng, n); y = zeros(n)
           for k in 9:n
               y[k] = 1.2y[k-1] - 0.8y[k-2] + 0.3y[k-3] - 0.2y[k-4] +
                      sum(b[l]*u[k-l] for l in 1:8) + 0.1randn(rng)
           end
           Experiment(y, u, 0.05; id)
       end;

julia> logs = [trial("run $i") for i in 1:4]; fresh = trial("fresh");

julia> orders = [(na, nb) for na in 1:6 for nb in 2:2:12];

julia> search = tune([(NARX(ylags=1:na, ulags=1:nb), LeastSquares()) for (na, nb) in orders], logs);

julia> orders[search.best]
(4, 8)

julia> function rmse(na, nb)
           m = fit(NARX(ylags=1:na, ulags=1:nb), logs)
           p = simulate(m, fresh.u; history=prefix(fresh, m.warmup))
           only(metrics(p, fresh; start=20)).rmse
       end;

julia> rmse(2, 2) > 10rmse(4, 8)
true
```

Several orders usually score almost the same. Prefer the shortest one whose
loss you cannot tell from the best across folds, and report the range. If the
winner lies on the edge of the grid, extend the grid. This process has noise
inside its dynamics. With sensor noise on the output instead, least squares
favours extra output lags that only average the noise. The search can then end on
the edge of a short grid and still pick long equations on a wide one. With this process
and sensor noise of standard deviation 0.5, six repeats chose the largest of 6
output lags every time and 6 to 11 lags from a grid of 12. Then compare free simulation on a fresh record and consider
[ELS or instruments](instrument_diagnostics.md). An order chosen this way
describes these records and this sample period. It is no estimate of the
physical order, and its first lag is no estimate of a delay. Search a delay by
[another loss](delays.md#Which-loss-finds-a-delay). For information criteria and frequency-domain checks of linear
models see [ControlSystemIdentification](https://juliacontrol.github.io/ControlSystemIdentification.jl/stable/).

## From a library of terms to a fitted equation

A shared `NARX(ylags=1:2, ulags=[1:2,1:1], basis=PolynomialBasis(2))` on a one-output, two-input record generates five primitives and 21 columns including the constant. An empty lag list excludes that family. Each list inside a list corresponds to a channel. A single common list is broadcast. Products have a canonical order. `basis(:sat, tanh, U(2))` adds a named scalar transformation. Keep keys unique and pure. A callback receives the designated scalar values in `Float64` and can still access any state captured by its author.

The polynomial count with an intercept is the binomial coefficient of p + d choose d. `dictionary_size(p,d)` uses arbitrary precision. The default generation cap is 10,000 candidates before `allowed` filtering. A smaller explicit dictionary is usually easier to defend scientifically. The maximum specified lag controls the guard, even when forward selection later drops a term. Set a longer `warmup` to equalize comparisons.

A fixed fit normally uses pivoted QR with numerical rank from singular values.
Rank loss uses a truncated SVD minimum-norm solution. `method=:auto` switches
to SVD above the reciprocal square root of machine precision. A positive
`ridge` usually adds square-root penalties as rows and excludes a constant
by default. Rank describes the unregularized design in columns of unit length,
and condition the same design in physical units. A ridge fit of a weak design goes through SVD
with every method. Fit any
change of measurement units or centering on training data only.

The rank is decided on columns scaled to unit length, the same rule as in [`design_report`](@ref), so a change of measurement units cannot remove a regressor. The cutoff is the number of columns in the current solve, idle inputs included, times machine epsilon times the largest singular value. It is independent of the number of observations. This keeps the cutoff consistent when compressing long records by QR.

Machine epsilon is that of the precision in which a signal was recorded, not of the matrix that holds it. [`standardize`](@ref), [`from_table`](@ref) and an [`Experiment`](@ref) with channels of both precisions work in `Float64`, and each channel remembers in what it came. If several records feed a channel, the coarsest one counts. So one signal in two units that came in `Float32` counts once, also beside a valve position in `Float64`. Whole numbers and constants are exact.

If the terms hold signals of both precisions, each direction is judged by the signals that take part in it. The columns of the finer signals are weighted by the ratio of the two epsilons, so that rounding is as large in every column, and one cutoff serves all. A `Float32` output then does not hide small differences between `Float64` inputs. The warning `:ill_conditioned` follows the same idea: it also comes if the finer signals alone are nearly dependent for their own precision. `fitiv` takes the coarsest signal for all directions, and so do `ols_uncertainty` and `hac_uncertainty` once a rank is lost. `fitiv` can then refuse small differences between `Float64` inputs beside a `Float32` output, and the error names the reason.

A signal that varies little on its level can lose that variation in `Float32`. Lags of a slow temperature in kelvin then count as dependent, with `:rank_deficient`, in batch and in online fits. Subtract the level, or use [`standardize`](@ref). Record the signal in `Float64` if its sensor resolves more.

Regressors are stored with a relative rounding error of half a machine epsilon, and with an absolute one near underflow. That can move a singular value by at most half an epsilon times the Frobenius norm of the scaled design, more if a column is close to the smallest normal number. An online fit allows for another rounding in `Float64`, because its rotations round the regressors once more. Fits and reports with `weighting=:records` allow for twice the rounding, because the product with the weight is rounded too. If the move could carry a value across the cutoff, the rank is not a fact about the data. The equation then keeps the computed rank, bounds the possible ones in `rank_range` and adds `:rank_ambiguous` to `warnings`. The other warnings are `:rank_deficient` and `:ill_conditioned`, for a full-rank design whose scaled condition number exceeds the reciprocal square root of machine precision. With a ridge the last one refers to the penalized system. A direct fit with `preprocess=:standardize` can add `:variation_ignored`, see [`ChannelScaling`](@ref). Forward selection also adds `:rank_ambiguous` when it turns a candidate away within rounding of the dependence limit. `rank_range` then still describes the kept terms. A printed model shows its warnings, and `tune`, `compare_direct` and `scorecard` pass them on. Loss and ranking stay the same.

Subtracting a level leaves the rounding of the record behind, now large beside the signal. Two `Float32` copies of a barometer, in Pa and in hPa, look like two signals after `standardize`, with large gains that cancel. The sine of a shaft angle loses digits in the same way after many turns. The bound follows the rounding of each recorded number through its terms: the level that `standardize` has removed, products, powers and functions, so such fits get `:rank_ambiguous`. It counts each term on its own. Terms that share a signal can move together, so the warning is cautious among products and functions. `FROLS` gives that warning for the terms that it kept or turned away, not for one that it never tried because of `min_err` or `max_terms`, and does not end its search for this reason. Standard errors do not count any of this. With two such copies they are as large as the gains.

To learn what rounding does in a function, a fit or report calls it again for each row, three times for a function of one signal. So keep functions free of side effects. Online fits ask for the values next to that of each sample, which takes them two more calls. A function that is a factor in a product is also called again for the sample itself. Functions of several signals need many more calls, since the signals can move together: ten for each row with two signals and 78 with six, and online up to 15 and 348 while signals rest at zero. Online, a function of three or more signals can get a needless `:rank_ambiguous` if two of them have shown numbers below the smallest normal one.

The position of a valve, a count and the value of a converter are exact in their number type, so `x == 1` gets no warning. A signal counts as such if all its numbers leave the last eight binary digits of the type unused, for example whole numbers up to 65,535 in `Float32`, and a single number if it leaves the second half unused, such as 1 or 100. So does a zero in a function, unless the signal also holds numbers below the smallest normal one. A signal in `Float16` that fades into zero gets the warning for `x > 0` then, also if only another record of the fit, another part from [`split_gaps`](@ref) or a part that you cut off shows how faint it was. If its record shows only zeros and ordinary numbers, there is no warning, even if the signal never was quite zero. A rectified one does not, unless one of its readings happens to be that small, which is likely in `Float16` records of 20,000 samples. A record that holds one such number throughout counts as exact too. Most decimals are rounded, so a threshold at a decimal that a `Float64` signal often takes gets the warning. After a scaling this no longer shows. A threshold at a value that a scaled signal takes can then bring a needless warning.

This exemption has a price: a rounded reading can fall on a round number by chance. So for a jump at a round value, such as a set point of 100, no warning comes even if rounding decided on which side a reading fell. It holds inside functions only. In products a code counts like any other number. The bound also leaves out what multiplying costs in a product with a function in it. The rounding of the readings covers that, but codes have none: from about the tenth power of a function of a code on, a `Float32` fit can keep two copies of a term without the warning. With an on/off signal `v` the terms `v*w` and `v^2*w` are the same column, and from the third degree on `FROLS` gives a needless `:rank_ambiguous` for such copies on most routes. The choice and the gains are right. Leave out powers of an on/off signal, with your own list of terms or the `forbidden` ones of `FROLS`.

Functions get `Float64` numbers on every route, also from `Float32` records, and so does a function of another function. The bound asks what the rounding of its arguments does to a function, one after the other and, for up to six arguments, all at once. It asks at the ends of the interval in which each number can lie, not between them.

It does not promise to see what a function loses in its own arithmetic. For a `Float32` record that is mostly far less than the rounding of the record, but for a `Float64` record it can be as much or more. In `Float64` `1-cos(x)` of a small angle loses digits by itself. Beside `sin(x/2)^2` it then looks like a second term, with large gains that cancel. The only sign of it is `:ill_conditioned`, and for very small angles there is no warning at all. Write it as `2sin(x/2)^2`, and `log(1+x)` as `log1p(x)`.

The bound does not know what happened to a signal before it became an [`Experiment`](@ref) or a sample of `push!`, nor `Float32` numbers that you stored as `Float64`. Compare the spread of such a signal with the resolution of its record, here `eps(101325f0)`, and keep a single copy. `ELS` takes its innovations as exact, and follows the rounding of a signal that multiplies one. On data without noise the innovations are nothing but rounding, and their coefficients mean nothing although no warning says so.

`fitiv` follows the same rule on columns scaled by their peaks, see [its diagnostics](instrument_diagnostics.md). Numbers below the smallest normal one of their type, `floatmin(Float32)` for example, are rounded more coarsely than others. Every route counts that, also for records that were standardized or widened by an output in `Float64`. A zero counts as such a number too, since the type may have rounded it to zero. A signal that is zero throughout counts as exactly zero. A selection whose response is that small can still stop with `:numerical_failure` before it tries the term in doubt. Record such a signal in a smaller unit.

### How often is an open rank missed?

Evidence: **synthetic evidence**. Registered simulation counts. The text below also says which earlier ones missed a condition.

Three counts asked if a fit, an online fit or a design report ever calls a rank clear that rounding of the recorded numbers leaves open. In the first two a rank is open if, to first order, rounding could change it:

| Designs | Open | Missed |
|---|---:|---:|
| 15,000 with plain signals and lags, 1 to 60 terms, online states up to 300 | 3,096 | 0 of 3,096, 0 % (0 to 0.12 %) |
| 5,977 with products, powers and functions in 3 to 7 terms, or 20 to 45 similar signals | 2,572 | 0 of 2,572, 0 % (0 to 0.15 %) |

A reference in extended precision decides that. It shares no solver with the package, but takes the statistics of a scaling and the innovations of `ELS` from it. The table has the subset for online states and `fit` with row weights for the others. The other routes missed none either. The `Float32` half of the second row was counted again on 5,978 new designs, because its repetition with the present code differed in one line. It missed 0 of 2,584, 0 % (0 to 0.15 %).

The third count needs no reference. It takes exact signals whose terms depend on each other and rounds them to a record, so their lower rank is always possible. Then it asks up to 33 routes for each design, among them `fitiv` and `ELS`. In 0 of 5,508 designs, 0 % (0 to 0.07 %), did any route call that rank impossible or keep the full one without `:rank_ambiguous`. A fit had to warn if it kept the full rank: `fit` in 1,433 designs, `fitiv` in 1,284 of 5,056, since it refused the others, and `ELS` in 402 of 1,460. The count draws sensors of one signal in several units and number types, also with functions of functions, a function times a signal, a jump at a decimal and a light that fades into darkness. It cannot see a computed rank that is too low. Six more designs were set apart, because a zero in a function stood for another number and the record did not show it. `fit` missed one of these.

Many of the designs were built to lie near the limit, so the shares say nothing about ordinary records. Each count is the last of its kind, and five earlier ones missed a condition. Three had plain signals: in two some selections left a term with an open rank without a warning, and in one the message of a refused forced pair hid an open rank. Two had products and functions, where the counting program and a wrong premise were the cause. Neither missed an open rank, though one of them had a fault in its `Float32` reference. Between the counts separate checks found silent decisions that the programs could not see. All that were found within the limits above are corrected.

The limits above are real. In a registered experiment with 200 pairs such as `1-cos(x)` and `sin(x/2)^2` of a small `Float64` signal, at least one route kept both without a word on the rank in 152 of 200, 76 % (70 to 81 %). That was every pair of a signal below 0.01 and none above 0.1.

The price is warnings without need. In the second row `fit` gave `:rank_ambiguous` to 193 of 1,425, 13.5 % (11.9 to 15.4 %), of the `Float32` designs that are not open and farther than a factor 2 from the cutoff, and to 254 of 1,336, 19.0 % (17.0 to 21.2 %), in `Float64`. Online fits gave it to 203 of 1,425 and 321 of 1,336, and selections with record weights to 581 of 1,688, 34.4 % (32.2 to 36.7 %), and 782 of 1,661, 47.1 % (44.7 to 49.5 %), because they also warn for terms that they turned away. In a separate check with 800 ordinary designs with powers, products, a sine or an exponential it never came.

The counts do not cover several outputs, batch fits with more than 60 terms, products or functions in dictionaries of more than 7 terms or records of more than 20,000 rows, functions of more than two signals, a term that `FROLS` never tried, a cutoff of your own, or signals that were rounded before they became an `Experiment`. For `fitiv` with other instruments than its own terms there is a [separate count](instrument_diagnostics.md).

### Fits without a ridge that lost rank

Evidence: **numerically verified**. Residuals of simulated fits were compared with solutions computed without the package.

If rank is lost without a ridge, several coefficient vectors fit equally well. The solver returns the one of least norm in physical units if the fitted values do not notice the way there. The step may change them by a hundredth of the residual plus the rounding of the coefficients, and may not exceed `16p` times the largest coefficient in columns of similar length, with `p` columns. If it does, as happens when the units of the columns differ greatly or a `Float32` signal hardly moves on a high level, the solver uses the solution of least norm in unit-length columns, or the one it found first. In 6,734 simulated `Float32` fits that lost rank, copies in other units, sensors with their mean and totals among them, the residual was above that of the best solution of the same rank by at most 0.0022 of the deviation of the output (`julia --project=. perf/lost_rank.jl Float32 1 2000`). They have at most two lags of a signal, and the program leaves out fits with a singular value within a factor of two of the cutoff, about one in six of its designs. There the excess can be larger. For two to eight temperatures and pressures that hardly vary on their levels, with up to four lags of each, a separate check found up to 0.22, and nearly all fits that lost rank were of this kind. Subtract the level, and the rank comes back. In any case, do not interpret the individual coefficients.

### Ridge fits that lost rank

Evidence: **numerically verified**. The losses of synthetic fits were compared with minima computed without the package, in extended precision, for totals of many channels in Float64.

With a ridge the penalty decides between those vectors. The solver takes each direction that the data cannot separate out of the regressors, and the penalty alone sets the coefficients along it. It looks for the direction among the terms with the lightest penalty per unit-length column, and accepts it up to the cutoff of the rank decision or slightly above. A penalty below half a machine epsilon of a column counts as that much in this choice. The effect on the fitted values depends on how the terms are related.

- **Exact copies of a channel** give the minimum of the penalized loss, also in very different units. In 8,400 synthetic fits over all routes, with units up to 1e18 apart, the loss was above that minimum by at most 3e-21 of its value in Float64 and 1e-5 in Float32. In Float32 this is the rounding of the coefficients. A copy is exact only if the conversion does not round, as for a factor of 1024. A copy times 3.7 differs in the last bit and belongs to the next case.
- **Nearly equal channels and nearly dependent terms** give the minimum for regressors without the lost direction. The loss on the recorded regressors can then be higher than necessary, because the fit ignores a difference near rounding even if it would explain part of the response. The table counts how often that happened by more than rounding of the response explains. Each row has 1,000 random problems that lost rank, with units up to 1e12 apart. In Float32 a wide dictionary meets this more often.

  | Records | Terms | Loss too high by more than 1e-6 (Float64) or 1e-2 (Float32) | By more than 10 % | More than twice the minimum |
  |---|---|---:|---:|---:|
  | Float64 | 2 to 6 | 3 | 0 | 0 |
  | Float64 | 10 to 30 | 12 | 0 | 0 |
  | Float32 | 2 to 6 | 56 | 33 | 10 |
  | Float32 | 10 to 30 | 97 | 37 | 9 |

  `julia --project=. --threads=4 perf/ridge_rank.jl` repeats these counts and those for exact copies. On Julia 1.10.14 they differ by at most three.
- **Nearly equal terms near the cutoff, in units very different from the other terms,** can be fitted badly. This is a known fault. The search can miss the lost direction, and the fit then takes large gains that cancel only in part. Its residual can be larger than the response. Examples are a pressure in Pa recorded twice, or lags of a slow pressure, beside signals of order 1e-3 or smaller, for a larger ridge also of order 1. The table counts synthetic fits that lost rank, in `Float32` except where noted. A fit is bad here if the root of its penalized loss is more than 2 % above that of one shared gain for each group.

  | Records | Fits that lost rank | Bad | Largest ratio | Bad with `:rank_ambiguous` |
  |---|---:|---:|---:|---:|
  | Two to four pressures and two strain gauges, 60 samples | 24,987 | 637 | 21 | 637 |
  | One pressure twice among ten small channels, 36 samples | 1,866 | 501 | 13 | 30 |
  | The same with a free constant or a high mean of the response, with channels at rest or one in two units | 16,213 | 2,769 | 13 | 307 |
  | Three lags of a slow pressure among small signals, 43 samples | 2,988 | 59 | 3.4 | 12 |
  | Groups of sensors in random units, also in `Float64` | 18,079 | 24 | 2.2 | 18 |
  | One pressure twice beside a needed difference of two others or of two lags of a temperature, 6 to 40 loops in ampere | 8,850 | 461 | 34 | 18 |
  | All designs except the random groups, each channel divided by its typical value | 48,906 | 1 | 1.2 | |

  Every ridge fit with `:rank_deficient` can have this fault, and no warning tells a bad fit from a sound one. Subtract the level from each channel and divide by its spread, choose the ridge again and compare the residuals. If the new one is clearly smaller, do not use the first fit. Dividing alone is not enough for channels on a high level: in a separate check with 66 bad fits it showed 15, and with the level subtracted 62. Or keep one sensor of each group, or their mean. Three forms of a warning for bad fits were tried and refused, because realistic designs without the warning were found each time. `julia --project=. --threads=4 perf/ridge_groups.jl` repeats these counts. On Julia 1.10.14 they differ by at most 16, and the largest ratio of the random groups is 9.8.
- **A ridge far below the rounding of the data** hardly limits the coefficients. Nearly equal terms can then get contributions of more than 1,000 times the response that cancel each other. The loss on this record stays normal, but the coefficients mean nothing. Use a larger ridge or remove one of the terms.
- **Contributions much larger than the response** that cancel each other add an error of their own. Rounding the coefficients to the model precision already costs that much, also at full rank.

`:rank_deficient` marks every fit that lost a direction. With a ridge its fitted values can depend on which direction was dropped, unless the terms are exact copies. Remove one of the terms, or collect data that separates them. Online fits with forgetting also use `:ill_conditioned` for [inputs that stopped moving](streaming.md#An-input-that-stops-moving). After your own conversion of `Float32` numbers to `Float64` their rounding is no longer known, and no fit warns of it.

A column that holds only rounding, such as the difference of two constant channels, also has unit length after scaling. Remove such terms, or build them so that they are exactly zero.

### A small variation on a high level

Evidence: **synthetic evidence**. 6,000 simulated records of a slow temperature, each fitted at nine values of the ridge.

If the model needs a small variation of a channel with a high level, the rank decision can drop it, with or without a ridge. The usual case is a slow temperature in kelvin with several lags, in a `Float32` record, when the response follows its rate of change. The fit then has `:rank_deficient` and can miss much of the response. Dividing by the typical value hardly helps, because the rank does not depend on units.

**Subtract the level from the channel,** or use `standardize(fit_scaling(train),train)`. A model fitted on standardized records predicts in standardized units. `unstandardize(s, prediction)` with the same scaling `s` converts its predictions back. Both also work after the record was stored in `Float32`. The table counts records, of 500 in each row, whose residual at the best ridge is more than 0.05 of the deviation of the response above that of the `Float64` record.

| Change of the temperature per sample | Lags | As stored | Divided by 300 K | Minus 300 K | Standardized |
|---|---:|---:|---:|---:|---:|
| 1 mK | 2 | 500 | 500 | 0 | 0 |
| 1 mK | 6 | 468 | 498 | 0 | 0 |
| 3 mK | 2 | 171 | 171 | 0 | 0 |
| 3 mK | 6 | 461 | 500 | 0 | 0 |
| 10 mK | 2 | 0 | 0 | 0 | 0 |
| 10 mK | 6 | 180 | 211 | 0 | 0 |
| 30 mK | 6 | 9 | 4 | 0 | 0 |

The largest residual as stored was 0.93 of the deviation, against 0.05 for the `Float64` records. `julia --project=. --threads=4 perf/slow_rate.jl` repeats these counts and those for three lags. On Julia 1.10.14 they differ by at most three. [A small signal on a large offset](experimental.md#A-small-signal-on-a-large-offset) shows the same for an output.

### Forward selection

After each step the kept terms are solved again as in `fit`. The path shows their rank, decided on columns of unit length, and the `condition` of the columns in physical units. A high condition number can therefore come from measurement units alone. Check these first, then the sensitivity.

For forward selection write the selected orthonormal span as Q, the residual as r, and the residualized candidate as z. The marginal reduction is

```math
\Delta_j = \frac{(z_j^\mathsf{T}r)^2}{z_j^\mathsf{T}z_j},
\qquad z_j=(I-QQ^\mathsf{T})x_j.
```

The implementation scales columns for projection, applies modified Gram–Schmidt twice and refits in original units. `err` divides the realized reduction by the original uncentred response energy. With a signal on a high level the first term, for example the last output, takes almost all of it, and every later term gets a small `err`. For a temperature near 300 K that varies by 1 K, `min_err=1e-4` stops after that first term and leaves out the input. Subtract the level or [standardize](@ref standardize) first, or use a smaller `min_err`. Each step retains the cumulative support through its ordered indices, the coefficient vector, RSS, rank and condition. The pivot identifies the accepted column. Forced indices count towards the budget. A zero or dependent forced regressor is an error. For equal computed gains the first declared candidate wins. Collinearity and roundoff can change near ties. Check the per-equation stop reason and compare the selected terms across folds.

A dictionary with many unavailable terms can obscure a small physical
response. Batch FROLS keeps the declared warmup and original indices,
then removes forbidden columns before evaluation or compression. Online
selection can only restrict a factor accumulated earlier. The dependence
test uses the proposed support size. If a candidate fails the normalized
rank check the selector tries the remaining candidates from the previous
accepted fit. The stop is `:numerical_failure` if it turned a candidate away
that the data still allow to be independent of the terms kept in the end. If only terms are left that clearly depend on the kept ones, the
stop is `:exhausted`, whatever gain rounding gives them. If only such terms and
terms with an open rank are left, it is `:numerical_failure`. The same stop follows
if a clearly independent term is left and still cannot be added. Then the kept ones are
nearly dependent themselves, and the limit grows with the number of terms. Clearly
independent means that the distance from the kept terms, with columns of length one, is above
`sqrt(eps)` and above `eps*(1+c)`. Here `c` is the size (Euclidean norm) of the coefficients that
come closest to the term with the kept ones. Rounding of the data could make a term below the
second bound dependent. The first bound is a convention. A signal that hardly moves on a high
level can fall below it, so subtract the level first. For example, two close sensors and their difference use up the dictionary
once any two are kept. `:threshold` means that
a term is left that could be added and is too weak. If a step does not reduce
the residual, because the term is nearly dependent on the kept ones, the search sets this term
aside and tries the others. It ends with `:numerical_failure` if the data still allow that
term to be independent. If two nearly equal terms are kept, their large gains add rounding to every later step, and
terms that have nothing to do with them can be set aside too. Remove one of them. When only rounding is left of the response, such a step
ends the search. A term with an open rank can then be left without `:rank_ambiguous`. The same holds for one
that was passed over because another had the larger computed gain.

A zero computed residual gives `:exact` at the next unforced step. With a
noise-free response only rounding is left in the end. A dense and a blocked fit
with the same terms can then stop for different reasons. For
uncentred weighted energy `E`, if the remaining squared residual is at
most `eps(T)*E`, a candidate's squared projection must also exceed
`E * max(eps(Float64)^2, eps(T)^2/(4n))`. In batch fits `n` counts
eligible targets, even for compressed designs. This rounding safeguard
is a heuristic. A nonzero residual can still contain an identifiable
one-count pulse. Use `min_err` to specify a meaningful improvement and
inspect residuals at the operating scale.

FROLS stands for forward regression orthogonal least squares. Published
versions usually stop when the part of the response energy still unexplained,
one minus the **sum** of the error reduction ratios so far, falls below a
tolerance, as in [Billings and Chen (1989)](https://doi.org/10.1080/00207178908953473).
Here `min_err` is compared with the **single** ratio of the best remaining
term. The two numbers are not interchangeable. If five terms explain 0.95 of
the energy and the best remaining one adds 0.001, a published tolerance of
0.01 continues while `min_err=0.01` stops.

### Which term did FROLS select?

Evidence: **numerically verified**. The input takes only 0 and 1, so the two columns are equal and the exact rank is two.

Each `selectionpath(m)` step gives an `index` into the original candidate
list. Check the rank of that whole list before interpreting the winner.

```jldoctest
julia> using NonlinearIdentification

julia> u = repeat([0.0, 1.0], 12); d = Experiment([0.0; 0.8 .* u[1:end-1]], u, 0.1);

julia> terms = [U(1), U(1)^2, constant()]; spec = NARX(terms);

julia> r = design_report(spec, d); (r.rank, r.nterms)
(2, 3)

julia> m = fit(spec, d, FROLS(max_terms=1));

julia> terms[only(selectionpath(m)).index]
u1[k-1]
```

The drive takes only 0 and 1, so its square gives the same column.
Reversing those two candidates selects the square. At a drive of 0.5
the linear fit predicts 0.4 and the quadratic fit predicts 0.2. Testing
only at 0 and 1 cannot resolve the choice, even with zero error.

## Products at different scales

Evidence: **numerically verified**. Tests compare the products with exact and 256-bit results.

A small intermediate value can change the apparent stability of a fitted
equation. For example, in Float64 the product of `(1/64)^179`, `11/8`
and `64^179` equals `11/8`. Multiplying from left to right can round
the second step back to the smallest positive Float64 and return 1.
With a feedback coefficient of 7/8 this changes the gain from 77/64 to 7/8.

For Float32 and Float64 products the evaluator separates the binary
exponent when a nonzero pair enters the subnormal range or rounds to
zero with more factors to follow. This preserves the remaining dynamic
range without calling a custom basis twice. Final rounding, intermediate
overflow and arithmetic inside callbacks still matter. Rescale physical
channels before constructing high powers and test another operating scale.
A fitted coefficient can conceal an inaccurate feature at the training scale.

## How sensitive is this equation?

Try a smaller dictionary before interpreting a very large coefficient.
Two sensors can appear to explain a signal while receiving large gains
of opposite sign. Small individual perturbations, or rounding two
coefficients separately, can then change a forecast appreciably.

* Compare the physical condition in the fit with the **column-normalized**
  spectrum from [`design_report`](@ref). Changing units alone can change
  the first. Nearly parallel normalized columns still need a different
  experiment or a more identifiable basis.
* Check predictions on new records and use `probe_leverage=true` to see
  how strongly a query amplifies the training responses for an unweighted
  full-rank least-squares fit. A probe outside the retained space or a
  previously zero term becoming active deserves a separate investigation.
* With many nearly dependent rows, compare dense and blocked estimates.
  The rank is a decision at finite precision. Increasing the sample count
  cannot replace an independent direction of excitation.

### Numerical details

Evidence: **numerically verified**. Tests compare fits and predictions with exact or 256-bit results. The page states which errors remain.

If a tall matrix has a singular-value ratio no larger than the square
root of machine precision, a second decomposition checks the weak
directions. Given a first right basis ``V``, the calculation recomputes
``B=XV`` from the supplied rows using compensated products and sums.
If ``B=U S W^T``, the right basis in the original coordinates is
``V W``. An explicit QR request on a full-rank weak design solves in
the rotated basis. The original strict rank cutoff stays in force.
This reduces spurious rank from long nearly cancelling columns. It
does not determine the true rank at the rounding boundary or restore
information already lost in a measured signal.

For a weak unpenalized design, one extra solve targets
the prediction residual. If the fit lost a direction, the extra solve moves only
along the directions it kept. This step also runs for ordinary full-rank
`Float32` batch least squares, where accumulation over a long recording
can lose visible accuracy. Compute ``r=y-X\hat b`` with compensated
sums and products in the unrotated basis. Solve the same least-squares
problem with response ``r``, then add the correction in coefficient
space. This single step reuses the factors. For background on iterative
refinement see [Björck (1967)](https://doi.org/10.1007/BF01939321).
There is no stopping test or convergence guarantee here.

Predictions add the terms of the stored equation with a compensated
Float64 sum, also for `Float32` models. Large coefficients of opposite sign
then keep the digits that a plain sum would lose. The result is accurate to
rounding, whatever the order of the terms, until the sum of the absolute terms
exceeds the result by a factor of about ``10^{15}/n^2`` for ``n`` terms.
Three errors remain. A product inside a term, such as `U(1)^3`, is rounded at
each multiplication, exactly as in the fit. With `preprocess=:standardize` the
channels are scaled in ordinary arithmetic before and after the sum. When such
terms cancel strongly, these roundings can cost many digits. And no evaluation
repairs coefficients that the data determine poorly.

For example, consider two sensors reporting ``x`` and
``x+\delta z``. To reconstruct ``z``, their slopes must be
``-1/\delta`` and ``1/\delta``. A small additional response to
``x`` can fall between the representable sums of those slopes. Even an
exact solve followed by coefficient rounding can then miss the signal.
If the difference has independent physical meaning and the sensors
resolve it, compare an equation written in ``x,z`` coordinates. Always
check predictions after storing or changing the units of the model.

At extreme scales the solver applies one binary shift to the entire
design and a separate shift to the response. If the columns differ much in
length or the design looks weak, it also shifts each column by its own power of
two. All shifts are undone in the coefficients and must round-trip every finite
entry. Shifted columns alone would change the solution of least norm when rank
is lost, so the solver then restores the one in physical units, as described above.
A required quantity outside the working range can raise
[`EstimationError`](@ref). Rescale the measurement units and reconsider
the physical meaning of any ridge penalty before retrying.

For a large ridge weight, augmenting the design can hide a measured
column entirely. In that case the solver first projects out the free
intercept if present. For the residualized design with singular values
``s_i``, the gain on projected score ``u_i^T y`` is
``s_i/(s_i^2+\lambda)``. The final small back transformation uses a
wider exponent range. The intercept is recovered from the component
along its original column, including any record weights. The response
norm or intermediate QR factor of an extreme stream can still overflow
before the final solve. A finite coefficient vector alone does not
establish reliable physical predictions. If the design lost rank, the lost
direction has been taken out before this step.

For the factorization background see the [LAPACK least-squares guide](https://www.netlib.org/lapack/lug/node27.html).
The compensated projections use product and sum residuals as in
[Ogita, Rump and Oishi (2005)](https://doi.org/10.1137/030601818).
The rotation trigger is a numerical safeguard in this implementation.

## Memory and weighting

Evidence: **implemented**. Tests cover both weightings and the stops on lost digits.

`designmatrix(spec, trials)` also gives `rows`, the trial and sample producing each row. Default row weighting pools observations. `weighting=:records` scales each row by the inverse square root of its trial's eligible count. The criterion then gives each trial equal total weight. With ridge this also changes the relative weight of the penalty.

Match `weighting` in the fit and in `design_report`. With
`:records`, ranges still describe features before weighting, and
the singular values describe the weighted columns after normalization.
The returned report includes `weighting=:records` in this case.
Training leverage is the diagonal of the projector on the weighted design.
For a raw probe row ``x``, the probe statistic is
``\|x (W^{1/2}X)^+\|^2`` at full column rank. It measures sensitivity to
changes in the **weighted** response vector. Neither statistic estimates
uncertainty without an error model.

An extreme signal can lose information when multiplied by a row weight.
For example, weighting 1,024 equal rows by 1/32 can round a regressor
of 33 minimum subnormal units to one unit and its response of 65 units
to two. That changes a gain of 65/33 into 2. Fixed least squares checks
the product in normal range and can increase the binary scale of the
entire affected operand. The penalty follows the regressor scale. A
design report can adjust columns independently. If the required range
still cannot be represented, rescale explicitly. `designmatrix`, FROLS
and IV require the actual weighted values and stop with `:underflow`
on this loss. No solver can recover a term already lost during evaluation.

### Choosing a block size

Evidence: **numerically verified**. Tests compare blocked, dense and Float64 fits on synthetic records.

`max_bytes` bounds the initial joint design allocation. Factorizations
and replay need additional memory. To bound row storage, use `fit(spec, trials, FROLS(max_terms=6); blockrows=2048)`. Each completed block of the augmented matrix containing predictors and target is replaced by its triangular QR factor. Orthogonal transformations preserve candidate residual norms. The final solve still needs space for factors and projections. Prefer dense fitting for short records. Nearly tied choices may change under compression.

For `n` eligible rows, `p` terms and block size `b > 0`, the design
buffer holds `min(n, b+p+1) * (p+1)` numbers. The last column is the
response. For IV, count both dictionaries in `p`. A three-term Float64
fit with 16-row blocks needs 640 bytes in this buffer, even for
65,536 samples. Repeated QR factorizations still allocate workspace.
A larger block trades more resident storage for fewer factorizations.

With compressed Float32 data, rounding the accumulated factor after
every block can move a fitted pole above one or make identical columns
look independent. Fixed least squares and FROLS use Givens rotations
and keep the triangular factor and one row in Float64. For `q = p + 1`
this adds `8(q² + q)` bytes of numeric storage plus two `Int` and two
`Float32` fields, excluding object headers.
FROLS selects and refits on the final Float32 copy of the factor.
Its rank and selection cutoffs still use Float32 precision. A dependent
forced term raises `EstimationError` with reason `:forced_term`. The message says
if rounding of the data allows the term to be independent.

Fixed least squares also retains the Float32 rank cutoff.
Ridge keeps the widened factor through the solve and rounds
the coefficients once. Unpenalized fits of full rank use a residual replay. So do fits that
lost a direction and kept two or more.
For a well-conditioned, unshifted blocked QR with a limited product
range, the replay accumulates the residual score in Float64 with
compensation. Two triangular solves with the stored factor convert
the score to a coefficient correction. Other eligible full-rank
fits replay the residual through QR. Even a well-conditioned design
can lose a small coefficient when opposing contributions nearly cancel.

Dense, tall Float32 ridge QR can also accumulate rounding error.
For ordinary unshifted fits with at least four augmented rows, the
solver reuses the pivoted factor for two corrections, and for up to ten while they still move a
coefficient. Each uses the Float64 score from the original observations, subtracts the ridge
gradient on penalized terms and solves in pivot order. The augmented
response buffer supplies scratch space. On the 65,536-row synthetic
pole test with unit ridge, the absolute error after 1,024 steps fell
from 0.00248 to 0.00000604. This example tests propagation of rounding
error, without a guarantee of stable simulation on new inputs.

Only fixed least squares replays original rows for residual corrections. If kept terms are nearly
dependent, or a candidate looks dependent, forward selection reads the records again to decide the
rank as a fixed fit of these terms does. The compressed factor cannot decide it: after 20
blocks of 256 rows its rounding can exceed the cutoff.
For long records and forward selection or IV, compare with a Float64 reference.

If the compressed design has a very small singular direction, a second
factorization of its final triangle alone cannot recover lost digits.
Fixed least squares, the design report and IV can reread the original
records in a rotated basis. Unpenalized fixed least squares can
reread them for the residual correction, which makes three passes as a rule. The correction goes on, up to ten times, while a
coefficient still moves by more than 1.5e-5 of itself. That happens if it lies far below the others, or if a term is
not needed and the data have no noise. Keep data immutable and use deterministic basis
callbacks. For IV the two dictionaries have separate rotations
but share the same left transformations as the response. For ridge
the penalty rotates with the coefficients, including the unpenalized
intercept. If the kept terms are nearly dependent, forward selection takes
their coefficients and condition from the records too. It needs up to three
more passes for each rank that it checks, and a single pass without nearly
dependent terms. A live stream without the original samples cannot perform
this replay. For signals close to the rank cutoff compare several
block sizes with a dense fit on a tractable segment.

Keep the usual round-to-nearest setting and at least 128 bits of
`BigFloat` precision when using highly imbalanced ridge penalties,
the [IV replay](instrument_diagnostics.md) or validation losses whose
intermediate totals overflow. These paths stop with `ArgumentError`
if the environment would silently narrow the calculation. The package
does not change global precision or rounding settings.
