# Warnings and what to do

The package tries not to fail in silence. A fit that is doubtful carries a warning, a forecast that broke off says so, and an impossible request stops with a
message that names the remedy. This page explains all of them.

Printing a result shows its warnings. In a program, read them here:

| Result of | Read |
|:--|:--|
| `fit(spec, d)` | `model.equations[1].warnings` and `.stop` |
| `fitdirect` | `direct.model.equations[1].warnings` and `.stop` |
| `fit(Volterra(...), d)`, `fit(Blocks(...), d)` | `model.series[1].warnings` |
| `fit(spec, d, ELS())` | `result.converged`, `result.reason`, `result.warnings` |
| `fitmap`, `refine` | `result.converged`, `result.reason`, `result.warnings` |
| `fitiv` | `result.warnings` |
| `tune`, `compare_direct` | `result.history[i].estimator_warnings` for candidate `i`, and `result.refit_warnings` and `result.refit_failure` for the last fit on all recordings |
| `predict`, `simulate`, `forecast` | `prediction.status`, `prediction.warnings` |

## Warnings of a fit

| Warning | Meaning | What to do |
|:--|:--|:--|
| `:rank_deficient` | Some terms are copies of each other in these data. Coefficients mean nothing. The model still predicts as long as the signals behave as before, unless it needs a small movement on a high level, which the fit can lose. | Look at [`design_report`](@ref), then drop a term, move the input more, or subtract a high level. |
| `:rank_ambiguous` | Two terms are so similar that the rounding of the recorded numbers decides if they count as two. | The same. Do not interpret the coefficients. |
| `:ill_conditioned` | Terms are nearly copies. Small errors of the data change the coefficients a lot. In a live fit also: an input has stopped moving. | Subtract levels, fewer lags, a small `ridge`. |
| `:variation_ignored` | A channel moves so little beside its level that standardizing treated it as constant. | Subtract the known level before you store or convert the signal. |
| `:numerical_failure` | [`FROLS`](@ref) stopped early because the remaining terms were too close to the chosen ones. The chosen ones are fine. | Check `stop` and remove similar terms from the library. |

## Warnings of a fit with noise terms

| Warning | Meaning | What to do |
|:--|:--|:--|
| `:undetermined_coefficients` | A model with one lag less does almost as well. | Take one lag less of `Y`, `U` and `E`. |
| `:possible_noninvertibility` | The noise terms may blow up on another record. | Do not predict with them. Use the other terms alone, or collect more data at the levels where the input will stay. |
| `:start_follows_input` | Many runs or gaps with an input that repeats itself. The standard errors are too small. | Use one long run without gaps, or an irregular input. |
| `:start_unchecked` | Too few samples to look for the case above. | Take the standard errors with care. |
| `:start_not_estimated` | The last stage did not settle. The model predicts well, but its noise terms are biased and there are no standard errors. | Fewer noise lags, longer records. |
| `:weak_excitation` | The input moves too little to tell the terms apart. | As for `:rank_deficient`. |
| `:not_converged` | The fit gave up, see `reason`. | Fewer noise lags, longer records. A result that did not converge cannot be used by accident. |
| `:unstable_initialization`, `:unstable_innovations` | The errors of the model grew without limit during the fit. | Fewer noise lags. Check the units and the largest values. |
| `:failed_function` | A function of yours threw an error or returned `NaN` for ordinary numbers. | Let it return a number for every value that can occur. |
| `:short_probe` | The record or the check is too short to look for `:possible_noninvertibility`. | Call [`innovation_check`](@ref) on a longer record, or with `steps` of at least twice the largest lag. |
| `:undefined_probe`, `:underresolved_probe` | That check could not follow the error, for example through a function of an `E` term. | Call [`innovation_check`](@ref) with `steps=10`. |

## Warnings of a Volterra series or a block model

| Warning | Meaning | What to do |
|:--|:--|:--|
| `:dependent_errors` | Neighbouring errors are alike. Either the noise changes slowly, or the runs have different levels, or the model misses something: older inputs, a higher degree, or a system that is no such series. For a block model: the curve is at the other place, or there are two. | Try a longer memory and a higher degree. If the unexplained part stays large, see the page of the model. If you know that the noise is slow and no controller was at work, the kernels are fine, but their likely error is too small. |
| `:late_start` | Inputs that are more recent than the first lag act on the output. | Begin `ulags` earlier. If you left them out on purpose, for a forecast, ignore the warning. |
| `:short_memory` | Inputs older than the last lag still act, or the output never forgets, or it drifts. | A longer range of `ulags`. If it takes more than 2,000 lags, [`downsample`](@ref) first. For an output that never forgets, take a [`NARX`](@ref). Subtract a drift that you know. |
| `:feedback` | The errors foretell *later* inputs. A controller computes the input from the output, or the input of the same instant acts. Rarely, much noise on the measured input looks the same. | See [Use recordings from a control loop](@ref). The kernels can only be right if something else, such as a set point, moved the input a lot. |
| `:weak_excitation` | The recording does not show the kernels well. The input moves in too few ways, or the range of lags begins with a long dead time. | Move the input more often and more irregularly, begin `ulags` behind the dead time. Do not read the kernels. |
| `:few_levels` | The input has too few levels for this degree. For a block model: there is a wide stretch of inputs that the curve hardly saw. | More levels. As long as the input keeps to the same levels, the model still predicts. |
| `:rough_kernel` | Volterra series only: kernel 2 or 3 may be finer than its smooth functions. | Do not read it. If only a few single lags act, a [`NARX`](@ref) with [`FROLS`](@ref) finds them. |
| `:variation_ignored` | An input or output moves so little beside its level that it was treated as constant. | Subtract the level before you store or convert the signal. |
| `:not_converged` | Block models only: the curve and the memory had not settled after 100 rounds. | Do not rely on the numbers. A longer recording or fewer lags. |

See also [Describe a system by its response](@ref) and [Find a curve and a memory](@ref).

## Warnings of a law of your own

| Warning | Meaning | What to do |
|:--|:--|:--|
| `:unidentified` | Some parameters can change without a visible effect. `identifiability.unidentified` lists them. | Fix one, combine them, or record data that reach the missing range. |
| `:rank_ambiguous` | It cannot be decided whether that is so. | Better scaled units, or as above. |
| `:unresolved_output` | A large output hides the fit of a small one. | Rescale the outputs to similar size. |

## Warnings of a fit with instruments

| Warning | Meaning | What to do |
|:--|:--|:--|
| `:weak_instruments` | The instruments hardly move the input (`first_stage_F` below 10). The coefficients can be far off. No warning does not mean that they are precise. | Move the set point more, record longer, or use other instruments. |
| `:rank_ambiguous`, `:ill_conditioned` | As above, for the terms or the instruments. | As above. |

## Warnings of a prediction

| Warning | Meaning |
|:--|:--|
| `:measured_inputs`, `:unknown_inputs` | The model read inputs from after the start of the forecast. It is a replay, not a forecast. |
| `:late_inputs` | A planned input came late, within the tolerance that you allowed. |
| `:supplied_innovations` | You passed your own noise to the simulation. |
| `:outside_range` | An input of a Volterra series or a block model, or what the memory makes of it, left the range of the fit by more than a tenth of it. Do not trust the prediction. |
| `:nonfinite`, `:limit_exceeded`, `:domain_error`, `:nonfinite_innovation` | Why the path broke off: a number became infinite, passed your `limit`, or left the domain of a function. `first_invalid` gives the sample. |

## Why `split_gaps` cut the log

| Reason | Meaning |
|:--|:--|
| `:invalid_signal` | A value is missing or not a number. The row is dropped. |
| `:invalid_time` | The time of a row is missing. The row is dropped. |
| `:irregular_step` | The time jumps ahead. |
| `:clock_reset` | The clock goes back or stands still. |
| `:clock_drift` | Every step is fine, but together the times have moved away from the regular grid. |
| `:run_change` | Another run begins. |
| `:short_segment` | The piece is shorter than `min_samples`. Its rows are dropped. |

## Why a search or a fit ended

| Reason | Meaning |
|:--|:--|
| `:budget` | [`FROLS`](@ref) reached `max_terms`. |
| `:threshold` | No remaining term adds more than `min_err`. |
| `:exact` | The chosen terms reproduce the output exactly. |
| `:exhausted` | Every remaining term is a copy of the chosen ones. |
| `:zero_energy` | The output is zero throughout. |
| `:converged` | [`ELS`](@ref) has settled. |
| `:gradient`, `:step`, `:loss` | [`fitmap`](@ref) has settled: the slope, the last step or the last gain is negligible. |
| `:maxiter`, `:stalled` | It ran out of steps, or no step helped. Try another first guess. |
| `:diverged`, `:initial_divergence` | The model grew without limit. Start from a stable model. |
| `:no_deterministic_terms` | Nothing but noise terms was left to fit. |
| `:invalid_start`, `:invalid_step`, `:invalid_jacobian` | Your function could not be evaluated near the current point. Check its domain and the bounds. |

## Errors

An [`EstimationError`](@ref) means that the request was valid, but the data cannot support it.

| Reason | Typical cause |
|:--|:--|
| `:forced_term` | A term that you forced is zero or a copy of another one. |
| `:undefined_term` | A term is not a number for some sample, such as the logarithm of a negative reading. |
| `:unidentified`, `:weak_instruments` | The instruments of [`fitiv`](@ref) do not move the regressors enough. For a [`Volterra`](@ref) series and [`Blocks`](@ref): the input never changes, the output does not follow it, or too few samples are left after the memory. |
| `:overflow`, `:underflow` | Numbers too large or too small for their type. Change the units. |
| `:unsupported` | A standard error cannot be computed reliably for terms that are this similar. |

[`tune`](@ref) and [`compare_direct`](@ref) do not stop at such an error. They mark the candidate as failed and go on.

## No warning, and still wrong

The package cannot see everything. No warning comes for

- a sensor that is stuck, or a run in another unit,
- a logger so fast that the signal hardly moves between two readings, see [Too many readings](@ref),
- a noisy sensor without noise terms, see [Find the terms at the same time](@ref),
- a delay that contains the lag of a valve or a sensor,
- a controller that holds its set point while a live fit keeps learning,
- an instrument that is not independent of the noise,
- numbers from [`fitmap`](@ref) that the data determine badly, see [How sure are the numbers?](@ref),
- a model that is used outside the range of its data.

!!! details "How well is this tested? (implemented)"
    Tests provoke the warnings and errors on this page. How often a warning is missed or comes without need is known for a few of them only, see
    [Correct for a noisy sensor](@ref) and [Numerical notes](@ref).
