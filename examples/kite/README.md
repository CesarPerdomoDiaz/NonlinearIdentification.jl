# Identifying a kite heading-rate law

Use **cycles 1–55 only** for development. The [frozen study results](RESULTS.md) preserve the first evaluation of all 22 reserved cycles. Use the offline viewer below to inspect those archived scores. To assess transfer on another flight, start with the [prospective protocol](INDEPENDENT_FLIGHT.md). No independent flight has been evaluated.

Can a short history of measured steering and apparent speed reproduce the turns of a kite? This example follows one 25 m² V3 flight at Valkenburg on 8 October 2019. It uses 10 Hz measurements from TU Delft and [Kitepower](https://thekitepower.com/). The hardware and conservative flight settings predate current commercial systems. See [data credit, modifications and reuse conditions](ATTRIBUTION.md) and [the source record](https://doi.org/10.4121/19376174).

## Explore the score table

Build a standalone HTML comparison from the 1,210 archived rows. Use a new destination. Open the HTML file locally to compare two fitted equations on the same cycles and horizon. The optional second command tests all 605 pairs and horizon choices using Node.js.

```sh
python examples/kite/explore.py outputs/Kite_Explorer.html
node examples/kite/test_explorer.js outputs/Kite_Explorer.html
```

The Python builder uses only the standard library. The viewer contains its own data and does not access the raw flight recordings.

## Try a single fit

Run `julia --project=. examples/kite/first_fit.jl` for a [standalone fit](first_fit.jl) using the bundled development cycles. The script prints the equation and selected terms. On cycles 41–55 the two expected mean cycle RMSEs are 0.162922 rad/s for the speed-scaled FIR and 0.150936 rad/s for the selected NFIR. Each cycle has equal weight in this comparison. Both fits use cycles 1–40.

## Run the experiment

At the package root, with the local project active, run these commands in separate Julia processes. Choose a new output directory for each run. The first command checks the seven reference models. The second also compares four additional models and runs sensitivity checks. Both use only the included development data. They require no account, Python, plotting package or network.

```sh
julia --project=. examples/kite/test.jl
julia --project=. examples/kite/run.jl pilot run-pilot
```

For a smaller interactive fit, try this in a fresh Julia session launched with `julia --project=.` from the package root.

```julia
using NonlinearIdentification
include("examples/kite/run.jl")
records = KiteStudy.development()
data = KiteStudy.trial.(records)
spec, labels = KiteStudy.dictionary(:selected_nfir)
m = fit(spec, data[1:40], FROLS(max_terms=8, forced=[1,2]))
println(equation(m))
println(labels[m.equations[1].selected])
d = data[41]
p = simulate(m, d.u; history=prefix(d,10))
println(metrics(p,d)[1].rmse)
```

The expected development reference for cycle 41 is **0.148123 rad/s**. `selectionpath(m)` shows which terms entered, their incremental error reductions and the coefficient trajectory. All comparisons below use the same ten-sample initialization.

## Derive the target before choosing a model

Heading is the direction of the kite's longitudinal axis projected into the plane tangent to the tether sphere. Positive angles are clockwise looking from above the kite toward the origin. Course instead follows the velocity. Euler yaw, body yaw rate and this heading derivative are different observables. A moving reference frame also contributes to the derivative.

Let the raw angle be ψ in radians. A change from near 2π to near zero should count as a small change. Wrap each difference onto the principal interval and assign its rate to the **end** of the sample interval.

```math
y_k=\frac{\operatorname{atan2}(\sin(\psi_k-\psi_{k-1}),\cos(\psi_k-\psi_{k-1}))}{0.1}.
```

This assumes less than half a turn in 100 ms. Differences amplify measurement noise. The first sample has no rate. It keeps an unused zero slot for raw indexing. With maximum output lag two and the first target at row 11, that slot cannot enter any equation. A record ends whenever the file, phase, sampling interval or validity of the required inputs changes. The raw loader reports excluded rows and short fragments before constructing differences. A non-monotone timestamp or changed schema is a hard error.

Use realized steering divided by 100 as the signed fraction s. The measured apparent speed v comes from an off-centre pitot sensor. At a fixed lag d, a simple speed-scaled model is

```math
\hat y_k=b_0v_k+b_1v_ks_{k-d}.
```

The second term allows the response to grow with speed. The first permits an offset that also scales with speed. This adapts the form of a published [yaw-rate law](https://doi.org/10.5194/wes-10-2161-2025) to our different target. A fitted discrete lag combines timing and dynamics. The depower range in development was only about 0.011 percentage points, insufficient to identify its influence.

The nonlinear finite impulse response (NFIR) dictionary contains speed and, for each lag from 1 to 10, speed times steering, speed times steering times absolute steering, and steering alone. The odd nonlinear term changes sign when the steering reverses. Force speed and speed times steering at lag one. Forward orthogonal least squares then adds six terms, using uncentred response energy. An eight-term comparison eliminates every absolute-value term while retaining the same lag range and search budget.

## Read the evidence

The following values come from the **independent NumPy references**. Julia checks the term identities, delays, six incremental error reductions, fitted coefficients, training and development losses, and all 105 development simulation scores to absolute tolerance 1e-8. The comparison targets are read after the seven fits and their evaluation.

| Equation | One-step RMSE | Simulation RMSE |
|---|---:|---:|
| Steering and intercept | 0.202271 | 0.202271 |
| Speed and speed × steering | 0.195079 | 0.195079 |
| ARX with two output lags | 0.147934 | 0.420559 |
| Nonlinear ARX with two output lags | 0.147452 | 0.392646 |
| Ten steering lags plus speed and intercept | 0.179037 | 0.179037 |
| Speed and ten speed-scaled steering lags | 0.162922 | 0.162922 |
| Selected eight-term NFIR | 0.150936 | 0.150936 |

Each entry is the arithmetic mean of 15 per-cycle errors in rad/s for cycles 41–55. Least squares weights every eligible row equally within cycles 1–40. The first four families choose their lag by comparing the mean training simulation RMSE across ten delays, with the smaller delay winning ties. The remaining families consider all ten lags. The pilot has 36,971 training and 12,971 scored development rows.

![First development cycle, measured and replayed heading rate](figures/trace.svg)

The nonlinear ARX has lower one-step error than the selected NFIR. In simulation its errors accumulate because each prediction feeds back into the equation. For input-only models, predicted and simulated outputs coincide on common rows. At longer horizons the reported metrics still change slightly because the first eligible row moves. Even the free run assumes the complete **measured exogenous sequence**. The selected NFIR reads apparent speed at the target and steering up to one sample earlier, so at 10 Hz a five-step prediction uses speed up to 0.5 s and steering up to 0.4 s after the origin. `input_requirements` reports this for any fitted model. For operational forecasting the future steering and speed would need a schedule or a forecast.

![Paired development error by cycle](figures/cycles.svg)

The selected NFIR improved on the speed-scaled ten-lag model on all 15 development cycles. The paired mean difference was −0.01199 rad/s. A non-circular moving-block bootstrap of successive cycles gave a descriptive 95% interval of [−0.01503, −0.01028] at block length three. The corresponding intervals at block lengths two and five were [−0.01464, −0.01011] and [−0.01463, −0.01067]. These intervals condition on the chosen equations, and reuse development cycles examined during model design. The flight is a single sequence under feedback. This evidence cannot establish causation, transfer to other flights, or a controller safety margin.

The per-cycle tables include all five modes and failure flags. Adjacent steering columns in training have correlations near 0.998. The selected lag identities therefore need care. Early-block support changes, same-budget ablation and sensitivity checks help separate effects of redundancy, memory and nonlinear shape.

### How sensitive is that comparison?

The [independent sensitivity check](check_sensitivity.py) refits every candidate by least squares after a single QR reduction of the complete design and target. This confirms the eight identities and six incremental reductions without reusing the selection algorithm. With the same ten-sample guard, the eight-term model restricted to linear and bilinear products scored 0.15964 rad/s. The eight selected terms were the same when fitting cycles 1–20, 1–30 and 1–40, although the ninth term varied.

For the following timing probes, all four fits used an extra guard sample so delayed steering was available even at lag ten.

| Probe | Mean simulation RMSE in rad/s |
|---|---:|
| Unchanged inputs and raw rate | 0.15099 |
| Speed delayed by another 100 ms | 0.15124 |
| Steering delayed by another 100 ms | 0.15343 |
| Trailing two-sample average of rate | 0.12664 |

The lower last number reflects a smoother target with 50 ms more delay. It provides no evidence of improved raw-rate prediction. Delaying steering changed the selected support even though average error changed by only about 0.00244 rad/s.

## How the archived evaluation was separated from development

The study at version `a416af2`, from before this repository began, used the [pinned individual flight files](https://github.com/awegroup/Flightdata08102019/tree/d5a8c1b17fdeaa2ed817501f55ed636a4731ee63). Every fit remained fixed at cycles 1–40. Cycles 56–65 provided one forward validation check using [ten recorded file identities](validation_blobs.csv). The freeze bound the validation manifest, exact code, inputs, models, thresholds, random seed and splits. A one-use marker recorded the start of the final evaluation on cycles 66–87. The [manifest digests and scores](RESULTS.md#integrity) identify that evaluation.

The scripts for later flight segments remain available for provenance. Do not fetch, replay or tune against the held recordings. Any redesign informed by the results needs confirmation on a **different flight**.

### Forward-validation reference

A separate [NumPy replay](verify.py) applied the seven original equations to 8,491 eligible samples in cycles 56–65, retaining all initial coefficients. The selected NFIR had mean per-cycle RMSE 0.15396 rad/s, against 0.16619 for the speed-scaled ten-lag FIR. The NFIR had lower error in each of the ten cycles. The paired 95% block interval at length three was [−0.01423, −0.01110] rad/s. These observations informed no model choices. They are forward validation from the same flight, and the final segment remains separate.

The independent pitch and yaw projection agreed with the 8,591 supplied validation headings to within 0.000007 rad except at two samples. The wrapped discrepancy was 0.00771 rad at traction row 323 of cycle 56 and 0.07181 rad at row 284 of cycle 59. These are geometry discrepancies, with no established cause. The eligibility rule retained both observations. Excluding them after inspecting validation could bias the comparison.

## Inspect the saved run

- `run.toml`, `SHA256SUMS`, `models/`, `coefficients.csv`, `selection.csv` and `development/grid.csv` identify the settings, equations and search path. The direct persistence rule repeats the last measured rate in prediction and holds the last initialization rate constant in a free run.
- `cycles.csv` and `scores.csv` give one-step, rolling 5/10/20-step and free-run results. Horizon zero means free run. For each horizon h the first eligible raw row is 10 + max(1,h). Errors use prediction minus observation. The absolute 95th percentile uses nearest rank. A nonfinite output or absolute rate above 10⁶ rad/s gives infinite loss for the full cycle, with segment and first invalid index. No clipping or restarting is allowed. The archived `predictions/` files keep the finite prefix and use NaN for unavailable predictions.
- `residuals.csv` gives autocorrelation and correlations between residuals and inputs at nonnegative lags, including squared diagnostics. Here the conventional residual is observation minus prediction. A positive lag uses earlier inputs. `angle_drift.csv` integrates the simulated rate from the last initialization angle and reports both wrapped and accumulated drift. `strata.csv` uses flight labels for left and right from the ground observer's perspective. Speed thirds use only training observations.
- `paired.csv` resamples contiguous cycle blocks 5,000 times at each length with seed 39587. The paired statistic is selected NFIR minus each alternative. Intervals are omitted for nonfinite pairs. Julia and NumPy have distinct random streams.
- `early_blocks.csv` compares six, eight and ten terms on 1–20 → 21–30 and 1–30 → 31–40, selecting a separate tuned model. `refinement.csv` records up to ten simulation-error optimization iterations on the nonlinear ARX support, including termination status. The last iterate is reported even if convergence was not achieved.
- `development/sensitivity.csv` compares raw and one-sample-delayed speed, an extra steering delay and a two-sample trailing mean of the rate. All four use an eleven-sample guard. The trailing mean adds 50 ms delay and changes the target. `development/collinearity.csv` measures delay redundancy.
- `records.csv`, `source_checks.csv` and `geometry.csv` cover retained counts, source hashes and excluded rows where available. Raw-file geometry independently projects the pitch/yaw-derived nose onto local up and side axes in North-East-Down coordinates, then wraps its difference from the supplied heading. Position and attitude uncertainty limit this check. See also [the measurement study](https://doi.org/10.5194/wes-9-1323-2024).

## Independently check the Julia arrays

The optional verifier uses Python 3.11+ and NumPy to replay the **fixed** seven supplied equations. On cycles 41–55 it checks 450,625 finite predictions at absolute tolerance `1e-8` and verifies the unavailable prefixes. To generate only the independent replay, omit `--julia`. The plotting script writes SVG directly.

```sh
python examples/kite/verify.py independent-dev --julia run-pilot
python examples/kite/plot_reference.py independent-dev
python examples/kite/check_sensitivity.py independent-dev/sensitivity.csv
```
