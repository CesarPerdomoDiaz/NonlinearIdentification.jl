# Calibrate an entire rolling forecast after model selection

Choose the sampling unit first. This example simulates independent runs
with a random gain and autocorrelated disturbances within each run. Each
calibration record counts once, regardless of the number of predictions.
An acquisition from a unit seen in training is unsuitable as an independent
test unit. For repeated visits, see the research example in
`examples/unit_bands.jl`.

Evidence: **implemented**. A simulated example of the interface. It does not measure coverage.

Reserve development, calibration and final assessment records **before**
choosing candidates. Fix the protocol, horizon, scales, coverage level and
failure policy. The calibration and assessment runs must follow the same
exchangeable sampling protocol, with equal record lengths and consistent
availability. The package checks IDs and metadata. It cannot verify
physical independence, data provenance or absence of drift.

```julia
using NonlinearIdentification, Random
rng = MersenneTwister(431)
function independent_run(rng, id)
    u = randn(rng, 64)
    e = 0.1 .* randn(rng, 64)
    for k in 2:64
        e[k] += 0.7 * e[k-1]
    end
    gain = 0.6 + 0.12 * randn(rng)
    y = [0.; 0.; gain .* u[1:end-2]] .+ e
    Experiment(y, u, 0.1; id, yunits=["V"])
end
dev = [independent_run(rng, i) for i in 1:8]
cal = [independent_run(rng, i) for i in 9:47]
options = (linear=NARX([constant(), U(1)]),
           quadratic=NARX([constant(), U(1), U(1)^2]))
band = calibrate_runs(options, dev, cal; horizon=2, level=9//10,
                      preprocess=:standardize)
@assert band.rank == 36 && length(band.scores) == 39
fresh = independent_run(rng, 48)
p = run_interval(band, fresh; origin=17)
@assert p.target == 19
result = assess_run(band, fresh)
@show band.selection.chosen band.widths p.status p.lower p.upper result
```

Only development folds determine model choice and preprocessing. Calibration
uses the maximum scaled absolute error across channels and eligible targets
for each independent run. The rank includes the prospective assessment run.
For 39 calibration runs at the 90% level, the radius is the 36th smallest
maximum. Ties count as covered. One new run is covered if **all** its
eligible targets fall inside the corresponding intervals. This is a rolling
forecast with fresh measurements at each origin. It says nothing about a
free simulation, coefficient confidence or causal identification.

A two-sample horizon leaves the last two samples unavailable as origins.
A failed forecast gives the path infinite score. Too few calibration runs
or a nonfinite selected width prevents issuance. Record each abstention and
each failed assessment. Repeating the experiment until a band is available
can invalidate coverage. The usual finite-score rank argument is marginal
over calibration and a fresh run, without conditioning on a successful
issuance, a particular controller, or a particular operating point. It needs
exchangeable runs. In the only test on measured units, [battery cells](../experiments/cells/README.md), a 90 % band covered
114 of 140 new cells of the laboratories of the calibration, too few to show 80 %, and 1 of 54 cells of a new laboratory,
where the assumption did not hold (independent experimental validation).

For an empirical coverage study, repeat the complete selection and
calibration pipeline on independent panels. Report panel counts, failures,
widths and whole-run coverage. Do not treat overlapping targets on one
trajectory as independent validation trials.
