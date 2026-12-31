using NonlinearIdentification, Test, Random

@testset "Summaries in the console" begin
    long(x) = sprint(show, MIME"text/plain"(), x; context = (:limit => true, :displaysize => (24, 80)))
    # A summary fits the window, ends without a blank line and has no wall of digits.
    fits(s) = maximum(textwidth, split(s, '\n')) <= 100 && !endswith(s, '\n') && !occursin(r"\d\.\d{7,}", s)
    function trial(seed; n = 200, id = "run $seed")
        rng = Xoshiro(seed); u, y = randn(rng, n), zeros(n)
        for k in 2:n
            y[k] = 0.8y[k - 1] + u[k - 1]
        end
        Experiment(y + 0.3randn(rng, n), u, 0.1; id, ynames = "speed", yunits = "m/s", unames = "valve")
    end
    ds = trial.(1:4); d = first(ds)
    s, noisy = NARX([Y(1), U(1)]), NARX([Y(1), U(1), E(1)])
    m, els = fit(s, ds), fit(noisy, ds, ELS())
    direct = fitdirect(s, ds; horizon = 2, preprocess = :standardize)
    cases = [
        m => ["Model with 2 terms, sampled every 0.1 s", "speed[k] = 0."],
        direct => ["Model for 2 steps ahead with 2 terms", "speed[k-2]", "center", "scale"],
        els => ["converged after", "std. error", "e1[k-1]", "fields: model"],
        fit(noisy, ds, ELS(maxiter = 1)) => ["NOT converged: maxiter", "warnings: "],
        tune([(s, LeastSquares()), (s, FROLS(max_terms = 1)), (noisy, ELS())], ds) => ["3 candidates, 4 folds", "free run", "FROLS(max_terms=1)", "1 of 2", "best in each fold: ", "best: ", "refit=true"],
        tune((; slow = (NARX([Y(1)]), LeastSquares()), good = (s, LeastSquares())), ds) => ["slow", "best in each fold: good, good, good, good", "best: good"],
        tune(["delay $d" => (NARX([Y(1), U(d)]), LeastSquares()) for d in 1:3], ds) => ["delay 1", "best: delay 1"],
        tune([(s, LeastSquares())], ds; objective = :horizon, horizon = 3, refit = true) => ["3 steps ahead", "refitted on all records"],
        tune([(NARX([Y(1), U(d)]), LeastSquares()) for d in 1:14], ds) => ["and 4 more"],
        tune([(NARX([U(1), U(1)^2]), FROLS(forced = [1, 2]))], [Experiment(randn(20), ones(20), 1.0; id = "$i") for i in 1:2]) => ["every candidate failed"],
        compare_direct((; hold = NARX([Y(1)]), s), ds; horizon = 2) => ["2 candidates, 2 steps ahead", "acceptable", "chosen: s"],
        assess_direct((; s), ds; horizon = 1, holdout = "run 4") => ["Assessment on run 4: scored", "chosen: s, fitted on standardized channels", "RMSE"],
        design_report(s, ds) => ["2 terms on 796 rows of speed: the data can tell them apart\n", "cosine", "valve[k-1]"],
        design_report(NARX(ylags = 1:3, ulags = 1:2, basis = PolynomialBasis(3)), ds) => ["no exact copies, but some are similar", "above 30: single coefficients can be uncertain"],
        design_report(NARX([U(1), U(1)^2]), Experiment(zeros(9), repeat([0, 1, 1], 3), 1.0)) => ["the data can only tell 1 apart", "rank_deficient"],
        fitiv(s, ds; instruments = [U(1), U(2)]) => ["Fit with 2 instruments on 792 rows", "strength", "first-stage F"],
        fitmap(ParametricMap(:law, (p, y, u) -> p[1] * y + p[2] * u, [Y(1), U(1)]), ds, [0.5, 0.5]) => ["Converged", "parameters: 0."],
        refine(m, ds) => ["parameters", "speed[k] ="],
        split_gaps([1.0, NaN, 3, 4, 6], nothing, 1.0; timestamps = [0, 1, 2, 3, 5]) => ["3 records from 5 rows, 1 dropped", "invalid_signal", "irregular_step"],
        split_gaps([NaN], nothing, 1.0) => ["0 records from 1 row, 1 dropped"],
        align_input(0.0:2, [0.0], [1.0]; received_at = [1.0], max_age = 1) => ["1 of 3 decisions had a reading that was not too old, 1 unavailable, 1 stale"],
        ols_uncertainty(s, ds) => ["794 degrees of freedom", "speed[k-1]"],
        ols_uncertainty([ones(9) 1.0:9], collect(1.0:9)) => ["column 2"],
        hac_uncertainty(s, ds; lags = 3) => ["correlated over 3 lags"],
        paired_interval([1.0, 2, 3], [2.0, 2.5, 4]) => ["Mean difference -0.8333, 95 % interval"],
        selection_stability((; s), ds; horizon = 1, draws = 5) => ["5 resampled sets of groups", "share"],
        scorecard((; m, els), ds[1:2]; horizons = [1, 3]) => ["12 scores", "free run", "3 steps ahead", "recorded", "none", "m/s"],
        metrics(predict(m, d), d) => ["Errors of 1 output", "rmse"],
        diagnostics(predict(m, d), d) => ["earlier errors", "input 1", "95 % band"],
        selectionpath(fit(s, ds, FROLS())) => ["2 selected terms", "share of the output explained"],
        selectionpath(m) => ["0 selected terms"],
        input_requirements(m; horizon = 3) => ["needed after the forecast origin", "1, 2"],
        input_requirements(m) => ["Needs no input"],
        forecast(direct, d) => ["Forecast for sample 202, 2 steps after sample 200: "],
        cadence_report(direct, ds) => ["12 rows, errors by the offset of the origin", "baseline: persistence"],
        ds => String[],
    ]
    for (x, facts) in cases
        text = long(x)
        @test all(f -> occursin(f, text), facts)
        x === ds || @test fits(text)
        x === ds || @test startswith(sprint(show, x), r"Report\(|NonlinearIdentification|@Named|speed|NamedTuple|2-step|\[")
    end
    band = calibrate_runs((; s), ds, trial.(11:29); horizon = 2)
    fresh = trial(30)
    for (x, facts) in (
            band => ["Band for 2 steps ahead, level 0.9, from 19 calibration units", "speed ± ", "chosen: s"],
            run_interval(band, fresh; origin = 9) => ["Forecast for sample 11", "between"],
            assess_run(band, fresh) => ["run 30: ", "the band"],
        )
        @test all(f -> occursin(f, long(x)), facts) && fits(long(x))
    end
    # Names must be distinct, and a named tuple keeps its order.
    named = tune([:a => (s, LeastSquares()), :b => (NARX([Y(1)]), LeastSquares())], ds)
    @test named.names == ["a", "b"] && named.names[named.best] == "a"
    @test_throws "distinct" tune([:a => (s, LeastSquares()), "a" => (s, LeastSquares())], ds)
    # A narrow window shows fewer rows and breaks long equations.
    many = fit(NARX(ylags = 1:3, ulags = 1:3, basis = PolynomialBasis(2)), ds)
    @test fits(long(many)) && count(==('\n'), long(many)) > 5
    @test occursin("and ", long(design_report(NARX(ylags = 1:3, ulags = 1:3, basis = PolynomialBasis(2)), ds)))
end

@testset "Reports and tables behave like what they hold" begin
    d = Experiment(sin.(1:60), cos.(0.7 .* (1:60)), 1.0; id = "a")
    s = NARX([Y(1), U(1)])
    r = design_report(s, d)
    @test r == design_report(s, d) && isequal(r, design_report(s, d)) && hash(r) == hash(design_report(s, d))
    @test r != design_report(NARX([Y(1)]), d)
    @test :rank in propertynames(r) && haskey(r, :rank) && !haskey(r, :nothing) && get(r, :nothing, 1) == 1
    @test NamedTuple(r).rank == r.rank == Dict(pairs(r))[:rank] == 2
    @test merge(r, (; rank = 0)).rank == 0 && (; r..., more = 1).more == 1
    rows = scorecard((; a = fit(s, d), b = fit(NARX([Y(1)]), d)), d; horizons = [1, 2])
    T = typeof(rows)
    @test rows isa AbstractVector && length(rows) == 6 && rows[1].model == "a" && rows[2:3] isa T
    @test filter(r -> r.model == "b", rows) isa T && length(filter(r -> r.model == "b", rows)) == 3
    @test sort(rows; by = r -> r.rmse) isa T && issorted([r.rmse for r in sort(rows; by = r -> r.rmse)])
    @test isequal(rows, collect(rows)) && isequal(copy(rows), rows)
end

@testset "Predicting with noise terms that can grow" begin
    d = Experiment([1.0, 2.0, 1.5, 1.8], 1.0)
    model = Model(NARX([Y(1), E(1)]), d, [0.5, 2.0])
    report(; more...) = NonlinearIdentification.Report(:tune, (; model, more...))
    # A fit and a search store the warning under different names.
    for r in (report(warnings = [:possible_noninvertibility]), report(refit_warnings = [:possible_noninvertibility]))
        @test_logs (:warn, r"without limit") predict(r, d)
        @test_logs simulate(r, d)
    end
    @test_logs predict(report(warnings = Symbol[]), d)
end
