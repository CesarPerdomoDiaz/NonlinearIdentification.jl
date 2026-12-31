using NonlinearIdentification, Test, Random, LinearAlgebra, TOML

@testset "Direct forecasts at a fixed horizon" begin
    function coupled(i, T = Float64)
        rng = MersenneTwister(i)
        u = randn(rng, 2, 91 + i)
        y = randn(rng, size(u))
        for k in 6:size(y, 2)
            y[1, k] = 0.37y[1, k - 4] + 0.6u[1, k - 4] + 0.15u[2, k - 5] * y[2, k - 4]
            y[2, k] = -0.28y[2, k - 5] + 0.59tanh(u[1, k - 4]) + 0.2
        end
        Experiment(T.(y), T.(u), 0.05; id = "trial-$i", yunits = ["V", "A"])
    end
    train, d = coupled.(1:3), coupled(4)
    spec = NARX(
        [
            [Y(1), U(1), U(2, 2) * Y(1, 2)],
            [Y(2, 2), basis(:saturate, tanh, U(1)), constant()],
        ]
    )
    m = fitdirect(spec, train; horizon = 4, blockrows = 14, weighting = :records)
    @test m isa DirectModel{Float64}
    @test m.horizon == 4 && m.warmup == 2
    @test_throws ArgumentError compare_direct((; spec), train; horizon = 4)
    scaled = compare_direct((; spec), train; horizon = 4, scales = [1.0, 0.1])
    @test scaled.chosen === :spec && scaled.summary[1].loss < 1.0e-12
    @test m.model.equations[1].coefficients ≈ [0.37, 0.6, 0.15] atol = 1.0e-12
    @test m.model.equations[2].coefficients ≈ [-0.28, 0.59, 0.2] atol = 1.0e-12
    @test occursin("u2[k-5]", equation(m))
    @test all(x -> x.max_lead == 0, input_requirements(m))
    p = predict(m, d)
    @test (p.mode, p.horizon, p.input_leads, p.initialization) == (:forecast, 4, [0, 0], 5)
    @test all(isnan, p.values[:, 1:5])
    @test p.values[:, 6:end] ≈ d.y[:, 6:end] atol = 1.0e-12 rtol = 0
    @test all(x -> x.rmse < 1.0e-12, metrics(p, d))
    @test all(x -> x.n == length(d) - 5, metrics(p, d))
    @test_throws DimensionMismatch metrics(p, coupled(5))
    for o in (2, 9, 38, 86)
        point = forecast(m, d; origin = o)
        @test point.target == o + 4 && point.status === :ok
        @test point.values == p.values[:, o + 4]
        @test forecast(m, d.y[:, (o - 1):o], d.u[:, (o - 1):o]).values == point.values
        later = deepcopy(d)
        later.y[:, (o + 1):end] .= 1.0e7
        later.u[:, (o + 1):end] .= -1.0e7
        @test predict(m, later).values[:, o + 4] == point.values
        @test forecast(m, later; origin = o) == point
    end
    @test forecast(m, d).target == length(d) + 4
    @test_throws ArgumentError forecast(m, d; origin = 1)
    @test_throws ArgumentError forecast(m, d; horizon = 1)
    @test_throws ArgumentError predict(m, d; horizon = 5)
    @test_throws ArgumentError input_requirements(m; horizon = 2)
    @test_throws ArgumentError forecast(m, d.y[:, 1:1], d.u[:, 1:1])
    @test_throws DimensionMismatch forecast(m, d.y, d.u[:, 1:(end - 1)])
    @test_throws ArgumentError forecast(m, d.y, fill(NaN, size(d.u)))
    @test_throws ArgumentError forecast(m, d; limit = 0)
    @test_throws ArgumentError predict(m, Experiment(d.y, d.u, d.Ts))
    @test_throws ArgumentError fitdirect(spec, d; horizon = 0)
    @test_throws ArgumentError fitdirect(spec, d; horizon = true)
    @test_throws ArgumentError fitdirect(spec, d; horizon = length(d))
    @test_throws ArgumentError fitdirect(NARX([U(0)]; contemporaneous = [1]), d; horizon = 4)
    @test_throws ArgumentError fitdirect(NARX([basis(:err, abs, E(1))]), train[1]; horizon = 4)
    @test_throws ArgumentError fitdirect(spec, [d, d]; horizon = 4)
    @test !applicable(simulate, m, d.u)
    bad = predict(m, d; limit = 1.0e-15)
    @test bad.first_invalid == 6 && bad.status === :diverged
    @test all(x -> x.rmse == Inf && x.nfinite == 0, metrics(bad, d))
    single = forecast(m, d; origin = 2, limit = 1.0e-15)
    @test single.reason === :limit_exceeded && all(isnan, single.values)
    low = fitdirect(spec, coupled(1, Float32); horizon = 4)
    @test eltype(predict(low, d).values) == Float64
    @test eltype(forecast(low, coupled(2, Float32)).values) == Float32
    @test forecast(low, d; origin = 8).values == predict(low, d).values[:, 12]
    mktempdir() do dir
        path = joinpath(dir, "direct.toml")
        save_model(path, m)
        @test_throws ArgumentError load_model(path)
        registry = Dict(:saturate => tanh)
        recovered = load_model(path; registry)
        @test recovered isa DirectModel && recovered.horizon == 4
        @test equation(m) == equation(recovered)
        @test isequal(p.values, predict(recovered, d).values)
        doc = TOML.parsefile(path)
        doc["horizon"] = 5 # Changes information requirements of retained terms.
        open(io -> TOML.print(io, doc), path, "w")
        @test_throws ArgumentError load_model(path; registry)
        doc["horizon"] = 4
        doc["extra"] = "unexpected"
        open(io -> TOML.print(io, doc), path, "w")
        @test_throws ArgumentError load_model(path; registry)
    end
end

@testset "Matched origins and trial boundaries" begin
    # Solving for y[o+3] by independent row construction, with very different
    # boundary values, catches leakage across records and off-by-one lags.
    trials = [
        Experiment(
            collect(1.0:(15 + i)) .^ 2 .+ 100i,
            cos.((1:(15 + i)) .* i), 0.1; id = i
        ) for i in 1:4
    ]
    spec = NARX([Y(1), U(2), constant()])
    X = reduce(vcat, [hcat(d.y[1, 2:(end - 3)], d.u[1, 1:(end - 4)], ones(length(d) - 4)) for d in trials])
    y = reduce(vcat, [d.y[1, 5:end] for d in trials])
    m = fitdirect(spec, trials; horizon = 3)
    @test only(m.model.equations).coefficients ≈ X \ y atol = 1.0e-10
    d = trials[1]
    short = fitdirect(NARX([U(1)]), trials; horizon = 1)
    @test equation(short) == equation(fit(NARX([U(1)]), trials))
    rec = fit(spec, trials)
    rows = scorecard((; short, m, rec), d)
    @test length(rows) == 4
    @test all(r -> r.first_target == 5 && r.n == length(d) - 4, rows)
    @test all(r -> r.mode === :forecast && iszero(only(r.input_leads)), rows[1:2])
    @test rows[end].mode === :replay && :measured_inputs in rows[end].warnings
    origins = scorecard((; short, m), d; align = :origins)
    @test all(r -> r.first_target - r.horizon == 2 && r.last_target - r.horizon == length(d) - 3, origins)
    @test_throws ArgumentError scorecard(m, d; horizons = (1, 3))
    @test_throws ArgumentError scorecard(m, d; simulation = true)
    @test_throws ArgumentError scorecard(m, d; plans = [])
    @test_throws ArgumentError scorecard((; short, m), d; horizons = 1)
    autonomous = Experiment(sin.((1:70) ./ 7), 0.1)
    auto = fitdirect(NARX([Y(1), Y(2)]), autonomous; horizon = 5)
    @test forecast(auto, autonomous.y, nothing).values ≈ [sin(75 / 7)] atol = 1.0e-11
    @test isempty(input_requirements(auto))
    constant_model = fitdirect(NARX([constant()]), d; horizon = 4)
    @test first(scorecard(constant_model, d)).first_target == 5
    poly = NARX(; ylags = Int[], ulags = 1:4, basis = PolynomialBasis(2; allowed = t -> t == U(1)))
    @test fitdirect(poly, d; horizon = 3).warmup == 4
    @test Y(1) .* U.(1:3) == [Y(1) * U(i) for i in 1:3]
end

@testset "Select, reject and refit direct candidates" begin
    function delay_data(i)
        u = randn(MersenneTwister(i), 100)
        Experiment([0.0, 0.0, 0.0, (1.5 .* u[1:(end - 3)] .+ 0.02 .* u[1:(end - 3)] .^ 2)...], u, 0.1; id = i)
    end
    ds = delay_data.(1:4)
    options = (
        simple = NARX([U(1)]), rich = NARX([U(1), U(1)^2, U(4)]),
        sparse = (NARX([U(1), U(1)^2]), FROLS(max_terms = 2)),
    )
    r = compare_direct(options, ds; horizon = 3, groups = [:a, :a, :b, :b], margin = 0.1)
    @test r.chosen === :simple && r.best in (:rich, :sparse)
    @test r.summary[1].selected && !r.summary[1].tied
    @test r.summary[2].tied && r.summary[3].tied
    @test length(r.history.simple.folds) == 2
    @test all(f -> isempty(intersect(f.train_ids, f.validation_ids)), r.history.simple.folds)
    @test all(s -> s.n == 94 && all(iszero, s.input_leads), r.history.simple.folds[1].scores)
    @test all(s -> s.mode === :forecast, r.history.simple.folds[1].scores)
    @test isnothing(r.refit_failure)
    @test r.model.warmup == r.warmup == 4
    @test only(scorecard(r.model, delay_data(5))).first_target == 7
    @test equation(r.model) == equation(fitdirect(NARX([U(1)]; warmup = 4), ds; horizon = 3))
    strict = compare_direct(options, ds; horizon = 3, max_loss = 0.01, margin = 0.1)
    @test strict.chosen === :rich && !strict.summary[1].acceptable
    rejected = compare_direct((simple = options.simple,), ds; horizon = 3, max_loss = 0.01)
    @test rejected.chosen === nothing && rejected.model === nothing
    failed = compare_direct(options, ds; horizon = 3, limit = 1.0e-8)
    @test isnothing(failed.best) && isnothing(failed.chosen) && isnothing(failed.model)
    @test all(r -> r.failed_folds == 4 && !r.tied, failed.summary)
    @test all(f -> f.scores[1].first_invalid == 7, failed.history.rich.folds)
    cv = compare_direct(options, ds[1]; horizon = 3, split = :chronological, cutoffs = [45, 75])
    @test [only(f.scores).n for f in cv.history.rich.folds] == [24, 19]
    @test cv.chosen === :rich
    # A missing domain at a split boundary affects the final refit only.
    boundary = Experiment(ones(50), [ones(23); -1.0; ones(26)], 1.0)
    root = NARX([basis(:root, sqrt, U(1))])
    failed_refit = compare_direct((; root), boundary; horizon = 3, split = :chronological, cutoffs = 25)
    @test failed_refit.chosen === :root && isnothing(failed_refit.model)
    @test failed_refit.refit_failure.reason === :undefined_term
    @test_throws ArgumentError compare_direct(options, ds; horizon = 3, margin = -0.1)
    @test_throws ArgumentError compare_direct(options, ds; horizon = 3, max_loss = NaN)
    @test_throws ArgumentError compare_direct(options, ds; horizon = 3, warmup = 2)
    @test_throws ArgumentError compare_direct(options, ds; horizon = 3, groups = fill(1, 4))
    @test_throws ArgumentError compare_direct((bad = (options.simple, ELS()),), ds; horizon = 3)
    invalid = NARX([basis(:bad, x -> throw(OverflowError("term")), U(1))])
    partial = compare_direct((; invalid, good = options.simple), ds; horizon = 3)
    @test partial.chosen === :good
    @test all(f -> f.reason === :undefined_term, partial.history.invalid.folds)
end

@testset "Delivered output prefix in direct forecasts" begin
    rng = MersenneTwister(29)
    y, u = randn(rng, 80), randn(rng, 80)
    d = Experiment(y, u, 1.0)
    for preprocess in (:none, :standardize), h in (1, 3)
        spec = NARX([constant(), U(1), Y(4), U(2) * basis(:nested, tanh, Y(3))])
        m = fitdirect(spec, d; horizon = h, preprocess)
        p = forecast(m, d; origin = 36)
        q = forecast(m, d; origin = 36, output_age = 2)
        @test p == q
        @test forecast(m, y[33:34], u[33:36]; output_age = 2).values == q.values
        @test forecast(m, y[1:34], u[1:36]; output_age = 2) == q
        changed = deepcopy(d)
        changed.y[:, 35:end] .= NaN
        @test forecast(m, changed; origin = 36, output_age = 2) == q
        waiting = forecast(m, changed; origin = 36, output_age = 3)
        @test waiting.status == :unavailable && waiting.reason == :output_not_delivered
        @test all(isnan, waiting.values) && waiting.target == 36 + h
        @test forecast(m, y[1:33], u[1:36]; output_age = 3).status == :unavailable
        @test forecast(m, Float64[], u[1:10]; output_age = 10).status == :unavailable
        @test_throws ArgumentError forecast(m, d; origin = 36, output_age = 37)
        @test_throws ArgumentError forecast(m, d; output_age = -1)
        @test_throws ArgumentError forecast(m, d; output_age = true)
        @test_throws ArgumentError forecast(m, d; output_age = 2.0)
        @test_throws DimensionMismatch forecast(m, y, u; output_age = 2)
        @test_throws ArgumentError forecast(m, y[1:2], u[1:3]; output_age = 1)
    end
    # All equations must be eligible before a user basis is invoked.
    calls = Ref(0)
    counted(x) = (calls[] += 1; x)
    multi = Experiment(permutedims(hcat(y, reverse(y))), u, 1.0)
    two = NARX([[basis(:counted, counted, U(1))], [Y(1, 2)]])
    model = fitdirect(two, multi; horizon = 2)
    calls[] = 0
    wait = forecast(model, multi; origin = 12, output_age = 1)
    @test wait.status == :unavailable && length(wait.values) == 2 && all(isnan, wait.values)
    @test calls[] == 0
    @test forecast(model, multi; origin = 12).status == :ok && calls[] == 1

    # Only retained terms can prevent issuance after sparse selection.
    clean = Experiment([0.0;0.0;u[1:(end - 2)]], u, 1.0)
    sparse = fitdirect(NARX([U(1), Y(1)]), clean, FROLS(max_terms = 1); horizon = 2)
    @test forecast(sparse, Float64[], u; output_age = 80).values ≈ [last(u)]
    free = fitdirect(NARX([Y(3)]), Experiment(y, 1.0); horizon = 3)
    @test forecast(free, y[1:28], nothing; output_age = 2) ==
        forecast(free, Experiment(y, 1.0); origin = 30)
    @test forecast(free, y[1:27], nothing; output_age = 3).status == :unavailable
end
