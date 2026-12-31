using Test, Random, NonlinearIdentification

# A supply setpoint that is constant apart from its last bits, next to a real drive.
function plant(T, setpoint; n = 300, seed = 41, id = "train")
    rng = Xoshiro(seed)
    u = randn(rng, n)
    y = zeros(n)
    for k in 2:n
        y[k] = 0.5y[k - 1] + u[k - 1] + 0.05randn(rng)
    end
    return Experiment(T.(y), T.(permutedims([u [setpoint(k) for k in 1:n]])), 1.0; id)
end
laws = NARX([constant(), Y(1), U(1, 1), U(1, 2)])
rmse(m, d) = only(metrics(predict(m, d), d)).rmse

@testset "Standardizing never turns rounding into a regressor" begin
    for T in (Float32, Float64), level in (0.3, -41.7, 1.0e5)
        base = T(level)
        ulp = eps(base)
        control = fitdirect(laws, plant(T, k -> base); horizon = 1, preprocess = :standardize)
        for spread in (1, 2, 8), shift in (1.0e-6, 1.0e-3)
            train = plant(T, k -> isodd(k ÷ 37) ? base + spread * ulp : base)
            test = plant(T, k -> base * (1 + shift); seed = 42, id = "test")
            m = fitdirect(laws, train; horizon = 1, preprocess = :standardize)
            @test m.scaling.uscale[2] == 1
            @test only(m.model.equations).rank == 3
            @test rmse(m, test) ≈ rmse(control, test) rtol = 1.0e-2
            z = apply_scaling(m.scaling, train)
            @test all(iszero, view(z.u, 2, :))
            @test design_report(laws, train; horizon = 1, preprocess = :standardize).columns[4].zero
        end
    end
    # A conversion from kelvin rounds at 298, not at 25. Promotion to Float64
    # cannot improve a record logged in Float32.
    control = fitdirect(laws, plant(Float64, k -> 25.0); horizon = 1, preprocess = :standardize)
    shifted = plant(Float64, k -> 25 * (1 + 1.0e-6); seed = 42, id = "test")
    celsius = plant(Float64, k -> (298.15 + eps(298.15) * isodd(k ÷ 37)) - 273.15)
    @test 0 < maximum(celsius.u[2, :]) - minimum(celsius.u[2, :]) < 1.0e-12
    m = fitdirect(laws, celsius; horizon = 1, preprocess = :standardize)
    @test m.scaling.uscale[2] == 1
    @test rmse(m, shifted) ≈ rmse(control, shifted) rtol = 1.0e-2
    mixed = [plant(Float32, k -> 0.3; id = "single"), plant(Float64, k -> 0.3; seed = 43, id = "double")]
    same = [plant(Float64, k -> 0.3; id = "single"), plant(Float64, k -> 0.3; seed = 43, id = "double")]
    test = plant(Float64, k -> 0.3 * (1 + 1.0e-6); seed = 42, id = "test")
    m, control = (fitdirect(laws, ds; horizon = 1, preprocess = :standardize) for ds in (mixed, same))
    @test m.scaling.uscale[2] == 1
    @test rmse(m, test) ≈ rmse(control, test) rtol = 1.0e-2
    # A shift far beyond the training range is still reported in full.
    s = fit_scaling(plant(Float64, k -> 0.3))
    @test apply_scaling(s, plant(Float64, k -> 0.301)).u[2, 1] ≈ 0.001 rtol = 1.0e-9
end

@testset "A small but real variation keeps its own scale" begin
    train = plant(Float64, k -> 0.3 * (1 + 1.0e-6sin(k)))
    s = fit_scaling(train)
    @test 1.0e-7 < s.uscale[2] < 1.0e-6
    @test only(fitdirect(laws, train; horizon = 1, preprocess = :standardize).model.equations).rank == 4
end

# A response far below the level of its sensor: 1e-6 Hz on a 1e7 Hz oscillator,
# or 0.01 Pa on 1 atm in Float32. Rounding alone would look the same.
function faint(T, level, size; n = 240, seed = 41, id = "train", channel = :y)
    rng = Xoshiro(seed)
    u = randn(rng, n)
    y = [k < 3 ? 0.0 : 0.8u[k - 1] - 0.5u[k - 2] for k in 1:n]
    return channel === :y ? Experiment(T.(level .+ size .* y), T.(u), 1.0; id, ynames = ["reference"]) :
        Experiment(T.(y), T.(permutedims([u (level .+ size .* randn(rng, n))])), 1.0; id, unames = ["drive", "reference"])
end
faint_cases = ((Float64, 1.0e7, 1.0e-6), (Float32, 101325.0, 0.01))
drive2 = NARX([constant(), U(1), U(2)])
both = NARX([constant(), U(1, 1), U(2, 1), U(1, 2)])
std = (; horizon = 1, preprocess = :standardize)

@testset "A set point that flickers in its last digit gets no gain, in any precision" begin
    rng = Xoshiro(5520208); n = 400; w = randn(rng, n)
    plant(u, noise) = (
        y = zeros(n); for k in 2:n
            y[k] = 0.5y[k - 1] + u[k - 1] + 0.1noise[k]
        end; y
    )
    for T in (Float16, Float32, Float64), mixed in (false, true)
        base = T(293.15); point = [rand(rng, Bool) ? base : nextfloat(base) for _ in 1:n]
        # Also beside a channel of another type, which makes the matrix coarser or finer than the channel.
        record(s, w, noise, id) = (
            y = T.(plant(w, noise)); u = mixed ? split_gaps(y, AbstractFloat[s';w'], 1.0; id).records[1].u : permutedims([s T.(w)]);
            mixed ? only(split_gaps(y, AbstractFloat[s';w'], 1.0; id).records) : Experiment(y, u, 1.0; id)
        )
        train = record(point, w, randn(rng, n), "train"); s = @test_logs (:warn, r"ignored the variation") fit_scaling(train)
        @test s.uscale[1] == 1 && all(iszero, apply_scaling(s, train).u[1, :])
        @test undo_scaling(s, apply_scaling(s, train)).u[1, :] == fill(s.ucenter[1], n)
        spec = NARX([constant(), Y(1), U(1, 1), U(1, 2)]); m = fitdirect(spec, train; horizon = 1, preprocess = :standardize)
        @test only(m.model.equations).coefficients[3] == 0
        # A later move of the set point changes nothing.
        w2, noise = randn(rng, n), randn(rng, n)
        score(point) = only(metrics(predict(m, record(point, w2, noise, "test")), record(point, w2, noise, "test"))).rmse
        @test score(fill(T(1.05base), n)) == score(fill(base, n))
        # A function that is not zero at zero must not see the flicker either: in a direct prediction, a forecast and a probe.
        curved = NARX([constant(), Y(1), U(1, 2), basis(:ex, exp, U(1, 1)) * U(1, 2)])
        direct = fitdirect(curved, train; horizon = 1, preprocess = :standardize); scaled = apply_scaling(s, train)
        once = undo_scaling(s, predict(fit(curved, scaled), scaled)).values[1, 2:end]; seen = predict(direct, train)
        @test seen.values[1, 2:end] ≈ once rtol = 1.0e-6
        @test only(forecast(direct, train; origin = n - 1).values) ≈ seen.values[1, n] rtol = 1.0e-6
        @test !any(x -> x.unseen_column, design_report(curved, train; preprocess = :standardize, probe = train).probes)
    end
end

@testset "A fit says when standardizing ignored a real variation" begin
    for (T, level, size) in faint_cases, (channel, spec) in ((:y, drive2), (:u, both))
        ds = [faint(T, level, size; seed = 40 + k, id = "r$k", channel) for k in 1:4]
        m = fitdirect(spec, ds; std...)
        eq = only(m.model.equations)
        @test (channel === :y ? m.scaling.yscale[1] : m.scaling.uscale[2]) == 1
        @test count(==(:variation_ignored), eq.warnings) == 1
        @test all(s -> occursin("variation_ignored", s), (string(m), sprint(show, MIME("text/plain"), m)))
        @test :variation_ignored in only(fitdirect(spec, ds, FROLS(max_terms = 2); std...).model.equations).warnings
        @test :variation_ignored in only(fitdirect(spec, ds; std..., blockrows = 16).model.equations).warnings
        r = compare_direct((only = spec,), ds; std...)
        @test all(f -> :variation_ignored in f.warnings, r.history.only.folds)
        @test :variation_ignored in r.history.only.estimator_warnings
        @test :variation_ignored in r.refit_warnings
        @test all(row -> :variation_ignored in row.warnings, scorecard(m, ds))
        a = assess_direct((only = spec,), ds; holdout = "r4", std...)
        @test :variation_ignored in a.comparison.refit_warnings
        @test all(row -> :variation_ignored in row.warnings, a.scores)
        s = selection_stability((only = spec,), ds; std..., draws = 3, seed = 1)
        @test all(d -> d.chosen === nothing || :variation_ignored in d.refit_warnings, s.replicates)
        @test :variation_ignored in design_report(spec, ds; std...).warnings
        # The raw channel is fitted and reported as it is.
        raw = fitdirect(spec, ds; horizon = 1)
        @test !(:variation_ignored in only(raw.model.equations).warnings)
        @test !(:variation_ignored in design_report(spec, ds; horizon = 1).warnings)
        mktempdir() do dir
            file = joinpath(dir, "m.toml")
            save_model(file, m)
            back = load_model(file)
            @test only(back.model.equations).warnings == eq.warnings
            @test isequal(predict(back, ds[1]).values, predict(m, ds[1]).values)
            save_model(joinpath(dir, "again.toml"), back)
            @test read(joinpath(dir, "again.toml")) == read(file)
        end
        # Removing the known offset before conversion keeps the response.
        near = [faint(T, 0.0, size; seed = 40 + k, id = "r$k", channel) for k in 1:4]
        fine = fitdirect(spec, near; std...)
        @test isempty(only(fine.model.equations).warnings)
        @test rmse(fine, near[1]) < 1.0e-5 * (channel === :y ? size : 1)
    end
end

@testset "Every equation tells, and an exact constant stays quiet" begin
    # The faint channel is the first output only. A dictionary may not read it.
    two(id, first) = Experiment(permutedims([first [sin(0.7k) for k in 1:60]]), [cos(k^2) for k in 1:60], 1.0; id)
    pair = NARX([[constant(), U(1)], [constant(), U(1), Y(1, 2)]])
    m = fitdirect(pair, two("a", [1.0e7 + 1.0e-6cos(k) for k in 1:60]); std...)
    @test all(eq -> :variation_ignored in eq.warnings, m.model.equations)
    for T in (Float64, Float32), level in (0.0, 0.3, 1.0e7)
        quiet = fitdirect(laws, plant(T, k -> level); std...)
        @test !(:variation_ignored in only(quiet.model.equations).warnings)
        @test !(:variation_ignored in design_report(laws, plant(T, k -> level); std...).warnings)
        @test_logs fit_scaling(plant(T, k -> level))
    end
    # An explicit transform names the channel in the log.
    for (T, level, size) in faint_cases, channel in (:y, :u)
        @test_logs (:warn, r"\"reference\"") fit_scaling(faint(T, level, size; channel))
    end
    # A selection that needs the ignored channel cannot fit. Its error says why.
    forced = FROLS(max_terms = 2, forced = [4])
    d = faint(Float64, 1.0e7, 1.0e-6; channel = :u)
    err = try
        fitdirect(both, d, forced; std...)
    catch e
        e
    end
    @test err isa EstimationError && err.reason === :forced_term && occursin("\"reference\"", err.message)
    r = compare_direct((only = (both, forced),), [d, faint(Float64, 1.0e7, 1.0e-6; seed = 42, id = "b", channel = :u)]; std...)
    @test all(f -> occursin("\"reference\"", f.message), r.history.only.folds)
end
