using NonlinearIdentification, Dates, Random, Test

# The error text a user sees, including the hints that Julia appends.
function complaint(f)
    try
        f()
    catch err
        return sprint(showerror, err)
    end
    return "no error"
end

@testset "Samples in rows" begin
    y = [sin(0.3k) for k in 1:300]
    u = [cos(0.7k^2) for k in 1:300]
    column(x) = reshape(x, :, 1)
    s = NARX([Y(1), U(1)])
    m = fit(s, Experiment(y, u, 0.1))
    # The shape of a table column or a MATLAB vector. It stays importable,
    # since one sample of 300 channels is a valid record. The import warns,
    # because several later calls accept the record or fail without a reason.
    tall(; id) = @test_logs (:warn, r"300 outputs and only 1 sample.*orientation=:samples") Experiment(
        column(y), column(u), 0.1; id
    )
    d = tall(; id = "mat")
    # A name for each sensor shows best that the matrix is transposed.
    for labels in ((; ynames = ["pressure"]), (; yunits = ["bar"]), (; unames = ["valve"]), (; uunits = ["V"]))
        text = complaint(() -> Experiment(column(y), column(u), 0.1; labels...))
        @test occursin(r"1 (output|input) (names|units) given for 300 channels", text) && occursin("orientation=:samples", text)
    end
    @test !occursin("orientation", complaint(() -> Experiment(y, u, 0.1; ynames = ["a", "b"])))
    @test length(d) == 1
    pair = [d, tall(; id = "mat2")]
    @test_logs (:warn, r"300 outputs and only 2 samples.*orientation=:samples") Experiment([y y .^ 2], [u u .^ 2], 0.1)
    lagged = NARX(ylags = 1:2, ulags = 1:3, basis = PolynomialBasis(2))
    for f in [
            () -> fit(lagged, d, FROLS(max_terms = 4)),
            () -> design_report(lagged, d),
            () -> tune([(lagged, LeastSquares())], pair),
            () -> fit(s, d),
            () -> designmatrix(s, d),
            () -> design_report(s, d),
            () -> hac_uncertainty(s, d; lags = 0),
            () -> fitdirect(s, d; horizon = 2),
            () -> tune([(s, LeastSquares())], pair),
            () -> compare_direct((; s), pair; horizon = 1),
            () -> scorecard(m, d),
            () -> Experiment(y, [u u], 0.1),
            () -> Experiment(column(y), [u u], 0.1),
            () -> Experiment([y y], u, 0.1),
            () -> Experiment(column(y), column(u), 0.1; timestamps = (0:299) ./ 10),
            () -> split_gaps([y y], u, 0.1),
        ]
        text = complaint(f)
        @test occursin("orientation=:samples", text)
    end
    # split_gaps reports a short segment instead of an error.
    audit = @test_logs (:warn, r"orientation=:samples") split_gaps(column(y), column(u), 0.1; min_samples = 5)
    @test isempty(audit.records) && only(audit.dropped).reason == :short_segment

    # The keyword named by the message solves the problem.
    fixed = Experiment(column(y), [u u .^ 2], 0.1; orientation = :samples)
    @test (size(fixed.y), size(fixed.u)) == ((1, 300), (2, 300))
    # A record that is only short, or counts that differ for another reason,
    # must not send the user after the orientation.
    for (f, reason) in [
            (() -> fit(NARX([Y(5), U(1)]), Experiment(y[1:3], u[1:3], 0.1)), "too short"),
            (() -> Experiment(y, u[1:(end - 1)], 0.1), "sample counts differ"),
            (() -> Experiment([y'; y'], u[1:(end - 1)], 0.1), "sample counts differ"),
            (() -> Experiment([y y], u[1:(end - 1)], 0.1; orientation = :samples), "sample counts differ"),
            (() -> Experiment(y, u, 0.1; timestamps = 0:5), "one timestamp per sample"),
        ]
        text = complaint(f)
        @test occursin(reason, text) && !occursin("orientation", text)
    end
    # Neither may an oversized dictionary, a record with several channels, or
    # the short fragments and scaled copies that the package makes itself.
    @test !occursin("orientation", complaint(() -> fit(NARX(ylags = 1:40, basis = PolynomialBasis(4)), Experiment(y, u, 0.1))))
    @test_logs begin
        two = Experiment([y'; y' .^ 2], [u'; u' .^ 2], 0.1)
        apply_scaling(fit_scaling(two), two)
        part = [1.0 2 NaN 4 5; 1 2 3 4 5; 3 2 1 2 3]
        @test length.(split_gaps(part, nothing, 0.1).records) == [2, 2]
        Experiment([1.0 2; 3 4], nothing, 0.1)
        Experiment(y[1:1], u[1:1], 0.1)
        # A forecast needs only the last samples, often fewer than there are outputs.
        Experiment(rand(3, 2), rand(1, 2), 0.1)
        split_gaps(rand(20, 2), nothing, 0.1)
        Experiment(rand(20, 19), nothing, 0.1)
        Experiment(rand(21, 21), nothing, 0.1)
    end
    # The warning starts at 21 outputs. A study with many short records says it three times.
    @test_logs (:warn, r"21 outputs and only 20 samples") Experiment(rand(21, 20), nothing, 0.1)
    @test_logs (:warn,) (:warn,) (:warn,) for _ in 1:100
        Experiment(rand(25, 3), nothing, 0.1)
    end
    # Whoever gave the keyword by mistake must not be told to give it.
    wide = [y'; y' .^ 2]
    for f in (
            () -> Experiment(wide, nothing, 0.1; orientation = :samples),
            () -> split_gaps(wide, nothing, 0.1; orientation = :samples),
        )
        @test_logs (:warn, r"300 outputs and only 2 samples.*one channel per row is the default") f()
    end
    # The keywords stay visible to the documentation and to completion.
    @test :timestamps in Base.kwarg_decl(only(methods(Experiment, Tuple{Any, Any, Any})))
    @test @test_logs isempty(split_gaps([NaN, NaN], [1.0, 2.0], 0.1).records)
end

@testset "Hints stay out of errors that are not ours" begin
    # `missing == f` is no Bool, and `Union{}` is a subtype of everything.
    d = Experiment(sin.(1:9), cos.(1:9), 1.0); m = fit(NARX([Y(1), U(1)]), d)
    for f in (() -> missing(1), () -> missing(m), () -> missing(U(1)), () -> missing(U(1), 2), () -> length(FROLS), () -> convert(LeastSquares, 1), () -> occursin(Union{}, 1))
        text = try
            f(); ""
        catch err
            sprint(showerror, err)
        end
        @test startswith(text, "MethodError") && !occursin("Hint-handler", text) && !occursin("estimator", text)
    end
end

@testset "One model for several trials in a broadcast" begin
    rng = Xoshiro(7301); trials = [Experiment(randn(rng, 30), randn(rng, 30), 0.1; id = "t$i") for i in 1:3]
    s = NARX([Y(1), U(1)]); m = fit(s, trials); direct = fitdirect(s, trials; horizon = 1)
    @test [p.values for p in predict.(m, trials)] == [predict(m, d).values for d in trials] || isequal([p.values for p in predict.(m, trials)], [predict(m, d).values for d in trials])
    @test length(predict.(direct, trials)) == 3 && length(fit.(s, trials, FROLS(max_terms = 1))) == 3
    @test length(apply_scaling.(fit_scaling(trials), trials)) == 3
end

@testset "Messages name the remedy" begin
    y, u = [0.0, 1.0, 2.5, 1.25, 0.7, 0.4], [1.0, 2.0, 0.0, 1.0, 0.5, 0.2]
    a, b = Experiment(y, u, 0.1; id = "a"), Experiment(y, u, 0.1; id = "b")
    s = NARX([Y(1), U(1)])
    m = fit(s, a)
    direct = fitdirect(s, a; horizon = 2)
    noisy = fit(NARX([Y(1), U(1), E(1)]), a, ELS(maxiter = 1))
    sat = NARX([Y(1), basis(:sat, tanh, U(1))])
    tables = Base.get_extension(NonlinearIdentification, :NonlinearIdentificationTablesExt)
    log = (t = [0.0, 0.1], y = [1.0, 2.0])
    mktempdir() do folder
        file = joinpath(folder, "sat.toml")
        save_model(file, fit(sat, a))
        cases = [
            "no start" => (() -> simulate(m, a.u), ["history=prefix(d, m.warmup)"]),
            "default IDs" => (() -> fit(s, [Experiment(y, u, 0.1), Experiment(y, u, 0.1)]), ["id="]),
            "current input" => (() -> fit(NARX([Y(1), U(0)]), a), ["contemporaneous=[1]"]),
            "second current input" => (
                () -> fit(
                    NARX([U(0, 1), U(0, 2)]; contemporaneous = [1]),
                    Experiment(y, [u'; y'], 0.1)
                ), ["contemporaneous=[1, 2]"],
            ),
            "one record in tune" => (() -> tune([(s, LeastSquares())], a), ["split=:chronological", "cutoffs"]),
            "bare specifications in tune" => (() -> tune([s], [a, b]), ["(spec, LeastSquares())"]),
            "custom function on load" => (() -> load_model(file), ["registry=Dict(:sat => f)"]),
            "file and model swapped" => (() -> save_model(m, file), ["save_model(path, model)"]),
            "selector without parentheses" => (() -> fit(s, a, FROLS), ["FROLS()", "FROLS(max_terms=5)"]),
            "option without a name" => (() -> FROLS(3), ["FROLS(max_terms=5)"]),
            "ridge without a name" => (() -> LeastSquares(0.1), ["LeastSquares(ridge=0.1)"]),
            "complex signal" => (() -> Experiment(Complex.(y), u, 0.1), ["ComplexF64", "real numbers"]),
            "clock in another unit" => (() -> Experiment(y, u, 0.5; timestamps = 500.0 .* (0:5)), ["500.0 s after", "0.5 s"]),
            "several lags in one term" => (() -> Y(1:2), ["Y.(1:2)", "ylags"]),
            "several lags of a channel" => (() -> U([1, 3], 2), ["U.([1, 3], 2)"]),
            "function of a term" => (() -> sin(U(1)), ["basis(:sin, sin, U(1))"]),
            "function of two terms" => (() -> hypot(U(1), Y(1)), ["basis(:hypot, hypot, U(1), Y(1))"]),
            "broadcast function" => (() -> tanh.(U(1)), ["basis(:tanh, tanh, U(1))"]),
            "limited signal" => (() -> max(U(1), 0), ["basis(:positive, x -> max(x, 0), U(1))"]),
            "function with a constant" => (() -> U(1)^0.5, ["basis(:name, x -> x ^ 0.5, U(1))"]),
            "ratio of signals" => (() -> U(1) / Y(2, 3), ["basis(:name, (x1, x2) -> x1 / x2, U(1), Y(2, 3))"]),
            "sum of terms" => (() -> U(1) + U(2), ["NARX([U(1), U(2)])"]),
            "sum with a number" => (() -> 1 + U(2), ["NARX([constant(), U(2)])"]),
            # Julia evaluates the difference first and never sees the function.
            "function of a difference" => (
                () -> tanh(U(1) - Y(1)),
                ["NARX([U(1), Y(1)])", "basis(:name, (x1, x2) -> f(x1 - x2), U(1), Y(1))"],
            ),
            "function of a negative signal" => (() -> exp(-U(1)), ["basis(:name, x -> f(-x), U(1))"]),
            "function of an offset" => (() -> log(U(1) + 1), ["basis(:name, x -> f(x + 1), U(1))"]),
            "anonymous function" => (() -> ((x::Float64) -> 3x)(U(1)), ["basis(:name, f, U(1)), where f is your function"]),
            "other limit" => (() -> min(U(1), 2), ["for example basis(:positive, x -> max(x, 0), U(1)) for max(U(1), 0)"]),
            "vector of signals" => (() -> Experiment([y, y], u, 0.1), ["stack(signals; dims=1)"]),
            "vector of samples" => (() -> split_gaps([[a] for a in y], u, 0.1), ["stack(samples)"]),
            "text column" => (() -> Experiment(string.(y), u, 0.1), ["parse.(Float64, x)"]),
            "text column with gaps" => (() -> split_gaps(y, string.(u), 0.1), ["parse.(Float64, x)"]),
            "dates as a clock" => (
                () -> Experiment(y, u, 1; timestamps = DateTime(2026) .+ Second.(0:5)),
                ["(t .- first(t)) ./ Dates.Second(1)"],
            ),
            "unsorted clock" => (() -> Experiment(y[1:4], u[1:4], 0.1; timestamps = [0, 0.2, 0.1, 0.3]), ["sortperm"]),
            "no sampling period" => (() -> Experiment(y, u), ["Experiment(y, u, Ts)", "seconds"]),
            "scaled term" => (() -> 2 * U(1), ["Leave out the number", "Model(spec, d, coefficients)"]),
            "divided term" => (() -> U(1) / 2, ["Leave out the number", "Model(spec, d, coefficients)"]),
            "reciprocal" => (() -> 1 / U(1), ["basis(:name, x -> 1 / x, U(1))"]),
            # Julia evaluates the product first and never sees the function.
            "function of a scaled signal" => (() -> tanh(2 * U(1)), ["basis(:name, x -> f(2 * x), U(1))"]),
            "function of a divided signal" => (() -> exp(U(1) / 2), ["basis(:name, x -> f(x / 2), U(1))"]),
            "negative base" => (() -> (-2.0)^U(1), ["basis(:name, x -> (-2.0) ^ x, U(1))"]),
            "fractional power" => (() -> U(1)^(1 // 2), ["basis(:name, x -> x ^ (1//2), U(1))"]),
            "negative offset" => (() -> U(1) - (-1), ["basis(:name, x -> f(x - (-1)), U(1))"]),
            "operator with three arguments" => (() -> *(U(1), -1, 1.0), ["Leave out the number"]),
            "terms without a vector" => (() -> NARX(Y(1), U(1)), ["NARX([Y(1), U(1)])"]),
            "signals instead of a trial" => (() -> fit(s, y, u), ["Experiment(y, u, Ts)"]),
            "arguments in the wrong order" => (() -> fit(a, s), ["fit(spec, records)"]),
            "simulated direct model" => (() -> simulate(direct, a.u; history = prefix(a, 1)), ["predict", "forecast"]),
            "scored model" => (() -> metrics(m, a), ["metrics(predict(m, d), d)"]),
            "diagnosed model" => (() -> diagnostics(m, a), ["diagnostics(predict(m, d), d)"]),
            "predicted ELS result" => (() -> predict(noisy, a), ["did not converge (maxiter)", "result.model"]),
            "simulated ELS result" => (() -> simulate(noisy, a.u; history = prefix(a, 1)), ["result.model"]),
            "forecast of an ELS result" => (() -> forecast(noisy, a; horizon = 1), ["result.model"]),
            "printed ELS result" => (() -> equation(noisy), ["result.model"]),
            "saved ELS result" => (() -> save_model(joinpath(folder, "els.toml"), noisy), ["result.model"]),
            "scored ELS result" => (() -> scorecard(noisy, a), ["result.model"]),
        ]
        isnothing(tables) && append!(
            cases, [
                "table" => (() -> from_table(log, 0.1; outputs = :y, time = :t), ["using Tables"]),
                "table with gaps" => (() -> split_gaps(log, 0.1; outputs = :y, time = :t), ["using Tables"]),
            ]
        )
        for (name, (f, remedies)) in cases
            @testset "$name" begin
                text = complaint(f)
                for r in remedies
                    @test occursin(r, text)
                end
            end
        end
    end

    # Hints must stay silent on calls that they do not understand, and must
    # not spread to unrelated errors.
    own = r"basis\(|NARX\(\[|Leave out|result\.model|using Tables|Experiment\(y, u|predict\(m"
    for f in [
            () -> sin("a"), () -> 2 * "a", () -> fit(), () -> fit(s), () -> predict(m), () -> metrics(),
            () -> split_gaps(a, 0.1), () -> Experiment(a, 0.1, 1, 2), () -> convert(Int, U(1)), () -> !U(1), () -> !=(U(1), Y(1), U(2)), () -> U(1) << 2,
            () -> predict((; model = 1), a), () -> split_gaps(y, u),
            () -> equation((; a = 1)), () -> "x" * U(1), () -> m(a), () -> length(U(1)), () -> Float64(U(1)),
            () -> invoke(sin, Tuple{String}, "a"),
        ]
        text = complaint(f)
        @test startswith(text, "MethodError") && !occursin(own, text) && !occursin("Hint-handler", text)
    end
    # Julia evaluates 2 * x * 3 in pairs, but a call can pass three arguments.
    @test occursin("x -> f(*(x, -1, 1.0))", NonlinearIdentification._term_hint(*, (U(1), -1, 1.0)))
    # The advice of the hints works when it is typed as printed.
    x = Experiment(y, u, 0.1)
    for t in (basis(:name, (x1, x2) -> tanh(x1 - x2), U(1), Y(1)), basis(:name, x -> exp(-x), U(1)))
        @test fit(NARX([t]), x) isa Model
    end
    volume = [1.0, 2, 4, 5, 8, 3]
    gas = Experiment([1.0; 6 ./ volume[1:5]], volume, 0.1)
    @test only(fit(NARX([basis(:name, x -> 1 / x, U(1))]), gas).equations).coefficients ≈ [6]
    @test size(Experiment(stack([y, y]; dims = 1), u, 0.1).y) == size(Experiment(stack([[a, a] for a in y]), u, 0.1).y) == (2, 6)
    # The clocks of real loggers: rounded, with jitter, in Float32 and with a wrong period. The advice works as printed.
    n = 300; long = randn(n); ramp = 0:(n - 1)
    advised(text) = parse(Float64, match(r"atol=([0-9.e-]+),", text)[1])
    for (times, Ts) in ((round.(ramp ./ 30; digits = 3), 1 / 30), (0.1ramp .+ 0.001randn(n), 0.1), (Float32.(0.001ramp), 0.001), (0.1ramp .+ 0.02rand(n), 0.1))
        text = complaint(() -> Experiment(long, long, Ts; timestamps = times))
        @test occursin("If the clock only jitters or is rounded", text) && advised(text) < 0.41Ts
        @test Experiment(long, long, Ts; timestamps = times, atol = advised(text)).Ts == Ts
        # With lost rows too, every piece is as long as it can be. The warning names the same remedy.
        kept = setdiff(1:n, 100:120, 200)
        cut = Test.@test_logs (:warn, r"was cut [0-9]+ times at steps of about one sampling period.*allow that with atol=") split_gaps(long[kept], long[kept], Ts; timestamps = times[kept])
        @test length(cut.records) > n / 10
        @test length.((@test_logs split_gaps(long[kept], long[kept], Ts; timestamps = times[kept], atol = advised(text))).records) == [99, 79, 100]
    end
    text = complaint(() -> Experiment(long, long, 0.0167; timestamps = ramp ./ 60))
    @test occursin("The steps are 0.0166667 s on average", text) && !occursin("atol", text)
    @test Experiment(long, long, 0.0166667; timestamps = ramp ./ 60, atol = 1.0e-4).Ts == 0.0166667
    # A program that adds up its clock. The stream names the keyword too.
    added = accumulate((t, _) -> t + 0.1, 1:30_000; init = 0.0); many = randn(30_000)
    text = complaint(() -> Experiment(many, many, 0.1; timestamps = added))
    @test occursin("t += dt", text) && length(Experiment(many, many, 0.1; timestamps = added, atol = parse(Float64, match(r"atol=([0-9.e-]+),", text)[1]))) == 30_000
    template = Experiment(many[1:50], many[1:50], 0.1)
    feed(q) = foreach(k -> push!(q, many[k:k], many[k:k]; timestamp = added[k]), 1:30_000)
    @test occursin("keyword atol of OnlineQR", complaint(() -> feed(OnlineQR(NARX([Y(1), U(1)]), template))))
    @test isnothing(feed(OnlineQR(NARX([Y(1), U(1)]), template; atol = 1.0e-6)))
    # A real gap, another unit and a few long steps are no jitter.
    for times in ([0:9; 20:29.0], 1000 .* (0:19.0), [0:9; 10.6:1:19.6])
        @test !occursin("atol", complaint(() -> Experiment(randn(20), randn(20), 1; timestamps = times)))
        times[2] == 1000 || @test_logs split_gaps(randn(20), randn(20), 1; timestamps = times)
    end
    @test occursin("see its breaks and dropped", complaint(() -> fit(s, split_gaps(long, long, 0.1; timestamps = 1.0ramp, min_samples = 2).records)))
    # Several records in a function of one, and run numbers from a spreadsheet.
    parts = split_gaps(long, long, 1.0; runs = repeat(1:3; inner = 100)); one = fit(NARX([Y(1), U(1)]), parts.records)
    @test occursin("predict.(..., records)", complaint(() -> predict(one, parts.records)))
    for f in (() -> predict(one, parts), () -> metrics(predict(one, parts.records[1]), parts), () -> innovation_check(one, parts))
        @test occursin("result.records[1]", complaint(f))
    end
    @test length(predict.((one,), parts.records)) == 3
    for runs in (fill(1.0, n), repeat([1.0, 2.0, 3.0]; inner = 100))
        @test occursin("runs=Int.(runs)", complaint(() -> split_gaps(long, long, 1.0; runs)))
    end
    @test length(split_gaps(long, long, 1.0; runs = Int.(repeat([1.0, 2.0, 3.0]; inner = 100))).records) == 3
    # Keywords of another function, and a result of tune without a model.
    s, records = NARX([Y(1), U(1)]), [Experiment(randn(20), randn(20), 1.0; id = "r$i") for i in 1:3]
    @test occursin("fit has no keyword `ridge`. It takes weighting", complaint(() -> fit(s, x; ridge = 0.1)))
    @test occursin("LeastSquares(ridge=0.1)", complaint(() -> fit(s, x, FROLS(); ridge = 0.1)))
    @test occursin("use compare_direct", complaint(() -> tune([(s, LeastSquares())], records; preprocess = :standardize)))
    @test occursin("no keyword `ridge`", complaint(() -> compare_direct((; s), records; horizon = 1, ridge = 0.1)))
    choice = tune([(s, LeastSquares())], records; objective = :prediction)
    for f in (() -> predict(choice, x), () -> save_model("unused.toml", choice), () -> equation(choice))
        @test occursin("Call tune with refit=true and pass result.model", complaint(f))
    end
    @test !occursin("refit=true", complaint(() -> predict((; a = 1), x)))
    @test occursin("number of seconds, for example 0.5, not as Millisecond", complaint(() -> Experiment(y, u, Millisecond(500))))
    # The advice for clocks holds for a date with a time, a time of day and a date.
    for (clock, Ts) in ((DateTime(2026) .+ Millisecond.(0:100:500), 0.1), (Time(12) .+ Millisecond.(0:100:500), 0.1), (Date(2026) .+ Day.(0:5), 86400))
        @test occursin("(t .- first(t)) ./ Dates.Second(1)", complaint(() -> Experiment(y, u, Ts; timestamps = clock)))
        @test Experiment(y, u, Ts; timestamps = (clock .- first(clock)) ./ Dates.Second(1)).timestamps ≈ Ts .* (0:5)
    end
end

@testset "Short pieces, periods, imports and orientation" begin
    y, u = sin.(1:40), cos.(1:40)
    y[[12, 16]] .= NaN
    cut = split_gaps(y, u, 0.1; id = "log")
    spec = NARX(ylags = 1:4, ulags = 1:4); long = Experiment(cos.(0.7 .* (1:40)), sin.(1:40), 0.1; id = "long")
    m = fit(NARX([Y(1), U(4)]), long)
    @test length(cut.records[2]) == 3
    # The advice works as it stands.
    for (call, needed) in (
            (d -> fit(spec, d), 5), (d -> tune([(spec, LeastSquares())], d; objective = :prediction), 5), (d -> [predict(m, x) for x in d], 5),
            (d -> [predict(m, x; horizon = 2) for x in d], 6),
        )
        text = complaint(() -> call(cut.records))
        @test occursin("\"log[13-15]\" has 3 of the $needed samples", text) && occursin("split_gaps(...; min_samples=$needed)", text)
        @test Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            complaint(() -> call(split_gaps(y, u, 0.1; id = "log", min_samples = needed).records)) == "no error"
        end
    end
    @test occursin("at least 4, the largest lag", complaint(() -> tune([(spec, LeastSquares())], long; warmup = 3, split = :chronological, cutoffs = 20)))
    @test occursin("positive sample count", complaint(() -> predict(m, long; horizon = 0)))
    @test occursin("split_gaps(...).records", complaint(() -> fit(spec, cut)))
    single = Experiment(y[1:10], u[1:10], 0.1f0; id = "single")
    @test occursin("0.1 and 0.10000000149011612 s", complaint(() -> predict(m, single)))
    named = Experiment(cos.(1:40), [sin.(1:40) cos.(1:40)]', 0.1; id = "two", unames = ["valve", "pump"])
    two = fit(NARX([Y(1), U(1, 1), U(1, 2)]), named)
    @test occursin("unames=d.unames and uunits=d.uunits", complaint(() -> predict(two, named; plan = InputPlan(named.u, 0.1; id = "two", issued_at = -Inf))))
    text = complaint(() -> simulate(two, permutedims(named.u); history = prefix(named, 1)))
    @test occursin("one row per input", text) && occursin("permutedims", text)
    @test !occursin("permutedims", complaint(() -> simulate(two, named.u[1:1, :]; history = prefix(named, 1))))
end

@testset "Numbers among terms, several trials at once and the shape of a plan" begin
    d = Experiment(sin.(1:40), cos.(1:40), 1.0)
    for terms in ([1, Y(1), U(1)], [Y(1), 1.0, U(1)], Any[Y(1), 2], [[1, Y(1)], [Y(1, 2)]])
        @test occursin("write constant()", complaint(() -> NARX(terms)))
    end
    spec = NARX([Y(1), U(1)])
    for call in (s -> push!(s, d, d), s -> push!(s, [d, d]), s -> push!(s, d.y[1, :], d.u[1, :]))
        state = OnlineQR(spec, d)
        text = complaint(() -> call(state))
        @test occursin("one sample or one record", text) && occursin("loop", text) && state.seen == 0
    end
    @test occursin("such as 1:500", complaint(() -> Experiment(d, 1:2:9)))
    @test occursin("such as 1:500", complaint(() -> Experiment(d, [1, 2, 3])))
    @test occursin("the input is missing", complaint(() -> push!(OnlineQR(spec, d), 1.0)))
    m = fit(spec, d)
    plan = InputPlan(reshape(cos.(1:40), :, 1), 1.0; id = d.id, issued_at = 0.0, source = :scheduled)
    text = complaint(() -> predict(m, d; plan))
    @test occursin("40 inputs instead of 1", text) && occursin("one input per row", text)
end

@testset "Clocks in another unit, long runs in pieces and differing units" begin
    y, u = randn(Xoshiro(1), 40), randn(Xoshiro(2), 40)
    for (scale, unit) in ((1000, "milliseconds"), (1.0e9, "nanoseconds"), (1 / 60, "minutes"), (1 / 3600, "hours"))
        parts = @test_logs (:warn, Regex("almost every row.*seem to be in $unit")) split_gaps(y, u, 60.0; timestamps = 60.0scale .* (0:39))
        @test length(parts.records) == 40
    end
    @test_logs (:warn, r"advances by about 7.0 .* not by 2.0 s\. Give times in seconds") split_gaps(y, u, 2.0; timestamps = 7.0 .* (0:39))
    # Every third row missing is no wrong clock.
    kept = setdiff(1:40, 3:3:40)
    @test_logs split_gaps(y[kept], u[kept], 1.0; timestamps = (0.0:39.0)[kept])
    s = NARX([Y(1), U(1)])
    y[[13, 27]] .= NaN
    parts = split_gaps(y, u, 1.0; id = "log")
    @test_logs (:warn, r"label them by time, for example by day") tune([(s, LeastSquares())], parts.records)
    @test occursin("Label the pieces of one long run by time", complaint(() -> tune([(s, LeastSquares())], parts.records; groups = [1, 1, 1])))
    @test occursin("one label for each piece", complaint(() -> tune([(s, LeastSquares())], parts.records; split = :chronological, cutoffs = 5)))
    a, b = Experiment(1.0:5, 1.0; id = "a", yunits = "K"), Experiment(1.0:5, 1.0; id = "b", yunits = "C")
    @test occursin("channel units differ: K and C", complaint(() -> fit(NARX([Y(1)]), [a, b])))
    @test occursin("tryparse", complaint(() -> Experiment(["1.0", "n/a"], 1.0)))
end
