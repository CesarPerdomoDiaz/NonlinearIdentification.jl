using Test, LinearAlgebra, Random, NonlinearIdentification
const RP = NonlinearIdentification

# A rank must not look clearer because the records were standardized or widened. The numbers in
# which a signal was recorded decide, and the level that a scaling has removed.
decision_of(q) = (q.rank, q.rank_range, Set(q.warnings))
equation1(m) = only((m isa DirectModel ? m.model : m).equations)

# One quantity seen by two sensors in two units, in two records, and a response that follows it.
function twins(T, level, spread; factor = 0.01, seed = 1, types = (T, T), lengths = (300, 500))
    rng = Xoshiro(seed)
    n = sum(lengths)
    a = randn(rng, n)
    u = level .+ spread .* a
    y = [0;a[1:(n - 1)]] .+ 0.1randn(rng, n)
    C = permutedims([u factor .* u])
    parts = (1:lengths[1], (lengths[1] + 1):n)
    return [Experiment(E.(y[r]), E.(C[:, r]), 1.0; id = "r$i") for (i, (E, r)) in enumerate(zip(types, parts))]
end
sensors = NARX([U(1, 1), U(1, 2)])

function on_every_route(f, ds)
    for weighting in (:rows, :records), blockrows in (0, 1, 50)
        for method in (:auto, :qr, :svd)
            f("$method", equation1(fit(sensors, ds, LeastSquares(; method); weighting, blockrows)))
        end
        f("report", design_report(sensors, ds; weighting, blockrows))
        f("FROLS", equation1(fit(sensors, ds, FROLS(max_terms = 2, min_err = 0); weighting, blockrows)))
    end
    state = OnlineQR(sensors, first(ds))
    foreach(d -> push!(state, d), ds)
    f("online", equation1(fit(state)))
    f("online FROLS", equation1(fit(state, FROLS(max_terms = 2, min_err = 0))))
    for weighting in (:rows, :records), blockrows in (0, 50)
        try
            r = fitiv(sensors, ds; instruments = [U(1, 1), U(1, 2)], weighting, blockrows)
            f("fitiv", (rank = 2, r.rank_range, r.warnings))
        catch err
            err isa EstimationError && occursin("the rank of the regressors is 1", err.message) || rethrow()
            f("fitiv", (rank = 1, rank_range = occursin("rounding", err.message) ? (1:2) : (1:1), warnings = Symbol[]))
        end
    end
    return
end

@testset "Two units of one signal count once, however the records are stored" begin
    for factor in (0.01, 3.7), seed in 1:3
        raw = twins(Float32, 0, 1; factor, seed)
        z = apply_scaling.(Ref(fit_scaling(raw)), raw)
        mixed = twins(Float32, 0, 1; factor, seed, types = (Float32, Float64))
        # A Float32 channel beside a Float64 one makes the record Float64. The pair is still Float32.
        beside = [Experiment(d.y, [Float64.(d.u);randn(Xoshiro(i), 1, length(d))], 1.0; d.id) for (i, d) in enumerate(raw)]
        @test eltype(first(z).y) == Float64
        for ds in (raw, z, mixed)
            on_every_route(ds) do name, q
                @test q.rank == 1 && q.rank_range == 1:1
                @test name == "fitiv" || startswith(name, "FROLS") || endswith(name, "FROLS") || :rank_deficient in q.warnings
                hasproperty(q, :coefficients) && @test maximum(abs, q.coefficients) < 200
            end
        end
        for q in (
                equation1(fitdirect(sensors, raw; horizon = 1, preprocess = :standardize)),
                design_report(sensors, raw; preprocess = :standardize),
            )
            @test decision_of(q) == (1, 1:1, Set([:rank_deficient]))
        end
        # Standard errors of such a pair are refused, unless the user takes the stored values as exact.
        for ds in (raw, z, mixed), error_ in (ols_uncertainty, (s, d; rtol = nothing) -> hac_uncertainty(s, d; lags = 2, rtol))
            @test_throws "rank-deficient" error_(sensors, ds)
            ds === raw || @test all(>(100), error_(sensors, ds; rtol = 1.0e-14).stderr)
        end
        # Numbers that the user has widened count as Float64.
        @test equation1(fit(sensors, beside)).rank == 2
    end
    # Outputs in Float32 beside inputs in Float64, and the other way round.
    rng = Xoshiro(5)
    a = randn(rng, 300)
    y, u = Float32.(permutedims([a 0.01a])), randn(rng, 1, 300)
    d = Experiment(y, u, 1.0)
    @test d isa Experiment{Float64} && (d.origin.y, d.origin.u) == (fill(Float64(eps(Float32)), 2), [eps()])
    @test all(e -> e.rank == 1 && e.rank_range == 1:1, fit(NARX([Y(1, 1), Y(1, 2)]), d).equations)
    # Terms of the finer signals alone are not affected.
    near = Experiment(y, [u;u .* (1 .+ 1.0e-9 .* randn(rng, 1, 300))], 1.0)
    @test all(e -> e.rank == 2 && isempty(setdiff(e.warnings, [:ill_conditioned])), fit(sensors, near).equations)
    # A Float32 output beside them has no part in their difference.
    with = NARX([Y(1, 1), U(1, 1), U(1, 2)])
    @test all(e -> e.rank == 3 && e.rank_range == 3:3, fit(with, near).equations)
    @test all(e -> e.rank == 3 && e.rank_range == 3:3, fit(NARX([Y(1, 1), Y(1, 2), U(1, 1), U(1, 2)]), near).equations)
end

@testset "Sensors on a level are in doubt once the level is gone" begin
    for (T, level, spread) in ((Float32, 101325, 100), (Float64, 101325, 100), (Float32, 293.15, 3), (Float64, 293.15, 0.01)), seed in 1:2
        raw = twins(T, level, spread; seed)
        z = apply_scaling.(Ref(fit_scaling(raw)), raw)
        on_every_route(z) do name, q
            # The range of `fitiv` is that of the projected regressors, with a wider bound.
            @test q.rank in q.rank_range && (name == "fitiv" ? issubset(1:2, q.rank_range) : q.rank_range == 1:2)
            @test :rank_ambiguous in q.warnings
        end
        for q in (
                equation1(fitdirect(sensors, raw; horizon = 1, preprocess = :standardize)),
                design_report(sensors, raw; preprocess = :standardize),
                equation1(fit(NARX([U(1, 1) * U(1, 1), U(1, 1) * U(1, 2)]), z)),
                equation1(fit(NARX([basis(:sin, sin, U(1, 1)), basis(:sin, sin, U(1, 2))]), z)),
                equation1(fit(NARX([basis(:gap, -, U(1, 1), U(1, 2)), basis(:sum, +, U(1, 1), U(1, 2))]), z)),
            )
            @test q.rank_range == 1:2 && :rank_ambiguous in q.warnings
        end
        # A second signal of the size of the first is in no doubt.
        far = [Experiment(d.y, [d.u[1:1, :]; T.(20 .+ randn(Xoshiro(i + 9seed), 1, length(d)))], 1.0; d.id) for (i, d) in enumerate(raw)]
        @test isempty(equation1(fitdirect(sensors, far; horizon = 1, preprocess = :standardize)).warnings)
    end
    # The doubt about a level does not end a selection. Its reason is that of the gains.
    raw = twins(Float64, 101325, 100)
    pair = [Experiment(d.y, [d.u[1:1, :];d.u[1:1, :];randn(Xoshiro(i), 1, length(d))], 1.0; d.id) for (i, d) in enumerate(raw)]
    q = equation1(fitdirect(NARX([U(1, j) for j in 1:3]), pair, FROLS(max_terms = 3, min_err = 1.0e-3); horizon = 1, preprocess = :standardize))
    @test q.selected in ([1], [2]) && q.stop === :threshold
    q = equation1(fitdirect(NARX([U(1, j) for j in 1:3]), pair, FROLS(max_terms = 3, min_err = 0); horizon = 1, preprocess = :standardize))
    @test length(q.selected) == 2 && 3 in q.selected && q.stop === :exhausted && q.warnings == [:rank_ambiguous]
end

# A record whose channels came in types of their own, as from a table.
function mixed_channels(y, u, types; id = "trial")
    d = Experiment(y, reduce(vcat, [Float64.(E.(u[i:i, :])) for (i, E) in enumerate(types)]), 1.0; id)
    return Experiment(
        d.y, d.u, d.Ts, d.id, d.ynames, d.unames, d.yunits, d.uunits, d.availability, d.timestamps, d.atol,
        RP._Origin(RP._spacings(d.y), [RP._spacing(E) for E in types], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[])
    )
end

@testset "The columns of a table keep their number types in one matrix" begin
    # The table extension calls this function and passes the matrix on. Its own tests need Tables.
    a, b, n, m = Float32[0.5, 1.0e-39, 0.25], Union{Missing, Float32}[1, missing, 2], [16777217, 2, 3], Union{Nothing, Float16}[1, 2, nothing]
    columns = Any[a, b, n, m, Int16[-1, 2, 3], UInt16[1, 2, 3], [1 // 3, 1 // 1, 2 // 1], Any[1.0f0, "x", 2]]
    x = RP._join_channels(columns)
    @test size(x) == (8, 3) && all(x[i, j] === columns[i][j] for i in 1:8, j in 1:3)
    @test eltype(RP._join_channels(Any[a, b])) === Union{Missing, Float32} && RP._join_channels(Any[a, a]) isa Matrix{Float32}
    # In pairs, where Julia would convert one to the type of the other.
    @test all(x[k, j] === c[j] for p in columns, q in columns for x in (RP._join_channels(Any[p, q]),) for (k, c) in enumerate((p, q)) for j in 1:3)
    @test_throws DimensionMismatch RP._join_channels(Any[a, n[1:2]])
    @test_throws "one number in each row" RP._join_channels(Any[a, [1 2;3 4;5 6]])
    d = Experiment(RP._join_channels(Any[a]), RP._join_channels(Any[n, a, [-1, 2, 3]]), 1.0)
    @test d isa Experiment{Float64} && d.u == [16777217 2 3;Float64.(a)';-1 2 3]
    @test (d.origin.y, d.origin.u) == ([eps(Float32)], [eps(), eps(Float32), eps()])
    @test d.origin.ufloor == [0, floatmin(Float32), 0] && d.origin.usmall[2] == a[2]
    @test Experiment(RP._join_channels(Any[a]), RP._join_channels(Any[a, a]), 1.0) isa Experiment{Float32}
    @test size(Experiment(Any[1.0 2 3], 1.0).u) == size(Experiment(Any[1.0 2 3], Matrix{Any}(undef, 0, 3), 1.0).u) == (0, 3)
end

# Every way to fit, with the gains and the values that the equation gives on the records.
function all_fits(f, spec, ds; solvers = (LeastSquares(), LeastSquares(method = :qr), LeastSquares(method = :svd)))
    for weighting in (:rows, :records), blockrows in (0, 1, 60), solver in solvers
        f(equation1(fit(spec, ds, solver; weighting, blockrows)))
    end
    state = OnlineQR(spec, first(ds))
    foreach(d -> push!(state, d), ds)
    return foreach(solver -> f(equation1(fit(state, solver))), solvers)
end

@testset "A coarse signal limits only the directions that it has a part in" begin
    # The response to the rate of change of a slow temperature in Float64, 0.3 mK a sample, beside an output in Float32.
    rng = Xoshiro(8)
    record(id, n) = begin
        x = zeros(n)
        for k in 2:n
            x[k] = 0.95x[k - 1] + randn(rng)
        end
        u, y = 293.15 .+ 1.0e-4 .* x, zeros(n)
        for k in 4:n
            y[k] = 0.5y[k - 1] + x[k - 1] - 0.5x[k - 2] - 0.5x[k - 3] + 0.05randn(rng)
        end
        id, y, u
    end
    data = [record("a", 400), record("b", 600)]
    spec = NARX([constant();Y(1);[U(l) for l in 1:3]])
    exact = [Experiment(y, u, 1.0; id) for (id, y, u) in data]
    coarse = [Experiment(Float32.(y), u, 1.0; id) for (id, y, u) in data]
    truth = equation1(fit(spec, exact)).coefficients
    all_fits(spec, coarse) do e
        @test e.rank == 5 && e.rank_range == 5:5 && isempty(e.warnings)
        @test e.coefficients[2:5] ≈ truth[2:5] rtol = 0.02
    end
    ridge = equation1(fit(spec, exact, LeastSquares(ridge = 1.0e-14))).coefficients
    all_fits(spec, coarse; solvers = (LeastSquares(ridge = 1.0e-14),)) do e
        @test e.rank == 5
        @test e.coefficients[2:5] ≈ ridge[2:5] rtol = 0.05
    end
    for weighting in (:rows, :records), blockrows in (0, 1, 60)
        r = design_report(spec, coarse; weighting, blockrows)
        @test r.rank == 5 && r.rank_range == 5:5 && isempty(r.warnings)
        @test length(equation1(fit(spec, coarse, FROLS(max_terms = 5, min_err = 0); weighting, blockrows)).selected) == 5
    end
    @test ols_uncertainty(spec, coarse).stderr[2:5] ≈ ols_uncertainty(spec, exact).stderr[2:5] rtol = 0.02
    # With the input in Float32 as well the differences are gone, on every route.
    single = [Experiment(Float32.(y), Float32.(u), 1.0; id) for (id, y, u) in data]
    all_fits(e -> (@test e.rank < 5 && :rank_deficient in e.warnings), spec, single)
end

@testset "A lost pair of coarse signals beside a fine one" begin
    # a and b are one signal in two units in Float32. c and d differ by 1e-9 in Float64, and the response follows that.
    for seed in 1:4, units in ([1, 1, 1, 1], [1, 1.0e6, 1.0e-5, 1.0e3]), order in ([1, 2, 3, 4], [4, 2, 1, 3])
        rng = Xoshiro(seed)
        n = 700
        a, c, h = randn(rng, n), randn(rng, n), randn(rng, n)
        X = [a 3.7a c c .+ 1.0e-9 .* h] .* units'
        types = [Float32, Float32, Float64, Float64]
        y = [0.0;(a .+ h .+ 0.5c)[1:(n - 1)]] .+ 0.01randn(rng, n)
        cut(r, id) = mixed_channels(y[r], permutedims(X)[order, r], types[order]; id)
        ds = [cut(1:250, "a"), cut(251:n, "b")]
        spec = NARX([U(1, j) for j in 1:4])
        where_ = invperm(order)
        function check(e; tol = 1.0e-3)
            @test e.rank == 3 && e.rank_range == 3:3 && :rank_deficient in e.warnings
            b = e.coefficients[where_] .* units
            # The pair shares its gain, and the difference of the other two keeps its own.
            @test b[1] + 3.7b[2] ≈ 1 rtol = 0.01
            @test b[4] ≈ 1.0e9 rtol = 0.01
            @test b[3] + b[4] ≈ 0.5 atol = 0.02
            @test abs(b[1]) < 2 && abs(b[2]) < 2
        end
        all_fits(check, spec, ds)
        for blockrows in (0, 1, 60)
            r = design_report(spec, ds; blockrows, probe = ds, probe_leverage = true)
            @test r.rank == 3 && r.rank_range == 3:3 && r.warnings == [:rank_deficient]
            @test count(>(r.cutoff), r.singular_values) == 2
            @test all(p -> p.relative_residual < 1.0e-6, r.probes)
        end
        rows = design_report(spec, ds; leverage = true).rows
        # The projection on a, c and the difference.
        Q = Matrix(qr([a[1:(n - 1)] c[1:(n - 1)] h[1:(n - 1)]][[1:249;251:(n - 1)], :]).Q)
        @test getproperty.(rows, :leverage) ≈ vec(sum(abs2, Q; dims = 2)) rtol = 1.0e-3
        q = equation1(fit(spec, ds, FROLS(max_terms = 4, min_err = 0)))
        @test length(q.selected) == 3 && issubset(where_[3:4], q.selected) && q.rank_range == 3:3
        # Standard errors need the full rank.
        @test_throws "rank-deficient" ols_uncertainty(spec, ds)
        # A ridge decides between the two readings, and the difference of the others is strong beside it.
        e = equation1(fit(spec, ds, LeastSquares(ridge = 1.0e-20)))
        @test e.rank == 3 && maximum(abs, e.coefficients[where_[1:2]] .* units[1:2]) < 2
    end
    # A coarse copy of a fine signal is no second one.
    rng = Xoshiro(3)
    c = randn(rng, 1, 500)
    d = mixed_channels([0;c[1:499]], [c;c], [Float32, Float64])
    for q in (equation1(fit(sensors, d)), design_report(sensors, d), equation1(fit(sensors, d; blockrows = 7)))
        @test q.rank == 1 && q.rank_range == 1:1
    end
end

@testset "The warning for a weak design knows which signals make it weak" begin
    rng = Xoshiro(2)
    n = 400
    a = randn(rng, n)
    y = [0.0;a[1:(n - 1)]] .+ 0.1randn(rng, n)
    spec = NARX([Y(1), U(1, 1), U(1, 2)])
    for (gap, weak) in ((1.0e-9, true), (1.0e-6, false))
        u = permutedims([a a .+ gap .* randn(rng, n)])
        fine, coarse = Experiment(y, u, 1.0), Experiment(Float32.(y), u, 1.0)
        for d in (fine, coarse)
            for q in (
                    equation1(fit(spec, d)), equation1(fit(spec, d; blockrows = 20)), equation1(fit(push!(OnlineQR(spec, d), d))), design_report(spec, d),
                    equation1(fit(spec, d, FROLS(max_terms = 3, min_err = 0))),
                )
                @test q.rank == 3 && q.rank_range == 3:3 && q.warnings == (weak ? [:ill_conditioned] : Symbol[])
            end
        end
        # The same gap in Float32 is a lost rank or a weak design.
        @test !isempty(equation1(fit(spec, Experiment(Float32.(y), Float32.(u), 1.0))).warnings)
    end
    # Lags of three ordinary signals with a ridge give no warning, whatever the output came in.
    for seed in 1:20
        rng = Xoshiro(seed)
        u = reduce(vcat, [permutedims(l .+ s .* accumulate((a, b) -> 0.9a + b, randn(rng, 300))) for (l, s) in ((293.15, 2), (1013.25, 5), (0.3, 0.05))])
        y = [0.0;0.1 .* (u[1, 1:299] .- 293) .+ (u[3, 1:299] .- 0.3)] .+ 0.01randn(rng, 300)
        lags = NARX([[constant(), Y(1)];[U(l, j) for l in 1:3 for j in 1:3]])
        flags(P, s) = equation1(fit(lags, Experiment(P.(y), u, 1.0), s)).warnings
        for s in (LeastSquares(), LeastSquares(ridge = 1.0e-3), LeastSquares(ridge = 1.0e-3, method = :svd))
            @test flags(Float32, s) == flags(Float64, s) == Symbol[]
        end
    end
end

@testset "Probes of a report with fewer rows than terms and unlike signals" begin
    for seed in 1:6, (n, p) in ((4, 8), (12, 5))
        rng = Xoshiro(seed)
        X = randn(rng, n, p)
        types = [j <= 2 ? Float32 : Float64 for j in 1:p]
        n > p && (X[:, 2] = 3.7X[:, 1])
        spec = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
        d = mixed_channels(ones(n), permutedims(X), types)
        rows, outside = d.u, randn(rng, p, 3)
        # Combinations of the rows have no residual, others that of the projection.
        inside = rows * randn(rng, n, 3)
        r = design_report(spec, d; probe = Experiment(ones(6), [inside outside], 1.0; id = "p"))
        @test r.rank == (n > p ? p - 1 : n)
        unit = [norm(v) for v in eachrow(rows)]
        Q = Matrix(svd(rows ./ unit).U)[:, 1:r.rank]
        left(x) = (z = x ./ unit; norm(z - Q * (Q'z)) / norm(z))
        residuals = [v.relative_residual for v in r.probes]
        @test all(<(1.0e-5), residuals[1:3])
        @test residuals[4:6] ≈ [left(outside[:, k]) for k in 1:3] rtol = 1.0e-4
    end
end

@testset "A refusal of fitiv names the coarsest signal" begin
    rng = Xoshiro(3)
    x = accumulate((a, b) -> 0.95a + b, randn(rng, 1200))
    u, y = 293.15 .+ 3.0e-4 .* x, [0;0;x[2:1199] .- x[1:1198]] .+ 0.1randn(rng, 1200)
    call(P) = fitiv(NARX([constant(), Y(1), U(1), U(2)]), Experiment(P.(y), u, 1.0); instruments = [constant();[U(l) for l in 1:4]])
    @test isempty(call(Float64).warnings)
    @test_throws "at the precision of the coarsest signal" call(Float32)
end

# Every route on one record, with the terms of `spec`. `f` gets a name and something with a rank range and warnings.
function every_route(f, spec, data)
    for weighting in (:rows, :records), blockrows in (0, 37)
        for solver in (LeastSquares(), LeastSquares(method = :svd), LeastSquares(ridge = 1.0e-9))
            f("fit", equation1(fit(spec, data, solver; weighting, blockrows)))
        end
        f("report", design_report(spec, data; weighting, blockrows))
    end
    f("online", equation1(fit(push!(OnlineQR(spec, data), data))))
    return f("FROLS", equation1(fit(spec, data, FROLS(max_terms = 8, min_err = 0))))
end

# Two sensors of one pressure, in Pa and hPa, in Float32. The exact signals p and p/100 round to the records, and with
# them the design has one rank less. The columns are short: the scaling comes from step tests and the record is
# quiet, or one signal rests while the other moves.
@testset "Short columns do not hide the rounding of a level" begin
    n = 400
    quiet = 2 .* sin.(0.37 .* (1:n) .^ 1.1)
    steps = 101325 .+ 2.0e4 .* repeat([1, -1], inner = 20, outer = 10)
    valve = repeat([1.0, -1.0], inner = 5, outer = 40)
    record(p, v) = Experiment(Float32.(circshift(quiet, 1)), Float32.([p';p' ./ 100;v']), 1.0)
    s = fit_scaling(record(steps, valve))
    for spec in (NARX([U(1, 1), U(1, 2), U(1, 3)]), NARX([U(1, 1) * U(1, 3), U(1, 2) * U(1, 3), U(1, 3)^2]))
        every_route(spec, apply_scaling(s, record(101325 .+ quiet, 1.0e-4 .* (1 .+ 0.1valve)))) do name, q
            @test q.rank == 3 && q.rank_range == 2:3 && :rank_ambiguous in q.warnings
        end
    end
    # First the pressure moves, then the valve. Products of the two are short beside them.
    p = 101325 .+ [2.0e4 .* repeat([1, -1], inner = 10, outer = 10);quiet[201:400]]
    d = record(p, [zeros(200);valve[1:200]])
    spec = NARX([constant(), U(1, 1), U(1, 3), U(1, 1) * U(1, 3), U(1, 2) * U(1, 3)])
    z = apply_scaling(fit_scaling(d), d)
    for q in (
            design_report(spec, d; preprocess = :standardize), equation1(fitdirect(spec, d; horizon = 1, preprocess = :standardize)),
            design_report(spec, z), design_report(spec, z; blockrows = 29, weighting = :records), equation1(fit(spec, z)),
        )
        @test q.rank == 5 && q.rank_range == 4:5 && :rank_ambiguous in q.warnings
    end
    # Nothing to warn about without the second sensor.
    every_route((name, q) -> (@test isempty(q.warnings)), NARX([constant(), U(1, 1), U(1, 3)]), z)
    # And through selections by validation and ELS.
    quiet_record(i) = (v = circshift(quiet, 7i); d = record(101325 .+ v, 1.0e-4 .* (1 .+ 0.1circshift(valve, 3i))); Experiment(d.y, d.u, 1.0; id = "r$i"))
    trials = [apply_scaling(s, quiet_record(i)) for i in 1:4]
    pair = NARX([U(1, 1), U(1, 2), U(1, 3)])
    @test :rank_ambiguous in compare_direct((; pair), trials; horizon = 1).refit_warnings
    r = fit(NARX([U(1, 1), U(1, 2), U(1, 3), E(1)]), trials, ELS())
    @test :rank_ambiguous in equation1(r.model).warnings && first(equation1(r.model).rank_range) == 3
end

# A shaft angle that counts up, from two encoders in rad and in degrees. After many turns the sine has lost digits.
@testset "Functions and powers of raw signals carry their rounding" begin
    rng = Xoshiro(3)
    for (T, turns) in ((Float32, 50), (Float32, 5000), (Float64, 5000))
        angle = 2pi * turns .+ cumsum(0.4 .+ 0.1randn(rng, 600))
        exact = BigFloat.(angle)
        d = Experiment(T.([0;sin.(angle[1:599])] .+ 0.1randn(rng, 600)), T.([exact';(exact .* 180 ./ big(pi))']), 0.001)
        spec = NARX([basis(:sin, sin, U(1, 1)), basis(:sind, sind, U(1, 2)), basis(:cos, cos, U(1, 1))])
        every_route(spec, d) do name, q
            @test issubset(2:3, q.rank_range) && :rank_ambiguous in q.warnings
        end
    end
    # A term that subtracts the level itself, from two copies of a barometer.
    for T in (Float32, Float64)
        p = 101325 .+ 100randn(rng, 500)
        d = Experiment(T.([0;(p[1:499] .- 101325) ./ 100] .+ 0.1randn(rng, 500)), T.([p';p' ./ 100]), 1.0)
        every_route(NARX([basis(:a, x -> x - 101325, U(1, 1)), basis(:b, x -> x - 1013.25, U(1, 2))]), d) do name, q
            @test q.rank_range == 1:2 && :rank_ambiguous in q.warnings
        end
    end
    # Powers: a value moves by a rounding for each factor, and forming the product adds some.
    for T in (Float32, Float64), m in 1:5, seed in 1:4
        a, h = 1 .+ 0.3randn(rng, 300), randn(rng, 300)
        gap(k) = k * Float64(eps(T)) / m
        found = map((0, 2, 4, 40)) do k
            d = Experiment(T.(randn(rng, 300)), T.(permutedims([a a .* (1 .+ gap(k) .* h)])), 1.0)
            spec = NARX([U(0, 1)^m, U(0, 2)^m]; contemporaneous = 1:2)
            ranges = [
                equation1(fit(spec, d)).rank_range, design_report(spec, d).rank_range, equation1(fit(spec, d; blockrows = 20)).rank_range,
                equation1(fit(push!(OnlineQR(spec, d), d))).rank_range,
            ]
            @test all(r -> issubset(ranges[1], r) || issubset(r, ranges[1]), ranges)
            ranges[1]
        end
        # Near the cutoff both ranks are possible, far above it one.
        @test (found[2] == 1:2 || found[3] == 1:2) && found[4] == 2:2
        m <= 2 && @test found[1] == 1:1
    end
end

# The type has not rounded the position of a valve, a count or the value of a converter.
@testset "On and off functions of exact codes are in no doubt" begin
    rng = Xoshiro(2)
    n = 500
    flow = 3 .+ 0.3randn(rng, n)
    codes = (
        (x -> x == 1, rand(rng, 0:1, n)), (x -> x >= 50, 10 .* rand(rng, 0:10, n)), (x -> x > 30000, rand(rng, 20000:40000, n)),
        (x -> floor(x), 0.25 .* rand(rng, -8:8, n)),
        # Openings in steps of 0.1 that are often at their end, and a switch with one fill value.
        (x -> x >= 100, min.(100.0, round.(120rand(rng, n); digits = 1))), (x -> x == 1, [0.1;-9999.9;rand(rng, 0:1, n - 2)]),
    )
    for T in (Float32, Float64), (f, code) in codes, unit in (1, 1000, 1.0e-3)
        d = Experiment(T.(randn(rng, n)), T.([code';(unit .* flow)']), 1.0)
        every_route((name, q) -> (@test q.rank_range == 3:3 && isempty(q.warnings)), NARX([constant(), basis(:f, f, U(1, 1)), U(1, 2)]), d)
    end
    # Two readings of one signal around the threshold are in doubt, and so is their difference in a term.
    p = 101325 .+ 100randn(rng, n)
    d = Experiment(Float32.(randn(rng, n)), Float32.([p';p' ./ 100;p' ./ 1000]), 1.0)
    for unit in (1.0f0, 1.0f6)
        spec = NARX([basis(:gap, (a, b) -> a - 100b, U(1, 1), U(1, 2)), basis(:sum, (a, b) -> unit * (a + 100b), U(1, 1), U(1, 2))])
        every_route((name, q) -> (@test q.rank_range == 1:2 && :rank_ambiguous in q.warnings), spec, d)
    end
    # The first rounded number at the threshold counts online.
    state = OnlineQR(NARX([basis(:f, x -> x >= 0.1, U(0, 1)), constant()]; contemporaneous = [1]), Experiment([0.0], [0.0], 1.0))
    for x in (0.0, 1.0, 0.0, 1.0)
        push!(state, x, x)
    end
    @test isempty(equation1(fit(state)).warnings) && state.rounding[1][1] == 0
    push!(state, 1.0, 0.1)
    @test state.rounding[1][1] == 1
end

# The cutoff grows with the number of terms and can exceed all moves. Forty nearly equal terms have a value at the cutoff.
@testset "Many terms at the cutoff ask for the rounding of a level" begin
    open_ = 0
    for seed in 1:12
        rng = Xoshiro(seed)
        p, n = 30, 400
        a = randn(rng, n)
        Z = a .+ 0.02randn(rng, n, p)
        # Two sensors have a level of twelve times their spread and differ by about the cutoff.
        Z[:, p] = Z[:, 1] .+ 1.42p * eps(Float32) * sqrt(p) * (1 + 0.02randn(rng)) .* randn(rng, n)
        Z[:, [1, p]] .+= 12
        d = Experiment(Float32.(randn(rng, n)), Float32.(permutedims(Z)), 1.0)
        z = apply_scaling(fit_scaling(d), d)
        spec = NARX([U(1, j) for j in 1:p])
        q = equation1(fit(spec, z))
        for blockrows in (0, 100)
            r = design_report(spec, z; blockrows)
            @test (r.rank, r.rank_range) == (q.rank, q.rank_range)
        end
        open_ += length(q.rank_range) > 1
    end
    @test open_ >= 3
end

@testset "What rounding can do changes no ridge gain" begin
    rng = Xoshiro(7)
    a = 1 .+ 0.3randn(rng, 300)
    for m in 2:4, k in (0.5, 1, 2)
        b = a .* (1 .+ k * Float64(eps(Float32)) / m .* randn(rng, 300))
        d = Experiment(Float32.(randn(rng, 300)), Float32.(permutedims([a b])), 1.0)
        terms = [U(1, 1)^m, U(1, 2)^m]
        X = reduce(hcat, [[RP._evalterm(t, d.y, d.u, nothing, i) for i in 2:300] for t in terms])
        opt = LeastSquares(ridge = 1.0e-9)
        plain = first(RP._solve(X, d.y[1, 2:300], terms, opt; spacings = fill(Float64(eps(Float32)), 2)))
        @test equation1(fit(NARX(terms), d, opt)).coefficients == plain
    end
end

@testset "A function may take the number type of the record only" begin
    rng = Xoshiro(8)
    x = Float32.(20 .+ 0.01randn(rng, 300))
    narrow(v::Float32) = clamp(v, -1.0f0, 30.0f0)
    twice(v) = narrow(v)
    for f in (narrow, twice)
        d = Experiment(Float32.(randn(rng, 300)), permutedims([x 100x]), 1.0)
        spec = NARX([basis(:f, f, U(1, 1)), U(1, 2), basis(:both, (a, b) -> f(a) * b, U(1, 1), U(1, 2))])
        for q in (equation1(fit(spec, d)), design_report(spec, d), equation1(fit(spec, d, FROLS(max_terms = 3))))
            @test first(q.rank_range) == 2 && !isempty(q.warnings)
        end
    end
end

# One shaft angle from two encoders, or one quiet pressure from two sensors, times the innovation.
# In some of these records, others on each version of Julia, rounding makes a variance negative. The errors are infinite then, and nothing stops.
@testset "ELS follows a signal that multiplies the innovation" begin
    for seed in (1, 2, 3, 4, 7, 14, 27, 29, 59, 90), T in (Float32, Float64)
        rng = Xoshiro(seed)
        n = 600
        angle = 2pi * 2000 .+ cumsum(0.3 .+ 0.1randn(rng, n))
        d = Experiment(T.([0;sin.(angle[1:(n - 1)])] .+ 0.1randn(rng, n)), T.([angle';rad2deg.(angle)']), 1.0)
        spec = NARX([basis(:sin, sin, U(1, 1)), E(1), basis(:cos, cos, U(1, 1)) * E(1), basis(:cosd, cosd, U(1, 2)) * E(1)])
        q = equation1(fit(spec, d, ELS()).model)
        @test 3 in q.rank_range && :rank_ambiguous in q.warnings || q.rank_range == 3:3
        p = 101325 .+ 2randn(rng, n)
        steps = 101325 .+ 2.0e4randn(rng, n)
        record(x) = Experiment(T.([0;(x[1:(n - 1)] .- 101325) ./ 2] .+ 0.1randn(rng, n)), T.([x';x' ./ 100]), 1.0)
        z = apply_scaling(fit_scaling(record(steps)), record(p))
        r = fit(NARX([U(1, 1), E(1), U(1, 1) * E(1), U(1, 2) * E(1)]), z, ELS())
        @test 3 in equation1(r.model).rank_range
        # Without the second sensor nothing is in doubt.
        @test length(equation1(fit(NARX([U(1, 1), E(1), U(1, 1) * E(1)]), z, ELS()).model).rank_range) == 1
    end
end

@testset "ELS with signals below the smallest normal Float64 number" begin
    rng = Xoshiro(14)
    a = randn(rng, 60)
    for size_ in (1.0e-309, 1.0e-315, 1.0e-300)
        d = Experiment(1.0e-60 .* randn(rng, 60), permutedims([size_ .* a 100size_ .* a]), 1.0)
        spec = NARX([U(1, 1), U(1, 2)])
        r = fit(NARX([U(1, 1), U(1, 2), E(1)]), d, ELS())
        @test 2 in equation1(r.model).rank_range
        # At 1e-300 the rank is 1, which `fitiv` refuses.
        size_ == 1.0e-300 || @test 1 in fitiv(spec, d; instruments = [U(1, 1), U(1, 2)]).rank_range
    end
    # Products and functions of signals whose changes have no square in Float64.
    b = 1.0e-170 .* (10 .+ a)
    d = Experiment(randn(rng, 60), permutedims([b b ./ 100]), 1.0)
    for spec in (NARX([basis(:first, x -> x - 1.0e-169, U(1, 1)), basis(:second, x -> x - 1.0e-171, U(1, 2))]),)
        q = equation1(fit(spec, Experiment(1.0e-60 .* d.y, d.u, 1.0)))
        @test 1 in q.rank_range
    end
    @test all(isapprox.(RP._times(3.0, 1.0e-20, -2.0, 1.0e-19), (-6.0, 3.2e-19)))
end

@testset "A function of the innovation is not asked, and an endless change stays a number" begin
    rng = Xoshiro(9)
    u = randn(rng, 400)
    y = [0.0;u[1:399]] .+ 0.1randn(rng, 400)
    calls = Ref(0)
    counted(x) = (calls[] += 1; tanh(x))
    r = fit(NARX([U(1), E(1), basis(:noise, counted, E(1) * E(1))]), Experiment(y, u, 1.0), ELS())
    @test r.reason in (:converged, :maxiter)
    rounding = RP._record_rounding([U(1), basis(:noise, counted, E(1))], [Experiment(y, u, 1.0)], 1, :rows)
    calls[] = 0
    @test isempty(RP._asked_moves(rounding, [1.0, 0.05], 1.0e-15, [1.0, 1.0])) && calls[] == 0
    @test RP._share(Inf, 1.0, 0) == RP._share(NaN, 1.0, 0) == 1.0e100 && RP._share(3.0, 1.0, 0) == 3
    huge = basis(:huge, x -> exp(1.0e3 * x), U(1))
    q = equation1(fit(NARX([U(1), huge]), Experiment(y, 0.5 .+ 0.05u, 1.0)))
    @test q.rank == 2
end

# One row at a threshold holds nearly all of the column. Rounding decides if it does.
@testset "A strong design whose function rests on a few rows is in doubt" begin
    rng = Xoshiro(10)
    for T in (Float32, Float64), n in (300, 6000), row in (n ÷ 3, n - 7)
        u = rand(rng, 2, n) ./ 2
        u[1, row] = 0.7
        d = Experiment(T.(randn(rng, n)), T.(u), 1.0)
        spec = NARX([basis(:gate, x -> x >= T(0.7) ? 1.0e4 : x, U(1, 1)), U(1, 2)])
        every_route((name, q) -> (@test q.rank_range == 1:2 && :rank_ambiguous in q.warnings), spec, d)
    end
end

# Two readings of a signal below the smallest normal number of its type. Half a step is a large part of it.
@testset "Signals below the smallest normal number, on every route" begin
    rng = Xoshiro(11)
    n = 300
    a = randn(rng, n)
    for size_ in (1.0f-41, 3.0f-40)
        u = Float32.(permutedims([size_ .* a 3.7f0size_ .* a]))
        y = [0.0;a[1:(n - 1)]] .+ 0.1randn(rng, n)
        spec = NARX([U(1, 1), U(1, 2)])
        wide = Experiment(y, u, 1.0) # Float64 because of its output
        scaling = ChannelScaling(1.0, wide.ynames, wide.unames, wide.yunits, wide.uunits, [0.0], [0.0, 0.0], [1.0], Float64[size_, 3.7size_])
        z = apply_scaling(scaling, wide)
        @test wide.origin.ufloor == fill(Float64(floatmin(Float32)), 2) && isempty(Experiment(y, Float64.(u), 1.0).origin.ufloor)
        for d in (wide, z, undo_scaling(scaling, z), Experiment(wide, 1:250))
            for q in (
                    equation1(fit(spec, d)), design_report(spec, d), equation1(fit(spec, d; blockrows = 20, weighting = :records)),
                    equation1(fit(push!(OnlineQR(spec, d), d))), fitiv(spec, d; instruments = [U(1, 1), U(1, 2)]),
                )
                @test 1 in q.rank_range && 2 in q.rank_range && :rank_ambiguous in q.warnings
            end
        end
        # One sample after the other, in the type of the sensor. Lagged values count as well.
        state = OnlineQR(spec, wide)
        for k in 1:n
            push!(state, y[k], u[:, k])
        end
        push!(state, 0.0, Float32[1.0f-30, 1.0f-30])
        @test equation1(fit(state)).rank_range == 1:2 && state.origin.ufloor == wide.origin.ufloor
        # Times a signal that brings them to an ordinary size.
        large = Experiment(y, [u;fill(2.0f0^100, 1, n)], 1.0)
        products = NARX([U(1, 1) * U(1, 3), U(1, 2) * U(1, 3)])
        for q in (equation1(fit(products, large)), design_report(products, large), equation1(fit(push!(OnlineQR(products, large), large))))
            @test q.rank_range == 1:2 && :rank_ambiguous in q.warnings
        end
    end
end

@testset "Small numbers in some records, in zeros and in a valve" begin
    rng = Xoshiro(12)
    n = 200
    a = randn(rng, 2n)
    spec = NARX([U(1, 1), U(1, 2), U(1, 3)])
    routes(d) = (
        equation1(fit(spec, d)), design_report(spec, d), equation1(fit(spec, d; blockrows = 30, weighting = :records)),
        equation1(fit(spec, d, FROLS(max_terms = 3, min_err = 0))), (o = OnlineQR(spec, first(d)); foreach(r -> push!(o, r), d); equation1(fit(o))),
        fitiv(spec, d; instruments = [U(1, j) for j in 1:3]),
    )
    # A Float32 record of tiny readings beside a Float64 one of the same sensors, in either order.
    part(T, r) = Experiment(randn(rng, n), T.([1.0f-41 .* a[r]';3.7f-41 .* a[r]';randn(rng, 1, n)]), 1.0; id = string(T))
    for d in ([part(Float32, 1:n), part(Float64, (n + 1):2n)], [part(Float64, 1:n), part(Float32, (n + 1):2n)])
        d = [Experiment(r.y, r.u .* [1, 1, 1.0f-41], 1.0; r.id) for r in d]
        d[1] = Experiment(d[1].y, eltype(d[1].u).(d[1].u), 1.0; id = d[1].id)
        mixed = [Experiment(randn(rng, n), T.([1.0e-41 .* a[r]';3.7e-41 .* a[r]';1.0e-41 .* randn(rng, 1, n)]), 1.0; id = "$T") for (T, r) in zip(d[1].id == "Float32" ? (Float32, Float64) : (Float64, Float32), (1:n, (n + 1):2n))]
        for q in routes(mixed)
            @test 2 in q.rank_range && (:rank_ambiguous in q.warnings || :rank_deficient in q.warnings)
        end
    end
    # Two sensors at zero except for a few pulses barely above the smallest normal number. A zero hides up to half a step.
    pulses = zeros(5000)
    pulses[[70, 1400, 3100, 4500]] = [1.2, -1.5, 1.1, 1.7]
    x = floatmin(Float32) .* Float32.(pulses)
    d = Experiment(randn(rng, 5000), permutedims([x 2x]), 1.0)
    @test d.origin.ufloor == fill(Float64(floatmin(Float32)), 2)
    state = OnlineQR(NARX([U(1, 1), U(1, 2)]), d)
    for k in 1:5000
        push!(state, d.y[1, k], Float32.(d.u[:, k]))
    end
    whole = push!(OnlineQR(NARX([U(1, 1), U(1, 2)]), d), d)
    # The state knows at the end what the record knew at once, also for the zeros before the first pulse.
    @test state.rounding[1] ≈ whole.rounding[1] && all(>(0), state.rounding[1])
    push!(state, 0.0, [1.0f0, 1.0f0])
    push!(state, 0.0, [1.0f0, 1.0f0])
    @test equation1(fit(state)).rank_range == 1:1
    # A Float16 record saw only zeros of a signal that a Float32 record still sees. The zeros count, and those of a
    # valve that rests in one record do not.
    b = 1.0e-7 .* randn(rng, 2n)
    for scale in (nothing, ChannelScaling(1.0, ["y1"], ["u1", "u2", "u3"], [""], fill("", 3), [0.0], zeros(3), [1.0], [1.0e-7, 3.7e-7, 1.0]))
        d = [Experiment(randn(rng, n), AbstractFloat[T.(b[r])';T.(3.7 .* b[r])';randn(rng, 1, n)], 1.0; id = "$T") for (T, r) in ((Float16, 1:n), (Float32, (n + 1):2n))]
        d = isnothing(scale) ? d : apply_scaling.(Ref(scale), d)
        foreach(q -> (@test 2 in q.rank_range), routes(d))
    end
    rest = [Experiment(randn(rng, n), [Float32.(v)';Float32.(3 .+ 0.3randn(rng, n))'], 1.0; id = string(i)) for (i, v) in enumerate((zeros(n), rand(rng, 0:1, n)))]
    opened = NARX([constant(), basis(:open, v -> v > 0, U(1, 1)), U(1, 2)])
    for q in (equation1(fit(opened, rest)), design_report(opened, rest), (o = OnlineQR(opened, first(rest)); foreach(r -> push!(o, r), rest); equation1(fit(o))))
        @test q.rank_range == 3:3 && isempty(q.warnings)
    end
    # One tiny reading of a valve does not make the others inexact.
    valve = Float32.(rand(rng, 0:1, 300))
    valve[17] = 1.0f-42
    d = Experiment(randn(rng, 300), permutedims([valve Float32.(3 .+ 0.3randn(rng, 300))]), 1.0)
    every_route((name, q) -> (@test q.rank_range == 3:3 && isempty(q.warnings)), NARX([constant(), basis(:open, v -> v == 1, U(1, 1)), U(1, 2)]), d)
end

@testset "fitiv counts rounding in long quiet records" begin
    rng = Xoshiro(13)
    n = 20_000
    # Two Float32 sensors of a pressure that moves by three steps of the recording, with the scaling of step tests.
    step = Float64(eps(101325.0f0))
    p = 101325 .+ 3step .* randn(rng, n)
    d = Experiment(randn(rng, n), Float32.(permutedims([p p ./ 100 randn(rng, n)])), 1.0)
    s = ChannelScaling(1.0, d.ynames, d.unames, d.yunits, d.uunits, [0.0], [101325.0, 1013.25, 0.0], [1.0], [2.0e4, 2.0e2, 1.0])
    spec = NARX([U(1, 1), U(1, 2), U(1, 3)])
    for blockrows in (0, 4000)
        r = fitiv(spec, apply_scaling(s, d); instruments = [U(1, j) for j in 1:3], blockrows)
        @test 2 in r.rank_range && :rank_ambiguous in r.warnings
    end
end

@testset "Functions get Float64 numbers on every route" begin
    rng = Xoshiro(15)
    seen = Set{DataType}()
    noted(x) = (push!(seen, typeof(x)); x * x)
    d = Experiment(Float32.(randn(rng, 60)), Float32.(randn(rng, 2, 60)), 1.0)
    spec = NARX([basis(:noted, noted, U(1, 1)), U(1, 2)])
    m = fit(spec, d)
    design_report(spec, d)
    fit(push!(OnlineQR(spec, d), d))
    fitiv(spec, d; instruments = [U(1, 1), U(1, 2)])
    predict(m, d)
    simulate(m, d.u; history = prefix(d, 1))
    fit(NARX([basis(:noted, noted, U(1, 1)), E(1)]), d, ELS())
    @test seen == Set([Float64])
    # So 1-cos(x) keeps the digits that it would lose in Float32, and two forms of one term are one.
    x = Float32.(0.01 .* (1 .+ rand(rng, 300)))
    d = Experiment(Float32.(randn(rng, 300)), x, 1.0)
    every_route(
        (name, q) -> (@test q.rank == 1 && :rank_deficient in q.warnings || startswith(name, "FROLS")),
        NARX([basis(:one, v -> 1 - cos(v), U(1)), basis(:other, v -> sin(v / 2)^2, U(1))]), d
    )
end

@testset "Arguments that move together, cut records and the way back" begin
    rng = Xoshiro(16)
    # Two valves in steps of 0.1 that move together. Neither alone changes the switch.
    p = rand(rng, 3:9, 300) ./ 10
    d = Experiment(randn(rng, 300), permutedims([p p]), 1.0)
    three = basis(:three, (a, b, c) -> a > 0.3 && b > 0.3 && c > 0.3, U(1, 1), U(1, 2), U(1, 1))
    for switch in (basis(:both, (a, b) -> a > 0.3 && b > 0.3, U(1, 1), U(1, 2)), three)
        every_route((name, q) -> (@test q.rank_range == 1:2 && :rank_ambiguous in q.warnings), NARX([constant(), switch]), d)
    end
    @test RP._together(x -> abs(sum(x)), (1.0, -1.0), (0.5, 0.25)) == 0.75 && RP._together(x -> 1.0, (1.0, -1.0), (0.5, 0.0)) == 0
    # A part of a record remembers that the signal had numbers below the smallest normal one.
    fading = Float16.(exp10.(range(-1, -8; length = 1000)))
    fading[1:200] .= 0
    d = Experiment(randn(rng, 1000), fading, 1.0)
    part = Experiment(d, 1:400)
    @test only(part.origin.usmall) == minimum(filter(>(0), d.u)) && !any(v -> 0 < v < floatmin(Float16), part.u)
    q = equation1(fit(NARX([constant(), basis(:light, v -> v > 0, U(1))]), part))
    @test q.rank_range == 1:2 && :rank_ambiguous in q.warnings
    # Far below the center the way back changes numbers by more than half their spacing.
    x = exp10.(-6 .* rand(rng, 300))
    d = Experiment(randn(rng, 300), permutedims([x 3.7x]), 1.0)
    s = fit_scaling(d)
    back = undo_scaling(s, apply_scaling(s, d))
    inverse = NARX([basis(:a, v -> 1 / v, U(1, 1)), basis(:b, v -> 1 / v, U(1, 2))])
    @test 1 in equation1(fit(inverse, back)).rank_range
    # A BigFloat signal of this size loses digits when it becomes Float64.
    tiny = Experiment(randn(rng, 60), permutedims(big"1e-320" .* [1 2;3 4;5 7][repeat(1:3, 20), :]), 1.0)
    @test all(<(floatmin(Float64)), tiny.origin.usmall) && tiny.origin.ufloor == fill(floatmin(Float64), 2)
    # The zeros of a valve are exact beside a second signal with tiny readings.
    p = Float32.(randn(rng, 300))
    p[[20, 120, 200]] .= 1.0f-41
    v = Float32.(rand(rng, 0:1, 300))
    v[1] = 1
    every_route(
        (name, q) -> (@test q.rank_range == 2:2 && isempty(q.warnings)),
        NARX([basis(:gated, (a, b) -> a * (b > 0), U(1, 1), U(1, 2)), U(1, 1)]), Experiment(randn(rng, 300), permutedims([p v]), 1.0)
    )
end

@testset "Every design asks a function what rounding does, whatever the units" begin
    calls = Ref(0)
    counted(x) = (calls[] += 1; sin(x))
    rng = Xoshiro(1)
    d = Experiment(randn(rng, 200), randn(rng, 2, 200), 1.0)
    z = apply_scaling(fit_scaling(d), d)
    for (data, terms) in ((d, [U(1, 2)]), (z, [U(1, 2), U(1, 1) * U(1, 2)])), call in (fit, design_report)
        calls[] = 0
        call(NARX([basis(:counted, counted, U(1, 1));terms]), data)
        @test calls[] == 4 * 199
    end
    # The unit of another signal does not change that.
    for unit in (1, 1.0e5)
        calls[] = 0
        fit(NARX([basis(:counted, counted, U(1, 1)), U(1, 2)]), Experiment(d.y, d.u .* [1, unit], 1.0))
        @test calls[] == 4 * 199
    end
    # An online fit asks for the neighbours of a sample, never twice for the sample itself.
    seen = Float64[]
    noted(x) = (push!(seen, x); sqrt(abs(x)))
    state = OnlineQR(NARX([basis(:noted, noted, U(0))]; contemporaneous = [1]), Experiment([0.0], [0.0], 1.0))
    for x in (4.0, 3.0, 0.0, 1.7)
        empty!(seen)
        push!(state, 1.0, x)
        @test count(==(x), seen) == 1 && length(seen) <= 3 && all(v -> abs(v - x) <= eps(x), seen)
    end
    # An error in the pass that asks what rounding does is reported like one of the fit.
    bad(x) = (calls[] += 1; calls[] > 400 ? throw(DomainError(x)) : x)
    calls[] = 0
    @test_throws EstimationError fit(NARX([basis(:bad, (x, y) -> bad(x) + 0y, U(1, 1), U(1, 2)), U(1, 1)]), d)
end

@testset "A refusal of fitiv says if the instruments could have another rank" begin
    message(range) = RP._open_instruments((; z = (; range)))
    @test message(2:2) == "" && occursin("rounding allows the rank of the instruments to be 1 to 2", message(1:2))
end

# The two bounds of `_moved_ranks` against moves in the worst directions.
@testset "The possible ranks hold every move of the columns" begin
    rng = Xoshiro(6)
    tight = 0
    for case in 1:400
        p, n = rand(rng, 2:6), rand(rng, (3, 12))
        r = min(n, p)
        S = sort!(exp10.(-6 .* rand(rng, r)); rev = true)
        U, P = Matrix(qr(randn(rng, n, n)).Q)[:, 1:r], Matrix(qr(randn(rng, p, p)).Q)[:, 1:r]
        rand(rng, Bool) && (P .*= exp10.(-3 .* rand(rng, p)); F = svd(P .* S'); S = F.S; P = F.U)
        B = U * Diagonal(S) * P'
        moves = exp10.(-6 .* rand(rng, p)) .* rand(rng, (0, 1, 1), p)
        cutoff = S[rand(rng, 1:r)] * exp10(rand(rng) - 0.5)
        ranks = RP._moved_ranks(S, P, moves, cutoff, 0.0)
        found = Int[]
        for i in 1:r, side in (-1, 1), k in 1:3
            # Every column moves along one left vector, towards or away from it.
            w = k == 1 ? U[:, i] : normalize(randn(rng, n))
            H = side .* w .* (moves .* (k == 3 ? rand(rng, (-1, 1), p) : sign.(P[:, i])))'
            push!(found, count(>(cutoff), svdvals(B + H)))
        end
        @test all(v -> max(v, 1) in ranks, found)
        tight += minimum(max.(found, 1)) == first(ranks) && maximum(found) == last(ranks)
    end
    # The bounds are not only safe. In a quarter of the cases these few moves reach both ends.
    @test tight > 100
end

@testset "The rounding of a level against moved records" begin
    rng = Xoshiro(2)
    T = Float32
    for weighting in (:rows, :records)
        raw = [Experiment(T.(5 .+ randn(rng, n)), T.([1013.25 .+ 3randn(rng, 1, n); 20 .+ randn(rng, 1, n)]), 1.0; id = "$n") for n in (40, 130)]
        s = fit_scaling(raw)
        z = apply_scaling.(Ref(s), raw)
        terms = [
            constant(), U(1, 1), Y(2), U(1, 1) * U(2, 2), U(1, 1) * U(1, 1) * Y(1), basis(:sin, sin, U(1, 1)),
            basis(:gap, (a, b) -> a - 2b, U(1, 1), U(2, 1)), basis(:step, >(0.0), U(1, 1)),
        ]
        rounding = RP._record_rounding(terms, z, 2, weighting)
        norms_of(r) = RP._moves(r, ones(length(r.columns)))
        # Lengths of one, so shares are norms, and none is above the whole column.
        norms = norms_of(rounding)
        @test maximum(norms) < 1 && norms == norms_of(rounding[eachindex(terms)])
        @test norms_of(rounding[[4, 2]]) == norms[[4, 2]]
        # Move every recorded number by half a unit in its last place, all alike or every other sample the other way.
        half(x) = Float64(eps(T)) / 2 * abs(Float64(x))
        moved(a, b, turn) = [
            begin
                way = permutedims([turn^k for k in 1:length(d)])
                y = (Float64.(d.y) .+ a .* way .* half.(d.y) .- s.ycenter) ./ s.yscale
                u = (Float64.(d.u) .+ b .* way .* half.(d.u) .- s.ucenter) ./ s.uscale
                Experiment(y, u, 1.0; d.id)
            end for d in raw
        ]
        design(ds) = designmatrix(NARX(terms; warmup = 2), ds; weighting).X
        X = design(z)
        for j in 2:7
            largest = maximum(norm(design(moved(a, b, turn))[:, j] - X[:, j]) for a in (-1, 1), b in ([-1, -1], [-1, 1], [1, -1], [1, 1]), turn in (-1, 1))
            # The bound takes the worst direction at each sample, and for the plain outputs on a low level
            # the part of the signal itself is left out, because its column counts that.
            @test largest / 1.1 <= norms[j] <= 1.5largest
        end
        @test norms[1] == 0
        @test norms[8] == 0 # no number is close enough to the jump on both sides
    end
end

@testset "The origin of a record survives what the package does to it" begin
    # A part of a record starts later in its run. All else is that of the record.
    moved(part, whole, sample) = part.origin.start == whole.origin.start + sample - 1 &&
        all(f -> f === :start || getfield(part.origin, f) === getfield(whole.origin, f), fieldnames(typeof(whole.origin)))
    single, fine = [Float64(eps(Float32))], [eps()]
    raw = Experiment(Float32[290, 292, 291, 293], Float32[1 2 3 5;100 101 99 103], 1.0)
    @test (raw.origin.y, raw.origin.u) == (single, [single;single]) && isempty(raw.origin.ylevel) && isempty(raw.origin.ulevel)
    s = fit_scaling(raw)
    z = apply_scaling(s, raw)
    @test (z.origin.y, z.origin.u) == (single, [single;single])
    @test z.origin.ylevel ≈ abs.(s.ycenter) ./ s.yscale && z.origin.ulevel ≈ abs.(s.ucenter) ./ s.uscale
    # A second scaling adds its own level.
    again = Experiment(z.y, z.u, 1.0)
    t = fit_scaling([again, Experiment(z.y .+ 1, z.u .- 2, 1.0; id = "b")])
    twice = apply_scaling(ChannelScaling(z.Ts, z.ynames, z.unames, z.yunits, z.uunits, t.ycenter, t.ucenter, t.yscale, t.uscale), z)
    @test twice.origin.ylevel ≈ (abs.(t.ycenter) .+ z.origin.ylevel) ./ t.yscale
    @test twice.origin.ulevel ≈ (abs.(t.ucenter) .+ z.origin.ulevel) ./ t.uscale
    back = undo_scaling(s, z)
    @test back isa Experiment{Float64} && (back.origin.y, back.origin.u) == (single, [single;single])
    # Only what the way back itself has rounded stays, in Float64 at the size of the center.
    @test all(back.origin.ulevel .<= 2.1 .* abs.(s.ucenter) .* eps() ./ back.origin.u) && all(back.origin.ylevel .<= 2.1 .* abs.(s.ycenter) .* eps() ./ back.origin.y)
    @test moved(RP._validation_segment(z, 2:4), z, 2) && RP._replica(z, 3).origin === z.origin
    half = [Float64(eps(Float16))]
    for (y, u, expected) in (
            (Float32[1, 2], [1.0, 2.0], (single, fine)), ([1, 2], Float32[1, 2], (fine, single)),
            (Union{Missing, Float32}[1, 2], nothing, (single, Float64[])), ([1, 2], [true, false], (fine, fine)),
            (Float16[1, 2], Float32[1, 2], (half, single)), (Real[1.0, 2.0f0], Any[1, 2], (single, fine)),
            ([1.0, 2.0], Union{Float32, Float64}[1.0f0 2.0f0; 1.0 2.0], (fine, [single;fine])),
        )
        d = isnothing(u) ? Experiment(y, 1.0) : Experiment(y, u, 1.0)
        @test (d.origin.y, d.origin.u) == expected
    end
    # A cut keeps the clock, the channels and the precision.
    long = Experiment(randn(Xoshiro(1), 20), Float32.(1:20), 0.5; id = "long", timestamps = (0:19) ./ 2 .+ 0.01 .* isodd.(1:20), atol = 0.02, unames = "valve", uunits = "%")
    cut = Experiment(long, 3:9)
    @test (cut.y, cut.u, cut.timestamps, cut.atol, cut.id) == (long.y[:, 3:9], long.u[:, 3:9], long.timestamps[3:9], 0.02, "long[3-9]")
    @test cut.unames == ["valve"] && cut.uunits == ["%"] && cut.unames !== long.unames && cut.origin.u == single
    @test moved(Experiment(z, 2:3; id = "part"), z, 2) && Experiment(z, 2:3; id = "part").id == "part"
    # Every time is within the tolerance of the grid of the first sample, but not of that of a later one.
    wandering = Experiment(zeros(9), 0.5; timestamps = 0.5 .* (0:8) .+ [0, 0, -0.015, 0, 0, 0, 0.015, 0, 0], atol = 0.02)
    @test length(Experiment(wandering, 1:7)) == 7 && Experiment(wandering, 4:9).id == "record[4-9]"
    # A clock with time before its trigger keeps the rounding of the offset near zero.
    for (first_, dt) in ((-1.0, 0.01), (-1.0, 0.02), (-0.5, 0.01), (-3.7, 0.1))
        t = first_ .+ dt .* (0:99); u = collect(1.0:100)
        whole = Experiment(u, dt; timestamps = t)
        @test length(split_gaps(u, nothing, dt; timestamps = t).records) == 1
        @test all(k -> Experiment(u[k:end], dt; timestamps = Experiment(whole, k:100).timestamps) isa Experiment, 1:94)
    end
    drifting = Experiment(zeros(9), 0.5; timestamps = 0.5 .* (0:8) .+ [0, 0, -0.2, 0, 0, 0, 0.2, 0, 0], atol = 0.24)
    @test_throws "half a sampling period or more. Cut from another sample" Experiment(drifting, 3:9)
    # Such a piece keeps its times and gets the tolerance that they need, so that it passes every later check.
    piece = Experiment(wandering, 3:9)
    @test piece.timestamps == wandering.timestamps[3:9] && piece.atol ≈ 0.03 && Experiment(wandering, 1:7).atol == 0.02 && apply_scaling(fit_scaling(wandering), Experiment(wandering, 3:9)) isa Experiment
    @test_throws "choose samples within 1 to 20" Experiment(long, 0:5)
    @test_throws "choose samples within 1 to 20" Experiment(long, 3:2)
    @test_throws "choose samples within 1 to 20" Experiment(long, 15:21)
    # A Float32 channel that only its last digit moves is constant, also in a record stored in Float64.
    y = Float32(293.15) .+ Float32[0, 1, 0, 1, 1, 0] .* eps(293.15f0)
    @test only(@test_logs (:warn, r"ignored the variation") fit_scaling(Experiment(y, randn(Xoshiro(1), 6), 1.0)).yscale) == 1
end

@testset "A chosen cutoff of the report near a singular value, in blocks" begin
    for T in (Float32, Float64), seed in 1:4
        rng = Xoshiro(seed)
        n, c = 5000, 0.003
        Q = Matrix(qr(randn(rng, n, 2)).Q)
        d = Experiment(ones(T, n), permutedims(T.([Q[:, 1] .+ c .* Q[:, 2] Q[:, 1] .- c .* Q[:, 2]])), 1.0)
        spec = NARX([U(0, 1), U(0, 2)]; contemporaneous = [1, 2])
        exact = design_report(spec, d)
        ratio = exact.singular_values[2] / exact.singular_values[1]
        for blockrows in (1, 3, 100)
            value(; rtol) = (r = design_report(spec, d; blockrows, rtol); r.singular_values[2] / r.singular_values[1])
            @test value(rtol = ratio) ≈ ratio rtol = 100eps(T)
            for side in (0.97, 1 - 1.0e-6, 1 + 1.0e-6, 1.03)
                r, dense = design_report(spec, d; blockrows, rtol = ratio * side), design_report(spec, d; rtol = ratio * side)
                @test issubset(dense.rank_range, r.rank_range)
                abs(side - 1) > 0.02 && @test r.rank_range == dense.rank_range
            end
        end
    end
end

@testset "A forced term says if its rank is open" begin
    s = repeat([true, false], 50)
    g = repeat([1.0, 1.0, -1.0, -1.0], 25)
    spec = NARX([U(0, 1), U(0, 2)]; contemporaneous = [1, 2])
    for (k, open) in ((4, true), (0, false)), blockrows in (0, 9)
        d = Experiment(collect(1.0:100), permutedims([g .* (1.01 .+ k * eps() .* s) g .* (1.01 .+ k * eps() .* .!s)]), 1.0)
        err = try
            fit(spec, d, FROLS(max_terms = 2, forced = [1, 2]); blockrows); nothing
        catch e
            e
        end
        @test err isa EstimationError && err.reason === :forced_term
        @test occursin("rounding", err.message) == open
        @test (:rank_ambiguous in equation1(fit(spec, d; blockrows)).warnings) == open
    end
end

@testset "ELS keeps the doubt of its selection" begin
    rng = Xoshiro(4)
    n = 400
    g, s, e = rand(rng, (-1.0, 1.0), n), rand(rng, Bool, n), 0.1randn(rng, n)
    x = permutedims([g .* (1.01 .+ 4eps() .* s) g .* (1.01 .+ 4eps() .* .!s)])
    y = [0;[x[1, k - 1] + e[k] + 0.5e[k - 1] for k in 2:n]]
    r = fit(NARX([U(1, 1), U(1, 2), E(1)]), Experiment(y, x, 1.0), ELS(selector = FROLS(max_terms = 2, min_err = 0)))
    @test :rank_ambiguous in equation1(r.initial_model).warnings
    @test length(r.support) == 2 && :rank_ambiguous in equation1(r.model).warnings && :weak_excitation in r.warnings
end

@testset "Functions of functions, dark signals and what the bound does not promise" begin
    rng = Xoshiro(17)
    y = randn(rng, 300)
    # The package keeps the value between two functions in Float64, also in a product.
    x = Float32.(0.01 .* (1 .+ rand(rng, 300)))
    w = Float32.(randn(rng, 300))
    d = Experiment(Float32.(y), permutedims([x w]), 1.0)
    less(t) = basis(:less, v -> 1 - v, t)
    half = basis(:half, v -> sin(v / 2)^2, U(1, 1))
    every_route(
        (name, q) -> (@test q.rank == 1 && :rank_deficient in q.warnings || startswith(name, "FROLS")),
        NARX([less(basis(:cos, cos, U(1, 1))), half]), d
    )
    nested = NARX([basis(:difference, (a, b) -> b - a, basis(:cos, cos, U(1, 1)) * U(1, 2), U(1, 2)), half * U(1, 2)])
    @test equation1(fit(nested, d)).rank == 1
    onlyfloat32(v::Float32) = 2v
    @test predict(fit(NARX([basis(:two, onlyfloat32, basis(:cos, cos, U(1, 1)))]), d), d).values isa Matrix{Float32}
    # A record in Float32 shows how faint a light is that the Float16 record holds as zero, in any order.
    on = NARX([constant(), basis(:on, v -> v > 0, U(1))])
    dark = Experiment(randn(rng, 60), zeros(Float16, 60), 1.0; id = "dark")
    faint = Experiment(randn(rng, 60), Float32.(1.0e-9 .* (1 .+ rand(rng, 60))), 1.0; id = "faint")
    for ds in ([dark, faint], [faint, dark])
        for q in (equation1(fit(on, ds)), design_report(on, ds), equation1(fit(foldl(push!, ds; init = OnlineQR(on, dark)))))
            @test q.rank_range == 1:2 && :rank_ambiguous in q.warnings
        end
    end
    # On or off at first, and fading later. The zeros were never exact, but only later samples show it.
    fading = Float16.([rand(rng, Bool) ? 1.0 : 0.0 for _ in 1:200])
    append!(fading, Float16.(exp10.(range(0, -6.5; length = 100))))
    valve = Float16.(rand(rng, Bool, 300))
    both = basis(:both, (a, b) -> a > 0 && b > 0, U(1, 1), U(1, 2))
    for (term, u, open_) in (
            (basis(:on, v -> v > 0, U(1, 1)), [fading valve], true), (both, [fading fading], true),
            (basis(:open, v -> v > 0, U(1, 2)), [fading valve], false),
        )
        state = OnlineQR(NARX([constant(), term]), Experiment(y, permutedims(u), 1.0))
        for k in eachindex(y)
            push!(state, y[k], u[k, :])
        end
        q = equation1(fit(state))
        @test (:rank_ambiguous in q.warnings) == open_ && first(q.rank_range) == (open_ ? 1 : 2)
        @test q.rank_range == equation1(fit(NARX([constant(), term]), Experiment(y, permutedims(u), 1.0))).rank_range
    end
    # Each part of a recording knows what the others showed.
    parts = split_gaps(y, fading, 1.0; runs = [fill(1, 200);fill(2, 100)]).records
    @test only(first(parts).origin.usmall) == minimum(filter(>(0), fading)) && !any(v -> 0 < v < floatmin(Float16), first(parts).u)
    @test equation1(fit(on, first(parts))).rank_range == 1:2
    # Rows that hold no number are dropped as before.
    for wrong in (nothing, "n/a", missing, NaN)
        audit = split_gaps(Any[1.0, 2.0, wrong, 4.0, 5.0, 6.0], Float32.(1:6), 1.0)
        @test length(audit.records) == 2 && only(audit.dropped) == (index = 3, reason = :invalid_signal)
        audit = split_gaps(1.0:6, Any[1.0, 2.0, wrong, 1.0e-9, 5.0, 6.0], 1.0)
        @test length(audit.records) == 2 && last(audit.records).origin.usmall == [1.0e-9]
    end
    # So does a part of a finer record, whose numbers are ordinary for its own type.
    faint = Float64.(exp10.(range(-1, -44; length = 300)))
    coarse = Experiment(y, Float32.([k < 150 ? rand(rng, Bool) : 0.5 for k in 1:300]), 1.0; id = "coarse")
    fine = Experiment(Experiment(y, faint, 1.0; id = "fine"), 1:100)
    for q in (equation1(fit(on, [coarse, fine])), equation1(fit(foldl(push!, [coarse, fine]; init = OnlineQR(on, coarse)))))
        @test q.rank_range == 1:2 && :rank_ambiguous in q.warnings
    end
    s = ChannelScaling(1.0, ["y1"], ["u1"], [""], [""], [0.0], [0.0], [1.0], [7.0])
    @test apply_scaling(s, fine).origin.usmall ≈ fine.origin.usmall ./ 7 && undo_scaling(s, apply_scaling(s, fine)).origin.usmall ≈ fine.origin.usmall
    # Known limits, which the manual names. A function that loses digits itself, and more than six arguments.
    angle = 1.0e-5 .* (1 .+ rand(rng, 300))
    q = equation1(fit(NARX([basis(:one, v -> 1 - cos(v), U(1)), basis(:half, v -> sin(v / 2)^2, U(1))]), Experiment(y, angle, 1.0)))
    @test q.rank == 2 && isempty(q.warnings)
    p = rand(rng, 3:9, 300) ./ 10
    seven = basis(:seven, (z...) -> all(>(0.3), z), (U(1, i) for i in 1:7)...)
    d = Experiment(y, permutedims(repeat(p, 1, 7)), 1.0)
    @test isempty(equation1(fit(NARX([constant(), seven]), d)).warnings)
    six = basis(:six, (z...) -> all(>(0.3), z), (U(1, i) for i in 1:6)...)
    @test :rank_ambiguous in equation1(fit(NARX([constant(), six]), d)).warnings
end

feed_all!(o, y, u) = (foreach(k -> push!(o, y[k], view(u, :, k)), eachindex(y)); o)
@testset "A sample of plain signals allocates next to nothing" begin
    rng = Xoshiro(18)
    y, u = randn(rng, 1200), randn(rng, 2, 1200)
    state = OnlineQR(NARX([U(1, 1), U(1, 2), U(1, 1) * U(1, 2)]), Experiment(y, u, 1.0))
    feed_all!(state, y[1:100], u[:, 1:100])
    y, u = y[101:end], u[:, 101:end]
    # 24 bytes, and 1,544 when the loop over the origins had lost its types.
    @test (@allocated feed_all!(state, y, u)) / length(y) < 200
end
