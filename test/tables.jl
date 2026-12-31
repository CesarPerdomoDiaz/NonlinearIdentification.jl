using Test, NonlinearIdentification, Tables
@testset "Tables extension" begin
    ext = Base.get_extension(NonlinearIdentification, :NonlinearIdentificationTablesExt)
    @test !isnothing(ext)
    include("import_audit.jl")
    @testset "Records and predictions are tables" begin
        d = Experiment([1.0 2 3; 4 5 6], [7.0 8 9], 0.5; ynames = [:speed, :time], unames = :valve)
        t = Tables.columntable(d)
        @test t == (time_s = [0.0, 0.5, 1.0], speed = [1.0, 2, 3], time = [4.0, 5, 6], valve = [7.0, 8, 9])
        p = predict(Model(NARX([[Y(1, 1)], [Y(1, 2)]]), d, [[1.0], [1.0]]), d)
        @test Tables.istable(p) && Tables.columntable(p).speed[2:3] == [1.0, 2.0] && isnan(Tables.columntable(p).speed[1])
        plain = Experiment([1.0, 2.0], nothing, 1.0)
        @test Tables.columntable(plain) == (time = [0.0, 1.0], y1 = [1.0, 2.0])
        @test isequal(from_table(d, 0.5; outputs = [:speed, :time], inputs = :valve, time = :time_s).u, d.u)
    end
    @testset "A wide table gets no advice about matrices" begin
        # Column names settle the orientation, and tables take no such keyword.
        names = Symbol.(:y, 1:30)
        wide = NamedTuple{Tuple(names)}(ntuple(k -> [1.0, 2.0, 3.0] .* k, 30))
        @test size((@test_logs from_table(wide, 0.1; outputs = names)).y) == (30, 3)
        @test length(only((@test_logs split_gaps(wide, 0.1; outputs = names)).records)) == 3
    end
    @testset "Every column keeps the precision in which it came" begin
        a = sin.(1:200) .+ cos.(sqrt(2) .* (1:200))
        t = (y = [0.0;a[1:199]] .+ 0.01sin.(7 .* (1:200)), a = Float32.(a), b = Float32.(3.7a), valve = cos.(1:200), n = collect(1:200))
        pair = NARX([U(1, 1), U(1, 2)])
        for d in (
                from_table(t, 1.0; outputs = :y, inputs = [:a, :b, :valve]), from_table(t, 1.0; outputs = :y, inputs = [:a, :b]),
                only(split_gaps(t, 1.0; outputs = :y, inputs = [:a, :b, :n]).records),
            )
            e = only(fit(pair, d).equations)
            @test e.rank == 1 && e.rank_range == 1:1 && maximum(abs, e.coefficients) < 1
        end
        d = from_table(t, 1.0; outputs = :a, inputs = [:n, :b, :valve])
        @test (d.origin.y, d.origin.u) == ([Float64(eps(Float32))], [eps(), Float64(eps(Float32)), eps()])
        o = from_table(merge(t, (a = Float32[1.0f-39;t.a[2:end]],)), 1.0; outputs = :y, inputs = [:valve, :a]).origin
        @test o.ufloor == [0, floatmin(Float32)] && o.usmall[2] == 1.0f-39
        missing_ = merge(t, (a = Union{Missing, Float32}[t.a...],))
        @test from_table(missing_, 1.0; outputs = :a, inputs = :valve).origin.y == [Float64(eps(Float32))]
    end
    # Once is enough, the order in which the packages load does not matter here.
    ARGS == ["tables-first"] && @testset "A table gives the record that its channels give as matrices" begin
        same(d, e) = typeof(d) === typeof(e) && all(isequal(getfield(d, f), getfield(e, f)) for f in fieldnames(typeof(d)) if f !== :origin) &&
            all(isequal(getfield(d.origin, f), getfield(e.origin, f)) for f in fieldnames(typeof(d.origin)))
        # A matrix that keeps the type of every number.
        channels(cs) = (E = all(c -> eltype(c) === Float32, cs) ? Float32 : Any; E[c[j] for c in cs, j in eachindex(first(cs))])
        rng = NonlinearIdentification.Random.Xoshiro(20261230); n = 30
        draws = (
            () -> randn(rng, Float32, n), () -> randn(rng, n), () -> Float16.(randn(rng, n)), () -> rand(rng, Bool, n),
            () -> rand(rng, Int16, n), () -> rand(rng, UInt16, n), () -> 2^24 .+ rand(rng, 1:99, n), () -> rand(rng, -9:9, n) .// rand(rng, 1:9, n),
            () -> [zeros(Float32, 5);randn(rng, Float32, n - 5)], () -> 1.0f-41randn(rng, Float32, n), () -> Any[1.0f0;2;randn(rng, n - 2)],
            () -> (c = Union{Nothing, Float32}[randn(rng, Float32, n);]; c[rand(rng, 1:n)] = nothing; c),
            () -> (c = Union{Missing, Float64}[randn(rng, n);]; c[rand(rng, 1:n)] = missing; c),
        )
        runs = repeat(["a", "b"]; inner = n ÷ 2); whole = kept = 0
        # Every pair of kinds as the two inputs, then more columns by chance.
        pairs_ = [Any[randn(rng, Float32, n), draws[i](), draws[j]()] for i in eachindex(draws) for j in i:length(draws)]
        mixed = [Any[rand(rng, draws)() for _ in 1:rand(rng, 1:4)] for _ in 1:20]
        for (cs, ny) in [[(cs, 1) for cs in pairs_];[(cs, rand(rng, eachindex(cs))) for cs in mixed]]
            names = Symbol.(:c, eachindex(cs))
            t = NamedTuple{(names..., :run)}((cs..., runs))
            y, u = channels(cs[1:ny]), ny == length(cs) ? nothing : channels(cs[(ny + 1):end])
            outputs, inputs = names[1:ny], names[(ny + 1):end]
            p, q = split_gaps(t, 1.0; outputs, inputs, run = :run, id = "x"), split_gaps(y, u, 1.0; ynames = outputs, unames = inputs, runs, id = "x")
            @test (p.ranges, p.dropped, p.breaks, p.groups) == (q.ranges, q.dropped, q.breaks, q.groups) && all(splat(same), zip(p.records, q.records))
            kept += length(p.records)
            isempty(p.dropped) || continue
            whole += 1; d = from_table(t, 1.0; outputs, inputs)
            @test same(d, Experiment(y, u, 1.0; ynames = outputs, unames = inputs))
            @test (d isa Experiment{Float32}) == all(c -> eltype(c) === Float32, cs)
        end
        @test length(pairs_) == 91 && whole > 50 && kept > 220
        text = (a = [1.0, 2.0], s = ["1,5", "2,5"])
        for f in (from_table, split_gaps)
            @test_throws "column s are text" f(text, 1.0; outputs = :a, inputs = :s)
            @test_throws "no keyword `input`" f(text, 1.0; outputs = :a, input = :s)
        end
    end
    @testset "Analysis results as Tables rows" begin
        spec = NARX([U(1), Y(1), constant()])
        trials = [Experiment(zeros(15), collect(1.0:15.0), 0.1; id = i) for i in 1:3]
        report = design_report(spec, trials)
        @test Tables.istable(report.columns)
        @test Tables.columntable(report.columns).zero == [false, true, false]
        comparison = compare_direct((; linear = spec), trials; horizon = 2)
        @test Tables.istable(comparison.summary)
        @test Tables.columntable(comparison.summary).selected == [true]
        @test Tables.columntable(scorecard(comparison.model, trials)).horizon == [2, 2, 2]
    end
end
