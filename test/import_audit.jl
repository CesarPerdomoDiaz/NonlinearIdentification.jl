# Run through tables.jl after the extension is loaded in either order.
@testset "Timed row and column tables" begin
    Ts = 0.001
    origin = 1.7e9  # Epoch seconds with finite sub-microsecond resolution.
    function observations(phase)
        q = [sin(0.07 * k + phase) for k in 1:400]
        v = [cos(0.05 * k - phase) for k in eachindex(q)]
        y = zeros(length(q))
        for k in 3:length(y)
            y[k] = 0.45 * y[k - 1] - 0.15 * v[k - 1] + 0.3 * q[k - 1]^2
        end
        [(t = origin + (k - 1) * Ts, output = y[k], q = q[k], v = v[k]) for k in eachindex(y)]
    end
    function trial(table, id)
        from_table(
            table, Ts; outputs = "output", inputs = (:v, :q), time = :t, id,
            yunits = ["V"], uunits = ["V", "percent"], availability = [:scheduled, :measured]
        )
    end

    rows = observations(0.1)
    columns = Tables.columntable(observations(0.9))
    train = trial(rows, "train")
    test = trial(columns, "test")
    @test train.ynames == test.ynames == ["output"]
    @test train.unames == test.unames == ["v", "q"]
    @test train.uunits == test.uunits == ["V", "percent"]
    @test train.availability == test.availability == [:scheduled, :measured]
    @test train.u[1, :] == getproperty.(rows, :v)
    @test test.u[2, :] == columns.q
    @test train.timestamps == test.timestamps == columns.t

    # Each step is within clock precision, but the accumulated drift is not.
    drift = merge(columns, (t = columns.t .+ (0:399) .* 1.0e-7,))
    @test maximum(abs, diff(drift.t) .- Ts) < 8eps(origin)
    @test_throws ArgumentError trial(drift, "drift")
    @test_throws ArgumentError trial(rows[eachindex(rows) .!= 3], "gap")
    @test_throws ArgumentError trial(merge(columns, (v = fill(missing, 400),)), "missing")
    @test_throws ArgumentError from_table(rows, Ts; outputs = :output, time = :t, inputs = [:q, :t])
    @test_throws ArgumentError from_table(rows, Ts; outputs = :output, time = :t, inputs = [:q, :q])
    @test_throws ArgumentError from_table(rows, Ts; outputs = :output, orientation = :samples)

    labels = repeat(["A", "B", "C", "D"]; inner = 100)
    z = mapreduce(vcat, unique(labels)) do name
        within = labels .== name
        stamp = columns.t[within]
        align_input(
            stamp, stamp, columns.v[within];
            received_at = stamp .+ 0.0004, max_age = 0.0015
        ).values
    end
    z[32] = missing
    combined = merge(columns, (; sensor = z, lab = labels))
    audit(t) = split_gaps(
        t, Ts; outputs = :output, inputs = (:sensor, :q), time = :t, run = :lab,
        yunits = "V", uunits = ["V", "percent"], min_samples = 3, id = "log"
    )
    for data in (combined, Tables.rowtable(combined))
        a = audit(data)
        @test a.ranges == [2:31, 33:100, 102:200, 202:300, 302:400]
        @test a.groups == ["A", "A", "B", "C", "D"]
        @test [r.index for r in a.dropped] == [1, 32, 101, 201, 301]
        @test first(a.records).unames == ["sensor", "q"]
        @test first(a.records).u[1, :] == columns.v[1:30]
        @test last(a.records).timestamps == columns.t[302:400]
        @test first(a.records).uunits == ["V", "percent"]
        res = compare_direct((ar = NARX([Y(1)]),), a.records; groups = a.groups, horizon = 2)
        @test length(res.history.ar.folds) == 4
        @test res.chosen == :ar
        # Compare grouped table import with an explicit array-level split.
        spec = (ar = NARX([Y(1)]),)
        held = assess_direct(spec, a; holdout = :A, horizon = 2)
        @test findall(p -> p.held_out, held.partition) == [1, 2]
        @test [r.record for r in held.scores] == ["log[2-31]", "log[33-100]"]
        manual = compare_direct(
            spec, a.records[3:5]; groups = ["B", "C", "D"],
            horizon = 2, preprocess = :standardize
        )
        @test held.comparison.summary == manual.summary
        @test equation(held.comparison.model) == equation(manual.model)
        # Swapping a retained fragment's label alone must never expose A.
        a.groups[2], a.groups[3] = a.groups[3], a.groups[2]
        @test_throws ArgumentError assess_direct(spec, a; holdout = :A, horizon = 2)
    end
    clean = split_gaps(combined, Ts; outputs = :output, run = :lab, time = :t)
    @test clean.ranges == [1:100, 101:200, 201:300, 301:400]
    @test all(b -> b.reason == :run_change, clean.breaks)
    @test size(first(clean.records).u) == (0, 100)
    @test only(split_gaps(rows, Ts; outputs = :output, time = :t).records).y == train.y
    @test_throws ArgumentError split_gaps(combined, Ts; outputs = :output, run = :output)
    @test_throws ArgumentError split_gaps(combined, Ts; outputs = :output, run = :missing_lab)
    @test_throws ArgumentError split_gaps(combined, Ts; outputs = :output, run = :lab, id = missing)
    @test_throws ArgumentError split_gaps(combined, Ts; outputs = :output, run = :lab, runs = labels)
    @test_throws ArgumentError split_gaps(combined, Ts; outputs = :output, run = :lab, time = :lab)

    shifted = trial(merge(columns, (t = columns.t .+ Ts,)), "test")
    columns.q[1] = NaN
    @test isfinite(test.u[2, 1])
    model = fit(NARX([Y(1), U(1, 1), U(1, 2)^2]; warmup = 2), train, LeastSquares())
    table = scorecard(model, test; horizons = (1, 3))
    @test Tables.istable(table) && length(Tables.getcolumn(Tables.columns(table), :rmse)) == 3
    @test only(model.equations).coefficients ≈ [0.45, -0.15, 0.3]
    path = simulate(model, test.u; history = prefix(test, 2))
    @test :measured_inputs in path.warnings
    for p in (predict(model, test), predict(model, test; horizon = 5), path)
        @test p.record_id == test.id
        @test only(metrics(p, test)).rmse < 1.0e-12
        @test_throws ArgumentError metrics(p, train)        # same clock, different trial
        @test_throws ArgumentError diagnostics(p, train)
        @test_throws ArgumentError metrics(p, shifted)      # same ID, different clock
    end
end

@testset "Several runs in one table" begin
    logger = (batch = repeat(["A", "B", "C"]; inner = 30), time = collect(0.0:89.0), drive = sin.(0.0:89.0), position = cos.(0.0:89.0))
    logger.position[14] = NaN
    a = split_gaps(logger, 1.0; run = :batch, time = :time, outputs = :position, inputs = :drive, yunits = "m", uunits = "N", min_samples = 5)
    @test a.ranges == [1:13, 15:30, 31:60, 61:90] && a.groups == ["A", "A", "B", "C"]
    @test [d.id for d in a.records] == ["A[1-13]", "A[15-30]", "B[31-60]", "C[61-90]"]
    r = compare_direct((ar = NARX([Y(1)]), arx = NARX([Y(1), U(1)])), a.records; groups = a.groups, horizon = 2)
    @test length(r.history.arx.folds) == 3
end

@testset "Reimport held-out fragments from raw tables" begin
    z = repeat(collect(-2.0:2.0), 4)
    u = vcat(z, z, 2 .* z)
    y = 3 .+ 2 .* vcat(circshift(z, 1), circshift(z, 1), 2 .* circshift(z, 1))
    y[1:20] .+= 5
    y[9] = NaN
    raw = (; u, y, lab = repeat(["A", "B", "C"]; inner = 20))
    edited = deepcopy(raw)
    edited.y[1:8] .+= 10
    edited.u[10:20] .+= 7
    function checktable(t)
        a = split_gaps(t, 0.1; outputs = :y, inputs = :u, run = "lab", id = " rig ")
        assess_direct((line = NARX([constant(), U(1)]),), a; horizon = 1, holdout = :A)
    end
    for form in (identity, Tables.rowtable)
        base, shifted = checktable(form(raw)), checktable(form(edited))
        @test base.partition == shifted.partition
        @test [r.record for r in base.scores] == ["rig[1-8]", "rig[10-20]"]
        @test [r.rmse for r in base.scores] ≈ [5.0, 5.0]
        @test [r.rmse for r in shifted.scores] ≈ [15.0, 9.0]
        @test isequal(base.comparison.summary, shifted.comparison.summary)
        a, b = base.comparison.model, shifted.comparison.model
        @test only(a.model.equations).coefficients == only(b.model.equations).coefficients
        for field in (:ucenter, :ycenter, :uscale, :yscale)
            @test getproperty(a.scaling, field) == getproperty(b.scaling, field)
        end
        # The table really has these column names. A sentinel or number
        # must never select one by accidental string conversion.
        table = form(merge(raw, (missing = raw.lab,), NamedTuple{(Symbol("1"),)}((collect(1:60),))))
        @test_throws ArgumentError split_gaps(table, 0.1; outputs = :y, run = missing)
        @test_throws ArgumentError split_gaps(table, 0.1; outputs = :y, time = 1)
        @test_throws ArgumentError split_gaps(table, 0.1; outputs = [1])
        @test_throws ArgumentError split_gaps(table, 0.1; outputs = :y, inputs = [1])
        @test split_gaps(table, 0.1; outputs = :y, run = "missing").groups == ["A", "A", "B", "C"]
    end
end
