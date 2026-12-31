using NonlinearIdentification, Random, Test

# One issue per origin, filled from any function of (channel, target sample).
function issues_for(
        d, origins, leads; early = 0.0,
        value = (i, k) -> k <= length(d) ? d.u[i, k] : zero(eltype(d.u))
    )
    time(o) = o == 0 ? first(d.timestamps) - d.Ts : d.timestamps[o]
    return [
        (
            origin = o, issued_at = time(o) - early,
            values = [value(i, o + l) for i in axes(d.u, 1), l in 1:leads],
        ) for o in origins
    ]
end
plan_for(d, origins, leads; source = :forecast, kwargs...) =
    InputPlan(
    issues_for(d, origins, leads; kwargs...), d.Ts; id = d.id, source,
    unames = d.unames, uunits = d.uunits
)

@testset "Input requirements follow the retained terms" begin
    d = Experiment(zeros(2, 8), zeros(3, 8), 0.1; unames = [:a, :b, :c])
    one = Experiment(zeros(8), zeros(8), 0.1)
    for (lag, lead) in ((0, 2), (1, 1), (2, 0))
        m = Model(NARX([U(lag)]; contemporaneous = [1]), one, [1.0])
        r = only(input_requirements(m; horizon = 2))
        @test r.lags == [lag] && r.max_lead == lead && r.leads == collect(1:lead)
    end
    nested = basis(:g, (x, y) -> x * y, U(3, 1) * Y(1), basis(:h, abs, U(2, 2)))
    m = Model(
        NARX([[Y(1), nested], [U(0, 2), U(4, 1)^2]]; contemporaneous = [2]), d,
        [[0.1, 1.0], [1.0, 1.0]]
    )
    r = input_requirements(m; horizon = 4)
    @test [x.name for x in r] == ["a", "b", "c"] && [x.channel for x in r] == 1:3
    @test [x.lags for x in r] == [[3, 4], [0, 2], Int[]]
    @test [x.max_lead for x in r] == [1, 4, 0]
    @test isempty(r[3].leads)
    # Dictionary columns dropped by selection impose no requirement.
    u = sin.(1.7 .* (1:40))
    sel = Experiment([0.0; 0.0; 2 .* u[1:(end - 2)]], u, 0.1)
    kept = fit(NARX([U(1), U(2)]), sel, FROLS(max_terms = 1))
    @test only(input_requirements(kept; horizon = 2)).lags == [2]
    @test_throws ArgumentError input_requirements(kept; horizon = 0)
end

@testset "Provenance of replayed inputs" begin
    x = [0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 0.0, 5.0]
    command = Experiment(x, x, 1.0; id = "command", availability = :scheduled)
    sensor = Experiment(x, x, 1.0; id = "sensor", availability = :measured)
    m = Model(NARX([U(0)]; contemporaneous = [1]), command, [1.0])
    raw = simulate(m, sensor.u)
    # Training metadata cannot certify a matrix without context.
    @test raw.availability == [:unknown] && raw.evidence === :none
    @test :unknown_inputs in raw.warnings && raw.mode === :replay
    anchored = simulate(m, sensor.u; history = prefix(sensor, 0))
    @test anchored.availability == [:measured] && anchored.evidence === :history
    @test :measured_inputs in anchored.warnings
    @test anchored.input_leads == [8]
    p = predict(m, sensor; horizon = 2)
    @test p.evidence === :record && p.mode === :replay && p.input_leads == [2]
    for (lag, lead, flag) in ((1, 1, [:measured_inputs]), (2, 0, Symbol[]))
        q = predict(Model(NARX([U(lag)]), sensor, [1.0]), sensor; horizon = 2)
        @test q.input_leads == [lead] && q.warnings == flag
    end
    @test all(q -> q.evidence === :none, ensemble(m, sensor.u; seed = 1, draws = 2))
end

@testset "A plan of the whole trial is not read for a later piece of it" begin
    rng = Xoshiro(7100); u, y = randn(rng, 60), zeros(60)
    for k in 2:60
        y[k] = 0.6y[k - 1] + u[k - 1]
    end
    d = Experiment(y, u, 1.0; id = "trial 7"); m = Model(NARX([Y(1), U(1)]), d, [0.6, 1.0])
    late, early = Experiment(d, 31:60), Experiment(d, 1:30)
    fixed = InputPlan(d.u, 1.0; id = d.id, issued_at = -Inf, unames = d.unames, uunits = d.uunits)
    for plan in (fixed, plan_for(d, 1:60, 3))
        @test_throws "input plan is for record trial 7, not trial 7[31-60]. This piece starts later" predict(m, late; horizon = 3, plan)
        @test_throws "starts with that record, so cut it with id=\"trial 7\"" predict(m, early; horizon = 3, plan)
        @test_throws "input plan is for record trial 7, not trial 7[31-60]" forecast(m, late, plan; horizon = 3)
        @test_throws "no input plan for record trial 7[31-60]" scorecard(m, late; horizons = [3], plans = plan)
    end
    for id in ("trial 7", " trial 7 ", :x)
        id === :x ? (@test Experiment(d, 31:60; id).id == "x") :
            @test_throws "starts later than $id and needs another ID" Experiment(d, 31:60; id)
    end
    # Also through a piece of a piece, unless each one starts at its first sample.
    @test_throws "starts later than trial 7 and" Experiment(late, 1:10; id = "trial 7")
    @test_throws "starts later than trial 7[31-60] and" Experiment(late, 2:10; id = "trial 7[31-60]")
    @test Experiment(early, 1:10; id = "trial 7").id == "trial 7" && Experiment(late, 1:10; id = "trial 7[31-60]").id == "trial 7[31-60]"
    # From the first sample on the rows of the plan are right, so the ID can stay.
    kept = Experiment(d, 1:30; id = d.id)
    @test maximum(abs, filter(isfinite, predict(m, kept; horizon = 3, plan = fixed).values - kept.y)) < 1.0e-12
    own = InputPlan(late.u, 1.0; id = late.id, issued_at = -Inf)
    @test maximum(abs, filter(isfinite, predict(m, late; horizon = 3, plan = own).values - late.y)) < 1.0e-12
end

@testset "A piece of a wandering clock judges issues by the measured times" begin
    n = 80; t = (0:(n - 1)) .+ 0.095 .* sin.((0:(n - 1)) ./ 9); u = randn(Xoshiro(7101), n)
    d = Experiment(zeros(n), u, 1.0; id = "w", timestamps = t, atol = 0.1); m = Model(NARX([U(1)]), d, [1.0])
    piece = Experiment(d, 15:60)
    @test piece.timestamps == t[15:60] && piece.atol > 0.1
    for o in 1:40
        issue(late) = InputPlan([(origin = o, issued_at = piece.timestamps[o] + late, values = piece.u[:, (o + 1):(o + 2)])], 1.0; id = piece.id)
        @test forecast(m, Experiment(piece, 1:o; id = piece.id), issue(0.0); horizon = 2).status === :ok
        @test_throws "after the origin" forecast(m, Experiment(piece, 1:o; id = piece.id), issue(0.01); horizon = 2)
    end
end

@testset "A forecast from any sample of a wandering clock" begin
    # The deviation at the last measured time is computed once more there, and differs in its last digits.
    n = 60; w = round.(0.008 .* sin.(2pi .* (0:(n - 1)) ./ 40); digits = 4); u = sin.(0.3 .* (1:n)); y = [0.0;0.0;0.5 .* u[1:(end - 2)]]
    for start in (0.0, -2.0, 1.7e9), atol in (0.01, maximum(abs, w))
        d = Experiment(y, u, 0.1; id = "run", timestamps = start .+ 0.1 .* (0:(n - 1)) .+ w, atol)
        m = Model(NARX([U(2)]), d, [0.5])
        refused = 0
        for a in 1:30
            p = Experiment(d, a:n)
            for o in 3:length(p)
                f = try
                    forecast(m, Experiment(p, 1:o); horizon = 2)
                catch
                    nothing
                end
                refused += isnothing(f) || f.status !== :ok
            end
        end
        @test refused == 0
    end
    # Rounding comes on top of the tolerance, and nothing else does.
    late = [0.0, 1.01, 2.0]
    @test Experiment(zeros(3), 1.0; timestamps = late, atol = 0.01).atol == 0.01
    @test_throws ArgumentError Experiment(zeros(3), 1.0; timestamps = late, atol = 0.0099)
    @test_throws ArgumentError Experiment(zeros(3), 1.0; timestamps = late .+ [0, 1.0e-7, 0], atol = 0.01)
end

@testset "Strict forecasts use only issued inputs" begin
    rng = Xoshiro(91)
    n, w, H = 40, 2, 4
    u = randn(rng, 2, n); y = randn(rng, n)
    d = Experiment(
        y, u, 0.5; id = "a", unames = [:cmd, :wind], uunits = ["V", "m/s"],
        timestamps = 10 .+ 0.5 .* (0:(n - 1))
    )
    spec = NARX([Y(1), Y(2) * U(1, 1), U(0, 2), E(1) * U(1, 2), E(2)]; contemporaneous = [2])
    m = Model(spec, d, [0.4, 0.2, 0.5, 0.15, 0.1])
    perfect = plan_for(d, w:n, H; source = [:scheduled, :forecast])
    for h in 1:H
        f = predict(m, d; horizon = h, plan = perfect)
        r = predict(m, d; horizon = h)
        @test f.valid == r.valid
        @test f.values[:, f.valid] ≈ r.values[:, r.valid] atol = 1.0e-13
        @test f.mode === :forecast && f.evidence === :plan && isempty(f.warnings)
        @test f.availability == [:scheduled, :forecast]
        @test f.input_leads == [h - 1, h] && f.record_id == "a"
    end

    # Fix one origin and plan. Change every later measurement.
    noisy = plan_for(d, w:n, H; value = (i, k) -> k <= n ? d.u[i, k] + 0.3 : 1.0)
    o = 17
    changed = deepcopy(d)
    changed.u[:, (o + 1):end] .+= 100 .* randn(rng, 2, n - o)
    changed.y[:, (o + 1):end] .= -1.0e3
    @test changed.y[:, 1:o] == d.y[:, 1:o]
    for h in 1:H
        a, b = (predict(m, x; horizon = h, plan = noisy) for x in (d, changed))
        @test a.values[1, o + h] === b.values[1, o + h]
        h > 1 && @test predict(m, d; horizon = h).values[1, o + h] !=
            predict(m, changed; horizon = h).values[1, o + h]
    end
    # The live path never receives later samples. It equals the rolling result.
    seen(x) = Experiment(
        x.y[:, 1:o], x.u[:, 1:o], x.Ts; id = "a", unames = x.unames,
        uunits = x.uunits, timestamps = x.timestamps[1:o]
    )
    live = forecast(m, seen(d), noisy; horizon = H)
    @test live.values[1, (o + 1):(o + H)] ==
        [predict(m, d; horizon = h, plan = noisy).values[1, o + h] for h in 1:H]
    @test live.initialization == o && live.valid == [falses(o); trues(H)]
    @test live.timestamps[end] ≈ d.timestamps[o + H] && isnothing(live.horizon)

    # The innovation at an origin uses the measured input, not its earlier plan.
    e = innovations(m, d)
    wrong = forecast(m, seen(d), noisy; horizon = 1).values[1, o + 1]
    @test wrong ≈ 0.4y[o] + 0.2y[o - 1] * u[1, o] + 0.5 * (u[2, o + 1] + 0.3) +
        0.15 * e[o] * u[2, o] + 0.1 * e[o - 1]

    # Revised issues for the same target stay with their own origin.
    static = Model(
        NARX([U(0)]; contemporaneous = [1]),
        Experiment(zeros(6), zeros(6), 1.0; id = "r"), [1.0]
    )
    rec = Experiment(zeros(6), zeros(6), 1.0; id = "r")
    revised = InputPlan([(origin = k, issued_at = k - 1.0, values = [10k + 1, 10k + 2]) for k in 0:5], 1.0; id = "r")
    @test predict(static, rec; plan = revised).values == [1 11 21 31 41 51]
    @test predict(static, rec; horizon = 2, plan = revised).values[:, 2:end] == [2 12 22 32 42]
end

@testset "Plans are explicit and complete" begin
    d = Experiment(zeros(10), collect(1.0:10), 1.0; id = "p", uunits = "V")
    m = Model(NARX([U(1)]), d, [1.0])
    ok = plan_for(d, 1:10, 2)
    @test predict(m, d; horizon = 3, plan = ok).values[1, 4:end] == 3:9
    bad(p; kw...) = @test_throws ArgumentError predict(m, d; horizon = 3, plan = p, kw...)
    bad(plan_for(d, [1:4; 6:10], 2))                              # missing origin
    bad(plan_for(d, 1:10, 1))                                     # missing lead
    bad(plan_for(d, 1:10, 2; early = -0.1))                         # issued late
    other(; id = "p", Ts = 1.0, unames = nothing, uunits = "V") =
        InputPlan(issues_for(d, 1:10, 2; value = (i, k) -> 1.0), Ts; id, unames, uunits)
    @test predict(m, d; horizon = 3, plan = other()).status === :ok
    bad(other(id = "q")); bad(other(Ts = 0.5)); bad(other(unames = :x)); bad(other(uunits = "A"))
    @test_throws ArgumentError plan_for(d, [1, 1], 2)
    @test_throws ArgumentError plan_for(d, 1:2, 2; value = (i, k) -> NaN)
    @test_throws ArgumentError plan_for(d, 1:2, 2; source = :measured)
    @test_throws DimensionMismatch InputPlan(
        [
            (origin = 1, issued_at = 0.0, values = zeros(2, 2)),
            (origin = 2, issued_at = 1.0, values = zeros(1, 2)),
        ], 1.0; id = "p"
    )
    @test_throws UndefKeywordError InputPlan(vec(d.u), 1.0; id = "p")
    # Missing entries are allowed only where the equation does not need them.
    partial = plan_for(d, 1:10, 2; value = (i, k) -> isodd(k) ? missing : 1.0)
    bad(partial)
    @test predict(Model(NARX([U(3)]), d, [1.0]), d; horizon = 3, plan = partial).status === :ok

    # A complete schedule needs an explicit declaration of when it was fixed.
    schedule = InputPlan(d.u, 1.0; id = "p", uunits = "V", issued_at = 0.0)
    s = predict(m, d; horizon = 3, plan = schedule)
    @test s.values[1, 4:end] == 3:9 && s.availability == [:scheduled]
    bad(InputPlan(d.u, 1.0; id = "p", uunits = "V", issued_at = 0.5))
    @test predict(
        m, d; horizon = 3, first_origin = 2,
        plan = InputPlan(d.u, 1.0; id = "p", uunits = "V", issued_at = 0.5)
    ).initialization == 4
    bad(InputPlan(d.u[:, 1:6], 1.0; id = "p", uunits = "V", issued_at = -Inf))
    @test_throws ArgumentError predict(m, d; horizon = 3, first_origin = 2)  # replay keeps its window

    # No plan is needed when every input is already observed at the origin.
    lagged = Model(NARX([Y(1), U(3)]), d, [0.5, 1.0])
    f = forecast(lagged, d; horizon = 3)
    @test f.input_leads == [0] && f.values[1, 11:13] == [8.0, 13.0, 16.5]
    @test_throws ArgumentError forecast(lagged, d; horizon = 4)
    @test_throws ArgumentError forecast(lagged, d; horizon = 0)
    auto = Experiment([1.0, 2.0], 1.0)
    @test forecast(Model(NARX([Y(1)]), auto, [2.0]), auto; horizon = 2).values[1, 3:4] == [4.0, 8.0]
end

@testset "Forecast precision, divergence and saved models" begin
    d = Experiment(Float32[1, 2, 3, 4, 5, 6], Float32[1, 1, 1, 1, 1, 1], 1.0; id = "f")
    m = Model(NARX([Y(1), U(1)]), d, Float32[3, 1])
    plan = InputPlan(d.u, 1.0; id = "f", issued_at = 0.0)
    f = predict(m, d; horizon = 2, plan)
    @test eltype(f.values) === Float32 && isequal(f.values, predict(m, d; horizon = 2).values)
    @test eltype(predict(m, d; horizon = 2, plan = InputPlan(Float64.(d.u), 1.0; id = "f", issued_at = 0.0)).values) === Float64
    g = predict(m, d; horizon = 2, plan, limit = 20)
    r = predict(m, d; horizon = 2, limit = 20)
    @test g.status === :diverged && :limit_exceeded in g.warnings
    @test (g.first_invalid, g.failed_step) == (r.first_invalid, r.failed_step)
    q = forecast(m, d, plan_for(d, 6:6, 3; value = (i, k) -> 1.0f0); horizon = 4, limit = 200)
    @test q.first_invalid == q.failed_step == 10 && q.values[1, 7:9] == [19, 58, 175]
    mktempdir() do dir
        path = joinpath(dir, "m.toml")
        save_model(path, m)
        back = load_model(path)
        @test isequal(predict(back, d; horizon = 2, plan).values, f.values)
        @test input_requirements(back; horizon = 3) == input_requirements(m; horizon = 3)
    end
end

@testset "Tuning keeps the evidence behind each score" begin
    function rec(i)
        u = sin.(1.7 .* (1:30) .+ i)
        Experiment([0.0; 2 .* u[1:(end - 1)]], u, 1.0; id = "t$i")
    end
    ds = rec.(1:3)
    c = [(NARX([U(1)]), LeastSquares()), (NARX([U(2)]), LeastSquares())]
    replay = tune(c, ds; objective = :horizon, horizon = 2)
    s = first(first(replay.history[1].folds).scores)
    @test s.mode === :replay && s.evidence === :record && s.availability == [:measured]
    @test s.input_leads == [1] && s.warnings == [:measured_inputs]
    @test s.n == s.nfinite == 27 && isnothing(s.failed_step)
    fold = first(replay.history[1].folds)
    @test isempty(fold.warnings) && fold.trajectory_warnings == [:measured_inputs]
    @test replay.history[1].trajectory_warnings == [:measured_inputs]
    @test isempty(replay.history[2].trajectory_warnings)
    plans = [plan_for(d, 2:28, 1) for d in ds]
    strict = tune(c, ds; objective = :horizon, horizon = 2, plans)
    @test strict.history[1].loss ≈ replay.history[1].loss atol = 1.0e-12
    @test first(first(strict.history[1].folds).scores).mode === :forecast
    @test_throws ArgumentError tune(c, ds; objective = :horizon, horizon = 2, plans = plans[1:2])
    @test_throws ArgumentError tune(c, ds; objective = :simulation, plans)
    @test_throws ArgumentError tune(c, ds; objective = :horizon, horizon = 2, plans = [plans; plans[1]])

    # Chronological folds re-index both kinds of plan without borrowing rows.
    d = ds[1]
    kw = (; split = :chronological, cutoffs = [12, 20], objective = :horizon, horizon = 2)
    base = tune(c, d; kw...)
    for p in (plans[1], InputPlan(d.u, 1.0; id = d.id, issued_at = -Inf))
        t = tune(c, d; kw..., plans = p)
        @test [h.loss for h in t.history] ≈ [h.loss for h in base.history] atol = 1.0e-12
        @test t.history[1].folds[2].scores[1].evidence === :plan
    end
end

@testset "Scorecard states what each number means" begin
    function rec(i, n)
        rng = Xoshiro(50 + i); u = randn(rng, n); y = zeros(n)
        for k in 3:n
            y[k] = 0.5y[k - 1] + u[k - 1] + 0.3u[k - 2]^2
        end
        Experiment(y .+ 0.01 .* randn(rng, n), u, 0.1; id = "s$i", yunits = "mm")
    end
    ds = [rec(1, 60), rec(2, 45), rec(3, 33)]
    m = fit(NARX([Y(1), U(1), U(2)^2]), ds[1])
    small = fit(NARX([Y(1), U(1)]), ds[1])
    rows = scorecard(["full" => m, "linear" => small], ds[2:3]; horizons = (1, 5))
    @test isconcretetype(eltype(rows)) && length(rows) == 2 * 2 * 3
    @test all(r -> r.first_target == 7 && r.excluded == 6, rows)
    @test [r.n for r in rows if r.model == "full" && r.record == "s2"] == [39, 39, 39]
    @test [r.last_target for r in rows if r.record == "s3"] == fill(33, 6)
    for r in rows
        model = r.model == "full" ? m : small
        d = r.record == "s2" ? ds[2] : ds[3]
        p = r.evaluation === :simulation ? simulate(model, d.u; history = prefix(d, 2)) :
            predict(model, d; horizon = r.horizon)
        s = only(metrics(p, d; start = 7))
        @test (r.rmse, r.mae, r.bias, r.fit, r.n) == (s.rmse, s.mae, s.bias, s.fit, s.n)
        @test r.unit == "mm" && r.output == "y1" && r.mode === :replay
        @test ismissing(r.horizon) == (r.evaluation === :simulation)
    end
    plans = [InputPlan(d.u, d.Ts; id = d.id, issued_at = -Inf) for d in ds[2:3]]
    both = scorecard(m, ds[2:3]; horizons = (1, 5), plans, align = :origins)
    @test length(both) == 2 * 2 * 2 && all(r -> r.evaluation === :prediction, both)
    for id in ("s2", "s3"), h in (1, 5)
        pair = filter(r -> r.record == id && r.horizon == h, both)
        @test [r.mode for r in pair] == [:replay, :forecast]
        @test pair[1].rmse ≈ pair[2].rmse && pair[1].first_target == 2 + h
    end
    @test allequal(r.n for r in both if r.record == "s2")
    boom = Model(NARX([Y(1)^2, U(1)]), ds[1], [50.0, 1.0])
    failed = scorecard(["bad" => boom, "good" => small], ds[2])
    @test any(
        r -> r.model == "bad" && r.status === :diverged && r.rmse == Inf &&
            r.nfinite < r.n && !isnothing(r.first_invalid), failed
    )
    @test length(failed) == 4
    @test_throws ArgumentError scorecard(m, ds; horizons = (1, 40))     # names a short trial
    @test_throws ArgumentError scorecard(["a" => m, "a" => small], ds)
    @test_throws ArgumentError scorecard(m, ds; align = :origins, simulation = true)
    @test_throws ArgumentError scorecard(m, ds; horizons = ())
    # Blocks around a missing interval stay separate trials with their own masks.
    y = vec(ds[1].y); y[30] = NaN
    blocks = split_gaps(y, ds[1].u, 0.1; id = "gap", yunits = "mm").records
    @test [r.n for r in scorecard(m, blocks; horizons = 3, simulation = false)] == [29 - 4, 30 - 4]
end

@testset "Random equations against a truncated-record oracle" begin
    # The oracle builds a new record that physically ends at the origin, appends
    # the issued inputs and simulates. It shares no forecasting code.
    rng = Xoshiro(2026)
    pool = [
        Y(1, 1), Y(2, 2), Y(1, 2) * U(1, 1), U(0, 2), U(2, 1)^2, U(3, 2) * Y(1, 1),
        basis(:sat, tanh, U(1, 2) * Y(2, 1)), constant(),
    ]
    for case in 1:25
        n, h = rand(rng, 14:22), rand(rng, 1:5)
        lists = [pool[randperm(rng, length(pool))[1:rand(rng, 1:4)]] for _ in 1:2]
        d = Experiment(
            randn(rng, 2, n), randn(rng, 2, n), 0.1; id = "c$case",
            timestamps = 5.0e3 .+ 0.1 .* (0:(n - 1)), atol = 1.0e-6
        )
        m = Model(
            NARX(lists; contemporaneous = [2], warmup = rand(rng, 0:4)), d,
            [0.3 .* randn(rng, length(l)) for l in lists]
        )
        w = m.warmup
        issued = Dict(o => randn(rng, 2, h) for o in w:(n - h))
        at(o) = o == 0 ? d.timestamps[1] - 0.1 : d.timestamps[o]
        plan = InputPlan(
            [(origin = o, issued_at = at(o), values = issued[o]) for o in w:(n - h)],
            0.1; id = d.id
        )
        p = predict(m, d; horizon = h, plan)
        for o in max(w, 1):(n - h)
            past = Experiment(d.y[:, 1:o], d.u[:, 1:o], 0.1; id = d.id, timestamps = d.timestamps[1:o], atol = 1.0e-6)
            path = simulate(m, [past.u issued[o]]; history = prefix(past, o))
            @test p.values[:, o + h] ≈ path.values[:, o + h] atol = 1.0e-12
        end
    end
end

@testset "Issue times on coarse and jittered clocks" begin
    # Near the resolution of the clock, a plan one sample late is still late.
    for (t0, Ts) in ((1.7e9, 1.0e-6), (1.7e9, 1.0e-3), (8.0e15, 1.0), (0.0, 0.1))
        t = t0 .+ Ts .* (0:5)
        d = Experiment(zeros(6), collect(1.0:6), Ts; id = "a", timestamps = t)
        m = Model(NARX([U(0)]; contemporaneous = [1]), d, [1.0])
        plan(late) = InputPlan([(origin = o, issued_at = t[o + late], values = [0.5]) for o in 1:(6 - late)], Ts; id = "a")
        @test predict(m, d; plan = plan(0), first_origin = 1).status === :ok
        @test_throws ArgumentError predict(m, d; plan = plan(1), first_origin = 1)
    end
    # Chronological folds judge the measured clock, exactly as predict does.
    rng = Xoshiro(5)
    n, u = 40, randn(rng, 40)
    stamps(shift) = [k - 1 + shift(k) for k in 1:n]
    rec(t) = Experiment([0.0; u[1:(end - 1)]], u, 1.0; id = "j", timestamps = t, atol = 0.05)
    c = [(NARX([U(1)]), LeastSquares())]
    kw = (; split = :chronological, cutoffs = [20], objective = :horizon, horizon = 2)
    m = Model(NARX([U(1)]), rec(stamps(k -> 0.0)), [1.0])
    jitter = rec(stamps(k -> k == 1 ? 0.0 : 0.01 * (-1)^k))
    good = InputPlan([(origin = o, issued_at = jitter.timestamps[o], values = [u[o + 1]]) for o in 1:(n - 1)], 1.0; id = "j")
    @test predict(m, jitter; horizon = 2, plan = good).status === :ok
    @test tune(c, jitter; kw..., plans = good).best == 1
    early = rec(stamps(k -> k > 20 ? -0.04 : 0.0))
    late = InputPlan([(origin = o, issued_at = o - 1.0, values = [u[o + 1]]) for o in 1:(n - 1)], 1.0; id = "j")
    @test_throws ArgumentError predict(m, early; horizon = 2, plan = late)
    message = try
        tune(c, early; kw..., plans = late); ""
    catch err
        sprint(showerror, err)
    end
    @test occursin("origin 21 ", message)   # index in the user's record
end

@testset "Scorecard rows depend on their own targets only" begin
    n = 30
    u = fill(1.0, n); u[2] = -1.0
    d = Experiment([0.0; log.(abs.(u[1:(end - 1)]))], u, 1.0; id = "s")
    m = Model(NARX([basis(:log, log, U(1))]), d, [1.0])
    rows = scorecard(
        m, d; horizons = (1, 5), simulation = false,
        plans = InputPlan(d.u, 1.0; id = "s", issued_at = -Inf)
    )
    # The bad sample lies before every one-step origin. The five-step path from
    # origin 1 passes through it and fails with either source of inputs.
    @test all(r -> r.status === :ok && r.rmse == 0.0 && r.nfinite == r.n, rows[1:2])
    @test all(r -> r.status === :diverged && r.rmse == Inf && r.first_invalid == 6, rows[3:4])
    u2 = fill(1.0, n); u2[29] = -1.0
    e = Experiment(zeros(n), u2, 1.0; id = "e")
    rows = scorecard(m, e; horizons = (1, 5), align = :origins)
    @test rows[1].last_target == 26 && rows[1].status === :ok && rows[1].rmse == 0.0
    @test rows[2].last_target == 30 && rows[2].status === :diverged && rows[2].rmse == Inf
    @test unique(r.model for r in scorecard((a = m, b = m), d; simulation = false)) == ["a", "b"]
end

@testset "Loosely typed plans and display" begin
    @test_throws ArgumentError InputPlan([], 1.0; id = "x")
    @test_throws ArgumentError InputPlan(Any[1.0, "a"], 1.0; id = "x", issued_at = 0.0)
    d = Experiment(zeros(4), [1.0, 2.0, 3.0, 4.0], 1.0; id = "x")
    m = Model(NARX([U(1)]), d, [1.0])
    issues = Any[(origin = o, issued_at = o - 1.0, values = Any[7.0]) for o in 1:3]
    @test predict(m, d; horizon = 2, plan = InputPlan(issues, 1.0; id = "x")).values[1, 3:4] == [7.0, 7.0]
    @test InputPlan(Any[1, 2, 3, 4], 1.0; id = "x", issued_at = -Inf).fixed
    text(x) = sprint(show, MIME"text/plain"(), x)
    @test occursin("1 forecast origin", text(InputPlan(issues[1:1], 1.0; id = "x")))
    @test occursin("needs no input after the forecast origin", text(predict(m, d)))
    @test occursin("reads the recorded inputs up to 1 sample after the origin, so it is a replay", text(predict(m, d; horizon = 2)))
    @test occursin("reads the input plan up to 1 sample after the origin", text(predict(m, d; horizon = 2, plan = InputPlan(issues, 1.0; id = "x"))))
    auto = Experiment([1.0, 2.0], 1.0; id = "z")
    @test occursin("needs no input after the start", text(forecast(Model(NARX([Y(1)]), auto, [1.0]), auto; horizon = 1)))
    @test occursin("no inputs", text(InputPlan(zeros(0, 2), 1.0; id = "z", issued_at = 0.0)))
    failed = text(predict(Model(NARX([Y(1)]), auto, [1.0]), auto; limit = 0.5))
    @test occursin("diverged", failed) && occursin("first invalid sample 2", failed)
end
