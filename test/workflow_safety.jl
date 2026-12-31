using Test, LinearAlgebra, NonlinearIdentification

@testset "Clock rounding never admits a half-sample ambiguity" begin
    epoch = 1.7e9
    dt = 4eps(epoch)
    grid = epoch .+ (0:5) .* dt
    y = collect(1.0:6.0)
    d = Experiment(y, dt; timestamps = grid)
    p = predict(Model(NARX([Y(1)]), d, [1.0]), d)
    for sign in (-1, 1)
        # Exact binary offsets distinguish a bad step from cumulative drift.
        offset = sign * dt / 2
        jump = grid .+ [0, 0, offset, offset, offset, offset]
        drift = grid .+ [0, offset / 2, offset, offset, offset, offset]
        for (t, reason) in ((jump, :irregular_step), (drift, :clock_drift))
            @test_throws ArgumentError Experiment(y, dt; timestamps = t)
            a = split_gaps(y, nothing, dt; timestamps = t)
            @test a.ranges == [1:2, 3:6]
            @test a.breaks == [(index = 3, reason = reason)]
            @test isempty(a.dropped)
        end
        shifted = Experiment(y, dt; timestamps = grid .+ offset)
        @test_throws ArgumentError metrics(p, shifted)
        nearby = Experiment(y, dt; timestamps = grid .+ offset / 2)
        @test only(metrics(p, nearby)).rmse == 1
    end
    # Retain exact matches at a user-specified sub-half-period tolerance.
    @test length(Experiment(y, 1.0; timestamps = [0, 1.125, 2, 3, 4, 5], atol = 0.125)) == 6

    # Converting these integers to Float64 would turn the last step from 3 to 2.
    ticks = Int64(2)^53 .+ [0, 2, 5]
    @test_throws ArgumentError Experiment(y[1:3], 2.0; timestamps = ticks)
    @test_throws ArgumentError split_gaps(y[1:3], nothing, 2.0; timestamps = ticks)
    @test split_gaps(y[1:3], nothing, 2.0; timestamps = ticks .- first(ticks)).ranges == [1:2, 3:3]
end

include("support/pump_workflow.jl")

@testset "Interrupted pump runs from the raw log through reload" begin
    demo = mktempdir() do dir
        redirect_stdout(() -> FieldWorkflow.study(dir), devnull)
    end
    raw, data, result = demo.raw, demo.data, demo.result
    a, cv = data.audit, result.comparison
    # Expected raw data rows, independent of split_gaps and fragment IDs.
    ranges = [
        2:12, 14:33, 37:72, 74:84, 86:105, 107:144, 146:156, 158:216,
        218:228, 230:288, 290:300, 302:330, 331:360, 362:372, 374:402, 403:432,
    ]
    groups = [:C, :C, :C, :A, :A, :A, :B, :B, :A, :A, :C, :C, :C, :B, :B, :B]
    dev, held = findall(!=(:C), groups), findall(==(:C), groups)
    @test a.ranges == ranges && data.groups == groups
    @test a.breaks == [(index = k, reason = :irregular_step) for k in (331, 403)]
    @test [r.index for r in a.dropped if r.reason == :short_segment] == [35]
    @test sort([reduce(vcat, ranges); getproperty.(a.dropped, :index)]) == collect(1:432)
    @test all(==(:unavailable), data.status[1:72:end])
    @test all(==(:stale), data.status[13:72:end])
    @test data.source[14:72:end] == collect(13:72:432)
    @test all(i -> data.source[i] == i, (331, 403))
    @test all(i -> all(==(a.groups[i]), raw.run[ranges[i]]), eachindex(ranges))
    @test findall(p -> p.held_out, result.partition) == held
    @test result.status === :scored && cv.chosen === :dynamic
    @test cv.horizon == cv.warmup == 2 && cv.scales == [1.0, 0.2]
    @test demo.report.nrows == 249 && demo.report.rank == demo.report.nterms == 5

    @testset "Manual grouping, independent training moments and physical least squares" begin
        c = [constant(), U(1, 1), U(1, 2)]
        choices = (linear = NARX(c), dynamic = NARX([c; U(2, 1); U(1, 1)^2]))
        manual = compare_direct(
            choices, a.records[dev]; groups = groups[dev], horizon = 2,
            scales = (1.0, 0.2), preprocess = :standardize, margin = 0.02
        )
        @test manual.summary == cv.summary
        @test isequal(scorecard(:dynamic => manual.model, a.records[held]), result.scores)
        @test equation(manual.model) == equation(demo.model)

        # Both candidates use the longer history. At target k the last
        # received inlet is from k-3. Restarts at 331 and 403 are too early
        # to serve as origins, but their instantaneous samples enter scaling.
        targets(i) = ranges[i][4:end]
        obs(k) = hcat(raw.pressure[k], raw.flow[k])
        function design(k, p)
            x = raw.drive[k .- 2]
            hcat(ones(length(k)), x, raw.inlet[k .- 3], raw.drive[k .- 3], x .^ 2)[:, 1:p]
        end
        rms(v) = sqrt(sum(abs2, v) / length(v))
        function check_scaling(s, indices)
            k = reduce(vcat, ranges[indices])
            source = [j in (331, 403) ? j : j - 1 for j in k]
            x = hcat(raw.drive[k], raw.inlet[source], obs(k))
            centers = [sum(v) / length(v) for v in eachcol(x)]
            scales = [rms(v .- mu) for (v, mu) in zip(eachcol(x), centers)]
            @test [s.ucenter; s.ycenter] ≈ centers rtol = 1.0e-13
            @test [s.uscale; s.yscale] ≈ scales rtol = 1.0e-13
        end
        check_scaling(cv.model.scaling, dev)
        # Intercept and linear drive keep the raw and centered square in
        # the same span. Allow for QR roundoff on uncentered pressure data.
        for (p, name) in ((3, :linear), (5, :dynamic))
            folds = cv.history[name].folds
            @test length(folds) == 2
            for (f, g) in zip(folds, (:A, :B))
                train = filter(i -> groups[i] != g, dev)
                val = findall(==(g), groups)
                @test f.train_ids == [a.records[i].id for i in train]
                @test f.validation_ids == [a.records[i].id for i in val]
                check_scaling(f.scaling, train)
                k = reduce(vcat, targets.(train))
                coef = design(k, p) \ obs(k)
                losses = map(val) do i
                    k = targets(i)
                    e = design(k, p) * coef - obs(k)
                    (rms(e[:, 1]) + rms(e[:, 2]) / 0.2) / 2
                end
                @test [s.loss for s in f.scores] ≈ losses atol = 2.0e-10
                @test f.loss ≈ sum(losses) / length(val) atol = 2.0e-10
            end
        end
        k = reduce(vcat, targets.(dev))
        coef = design(k, 5) \ obs(k)
        @test length(demo.rows) == 2 * length(held)
        @test sum(r.row.n for r in demo.rows if r.row.output == "flow") == 119
        for (i, pair) in zip(held, Iterators.partition(demo.rows, 2))
            t = targets(i)
            estimated = design(t, 5) * coef
            d = a.records[i]
            @test predict(demo.model, d).values[:, 4:end] ≈ estimated' atol = 2.0e-10 rtol = 0
            for (j, r) in enumerate(pair)
                @test r.targets == t && r.row.n == r.row.nfinite == length(t)
                @test r.row.input_leads == [0, 0] && r.row.first_target == 4
                @test r.row.unit == ("kPa", "L/min")[j]
                @test r.row.rmse ≈ rms(estimated[:, j] - obs(t)[:, j]) atol = 2.0e-10
                @test r.baseline ≈ rms(obs(t .- 2)[:, j] - obs(t)[:, j]) atol = 1.0e-12
            end
        end
    end

    @testset "Rebuild fragments after changing only the held rig" begin
        edited = deepcopy(raw)
        edited.pressure[1:72] .+= 10
        edited.flow[1:72] .-= 1
        edited.drive[289:360] .+= 3
        edited.inlet[289:360] .-= 4
        edited.ready[312] += 1 # An extra outage changes the number of held fragments.
        changed = FieldWorkflow.identify(FieldWorkflow.prepare(edited)).result
        @test length(changed.partition) == length(result.partition) + 1
        @test filter(p -> !p.held_out, changed.partition) == result.partition[dev]
        @test changed.scores[1].rmse > 9 && changed.scores[2].rmse > 0.9
        @test changed.scores[end].rmse > 1
        other = changed.comparison
        @test other.summary == cv.summary && other.tie_tolerance == cv.tie_tolerance
        @test equation(other.model) == equation(cv.model)
        for name in keys(cv.history)
            for (f, g) in zip(cv.history[name].folds, other.history[name].folds)
                @test f.coefficients == g.coefficients && isequal(f.scores, g.scores)
                @test f.scaling.ucenter == g.scaling.ucenter && f.scaling.uscale == g.scaling.uscale
                @test f.scaling.ycenter == g.scaling.ycenter && f.scaling.yscale == g.scaling.yscale
            end
        end
    end

    @testset "A measured packet can be unavailable at its acquisition time" begin
        later = deepcopy(raw)
        later.inlet[20] += 10 # Acquired at this origin, delivered before the next.
        later.pressure[21:33] .+= 100
        revised = FieldWorkflow.prepare(later)
        d, e = a.records[2], revised.audit.records[2]
        o = 20 - first(ranges[2]) + 1
        @test raw.t[20] < raw.ready[20] < raw.t[21]
        @test data.source[20:21] == [19, 20]
        at(d, i) = forecast(demo.model, d; origin = i).values
        @test at(d, o) == at(e, o) == predict(demo.model, e).values[:, o + 2]
        @test at(d, o + 1) != at(e, o + 1)
        @test forecast(demo.model, d.y[:, (o - 1):o], d.u[:, (o - 1):o]).values == at(d, o)
    end

    @testset "Reject ambiguous selectors, unit changes and split runs" begin
        # A second surviving run on rig C must not conceal a lost acquisition.
        lost = deepcopy(raw)
        lost.pressure[1:72] .= NaN
        @test_throws ErrorException FieldWorkflow.prepare(lost)
        mistaken = deepcopy(raw)
        mistaken.run[34] = "unknown" # A row that would otherwise be dropped.
        @test_throws ErrorException FieldWorkflow.prepare(mistaken)
        mistaken.run[34] = "A1"
        @test_throws ErrorException FieldWorkflow.prepare(mistaken)
        mktempdir() do dir
            path = joinpath(dir, "invalid.tsv")
            write(path, replace(FieldWorkflow.header, "flow_mL_s" => "flow_L_min"))
            @test_throws ErrorException FieldWorkflow.read_log(path)
        end
        spec = (line = NARX([constant(), U(1, 1)]),)
        assess(; kw...) = assess_direct(spec, a; groups, holdout = :C, horizon = 2, kw...)
        @test_throws ArgumentError assess()
        for bad in ("10", ('1', '0'), [true, true], [1, missing], [1 2], Set([1.0, 2.0]), [1.0, Inf])
            @test_throws ArgumentError assess(; scales = bad)
        end
        @test assess(; scales = (s for s in (1.0, 0.2))).comparison.scales == [1.0, 0.2]
        @test_throws ArgumentError assess(; scales = [1.0, 0.2], holdout = [:A :C])
        @test_throws ArgumentError assess(; scales = [1.0, 0.2], groups = reshape(groups, :, 1))
        badgroups = copy(groups)
        badgroups[2] = :A
        @test_throws ArgumentError assess(; scales = [1.0, 0.2], groups = badgroups)
        for term in (U(1, 3), Y(1, 3), U(0, 2)^2)
            bad = (bad = NARX([term]; contemporaneous = [2]),)
            @test_throws ArgumentError assess_direct(bad, a; groups, holdout = :C, horizon = 2, scales = [1.0, 0.2])
        end
        for key in (:uunits, :yunits, :unames, :ynames)
            mismatch = deepcopy(first(a.records))
            reverse!(getproperty(mismatch, key))
            @test_throws ArgumentError predict(demo.model, mismatch)
        end
    end
end

@testset "Shared validation requires ordered candidates, group labels and physical scales" begin
    u = repeat([-1.0, 1.0], 10)
    y = 1 .+ 0.1 .* circshift(u, 1)
    ds = [Experiment(vcat(y', 100 .* y'), u, 1.0; id = i, yunits = ("m", "N")) for i in 1:4]
    candidates = (fixed = NARX([constant()]), line = NARX([constant(), U(1)]))
    opts = [(s, LeastSquares()) for s in values(candidates)]
    scales = [1.0, 100.0]
    groups = [:A, :A, :B, :B]
    direct(; kw...) = compare_direct(candidates, ds; horizon = 1, scales, groups, kw...)
    rolling(; kw...) = tune(opts, ds; objective = :prediction, scales, groups, kw...)
    # Check before Float64 conversion, including a real-looking numeric string.
    for bad in (
            nothing, "10", ('1', '0'), [true, true], [1, missing], [1 2], Set(scales),
            [1.0, NaN], (1, -2), [1.0, Inf], 1.0, Iterators.countfrom(1),
        )
        @test_throws ArgumentError direct(; scales = bad)
        @test_throws ArgumentError rolling(; scales = bad)
    end
    by_id = Dict(d.id => g for (d, g) in zip(ds, groups))
    # Iterating this dictionary yields four distinct pairs, leaking both rigs.
    for bad in (
            by_id, collect(by_id), Set(1:4), Any[true, true, 1, :B], [:A, :A, nothing, :B], ["", "A", "B", "B"],
            ["A", " A", "B", "B"], Any[:A, "A", :B, :B], [1.0, NaN, 2.0, 2.0],
        )
        @test_throws ArgumentError direct(; groups = bad)
        @test_throws ArgumentError rolling(; groups = bad)
    end
    for bad in (
            Set(opts), reshape(opts, 1, 2), Iterators.repeated(opts[1]), [(:bad, LeastSquares())],
            [(candidates.line, :unknown)],
        )
        @test_throws ArgumentError tune(bad, ds; scales, groups)
    end
    for h in (true, typemax(Int), typemax(UInt))
        @test_throws ArgumentError tune(opts, ds; scales, groups, objective = :horizon, horizon = h)
    end
    @test_throws ArgumentError rolling(; warmup = true)
    @test_throws ArgumentError direct(; warmup = typemax(UInt))
    low = tune(
        (o for o in opts), ds; objective = :prediction, groups = (by_id[d.id] for d in ds),
        scales = (s for s in scales)
    )
    high = direct(; scales = (1, 100))
    @test low.best == 2 && high.chosen === :line
    @test low.scales == high.scales == scales
    @test [x.loss for x in low.history] ≈ [x.loss for x in high.summary] atol = 1.0e-13
    @test [f.validation for f in low.folds] == [[1, 2], [3, 4]]

    named = [
        Experiment(d.y, d.u, d.Ts; id = "run$i", ynames = (:travel, :force), yunits = d.yunits)
            for (i, d) in enumerate(ds)
    ]
    roster = (run1 = :A, run2 = :A, run3 = :B, run4 = :B)
    units = (travel = 1.0, force = 100.0)
    @test_throws ArgumentError compare_direct(candidates, Set(named); horizon = 1, scales, groups)
    @test_throws ArgumentError tune(opts, named; scales, groups = (run4 = :B, run2 = :A, run3 = :B, run1 = :A))
    @test_throws ArgumentError compare_direct(candidates, named; horizon = 1, groups, scales = (force = 100.0, travel = 1.0))
    ordered = tune((fixed = opts[1], line = opts[2]), named; objective = :prediction, groups = roster, scales = units)
    @test ordered.folds == low.folds && ordered.scales == low.scales
    @test [h.loss for h in ordered.history] == [h.loss for h in low.history]

    # Convert m to mm and N to kN, including the fixed physical loss scales.
    converted = [
        Experiment(
            d.y .* [1000.0, 0.001], d.u, d.Ts; id = d.id, ynames = d.ynames,
            yunits = ("mm", "kN")
        ) for d in named
    ]
    changed = compare_direct(candidates, converted; horizon = 1, groups = roster, scales = (travel = 1000.0, force = 0.1))
    @test changed.chosen == high.chosen
    @test [r.loss for r in changed.summary] ≈ [r.loss for r in high.summary] atol = 1.0e-13
end

@testset "Training weights, validation weights and gaps are separate decisions" begin
    y = [fill(1.0, 5); NaN; fill(9.0, 9); fill(6.0, 7); fill(18.0, 12); fill(20.0, 6)]
    runs = [fill(:A, 15);fill(:B, 7);fill(:C, 12);fill(:D, 6)]
    a = split_gaps(y, nothing, 1.0; runs, yunits = "V")
    @test a.ranges == [1:5, 7:15, 16:22, 23:34, 35:40]
    levels, counts = [1.0, 9.0, 6.0, 18.0], [4, 8, 6, 11]
    spec = NARX([constant()]; warmup = 1)
    dev = a.records[1:4]
    groups = a.groups[1:4]
    folds = ([1, 2], [3], [4])
    for weighting in (:rows, :records)
        w = weighting === :rows ? counts : ones(4)
        avg(ix) = dot(w[ix], levels[ix]) / sum(w[ix])
        expected = map(folds) do val
            coef = avg(setdiff(1:4, val))
            sum(abs.(levels[val] .- coef)) / length(val)
        end
        loss = sum(expected) / 3
        r = assess_direct((; spec), a; holdout = :D, horizon = 1, preprocess = :none, weighting)
        cv = r.comparison
        low = tune([(spec, LeastSquares())], dev; objective = :prediction, groups, weighting, scales = 1.0)
        @test r.status === :scored && cv.weighting == low.weighting == weighting
        @test only(cv.summary).loss ≈ loss
        @test only(low.history).loss ≈ loss
        @test only(only(cv.model.model.equations).coefficients) ≈ avg(1:4)
        @test only(r.scores).rmse ≈ abs(20 - avg(1:4))
        for (f, g, val, err) in zip(cv.history.spec.folds, only(low.history).folds, folds, expected)
            @test f.validation_ids == g.validation_ids == [dev[i].id for i in val]
            @test f.loss ≈ err
            @test g.loss ≈ err
            @test [s.n for s in f.scores] == counts[val]
            @test only(only(f.coefficients)) ≈ avg(setdiff(1:4, val))
        end
    end
    # design_report describes the unweighted rows, even if a separate fit
    # gives a short fragment the same total weight as a long one.
    d = design_report(spec, dev; horizon = 1, leverage = true, probe = last(a.records))
    @test d.nrows == sum(counts) && length(d.probes) == 5
    @test all(r -> r.leverage ≈ inv(sum(counts)), d.rows)
    @test all(r -> r.relative_residual < 1.0e-14, d.probes)
end

@testset "Representable mean losses and tie tolerances survive extreme output units" begin
    u = repeat([-1.0, 1.0], 10)
    y = 1 .+ 0.1 .* circshift(u, 1)
    ds = [Experiment(vcat(y', y'), u, 1.0; id = i) for i in 1:4]
    candidates = (fixed = NARX([constant()]), line = NARX([constant(), U(1)]))
    for scale in (1.0, 1.0e-308, 1.0e-310)
        cv = compare_direct(candidates, ds; horizon = 1, scales = fill(scale, 2))
        @test cv.chosen === cv.best === :line
        @test isfinite(cv.tie_tolerance) && !cv.summary[1].tied
        expected = 64eps() * 1.1 + sqrt(eps()) * (cv.summary[2].loss * scale)
        @test cv.tie_tolerance * scale ≈ expected rtol = 1.0e-13
    end
    # Each mean is representable although all three nested sums overflow.
    flat = [Experiment(ones(2, 20), zeros(20), 1.0; id = i) for i in 1:4]
    zero = NARX([U(1)])
    args = (; scales = fill(1.0e-308, 2), groups = [:A, :A, :B, :B])
    high = compare_direct((; zero), flat; horizon = 1, args...)
    low = tune([(zero, LeastSquares())], flat; objective = :prediction, args...)
    @test high.chosen === :zero && low.best == 1
    @test only(high.summary).loss ≈ 1.0e308
    @test only(low.history).loss ≈ 1.0e308
    @test all(f -> f.loss ≈ 1.0e308 && all(s -> s.loss ≈ 1.0e308, f.scores), high.history.zero.folds)
end

@testset "Stable channel and trial mappings across resamples" begin
    trials = [
        Experiment(
            fill(0.5i, 2, 7), 1.0; id = "run$i", ynames = (:travel, :force),
            yunits = ("m", "N")
        ) for i in 1:4
    ]
    candidates = (fixed = NARX([constant()]),)
    groups = (run1 = :A, run2 = :A, run3 = :B, run4 = :C)
    divisors = [1.0, 2.0]
    function draws(labels, scales)
        result = selection_stability(
            candidates, trials; horizon = 1, groups = labels,
            scales, draws = 5, seed = 123
        )
        [(r.status, r.chosen) for r in result.replicates]
    end
    baseline = draws([:A, :A, :B, :C], divisors)
    @test (:ok, :fixed) in baseline
    @test draws(groups, divisors) == baseline
    @test draws(groups, Iterators.Stateful(divisors)) == baseline
    @test_throws ArgumentError draws((run4 = :C, run1 = :A, run2 = :A, run3 = :B), divisors)
    @test_throws ArgumentError compare_direct(
        candidates, trials; horizon = 1, groups,
        scales = divisors, warmup = true
    )
end
