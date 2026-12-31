using Test, NonlinearIdentification

@testset "Reserve complete units before direct forecast selection" begin
    function trial(i)
        u = sin.((1:100) .* (0.13 + 0.01i))
        Experiment([0.0, 0.0, (3 .+ 2 .* u[1:(end - 2)])...], u, 0.1; id = i, yunits = "V")
    end
    ds = trial.(1:6)
    candidates = (memory = NARX([Y(1)]), driven = NARX([constant(), U(1)]))
    groups = [:A, :A, :B, :B, :C, :C]
    assess(xs; kw...) = assess_direct(candidates, xs; horizon = 2, groups, holdout = :C, kw...)
    result = assess(ds)
    cv = result.comparison
    @test result.status === :scored
    @test cv.chosen === :driven
    @test [p.record for p in result.partition if p.held_out] == ["5", "6"]
    @test [r.record for r in result.scores] == ["5", "6"]
    @test all(
        r -> r.model == "driven" && r.unit == "V" && r.n == 98 &&
            r.first_target == 3 && r.rmse < 1.0e-10, result.scores
    )
    @test cv.model.scaling.ycenter == fit_scaling(ds[1:4]).ycenter
    folds = cv.history.driven.folds
    @test [f.validation_ids for f in folds] == [["1", "2"], ["3", "4"]]
    @test [f.train_ids for f in folds] == [["3", "4"], ["1", "2"]]
    @test folds[1].scaling.ucenter == fit_scaling(ds[3:4]).ucenter

    # Reuse the same development recipe, with separate calibration records.
    normalized = assess_direct(
        candidates, ds; horizon = 2, groups = ["A", "A ", "B", "B", " C", "C"],
        holdout = "C "
    )
    @test normalized.partition == result.partition
    aliases = [ds[1:5];Experiment(ds[6].y, ds[6].u, 0.1; id = " 1 ", yunits = "V")]
    @test_throws ArgumentError assess(aliases)
    band = calibrate_runs(
        candidates, ds[1:4], trial.(7:15); horizon = 2,
        groups = groups[1:4], preprocess = :standardize
    )
    @test equation(band.selection.model) == equation(cv.model)
    @test first(cadence_report(band.selection.model, ds[5])).rmse ≈ result.scores[1].rmse atol = 1.0e-12
    @test !assess_run(band, ds[5]).failed

    # Perturb both channels of a held-out unit. Its measurements must affect
    # only the final scores, never the fit, tie tolerance or selection.
    altered = deepcopy(ds)
    altered[5].y .+= 50
    altered[6].u .+= 100
    changed = assess(altered)
    @test changed.comparison.summary == cv.summary
    @test changed.comparison.tie_tolerance == cv.tie_tolerance
    @test equation(changed.comparison.model) == equation(cv.model)
    @test changed.scores[1].rmse ≈ 50.0
    @test changed.scores[2].rmse ≈ 200.0
    failed = assess(altered; limit = 10)
    @test failed.status === :forecast_failed
    @test failed.scores[1].status === :ok
    @test failed.scores[2].rmse == Inf && failed.scores[2].nfinite == 0

    # A rejected development fit must skip scoring altogether.
    rejected = assess_direct(
        (memory = candidates.memory,), ds; horizon = 2,
        holdout = [5, 6], max_loss = 0.0
    )
    @test rejected.status === :not_selected && isnothing(rejected.scores)
    chronological = assess_direct(
        candidates, ds[1:2]; horizon = 2,
        split = :chronological, cutoffs = [40, 70], holdout = "2"
    )
    firstfold = first(chronological.comparison.history.driven.folds)
    @test only(firstfold.scaling.ycenter) ≈ sum(ds[1].y[1:40]) / 40
    @test only(chronological.scores).rmse < 1.0e-10

    for bad in ((), :unknown, (:C, :missing), [:C, "C"], (:A, :B, :C), missing)
        @test_throws ArgumentError assess_direct(candidates, ds; horizon = 2, groups, holdout = bad)
    end
    @test_throws ArgumentError assess([ds[1:5];ds[1]])
    @test_throws DimensionMismatch assess(ds[1:5])
    @test_throws ArgumentError assess_direct(
        candidates, ds; horizon = 2, holdout = :C,
        groups = [:A, :A, :B, missing, :C, :C]
    )
end

@testset "Grouped gap audit and physical multi-output parity" begin
    # Interleave two unseen acquisitions with the development runs. In each
    # acquisition a missing sample creates two fragments with distinct IDs.
    runs = repeat([:C, :A, :D, :B]; inner = 40)
    u = sin.(0.21 .* (1:160))
    delayed = [0.0, 0.0, u[1:(end - 2)]...]
    y = permutedims(hcat(3 .+ 2 .* delayed, 120 .- 30 .* delayed))
    for (i, run) in enumerate(runs)
        run in (:C, :D) && (y[:, i] .+= [1.25, -40.0])
    end
    y[1, 19:40:end] .= NaN
    meta = (; ynames = ["position", "force"], yunits = ["m", "N"])
    data = split_gaps(y, u, 0.1; runs, meta...)
    @test data.groups == [:C, :C, :A, :A, :D, :D, :B, :B]
    options = (offset = NARX([constant()]), affine = NARX([constant(), U(1)]))
    opts = (; horizon = 2, scales = [1.0, 100.0], preprocess = :none)
    result = assess_direct(options, data; holdout = (:C, :D), opts...)
    @test result.status === :scored
    @test result.comparison.chosen === :affine
    @test isnothing(result.comparison.model.scaling)
    dev, held = [3, 4, 7, 8], [1, 2, 5, 6]
    @test findall(p -> p.held_out, result.partition) == held
    manual = compare_direct(options, data.records[dev]; groups = data.groups[dev], opts...)
    @test manual.summary == result.comparison.summary
    @test equation(manual.model) == equation(result.comparison.model)
    @test isequal(result.scores, scorecard(:affine => manual.model, data.records[held]))
    @test [f.validation_ids for f in result.comparison.history.affine.folds] ==
        [[data.records[i].id for i in pair] for pair in ([3, 4], [7, 8])]
    @test length(result.scores) == 8
    for row in result.scores
        @test row.first_target == 3 && row.n == row.last_target - 2
        @test row.rmse ≈ (row.unit == "m" ? 1.25 : 40.0)
    end

    # Pool both acquisitions of the same machine. A split within either a
    # development or a held-out run would expose that run to fitting.
    machines = [:test, :test, :A, :A, :test, :test, :B, :B]
    pooled = assess_direct(options, data; groups = machines, holdout = :test, opts...)
    @test isequal(pooled.scores, result.scores)
    for i in (1, 3)
        labels = copy(machines)
        labels[i] = :other
        @test_throws ArgumentError assess_direct(options, data; groups = labels, holdout = :test, opts...)
    end
    @test_throws ArgumentError assess_direct(options, data; horizon = 2, holdout = :C)
    clocks = repeat(collect(0:39) ./ 10, 4)
    unlabelled = split_gaps(y, u, 0.1; timestamps = clocks, meta...)
    @test_throws ArgumentError assess_direct(options, unlabelled; holdout = first(unlabelled.records).id, opts...)
    explicit = assess_direct(options, unlabelled; groups = machines, holdout = :test, opts...)
    # Without run labels the pieces have other names. Everything else agrees.
    unnamed(rows) = [Base.structdiff(row, (; record = "")) for row in rows]
    @test isequal(unnamed(explicit.scores), unnamed(result.scores))
end

@testset "Detached gap metadata and failed assessments" begin
    spec = (linear = NARX([U(1)]),)
    audit = split_gaps(ones(60), ones(60), 1.0; runs = repeat([:A, :B, :C]; inner = 20))
    grouped(xs; kw...) = assess_direct(spec, xs; holdout = :C, horizon = 1, preprocess = :none, kw...)
    # Equal-sized fragments can swap partitions without any length mismatch.
    @test_throws ArgumentError grouped(merge(audit, (records = reverse(audit.records),)))
    @test_throws ArgumentError grouped(merge(audit, (ranges = [1:20, 10:29, 41:60],)))
    @test_throws ArgumentError grouped(merge(audit, (ranges = [1:20, 21:39, 41:60],)))
    @test_throws DimensionMismatch grouped(merge(audit, (ranges = audit.ranges[1:2],)))
    @test_throws ArgumentError grouped(audit; cutoffs = 10)
    @test_throws ArgumentError grouped(audit; split = :chronological, cutoffs = 10)
    @test grouped(audit; limit = 0.1).status === :not_selected

    # Failure at a boundary used only in the final development refit.
    boundary = Experiment(ones(50), [ones(23);-1.0;ones(26)], 1.0; id = :dev)
    short = Experiment([0.0], [0.0], 1.0; id = :held)
    root = NARX([basis(:root, sqrt, U(1))])
    chrono(cuts) = assess_direct(
        (; root), [boundary, short]; holdout = :held, horizon = 3,
        split = :chronological, cutoffs = cuts, preprocess = :none
    )
    @test_throws ArgumentError chrono([12 25])
    @test_throws ArgumentError chrono(50)
    result = chrono(25)
    @test result.status === :refit_failed && isnothing(result.scores)
    @test result.comparison.chosen === :root
    @test result.comparison.refit_failure.reason === :undefined_term

    # A finite prediction and observation can have unrepresentable error.
    extreme = Experiment(fill(-1.5e308, 20), fill(1.5e308, 20), 1.0; id = :C)
    failed = grouped([audit.records[1:2];extreme])
    @test failed.status === :forecast_failed
    row = only(failed.scores)
    @test row.status === :ok && row.nfinite == row.n && isinf(row.rmse)
end

@testset "Bind imported labels to the original fragment" begin
    audit = split_gaps(
        repeat([1.0, 2.0, 99.0]; inner = 20), ones(60), 1.0;
        runs = repeat([:A, :B, :C]; inner = 20)
    )
    fixed(xs; kw...) = assess_direct(
        (level = NARX([constant()]),), xs; holdout = :C,
        horizon = 1, preprocess = :none, kw...
    )
    result = fixed(audit)
    @test only(result.scores).rmse ≈ 97.5
    @test only(result.scores).record == "C[41-60]"
    # Imported labels, previously saved audits and explicit equipment labels.
    old = (; audit.records, audit.ranges, audit.dropped, audit.breaks, audit.groups)
    @test fixed(old).partition == result.partition
    @test fixed(merge(audit, (groups = [" A", "B ", "C"],))).partition == result.partition
    @test isequal(fixed(audit; groups = [:left, :right, :C]).scores, result.scores)
    @test_throws DimensionMismatch fixed(merge(audit, (source_runs = audit.source_runs[1:2],)))
    @test_throws ArgumentError fixed(merge(audit, (source_runs = reverse(audit.source_runs),)))
    @test_throws ArgumentError fixed(merge(audit, (groups = nothing,)); groups = old.groups)
    # Previously the refit silently included run C, changing 1.5 to 50.5.
    reverse!(audit.groups)
    @test_throws ArgumentError fixed(audit)
    @test_throws ArgumentError fixed(audit; groups = [:left, :right, :C])
end
