using NonlinearIdentification, LinearAlgebra, Random, Test

function _results_trial(seed, n = 160; id = "trial-$seed", T = Float64)
    rng = MersenneTwister(seed)
    u, y, e = randn(rng, n), zeros(n), 0.05randn(rng, n)
    for k in 2:n
        y[k] = 0.6y[k - 1] + 0.5u[k - 1] + e[k] + 0.4e[k - 1]
    end
    return Experiment(T.(y), T.(u), 0.1; id)
end

# An estimator that works on three training records and fails on all four.
struct _FailsOnAll
    how::Symbol
end
function NonlinearIdentification.fit(spec::NARX, trials, e::_FailsOnAll; weighting = :rows)
    model = fit(spec, trials; weighting)
    length(trials) < 4 && return model
    e.how === :estimation && throw(EstimationError(:maxiter, "no fit"))
    e.how === :size && throw(ArgumentError("design needs 1 bytes, reduce lags or set blockrows and max_bytes"))
    e.how === :interrupt && throw(InterruptException())
    e.how === :option && throw(ArgumentError("choose method=:a or :b"))
    return (; model, converged = false, reason = :maxiter, warnings = Symbol[])
end

# The docstring text of an exported name, read without the REPL.
_docstring(name) = join(
    (
        only(d.text) for d in values(
                Docs.meta(NonlinearIdentification)[
                    Docs.Binding(NonlinearIdentification, name),
                ].docs
            )
    ), "\n"
)

@testset "Calls that share a verb" begin
    ds = [_results_trial(i) for i in 1:4]
    d = first(ds)
    s = NARX([Y(1), U(1)])
    @testset "fit" begin
        # Three estimators return a Model or hold one in the same field.
        ls = fit(s, ds)
        els = fit(NARX([Y(1), U(1), E(1)]), ds, ELS())
        @test ls isa Model && els.model isa Model && els.converged
        # A converged result stands in for its model.
        for f in (predict, simulate)
            @test isequal(f(els, d).values, f(els.model, d).values)
        end
        @test equation(els) == equation(els.model) && coef(els) == only(els.model.equations).coefficients
        @test stderror(els) == els.stderr && vcov(els) == els.covariance && coefnames(els) == ["y1[k-1]", "u1[k-1]", "e1[k-1]"]
        @test only(scorecard(els, d; simulation = false)).rmse == only(scorecard(els.model, d; simulation = false)).rmse
        # One that did not converge says so, and still shows its last model.
        stopped = fit(NARX([Y(1), U(1), E(1)]), ds, ELS(maxiter = 1))
        for f in (() -> predict(stopped, d), () -> equation(stopped), () -> coef(stopped))
            @test_throws "did not converge (maxiter)" f()
        end
        @test occursin("NOT converged: maxiter", sprint(show, MIME"text/plain"(), stopped))
    end
    @testset "tune and compare_direct" begin
        candidates = [(NARX([Y(1)]), LeastSquares()), (s, LeastSquares()), (s, FROLS(max_terms = 2))]
        cv = tune(candidates, ds; objective = :prediction)
        dc = compare_direct((y = NARX([Y(1)]), yu = s), ds; horizon = 1)
        for r in (cv, dc)
            @test (
                :best, :chosen, :model, :refit_failure, :refit_warnings, :history, :tie_tolerance,
                :scales, :weighting, :split, :limit, :warmup, :horizon,
            ) ⊆ keys(r)
        end
        @test cv.best isa Int && dc.best isa Symbol && dc.model isa DirectModel
        # Without a request, tune does no further fit.
        @test isnothing(cv.model) && isnothing(cv.refit_failure) && isempty(cv.refit_warnings)
        full = tune(candidates, ds; objective = :prediction, refit = true)
        by_hand = fit(first(full.chosen), ds, last(full.chosen))
        @test full.model isa Model
        @test only(full.model.equations).coefficients == only(by_hand.equations).coefficients
        @test all(k -> isequal(getproperty(cv, k), getproperty(full, k)), (:best, :ties, :tie_tolerance, :warmup))
        @test [h.loss for h in cv.history] == [h.loss for h in full.history]
        # The refit keeps the weighting that selected the winner.
        uneven = [_results_trial(1, 60), _results_trial(2, 300), _results_trial(3, 90)]
        weighted = tune(candidates[2:2], uneven; objective = :prediction, weighting = :records, refit = true)
        @test only(weighted.model.equations).coefficients ==
            only(fit(first(weighted.chosen), uneven; weighting = :records).equations).coefficients
        @test only(weighted.model.equations).coefficients != only(fit(first(weighted.chosen), uneven).equations).coefficients
        # An iterative estimator yields the model itself. An unconverged one
        # disqualifies the candidate, so no model exists.
        noisy = NARX([Y(1), U(1), E(1)])
        els = tune([(noisy, ELS())], ds; objective = :prediction, refit = true)
        @test els.model isa Model && isnothing(els.refit_failure)
        stopped = tune([(noisy, ELS(maxiter = 1))], ds; objective = :prediction, refit = true)
        @test isnothing(stopped.best) && isnothing(stopped.model) && isnothing(stopped.refit_failure)
        # One record, two chronological windows.
        chrono = tune(candidates[2:2], d; split = :chronological, cutoffs = [80, 120], objective = :prediction, refit = true)
        @test only(chrono.model.equations).coefficients == only(fit(first(chrono.chosen), d).equations).coefficients
        # A refit that fails keeps the comparison and reports the reason.
        for how in (:estimation, :result, :size)
            r = tune([(s, _FailsOnAll(how))], ds; objective = :prediction, refit = true)
            @test r.best == 1 && isfinite(only(r.history).loss) && isnothing(r.model)
            @test how === :size ? r.refit_failure isa ArgumentError && occursin("max_bytes", r.refit_failure.msg) :
                r.refit_failure isa EstimationError && r.refit_failure.reason === :maxiter
        end
        @test_throws InterruptException tune([(s, _FailsOnAll(:interrupt))], ds; objective = :prediction, refit = true)
        # A wrong option is a mistake in the call and not a property of the data.
        @test_throws "choose method=:a or :b" tune([(s, _FailsOnAll(:option))], ds; objective = :prediction, refit = true)
        # The design of all records needs more memory than the design of a fold.
        rows = sum(length, ds[1:3]) - 3
        # compare_direct takes the limit itself, so it stops and names the keyword.
        # The studies built on it must not count such a refit as a rejected fit.
        c, limit = (; s), rows * 8 * 3
        for f in (
                () -> compare_direct(c, ds; horizon = 1, max_bytes = limit),
                () -> calibrate_runs(c, ds, [_results_trial(100 + k, 60) for k in 1:9]; horizon = 1, max_bytes = limit),
                () -> selection_stability(c, ds; horizon = 1, draws = 20, max_bytes = limit),
            )
            @test_throws r"max_bytes" f()
        end
        # Ctrl-C during the refit stops the call. The refit is the last step, so
        # the last evaluation of a full run belongs to it.
        calls, stop = Ref(0), Ref(typemax(Int))
        watched = basis(:watched, x -> (calls[] += 1) >= stop[] ? throw(InterruptException()) : x, U(1))
        @test compare_direct((; w = NARX([Y(1), watched])), ds; horizon = 1).chosen === :w
        stop[], calls[] = calls[], 0
        @test_throws InterruptException compare_direct((; w = NARX([Y(1), watched])), ds; horizon = 1)
        # The refit uses the targets that every candidate was scored on.
        lags = [(s, LeastSquares()), (NARX([Y(5)]), LeastSquares())]
        long = tune(lags, ds; objective = :prediction, refit = true)
        @test long.best == 1 && long.model.warmup == long.warmup == 5
        @test only(long.model.equations).coefficients ==
            only(fit(NARX([Y(1), U(1)]; warmup = 5), ds).equations).coefficients !=
            only(fit(s, ds).equations).coefficients
        # A rank-deficient winner is returned with its warning.
        twin = Experiment(d.y, [d.u; d.u], 0.1; id = "twin")
        deficient = tune(
            [(NARX([Y(1), U(1, 1), U(1, 2)]), LeastSquares())], twin; split = :chronological,
            cutoffs = 100, objective = :prediction, refit = true
        )
        @test deficient.model isa Model && :rank_deficient in deficient.refit_warnings
        # Records may come from a generator that can be read only once.
        once = tune(candidates[2:2], (x for x in Iterators.Stateful(ds)); objective = :prediction, refit = true)
        @test only(once.model.equations).coefficients == only(fit(first(once.chosen), ds).equations).coefficients
    end
    @testset "Uncertainty" begin
        spec = NARX([constant(), Y(1), U(1), U(2)^2])
        for T in (Float64, Float32)
            records = [_results_trial(i, 80; T) for i in 1:3]
            a = ols_uncertainty(spec, records)
            h = hac_uncertainty(spec, records; lags = 0)
            @test setdiff(keys(h), (:lags, :horizon)) ⊆ keys(a)
            @test a.terms == h.terms == [constant(), Y(1), U(1), U(2)^2]
            @test (a.nrows, a.dof, a.warmup, a.output) == (h.nrows, h.dof, h.warmup, h.output) == (234, 230, 2, "y1")
            @test a.coefficients == h.coefficients
            # Two independent routes: the matrix form, and the textbook formula.
            X, y = let z = designmatrix(spec, records)
                z.X, z.y
            end
            b = ols_uncertainty(X, y; rtol = max(size(X, 1) * eps(Float64), 4eps(T)))
            @test all(k -> getproperty(a, k) == getproperty(b, k), keys(b))
            Xb, yb = big.(X), big.(y)
            β = (Xb'Xb) \ (Xb'yb)
            v = sum(abs2, yb - Xb * β) / a.dof * inv(Xb'Xb)
            @test a.coefficients ≈ β rtol = 1.0e-12
            @test a.stderr ≈ sqrt.(diag(v)) rtol = 1.0e-12
            @test a.covariance ≈ v rtol = 1.0e-12
            T === Float64 && @test a.coefficients ≈ only(fit(spec, records).equations).coefficients rtol = 1.0e-12
        end
        # Stored in Float32, two inputs that differ by 4e-7 are one input. The
        # matrix form cannot know that once the design is converted.
        noise = randn(MersenneTwister(5), 160)
        near = Experiment(Float32.(d.y), Float32.([d.u; d.u .* (1 .+ 4.0e-7 .* noise')]), 0.1)
        twins = NARX([U(1, 1), U(1, 2)])
        @test_throws ArgumentError ols_uncertainty(twins, near)
        @test_throws ArgumentError ols_uncertainty(designmatrix(twins, near).X, designmatrix(twins, near).y)
        @test ols_uncertainty(Float64.(designmatrix(twins, near).X), designmatrix(twins, near).y).dof == 157
        # The second output of a two-output trial.
        two = Experiment([d.y; ds[2].y], [d.u; ds[2].u], 0.1; ynames = ["level", "temp"])
        lists = NARX([[Y(1, 1), U(1, 1)], [Y(1, 2), U(1, 2)]])
        second = ols_uncertainty(lists, two; output = 2)
        @test second.output == "temp" && second.terms == [Y(1, 2), U(1, 2)]
        @test second.coefficients ≈ ols_uncertainty(s, ds[2]).coefficients
        @test_throws ArgumentError ols_uncertainty(lists, two; output = 3)
        @test_throws ArgumentError ols_uncertainty(NARX([Y(1), E(1)]), d)
        @test_throws ArgumentError ols_uncertainty(NARX([U(1), U(1) * constant()]), d)
    end
    @testset "forecast" begin
        # One step beyond the record. This equation needs no future input.
        path = forecast(fit(s, d), d; horizon = 1)
        direct = forecast(fitdirect(s, d; horizon = 1), d)
        @test path isa Prediction && direct isa NonlinearIdentification.Report
        @test path.status === direct.status === :ok
        # The last column of the path is the single target of the direct model.
        @test size(path.values, 2) == direct.target == 161
        @test path.values[:, end] ≈ direct.values
    end
end

# assess_direct standardizes by default and the calls it wraps do not. Both
# defaults stay, so every docstring has to say what the other calls do.
@testset "Preprocessing defaults of the direct calls" begin
    square(i) = (u = [1 + sin(0.3k + i) for k in 1:90]; Experiment([0; 2 .* u[1:(end - 1)] .^ 2], u, 0.1; id = "q$i"))
    ds = square.(1:4)
    pick = (; square = NARX([U(1)^2]))
    raw = compare_direct(pick, ds[1:3]; horizon = 1)
    checked = assess_direct(pick, ds; horizon = 1, holdout = "q4").comparison
    @test raw.preprocess === :none && isnothing(fitdirect(pick.square, ds; horizon = 1).scaling)
    @test checked.preprocess === :standardize
    # The same candidate and runs, but a different equation: a square of a
    # standardized input is not a square of the input.
    @test raw.history.square.folds[1].loss < 1.0e-12 < 0.1 < checked.history.square.folds[1].loss
    # With the keyword the two agree in every bit.
    for preprocess in (:none, :standardize)
        a = compare_direct(pick, ds[1:3]; horizon = 1, preprocess)
        b = assess_direct(pick, ds; horizon = 1, holdout = "q4", preprocess).comparison
        @test only(a.summary).loss == only(b.summary).loss
    end
    for text in (_docstring.((:fitdirect, :compare_direct, :assess_direct)))
        flat = replace(text, r"\s+" => " ")
        for f in ("fitdirect", "compare_direct", "assess_direct")
            @test occursin(f, flat)
        end
        @test occursin("default", flat) && occursin("preprocess=:none", flat) && occursin("preprocess=:standardize", flat)
    end
end


# The docstrings name what each call returns. Compare them with real objects,
# so that a new or renamed field cannot leave them behind.
@testset "Docstrings match results and keywords" begin
    NI = NonlinearIdentification
    text(name) = replace(_docstring(name), r"\s+" => " ")
    row(x::Union{NamedTuple, NI.Report}) = collect(keys(x))
    row(x::AbstractVector) = row(first(x))
    row(x) = collect(fieldnames(typeof(x)))

    ds = [_results_trial(i) for i in 1:4]
    d = first(ds)
    s, noisy = NARX([Y(1), U(1)]), NARX([Y(1), U(1), E(1)])
    m, greedy, els = fit(s, ds), fit(s, ds, FROLS(max_terms = 2)), fit(noisy, ds, ELS())
    direct = fitdirect(s, ds; horizon = 2)
    pair = (a = s, b = NARX([Y(1)]))
    cv = tune([(s, LeastSquares())], ds; objective = :prediction)
    dc = compare_direct(pair, ds; horizon = 2)
    da = assess_direct(pair, ds; horizon = 2, holdout = "trial-4")
    rows = designmatrix(s, ds)
    map1 = ParametricMap(:lin, (p, y, u) -> p[1] * y + p[2] * u, [Y(1), U(1)])
    bootstrap = selection_stability((a = s,), ds; horizon = 1, draws = 5)
    gaps = split_gaps([d.y[1:5]; NaN; d.y[7:20]], d.u[1:20], 0.1)
    labelled = split_gaps(d.y, d.u, 0.1; runs = [fill(:a, 80); fill(:b, 80)])
    band = calibrate_runs((a = s,), ds, [_results_trial(100 + i) for i in 1:20]; horizon = 2)
    fresh = _results_trial(999)
    unitband = calibrate_runs(
        (a = s,), ds, [_results_trial(200 + i) for i in 1:20]; horizon = 2,
        training_units = 1:4, calibration_units = 11:30, visits = 1
    )
    prefix_of(d, n) = Experiment(d, 1:n)
    results = [
        :fit => els, :fitdirect => direct, :fitiv => fitiv(s, ds; instruments = [U(1), U(2)]),
        :design_report => design_report(s, ds).columns, :ChannelScaling => fit_scaling(ds),
        :selection_stability => selection_stability((a = s,), ds; horizon = 1, draws = 5, probe = fresh).spread,
        :fitmap => fitmap(map1, ds, [0.5, 0.5]), :refine => refine(m, ds), :tune => cv,
        :tune => cv.history, :tune => only(cv.history).folds, :compare_direct => dc, :compare_direct => dc.summary,
        :compare_direct => dc.history.a, :assess_direct => da,
        :metrics => metrics(predict(m, d), d), :diagnostics => diagnostics(predict(m, d), d),
        :scorecard => scorecard(m, ds), :design_report => design_report(s, ds), :designmatrix => rows,
        :hac_uncertainty => hac_uncertainty(s, ds; lags = 2), :ols_uncertainty => ols_uncertainty(rows.X, rows.y),
        :ols_uncertainty => ols_uncertainty(s, ds), :selection_stability => bootstrap,
        :cadence_report => cadence_report(direct, ds), :innovation_check => innovation_check(els.model, d),
        :paired_interval => paired_interval([1.0, 2, 3], [1.1, 2.1, 2.9]),
        :selectionpath => selectionpath(greedy), :input_requirements => input_requirements(m),
        :forecast => forecast(direct, d), :Prediction => predict(m, d), :split_gaps => gaps, :split_gaps => gaps.dropped,
        :split_gaps => labelled,
        :calibrate_runs => band, :assess_run => assess_run(band, fresh),
        :assess_unit => assess_unit(unitband, [fresh]; unit = 99), :run_interval => run_interval(band, prefix_of(fresh, 20)),
    ]
    for (name, x) in results, field in row(x)
        @test (name, field, occursin("`$field`", text(name))) == (name, field, true)
    end
    # The warnings of a fit are fields of its equations.
    for field in fieldnames(eltype(m.equations))
        @test (field, occursin("`$field`", text(:Model)) || occursin(".$field`", text(:Model))) == (field, true)
    end
    for field in fieldnames(typeof(m))
        @test (field, occursin("`$field`", text(:Model)) || occursin("`model.$field", text(:Model))) == (field, true)
    end
    # Every keyword of an exported function appears in its docstring. Some
    # public names hand their keywords to an internal function.
    inner = Dict(
        :tune => [NI._tune], :compare_direct => [NI._compare_direct], :fit => [NI._fit],
        :fitmap => [NI._optimize_model], :refine => [NI._optimize_model]
    )
    for name in names(NI)
        f = getfield(NI, name)
        f isa Union{Function, Type} || continue
        ours = [m for m in methods(f) if m.module === NI]
        for m in [ours; [m for g in get(inner, name, []) for m in methods(g)]], k in Base.kwarg_decl(m)
            endswith(string(k), "...") && continue
            @test (name, k, occursin(Regex("\\b$k\\b"), text(name))) == (name, k, true)
        end
    end
end
