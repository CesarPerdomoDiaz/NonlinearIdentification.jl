using NonlinearIdentification, Test, Random, LinearAlgebra
using NonlinearIdentification: Term
include("support/innovation_study.jl")
# The solution of the refits, with zeros before each record. Its passes end with `:settled`, and those after it maximize the likelihood.
first_stage(r) = findfirst(t -> t.reason === :settled, r.trace)
refitted(r) = r.trace[first_stage(r)].coefficients

@testset "Causal innovations and ELS" begin
    IStudy = InnovationStudy
    d, audit = IStudy.fixture()
    spec = IStudy.spec()
    known = Model(spec, d, IStudy.TRUTH)
    e = innovations(known, d)
    @test size(e) == size(d.y)
    @test iszero(e[1, 1])
    @test maximum(abs, vec(e) - audit) < 1.0e-11
    p = predict(known, d)
    @test p.values[1, 2:end] ≈ d.y[1, 2:end] - audit[2:end] atol = 1.0e-11
    @test innovation_check(known, d).status === :decayed
    @test IStudy.probe_failure().tail_gain > 1.0e4
    @test_throws ArgumentError innovation_check(known, d; steps = 0)

    # Rolling h=2 uses only innovations at the origin and earlier. For a
    # simulation the entire future innovation path is zero by default.
    h2 = predict(known, d; horizon = 2)
    for k in (3, 17, 308)
        x = d.u[1, k - 1]
        @test h2.values[1, k] ≈ 0.45 * p.values[1, k - 1] + 0.35 * x + 0.2 * x^2 atol = 1.0e-12
    end
    corrupted = copy(d.y)
    corrupted[1, 307:end] .= 123.0
    poison = Experiment(corrupted, d.u, d.Ts; id = "poison")
    @test predict(known, poison; horizon = 2).values[1, 308] == h2.values[1, 308]
    @test innovations(known, poison)[1, 1:306] == e[1, 1:306]
    sim = simulate(known, d.u; history = prefix(d, 1))
    x = d.u[1, 2]
    @test sim.values[1, 3] ≈ 0.45 * sim.values[1, 2] + 0.35 * x + 0.2 * x^2 atol = 1.0e-12

    training = IStudy.split_data(d, 1:1200, "training")
    f = fit(spec, training, ELS())
    @test f.converged && f.reason === :converged
    @test isempty(f.warnings)
    @test f.support == collect(1:5)
    @test only(f.checks).status === :decayed
    @test first_stage(f) == 9 && length(f.trace) > 9
    @test all(t -> t.rank == 5 && isfinite(t.condition), f.trace)
    @test last(f.trace).reason === :converged
    @test f.trace[9].parameter_change <= f.options.tol && f.trace[9].innovation_change <= f.options.tol
    @test last(f.trace).parameter_change <= 1.0e-6
    @test last(f.trace).coefficients == only(f.model.equations).coefficients
    # Independent NumPy least-squares updates on the same first 1,200 rows.
    oracle = [
        0.4567448132126445, 0.35194802649635254, 0.19881891253795858,
        0.3338992380333114, 0.12213058650435085,
    ]
    @test refitted(f) ≈ oracle atol = 1.0e-9
    # On so long a record the estimated start hardly moves them.
    @test all(abs.(only(f.model.equations).coefficients - oracle) .< f.stderr)
    @test f.initial.loss ≈ 0.0006763174441167958 rtol = 1.0e-9
    @test f.trace[9].loss ≈ 0.0006051247584347249 rtol = 1.0e-9
    holdout = IStudy.split_data(d, 1201:1600, "holdout")
    scored = only(metrics(predict(f.model, holdout), holdout))
    @test scored.n == 399
    @test scored.rmse ≈ 0.02393173459184604 rtol = 1.0e-2
    refit_model = Model(spec, training, refitted(f))
    @test only(metrics(predict(refit_model, holdout), holdout)).rmse ≈ 0.02393173459184604 rtol = 1.0e-9
    for seed in IStudy.SEEDS[1:3]
        r = IStudy.run_case(IStudy.synthetic(seed))
        @test r.fitinfo.converged
        @test 0.015 < r.holdout_rmse < 0.04
        @test abs(r.acf1) < 0.1
        @test maximum(abs, only(r.fitinfo.model.equations).coefficients - IStudy.TRUTH) < 0.2
    end

    @testset "ARMAX, multiple inputs and fresh histories" begin
        function trial(seed, n)
            rng = MersenneTwister(seed)
            u = randn(rng, 2, n)
            noise = 0.05 .* randn(rng, n)
            noise[1:2] .= 0
            y = zeros(n)
            for k in 3:n
                y[k] = 0.22 * y[k - 1] + 0.6 * u[1, k - 1] - 0.3 * u[2, k - 2] +
                    0.4 * noise[k - 1] + noise[k]
            end
            Experiment(y, u, 0.2; id = string(seed))
        end
        ds = [trial(444, 800), trial(445, 1600)]
        dict = NARX(Term[E(1), U(1, 1), Y(1), U(2, 2), U(2, 1)])
        # FROLS indices refer to the deterministic subdictionary.
        solver = ELS(selector = FROLS(max_terms = 3, forced = [3, 1]))
        r = fit(dict, ds, solver; weighting = :records)
        @test r.converged
        @test r.support == [1, 2, 3, 4]
        @test r.model.warmup == 2
        @test all(t -> iszero(innovations(r.model, t)[1, 1:2]), ds)
        @test maximum(abs, last(r.trace).coefficients - [0.4, 0.6, 0.22, -0.3]) < 0.1
        rr = fit(dict, reverse(ds), solver; weighting = :records)
        @test refitted(rr) ≈ refitted(r) atol = 1.0e-10
        @test last(rr.trace).coefficients ≈ last(r.trace).coefficients atol = 1.0e-7
        # Verify the equal-record objective from independent innovation runs.
        settled = Model(NARX(only(r.model.equations).terms; warmup = 2), ds, refitted(r))
        expected = sum(sum(abs2, innovations(settled, t)) / (length(t) - 2) for t in ds) / 2
        @test r.trace[first_stage(r)].loss ≈ expected rtol = 1.0e-10
    end

    @testset "Explicit failures" begin
        short = IStudy.split_data(d, 1:12, "deliberate_divergence")
        fail = fit(spec, short, ELS(max_innovation = 1.0))
        @test !fail.converged && fail.reason === :diverged
        @test :unstable_innovations in fail.warnings
        @test only(fail.trace).record == short.id
        @test only(fail.trace).first_invalid == 7
        @test isinf(only(fail.trace).loss)
        @test fit(spec, short, ELS(max_innovation = 1.0e-12)).reason === :initial_divergence
        cutoff = fit(spec, training, ELS(maxiter = 1))
        @test !cutoff.converged && cutoff.reason === :maxiter
        @test :not_converged in cutoff.warnings
        @test innovation_check(known, short; steps = 1).status === :short
        dead = Experiment(zeros(240), zeros(240), 1.0)
        weak = fit(spec, dead, ELS())
        @test !weak.converged && weak.reason === :rank_deficient
        @test :weak_excitation in weak.warnings
        two = Experiment(vcat(d.y, d.y), d.u, d.Ts)
        @test_throws ArgumentError fit(spec, two, ELS())
        @test_throws ArgumentError fit(NARX(Term[U(1)]), d, ELS())
        @test_throws ArgumentError fit(NARX(Term[E(1)]), d, ELS())
        @test_throws ArgumentError ELS(maxiter = 0)
        @test_throws ArgumentError ELS(tol = NaN)
        @test_throws ArgumentError ELS(max_innovation = -1)
        @test_throws ArgumentError ELS(selector = ELS())
    end
end

@testset "ELS settles on slow processes with white sensor noise" begin
    # x[k] = a*x[k-1] + u[k-1] measured with white noise has the noise model
    # 1 - a/q. A full refit overshoots there once a exceeds about 0.7.
    function sensor(rng, n, a, sd)
        u = randn(rng, n)
        x = zeros(n)
        for k in 2:n
            x[k] = a * x[k - 1] + u[k - 1]
        end
        x .+ sd .* randn(rng, n), u
    end
    function errors_of(b, y, u)
        e = zeros(length(y))
        for k in 2:length(y)
            e[k] = y[k] - b[1] * y[k - 1] - b[2] * u[k - 1] - b[3] * e[k - 1]
        end
        e
    end
    refit(e, y, u) = [y[1:(end - 1)] u[1:(end - 1)] e[1:(end - 1)]] \ y[2:end]
    # Independent reference on plain arrays: a fixed step of 0.1, short
    # enough for every record below, run until the parameters stop moving.
    function reference(y, u)
        b = [[y[1:(end - 1)] u[1:(end - 1)]] \ y[2:end]; 0.0]
        for _ in 1:1000
            step = 0.1 .* (refit(errors_of(b, y, u), y, u) .- b)
            b = b .+ step
            maximum(abs, step) < 1.0e-10 && return b
        end
        error("the reference did not settle")
    end
    spec = NARX(Term[Y(1), U(1), E(1)])
    rms(x) = sqrt(sum(abs2, x) / length(x))
    for a in 0.5:0.1:0.9, sd in (0.5, 1.0)
        converged, ours, theirs = 0, Float64[], Float64[]
        for seed in 4001:4040
            y, u = sensor(Xoshiro(seed), 2000, a, sd)
            r = fit(spec, Experiment(y, u, 1.0), ELS())
            b = refitted(r)
            push!(ours, b[1] - a)
            push!(theirs, reference(y, u)[1] - a)
            r.converged || continue
            converged += 1
            # A short step alone must never look like convergence. Repeat an
            # unshortened refit outside the package and measure its effect.
            e = errors_of(b, y, u)
            shift = [y[1:(end - 1)] u[1:(end - 1)] e[1:(end - 1)]] * (refit(e, y, u) - b)
            @test rms(shift) < 1.0e-7 * rms(e[2:end])
        end
        @test converged >= 38
        @test abs(rms(ours) / rms(theirs) - 1) <= 0.1
    end

    # Invertible, but 1/C has a negative real part where the output has its
    # energy. No step length makes this fixed point attractive to refits.
    # Newton steps reach it. Complete refits outside the package confirm it.
    ma = NARX(Term[Y(1), Y(2), E(1), E(2)])
    truth = [-0.9, -0.95, 1.5, 0.75]
    function refit2(b, y)
        n = length(y)
        e = zeros(n)
        for k in 3:n
            e[k] = y[k] - b[1] * y[k - 1] - b[2] * y[k - 2] - b[3] * e[k - 1] - b[4] * e[k - 2]
        end
        [y[2:(n - 1)] y[1:(n - 2)] e[2:(n - 1)] e[1:(n - 2)]] \ y[3:n]
    end
    for seed in 4101:4110
        e = randn(Xoshiro(seed), 3000)
        y = zeros(3000)
        for k in 3:3000
            y[k] = -0.9 * y[k - 1] - 0.95 * y[k - 2] + e[k] + 1.5 * e[k - 1] + 0.75 * e[k - 2]
        end
        r = fit(ma, Experiment(y, 1.0), ELS())
        @test r.converged && isempty(r.warnings)
        b = refitted(r)
        @test maximum(abs, refit2(b, y) - b) < 1.0e-6
        @test maximum(abs, b - truth) < 0.15
        # Started a hair away, short refits move further away.
        seed <= 4103 || continue
        c = b .+ 1.0e-3
        for _ in 1:1000
            all(isfinite, c) && (c += 0.05 .* (refit2(c, y) - c))
        end
        @test !(maximum(abs, c - b) <= 2.0e-3)
    end
end

@testset "ELS keeps the inverse filter in range on the way" begin
    # A refit can land on an unstable inverse although neither its neighbours
    # nor the solution are unstable. The errors then grow without bound.
    function record(rng, n, poles, sd)
        u = randn(rng, n)
        x = zeros(n)
        for k in 3:n
            x[k] = poles[1] * x[k - 1] + poles[2] * x[k - 2] + u[k - 1]
        end
        Experiment(x .+ sd .* randn(rng, n), u, 1.0)
    end
    function count_fits(terms, poles, sd, n, seeds; truth)
        count(seeds) do seed
            r = fit(NARX(terms), record(Xoshiro(seed), n, poles, sd), ELS())
            b = only(r.model.equations).coefficients
            r.converged && maximum(abs, b - truth) < 0.35 && isempty(r.warnings)
        end
    end
    first_order = Term[Y(1), U(1), E(1)]
    second_order = Term[Y(1), Y(2), U(1), E(1), E(2)]
    # Sensor noise from 44% to 80% of the output variance.
    @test count_fits(first_order, (0.9, 0.0), 2.0, 2000, 4101:4140; truth = [0.9, 1, -0.9]) >= 38
    @test count_fits(first_order, (0.9, 0.0), 3.0, 8000, 4101:4110; truth = [0.9, 1, -0.9]) == 10
    @test count_fits(first_order, (0.95, 0.0), 2.0, 2000, 4101:4120; truth = [0.95, 1, -0.95]) >= 19
    # The first complete refit is already unstable here.
    @test count_fits(second_order, (1.5, -0.7), 0.5, 2000, 4101:4120; truth = [1.5, -0.7, 1, -1.5, 0.7]) >= 19
end

@testset "ELS settles when two modes need different steps" begin
    # Second-order processes with white sensor noise. A complete refit
    # overshoots far more in one direction than in another.
    function record(seed, n, a, sd)
        rng = Xoshiro(seed)
        u, x = randn(rng, n), zeros(n)
        for k in 3:n
            x[k] = a[1] * x[k - 1] + a[2] * x[k - 2] + u[k - 1]
        end
        x .+ sd .* randn(rng, n), u
    end
    # Independent reference on plain arrays. It applies 5% of every refit,
    # until a complete one would move no coefficient by more than 1e-9.
    function refit(b, y, u)
        n = length(y)
        e = zeros(n)
        for k in 3:n
            e[k] = y[k] - b[1] * y[k - 1] - b[2] * y[k - 2] - b[3] * u[k - 1] - b[4] * e[k - 1] - b[5] * e[k - 2]
        end
        [y[2:(n - 1)] y[1:(n - 2)] u[2:(n - 1)] e[2:(n - 1)] e[1:(n - 2)]] \ y[3:n]
    end
    function reference(y, u)
        n = length(y)
        b = [[y[2:(n - 1)] y[1:(n - 2)] u[2:(n - 1)]] \ y[3:n]; 0; 0]
        for _ in 1:4000
            correction = refit(b, y, u) - b
            all(isfinite, correction) || return nothing
            maximum(abs, correction) < 1.0e-9 && return b
            b += 0.05 .* correction
        end
        nothing
    end
    spec = NARX(Term[Y(1), Y(2), U(1), E(1), E(2)])
    # Poles 0.75 ± 0.37i, 0.9exp(±0.5i), and 0.9 with 0.6.
    for (a, sd) in (((1.5, -0.7), 0.5), ((1.8cos(0.5), -0.81), 1.0), ((1.5, -0.54), 0.5))
        settled = 0
        for seed in 4401:4406
            y, u = record(seed, 1000, a, sd)
            r = fit(spec, Experiment(y, u, 1.0), ELS())
            @test r.converged && isempty(r.warnings)
            b = refitted(r)
            # One more complete refit, outside the package, changes nothing.
            @test maximum(abs, refit(b, y, u) - b) < 1.0e-6
            truth = reference(y, u)
            isnothing(truth) && continue
            settled += 1
            @test maximum(abs, b - truth) < 1.0e-7
        end
        # The slow reference has to settle often enough to mean something.
        @test settled >= 4
    end

    # The first complete refit already has an unstable inverse here. The fit
    # starts over once and says so in the trace.
    a = (1.4cos(0.8), -0.49)
    y, u = record(4411, 1000, a, 0.5)
    r = fit(spec, Experiment(y, u, 1.0), ELS())
    b = only(r.model.equations).coefficients
    @test r.converged && count(t -> t.reason === :restart, r.trace) == 1
    @test any(t -> t.update === :newton, r.trace)
    # The same signals in other units take the same path.
    q = fit(spec, Experiment(1.0e-3 .* y, 1.0e3 .* u, 1.0), ELS())
    @test length(q.trace) == length(r.trace)
    @test only(q.model.equations).coefficients .* [1, 1, 1.0e6, 1, 1] ≈ b rtol = 1.0e-7
    # A finite cap is the user's limit. The first refit beyond it ends the fit.
    capped = fit(spec, Experiment(y, u, 1.0; id = "capped"), ELS(max_innovation = 1.0e3))
    @test capped.reason === :diverged && :unstable_innovations in capped.warnings
    @test only(capped.trace).record == "capped" && only(capped.trace).first_invalid > 2

    # Two records with equal total weight. Check the weighted normal equations
    # on plain arrays.
    records = [record(4412, 400, a, 0.5), record(4413, 1200, a, 0.5)]
    ds = [Experiment(y, u, 1.0; id = string(i)) for (i, (y, u)) in enumerate(records)]
    r = fit(spec, ds, ELS(); weighting = :records)
    @test r.converged && any(t -> t.update === :newton, r.trace)
    b = refitted(r)
    rows = map(records) do (y, u)
        n = length(y)
        e = zeros(n)
        for k in 3:n
            e[k] = y[k] - b[1] * y[k - 1] - b[2] * y[k - 2] - b[3] * u[k - 1] - b[4] * e[k - 1] - b[5] * e[k - 2]
        end
        [y[2:(n - 1)] y[1:(n - 2)] u[2:(n - 1)] e[2:(n - 1)] e[1:(n - 2)] e[3:n]] ./ sqrt(n - 2)
    end
    A = reduce(vcat, rows)
    @test all(j -> abs(dot(A[:, j], A[:, 6])) < 1.0e-7 * norm(A[:, j]) * norm(A[:, 6]), 1:5)

    # Float32 reaches the Float64 answer, also at an output level that leaves
    # few digits for the noise. The inverse filter amplifies rounding here, so
    # the innovations never settle as far as the predictions do.
    leveled = NARX(Term[constant(), Y(1), Y(2), U(1), E(1), E(2)])
    for level in (0, 100), seed in 4401:4406
        y, u = record(seed, 1000, (1.5, -0.54), 0.5)
        r = fit(leveled, Experiment(Float32.(level .+ y), Float32.(u), 1.0), ELS())
        q = fit(leveled, Experiment(level .+ y, u, 1.0), ELS())
        @test r.converged && q.converged
        change = only(r.model.equations).coefficients - only(q.model.equations).coefficients
        # One standard error is about 0.03 for these coefficients.
        @test maximum(abs, change[2:end]) < 1.0e-3
    end
    # The first attempt can leave the range of Float32. That used to stop with
    # an error that asked for other units.
    for seed in 4501:4520
        y, u = record(seed, 200, a, 0.5)
        r = fit(spec, Experiment(Float32.(y), Float32.(u), 1.0), ELS())
        @test r.converged
    end
end

@testset "A fit that settles late is not interrupted" begin
    # The smallest correction of these short records does not halve for 38 and
    # 33 passes. Then the fit settles on its own, and that answer stands.
    spec = NARX(Term[U(1), E(1)])
    for seed in (4771, 4655)
        rng = Xoshiro(seed)
        u, e = randn(rng, 40), randn(rng, 40)
        y = e .+ [0; u[1:(end - 1)] .+ 0.9 .* e[1:(end - 1)]]
        d = Experiment(y, u, 1.0)
        r = fit(spec, d, ELS())
        @test r.converged && first_stage(r) > 60
        @test all(t -> t.update === :refit && t.reason !== :restart, r.trace[1:first_stage(r)])
        # A budget this small says nothing about the refits.
        cut = fit(spec, d, ELS(maxiter = 5))
        @test cut.reason === :maxiter && length(cut.trace) == 5
    end
end

@testset "Float32 records settle as often as their Float64 copies" begin
    # A complete refit multiplies an error by up to -42 near the solution of the
    # first process and -79 near that of the second. Rounding the iterate to
    # Float32 used to keep a third of these fits from ever settling.
    for poles in ((0.95, 0.8), (0.98, 0.7)), seed in 551_001:551_010
        n, a = 2000, (sum(poles), -prod(poles))
        rng = Xoshiro(seed)
        u, x = randn(rng, n), zeros(n)
        for k in 3:n
            x[k] = a[1] * x[k - 1] + a[2] * x[k - 2] + u[k - 1]
        end
        y32, u32 = Float32.(x .+ randn(rng, n)), Float32.(u)
        y, u = Float64.(y32), Float64.(u32)
        spec = NARX(Term[Y(1), Y(2), U(1), E(1), E(2)])
        r, q = fit(spec, Experiment(y32, u32, 1.0), ELS()), fit(spec, Experiment(y, u, 1.0), ELS())
        @test r.converged && q.converged
        # One rounding of the coefficients at the end, and none before. The
        # deterministic start is a Float32 fit, so the paths can differ.
        b, c = only(q.model.equations).coefficients, last(r.trace).coefficients
        @test last(q.trace).coefficients == b && c isa Vector{Float64}
        @test c ≈ b rtol = 1.0e-6
        @test only(r.model.equations).coefficients == Float32.(c)
        b = refitted(q)
        @test refitted(r) ≈ b rtol = 1.0e-7
        # One more complete refit of the returned coefficients, on plain arrays.
        e = zeros(n)
        for k in 3:n
            e[k] = y[k] - b[1] * y[k - 1] - b[2] * y[k - 2] - b[3] * u[k - 1] - b[4] * e[k - 1] - b[5] * e[k - 2]
        end
        A = [y[2:(n - 1)] y[1:(n - 2)] u[2:(n - 1)] e[2:(n - 1)] e[1:(n - 2)]]
        move = A * (A \ y[3:n] - b)
        t = q.trace[first_stage(q)]
        @test norm(move) <= 1.01 * t.limit * norm(e)
        @test iszero(t.step) && last(q.trace).reason === :converged && iszero(last(q.trace).step)
    end
    # The storage of the data still decides what counts as independent.
    rng = Xoshiro(551_100)
    u, e = 1 .+ rand(rng, 400), 0.1 .* randn(rng, 400)
    v = u .+ 1.0e-8 .* randn(rng, 400)
    y = [0; u[1:(end - 1)]] .+ e
    near = NARX(Term[U(1, 1), U(1, 2), E(1)])
    @test fit(near, Experiment(Float32.(y), Float32.([u v]'), 1.0), ELS()).reason === :rank_deficient
end

@testset "A user function that fails on a trial step rejects the step" begin
    # Newton steps evaluate far from the solution, and this table cannot take
    # innovations beyond the range of Int. Such a fit used to throw.
    levels = [-1:0.125:1;]
    clipped = basis(:clipped, x -> levels[clamp(round(Int, x), -8, 8) + 9], E(1))
    outcomes = map(530_001:530_020) do seed
        rng = Xoshiro(seed)
        n = 300
        u, x = randn(rng, n), zeros(n)
        for k in 2:n
            x[k] = 0.9x[k - 1] + u[k - 1]
        end
        try
            fit(NARX(Term[Y(1), U(1), E(1), clipped]), Experiment(x .+ randn(rng, n), u, 1.0), ELS()).reason
        catch err
            err isa InexactError || rethrow()
            :threw
        end
    end
    # The first attempt calls the function with whatever a full refit gives.
    @test count(==(:threw), outcomes) <= 2
    # An interrupt always ends the fit.
    calls, stop = Ref(0), Ref(typemax(Int))
    watched = basis(:watched, x -> (calls[] += 1) >= stop[] ? throw(InterruptException()) : x / 2, E(1))
    rng = Xoshiro(530_100)
    u, x = randn(rng, 300), zeros(300)
    for k in 3:300
        x[k] = 1.5x[k - 1] - 0.7x[k - 2] + u[k - 1]
    end
    d, spec = Experiment(x .+ 0.5 .* randn(rng, 300), u, 1.0), NARX(Term[Y(1), Y(2), U(1), watched, E(2)])
    # Calls of a whole fit, and of its iteration without the checks at the end.
    function counted(spec)
        stop[], calls[] = typemax(Int), 0
        r = fit(spec, d, ELS()); total, calls[] = calls[], 0
        innovation_check(r.model, d)
        r, total, total - calls[]
    end
    r, total, _ = counted(spec)
    @test any(t -> t.reason === :restart, r.trace)
    # The last calls belong to the checks after the second attempt.
    for share in (0.5, 0.9)
        stop[], calls[] = ceil(Int, share * total), 0
        @test_throws InterruptException fit(spec, d, ELS())
    end
    # A function that fails for good, like a table on a closed file, may not
    # pass for unstable innovations.
    # The same holds for a function that starts to return NaN, and for errors
    # that count as undefined values elsewhere.
    for (kind, fails) in enumerate((() -> NaN, () -> Inf, () -> error("closed file"), () -> throw(DomainError(-1.0, "closed file"))))
        broken = basis(:broken, x -> (calls[] += 1) >= stop[] ? fails() : x / 2, E(1))
        spec = NARX(Term[Y(1), Y(2), U(1), broken, E(2)])
        (sound, _, total), told = counted(spec), 0
        for share in 0.05:0.05:0.95
            stop[], calls[] = ceil(Int, share * total), 0
            logs, r = try
                Test.collect_test_logs(() -> fit(spec, d, ELS()))
            catch err
                [], err
            end
            if r isa Exception
                @test occursin(r"closed file|nonfinite", sprint(showerror, r))
            else
                told += 1
                if r.converged && !(:start_not_estimated in r.warnings)
                    # It failed after the last pass, or in one of the two ways to the maximum. The answer is that of a sound function.
                    @test only(r.model.equations).coefficients ≈ only(sound.model.equations).coefficients rtol = 1.0e-6
                    continue
                end
                # If it fails in the last stage, the solution of the refits stands.
                @test r.converged ? only(r.model.equations).coefficients == refitted(sound) && all(isnan, r.stderr) : r.reason === :diverged
                @test :failed_function in r.warnings && !(:unstable_innovations in r.warnings)
                @test occursin("user function", only(logs).message)
            end
        end
        @test told > 0
        # Divergence under a finite cap is final. After a full step a growing
        # recursion may be the reason, so both warnings appear. If the function
        # fails only after the recursion has passed the cap, it is not to blame.
        kind > 2 && continue
        capped = ELS(max_innovation = 1.0e6)
        stop[], calls[] = typemax(Int), 0
        @test fit(spec, d, capped).reason === :diverged
        total = calls[]
        for (share, blamed) in ((0.5, true), (0.6, true), (0.9, false), (0.95, false))
            stop[], calls[] = ceil(Int, share * total), 0
            logs, r = Test.collect_test_logs(() -> fit(spec, d, capped))
            @test r.reason === :diverged && :unstable_innovations in r.warnings
            @test (:failed_function in r.warnings) == blamed == !isempty(logs)
        end
    end
end

@testset "A sound user function is not blamed for unstable innovations" begin
    # The noise powers overflow. tanh(u) is finite at every sample, whether it
    # stands alone or inside a product, and so is the function of the noise.
    for (seed, noise) in ((820_003, [E(1), E(1)^2, E(1)^4]), (820_067, [E(1), E(1)^3 * E(2)^2]))
        rng = Xoshiro(seed)
        n = rand(rng, (30, 80, 300))
        u = randn(rng, n)
        a = 0.9rand(rng)
        y, e = zeros(n), randn(rng, n)
        for _ in 1:rand(rng, 1:6)
            k = rand(rng, 1:n)
            e[k:min(n, k + rand(rng, 0:3))] .*= 10.0^(4rand(rng))
        end
        for k in 2:n
            y[k] = a * y[k - 1] + tanh(u[k - 1]) + e[k]
        end
        sat = basis(:sat, tanh, U(1))
        for terms in ([Y(1);sat;noise], [Y(1);Y(1) * sat;noise], [Y(1);U(1);noise;basis(:soft, tanh, E(1))]), cap in (Inf, 1.0e200)
            logs, r = Test.collect_test_logs(() -> fit(NARX(Term[terms...]), Experiment(y, u, 1.0), ELS(max_innovation = cap)))
            @test :failed_function ∉ r.warnings && isempty(logs) && (r.converged || !isempty(r.warnings))
            r.reason === :diverged && @test :unstable_innovations in r.warnings
        end
        # Without a cap rounding decides how these fits end. With one the first pass does.
        r = fit(NARX(Term[Y(1);sat;noise]), Experiment(y, u, 1.0), ELS(max_innovation = 1.0e200))
        @test r.reason === :diverged && length(r.trace) == 1
    end
    # The recursion overflows inside the argument of a function, which cannot be
    # blamed for Inf. A function inside a product can.
    @test NonlinearIdentification._function_fails(Term[E(1), U(1) * basis(:root, sqrt, E(1))], [Experiment([1.0, 2, 3], ones(3), 1.0)], [[0.0 -1.0 NaN]], Inf)
    wave = basis(:wave, sin, E(1)^4)
    d = Experiment([1.0, 2, 3], ones(3), 1.0)
    blamed(f, errors...; cap = Inf) = NonlinearIdentification._function_fails(Term[E(1), f], fill(d, length(errors)), collect(errors), cap)
    @test !blamed(U(1) * wave, [0.0 1.0e100 NaN])
    # Nor can the function around it. An error of an inner function for a finite
    # argument still counts.
    @test !blamed(basis(:outer, tanh, wave), [0.0 1.0e100 NaN])
    @test !blamed(basis(:outer, tanh, basis(:bin, x -> round(Int, x), E(1)^4)), [0.0 1.0e100 NaN])
    @test !blamed(basis(:outer, x -> log(abs(x)), wave), [0.0 1.0e100 NaN])
    @test blamed(basis(:outer, tanh, basis(:root, sqrt, E(1))), [0.0 -1.0 NaN])
    # Beyond this size the sum of squares is lost, whatever the function does later.
    @test !blamed(basis(:quartic, x -> x^4, E(1)), [0.0 1.0e200 NaN])
    # The order of the records does not matter.
    root = basis(:root, sqrt, E(1))
    passed, failed = [0.0 50.0 1.0], [0.0 -1.0 NaN]
    @test blamed(root, passed, failed; cap = 10.0) && blamed(root, failed, passed; cap = 10.0)
    @test !blamed(root, passed, passed; cap = 10.0)
    @test_throws InterruptException blamed(basis(:watched, x -> throw(InterruptException()), E(1)), failed)
    @test_throws InterruptException blamed(basis(:outer, tanh, basis(:watched, x -> throw(InterruptException()), E(1)^4)), [0.0 1.0e100 NaN])
end

@testset "A function that overflows after the innovations ran away" begin
    # The same model with built-in powers and with user functions. The function is
    # named, because x^4 is Inf there, and so is the cause. Rounding decides whether the
    # first two records diverge or use all passes. The last one diverges at once.
    for seed in (820_023, 820_075, 820_096)
        rng = Xoshiro(seed)
        n = rand(rng, (30, 80, 300))
        u = randn(rng, n)
        a = 0.9rand(rng)
        y, e = zeros(n), randn(rng, n)
        for _ in 1:rand(rng, 1:6)
            k = rand(rng, 1:n)
            e[k:min(n, k + rand(rng, 0:3))] .*= 10.0^(4rand(rng))
        end
        for k in 2:n
            y[k] = a * y[k - 1] + tanh(u[k - 1]) + e[k]
        end
        for powers in ([E(1)^2, E(1)^4], [basis(:square, x -> x^2, E(1)), basis(:quartic, x -> x^4, E(1))])
            _, r = Test.collect_test_logs(() -> fit(NARX(Term[Y(1);U(1);E(1);powers]), Experiment(y, u, 1.0), ELS()))
            @test !r.converged && (:unstable_innovations in r.warnings || r.reason === :maxiter)
            seed == 820_096 && @test r.reason === :diverged && (:failed_function in r.warnings) == (powers[1].kind === :basis)
        end
    end
end

@testset "A probe outside the domain of a user function rejects the step" begin
    # The probes of a Newton step move one coefficient at a time. An innovation below
    # -8 is rare here, and a probe can be the first to reach it.
    for seed in (840_329, 840_480, 840_559)
        rng = Xoshiro(seed)
        n = rand(rng, (100, 300, 600))
        u, a, x = randn(rng, n), rand(rng, (0.8, 0.9, 0.95)), zeros(n)
        for k in 2:n
            x[k] = a * x[k - 1] + u[k - 1]
        end
        d = Experiment(x .+ rand(rng, (0.5, 1.0, 2.0)) .* randn(rng, n), u, 1.0)
        _, r = Test.collect_test_logs(() -> fit(NARX(Term[Y(1), U(1), E(1), basis(:root, x -> sqrt(x + 8), E(1))]), d, ELS()))
        @test r.reason in (:converged, :diverged, :maxiter, :rank_deficient)
        @test r.converged || !isempty(r.warnings)
    end
end

@testset "A first ELS attempt that runs away ends early" begin
    # A pole of 0.98 with much sensor noise. Full refits diverge at once.
    passes, restarts = Int[], 0
    for seed in 992_001:992_010
        rng = Xoshiro(seed)
        u, x = randn(rng, 2000), zeros(2000)
        for k in 2:2000
            x[k] = 0.98x[k - 1] + u[k - 1]
        end
        d = Experiment(x .+ 4 .* randn(rng, 2000), u, 1.0)
        r = fit(NARX([Y(1), U(1), E(1)]), d, ELS())
        @test r.converged
        ended = findfirst(t -> t.reason === :restart, r.trace)
        isnothing(ended) && continue
        restarts += 1
        push!(passes, ended)
        # Nothing before the end had left the start that far behind.
        @test all(t -> t.loss <= 100^2 * r.initial.loss * (1 + 1.0e-9), r.trace[1:(ended - 1)])
    end
    @test restarts > 0 && maximum(passes) <= 20
    # These innovations pass the limit slowly. The attempt ends at the first pass
    # beyond it. A finite cap replaces the limit, so there the attempt goes on.
    for seed in (992_008, 992_029)
        rng = Xoshiro(seed)
        u, x = randn(rng, 2000), zeros(2000)
        for k in 2:2000
            x[k] = 0.9x[k - 1] + u[k - 1]
        end
        d = Experiment(x .+ 2 .* randn(rng, 2000), u, 1.0)
        spec = NARX([Y(1), U(1), E(1)])
        beyond(r) = r.trace[findfirst(t -> t.loss > 100^2 * r.initial.loss, r.trace)]
        free, capped = fit(spec, d, ELS()), fit(spec, d, ELS(max_innovation = 1.0e30))
        @test beyond(free).reason === :restart && beyond(capped).reason === :continue
        @test beyond(free).loss ≈ beyond(capped).loss < 1.0e10 * free.initial.loss
    end
end

@testset "ELS states and accepts a memory limit" begin
    u = sin.(1:500)
    spec = NARX([Y(1), U(1), E(1)])
    for T in (Float32, Float64)
        d = Experiment(T.([0;0.5 .* u[1:499]] .+ 0.01cos.(7 .* (1:500))), T.(u), 1.0)
        # 499 rows of three terms and the output, eight bytes each.
        @test fit(spec, d, ELS(maxiter = 2); max_bytes = 8 * 4 * 499).reason in (:maxiter, :converged)
        message = try
            fit(spec, d, ELS(maxiter = 2); max_bytes = 8 * 4 * 499 - 1); ""
        catch err
            err.msg
        end
        @test occursin("15968 bytes", message) && occursin("max_bytes", message)
    end
end

@testset "The ELS trace reports changes below rounding" begin
    # A long record with a level far above its noise and a tolerance that
    # rounding does not allow. The iteration has to stop on rounding. It may
    # not report that nothing changed.
    n = 20_000
    for (T, tol, seed) in ((Float64, 1.0e-14, 4421), (Float64, 1.0e-14, 4422), (Float32, 1.0e-8, 4421))
        rng = Xoshiro(seed)
        u, w, x = randn(rng, n), randn(rng, n), zeros(n)
        for k in 2:n
            x[k] = 0.5 * x[k - 1] + u[k - 1] + w[k] + 0.8 * w[k - 1]
        end
        y, u = T.(1 .+ 3.0e-4 .* x), T.(u)
        r = fit(NARX(Term[constant(), Y(1), U(1), E(1)]), Experiment(y, u, 1.0), ELS(; tol))
        t = r.trace[first_stage(r)]
        @test r.converged && 0 < t.parameter_change <= t.limit && 0 < t.innovation_change
        # Check the coefficients that were tested on plain arrays.
        y, u, b = Float64.(y), Float64.(u), t.coefficients
        e = zeros(n)
        for k in 2:n
            e[k] = y[k] - b[1] - b[2] * y[k - 1] - b[3] * u[k - 1] - b[4] * e[k - 1]
        end
        @test t.limit ≈ max(tol, 4 * eps() * norm(y) / norm(e)) rtol = 1.0e-2
        A = [y[1:(n - 1)] .- 1 u[1:(n - 1)] e[1:(n - 1)] ones(n - 1)]
        move = A \ e[2:n]
        stderr = sqrt.(diag(inv(A'A))) .* norm(e) / sqrt(n)
        # This calculation rounds too, by about as much as the limit allows, and by how much depends on the processor.
        @test norm(A * move) <= 10 * t.limit * norm(e)
        @test maximum(abs.(move) ./ stderr) <= 10 * t.limit * sqrt(n)
        # The rounded coefficients stay far within one standard error.
        b = last(r.trace).coefficients
        @test maximum(abs.(only(r.model.equations).coefficients - b) ./ stderr) < (T === Float32 ? 0.05 : eps())
    end
end

@testset "ELS convergence does not depend on units" begin
    rng = Xoshiro(4201)
    n = 1500
    u = 1 .+ 0.8 .* (2 .* rand(rng, n) .- 1)
    v = 0.1 .* randn(rng, n)
    v[1] = 0
    bilinear, lagged = zeros(n), zeros(n)
    for k in 2:n
        bilinear[k] = 0.2 + 0.5 * u[k - 1] + 0.6 * u[k - 1] * v[k - 1] + v[k]
        lagged[k] = 0.45 * lagged[k - 1] + 0.35 * u[k - 1] + 0.6 * v[k - 1] + v[k]
    end
    # A tolerance far below rounding error must not be met by accident.
    spec = NARX(Term[constant(), U(1), U(1) * E(1)])
    usual, strict = (fit(spec, Experiment(bilinear, u, 1.0), ELS(; tol)) for tol in (1.0e-8, 1.0e-300))
    @test length(strict.trace) > length(usual.trace)
    @test only(strict.model.equations).coefficients ≈ only(usual.model.equations).coefficients rtol = 1.0e-7
    units = ((1.0, 1.0), (1.0e3, 1.0), (1.0e-3, 1.0), (1.0e-6, 1.0), (1.0, 1.0e6), (1.0e-6, 1.0e6), (1.0e-6, 1.0e9), (1.0e-9, 1.0e9))
    for (terms, y, back) in (
            (Term[constant(), U(1), U(1) * E(1)], bilinear, (sy, su) -> [1 / sy, su / sy, su]),
            (Term[Y(1), U(1), E(1)], lagged, (sy, su) -> [1, su / sy, 1]),
        )
        natural, passes = Float64[], 0
        for (sy, su) in units
            r = fit(NARX(terms), Experiment(sy .* y, su .* u, 1.0), ELS())
            b = only(r.model.equations).coefficients .* back(sy, su)
            if isempty(natural)
                @test r.converged
                natural, passes = b, length(r.trace)
            end
            @test !r.converged || norm(b - natural) <= 1.0e-6 * norm(natural)
            # Rank decisions can still refuse a design. Otherwise the same
            # signals take the same number of passes.
            @test r.reason === :rank_deficient || abs(length(r.trace) - passes) <= 1
        end
    end
end

@testset "Resolution of the inverse innovation probe" begin
    # Inverse difference at step j is exactly (-c)^j, independent of the
    # output origin. The old full-prediction subtraction erased it at step 1.
    for (T, offset) in ((Float32, 2^18), (Float64, 2^38))
        e = T[0; repeat([1, -1, -1, 1], 40)]
        for b in (0, offset, -offset), c in (0.5, 1.25, -1.25)
            y = [T(b); T(b) .+ T(c) .* e[1:(end - 1)] .+ e[2:end]]
            d = Experiment(y, 1.0)
            m = Model(NARX([constant(), E(1)]), d, T[b, c])
            @test vec(innovations(m, d)) == e
            q = innovation_check(m, d; steps = 24)
            @test q.status === (abs(c) > 1 ? :persistent : :decayed)
            @test q.peak_gain ≈ max(abs(c), abs(c)^24) rtol = 1.0e-12
            @test q.tail_gain ≈ abs(c)^24 rtol = 1.0e-12
            @test isnothing(q.first_invalid)
        end
        # The response is zero on odd steps. The tail covers both lags.
        d = Experiment(fill(T(offset), 160), fill(T(1.5), 160), 1.0)
        m = Model(NARX([constant(), E(2), U(1) * E(2)]), d, T[offset, 0.5, 0.5])
        p = innovation_check(m, d; steps = 11)
        @test p.status === :persistent && p.tail_gain ≈ 1.25^5
    end

    d = Experiment(zeros(128), ones(128), 1.0)
    # The exact inverse impulse repeats -1, 0, 1. A zero is not decay.
    periodic = Model(NARX([E(1), E(2)]), d, [1.0, 1.0])
    cycle = innovation_check(periodic, d)
    @test cycle.status === :persistent && cycle.tail_gain == 1.0
    check(t, c = 1.0) = innovation_check(Model(NARX([t]), d, [c]), d; steps = 8)
    # A finite impulse through a square is nonzero even at zero slope.
    q = check(E(1)^2, inv(cbrt(eps())))
    @test q.status === :persistent && q.tail_gain ≈ 1.0
    @test check(basis(:gain, (x, z) -> x * z, E(1), U(1)), 1.25).tail_gain ≈ 1.25^8
    # Underflow of successive squares and cancellation between opposing terms.
    sq = check(E(1)^2)
    @test sq.status === :underresolved && sq.first_invalid == 8
    opposing = Model(NARX([E(1), U(1) * E(1), U(1)^2 * E(1)]), d, [1.25, 2.0^54, -2.0^54])
    @test innovation_check(opposing, d).status === :underresolved
    # The outer multiplication must propagate loss inside an opaque basis.
    shifted = basis(:shift, x -> 2.0^38 + 1.25x, E(1))
    level = Experiment(fill(2.0^38, 128), ones(128), 1.0)
    hidden = Model(NARX([U(1) * shifted]), level, [1.0])
    lost = innovation_check(hidden, level)
    @test lost.status === :underresolved && lost.first_invalid == 3
    @test isnan(lost.peak_gain) && isnan(lost.tail_gain)

    domain = basis(:root, x -> sqrt(-x), E(1))
    bad = check(domain)
    @test bad.status === :invalid_domain && bad.first_invalid == 3
    @test isnan(bad.peak_gain) && isnan(bad.tail_gain)
    @test check(basis(:bad, x -> iszero(x) ? 0.0 : Inf, E(1))).status === :diverged
    @test_throws ErrorException check(basis(:bug, x -> iszero(x) ? 0.0 : error("bug"), E(1)))

    # Checks are ancillary. Preserve ELS reasons and the existing warnings.
    els_probe(y, t) = fit(NARX([constant(), t]), Experiment(y, 1.0), ELS(maxiter = 1))
    bucket = els_probe([0.0; repeat([1.0, 1.0, -1.0, -1.0], 40)], basis(:bucket, round, E(1)))
    @test bucket.reason === :maxiter && :not_converged in bucket.warnings
    @test only(bucket.checks).status === :underresolved
    @test :underresolved_probe in bucket.warnings
    @test :undefined_probe in els_probe(zeros(128), domain).warnings
    @test :short_probe in els_probe([0.0, 1.0, -1.0], E(1)).warnings
    @test :possible_noninvertibility in els_probe([(-1.25)^k for k in -127:0], E(1)).warnings
end

@testset "Growth at a level that the input had" begin
    # The gain is 0.5 + 0.7u. The input is at 1 for a few samples only, where no impulse of the probe starts or ends.
    n = 400; u = fill(-0.5, n); u[101:106] .= 1
    e = 0.1 .* randn(Xoshiro(4305), n)
    law(u, e) = (
        y = zeros(n); for k in 2:n
            y[k] = 0.4y[k - 1] + (0.5 + 0.7u[k - 1]) * e[k - 1] + e[k]
        end; y
    )
    spec = NARX([Y(1), E(1), U(1) * E(1)])
    for T in (Float64, Float32), q in (1.0e-3, 1, 1.0e4)
        d = Experiment(T.(q .* law(u, e)), T.(u), 1.0)
        p = innovation_check(Model(spec, d, T[0.4, 0.5, 0.7]), d)
        @test p.status === :persistent && isapprox(p.level_gain, 1.2; rtol = 1.0e-3)
        @test p.tail_gain < 0.99
        p = innovation_check(Model(spec, d, T[0.4, 0.5, 0.45]), d)
        @test p.status === :decayed && isapprox(p.level_gain, 0.95; rtol = 1.0e-3)
    end
    # Two noise lags: the growth is the spectral radius. For constant gains it is that of the usual test.
    d = Experiment(law(u, e), u, 1.0); radius(a, b) = maximum(abs, eigvals([-a -b;1 0]))
    two(c) = innovation_check(Model(NARX([Y(1), E(1), E(2), U(1) * E(2)]), d, [0.4;c]), d).level_gain
    @test two([-1.2, 0.5, 0.3]) ≈ maximum(v -> radius(-1.2, 0.5 + 0.3v), (-0.5, 1.0)) rtol = 1.0e-6
    @test innovation_check(Model(NARX([Y(1), E(1), E(2)]), d, [0.4, -1.2, 0.5]), d).level_gain ≈ radius(-1.2, 0.5) rtol = 1.0e-6
    # Two stages in series with the pole 0.8 + 0.15u of the present input. Just after a step the lags of the input
    # differ. No level has such gains, and the exact noise terms decay at every level.
    terms = [Y(1), U(1) * Y(1), U(2) * Y(1), Y(2), U(2) * Y(2), U(2)^2 * Y(2), U(2), E(1), U(1) * E(1), U(2) * E(1), E(2), U(2) * E(2), U(2)^2 * E(2)]
    plant = [1.6, 0.15, 0.15, -0.64, -0.24, -0.0225]
    for hold in (1, 20), T in (Float64, Float32)
        rng = Xoshiro(4306 + hold); steps = [-1.0;1.0;2 .* rand(rng, n) .- 1]; v = steps[[cld(k, hold) for k in 1:n]]; x = zeros(n)
        for k in 3:n
            a, b = 0.8 + 0.15v[k - 1], 0.8 + 0.15v[k - 2]; x[k] = (a + b) * x[k - 1] - b^2 * x[k - 2] + 0.2v[k - 2]
        end
        stages = Experiment(T.(x .+ 0.1 .* randn(rng, n)), T.(v), 1.0)
        p = innovation_check(Model(NARX(terms), stages, T[plant;0.2;-plant]), stages)
        # A double pole moves by the root of the rounding.
        @test p.status === :decayed && isapprox(p.level_gain, 0.95; atol = T === Float64 ? 1.0e-6 : 2.0e-3)
    end
    # The training record of the same law gives the warning in ELS, and a noise term without the product none.
    r = fit(spec, d, ELS())
    @test r.converged && :possible_noninvertibility in r.warnings && only(r.checks).level_gain > 1
    # One sample at a high output is no level that lasts, five are.
    products = NARX([Y(1), E(1), Y(1) * E(1)]); y = 0.1 .* sin.(1:n); y[200] = 2
    at(y) = innovation_check(Model(products, Experiment(y, 1.0), [0.4, 0.5, 0.4]), Experiment(y, 1.0))
    @test at(y).status === :decayed && at(y).level_gain < 1
    y[200:206] .= 2
    @test at(y).status !== :decayed
    # An innovation as large as the largest runs away through a square where a small one dies out.
    square = NARX([E(1), E(1)^2]); x = [0.0;repeat([0.1, -0.1], 200)]; x[250] = 1.4
    large = Experiment(x, 1.0); m = Model(square, large, [0.5, -0.7])
    @test innovation_check(m, large).status === :diverged
    @test innovation_check(m, Experiment(x[1:240], 1.0)).status === :decayed
    # So large an error can leave the range of a function that holds for the record. How it fails there says nothing.
    # With this slope the small impulse does not die out within the probe, so that the large ones are tried.
    even = Experiment(2 .* rand(Xoshiro(4307), n) .- 1, 1.0)
    range_ = 1.05maximum(abs, innovations(Model(NARX([Y(1), E(1)]), even, [0.1, 0.92]), even))
    cells = round(Int, 100range_); table = [0.0092v for v in -cells:cells]
    at_edge(f) = innovation_check(Model(NARX([Y(1), basis(:limited, f, E(1))]), even, [0.1, 1.0]), even).status
    for f in (v -> abs(v) > range_ ? NaN : 0.92v, v -> abs(v) > range_ ? throw(DomainError(v)) : 0.92v, v -> table[round(Int, 100v) + cells + 1])
        @test at_edge(f) in (:decayed, :underresolved)
    end
    @test_throws InterruptException at_edge(v -> abs(v) > range_ ? throw(InterruptException()) : 0.92v)
end

# The likelihood of the last stage on dense matrices, for noise terms that are innovations times signals. With r the innovations after zeros, Z their response to
# the q innovations before the record, m the means of these and S their variances, r has the mean -Zm and the covariance I+ZSZ'.
module DenseLikelihood
    using LinearAlgebra
    function pieces(terms, b, y, u, w, q, m, S)
        n = length(y)
        function run(s)
            e = zeros(n); for l in 1:q
                e[w + 1 - l] = s[l]
            end
            for k in (w + 1):n
                e[k] = y[k] - sum(b[j] * terms[j](y, u, e, k) for j in eachindex(b))
            end
            return e[(w + 1):n]
        end
        r = run(zeros(q)); Z = reduce(hcat, [run(float.(1:q .== l)) .- r for l in 1:q])
        return r + Z * m, Symmetric(I + Z * Diagonal(S) * Z')
    end
    share(t) = 1 / (1 + exp(t))
    # `x` holds the coefficients, the links for each lag and the logits of the variances that they leave.
    function split(x, p, q, links, size_)
        d = size(links, 2)
        means = [[size_ * dot(links[r, :], x[(p + (l - 1) * d + 1):(p + l * d)]) for l in 1:q] for r in axes(links, 1)]
        return x[1:p], means, d == 0 ? ones(q) : share.(x[(p + q * d + 1):end])
    end
    function both(terms, x, ys, us, w, q, links, size_; records = false)
        b, means, S = split(x, length(terms), q, links, size_); n = [length(y) - w for y in ys]; N = sum(n)
        c = records ? N / length(ys) ./ n : ones(length(ys)); squares, logs = 0.0, 0.0
        for r in eachindex(ys)
            v, C = pieces(terms, b, ys[r], us[r], w, q, means[r], S); squares += c[r] * dot(v, C \ v); logs += c[r] * logdet(C)
        end
        return squares, logs, N
    end
    fit(args...; more...) = ((squares, logs, N) = both(args...; more...); N * log(squares) + logs)
    function hessian(f, x, h)
        n = length(x); at(i, a, j, b) = (z = copy(x); z[i] += a * h[i]; z[j] += b * h[j]; f(z))
        return [(at(i, 1, j, 1) - at(i, 1, j, -1) - at(i, -1, j, 1) + at(i, -1, j, -1)) / (4h[i] * h[j]) for i in 1:n, j in 1:n]
    end
    gradient(f, x, h) = [(z = copy(x); z[i] += h[i]; up = f(z); z[i] -= 2h[i]; (up - f(z)) / 2h[i]) for i in eachindex(x)]
end

@testset "The last stage of ELS maximizes the likelihood" begin
    NI, DL = NonlinearIdentification, DenseLikelihood
    yl(l) = (y, u, e, k) -> y[k - l]
    ul(l) = (y, u, e, k) -> u[k - l]
    el(l) = (y, u, e, k) -> e[k - l]
    ue(y, u, e, k) = u[k - 1] * e[k - 1]
    one_(y, u, e, k) = 1.0
    function plant(seed, n; level = 0.0)
        rng = Xoshiro(seed); u, x = randn(rng, n), zeros(n)
        for k in 2:n
            x[k] = 0.8x[k - 1] + u[k - 1]
        end
        Experiment(x .+ 0.6randn(rng, n) .+ level, u, 1.0; id = seed)
    end
    several = [plant(4300 + i, n) for (i, n) in enumerate((40, 60, 35, 50, 45, 70, 30, 55))]; single = [plant(4310, 150; level = 3.0)]
    edge(c...) = (q = length(c); A = [-collect(c)'; Matrix(1.0I, q - 1, q)]; -3log(det(I - kron(A, A))))
    for (own, spec, ds, w, q, noise) in (
                ([yl(1), ul(1), el(1)], [Y(1), U(1), E(1)], several, 1, 1, 3:3), ([yl(1), yl(2), ul(1), el(1), el(2)], [Y(1), Y(2), U(1), E(1), E(2)], several, 2, 2, 4:5),
                ([one_, yl(1), ul(1), el(1)], [constant(), Y(1), U(1), E(1)], single, 1, 1, 4:4), ([yl(1), ul(1), el(1), ue], [Y(1), U(1), E(1), U(1) * E(1)], several, 1, 1, 3:2),
            ), weighting in (:rows, :records)
        r = fit(NARX(spec), ds, ELS(); weighting); @test r.converged && !(:start_not_estimated in r.warnings)
        ys, us = [d.y for d in ds], [d.u for d in ds]; b, p = refitted(r), length(own); m = Model(NARX(spec), ds, b); before = [innovations(m, d) for d in ds]
        size_ = sqrt(sum(sum(abs2, x) for x in before) / sum(length(x) - w for x in before)); links = NI._start_links(spec, ys, us, w)
        z = NI._els_likelihood(only(m.equations), b, spec, ys, us, w, weighting, 80, 1.0e-8, size_, (; kw...) -> nothing)
        @test z.reason === :converged && isapprox(z.b, last(r.trace).coefficients; rtol = 1.0e-5)
        d = size(links, 2); k = d == 0 ? 0 : q; prior = [zeros(p + k * d);fill(-2.0, k)]; tied = [zeros(p);repeat([i == 1 ? length(ds) : d - 1 for i in 1:d], k);fill(1 / 9, k)]
        flat(v) = [vec(x) for x in v]; records = weighting === :records
        dense(x) = DL.fit(own, x, flat(ys), flat(us), w, q, links, size_; records)
        @test z.now.fit ≈ dense(z.unknowns) rtol = 1.0e-9
        extra(x) = sum(tied .* (x .- prior) .^ 2) + (isempty(noise) ? 0.0 : edge(x[noise]...))
        # The equations hold: a Newton step with these derivatives moves nothing by a thousandth of its standard error.
        full(x) = dense(x) + extra(x); steps = 1.0e-3 .* [r.stderr;fill(0.3, length(z.unknowns) - p)]
        H = DL.hessian(full, z.unknowns, 30steps) ./ 2; g = DL.gradient(full, z.unknowns, steps) ./ 2; C = inv(H)
        @test isposdef(Symmetric(H)) && maximum(abs.(H \ g) ./ sqrt.(diag(C))) < 2.0e-3
        records && continue
        # The covariance is the inverse of the curvature at the variance squares/(rows-p).
        squares, _, N = DL.both(own, z.unknowns, flat(ys), flat(us), w, q, links, size_); variance = squares / (N - p)
        fixed(x) = ((a, l, _) = DL.both(own, x, flat(ys), flat(us), w, q, links, size_); a / variance + l + extra(x))
        V = inv(DL.hessian(fixed, z.unknowns, 30steps) ./ 2)[1:p, 1:p]
        @test maximum(abs.(V .- r.covariance) ./ sqrt.(diag(V) * diag(V)')) < 0.01
        @test r.stderr == sqrt.(diag(r.covariance)) && eltype(r.stderr) === Float64
    end
    # What the start can depend on: all readings before the first prediction that a later one uses, as independent directions with the mean zero and the size one.
    ys, us = [d.y for d in several], [d.u for d in several]; links = NI._start_links([Y(1), U(1), E(1)], ys, us, 1)
    @test links[:, 1] == ones(8) && size(links, 2) == 3 && links' * links ≈ 8I
    @test all(x -> norm(x - links * (links \ x)) < 1.0e-12norm(x), ([y[1, 1] for y in ys], [u[1, 1] for u in us]))
    @test size(NI._start_links([Y(3), U(2), E(3)], ys, us, 3), 2) == 1 + 3 + 2 && isempty(NI._start_links([Y(1), U(1), E(1)], ys[1:1], us[1:1], 1))
    # An input that follows from the output adds no direction, and equal starts leave the mean alone.
    @test size(NI._start_links([Y(1), U(1), E(1)], ys, [2 .- 3 .* y for y in ys], 1), 2) == 2
    @test NI._start_links([Y(1), U(1), E(1)], ys[[1, 1, 1]], us[[1, 1, 1]], 1) == ones(3, 1)
end
last_solution(r) = last(r.trace).coefficients
@testset "Many records from a loop, after gaps and off rest" begin
    # With zeros before each record the pole was near 0.87 in the loop. Holding the input still, the gain was near 1.2.
    function loop(seed)
        rng = Xoshiro(seed); x, y, u = 0.0, zeros(6000), zeros(6000)
        for k in 1:6000
            y[k] = x + 0.5randn(rng); u[k] = 0.1randn(rng) - 0.4y[k]; x = 0.9x + u[k]
        end
        y[rand(rng, 6000) .< 0.02] .= NaN; split_gaps(y, u, 1.0; min_samples = 8).records
    end
    steps(seed) = (
        rng = Xoshiro(seed); x = zeros(100); for k in 2:100
            x[k] = 1.5x[k - 1] - (k > 2 ? 0.54x[k - 2] : 0.0) + 0.04
        end; [Experiment(x .+ 0.02randn(rng, 100), ones(100), 1.0; id = i) for i in 1:20]
    )
    for (spec, make, truth, seeds) in ((NARX([Y(1), U(1), E(1)]), loop, [0.9, 1, -0.9], 4401:4416), (NARX([Y(1), Y(2), U(1), E(1), E(2)]), steps, [1.5, -0.54, 0.04, -1.5, 0.54], 4421:4436))
        fits = [fit(spec, make(s), ELS()) for s in seeds]; @test all(r -> r.converged && isempty(r.warnings), fits)
        z = reduce(hcat, [(only(r.model.equations).coefficients .- truth) ./ r.stderr for r in fits])
        # Mean and spread of 16 standardized errors.
        @test all(abs.(sum(z; dims = 2) ./ 16) .< 0.8) && all(0.6 .< sqrt.(sum(abs2, z; dims = 2) ./ 16) .< 1.5)
    end
    # A lag too many. Its false pole looks precise in some of these, and only the contradiction with the smaller model gives it away.
    function broken(seed, noisy)
        rng = Xoshiro(seed); u, x, y = randn(rng, 3000), zeros(3000), zeros(3000)
        for k in 2:3000
            x[k] = 0.8x[k - 1] + u[k - 1] + (noisy ? randn(rng) : 0.0)
        end
        y .= noisy ? x : x .+ 0.5randn(rng, 3000); y[rand(rng, 3000) .< 0.02] .= NaN; split_gaps(y, u, 1.0; min_samples = 8).records
    end
    two = NARX([Y(1), Y(2), U(1), U(2), E(1), E(2)])
    for noisy in (false, true), seed in 4451:4456
        @test :undetermined_coefficients in fit(two, broken(seed, noisy), ELS()).warnings
        @test !(:undetermined_coefficients in fit(NARX([Y(1), U(1), E(1)]), broken(seed, noisy), ELS()).warnings)
    end
    # The zeros of a plant that is off take nothing from the others and do not make their noise look smaller.
    one, runs = NARX([Y(1), U(1), E(1)]), broken(4457, false)[1:4]
    alone, beside = fit(one, runs, ELS()), fit(one, [runs;[Experiment(zeros(500), zeros(500), 1.0; id = "still")]], ELS())
    @test isapprox(beside.stderr, alone.stderr; rtol = 1.0e-6) && isapprox(last_solution(beside), last_solution(alone); rtol = 1.0e-6) && length(beside.checks) == length(alone.checks) + 1
    # The same if the plant stands at some level and the model has a constant.
    lifted(d) = Experiment(d.y .+ 20, d.u .+ 5, 1.0; id = d.id); with = NARX([constant(), Y(1), U(1), E(1)]); standing = Experiment(fill(20.0, 3000), fill(5.0, 3000), 1.0; id = "still")
    alone, beside = fit(with, lifted.(runs), ELS()), fit(with, [lifted.(runs);[standing]], ELS())
    @test isapprox(beside.stderr, alone.stderr; rtol = 1.0e-3) && maximum(abs.(last_solution(beside) .- last_solution(alone)) ./ alone.stderr) < 1.0e-2
    # A signal of 1e-100 beside one of 1e100 ends in numbers that are not finite, and not in an error.
    @test fit(one, [Experiment(1.0e-100 .* d.y, 1.0e100 .* d.u, 1.0; id = d.id) for d in runs], ELS()).model isa Model
end

@testset "A level of the signals changes the constant and nothing else" begin
    function bath(seed, level, above; n = 400)
        rng = Xoshiro(seed); u, x = randn(rng, n), zeros(n)
        for k in 2:n
            x[k] = 0.9x[k - 1] + 0.4u[k - 1]
        end
        Experiment(x .+ 0.1randn(rng, n) .+ level, u .+ above, 1.0; id = "run $seed")
    end
    # The output varies by about one. So these are temperatures in kelvin that vary by some tenths of a degree, and beyond.
    spec = NARX([constant(), Y(1), U(1), E(1)])
    for seed in 4471:4474, runs in (1, 6), (level, above) in ((1.0e3, 0.0), (1.0e4, 0.0), (20.0, 1.0e3))
        make(l, a) = [bath(seed + 100i, l, a) for i in 1:runs]
        plain, high = fit(spec, make(0.0, 0.0), ELS()), fit(spec, make(level, above), ELS())
        @test isempty(high.warnings) && isapprox(high.stderr[2:4], plain.stderr[2:4]; rtol = 1.0e-3)
        @test maximum(abs.(only(high.model.equations).coefficients[2:4] .- only(plain.model.equations).coefficients[2:4]) ./ plain.stderr[2:4]) < 1.0e-3
    end
end

@testset "A square of an input on a level, and batches with set points of their own" begin
    # Shifting the input changes the constant and the gain, and neither the coefficient of the square nor its error.
    function squared(seed, level)
        rng = Xoshiro(seed); v, x = repeat(2 .* rand(rng, 200) .- 1; inner = 5), zeros(1000)
        for k in 2:1000
            x[k] = 0.8x[k - 1] + 0.3v[k - 1] + 0.1v[k - 1]^2
        end
        Experiment(x .+ 0.05randn(rng, 1000), v .+ level, 1.0)
    end
    spec = NARX([constant(), Y(1), U(1), U(1)^2, E(1)])
    for seed in 4491:4494, level in (20.0, 100.0)
        a, b = fit(spec, squared(seed, 0.0), ELS()), fit(spec, squared(seed, level), ELS())
        @test isapprox(b.stderr[[2, 4, 5]], a.stderr[[2, 4, 5]]; rtol = 0.01)
    end
    # Batches from rest under a proportional controller. The slopes within the batches say nothing about their start.
    function batches(seed)
        rng = Xoshiro(seed)
        map(1:40) do i
            r, x, y, u = 0.5 + randn(rng), 0.0, zeros(40), zeros(40)
            for k in 1:40
                y[k] = x + 0.1randn(rng); u[k] = 3(r - y[k]); x = 0.9x + 0.1u[k]
            end
            Experiment(y, u, 1.0; id = "batch $i")
        end
    end
    z = reduce(hcat, [(r = fit(NARX([Y(1), U(1), E(1)]), batches(s), ELS()); (only(r.model.equations).coefficients .- [0.9, 0.1, -0.9]) ./ r.stderr) for s in 4501:4530])
    # With the slopes the mean was about one standard error.
    @test all(abs.(sum(z[1:2, :]; dims = 2) ./ 30) .< 0.6)
end

@testset "First readings that are nearly alike" begin
    # Five input lags tell where a fast process was, so only a small difference of the first readings holds the last innovation.
    function pieces(seed)
        rng = Xoshiro(seed); x, u = zeros(6000), randn(rng, 6000)
        for k in 2:6000
            x[k] = 0.5x[k - 1] + 0.5u[k - 1]
        end
        y = x .+ 0.05randn(rng, 6000); y[rand(rng, 6000) .< 0.03] .= NaN
        split_gaps(y, u, 1.0; min_samples = 10).records
    end
    spec = NARX([Y(1);[U(l) for l in 1:5];E(1)])
    z = [(r = fit(spec, pieces(s), ELS()); (first(only(r.model.equations).coefficients) - 0.5) / first(r.stderr)) for s in 4511:4518]
    # With a prior on each reading of its own the mean was about -1.3.
    @test abs(sum(z) / 8) < 0.9
end

@testset "A needless lag that only the start could tell of" begin
    # Noise in the process and no sensor noise. The first readings hold the last innovation completely.
    function pieces(seed)
        rng = Xoshiro(seed); y, u = zeros(6000), randn(rng, 6000)
        for k in 2:6000
            y[k] = 0.8y[k - 1] + u[k - 1] + 0.5randn(rng)
        end
        y[rand(rng, 6000) .< 0.02] .= NaN
        split_gaps(y, u, 1.0; min_samples = 8).records
    end
    spec = NARX([Y(1), Y(2), U(1), U(2), E(1), E(2)])
    @test all(s -> fit(spec, pieces(s), ELS()).warnings == [:undetermined_coefficients], 4521:4526)
end

@testset "A start that owes nothing to the refits" begin
    # A slow process under a PI controller, with lost readings. The refits settle near a pole of zero here, and the likelihood has a maximum there too.
    function slow(seed)
        rng = Xoshiro(seed); x, sum_, y, u = 0.0, 0.0, zeros(6000), zeros(6000)
        for k in -1193:6000
            v = x + 0.1randn(rng); e = 0.2randn(rng) - v; sum_ += -2log(0.99) * e; c = 2 * e + sum_
            k > 0 && (y[k] = v; u[k] = c)
            x = 0.99x + 0.01c
        end
        y[rand(rng, 6000) .< 0.02] .= NaN
        split_gaps(y, u, 1.0; min_samples = 8).records
    end
    one = NARX([Y(1), U(1), E(1)]); wrong = 0
    for seed in (233500002, 233500003, 233500005, 233500017, 233500032)
        r = fit(one, slow(seed), ELS()); settled = r.trace[findfirst(t -> t.reason === :settled, r.trace)].coefficients
        @test r.converged && abs(first(only(r.model.equations).coefficients) - 0.99) < 0.02
        wrong += abs(first(settled) - 0.99) > 0.5
    end
    # The refits were wrong in all five, else this tests nothing.
    @test wrong == 5
    # The start itself, for a known process, an equation of noise terms alone and one without plain noise lags.
    x, u = zeros(4000), randn(Xoshiro(4531), 4000); for k in 2:4000
        x[k] = 0.9x[k - 1] + u[k - 1]
    end
    d = Experiment(x .+ 0.5randn(Xoshiro(4532), 4000), u, 1.0); NI = NonlinearIdentification; scan(terms) = NI._els_scan(terms, [d], 1, :rows)
    @test isapprox(scan([Y(1), U(1), E(1)]), [0.9, 1.0, -0.9]; atol = 0.03)
    @test isnothing(scan([E(1)])) && isnothing(scan([Y(1), U(1), U(1) * E(1)]))
    # What fades from the first rows of a record is gone, whatever its size.
    @test maximum(abs, NI._els_unwind!([5;-2;zeros(300)], 0.9, 2)) < 1.0e-12 && NI._els_unwind!([0.0, 0, 1, 0, 0], 0.5, 1) ≈ [0, 0, 1, 0.5, 0.25] .- dot(0.5 .^ (0:4), [0, 0, 1, 0.5, 0.25]) / sum(abs2, 0.5 .^ (0:4)) .* 0.5 .^ (0:4)
    # The climb from there need not settle. Then it does not count.
    static(seed) = (rng = Xoshiro(seed); level = 0.0; u = [(level = 2rand(rng) - 1; 5 + level) for _ in 1:1000]; Experiment([5;u[1:(end - 1)]] .+ 0.3randn(rng, 1000), u, 1.0))
    spec = NARX([constant(), Y(1), U(1), U(2), U(1) * U(2), U(1) * Y(1), E(1), U(1) * E(1)])
    @test all(s -> fit(spec, static(s), ELS()).model isa Model, 4541:4552)
end

@testset "An input that reveals the start after the start" begin
    # The process of a square wave is where its phase says, and the phase shows when the wave switches. After gaps that comes too late for the likelihood.
    function record(seed, input)
        rng = Xoshiro(seed); u, x = input(rng), zeros(6000)
        for k in 2:6000
            x[k] = 0.95x[k - 1] + 0.05u[k - 1]
        end
        y = x .+ 0.3randn(rng, 6000); y[rand(rng, 6000) .< 0.02] .= NaN
        split_gaps(y, u, 1.0; min_samples = 8).records
    end
    square(rng) = [mod(k, 20) < 10 ? 1.0 : -1.0 for k in 1:6000]
    random(rng) = repeat(randn(rng, 600); inner = 10)
    one = NARX([Y(1), U(1), E(1)])
    @test all(s -> :start_follows_input in fit(one, record(s, square), ELS()).warnings, 4481:4484)
    @test all(s -> isempty(fit(one, record(s, random), ELS()).warnings), 4481:4484)
    # A controller that remembers knows more about the start than the first readings. A proportional one does not.
    function loop(seed, memory)
        rng = Xoshiro(seed); x, sum_, y, u = 0.0, 0.0, zeros(6000), zeros(6000)
        for k in 1:6000
            y[k] = x + 0.1randn(rng); e = 0.1randn(rng) - y[k]; sum_ += memory * e; u[k] = e + sum_
            x = 0.9x + 0.1u[k]
        end
        y[rand(rng, 6000) .< 0.05] .= NaN
        split_gaps(y, u, 1.0; min_samples = 8).records
    end
    @test all(s -> :start_follows_input in fit(one, loop(s, 0.2), ELS()).warnings, 4486:4488)
    @test all(s -> isempty(fit(one, loop(s, 0.0), ELS()).warnings), 4486:4488)
    # Short runs, cut where they happen to be. Fewer samples allow a shorter look ahead, and with too few the fit says that it could not look.
    function runs(seed, n, length_, input)
        rng = Xoshiro(seed)
        map(1:n) do i
            u, x = input(rng), zeros(200); for k in 2:200
                x[k] = 0.9x[k - 1] + 0.1u[k - 1]
            end
            Experiment((x .+ 0.3randn(rng, 200))[101:(100 + length_)], u[101:(100 + length_)], 1.0; id = "run $i")
        end
    end
    phase(rng) = (s = rand(rng, 0:19); [mod(k + s, 20) < 10 ? 1.0 : -1.0 for k in 1:200]); white(rng) = randn(rng, 200)
    @test all(s -> :start_follows_input in fit(one, runs(s, 40, 15, phase), ELS()).warnings, 4491:4496)
    @test all(s -> isempty(intersect(fit(one, runs(s, 60, 16, white), ELS()).warnings, (:start_follows_input, :start_unchecked))), 4491:4496)
    # 20 runs of 13 samples leave a look three ahead.
    @test count(s -> :start_follows_input in fit(one, runs(s, 20, 13, phase), ELS()).warnings, 4491:4500) >= 9
    @test :start_unchecked in fit(one, runs(4497, 8, 15, white), ELS()).warnings
    # With fewer than five records, or without an input, there is no such question.
    @test !(:start_unchecked in fit(one, runs(4497, 4, 15, white), ELS()).warnings)
    @test !(:start_unchecked in fit(NARX([Y(1), E(1)]), [Experiment(d.y, 1.0; id = d.id) for d in runs(4497, 8, 15, white)], ELS()).warnings)
    # One record has nothing of the kind.
    x = zeros(2000); u = square(0)[1:2000]; for k in 2:2000
        x[k] = 0.95x[k - 1] + 0.05u[k - 1]
    end
    @test isempty(fit(one, Experiment(x .+ 0.3randn(Xoshiro(4485), 2000), u, 1.0), ELS()).warnings)
end

@testset "The check of plain noise lags knows their growth" begin
    # Slow zeros die out later than after 96 samples, and a short piece ends before.
    d(n) = Experiment(randn(Xoshiro(4461), n), randn(Xoshiro(4462), n), 1.0)
    model(zeros_...) = (c = reduce((c, z) -> [c;0] .- z .* [0;c], zeros_; init = [1.0]); Model(NARX([U(1);[E(l) for l in 1:length(zeros_)]]), d(50), [1.0;c[2:end]]))
    slow = model(0.99, 0.7)
    @test innovation_check(slow, d(2000)).tail_gain > 0.99 && innovation_check(slow, d(2000)).status === :decayed
    @test innovation_check(slow, d(12)).status === :decayed && innovation_check(slow, d(2000)).level_gain ≈ 0.99
    @test all(n -> innovation_check(model(1.01, 0.7), d(n)).status === :persistent, (12, 60, 2000))
    # With a product a switching input can let an error grow although both levels are sound. Then the impulse decides, also on a short record.
    switching(n) = Experiment(randn(Xoshiro(4463), n), repeat([1.0, -1.0], cld(n, 2))[1:n], 1.0)
    m = Model(NARX([Y(1), E(2), U(1) * E(1)]), switching(60), [0.5, 0.7, 1.2])
    @test all(n -> innovation_check(m, switching(n)).status === :persistent, (60, 90, 300))
    # The same if an output moves the gain.
    m = Model(NARX([Y(1), E(2), Y(1) * E(1)]), switching(60), [0.0, 0.7, 1.2])
    alternating = Experiment(repeat([1.0, -1.0], 30), zeros(60), 1.0)
    @test innovation_check(m, alternating).status === :persistent
end

@testset "Standard errors of ELS" begin
    function plant(seed, n)
        rng = Xoshiro(seed); u, x, v = zeros(n), zeros(n), 0.4 .* randn(rng, n)
        for k in 1:n
            k > 1 && (x[k] = (0.7 + 0.1u[k - 1]) * x[k - 1] + u[k - 1])
            u[k] = 2rand(rng) - 1
        end
        Experiment(x .+ v, u, 1.0; id = seed)
    end
    d = plant(4311, 700); r = fit(NARX([Y(1), U(1), E(1)]), d, ELS())
    # Units of the channels and the type of the record.
    other = fit(NARX([Y(1), U(1), E(1)]), Experiment(1.0e6 .* d.y, 1.0e-3 .* d.u, 1.0), ELS())
    @test other.stderr ≈ [1, 1.0e9, 1] .* r.stderr rtol = 1.0e-4
    single = fit(NARX([Y(1), U(1), E(1)]), Experiment(Float32.(d.y), Float32.(d.u), 1.0), ELS())
    @test single.stderr ≈ r.stderr rtol = 1.0e-4
    # Known innovations would give other errors.
    X = hcat(d.y[1, 1:(end - 1)], d.u[1, 1:(end - 1)], innovations(r.model, d)[1, 1:(end - 1)])
    @test !isapprox(sqrt.(last(r.trace).loss .* diag(inv(X'X))), r.stderr; rtol = 0.05)
    # No standard errors where they have no meaning.
    failed = fit(NARX([Y(1), U(1), E(1)]), d, ELS(maxiter = 1))
    @test !failed.converged && all(isnan, failed.stderr) && size(failed.covariance) == (3, 3)
    unstable = fit(NARX([U(1), E(1)]), Experiment([(-1.25)^k for k in -127:0], randn(Xoshiro(4315), 128), 1.0), ELS())
    @test all(isnan, unstable.stderr) || abs(only(unstable.model.equations).coefficients[2]) < 1
end

@testset "ELS says if the record leaves coefficients open" begin
    sensor(seed, n, gain = 1.0) = (
        rng = Xoshiro(seed); u = randn(rng, n); x = zeros(n); for k in 2:n
            x[k] = 0.8x[k - 1] + gain * u[k - 1]
        end; Experiment(x .+ 0.5randn(rng, n), u, 1.0; id = seed)
    )
    one, two = NARX([Y(1), U(1), E(1)]), NARX([Y(1), Y(2), U(1), U(2), E(1), E(2)])
    flagged(spec, d) = (r = fit(spec, d, ELS()); r.converged && :undetermined_coefficients in r.warnings)
    @test count(seed -> flagged(two, sensor(seed, 1500)), 4321:4340) >= 18
    @test count(seed -> flagged(one, sensor(seed, 1500, 0.0)), 4321:4340) >= 18
    @test count(seed -> flagged(one, sensor(seed, 200)), 4321:4340) == 0
    # A second output lag without a second input lag cannot cancel.
    @test count(seed -> flagged(NARX([Y(1), Y(2), U(1), E(1), E(2)]), sensor(seed, 1500)), 4321:4340) == 0
    # Products in the noise terms. A flow from 4 to 6 moves the pole. That a coefficient belongs to a flow of zero, or to an
    # output of zero, leaves nothing open, and subtracting the level changes no answer.
    function flow(seed, n)
        rng = Xoshiro(seed); u = 4 .+ 2 .* rand(rng, n); x = fill(2.0, n)
        for k in 2:n
            x[k] = (0.3 + 0.1u[k - 1]) * x[k - 1] + 0.08u[k - 1]
        end
        Experiment(x .+ 0.3std_(x) .* randn(rng, n), u, 1.0; id = seed)
    end
    function curved(seed, n)
        rng = Xoshiro(seed); u = 2 .* rand(rng, n) .- 1; x = fill(0.9, n)
        for k in 2:n
            x[k] = 0.3 + 1.2x[k - 1] - 0.4x[k - 1]^2 + 0.2u[k - 1]
        end
        Experiment(x .+ 0.3std_(x) .* randn(rng, n), u, 1.0; id = seed)
    end
    std_(x) = sqrt(sum(abs2, x .- sum(x) / length(x)) / length(x))
    level(d, y, u) = Experiment(d.y .- y, d.u .- u, 1.0; id = d.id)
    bent, moved = NARX([constant(), Y(1), Y(1)^2, U(1), E(1), Y(1) * E(1), E(1)^2]), NARX([constant(), Y(1), U(1), U(1) * Y(1), E(1), U(1) * E(1)])
    too_many = NARX([constant(), Y(1), Y(2), U(1), U(2), U(1) * Y(1), U(2) * Y(1), U(1) * Y(2), U(2) * Y(2), U(1) * U(2), U(1) * U(2) * Y(2), E(1), E(2), U(1) * E(1), U(2) * E(1), U(1) * E(2), U(2) * E(2), U(1) * U(2) * E(2)])
    for (spec, make, shift) in ((moved, flow, (0, 5)), (bent, curved, (0.9, 0))), seed in 4351:4356, d in (make(seed, 600),)
        @test !flagged(spec, d) && !flagged(spec, level(d, shift...))
        # One coefficient alone looks open as recorded.
        r = fit(spec, d, ELS()); shifted = fit(spec, level(d, shift...), ELS())
        j = findfirst(==("e1[k-1]"), string.(only(r.model.equations).terms))
        all(isfinite, r.stderr) && all(isfinite, shifted.stderr) && @test r.stderr[j] > 1.5shifted.stderr[j]
    end
    @test count(seed -> flagged(too_many, flow(seed, 1000)), 4361:4366) == count(seed -> flagged(too_many, level(flow(seed, 1000), 0, 5)), 4361:4366) >= 5
    # Two resonances. The noise coefficients look loose, and the record needs every lag.
    function resonant(seed, n, orders)
        rng = Xoshiro(seed); u = randn(rng, n); x = zeros(n)
        for k in 5:n
            x[k] = 2x[k - 1] - 2.03x[k - 2] + 1.074x[k - 3] - 0.333x[k - 4] + u[k - 1]
        end
        r = fit(NARX([[Y(i) for i in 1:orders];[U(i) for i in 1:max(1, orders - 3)];[E(i) for i in 1:orders]]), Experiment(x .+ 0.1std_(x) .* randn(rng, n), u, 1.0), ELS())
        r.converged ? :undetermined_coefficients in r.warnings : nothing
    end
    @test count(==(true), resonant(seed, 500, 4) for seed in 4371:4378) == 0
    @test count(==(false), resonant(seed, 500, 5) for seed in 4371:4378) <= 1
    # Without an input the smaller model has noise terms only and gets a constant to start from.
    function alone(seed, terms; pole = -0.5, n = 1500)
        rng = Xoshiro(seed); v = randn(rng, n); y = zeros(n)
        for k in 3:n
            y[k] = pole * y[k - 1] + v[k] - 1.7v[k - 1] + 0.72v[k - 2]
        end
        r = fit(NARX(terms), Experiment(y, 1.0), ELS()); r.converged ? :undetermined_coefficients in r.warnings : nothing
    end
    @test all(seed -> alone(seed, [Y(1), E(1), E(2)]) !== true, 4381:4386)
    @test count(seed -> alone(seed, [Y(1), Y(2), E(1), E(2), E(3)]) === true, 4381:4386) >= 5
    # Without that constant every one of these gets the warning.
    @test all(seed -> alone(seed, [Y(1), E(1), E(2)]; pole = 0.2, n = 1000) !== true, 4391:4400)
    # A function that fails in the smaller model says nothing about the fit.
    d = sensor(4321, 600); terms = [Y(1), Y(2), U(1), U(2), basis(:lost, x -> error("no such entry"), E(1)), E(2)]
    gain(terms) = NonlinearIdentification._els_gain(NARX, terms, [1, 3, 5], [d], 0.0, 2, :rows, ELS(), 2^29)
    @test isnothing(gain(terms)) && gain([terms[1:4];E(1);E(2)]) isa Float64
    NI = NonlinearIdentification
    fewer(terms, inputs = 1) = string.(terms[NI._one_lag_less(terms, inputs)])
    @test fewer([Y(1), Y(2), U(1), U(2), E(1), E(2)]) == string.([Y(1), U(1), E(1)])
    @test fewer([constant(), Y(1), U(1), E(1)]) == string.([constant(), U(1)]) && isempty(fewer([Y(1), E(1)]))
    @test fewer([Y(1), U(3), U(4), U(1) * U(4), E(1), E(2), U(3) * E(2)]) == string.([U(3), E(1)])
    @test fewer([Y(2), U(1, 1), U(2, 1), U(5, 2), basis(:s, sin, U(2, 1)), E(1) * Y(1), E(2)], 2) == string.([U(1, 1), U(5, 2), E(1) * Y(1)])
    # Units do not matter, and a search passes the warning on.
    d = sensor(4321, 1500)
    @test flagged(two, d) && flagged(two, Experiment(1.0e-6 .* d.y, 1.0e4 .* d.u, 1.0))
    cv = tune([(two, ELS())], [sensor(seed, 800) for seed in 4341:4343]; objective = :prediction, refit = true)
    @test :undetermined_coefficients in cv.refit_warnings
end

@testset "The innovation probe follows the units of the output" begin
    # The same recursion e[k] = y[k] - 0.2y[k-1] - 0.3e[k-1] - 0.1e[k-1]^2
    # with the output expressed in units from 1e-12 to 1e6 times its own.
    y = 0.1 .* randn(Xoshiro(4301), 400)
    terms = Term[Y(1), E(1), E(1)^2]
    probe(T, q) = (
        d = Experiment(T.(q .* y), 1.0);
        innovation_check(Model(NARX(terms), d, T[0.2, 0.3, 0.1 / q]), d)
    )
    for T in (Float64, Float32)
        natural = probe(T, 1.0)
        @test natural.status === :decayed
        # A small impulse decays at the local slope, 0.3 + 0.2e. The bound
        # leaves room for the finite size of the impulse.
        d = Experiment(y, 1.0)
        e = innovations(Model(NARX(terms), d, [0.2, 0.3, 0.1]), d)
        @test natural.peak_gain <= 1.01 * maximum(abs, 0.3 .+ 0.2 .* e)
        for q in 10.0 .^ (-12:3:6)
            p = probe(T, q)
            @test p.status === natural.status && p.horizon == natural.horizon
            @test p.peak_gain ≈ natural.peak_gain rtol = 0.01
        end
    end
    # Without any innovation there is no scale to follow. The impulse is
    # then cbrt(eps) output units and the probe still answers.
    d = Experiment(zeros(200), 1.0)
    p = innovation_check(Model(NARX(Term[E(1)]), d, [0.5]), d; steps = 8)
    @test p.status === :decayed && p.tail_gain ≈ 0.5^8
end

@testset "Physical channels and innovations in printed equations" begin
    for name in ("drive", "e1")
        d = Experiment(zeros(3), fill(2.0, 3), 0.1; unames = name)
        mixed = Model(NARX([U(1) * E(1), E(1)]), d, [1.0, 0.25])
        square = Model(NARX([U(1)^2, E(1)]), d, [1.0, 0.25])
        label = name == "e1" ? repr(name) : name
        @test occursin("e1[k-1] * $label[k-1]", equation(mixed))
        @test occursin("$label[k-1]^2", equation(square))
        @test sprint(show, mixed) != sprint(show, square)
        @test predict(mixed, d).values[1, 2] == 0
        @test predict(square, d).values[1, 2] == 4
        @test mixed.unames == [name]
    end
    d = Experiment(zeros(3), nothing, 0.1; ynames = "e1")
    m = Model(NARX([Y(1) * E(1)]), d, [1.0])
    @test equation(m) == "\"e1\"[k] = 1.0 * e1[k-1] * \"e1\"[k-1] + e1[k]"
    @test equation(Model(NARX([Y(1)^2]), d, [1.0])) == "e1[k] = 1.0 * e1[k-1]^2"
end

@testset "Supplied innovations distinguish reconstruction from simulation" begin
    d = Experiment([0.0, 2, 1, -1, 0, 1, -2, 1], 0.25; id = "pulse")
    m = Model(NARX([Y(1), E(1)]), d, [0.5, -0.25])
    history = prefix(d, 1)
    free = simulate(m, length(d); history)
    forced = simulate(m, length(d); history, noise = innovations(m, d)[:, 2:end])
    explicit = simulate(m, length(d); history, noise = zeros(7))
    @test forced.values[:, 2:end] == d.y[:, 2:end]
    @test isequal(free.values, explicit.values)
    @test forced.warnings == explicit.warnings == [:supplied_innovations]
    @test isempty(free.warnings)
    @test only(metrics(forced, d)).rmse == 0
    @test only(metrics(free, d)).rmse ≈ sqrt(12 / 7)
    @test only(r for r in scorecard(m, d) if r.evaluation === :simulation).rmse ≈ sqrt(12 / 7)
end

@testset "ELS judges rank without units" begin
    n = 1000
    rng = Xoshiro(20271399)
    u, e, y = randn(rng, n), 0.1randn(rng, n), zeros(n)
    for k in 2:n
        y[k] = 0.7y[k - 1] + 0.5u[k - 1] + 0.2u[k - 1]^2 + e[k] - 0.5e[k - 1]
    end
    spec = NARX([Y(1), U(1), U(1)^2, E(1)])
    # A copy of the input with a tiny difference that Float32 cannot store.
    twin = u .+ 1.0e-9 .* randn(rng, n)
    double = NARX([Y(1), U(1, 1), U(1, 2), E(1)])
    for T in (Float32, Float64)
        record(a, b) = Experiment(T.(a .* y), T.(b .* u), 1.0)
        reference = fit(spec, record(1, 1), ELS())
        @test reference.converged && isempty(reference.warnings)
        for (a, b) in ((1.0e-6, 1), (1.0e6, 1), (1, 1.0e6), (1.0e-6, 1.0e6), (1.0e9, 1.0e-9), (1.0e-9, 1.0e9))
            r = fit(spec, record(a, b), ELS())
            @test r.converged && isempty(r.warnings) && last(r.trace).rank == 4
            @test only(r.model.equations).coefficients .* [1, b / a, b^2 / a, 1] ≈ only(reference.model.equations).coefficients rtol = (T === Float32 ? 1.0e-6 : 1.0e-8)
            s = fit(double, Experiment(T.(a .* y), T.([b .* u b .* twin]'), 1.0), ELS())
            @test (T === Float32) == (s.reason === :rank_deficient)
            @test :weak_excitation in s.warnings
            T === Float32 && @test last(s.trace).rank == 3 && :rank_deficient in only(s.model.equations).warnings
        end
    end
end
