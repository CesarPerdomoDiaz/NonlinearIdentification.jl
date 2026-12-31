module SelectionStopTests

    using Test, LinearAlgebra, Random
    using NonlinearIdentification

    struct NoIterate end
    NonlinearIdentification.fit(::NARX, ds, ::NoIterate; weighting = :rows) =
        (; model = nothing, converged = false, reason = :no_iterate, warnings = [:unavailable])

    @testset "Equation stops survive model comparison" begin
        # In the first design the second projected direction clears 2eps,
        # but its singular value relative to the first is only about 1.5eps.
        function example(id, delta; multi = true)
            y = Float32[0 10 1 0; 0 0 0 0; 0 20 2 0]
            u = Float32[1 0 0 0; 1 delta 0 0]
            Experiment(multi ? y : y[1:1, :], u, 1.0; id)
        end
        terms = NARX([U(1, 1), U(1, 2)])
        selector = FROLS(forced = [1], max_terms = 2)
        a, b = example("a", 3eps(Float32)), example("b", 1.0f0)
        candidates = (sparse = (terms, selector), constant_only = NARX([constant()]))
        trained_on_a(h) = only(f for f in h.folds if f.train_ids == ["a"])

        @testset "Two affected outputs, one warned fold, clean refit" begin
            cv = compare_direct(candidates, [a, b]; horizon = 1)
            low = tune([candidates.sparse], [a, b]; objective = :prediction)
            @test cv.chosen == cv.best == :sparse
            @test cv.summary[1].loss == only(low.history).loss
            @test cv.summary[1].failed_folds == 0
            @test cv.summary[1].numerical_failure_folds == 1
            @test cv.summary[1].acceptable && cv.summary[1].selected
            @test cv.summary[2].numerical_failure_folds == 0
            @test isempty(cv.history.constant_only.estimator_warnings)
            @test cv.refit_stops == [:budget, :zero_energy, :budget]
            @test isempty(cv.refit_warnings) && isnothing(cv.refit_failure)
            for h in (cv.history.sparse, only(low.history))
                f = trained_on_a(h)
                @test f.stops == [:numerical_failure, :zero_energy, :numerical_failure]
                @test f.ranks == [1, 1, 1] && f.conditions == ones(3)
                @test isempty(f.initial_stops)
                # The regressors differ by three units in the last place, so the
                # rank could be reversed by rounding. That is reported as well.
                @test f.warnings == h.estimator_warnings == [:numerical_failure, :rank_ambiguous]
                @test isempty(f.trajectory_warnings) && isempty(h.trajectory_warnings)
                @test f.converged && f.reason == :direct && isempty(f.message)
                @test f.selected == [[1], [1], [1]]
                @test f.coefficients == [Float32[10], Float32[0], Float32[20]]
                @test f.loss ≈ 1 / sqrt(3)
                @test only(f.scores).status == :ok && only(f.scores).nfinite == 3
                @test h.frequency[1] == [1.0, 0.5]
                other = only(g for g in h.folds if g.train_ids == ["b"])
                @test other.stops == [:budget, :zero_energy, :budget]
                @test isempty(other.warnings)
            end
            # A trajectory failure is a separate, possibly overlapping event.
            limited = compare_direct((sparse = candidates.sparse,), [a, b]; horizon = 1, limit = 1.0)
            f = trained_on_a(limited.history.sparse)
            @test f.warnings == [:numerical_failure, :rank_ambiguous]
            @test f.trajectory_warnings == [:limit_exceeded]
            @test isinf(f.loss) && f.converged
            @test only(limited.summary).failed_folds == 2
            @test only(limited.summary).numerical_failure_folds == 1
            @test isnothing(limited.chosen) && isnothing(limited.model)
            @test isempty(limited.refit_stops) && isempty(limited.refit_warnings)
        end

        @testset "Clean folds, numerical stop only on the final fit" begin
            function localgain(id, gain, sign)
                u = Float32[1 0 0 0; (1.0f0 + sign * 3eps(Float32)) 0 0 0]
                Experiment(Float32[0, gain, 0, 0], u, 1.0; id)
            end
            ds = [localgain("left", 10, 1), localgain("right", 20, -1)]
            cv = compare_direct((probe = candidates.sparse,), ds; horizon = 1)
            @test all(f -> f.stops == [:exact] && isempty(f.warnings), cv.history.probe.folds)
            @test only(cv.summary).numerical_failure_folds == 0
            @test isempty(cv.history.probe.estimator_warnings)
            @test cv.chosen == :probe && isnothing(cv.refit_failure)
            @test cv.refit_stops == [:numerical_failure] && cv.refit_warnings == [:numerical_failure, :rank_ambiguous]
            @test only(cv.model.model.equations).selected == [1]
            @test only(cv.model.model.equations).coefficients ≈ Float32[15]
        end

        @testset "No equation returned, and ordinary rank loss" begin
            flat = Experiment(ones(4), zeros(4), 1.0; id = "zero")
            driven = Experiment(ones(4), ones(4), 1.0; id = "drive")
            forced = (NARX([U(1)]), FROLS(forced = [1]))
            cv = compare_direct((probe = forced,), [flat, driven]; horizon = 1)
            f = only(filter(g -> !g.converged, cv.history.probe.folds))
            @test f.reason == :forced_term && isinf(f.loss)
            @test isempty(f.stops) && isempty(f.ranks) && isempty(f.conditions)
            @test isempty(f.initial_stops) && isempty(f.warnings)
            @test only(cv.summary).failed_folds == 1
            @test only(cv.summary).numerical_failure_folds == 0
            @test isnothing(cv.model) && isempty(cv.refit_warnings) && isempty(cv.refit_stops)
            ordinary = compare_direct((ls = NARX([constant(), U(1)]),), [flat, driven]; horizon = 1)
            @test all(
                g -> g.stops == [:rank_deficient] && g.ranks == [1] &&
                    g.conditions == [Inf] && g.warnings == [:rank_deficient], ordinary.history.ls.folds
            )
            @test only(ordinary.summary).numerical_failure_folds == 0
            @test ordinary.refit_stops == [:fixed] && isempty(ordinary.refit_warnings)
            external = tune([(NARX([U(1)]), NoIterate())], [flat, driven])
            @test isnothing(external.chosen)
            @test only(external.history).estimator_warnings == [:unavailable]
            @test all(
                g -> g.reason == :no_iterate && !g.converged && isinf(g.loss) &&
                    isempty(g.stops) && isempty(g.ranks) && isempty(g.conditions),
                only(external.history).folds
            )
        end

        @testset "Selector evidence survives iterative fitting" begin
            inputs = [example("a", 3eps(Float32); multi = false), example("b", 1.0f0; multi = false)]
            stochastic = NARX([U(1, 1), U(1, 2), E(1)])
            for cap in (Inf, 0.5)
                estimator = ELS(; selector, max_innovation = cap)
                result = tune([(stochastic, estimator)], inputs; objective = :prediction)
                h = only(result.history)
                f = trained_on_a(h)
                raw = fit(stochastic, first(inputs), estimator)
                @test f.warnings == union(raw.warnings, [:numerical_failure], only(raw.model.equations).warnings)
                @test f.converged == raw.converged && f.reason == raw.reason
                @test f.initial_stops == [:numerical_failure]
                @test count(==(:numerical_failure), f.warnings) == 1
                @test :numerical_failure in h.estimator_warnings
                @test !(:numerical_failure in h.trajectory_warnings)
                if isfinite(cap)
                    @test f.stops == [:numerical_failure]
                    @test !f.converged && f.reason == :initial_divergence && isinf(f.loss)
                    @test :not_converged in f.warnings && :unstable_initialization in f.warnings
                    @test isempty(f.selected) && isempty(f.coefficients)
                else
                    @test f.stops == [:fixed] && f.ranks == [2]
                    @test f.converged && f.reason == :converged && isfinite(f.loss)
                end
            end
        end
    end

    # Rounding that could reverse a rank was reported by a fixed fit but not always by the
    # selection, and one clear design in ten carried the warning.
    @testset "Selection reports the same doubt about the rank as a fixed fit" begin
        function near_cutoff(rng, n, p, T, reach)
            Q, V = Matrix(qr(randn(rng, n, p)).Q), Matrix(qr(randn(rng, p, p)).Q)
            weakest = p * eps(T) * exp2(reach * (2rand(rng) - 1))
            X = Q * Diagonal([1.0; exp10.(-2 .* rand(rng, p - 2)); weakest]) * V'
            X ./= transpose(norm.(eachcol(X)))
            T.(X .* transpose(exp10.(6 .* (2 .* rand(rng, p) .- 1))))
        end
        for reach in (0.6, 2.0), T in (Float32, Float64), (n, p) in ((40, 4), (24, 3))
            rng = Xoshiro(7 + p)
            doubtful = silent = clear = flagged = 0
            for _ in 1:400
                X = near_cutoff(rng, n, p, T, reach)
                d = Experiment(T.(randn(rng, n)), permutedims(X), 1.0)
                spec = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
                fixed = only(fit(spec, d).equations)
                warned = :rank_ambiguous in only(fit(spec, d, FROLS(max_terms = p)).equations).warnings
                s = svdvals(Float64.(X) ./ transpose(norm.(eachcol(X))))
                doubt, far = length(fixed.rank_range) > 1, abs(log2(s[end] / (p * eps(T) * s[1]))) > 1
                doubtful += doubt; silent += doubt && !warned
                clear += far; flagged += far && warned
            end
            @test doubtful >= 20 && silent == 0
            @test clear >= 60 && flagged == 0
        end
    end

    # An exact law plus noise at the rounding of the response. Once the law is found, another
    # term can only fit rounding, and the residual rises as often as it falls.
    @testset "A term that does not lower the residual is not kept" begin
        refused = 0
        for seed in 1:200
            rng = Xoshiro(seed)
            X = Float32.(randn(rng, 5, 12))
            y = Float32.(2X[1, :] .- X[2, :] .+ 1.0e-7 .* randn(rng, 12))
            spec = NARX([U(0, j) for j in 1:5]; contemporaneous = 1:5)
            q = only(fit(spec, Experiment(y, X, 1.0), FROLS(max_terms = 5)).equations)
            rss = [step.rss for step in q.path]
            refused += q.stop === :numerical_failure
            @test all(rss[2:end] .< rss[1:(end - 1)])
            @test sort(q.selected)[1:2] == [1, 2]
        end
        @test refused >= 20
    end

    # Small designs at the limits of the precision, kept as literals. Each one needs a
    # different safeguard.
    @testset "Refused terms are named as such" begin
        select(X, y; forced = Int[]) = only(
            fit(
                NARX([U(0, j) for j in axes(X, 2)]; contemporaneous = axes(X, 2)),
                Experiment(y, permutedims(X), 1.0), FROLS(max_terms = size(X, 2); forced)
            ).equations
        )

        # Far from an exact fit, the last term would raise the residual.
        X = [
            -1.9455889668606372 -1.9455889668606305 -1.9455889668606337
            0.586331292788296 0.586331292788304 0.5863312927883018
            0.2605189018832053 0.26051890188320004 0.2605189018831979
            -0.7412151841463792 -0.7412151841463782 -0.7412151841463823
            0.9663917016547097 0.9663917016547062 0.9663917016547094
            -0.7246522814393542 -0.7246522814393469 -0.7246522814393538
        ]
        y = [
            -2.173623856021046, -1.0398517198616988, -0.8218789246398417, -2.2933768999309994,
            1.0470689586443749, -1.1061085794834515,
        ]
        q = select(X, y; forced = [2, 3])
        @test q.selected == [2, 3] && q.stop === :numerical_failure
        # The same as a forced term is an error, not a shorter equation.
        X = [
            1.0 -0.34179854332354326 -0.3406653062071775 -0.3406653062071865 -0.3406653062071527
            1.0 -0.2223900446122012 -0.22192408658823384 -0.2219240865882069 -0.22192408658813262
            1.0 -0.5817255335929603 -0.581672968907846 -0.5816729689078531 -0.5816729689077903
            1.0 0.3002683625186001 0.30034442295003666 0.30034442295004166 0.3003444229500205
            1.0 -1.4973691034868666 -1.4967585254453002 -1.496758525445309 -1.4967585254453084
            1.0 1.169239942439858 1.1703082785770733 1.170308278577081 1.1703082785770749
            1.0 1.193662054935491 1.1941089667630125 1.1941089667630131 1.194108966762931
            1.0 1.8115933104338653 1.8114956632506845 1.8114956632506787 1.8114956632506118
        ]
        y = [
            0.48027325898343004, 0.3691143144743526, 0.7071337022923796, -0.12110306175782481,
            1.566125159645221, -0.938515716891369, -0.9605477746827163, -1.5400033408582954,
        ]
        # Or the complete equation, if the processor rounds differently.
        q = try
            select(X, y; forced = [4, 2, 3, 1])
        catch e
            e
        end
        @test q isa EstimationError ? q.reason === :forced_term : issubset(1:4, q.selected)

        # Terms that clearly depend on the others are used up. With any of the other four the smallest
        # singular value is 0.33 to 0.41 of the cutoff, so none is left.
        X = Float32[
            1.0 19.999996 19.999992 20.000006 20.000011 20.000006
            1.0 19.999992 20.000006 20.000011 20.000006 20.00002
            1.0 20.000006 20.000011 20.000006 20.00002 20.00002
            1.0 20.000011 20.000006 20.00002 20.00002 20.000017
            1.0 20.000006 20.00002 20.00002 20.000017 20.000006
            1.0 20.00002 20.00002 20.000017 20.000006 19.99999
            1.0 20.00002 20.000017 20.000006 19.99999 19.999985
        ]
        y = Float32[1.2850233, 1.2850237, 1.2850232, 1.2850243, 1.2850242, 1.285024, 1.2850233]
        q = select(X, y)
        @test q.selected == [5, 3] && q.stop === :exhausted
    end

    @testset "A stop in doubt and a stop without candidates" begin
        # The second channel copies the first up to the cutoff, where rounding decides, or below it.
        # The response needs the difference. A third channel gains little, a fourth is a clear copy.
        upper = 0
        seen = Dict(true => 0, false => 0)
        for seed in 1:60, T in (Float64, Float32), blockrows in (0, 5)
            rng = Xoshiro(seed)
            a, z, c = randn(rng, 60), randn(rng, 60), randn(rng, 60)
            z .-= (dot(z, a) / dot(a, a)) .* a
            z ./= norm(z)
            copy = a .+ norm(a) * 4eps(T) * (iseven(seed) ? 0.95 : 0.5) .* z
            X = T.([a copy c 4a 3a 0.7a a / 3])
            d = Experiment(T.(a .+ 0.3norm(a) .* z .+ 1.0e-3 .* c), permutedims(X), 1.0)
            spec(js) = NARX([U(0, j) for j in js]; contemporaneous = 1:7)
            pair = only(fit(spec(1:2), d).equations)
            pair.rank == 1 || continue
            open = last(pair.rank_range) == 2
            seen[open] += 1
            stop(js, min_err) = only(fit(spec(js), d, FROLS(; max_terms = 4, min_err); blockrows).equations)
            for js in ([1, 2], [1, 2, 4])
                q = stop(js, 0.0)
                @test length(q.selected) == 1
                # A clear copy that is refused later must not hide the doubt.
                @test (q.stop, q.warnings) == (open ? (:numerical_failure, [:rank_ambiguous]) : (:exhausted, Symbol[]))
            end
            # Nor must copies that the factor of many blocks shows as independent terms.
            q = only(fit(spec([1, 2, 5, 6, 7]), d, FROLS(max_terms = 3); blockrows = 1).equations)
            @test !(open && q.selected == [1]) || q.stop === :numerical_failure
            q = stop([1, 2, 3], 0.01)
            @test length(q.selected) == 1 && q.stop === (open ? :numerical_failure : :threshold)
            # The same if the copy itself is too weak for `min_err`, which ends the search before it is tried.
            weak = Experiment(T.(a .+ 1.0e-3 .* c), d.u, 1.0)
            q = only(fit(spec(1:2), weak, FROLS(; max_terms = 2, min_err = 0.01); blockrows).equations)
            @test (q.stop, q.warnings) == (open ? (:numerical_failure, [:rank_ambiguous]) : (:exhausted, Symbol[]))
            # A copy just above the cutoff is as doubtful as one just below. Its gain is rounding too.
            above = Experiment(weak.y, permutedims(T.([a a .+ norm(a) * 4.2eps(T) .* z])), 1.0)
            both = NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2)
            pair = only(fit(both, above).equations)
            if pair.rank == 2 && pair.rank_range == 1:2
                upper += 1
                q = only(fit(both, above, FROLS(; max_terms = 2, min_err = 0.01); blockrows).equations)
                @test (length(q.selected), q.stop, q.warnings) == (1, :numerical_failure, [:rank_ambiguous])
            end
            # Nearly dependent is not dependent. Such a term is available and too weak.
            almost = Experiment(weak.y, permutedims(T.([a a .+ norm(a) * 40eps(T) .* z])), 1.0)
            q = only(fit(both, almost, FROLS(; max_terms = 2, min_err = 0.01); blockrows).equations)
            @test length(q.selected) == 1 && q.stop === :threshold && isempty(q.warnings)
        end
        @test seen[true] >= 20 && seen[false] >= 60 && upper >= 60
        # A constant, a temperature in °C and the same in °F.
        for blockrows in (0, 64), seed in 1:3
            rng = Xoshiro(seed)
            t = 20 .+ 0.01cumsum(randn(rng, 3000))
            d = Experiment([0.0;0.3t[1:(end - 1)]] .+ 0.01randn(rng, 3000), permutedims([t 1.8t .+ 32]), 1.0)
            q = only(fit(NARX([constant(), U(1, 1), U(1, 2)]), d, FROLS(max_terms = 3); blockrows).equations)
            @test length(q.selected) == 2 && q.stop === :exhausted && isempty(q.warnings)
        end
    end

    @testset "A copy that is left over does not count as an available term" begin
        # A channel in two units. What rounding leaves of the copy passes the screen or not, and it
        # differs between blocks. Its gain is below the limit, but no other term is left.
        spec = NARX([U(0, j) for j in 1:3]; contemporaneous = 1:3)
        compared = 0
        for seed in 1:12, T in (Float64, Float32), min_err in (1.0e-6, 1.0e-4)
            rng = Xoshiro(seed)
            a, b = randn(rng, 600), randn(rng, 600)
            d = Experiment(T.(a + 0.5b + 0.1randn(rng, 600)), permutedims(T.([a 0.3048a b])), 1.0)
            for blockrows in (0, 3, 16, 200)
                q = only(fit(spec, d, FROLS(; max_terms = 3, min_err); blockrows).equations)
                clear = !(:rank_ambiguous in q.warnings)
                compared += clear
                @test length(q.selected) == 2 && 3 in q.selected
                @test q.stop === (clear ? :exhausted : :numerical_failure)
            end
            # A term that is available and too weak still ends the search at the limit.
            weak = Experiment(d.y, vcat(d.u[1:2, :], permutedims(T.(randn(rng, 600)))), 1.0)
            for blockrows in (0, 16)
                @test only(fit(spec, weak, FROLS(; max_terms = 3, min_err = 0.1); blockrows).equations).stop === :threshold
            end
        end
        @test compared >= 90
    end

    @testset "Nearly dependent kept terms keep an independent one out" begin
        # Two forced terms are just above the limit for two. It grows with the number of terms, so the
        # third and strongest one fails with them. The dictionary is not used up.
        spec = NARX([U(0, j) for j in 1:4]; contemporaneous = 1:4)
        barred = 0
        for T in (Float64, Float32), gap in 4.2:0.2:6.2, seed in 1:2
            rng = Xoshiro(seed)
            a, z, c, w = (randn(rng, 300) for _ in 1:4)
            z .-= a * (a \ z)
            d = Experiment(T.(a + 2c + 0.02w), permutedims(T.([a a .+ gap * eps(T) * norm(a) / norm(z) .* z c w])), 1.0)
            for blockrows in (0, 64), min_err in (0.0, 0.01)
                q = try
                    only(fit(spec, d, FROLS(; max_terms = 4, min_err, forced = [1, 2]); blockrows).equations)
                catch err
                    err isa EstimationError || rethrow(); continue
                end
                3 in q.selected && continue
                barred += 1
                @test q.selected == [1, 2] && q.stop === :numerical_failure && !isempty(q.warnings)
            end
        end
        @test barred >= 40
        # A weak independent term was never tried. The gain is the reason only if the term could be added.
        a, z, c, e = (randn(Xoshiro(i), 300) for i in 1:4)
        z -= a * (a \ z)
        tried = Dict(:threshold => 0, :numerical_failure => 0)
        for gap in 4.2:0.1:8.2, blockrows in (0, 64)
            d = Experiment(a + 0.1e, permutedims([a a .+ gap * eps() * norm(a) / norm(z) .* z c a]), 1.0)
            q = try
                only(fit(spec, d, FROLS(max_terms = 4, min_err = 0.1, forced = [1, 2], forbidden = [4]); blockrows).equations)
            catch err
                err isa EstimationError || rethrow(); continue
            end
            all_three = only(fit(NARX([U(0, j) for j in 1:3]; contemporaneous = 1:4), d).equations)
            tried[q.stop] += 1
            @test q.stop === (first(all_three.rank_range) == 3 ? :threshold : :numerical_failure)
            @test (:rank_ambiguous in q.warnings) || last(all_three.rank_range) < 3 || q.stop === :threshold
        end
        @test min(tried[:threshold], tried[:numerical_failure]) >= 8
        # The mixture of `a` and `b` explains a little more than `b` and is tried first. It is closer to
        # the pair, so the limit is higher and it is kept out, while `b` is not. Then nothing is left.
        used_up = 0
        for gap in 5.5:0.05:7.0, seed in (1, 5, 9)
            a, b, z, w = (randn(Xoshiro(seed + i), 300) for i in 0:3)
            foreach((v, A) -> v .-= A * (A \ v), (b, z, w), (a, [a b], [a b z]))
            foreach(normalize!, (a, b, z, w))
            d = Experiment(b .+ w, permutedims([a a .+ gap * eps() .* z a .+ b .+ 1.0e-9w b]), 1.0)
            q = try
                only(fit(spec, d, FROLS(max_terms = 4, forced = [1, 2])).equations)
            catch err
                err isa EstimationError || rethrow(); continue
            end
            q.selected == [1, 2, 4] || continue
            used_up += 1
            @test q.stop === :exhausted
        end
        @test used_up >= 10
        # A strong mixture is refused, and the term left is independent and too weak. The mixture stays
        # the reason if it is farther from the pair than rounding can feign, which is about 1.4/gap here.
        refused = near = 0
        for gap in 20.0:10.0:190.0, seed in 1:4, distance in (2.8 / gap, 0.2 / gap)
            a, b, z, w = (randn(Xoshiro(100i + seed), 300) for i in 0:3)
            foreach((v, A) -> v .-= A * (A \ v), (b, z, w), (a, [a b], [a b z]))
            foreach(normalize!, (a, b, z, w))
            d = Experiment(b .+ 0.001w, permutedims([a a .+ gap * eps() .* z z .+ distance .* b w]), 1.0)
            q = try
                only(fit(spec, d, FROLS(max_terms = 4, forced = [1, 2], min_err = 0.01)).equations)
            catch err
                err isa EstimationError || rethrow(); continue
            end
            three = only(fit(NARX([U(0, j) for j in 1:3]; contemporaneous = 1:4), d).equations)
            four = only(fit(NARX([U(0, j) for j in (1, 2, 4)]; contemporaneous = 1:4), d).equations)
            last(three.rank_range) == 2 && first(four.rank_range) == 3 || continue
            distance > 1 / gap ? (refused += 1) : (near += 1)
            @test q.selected == [1, 2] && q.stop === (distance > 1 / gap ? :numerical_failure : :threshold)
        end
        @test min(refused, near) >= 20
        # A term that resembles one of the pair and has a share of its own. Rounding cannot take that away,
        # however close the pair is, so the dictionary is not used up.
        barred = 0
        for T in (Float64, Float32), own in (0.03, 0.3), blockrows in (0, 64), seed in 1:8
            rng = Xoshiro(seed)
            a, z, w = (randn(rng, 300) for _ in 1:3)
            foreach((v, A) -> v .-= A * (A \ v), (z, w), (a, [a z]))
            foreach(normalize!, (a, z, w))
            d = Experiment(T.(a .+ w), permutedims(T.([a a .+ 4.8eps(T) .* z a .+ own .* w w])), 1.0)
            q = try
                only(fit(spec, d, FROLS(max_terms = 3, forced = [1, 2], forbidden = [4]); blockrows).equations)
            catch err
                err isa EstimationError || rethrow(); continue
            end
            q.selected == [1, 2] || continue
            barred += 1
            @test q.stop === :numerical_failure
        end
        @test barred >= 20
    end

    @testset "Two close channels and their difference" begin
        # The difference adds nothing. Its computed distance from the other two is rounding, magnified by
        # their condition, and every further block adds to it.
        spec = NARX([U(0, j) for j in 1:3]; contemporaneous = 1:3)
        options(min_err) = FROLS(; max_terms = 3, forced = [1, 2], min_err)
        for (T, spreads) in ((Float64, (1.0e-7, 1.0e-8, 1.0e-10, 1.0e-12, 1.0e-14)), (Float32, (1.0e-3, 1.0e-4, 1.0e-5))), spread in spreads,
                (n, blockrows) in ((400, 0), (400, 7), (20000, 1)), min_err in (0.0, 0.01)
            rng = Xoshiro(n + blockrows)
            a = T.(randn(rng, n))
            b = T.(a .+ spread .* randn(rng, n))
            d = Experiment(T.(a .+ 0.1randn(rng, n)), permutedims([a b b .- a]), 1.0)
            q = only(fit(spec, d, options(min_err); blockrows).equations)
            @test q.selected == [1, 2] && q.stop === :exhausted && !(:rank_ambiguous in q.warnings)
            # Record weights and online updates round the columns once more.
            n == 400 || continue
            q = only(fit(spec, d, options(min_err); blockrows, weighting = :records).equations)
            @test q.stop === :exhausted
            online = OnlineQR(spec, d)
            push!(online, d)
            T === Float64 && @test only(fit(online, options(min_err)).equations).stop === :exhausted
        end
        # A pair that no rank decision suspects can still keep out a term just above sqrt(eps).
        a, z, w, e = (randn(Xoshiro(i), 300) for i in 1:4)
        foreach((v, A) -> v .-= A * (A \ v), (z, w), (a, [a z]))
        foreach(normalize!, (a, z, w))
        for (own, stop) in ((2.1e-8, :numerical_failure), (1.0e-8, :exhausted)), min_err in (0.0, 0.01)
            d = Experiment(a .+ 0.01e, permutedims([a a .+ 5.0e-8z z .+ own .* w]), 1.0)
            q = only(fit(spec, d, options(min_err)).equations)
            @test q.selected == [1, 2] && q.stop === stop && isempty(setdiff(q.warnings, [:ill_conditioned]))
        end
        # In blocks of one row the computed distance is above sqrt(eps) in both cases.
        a, z, w = (randn(Xoshiro(i), 20000) for i in 1:3)
        foreach((v, A) -> v .-= A * (A \ v), (z, w), (a, [a z]))
        foreach(normalize!, (a, z, w))
        for (own, stop) in ((2.1e-8, :numerical_failure), (1.0e-8, :exhausted))
            d = Experiment(a .+ 0.01w, permutedims([a a .+ 5.0e-8z z .+ own .* w]), 1.0)
            @test only(fit(spec, d, options(0.01); blockrows = 1).equations).stop === stop
        end
        # With a little of its own the rank of all three is open, also for one row per block.
        a, z, w, e = (randn(Xoshiro(i), 20000) for i in 1:4)
        b = a .+ 1.0e-10z
        open = 0
        for own in exp10.(-5.2:0.01:-4.6)
            d = Experiment(a .+ 0.1e, permutedims([a b (b .- a) .+ 1.0e-10own .* w]), 1.0)
            length(only(fit(spec, d).equations).rank_range) > 1 || continue
            open += 1
            for blockrows in (0, 1, 16)
                q = only(fit(spec, d, options(0.01); blockrows).equations)
                @test q.stop === :numerical_failure && :rank_ambiguous in q.warnings
            end
        end
        @test open >= 2
    end

    @testset "Rounding of one tiny column is enough for a doubt" begin
        # Two channels differ by one step of the smallest number in every sample. That is less than two
        # roundings of the length, but half a step more in each sample can make them independent.
        # One channel or both are that small, and either may be kept first.
        for T in (Float64, Float32), sizes in ((1, 1), (1, 0), (0, 1)), order in ([1], [2]), n in (16, 64)
            signs, steps = repeat([1, 1, -1, -1], n ÷ 4), repeat([1, -1], n ÷ 2)
            whole = round(Int, 1.02 / 2eps(T))
            tiny(k) = T.(ldexp.(Float64.(k), exponent(nextfloat(zero(T)))))
            near, other = tiny(whole * signs .+ steps), tiny(whole * signs)
            x = [isone(first(sizes)) ? near : T.(whole * signs .+ steps) isone(last(sizes)) ? other : T.(whole * signs)]
            d = Experiment(T.(signs ./ 1024 .+ cos.(1:n) ./ 2^14), permutedims(x), 1.0)
            q = only(fit(NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2), d, FROLS(max_terms = 2, forced = order)).equations)
            r = only(fit(NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2), d).equations)
            @test r.rank_range == 1:2 && :rank_ambiguous in r.warnings
            @test (q.selected, q.stop, q.warnings) == (order, :numerical_failure, [:rank_ambiguous])
            # The same signal, once in full and once in some 16 steps of the smallest number. What is
            # left of the copy is long, but only rounding, and the limit for the gain does not hide it.
            # Beside a large response the gain of the tiny copy is above the largest number. That only
            # matters if the copy is kept.
            first(sizes) == last(sizes) && continue
            a, c = randn(Xoshiro(n), n), randn(Xoshiro(n + 1), n)
            x = [isone(first(sizes)) ? tiny(round.(16a)) : T.(a) isone(last(sizes)) ? tiny(round.(16a)) : T.(a)]
            for blockrows in (0, 5), power in (0, T === Float64 ? -300 : -60)
                d = Experiment(T.(ldexp.(a .+ 0.1c, power)), permutedims(x), 1.0)
                search() = only(
                    fit(
                        NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2), d,
                        FROLS(; max_terms = 2, forced = order, min_err = 0.5); blockrows
                    ).equations
                )
                if isone(sizes[only(order)]) && iszero(power)
                    @test_throws "coefficient overflow" search()
                else
                    q = search()
                    @test (q.selected, q.stop, q.warnings) == (order, :numerical_failure, [:rank_ambiguous])
                end
            end
        end
    end

    @testset "A term that a block rounds away is not forgotten" begin
        # Steps of the smallest number, in blocks of five rows. The factor loses the third channel once
        # the second is kept, or the other way round, while the records leave its rank open.
        seen = 0
        for (T, steps) in (
                    (Float32, [1 1 1; 2 1 1; 0 0 1]),
                    (Float64, [1 1 1; 2 2 2; 0 1 0; 3 3 3; 1 1 1; 1 0 0; 2 1 1; 2 2 2]),
                ), seed in 1:30
            rng = Xoshiro(seed)
            rows = [steps; zeros(Int, 12, 3)][randperm(rng, size(steps, 1) + 12), :]
            d = Experiment(T.(randn(rng, size(rows, 1)) .* (T === Float64 ? 1.0e-60 : 1.0e-12)), permutedims(rows .* nextfloat(zero(T))), 1.0)
            spec = NARX([U(0, j) for j in 1:3]; contemporaneous = 1:3)
            @test only(fit(spec, d).equations).rank_range == 1:3
            q = only(fit(spec, d, FROLS(max_terms = 3); blockrows = 5).equations)
            length(q.selected) == 3 && continue
            seen += length(q.selected) == 2
            @test q.stop === :numerical_failure && :rank_ambiguous in q.warnings
        end
        @test seen >= 5
        # A constant and one pulse of the smallest number. The block holds only zeros for the pulse.
        u = nextfloat(0.0)
        for level in (1, 2), n in (12, 40), idle in (false, true)
            X = [fill(level * u, n) [i == 1 && !idle ? u : 0.0 for i in 1:n]]
            d = Experiment(1.0e-60randn(Xoshiro(n), n), permutedims(X), 1.0)
            q = only(fit(NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2), d, FROLS(max_terms = 2); blockrows = 4).equations)
            @test (q.selected, q.stop, q.warnings) == (idle ? ([1], :exhausted, Symbol[]) : ([1], :numerical_failure, [:rank_ambiguous]))
            # The same if an ordinary channel is left that is too weak for `min_err`. A constant of one step
            # is so coarse that its own rank beside that channel can be open.
            for seed in (level == 1 ? () : 1:8)
                rng = Xoshiro(seed)
                d = Experiment(1.0e-60(1 .+ 0.1randn(rng, n)), permutedims([X randn(rng, n)]), 1.0)
                q = only(fit(NARX([U(0, j) for j in 1:3]; contemporaneous = 1:3), d, FROLS(max_terms = 3, forced = [1], min_err = 0.5); blockrows = 4).equations)
                @test (q.selected, q.stop, q.warnings) == (idle ? ([1], :threshold, Symbol[]) : ([1], :numerical_failure, [:rank_ambiguous]))
            end
        end
        # The rank check itself turns a term away with an open rank, and a later one is kept. That takes
        # signals of about a million steps, which differ by single ones.
        remembered = 0
        for seed in 1:1500
            rng = Xoshiro(seed)
            n, p, top = 12, rand(rng, 3:4), rand(rng, (3, 1000, 10^6))
            A = zeros(Int, n, p)
            rows = randperm(rng, n)[1:rand(rng, 3:9)]
            A[rows, 1] = rand(rng, -top:top, length(rows))
            for j in 2:p
                A[:, j] = rand(rng, 1:4) == 1 ? rand(rng, -top:top, n) .* (rand(rng, n) .< 0.3) :
                    A[:, rand(rng, 1:(j - 1))] .* rand(rng, (1, 1, 2))
                A[rand(rng, 1:n, rand(rng, 0:2)), j] .+= rand(rng, (-1, 1))
            end
            any(c -> all(iszero, c), eachcol(A)) && continue
            d = Experiment(1.0e-60randn(rng, n), permutedims(A .* nextfloat(0.0)), 1.0)
            spec(js) = NARX([U(0, j) for j in js]; contemporaneous = 1:p)
            for blockrows in (0, 5)
                q = only(fit(spec(1:p), d, FROLS(max_terms = p); blockrows).equations)
                q.stop in (:exhausted, :numerical_failure) || continue
                k = length(q.selected)
                open = any(j -> last(only(fit(spec([q.selected;j]), d).equations).rank_range) > k, setdiff(1:p, q.selected))
                remembered += open && k > 1
                @test !open || q.stop === :numerical_failure
            end
        end
        @test remembered >= 40
    end

    @testset "What rounding can feign follows from the coefficients of a term" begin
        # The size of the coefficients that form the last column of unit length from the others. An
        # independent least squares fit in 256 bits, for columns of unlike lengths and a close pair.
        for T in (Float64, Float32), p in 2:4, gap in (1.0, 1.0e-3), seed in 1:5
            A = T.(randn(Xoshiro(seed), 30, p) .* [1.0 1.9 1.3 0.6][:, 1:p])
            A[:, 1] = A[:, 2] .+ T(gap) .* A[:, 1]
            F = svd(Float64.(A))
            U = setprecision(() -> BigFloat.(A) ./ transpose([norm(BigFloat.(c)) for c in eachcol(A)]), BigFloat, 256)
            exact = setprecision(() -> norm((U[:, 1:(end - 1)]'U[:, 1:(end - 1)]) \ (U[:, 1:(end - 1)]'U[:, end])), BigFloat, 256)
            @test NonlinearIdentification._last_share(F.V, F.S, norm.(eachcol(A))) ≈ Float64(exact) rtol = 1.0e-6
        end
        # So a close pair decides the same in all units. The bound is near own*gap = 1.4eps here.
        spec = NARX([U(0, j) for j in 1:3]; contemporaneous = 1:3)
        Q = Matrix(qr(randn(Xoshiro(1), 60, 3)).Q)
        for (own, stop) in ((0.7, :exhausted), (2.8, :numerical_failure)), units in ([1, 1, 1], [1, 1, 1.9], [1.9, 1.9, 1], [1.0e3, 1, 1.0e-3], [1.0e-3, 1, 1.0e3])
            X = [Q[:, 1] Q[:, 1] .+ 2.0f-5 .* Q[:, 2] Q[:, 2] .+ own * eps(Float32) / 2.0f-5 .* Q[:, 3]] .* units'
            d = Experiment(Float32.(Q[:, 1] .+ 0.001Q[:, 3]), permutedims(Float32.(X)), 1.0)
            q = only(fit(spec, d, FROLS(max_terms = 3, forced = [1, 2], min_err = 0.01)).equations)
            @test q.selected == [1, 2] && q.stop === stop
        end
    end

    @testset "The energy of the response must be a finite number" begin
        y, u = randn(Xoshiro(1), 40), randn(Xoshiro(2), 40)
        spec = NARX([constant(), U(1)])
        @test length(only(fit(spec, Experiment(1.0e153y, u, 1.0), FROLS(max_terms = 2)).equations).selected) == 2
        err = try
            fit(spec, Experiment(1.0e154y, u, 1.0), FROLS(max_terms = 2)); nothing
        catch e
            e
        end
        @test err isa EstimationError && err.reason === :overflow
    end

end # module

# A nearly dependent term can have the largest computed gain and still not reduce the residual, because its
# coefficients are large. That used to end the search with independent terms untried, in a fifth of these records.
@testset "A step that does not reduce the residual leaves the other terms their turn" begin
    aside = 0
    for seed in 1:300
        rng = Xoshiro(seed)
        n, p = 7, 5
        Q = Matrix(qr(randn(rng, n, n)).Q)
        # Terms 1 and 2 are nearly equal. The response is almost all along a direction that no term has.
        A = Q[:, 1:p]
        A[:, 2] = A[:, 1] .+ 5eps() .* rand(rng, (1.1, 1.5, 2.0, 3.0)) .* Q[:, 2]
        y = Q[:, 7] .+ Q[:, 1:p] * (1.0e-3 .* randn(rng, p))
        spec, d = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p), Experiment(y, permutedims(A), 1.0)
        q, whole = (only(fit(spec, d, s).equations) for s in (FROLS(max_terms = p, min_err = 0), LeastSquares()))
        both = issubset(1:2, q.selected)
        @test both || issubset(3:p, q.selected)
        both && continue
        # The reason says if the term that was set aside can still be independent, by the fit of all terms.
        aside += 1
        @test q.stop === (last(whole.rank_range) == p ? :numerical_failure : :exhausted)
        @test length(whole.rank_range) == 1 || :rank_ambiguous in q.warnings
    end
    @test aside > 50
end

# Such a step used to leave its residual behind, and the next choice went by that one.
@testset "The choice after a refused step goes by the residual of the kept terms" begin
    NI = NonlinearIdentification
    function pair(seed, n, p)
        rng = Xoshiro(seed)
        Q = Matrix(qr(randn(rng, n, n)).Q)
        A = Q[:, 1:p]
        A[:, 2] = A[:, 1] .+ 5eps() .* rand(rng, (1.1, 1.5, 2.0, 3.0)) .* Q[:, 2]
        return rng, Q, A
    end
    refused = 0
    for seed in 1:300
        rng, Q, A = pair(seed, 7, 5)
        y = Q[:, 7] .+ Q[:, 1:5] * (1.0e-3 .* randn(rng, 5))
        P = NI._Candidates(A, y, [U(0, j) for j in 1:5], sum(abs2, y), fill(false, 5), nothing, nothing, nothing, 1, false, false)
        S = NI._start_selection(P, nothing)
        @test NI._try_term!(S, P, 1, 1, false, false) === :kept
        before = copy(S.residual)
        NI._try_term!(S, P, 2, 2, false, false) === :refused || continue
        # Only the steps that the rank check accepts and the residual does not.
        refused += last(NI._solve(A[:, 1:2], y, P.ts[1:2], LeastSquares())).rank == 2
        @test S.residual == before && S.selected == [1]
    end
    @test refused > 20
    # A record in which it chose a worse last term. Rounding decides if the step is refused, so another processor may not show it.
    rng, Q, A = pair(1424, 12, 8)
    y = Q[:, 12] .* rand(rng, (0.01, 1.0)) .+ Q[:, 1:8] * (rand(rng, (1.0e-3, 0.1, 1.0)) .* randn(rng, 8))
    d = Experiment(y, permutedims(A), 1.0)
    q = only(fit(NARX([U(0, j) for j in 1:8]; contemporaneous = 1:8), d, FROLS(max_terms = 4)).equations)
    left(kept) = norm(y - A[:, kept] * (A[:, kept] \ y))
    others = setdiff(3:8, q.selected)
    @test left(q.selected) <= minimum(j -> left([q.selected[1:(end - 1)]; j]), others) * (1 + 1.0e-9)
end

# An independent term that was set aside must not hide that another one has an open rank.
@testset "All terms that were set aside count for the warning" begin
    seen = 0
    for seed in 1:200
        rng = Xoshiro(seed)
        n, p = 14, 12
        Q = Matrix(qr(randn(rng, n, n)).Q)
        A = Q[:, 1:p]
        for k in 1:6
            A[:, 2k] = A[:, 2k - 1] .+ p * eps() .* rand(rng, (0.9, 1.0, 1.1, 3.0)) .* Q[:, 2k]
        end
        y = Q[:, 14] .+ Q[:, 1:p] * (1.0e-3 .* randn(rng, p))
        spec, d = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p), Experiment(y, permutedims(A), 1.0)
        q = only(fit(spec, d, FROLS(max_terms = p, min_err = 0)).equations)
        for j in setdiff(1:p, q.selected)
            more = NARX([U(0, k) for k in [q.selected;j]]; contemporaneous = 1:p)
            range = only(fit(more, d).equations).rank_range
            first(range) <= length(q.selected) < last(range) || continue
            seen += 1
            @test :rank_ambiguous in q.warnings
        end
    end
    @test seen > 100
end

# A refused pair is dependent, or so close that its step does not reduce the residual. Both errors have to say if
# the rank is open, as the fit of the two terms does.
@testset "Every refusal of forced terms names an open rank" begin
    seen = Dict{Tuple{Bool, Bool}, Int}()
    for seed in 1:600, T in (Float64, Float32)
        rng = Xoshiro(seed)
        n = 7
        Q = Matrix(qr(randn(rng, n, n)).Q)
        gap = 2.0^(2.6rand(rng) - 1.3)
        A = T.([Q[:, 1] .+ 2eps(T) * gap .* Q[:, 2] Q[:, 1] .- 2eps(T) * gap .* Q[:, 2]])
        y = T.(Q[:, 7] .+ Q[:, 1:2] * (1.0e-3 .* randn(rng, 2)))
        spec, d = NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2), Experiment(y, permutedims(A), 1.0)
        both = only(fit(spec, d).equations)
        for blockrows in (0, 3)
            err = try
                fit(spec, d, FROLS(max_terms = 2, forced = [1, 2]); blockrows); nothing
            catch e
                e
            end
            isnothing(err) && continue
            @test err isa EstimationError && err.reason === :forced_term
            open = :rank_ambiguous in both.warnings
            blockrows == 0 && @test occursin("rounding", err.message) == open
            open && @test occursin("rounding", err.message)
            key = (occursin("too close", err.message), open)
            seen[key] = get(seen, key, 0) + 1
        end
    end
    # Both errors, each with an open and with a clear rank.
    @test length(seen) == 4 && all(>(5), values(seen))
end
