using Test, LinearAlgebra, NonlinearIdentification

@testset "Replaying weak blocked designs" begin
    pair = NARX([U(0), U(0, 2)]; contemporaneous = [1, 2])
    affine = NARX([U(0), constant(), U(0, 2)]; contemporaneous = [1, 2])
    eq(m) = only(m.equations)

    @testset "Known affine null space and ridge in physical units" begin
        for T in (Float32, Float64)
            n = 8192
            x = T.([((1253k + 17) % 2048 - 1024) / 1024 for k in 1:n])
            noise = T.([((2039k + 37) % 8192 - 4096) / 32768 for k in 1:n])
            y = T(0.25) .+ T(1.5) * x .+ noise
            xf, yf = Float64.(x), Float64.(y)
            g, c = [xf ones(n)] \ yf
            tol = 128eps(T)
            for (a, b) in ((0, 1), (0, -2), (0, 3), (1, 1))
                u = permutedims([x T(a) .+ T(b) * x])
                d = Experiment(y, u, 1.0)
                t = (a * c + b * g) / (1 + a^2 + b^2)
                reference = [g - b * t, c - a * t, t]
                dense = eq(fit(affine, d))
                @test dense.rank == 2
                for blockrows in (16, 257), method in (:auto, :qr, :svd)
                    estimate = eq(fit(affine, d, LeastSquares(; method); blockrows))
                    @test estimate.rank == 2
                    @test estimate.stop == :rank_deficient && isinf(estimate.condition)
                    @test estimate.coefficients ≈ reference atol = tol rtol = 0
                    @test estimate.coefficients ≈ dense.coefficients atol = tol rtol = 0
                end
            end

            # Put the intercept in the middle. An identity penalty in the
            # rotated coordinates incorrectly shrinks the physical intercept.
            d = Experiment(y, permutedims([x 1 .+ x]), 1.0)
            X = [xf ones(n) 1 .+ xf]
            for penalize_intercept in (false, true), method in (:auto, :qr, :svd)
                ridge = 1024.0
                P = Diagonal([1.0, Float64(penalize_intercept), 1.0])
                reference = [X;sqrt(ridge) * P] \ [yf;zeros(3)]
                ls = LeastSquares(; method, ridge, penalize_intercept)
                estimate = eq(fit(affine, d, ls; blockrows = 23))
                @test estimate.rank == 2 && isinf(estimate.condition)
                @test estimate.coefficients ≈ reference atol = tol rtol = 0
                @test estimate.coefficients ≈ eq(fit(affine, d, ls)).coefficients atol = tol rtol = 0
            end
        end
    end

    @testset "Ridge projection sees the unrotated free column" begin
        x = repeat([1.0, -1.0, 1.0, -1.0], 256)
        d = Experiment(fill(3.0, length(x)), permutedims([x 1 .+ x]), 1.0)
        tiny = ldexp.(x, -600)
        large = ldexp.(x, 600)
        dsmall = Experiment(large, permutedims([tiny tiny]), 1.0)
        for blockrows in (0, 16, 256), method in (:auto, :qr, :svd)
            e = eq(fit(affine, d, LeastSquares(; method, ridge = 1.0e40); blockrows))
            @test e.rank == 2 && isinf(e.condition)
            @test e.coefficients ≈ [0.0, 3.0, 0.0] atol = 1.0e-12 rtol = 0
            # Here X'y=[n,n], while 1 + 2n*2^-1200 rounds to one.
            q = eq(fit(pair, dsmall, LeastSquares(; method, ridge = 1.0); blockrows))
            @test q.rank == 1
            @test q.coefficients ≈ fill(Float64(length(x)), 2) rtol = 1.0e-12
        end
        # A report has no response column to fit, even during replay.
        unused = Experiment(fill(floatmax(Float64), length(x)), permutedims([x x]), 1.0)
        @test design_report(pair, unused; blockrows = 16).rank == 1
    end

    @testset "Block capacity, repeatable callbacks and error propagation" begin
        n = 1024
        x = repeat([1.0, -1.0, 1.0, -1.0], n ÷ 4)
        z = repeat([1.0, 1.0, -1.0, -1.0], n ÷ 4)
        calls = Ref(0)
        counter(v) = (calls[] += 1; v)
        spec = NARX([basis(:count, counter, U(0)), U(0, 2)]; contemporaneous = [1, 2])
        blockrows = 9
        budget = (blockrows + 3) * 3 * sizeof(Float64)
        for (u, count) in ((x, 2n), (z, n))
            d = Experiment(x, permutedims([x u]), 1.0)
            for f in (fit, design_report)
                calls[] = 0
                @test_throws ArgumentError f(spec, d; blockrows, max_bytes = budget - 1)
                @test calls[] == 0
                f(spec, d; blockrows, max_bytes = budget)
                @test calls[] == count
                for block in (0, n - 1, n)
                    calls[] = 0
                    f(spec, d; blockrows = block)
                    @test calls[] == n
                end
            end
        end
        d = Experiment(x, permutedims([x x]), 1.0)
        calls[] = 0
        fit(spec, d, FROLS(max_terms = 1); blockrows)
        @test calls[] == n
        # A domain failure during replay follows the same contract as the
        # first pass. The callback below deliberately fails on a second call.
        bad(v) = (calls[] += 1; calls[] > n ? throw(DomainError(v)) : v)
        broken = NARX([basis(:bad, bad, U(0)), U(0, 2)]; contemporaneous = [1, 2])
        for f in (fit, design_report)
            calls[] = 0
            err = try
                f(broken, d; blockrows)
            catch e
                e
            end
            @test err isa EstimationError && err.reason == :undefined_term
        end
    end

    @testset "Dynamic range before the first block QR" begin
        for (T, powers) in (
                (Float32, (-149, -140, -80, 80, 126)),
                (Float64, (-1074, -1060, -600, 600, 1022)),
            )
            base = repeat(T[1, -1, 1, -1], 256)
            for k in powers
                x = ldexp.(base, k)
                d = Experiment(x, permutedims([x x]), 1.0)
                dense = eq(fit(pair, d))
                for blockrows in (16, 256)
                    e = eq(fit(pair, d; blockrows))
                    @test e.rank == dense.rank == 1
                    @test e.coefficients ≈ [0.5, 0.5] rtol = 64eps(T)
                    @test e.coefficients ≈ dense.coefficients rtol = 64eps(T)
                    r = design_report(pair, d; blockrows)
                    @test r.rank == 1
                    @test r.singular_values[1] ≈ sqrt(2.0) rtol = 64eps(T)
                    @test r.columns[1].maximum == maximum(x)
                end
            end
            # A larger signal appears after several compressions. The
            # previous factor and the fresh rows must now use the same units.
            h = T === Float32 ? 80 : 600
            for x in ([ldexp.(base, -h);base], [base;ldexp.(base, h)])
                y = ldexp.(x, -2)
                d = Experiment(y, permutedims([x x]), 1.0)
                @test eq(fit(pair, d; blockrows = 32)).coefficients ≈ [0.125, 0.125] rtol = 64eps(T)
            end
            # At this wider separation no unit-sized common binary shift
            # preserves the first nonzero rows. Refuse silent erasure.
            x = [ldexp.(base, -h);base;ldexp.(base, h)]
            d = Experiment(x, permutedims([x x]), 1.0)
            err = try
                fit(pair, d; blockrows = 32)
            catch e
                e
            end
            @test err isa EstimationError && err.reason == :underflow
            # Different exponents for X and y also occur without a weak
            # flag. The original coefficient units must survive that path.
            d = Experiment(base, ldexp.(base, -h), 1.0)
            spec = NARX([U(0)]; contemporaneous = [1])
            @test only(eq(fit(spec, d; blockrows = 13)).coefficients) ≈ ldexp(one(T), h) rtol = 64eps(T)
        end
    end

    @testset "Warm-up, promoted terms, record weights and standardized probes" begin
        function trial(T, n, id)
            x = T.([((1253k + 17) % 2048 - 1024) / 1024 for k in 1:n])
            y = T.(0.125 .+ 0.75 .* circshift(x, 3) .- 0.25 .* circshift(x, 3) .^ 2)
            Experiment(y, permutedims([x 2x]), 1.0; id)
        end
        a = trial(Float32, 129, "first")
        b = trial(Float64, 1504, "second")
        ds = [a, b]
        lag = NARX([constant(), U(1), U(1, 2), basis(:quad, abs2, U(1))]; warmup = 4)
        for weighting in (:rows, :records), preprocess in (:none, :standardize)
            for solver in (LeastSquares(), LeastSquares(ridge = 0.25))
                dense = fitdirect(lag, ds, solver; horizon = 3, preprocess, weighting)
                block = fitdirect(lag, ds, solver; horizon = 3, preprocess, weighting, blockrows = 11)
                @test block.warmup == dense.warmup == 4
                @test eq(block.model).rank == eq(dense.model).rank == 3
                @test eq(block.model).coefficients ≈ eq(dense.model).coefficients atol = 2.0e-12
                @test eltype(eq(block.model).coefficients) == Float64
            end
        end
        probe = trial(Float64, 40, "probe")
        probe.u[2, 10] += 1
        for preprocess in (:none, :standardize)
            opts = (; horizon = 3, preprocess, probe, probe_leverage = true)
            r = design_report(lag, ds; opts...)
            s = design_report(lag, ds; opts..., blockrows = 17)
            @test s.nrows == r.nrows == length(a) + length(b) - 12
            @test s.rank == r.rank == 3
            @test s.singular_values ≈ r.singular_values rtol = 1.0e-12
            @test getproperty.(s.columns, :minimum) == getproperty.(r.columns, :minimum)
            @test getproperty.(s.columns, :maximum) == getproperty.(r.columns, :maximum)
            @test getproperty.(s.probes, :relative_residual) ≈ getproperty.(r.probes, :relative_residual) atol = 2.0e-12
            @test maximum(getproperty.(s.probes, :relative_residual)) > 0.01
            @test all(ismissing, getproperty.(s.probes, :leverage))
        end
    end

    @testset "IV replays both partitions in one augmented matrix" begin
        x = repeat([1.0, -1.0, 0.0, 0.0], 1024)
        z = repeat([0.0, 0.0, 1.0, -1.0], 1024)
        delta = 2.0^-30
        y = circshift(z, 1)
        u = permutedims([x .+ delta * z x .- delta * z x z 2x])
        d = Experiment(y, u, 1.0)
        weak = NARX([U(1), U(1, 2)])
        strong = NARX([U(1, 3), U(1, 4)])
        instruments = [U(1, 3), U(1, 4), U(1, 5)]
        for (spec, iv) in ((weak, instruments[1:2]), (weak, instruments), (strong, instruments))
            for weighting in (:rows, :records)
                expected = fitiv(spec, d; instruments = iv, weighting)
                blockrows = 23
                p = 2 + length(iv) + 1
                budget = (blockrows + p) * p * sizeof(Float64)
                @test_throws ArgumentError fitiv(
                    spec, d; instruments = iv, weighting, blockrows,
                    max_bytes = budget - 1
                )
                result = fitiv(spec, d; instruments = iv, weighting, blockrows, max_bytes = budget)
                @test result.instrument_rank == expected.instrument_rank == 2
                @test result.canonical_cosines ≈ expected.canonical_cosines atol = 1.0e-11
                @test result.strength ≈ 1 atol = 1.0e-11
                @test result.projected_condition ≈ expected.projected_condition rtol = 2.0e-6
                @test eq(result.model).coefficients ≈ eq(expected.model).coefficients rtol = 2.0e-6
                a, b = eq(result.model).coefficients
                if spec === weak
                    @test delta * (a - b) ≈ 1 atol = 2.0e-11
                    @test abs(a + b) < 1.0e-6
                else
                    @test [a, b] ≈ [0.0, 1.0] atol = 1.0e-11
                end
            end
        end
        for blockrows in (0, 16, 256)
            err = try
                fitiv(weak, d; instruments, rtol = 2delta, blockrows)
            catch e
                e
            end
            @test err isa EstimationError && err.reason == :unidentified
            # A proportional copy cannot supply another independent IV.
            err = try
                fitiv(strong, d; instruments = [U(1, 3), U(1, 5)], blockrows)
            catch e
                e
            end
            @test err isa EstimationError && err.reason == :unidentified
        end
        for power in (-1074, -600, 600, 1021)
            tiny = ldexp.(x, power)
            d = Experiment(circshift(tiny, 1), permutedims([tiny 2tiny]), 1.0)
            iv = fitiv(NARX([U(1)]), d; instruments = [U(1), U(1, 2)], blockrows = 31)
            @test iv.instrument_rank == 1
            @test only(eq(iv.model).coefficients) ≈ 1 atol = 1.0e-12
        end
    end

    @testset "Excitation after a silent first block" begin
        for T in (Float32, Float64)
            n = 4096
            x = repeat(T[1, -1, 0, 0], n ÷ 4)
            z = repeat(T[0, 0, 1, -1], n ÷ 4)
            x[1:1024] .= z[1:1024] .= zero(T)
            # Sum and difference coordinates have singular ratio delta.
            # The strict cutoff is 2eps(T). Test both sides independently.
            for delta in T[0, eps(T), 3eps(T), 8eps(T), sqrt(eps(T)) / 4]
                d = Experiment(z, permutedims([x .+ delta * z x .- delta * z]), 1.0)
                dense = eq(fit(pair, d))
                truth = 1 + Int(delta > 2eps(T))
                @test dense.rank == truth
                for blockrows in (16, 256)
                    e = eq(fit(pair, d; blockrows))
                    @test e.rank == truth
                    @test design_report(pair, d; blockrows).rank == truth
                    if truth == 1
                        @test isinf(e.condition)
                    elseif delta == sqrt(eps(T)) / 4
                        @test e.condition ≈ 1 / delta rtol = 16sqrt(eps(T))
                        @test e.condition ≈ dense.condition rtol = 16sqrt(eps(T))
                        @test e.coefficients ≈ dense.coefficients rtol = 16sqrt(eps(T))
                        @test delta * (e.coefficients[1] - e.coefficients[2]) ≈ 1 rtol = 16sqrt(eps(T))
                        @test design_report(pair, d; rtol = 2delta, blockrows).rank == 1
                        @test design_report(pair, d; rtol = delta / 2, blockrows).rank == 2
                    end
                end
            end
        end
    end
end
