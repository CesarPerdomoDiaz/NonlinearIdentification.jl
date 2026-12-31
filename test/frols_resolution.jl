module FROLSResolutionTests
using Test, Random, NonlinearIdentification

function response(y, X; id = "trial")
    return Experiment([zero(eltype(y));y], hcat(X, zeros(eltype(X), size(X, 1))), 0.1; id)
end

function forced_reason(s, d, opt, b)
    return try
        fit(s, d, opt; blockrows = b)
        :accepted
    catch err
        err isa EstimationError || rethrow()
        err.reason
    end
end

@testset "FROLS resolution and support" begin
    @testset "Physical scale, declared indices and explicit ERR" begin
        # Same 256 eligible rows and admissible columns in each dictionary.
        B = Float32(2^23)
        u = Float32[isodd(count_ones(mod(k - 64, 256))) ? 1 : -1 for k in 1:320]
        d = Experiment([B; B .+ 6.0f0 .* u[1:(end - 1)]], u, 0.01)
        compact = NARX([constant(), U(1)]; warmup = 64)
        padded = NARX([constant();U.(1:64)])
        low = 36 / (Float64(B)^2 + 36)
        locked = FROLS(max_terms = 2, forced = [1], forbidden = 3:65)
        for b in (0, 17)
            for (s, opt) in (
                    (compact, FROLS(max_terms = 2, forced = [1])),
                    (padded, locked), (padded, FROLS(max_terms = 2)),
                )
                m = fit(s, d, opt; blockrows = b)
                eq = only(m.equations)
                @test m.warmup == 64 && eq.selected == [1, 2] && eq.rank == 2
                @test eq.coefficients == Float32[B, 6]
                @test model_loss(m, d) == 0
                path = selectionpath(m)
                @test first(path).rss ≈ 256 * 36 rtol = 2.0e-6
                @test last(path).err ≈ low rtol = 2.0e-6
                @test last(path).reduction ≈ 256 * 36 rtol = 2.0e-6
            end
            reject = FROLS(max_terms = 2, forced = [1], forbidden = 3:65, min_err = 2low)
            eq = only(fit(padded, d, reject; blockrows = b).equations)
            @test eq.selected == [1] && eq.stop === :threshold
            # Standardization uses Float64 in fitting and physical units in scoring.
            md = fitdirect(padded, d, locked; horizon = 1, preprocess = :standardize, blockrows = b)
            @test eltype(only(md.model.equations).coefficients) === Float64
            @test getproperty.(selectionpath(md), :index) == [1, 2]
            @test only(metrics(predict(md, d), d)).rmse < 1.0e-6
        end
    end

    @testset "One count and a sparse two-pulse response" begin
        n = 1024
        x = repeat(Float32[1, -1], n ÷ 2)
        v = repeat(Float32[1, 1, -1, -1], n ÷ 4)
        pulse = zeros(Float32, n)
        pulse[11], pulse[15] = 1, -1
        w = repeat(Float32[1, 1, 1, 1, -1, -1, -1, -1], n ÷ 8)
        s = NARX([U(1), U(1, 2), U(1, 3)])
        for (signal, a) in ((v, 1.0f0), (pulse, 5.0f0)), b in (0, 1, 27)
            d = response(2.0f0^23 * x + a * signal, [x';signal';w'])
            m = fit(s, d, FROLS(max_terms = 3); blockrows = b)
            eq = only(m.equations)
            @test eq.selected == [1, 2]
            @test eq.stop in (:exact, :threshold)
            @test eq.stop !== :exact || iszero(last(eq.path).rss)
            @test model_loss(m, d) == 0
        end
    end

    @testset "A forbidden leading mixture cannot rotate the batch response" begin
        x = repeat(Float32[1, -1], 64)
        z = repeat(Float32[1, 1, -1, -1], 32)
        d = response(2.0f0^23 * x + z, [x';z';(x + 2z)'])
        s = NARX([U(1, 3), U(1), U(1, 2)])
        opt = FROLS(max_terms = 2, forbidden = [1])
        for b in (0, 3)
            m = fit(s, d, opt; blockrows = b)
            compact = fit(NARX([U(1), U(1, 2)]), d, FROLS(max_terms = 2); blockrows = b)
            c = only(m.equations).coefficients
            @test only(m.equations).selected == [2, 3]
            @test c == only(compact.equations).coefficients
            @test c[1] == 2.0f0^23 && abs(c[2] - 1.0f0) <= 2eps(Float32)
            @test model_loss(m, d) == 0
            q = only(fit(s, d, FROLS(forbidden = 1:3); blockrows = b).equations)
            @test isempty(q.selected) && q.stop === :exhausted
        end
        state = OnlineQR(s, d)
        push!(state, d)
        a = fit(state, opt)
        @test only(a.equations).selected == [2, 3]
        @test getproperty.(selectionpath(a), :pivot) == [2, 3]
        @test model_loss(a, d) < 1.0e-12
        @test isempty(only(fit(state, FROLS(forbidden = 1:3)).equations).selected)
    end

    @testset "Forced and borderline ranks" begin
        x = repeat(Float32[1, 1, -1, -1], 80)
        z = repeat(Float32[1, -1, 1, -1], 80)
        w = x .* z
        pair = [U(1), U(1, 2)]
        s = NARX([pair;U.(2:64)])
        opt = FROLS(max_terms = 2, forced = [1, 2], forbidden = 3:65)
        for b in (0, 7)
            d = Experiment([0.0f0; z[1:(end - 1)]], [x';(x + 2.0f0^-18 * z)'], 1.0)
            m = fit(s, d, opt; blockrows = b)
            @test only(m.equations).rank == 2
            @test only(m.equations).selected == [1, 2]
            @test model_loss(m, d) < 0.01
            # Both exact duplicates and directions below the selected SVD cutoff fail.
            for delta in (0.0f0, eps(Float32), 3eps(Float32))
                weak = Experiment([0.0f0;z[1:(end - 1)]], [x';(x + delta * z)'], 1.0)
                @test forced_reason(s, weak, opt, b) === :forced_term
            end
            # A large projection need not be admissible. The next valid
            # pivot must see exactly the old residual and orthogonal basis.
            d3 = response(x + 4z + w, [x';(x + 3eps(Float32) * z)';w'])
            three = NARX([pair;U(1, 3)])
            a = fit(three, d3, FROLS(forced = [1], max_terms = 2); blockrows = b)
            @test only(a.equations).selected == [1, 3]
            @test last(selectionpath(a)).err ≈ 1 / 18 rtol = 2.0e-5
            @test model_loss(a, d3) ≈ 16 rtol = 2.0e-5
        end
    end

    @testset "Rounding, forced order and original indices" begin
        for T in (Float32, Float64), b in (0, 13)
            n = 512
            x = T[sin(0.13i) + i / n for i in 1:n]
            v = T[sin(0.37i) for i in 1:n]
            w = T[cos(0.17i) for i in 1:n]
            d = response(T(2.3) * x + T(1.7) * v, [x';v';w'])
            s = NARX([U(1), U(1, 3), U(1, 2)])
            m = fit(s, d, FROLS(max_terms = 3); blockrows = b)
            @test only(m.equations).selected == [1, 3]
            @test all(q.reduction > 0 for q in selectionpath(m))
            f = fit(s, d, FROLS(max_terms = 2, forbidden = [2], forced = [3, 1]); blockrows = b)
            @test getproperty.(selectionpath(f), :pivot) == [3, 1]
            @test all(q.forced for q in selectionpath(f))
            @test only(f.equations).coefficients ≈ T[1.7, 2.3] rtol = 64eps(T)
        end
        d = Experiment(zeros(Float32, 32), ones(Float32, 32), 1.0)
        s = NARX([U(1)])
        @test only(fit(s, d, FROLS()).equations).stop === :zero_energy
        @test only(fit(s, d, FROLS(forced = [1])).equations).selected == [1]
        @test_throws ArgumentError fit(s, d, FROLS(forbidden = [2]))
    end
end

@testset "A quiet sensor in a long record" begin
    # A barometer that moves by 1 Pa around 101,325 Pa, and a temperature. All products of the
    # constant and the pressure round the same way. One pass of Gram-Schmidt then leaves more of
    # the constant in the pressure than its signal, and the weaker input wins.
    spec = NARX([constant(), U(0, 1), U(0, 2)]; contemporaneous = 1:2)
    for (T, n, spread) in ((Float32, 100_000, 1.0), (Float64, 100_000, 1.0e-9)), seed in 1:3
        rng = Xoshiro(seed)
        a, b = randn(rng, n), randn(rng, n)
        u = [101325 .+ spread .* a  293.15 .+ 2spread .* b]
        a, b = (u[:, 1] .- 101325) ./ spread, (u[:, 2] .- 293.15) ./ 2spread
        d = Experiment(T.(5 .+ a .+ 0.7 .* b .+ 0.3 .* randn(rng, n)), permutedims(T.(u)), 1.0)
        for blockrows in (0, 1000)
            pick(; kw...) = only(fit(spec, d, FROLS(; forced = [1], kw...); blockrows).equations).selected
            @test pick(max_terms = 2) == [1, 2]
            @test pick(max_terms = 3, min_err = 0.01) == [1, 2, 3]
        end
    end
end
end
