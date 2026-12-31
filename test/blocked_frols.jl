module BlockedFROLSTests
using Test, LinearAlgebra, Random, NonlinearIdentification

function forced_reason(s, d, order, blockrows)
    try
        fit(s, d, FROLS(forced = order); blockrows)
        return :accepted
    catch err
        err isa EstimationError || rethrow()
        return err.reason
    end
end

@testset "Float32 FROLS under block compression" begin
    s = NARX([U(1), U(1, 2)])
    x = repeat(Float32[1, -1], 512)
    z = repeat(Float32[1, 1, -1, -1], 256)
    # The last input is unused. Every effective row has two identical entries.
    trial(v, y) = Experiment([1.0f0; y], [permutedims([x v]) ones(Float32, 2)], 1.0)
    d = trial(x, (1.0f0 .- x) ./ 2)
    @testset "Exactly dependent columns" begin
        # y = -x/2 + 1/2. The constant residual is orthogonal to both columns.
        # Include a partial last block and the boundary with no compression.
        for b in (0, 1, 7, 1020, 1021)
            for order in ([1, 2], [2, 1])
                @test forced_reason(s, d, order, b) === :forced_term
            end
            m = fit(s, d, FROLS(max_terms = 2); blockrows = b)
            eq = only(m.equations)
            @test eq.rank == length(eq.selected) == 1
            @test eq.stop === :exhausted
            @test eltype(eq.coefficients) === Float32
            @test only(eq.coefficients) ≈ -0.5 rtol = 8eps(Float32)
            step = only(selectionpath(m))
            @test step.rss ≈ 256 rtol = 8eps(Float32)
            @test step.err ≈ 0.5 rtol = 8eps(Float32)
        end
    end

    @testset "Keep the model precision and a resolvable contrast" begin
        # x and z are orthogonal with equal energy. The orthogonal part of
        # the normalized second column has norm δ/sqrt(1+δ²).
        tiny = trial(x .+ eps(Float32) .* z, z)
        @test forced_reason(s, tiny, [1, 2], 1) === :forced_term
        δ = 2.0f0^-12
        full = trial(x .+ δ .* z, x .+ (δ / 2) .* z)
        for b in (1, 23)
            m = fitdirect(s, full, FROLS(forced = [1, 2]); horizon = 1, blockrows = b)
            eq = only(m.model.equations)
            @test eq.rank == 2 && eq.selected == [1, 2]
            @test eq.coefficients ≈ Float32[0.5, 0.5] rtol = 2eps(Float32) / δ
            @test only(metrics(predict(m, full), full)).rmse <= 8eps(Float32)
        end
    end

    @testset "Single pass and unequal trial weights" begin
        # Orthogonal signs give an independent reference at both path steps.
        function signs(n, a, id)
            u = repeat(Float32[1, -1], n ÷ 2)
            v = repeat(Float32[1, 1, -1, -1], n ÷ 4)
            r = repeat(Float32[1, 1, 1, 1, -1, -1, -1, -1], n ÷ 8)
            y = a .* u .+ 0.5f0 .* v .+ 0.125f0 .* r
            Experiment([0.0f0; y], [permutedims([u -2u v]) zeros(Float32, 3)], 1.0; id)
        end
        ds = [signs(64, 2.0f0, "a"), signs(256, 3.0f0, "b")]
        calls = Ref(0)
        counted(v) = (calls[] += 1; v)
        spec = NARX([basis(:counted, counted, U(1)), U(1, 2), U(1, 3)])
        opt = FROLS(forced = [1], max_terms = 3)
        b = 7
        budget = (b + 4) * 4 * sizeof(Float32)
        @test_throws ArgumentError fit(spec, ds, opt; blockrows = b, max_bytes = budget - 1)
        @test calls[] == 0
        for (weighting, ma, mb) in ((:rows, 64, 256), (:records, 1, 1)), forbidden in ([2], Int[])
            calls[] = 0
            m = fit(spec, ds, FROLS(; forced = [1], max_terms = 3, forbidden); weighting, blockrows = b, max_bytes = budget)
            # One look at the records for the copy takes up to three passes.
            @test isempty(forbidden) ? calls[] <= 4 * 320 : calls[] == 320
            eq = only(m.equations)
            @test eq.selected == [1, 3] && eq.rank == 2
            mass = ma + mb
            gain = (2ma + 3mb) / mass
            energy = 4ma + 9mb + mass * (0.5^2 + 0.125^2)
            rss = ma * (2 - gain)^2 + mb * (3 - gain)^2 + mass * 0.125^2
            @test eq.coefficients ≈ [gain, 0.5] rtol = 8eps(Float32)
            path = selectionpath(m)
            @test path[1].rss ≈ rss + mass * 0.5^2 rtol = 8eps(Float32)
            @test path[2].rss ≈ rss rtol = 8eps(Float32)
            @test path[2].err ≈ mass * 0.5^2 / energy rtol = 8eps(Float32)
        end
    end
end

@testset "Rank decisions in blocks come from the records" begin
    # Thousands of compressions move a singular value by more than the cutoff. The factor then
    # shows a copy as an independent column, with gains of 1e11.
    spec = NARX([U(1, 1), U(1, 2), U(1, 3)])
    for seed in 1:3, (n, blockrows) in ((4000, 1), (20_000, 50))
        rng = Xoshiro(seed)
        a, c = randn(rng, n), randn(rng, n)
        y = [0.0; (a .+ 0.5c)[1:(n - 1)]] .+ 0.1randn(rng, n)
        d = Experiment(y, permutedims([a 2a c]), 1.0)
        eq = only(fit(spec, d, FROLS(max_terms = 3); blockrows).equations)
        @test eq.rank == length(eq.selected) == 2 && 3 in eq.selected
        @test eq.stop === :exhausted && isempty(eq.warnings)
        @test sum(eq.coefficients[eq.selected .!= 3] .* [1, 2][eq.selected[eq.selected .!= 3]]) ≈ 1 atol = 0.02
        @test forced_reason(spec, d, [1, 2], blockrows) === :forced_term
    end
    # Next to the cutoff the kept terms have the rank and the doubt of a dense fit, and a term is
    # not lost without a word.
    pair, kept, lost, open = NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2), 0, 0, 0
    for seed in 1:40, T in (Float64, Float32)
        rng = Xoshiro(seed)
        a, z = randn(rng, 400), randn(rng, 400)
        z .-= (dot(z, a) / dot(a, a)) .* a
        x = a .+ norm(a) / norm(z) * 4eps(T) * (0.6 + rand(rng)) .* z
        d = Experiment(T.(randn(rng, 400)), permutedims(T.([a x])), 1.0)
        dense = only(fit(pair, d).equations)
        eq = only(fit(pair, d, FROLS(max_terms = 2); blockrows = 1).equations)
        if length(eq.selected) == 2
            kept += 1
            open += :rank_ambiguous in dense.warnings
            @test (eq.rank, eq.rank_range) == (2, dense.rank_range) && dense.rank == 2
            @test (:rank_ambiguous in eq.warnings) == (:rank_ambiguous in dense.warnings)
        elseif last(dense.rank_range) == 2
            lost += 1
            @test :rank_ambiguous in eq.warnings
        end
    end
    @test kept >= 20 && lost >= 5 && open >= 5
    # Two records of unequal length, with near copies at different distances. The weights of the
    # records then decide the rank.
    differ = 0
    for seed in 1:40, T in (Float64, Float32)
        rng = Xoshiro(seed)
        ds = map((("a", 40), ("b", 4000))) do (id, n)
            a, z = randn(rng, n), randn(rng, n)
            z .-= (dot(z, a) / dot(a, a)) .* a
            x = a .+ norm(a) / norm(z) * 4eps(T) * rand(rng, (0.2, 3.0)) .* z
            Experiment(T.(a .+ 0.5randn(rng, n)), permutedims(T.([a x])), 1.0; id)
        end
        fixed(weighting) = only(fit(pair, collect(ds); blockrows = 7, weighting).equations)
        for weighting in (:rows, :records)
            eq = only(fit(pair, collect(ds), FROLS(max_terms = 2); blockrows = 7, weighting).equations)
            @test length(eq.selected) == fixed(weighting).rank
        end
        differ += fixed(:rows).rank != fixed(:records).rank
    end
    @test differ >= 10
end

@testset "Gains of nearly dependent terms come from the records" begin
    # After many blocks the factor still knows that the terms differ, but not by how much. Its
    # gains were off by up to 99 % at 3 times the cutoff.
    spec = NARX([U(0, 1), U(0, 2), U(0, 3)]; contemporaneous = 1:3)
    for T in (Float64, Float32), (n, blockrows) in ((4000, 1), (20_000, 64)), far in (3, 100)
        rng = Xoshiro(n + far)
        a, z, c = randn(rng, n), randn(rng, n), randn(rng, n)
        X = T.([a a .+ 4far * eps(T) .* z c])
        gap = Float64.(X[:, 2]) .- Float64.(X[:, 1])
        y = T.(X[:, 1] .+ 0.5sqrt(n) / norm(gap) .* gap .+ 0.3c .+ 0.1randn(rng, n))
        d = Experiment(y, permutedims(X), 1.0)
        m = fit(spec, d, FROLS(max_terms = 3); blockrows)
        eq, dense = only(m.equations), only(fit(spec, d).equations)
        @test eq.rank == 3 && :ill_conditioned in eq.warnings
        @test eq.coefficients[invperm(eq.selected)] ≈ dense.coefficients rtol = 8eps(T)
        @test eq.condition ≈ dense.condition rtol = 1.0e-3
        @test last(selectionpath(m)).coefficients == eq.coefficients
    end
end

@testset "A term that the compression has hidden" begin
    # The records allow all terms of these designs, but their compressed factor does not. The
    # term is then missing, and the equation says so. Found among 190,000 designs next to the cutoff.
    designs = (
        (
            2, [
                0.40891952579184143, -0.08963852715868142, -1.5008892413821837, -0.36271609292816875, 0.651670027821437,
                -1.328505192768857, 2.5533987398560574,
            ],
            [
                163.14308192918423 0.2161016988554011 0.00017293134320762207
                -99.36712676238888 1.789878413693719 -0.0002686178713586474
                202.34700190218138 1.5526857739481201 0.0001053177168807968
                -427.5523060122352 -2.790507503818279 -0.0002641953452783493
                -148.6149734821849 0.8656631582949122 -0.0002478244280357918
                339.5357291131034 -0.05950043669190087 0.0004031835619831615
                291.97318482779815 0.09391997939183931 0.00033437581169903176
            ],
        ),
        (
            2, [
                0.029352496662494783, -1.8646544377722072, -0.3486732760419863, -0.08485034098874308, 0.21019644258419923,
                0.04562480664026079, -2.1920627179601633, 0.6744397034024486,
            ],
            [
                -0.40175084307239023 -0.14092712919426467
                1.7141808585724934 0.601304493777632
                1.363411697875085 0.4782608420234032
                1.1478658168722637 0.40265113828993015
                0.36634443697085955 0.12850718471122038
                0.3239835945412592 0.11364774628863947
                0.396365109202002 0.139037908484349
                1.2059452616166164 0.4230243859237717
            ],
        ),
        (
            1, [
                -2.036550472061787, 0.4102808783766349, 0.6425091860639471, -0.8852529449462491, -0.03732266238653091,
                -0.684883666511979, 0.7995647454556482, 0.817300293798519, 0.8181889403365826,
            ],
            [
                -0.1760767629847595 -0.0022046695871610193
                -0.2501541457349299 -0.003132197729303906
                -0.2107749669813214 -0.0026391282504370514
                -0.06012146143294595 -0.0007527850655021584
                -0.25056991084024105 -0.0031374035535566037
                -0.06362280242467447 -0.0007966256033896733
                0.05105821298207971 0.0006393034914330194
                -0.06576373356216966 -0.0008234323533947836
                0.30618548297944376 0.003833770060921758
            ],
        ),
        (
            1, [0.47571506683971077, 0.4203845510530138, -0.282328796474801, -0.42344020880451033, -0.6065040486864107],
            [
                -0.11661433744803629 0.06716072467560774
                -0.593759429400201 0.3419589257561287
                -0.42989905212438095 0.2475881826357422
                1.089985534654588 -0.6277462959985726
                -1.1295445263088548 0.6505291767753111
            ],
        ),
    )
    for (blockrows, y, X) in designs
        p = size(X, 2)
        spec = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
        d = Experiment(y, permutedims(X), 1.0)
        @test last(only(fit(spec, d).equations).rank_range) == p
        eq = only(fit(spec, d, FROLS(max_terms = p); blockrows).equations)
        @test length(eq.selected) == p || :rank_ambiguous in eq.warnings && eq.stop === :numerical_failure
    end
end
end
