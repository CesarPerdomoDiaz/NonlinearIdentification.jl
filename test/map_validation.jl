module MapValidationTests
using Test, NonlinearIdentification

@testset "Parametric map permissions retain their original types" begin
    flags = Bool[true, false, true, false]
    d = Experiment(flags, Bool[false true false true; true false true false], 1.0)
    calls = Ref(0)
    law(p, x) = (calls[] += 1; p[1] * x)
    for bad in (
            [true], Any[1, false], [1.0], ['1'], "1", [0], [1, 1],
            Set([1]), reshape([1], 1, 1), (a = 1,), Iterators.repeated(1),
        )
        @test_throws ArgumentError ParametricMap(:gain, law, [U(0)]; contemporaneous = bad)
    end
    for warmup in (true, false, 1.0, '1', -1, big(typemax(Int)) + 1)
        @test_throws ArgumentError ParametricMap(:gain, law, [U(1)]; warmup)
    end
    for channels in (Int[], [1], [3])
        m = ParametricMap(:gain, law, [basis(:square, abs2, U(0, 2))]; contemporaneous = channels)
        @test_throws ArgumentError map_loss(m, d, [1.0])
    end
    @test calls[] == 0
    granted = Iterators.Stateful((UInt8(2),))
    m = ParametricMap(:gain, law, [U(0, 2)]; contemporaneous = granted, warmup = Int16(1))
    @test m.contemporaneous == [2] && isempty(granted)
    @test iszero(map_loss(m, d, (1,))) && calls[] == 3
    current = ParametricMap(:gain, law, [U(0, 2)]; contemporaneous = 2:2)
    @test length(map_residuals(current, d, [1.0]; start = 1)) == 4
    @test_throws ArgumentError map_loss(current, d, [1.0]; start = true)
end

@testset "Invalid masks and controls never reach the callback" begin
    calls = Ref(0)
    seen(x) = (calls[] += 1; x)
    m = ParametricMap(:gain, (p, x) -> p[1] * seen(x), [U(1)])
    d = Experiment(ones(64), ones(64), 1.0)
    base = Model(NARX([basis(:seen, seen, U(1))]), d, [1.0])
    huge = big(typemax(Int)) + 1
    for opts in (
            (start = '2',), (start = "2",), (start = 2.0,), (start = 2 // 1,), (start = missing,),
            (start = huge,), (start = 1,), (start = 65,), (objective = :horizon, horizon = 3, start = 3),
            (objective = :simulation, horizon = true), (horizon = false,), (horizon = 1.0,),
            (objective = :horizon, horizon = huge), (objective = :horizon, horizon = typemax(Int)),
            (objective = :prediction, horizon = 2), (objective = missing,), (weighting = missing,),
            (limit = true,), (limit = NaN,), (limit = 0,), (limit = "2",),
        )
        @test_throws ArgumentError map_residuals(m, d, [1.0]; opts...)
        @test_throws ArgumentError map_loss(m, d, [1.0]; opts...)
        @test_throws ArgumentError model_loss(base, d; opts...)
        @test_throws ArgumentError fitmap(m, d, [1.0]; opts...)
        @test_throws ArgumentError refine(base, d; opts...)
    end
    for opts in (
            (starts = true,), (starts = 1.0,), (starts = 0,), (starts = huge,),
            (seed = false,), (seed = -1,), (seed = '0',), (maxiter = true,), (maxiter = huge,),
            (maxiter = -1,), (max_bytes = true,), (max_bytes = 0,), (max_bytes = 1.0,),
            (atol = false,), (atol = missing,), (atol = Inf,), (atol = -0.1,),
            (rtol = false,), (rtol = 0im,), (rtol = NaN,), (rtol = 1,),
        )
        @test_throws ArgumentError fitmap(m, d, [1.0]; opts...)
        @test_throws ArgumentError refine(base, d; opts...)
    end
    @test_throws ArgumentError fitmap(m, d, Any[true])
    @test_throws ArgumentError map_loss(m, d, [big(1) // (big(2)^1100)])
    @test_throws ArgumentError fitmap(m, d, [1.0]; lower = Any['0'])
    @test_throws ArgumentError refine(base, d; upper = [big(2)^1100])
    shorter = Experiment(ones(5), ones(5), 1.0; id = "short")
    @test_throws ArgumentError fitmap(m, [d, shorter], [1.0]; start = 6)
    @test_throws ArgumentError model_loss(base, [d, shorter]; objective = :horizon, horizon = 5)
    @test calls[] == 0
end

@testset "Scored samples, weights and integer controls" begin
    # A character '2' used to move the first scored target from 2 to 50.
    d = Experiment([0.0;ones(48);zeros(15)], ones(64), 1.0)
    m = ParametricMap(:gain, (p, x) -> p[1] * x, [U(1)])
    base = Model(NARX([U(1)]), d, [0.0])
    @test map_loss(m, d, [0.0]; start = Int16(2)) ≈ 48 / 63
    @test model_loss(base, d; start = big(2)) ≈ 48 / 63
    @test iszero(map_loss(m, d, [0.0]; start = 50))
    @test only(fitmap(m, d, [0.0]; start = 2).parameters) ≈ 48 / 63 atol = 1.0e-6
    @test only(refine(base, d; start = 2).parameters) ≈ 48 / 63 atol = 1.0e-6
    ds = [d, Experiment(fill(2.0, 5), ones(5), 1.0; id = "short")]
    opts = (; objective = :horizon, horizon = UInt8(3), start = big(4))
    @test length(map_residuals(m, ds, [0.0]; opts...)) == 63
    @test map_loss(m, ds, [0.0]; opts...) ≈ (46 + 8) / 63
    @test model_loss(base, ds; opts..., weighting = :records) ≈ (46 / 61 + 4) / 2
    @test map_loss(m, ds, [0.0]; objective = :horizon, horizon = 4, start = 5) ≈ (45 + 4) / 61
    @test isinf(map_loss(m, d, [2.0]; limit = 1))
    @test isfinite(map_loss(m, d, [2.0]; limit = 2))
    zero_steps = fitmap(
        m, d, [0.0]; maxiter = big(0), atol = 0, rtol = 1 // 1000, limit = Inf,
        max_bytes = UInt32(2048), lower = (-Inf,), upper = (Inf,)
    )
    @test zero_steps.reason === :maxiter && zero_steps.loss ≈ 48 / 63
    @test_throws ArgumentError fitmap(m, d, [0.0]; max_bytes = 2047)
    multiple = fitmap(m, d, [0.0]; starts = UInt8(2), seed = Int16(10), maxiter = 0, lower = [0.0], upper = [1.0])
    @test length(multiple.searches) == 2 && first(multiple.searches).initial == [0.0]
    @test all(r -> 0 <= only(r.initial) <= 1, multiple.searches)
end
end
