module IVOveridentifiedPrecisionTests
using Test, LinearAlgebra, NonlinearIdentification

@testset "Overidentified Float32 fit uses the returned projected moment" begin
    function drive(id, repeats, target)
        # One lagged actuator and two assigned current references.
        u = [repeat(Float32[0.2, 0.7, 0.8, 0.9], repeats);0.0f0]
        a = [0.0f0;repeat(Float32[1, 1, 0, 1], repeats)]
        b = [0.0f0;repeat(Float32[0.8, 0.7, 0.9, 0.2], repeats)]
        y = [100.0f0;repeat(target, repeats)]
        Experiment(y, permutedims(hcat(u, a, b)), 0.125; id)
    end
    ds = [drive("A", 1, Float32[0, 2, 4, 3]), drive("B", 2, Float32[-1, 3, 6, 5])]
    counts(x::Float64) = x * 10
    threshold(t) = basis(:switch, c -> Float64(c >= 7), basis(:counts, counts, t))
    # Keep one callback identity per symbolic key.
    s = NARX([threshold(U(1, 1))])
    instruments = [U(0, 2), threshold(U(0, 3))]
    @test_throws ArgumentError fitiv(s, ds; instruments, contemporaneous_instruments = [2])
    for weighting in (:rows, :records)
        weights = weighting === :rows ? ones(BigFloat, 12) :
            [fill(inv(sqrt(big"4.0")), 4);fill(inv(sqrt(big"8.0")), 8)]
        X = weights .* repeat([0, 0, 1, 1], 3)
        Z = weights .* repeat([1 1;1 0;0 1;1 0], 3, 1)
        Y = weights .* vcat([0, 2, 4, 3], repeat([-1, 3, 6, 5], 2))
        Q = Matrix(qr(Z).Q)
        fittedX = Q * (Q' * X)
        beta = dot(fittedX, Y) / dot(fittedX, X)
        for blockrows in (0, 1)
            budget = (blockrows == 0 ? 12 : 5) * 4 * sizeof(Float64)
            estimate(bytes) = fitiv(
                s, ds; instruments, contemporaneous_instruments = [2, 3],
                weighting, blockrows, max_bytes = bytes
            )
            @test_throws ArgumentError estimate(budget - 1)
            v = estimate(budget)
            @test v.nrows == 12 && v.instrument_rank == 2 && v.warmup == 1
            @test v.rtol === 2eps(Float32) && v.weighting === weighting
            @test only(only(v.model.equations).coefficients) ≈ Float64(beta) rtol = 2.0e-12
            @test v.strength ≈ Float64(norm(fittedX) / norm(X)) rtol = 2.0e-12
            @test isempty(v.model.contemporaneous)
            Yhat = weights .* reduce(vcat, [vec(predict(v.model, d).values)[2:end] for d in ds])
            @test norm(Yhat - X * beta) < 2.0e-12
            residual = Y - Yhat
            @test norm(Z' * residual) > 0.1
            relative = abs(dot(fittedX, residual)) / abs(dot(fittedX, Y))
            @test relative < 2.0e-12
            println(
                "overidentified weighting=$weighting blockrows=$blockrows gain=", Float64(beta),
                " projected relative moment=", Float64(relative), " raw moment norm=", Float64(norm(Z' * residual))
            )
        end
    end
end
end
