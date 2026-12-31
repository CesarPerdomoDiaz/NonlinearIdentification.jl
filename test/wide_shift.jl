using Test, LinearAlgebra, NonlinearIdentification

@testset "Shifting a Float32 design with a wide QR carry" begin
    # Five prior norm bits at the end of the record, four at the last
    # panel transition. A shift of 84 maps 2^-65 to the least subnormal.
    base = repeat(Float32[1, -1, 1, -1], 256)
    high = ldexp.(base, 80)
    exact = ldexp(1.0f0, -65)
    bad = nextfloat(exact)
    @test ldexp(exact, -84) == ldexp(bad, -84) == nextfloat(0.0f0)
    s = NARX([U(0)]; contemporaneous = [1])
    for low in (exact, bad, exact / 2), side in (:x, :y), λ in (0.0, 2.0^160)
        small = low .* base
        empty = zeros(Float32, length(base))
        x = [side === :x ? small : empty;high]
        y = [side === :y ? small : empty;high]
        d = Experiment(y, x, 1)
        opt = LeastSquares(ridge = λ)
        if low == exact
            e = only(fit(s, d, opt; blockrows = 32).equations)
            @test e.rank == 1
            @test only(e.coefficients) ≈ 1024 / (1024 + ldexp(λ, -160)) rtol = 8eps(Float32)
        else
            err = try
                fit(s, d, opt; blockrows = 32)
            catch ex
                ex
            end
            @test err isa EstimationError && err.reason === :underflow
        end
    end

    # A sign change or a real one-ulp perturbation must not turn a harmless
    # rounding residual into a mandatory refusal. Include ridge, which
    # cannot rely on another pass over the original rows for validation.
    pair = NARX([U(0), U(0, 2)]; contemporaneous = [1, 2])
    for (lo, hi) in ((-80, 0), (0, 80)), blockrows in (7, 32), sign in (-1, 1),
            λ in (0.0, 2.0^(2hi)), weighting in (:rows, :records)
        x = [ldexp.(base, lo);ldexp.(base, hi)]
        y = ldexp.(x, -2)
        sign < 0 && (y[1] = nextfloat(y[1]))
        d = Experiment(y, permutedims([x sign .* x]), 1)
        e = only(fit(pair, d, LeastSquares(ridge = λ); blockrows, weighting).equations)
        w = weighting === :rows ? 1.0f0 : inv(sqrt(Float32(length(x))))
        # The dyadic row products and their counts fit exactly in Float64
        # before the small terms are added to the large terms.
        energy = 1024 * (Float64(w * x[1])^2 + Float64(w * x[end])^2)
        change = Float64(w * x[1]) * (Float64(w * y[1]) - 0.25 * Float64(w * x[1]))
        b = (0.25 * energy + change) / (2 * energy + λ)
        @test e.rank == 1
        @test e.coefficients ≈ [b, sign * b] rtol = 64eps(Float32)
    end
    x = [ldexp.(base, -80);base;high]
    d = Experiment(x, permutedims([x x]), 1)
    for blockrows in (7, 32, 257), λ in (0.0, 1.0), weighting in (:rows, :records)
        err = try
            fit(pair, d, LeastSquares(ridge = λ); blockrows, weighting)
        catch ex
            ex
        end
        @test err isa EstimationError && err.reason === :underflow
    end
end
