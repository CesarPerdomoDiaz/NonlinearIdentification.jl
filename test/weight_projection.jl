using NonlinearIdentification, LinearAlgebra, Test

@testset "Record weighting with a free intercept" begin
    s = NARX([constant(), U(0), U(0, 2)]; contemporaneous = [1, 2])
    for T in (Float32, Float64), tiny in (false, true)
        m = nextfloat(zero(T))
        records = Experiment{T}[]
        c = tiny ? 1 : 2
        lambda = tiny ? Float64(m) : 0.25
        # The regressor means vanish exactly within each record. The
        # centered quadratic has just one signal direction, [1,c].
        xx = xy = zero(Rational{BigInt})
        for (i, n) in enumerate((1024, 64))
            v = repeat(T[1, -1], n ÷ 2)
            a = tiny ? (2i - 1) * m : T(i)
            x = a * v
            if !tiny
                # A nonzero tiny contribution in a different block than
                # the dominant samples. Exact signs keep the mean at zero.
                x[(end - 1):end] .= T[m, -m]
            end
            y = T(3) .+ T(i) * v
            push!(records, Experiment(y, permutedims([x c * x]), 1.0; id = "trial$i"))
            for k in 1:n
                v1 = Rational{BigInt}(x[k])
                xx += v1 * v1 / n
                xy += v1 * Rational{BigInt}(y[k] - 3) / n
            end
        end
        g = xy / ((1 + c^2) * xx + Rational{BigInt}(lambda))
        expected = T[3, T(g), T(c * g)]
        for order in (records, reverse(records)), blockrows in (0, 16, 257), method in (:auto, :qr, :svd)
            ls = LeastSquares(; ridge = lambda, method)
            q = only(fit(s, order, ls; blockrows, weighting = :records).equations)
            # An intercept and one signal direction in any units. A factor
            # built from subnormal rows cannot settle that and says so.
            if tiny && blockrows > 0
                @test 2 in q.rank_range && (q.rank == 2 || :rank_ambiguous in q.warnings)
            else
                @test q.rank == 2 && isinf(q.condition)
            end
            @test !isnan(q.condition)
            @test q.coefficients ≈ expected atol = 256eps(T) rtol = 256eps(T)
        end
    end
end
