using Test, LinearAlgebra, NonlinearIdentification

@testset "Predictions in nearly dependent coordinates" begin
    s = NARX([constant(), U(0), U(0, 2)]; contemporaneous = [1, 2])
    for T in (Float32, Float64), n in (64, 2048)
        x = repeat(T[1, 1, -1, -1], n ÷ 4)
        z = repeat(T[1, -1, 1, -1], n ÷ 4)
        noise = T(2.0^-20)
        # 1, x, z, x*z are mutually orthogonal. The unique OLS slopes
        # on [x, x+δz] are -1/δ, 1/δ. The residual is exactly noise*x*z.
        y = z .+ noise .* x .* z
        for k in (7, 129, 513, 131071)
            δ = k * eps(T)
            data = Experiment(y, permutedims(hcat(x, x .+ δ .* z)), 1.0)
            exact = inv(BigFloat(δ))
            expected = BigFloat[0, -exact, exact]
            # Test the fit through the public evaluation path and
            # evaluate the stored coefficients independently at 256 bits.
            for blockrows in (0, 7, 32), method in (:svd, :qr, :auto)
                m = fit(s, data, LeastSquares(; method); blockrows)
                e = only(m.equations)
                b = BigFloat.(e.coefficients)
                @test e.rank == 3
                @test norm(b - expected, Inf) <= 128eps(T) * exact
                @test abs(b[1]) <= 4eps(T)
                @test abs(b[2] + b[3]) <= 4eps(T)
                err = predict(m, data).values[1, :] - y
                @test norm(err) / sqrt(n) <= noise + 8eps(T)
                # Parseval in the unscaled orthogonal basis.
                rms = sqrt(b[1]^2 + (b[2] + b[3])^2 + (δ * b[3] - 1)^2 + BigFloat(noise)^2)
                @test rms <= noise + 8eps(T)
            end
        end

        # A quarter of one physical-coefficient ulp cannot be encoded
        # in the sum of these two slopes even after solving accurately.
        δ = 129eps(T)
        shift = T(2.0^-10)
        @test eps(inv(δ)) == 4shift
        target = y .+ shift .* x
        physical = Experiment(target, permutedims(hcat(x, x .+ δ .* z)), 1.0)
        independent = Experiment(target, permutedims(hcat(x, z)), 1.0)
        for blockrows in (0, 7, 32)
            m = fit(s, physical; blockrows)
            e = only(m.equations)
            @test e.rank == 3 && e.condition > inv(sqrt(eps(T)))
            @test abs(sum(BigFloat.(e.coefficients[2:3])) - shift) >= shift
            @test norm(predict(m, physical).values[1, :] - target) / sqrt(n) >= 0.9shift
            better = fit(s, independent; blockrows)
            @test norm(predict(better, independent).values[1, :] - target) / sqrt(n) <= noise + 16eps(T)
        end
    end
end

@testset "Float32 orthogonal, long records with repeated QR" begin
    s = NARX([constant(), U(0), U(0, 2)]; contemporaneous = [1, 2])
    n = 65536
    x = repeat(Float32[1, 1, -1, -1], n ÷ 4)
    z = repeat(Float32[1, -1, 1, -1], n ÷ 4)
    noise, shift = Float32(2^-20), Float32(2^-10)
    y = z .+ shift .* x .+ noise .* x .* z
    data = Experiment(y, permutedims(hcat(x, z)), 1.0)
    for blockrows in (0, 7, 32, 256)
        m = fit(s, data; blockrows)
        e = only(m.equations)
        @test e.rank == 3 && e.condition < 1.01
        @test norm(e.coefficients - Float32[0, shift, 1], Inf) <= 4eps(Float32)
        @test norm(predict(m, data).values[1, :] - y) / sqrt(n) <= noise + 4eps(Float32)
    end
end
