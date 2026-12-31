@testset "Current randomized reference in a simultaneous feedback loop" begin
    # y = 2u + w, u = r - y/2, with balanced orthogonal signs.
    for T in (Float32, Float64)
        r = repeat(T[1, 1, -1, -1], 16)
        w = repeat(T[1, -1, 1, -1], 16)
        u = r / 2 - w / 4
        y = 2u + w
        d = Experiment(y, permutedims(hcat(u, r, w)), 0.1)
        spec = NARX([U(0, 1)]; contemporaneous = [1])
        slope(m) = only(only(m.equations).coefficients)
        @test slope(fit(spec, d)) ≈ 1.2 rtol = 2.0e-6
        @test dot(r, y) / dot(r, u) == 2
        @test_throws ArgumentError fitiv(spec, d; instruments = [U(0, 2)])
        @test_throws ArgumentError fitiv(spec, d; instruments = [U(0, 1)])
        @test_throws ArgumentError fitiv(
            spec, d; instruments = [U(0, 2)^3],
            contemporaneous_instruments = [1]
        )
        @test_throws ArgumentError fitiv(
            NARX([U(0)]), d; instruments = [U(0, 2)],
            contemporaneous_instruments = [1, 2]
        )
        for blockrows in (0, 7), instrument in (U(0, 2), U(0, 2)^3)
            iv = fitiv(
                spec, d; instruments = [instrument], blockrows,
                contemporaneous_instruments = [2]
            )
            @test iv.nrows == length(y) && iv.warmup == 0
            @test iv.instrument_terms == [instrument]
            @test slope(iv.model) ≈ 2 rtol = 2.0e-6
            @test iv.strength ≈ 2 / sqrt(5) rtol = 2.0e-6
        end
        # A permitted but endogenous instrument still gives the wrong answer.
        bad = fitiv(spec, d; instruments = [U(0, 3)], contemporaneous_instruments = [3])
        @test slope(bad.model) ≈ -2 rtol = 2.0e-6
    end
end
