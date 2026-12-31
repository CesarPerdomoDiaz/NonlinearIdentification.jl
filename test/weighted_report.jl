using NonlinearIdentification, Test, LinearAlgebra

@testset "Weighted report geometry" begin
    s = NARX([U(0), U(0, 2)]; contemporaneous = [1, 2])
    opts = (; weighting = :records)
    for T in (Float32, Float64)
        m, M = nextfloat(zero(T)), floatmax(T)
        tol = 128eps(T)
        x = repeat(T[1, -1, 1, -1], 256)
        z = repeat(T[1, 1, -1, -1], 256)
        for alias in (false, true)
            d = Experiment(x, permutedims([M * x m * (alias ? x : z)]), 1.0)
            probe = Experiment(x[1:4], d.u[:, 1:4], 1.0)
            dense = design_report(s, d; opts..., leverage = true)
            @test dense.rank == 2 - Int(alias)
            @test sum(row.leverage for row in dense.rows) ≈ dense.rank atol = 1.0e-12
            @test all(row -> isapprox(row.leverage, dense.rank / 1024; rtol = tol), dense.rows)
            for blockrows in (0, 16, 256)
                r = design_report(s, d; opts..., blockrows, probe, probe_leverage = true)
                @test r.weighting == :records
                @test r.rank == 2 - Int(alias)
                @test r.singular_values ≈ dense.singular_values rtol = tol
                @test r.columns[1].maximum == M
                @test r.columns[2].minimum == -m && !r.columns[2].zero
                @test all(q -> q.relative_residual < tol, r.probes)
                if alias
                    @test all(q -> ismissing(q.leverage), r.probes)
                else
                    @test all(q -> isapprox(q.leverage, 2.0; rtol = tol), r.probes)
                end
            end
        end

        # Unequal records of disjoint directions have a weighted singular
        # ratio m/a. The ordinary ratio is one quarter as large.
        tie = ldexp(m, precision(T) - 2)
        for a in (2tie, tie / 2)
            v = fill(a, 1024)
            t = fill(m, 64)
            ds = [
                Experiment(zeros(T, 1024), permutedims([v v]), 1.0; id = "sum"),
                Experiment(t, permutedims([t -t]), 1.0; id = "difference"),
            ]
            expected = 1 + Int(BigFloat(m) > BigFloat(2eps(T)) * BigFloat(a))
            for blockrows in (0, 16, 256)
                r = design_report(s, ds; opts..., blockrows)
                @test r.rank == expected
                @test r.rtol == 2eps(T)
                @test design_report(s, ds; blockrows).rank == 1
                if expected == 2
                    @test r.condition ≈ Float64(BigFloat(a) / BigFloat(m)) rtol = tol
                end
            end
        end
    end

    # Uniform weight per record, including non-power-of-two lengths.
    first_x = [(-1.0)^k for k in 1:91]
    last_x = [(-1.0)^k for k in 1:103]
    a = Experiment(first_x, permutedims([first_x first_x]), 1.0; id = "A")
    b = Experiment(last_x, permutedims([last_x -last_x]), 1.0; id = "B")
    r = design_report(s, [a, b]; opts..., leverage = true)
    @test r.singular_values ≈ [1.0, 1.0] rtol = 1.0e-12
    @test all(q -> isapprox(q.leverage, 1 / (q.record == "A" ? 91 : 103); rtol = 1.0e-12), r.rows)
    @test_throws ArgumentError design_report(s, [a, b]; weighting = :bad)
    @test !hasproperty(design_report(s, [a, b]), :weighting)
end
