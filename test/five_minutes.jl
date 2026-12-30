using NonlinearIdentification, Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "examples", "five_minutes.jl"))

@testset "Five-minute comparison on common targets" begin
    r = FiveMinutes.study()
    @test r.report.full_rank && r.report.rank == r.report.nterms == 4
    @test r.report.nrows == 239
    @test length(r.rows) == 15
    @test all(s -> s.first_target==6 && s.last_target==240 &&
              s.n==s.nfinite==235 && s.status==:ok, r.rows)
    @test only(input_requirements(r.models.quadratic;horizon=5)).max_lead == 4
    @test all(s -> s.evidence==:plan, filter(s -> s.mode==:forecast,r.rows))
    expected = [0.20605 0.96649 1.11547
                0.10598 0.32548 0.34249
                0.01413 0.01257 0.01053]
    # Independent reference, direct row construction and conditional
    # recurrence. No call to prediction, lag or design helpers.
    u,y = vec(r.train.u),vec(r.train.y)
    A = [ones(239) y[1:239] u[1:239] u[1:239].^2]
    v,z = vec(r.test.u),vec(r.test.y)
    for (j,key) in enumerate(keys(r.models))
        model = r.models[key]
        columns = j==1 ? [2] : collect(1:(j+1))
        b = j==1 ? [1.] : pinv(A[:,columns])*y[2:240]
        @test only(model.equations).coefficients ≈ b atol=1e-12
        evolve(x,input) = sum(b .* [1.,x,input,input^2][columns])
        for (c,h) in enumerate((1,5,0))
            rows = filter(t -> t.model==string(key) &&
                (h==0 ? t.evaluation==:simulation : t.horizon===h),r.rows)
            @test length(rows) == (h==0 ? 1 : 2)
            err = Float64[]
            for k in 6:240
                o = h==0 ? 1 : k-h
                out = z[o]
                for i in o:k-1
                    out = evolve(out,v[i])
                end
                push!(err,out-z[k])
            end
            @test all(s -> isapprox(s.rmse,norm(err)/sqrt(235);atol=1e-12),rows)
            @test all(s -> isapprox(s.rmse,expected[j,c];atol=5e-6),rows)
        end
    end
    d = deepcopy(r.test)
    d.u[1,41:end] .+= 10
    d.y[1,41:end] .+= 30
    at(x) = predict(r.models.quadratic,x;plan=r.plan,horizon=5).values[1,45]
    @test at(d) === at(r.test)
end
