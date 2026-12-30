using Test, NonlinearIdentification

@testset "Numerical consistency across units and precisions" begin
    @testset "Mean model on a large carrier" begin
        # The observations and their differences from the mean are exactly
        # representable. Dividing by the peak before centering loses bits.
        sign = repeat([-1., 1.], 10)
        for offset in (1., 1e15, -1e16)
            y = offset .+ eps(offset) .* sign
            d = Experiment(y, 1.)
            m = fitted(NARX([constant()]), d, [offset])
            s = only(metrics(predict(m, d), d))
            @test s.rmse == eps(offset)
            @test s.fit ≈ 0.0 atol=1e-12
            @test vec(d.y) == y
        end
    end

    @testset "Input-only equations agree at promoted precision" begin
        u = Float32[1e20, 2e20, 3e20]
        gain = 1f-37
        y = Float64(gain) .* Float64.(u).^2
        a = Experiment(Float32.(y), u, 1.; id="single")
        b = Experiment(y, Float64.(u), 1.; id="double")
        s = NARX([U(0)^2]; contemporaneous=[1])
        m = fitted(s, a, [gain])
        @test eltype(only(m.equations).coefficients) == Float32
        p = predict(m, b)
        @test p.status == :ok
        for input in (b.u, vec(b.u))
            q = simulate(m, input)
            @test q.status == :ok
            @test q.values ≈ p.values
            @test vec(q.values) ≈ y
        end
        for trials in ([a,b], [b,a])
            known = fitted(s, trials, [gain])
            @test eltype(only(known.equations).coefficients) == Float64
            @test predict(known, a).values == p.values
            design = designmatrix(s, trials)
            @test design.X[1:3, 1] == design.X[4:6, 1] == Float64.(u).^2
            estimated = fit(s, trials)
            @test only(only(estimated.equations).coefficients) ≈ Float64(gain) rtol=1e-6
            @test only(metrics(predict(estimated, a), a)).rmse < 1e-6 * maximum(abs, y)
        end
    end

    @testset "A change of measurement units preserves the gain" begin
        map = ParametricMap(:gain, (p, x) -> p[1]*x, [U(0)]; contemporaneous=[1])
        for scale in (1., 1e-6, 1e-10)
            u = scale .* repeat([-1., 1.], 10)
            d = Experiment(2u, u, 1.)
            for objective in (:prediction, :simulation)
                result = fitmap(map, d, [0.]; objective)
                @test result.converged
                @test only(result.parameters) ≈ 2.0 atol=1e-7
                @test result.loss < 1e-14 * scale^2
            end
        end

        # A large fixed parameter cannot set the step tolerance of the
        # active gain. The exact solution for the second parameter is two.
        law = ParametricMap(:fixed, (p, x) -> p[2]*x, [U(0)]; contemporaneous=[1])
        u = repeat([-1., 1.], 10)
        d = Experiment(2u, u, 1.)
        constrained = fitmap(law, d, [1e12,0.]; lower=[1e12,-Inf], upper=[1e12,Inf])
        @test constrained.converged
        @test constrained.parameters[1] == 1e12
        @test constrained.parameters[2] ≈ 2.0 atol=1e-7
    end
end

@testset "Trial identity survives forecast and simulation" begin
    u = [1., 2., 3., 4.]
    a = Experiment([0., 2., 4., 6.], u, 1.; id="first")
    b = Experiment([0., 3., 6., 9.], u, 1.; id="second")
    m = fitted(NARX([U(1)]), a, [2.])
    for p in (predict(m, b), predict(m, b; horizon=2), simulate(m, b.u; history=prefix(b,1)))
        @test p.trial_id == "second"
        @test only(metrics(p,b)).rmse > 0
        @test_throws ArgumentError metrics(p, a)
        @test_throws ArgumentError diagnostics(p, a)
    end
    free = simulate(fitted(NARX([constant()]), a, [0.]), u)
    @test isnothing(free.trial_id)
    @test only(metrics(free,b)).n == length(b)
end

@testset "Inverse stability probe uses the same precision as filtering" begin
    u = repeat(Float32[1e20, 2e20, 3e20], 64)
    y = Float32.(1e-37 .* Float64.(u).^2)
    a = Experiment(y, u, 1.; id="single")
    b = Experiment(Float64.(y), Float64.(u), 1.; id="double")
    m = fitted(NARX([U(0)^2, E(1)]; contemporaneous=[1]), b, [1e-37,0.2])
    @test innovations(m, a) == innovations(m, b)
    @test innovation_check(m, a) == innovation_check(m, b)
    @test innovation_check(m, a).status == :decayed
end
