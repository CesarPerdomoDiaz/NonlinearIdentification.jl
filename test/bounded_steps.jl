module BoundedStepTests
    using Test, NonlinearIdentification

    @testset "Stationarity after projecting an accepted joint step" begin
        s = ParametricMap(:affine, (p, x) -> p[1] * x + p[2], [U(1)])
        terms = NARX([U(1), constant()])
        u = [1.0, 0.0, 0.0]

        # With x = (1,0), minimizing over the free intercept gives
        # c = (y1+y2-b)/2. The remaining MSE is (b-(y1-y2))^2/4.
        # Mirror the problem to check both bounds. The small common offset
        # exercises the relative-loss stop even with default step tolerances.
        for side in (-1.0, 1.0), (api, offset) in ((:fitmap, 0.0), (:fitmap, 1.0e-9), (:refine, 0.0))
            y1, y2 = side * (2.001 + offset), side * (-0.001 + offset)
            d = Experiment([0.0, y1, y2], u, 1.0)
            lower, upper = [min(0.0, side), -1.0], [max(0.0, side), 1.0]
            p = [side * (1 - 1.0e-9), 0.0]
            m = Model(terms, d, p)
            solve = n -> api === :fitmap ?
                fitmap(s, d, p; lower, upper, maxiter = n) :
                refine(m, d; lower, upper, maxiter = n, atol = 0.0)
            bstar = clamp(y1 - y2, lower[1], upper[1])
            cstar = (y1 + y2 - bstar) / 2
            optimum = (bstar - (y1 - y2))^2 / 4

            short = solve(1)
            b, c = short.parameters
            @test short.trace[end].accepted && b == bstar
            @test abs(b + 2c - y1 - y2) > 0.9
            @test !short.converged && short.reason === :maxiter
            @test short.loss > optimum + 0.24

            r = solve(30)
            b, c = r.parameters
            @test r.converged
            @test b == bstar && abs(c - cstar) < 1.0e-7
            @test r.loss ≈ optimum atol = 1.0e-13 rtol = 0
            @test abs(b + 2c - y1 - y2) < 1.0e-7
            @test side * (b + c - y1) < 0
            @test issorted([t.loss for t in r.trace]; rev = true)
            @test only(m.equations).coefficients == p == [side * (1 - 1.0e-9), 0.0]
        end

        @testset "A genuine boundary optimum and unchanged interior stops" begin
            # The only movable coordinate reaches its constrained optimum.
            d = Experiment([0.0, 2.0, 0.0], u, 1.0)
            box = (; lower = [0.0, 0.0], upper = [1.0, 0.0])
            cap = fitmap(s, d, [1 - 1.0e-9, 0.0]; box..., maxiter = 2)
            @test cap.converged && cap.reason === :gradient
            @test cap.parameters == [1.0, 0.0] && cap.loss ≈ 0.5
            @test length(cap.trace) == 2
            stay = fitmap(s, d, cap.parameters; box..., maxiter = 1)
            @test stay.converged && stay.reason === :gradient && length(stay.trace) == 1

            # A fixed slope must not inhibit interior step or loss convergence.
            fixed = (; lower = [1.0, -1.0], upper = [1.0, 1.0], maxiter = 1)
            exact = Experiment([0.0, 1.5 + 1.0e-9, 0.5 + 1.0e-9], u, 1.0)
            small = fitmap(s, exact, [1.0, 0.5]; fixed...)
            @test small.converged && small.reason === :step
            @test small.loss < 1.0e-22
            noisy = Experiment([0.0, 2.00001, -0.99999], u, 1.0)
            flat = fitmap(s, noisy, [1.0, 0.0]; fixed...)
            @test flat.converged && flat.reason === :loss
            @test flat.loss ≈ 1.0 atol = 1.0e-14
        end
    end
end

module ReleasedGainTests
    using Test, LinearAlgebra, NonlinearIdentification

    @testset "A free step can release an initially excluded gain" begin
        a = repeat([1.0, 1.0, -1.0, -1.0], 16)
        b = repeat([1.0, -1.0, 1.0, -1.0], 16)
        h = 32768.0
        X = hcat(h * a + b, h * a)
        y = b - (2 / h) * a
        @test X * [1.0, -1.0 - 2 / h^2] == y
        @test all(>(0), X' * (-y))
        d = Experiment([0.0;y], hcat(transpose(X), zeros(2)), 0.01)
        spec = NARX([U(1, 1), U(1, 2)])
        for sign in (-1.0, 1.0)
            m = ParametricMap(:balance, (p, x, z) -> sign * p[1] * x + p[2] * z, [U(1, 1), U(1, 2)])
            box = sign > 0 ? (; lower = [0.0, -Inf]) : (; upper = [0.0, Inf])
            first = fitmap(m, d, zeros(2); box..., maxiter = 1)
            p = [sign * first.parameters[1], first.parameters[2]]
            @test p[1] == 0 && p[2] < 0
            @test dot(X[:, 1], X * p - y) / (norm(X[:, 1]) * sqrt(length(y))) < -1.0e-6
            @test !first.converged && first.reason == :maxiter
            r = fitmap(m, d, zeros(2); box...)
            @test r.loss < 1.0e-6
            @test sign * r.parameters[1] ≈ 1 atol = 0.001
        end
        r = refine(Model(spec, d, zeros(2)), d; objective = :prediction, lower = [0.0, -Inf])
        @test r.loss < 1.0e-6
    end
end
