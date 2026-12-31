@testset "Damping can hide a resolvable sensor difference" begin
    # The common component is orthogonal to the signal of interest.
    z = repeat([1.0, -1.0, 1.0, -1.0], 16)
    for sign in (-1.0, 1.0), scale in (1.0, 1024.0)
        x = 2.0^20 .* repeat([1.0, 1.0, -1.0, -1.0], 16)
        X = hcat(x, scale * (x + sign * z))
        d = Experiment([0.0; z], hcat(transpose(X), zeros(2)), 0.01)
        m = Model(NARX([U(1, 1), U(1, 2)]), d, [0.0, 0.0])
        early = refine(m, d; objective = :prediction, maxiter = 1)
        @test early.trace[end].accepted
        @test early.loss > 0.99
        @test !early.converged && early.reason === :maxiter
        solution = refine(m, d; objective = :prediction)
        @test solution.converged
        # At a gradient stop, |X' * e| <= tol * sqrt(n) * column norm.
        # The smallest singular value converts that to a residual bound.
        Xn = X ./ [norm(v) for v in eachcol(X)]'
        residual = (X * solution.parameters - z) / sqrt(length(z))
        tol = 1.0e-10 + 1.0e-8 * norm(residual)
        @test norm(residual) <= sqrt(2) * tol / minimum(svdvals(Xn))
        @test solution.loss ≈ sum(abs2, residual) atol = 1.0e-13
        precise = refine(m, d; objective = :prediction, rtol = 1.0e-13, atol = 1.0e-15, maxiter = 70)
        @test precise.loss < 1.0e-12
        @test precise.parameters ≈ [-sign, sign / scale] atol = 1.0e-6
    end
end
