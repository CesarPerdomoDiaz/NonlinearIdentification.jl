module LocalSolverChecks
using Test, LinearAlgebra, NonlinearIdentification
const NI = NonlinearIdentification
const LARGE = 2.0^20
const SMALL = 2.0^-14

# Known, exactly attainable solutions. Common and differential components
# determine a sum and a difference. The third input is independent of both.
function gains(third)
    if third
        common = LARGE .* repeat([1.0, 1, -1, -1], 2)
        diff = repeat([1.0, -1, 1, -1], 2)
        ref = repeat([1.0, -1, -1, 1], 2)
        @test dot(common, diff) == dot(common, ref) == dot(diff, ref) == 0.0
        X = hcat(common, common + diff, ref)
        y = diff + SMALL * ref
        truth = [-1.0, 1.0, SMALL]
        d = Experiment([0.0;y], hcat(transpose(X), zeros(3)), 0.125)
        terms = [U(1, j) for j in 1:3]
        spec = NARX(terms)
        law = ParametricMap(:three_inputs, (p, x, y, z) -> p[1] * x + p[2] * y + p[3] * z, terms)
    else
        X = repeat([LARGE LARGE; 1.0 -1.0], 4, 1)
        y = repeat([SMALL, 1.0], 4)
        delta = SMALL / (2LARGE)
        truth = [0.5 + delta, -0.5 + delta]
        d = Experiment(y, Matrix(transpose(X)), 0.25)
        terms = [U(0, 1), U(0, 2)]
        spec = NARX(terms; contemporaneous = [1, 2])
        law = ParametricMap(:gains, (p, x, y) -> p[1] * x + p[2] * y, terms; contemporaneous = [1, 2])
    end
    @test X * truth == y
    @test iszero(map_loss(law, d, truth))
    start = zeros(length(truth))
    fixed = Model(spec, d, start)
    scales = [norm(v) for v in eachcol(X)]
    Z = X ./ transpose(scales)
    root = sqrt(length(y))
    for api in (:fitmap, :refine)
        solve(; kw...) = api === :fitmap ? fitmap(law, d, start; kw...) :
            refine(fixed, d; objective = :prediction, kw...)
        # This accepted step passes the old aggregate test while its scaled
        # gradient remains well above threshold. Retain the improved point.
        first = solve(maxiter = 1)
        @test length(first.trace) == 2 && last(first.trace).accepted
        @test !first.converged && first.reason === :maxiter
        @test (third ? 0.99 : 0.49) < first.loss < first.trace[1].loss
        v = (scales / root) .* first.parameters
        λ = last(first.trace).damping
        @test sqrt(λ) * norm(v) < norm(Z * v)
        if third
            @test sqrt(λ) * norm(v[1:2]) > norm(Z[:, 1:2] * v[1:2])
        end
        residual = (X * first.parameters - y) / root
        tol = 1.0e-10 * norm(y) / root + 1.0e-8 * norm(residual)
        @test first.loss ≈ dot(residual, residual) atol = 1.0e-12
        @test norm(Z' * residual, Inf) > 10tol
        @test norm(Z' * residual + λ * v, Inf) < tol / 10
        # Unit conversion makes every coordinate smaller than the absolute
        # step tolerance, including the independent nuisance gain.
        if third && api === :refine
            scaled = Experiment([0.0;y], hcat(transpose(2.0^20 .* X), zeros(3)), 0.125)
            tiny = refine(fixed, scaled; objective = :prediction, maxiter = 1)
            @test last(tiny.trace).accepted && last(tiny.trace).step < 1.0e-10
            @test !tiny.converged && tiny.reason === :maxiter
            @test tiny.loss > 0.99
        end
        sol = solve()
        @test sol.converged && length(sol.trace) > 2
        @test sol.trace[2] == first.trace[2]
        @test sol.loss < 1.0e-8
        @test sol.parameters ≈ truth atol = 2.0e-4 rtol = 0
        @test sol.loss ≈ sum(abs2, X * sol.parameters - y) / length(y) atol = 1.0e-13
        @test issorted(getproperty.(sol.trace, :loss); rev = true)
        precise = solve(rtol = 1.0e-13, atol = 1.0e-15, maxiter = 70)
        @test precise.converged && precise.loss < 1.0e-12
        @test precise.parameters ≈ truth atol = 1.0e-6 rtol = 0
        println(
            length(truth), " gains ", api, " first ", first.reason, " ", first.loss,
            " final ", sol.reason, " ", sol.loss, " steps ", length(sol.trace) - 1,
            " precise ", precise.loss
        )
    end
    return
end

@testset "Weak contrast with a fitted common mode or independent third input" begin
    gains(false)
    gains(true)
end

@testset "A narrow peak with opposite linear drifts" begin
    u = repeat([1.0, -1.0], 4)
    d = Experiment([0.0;ones(8)], [u;0.0], 0.125)
    for side in (-1.0, 1.0)
        w = 1.0e-7
        peak(p, x) = exp(-((p - side * w / 2) / w)^2) + x * p
        law = ParametricMap(:peak, (p, x) -> peak(p[1], x), [U(1)])
        # L(p) = (exp(-((p-side*w/2)/w)^2)-1)^2+p^2.
        a = exp(-0.25)
        @test map_loss(law, d, [0.0]) ≈ (a - 1)^2
        @test map_loss(law, d, [side * w / 2]) ≈ (w / 2)^2 rtol = 1.0e-8
        @test 2 * (a - 1) * a / w < -3.0e6
        calls = Float64[]
        f(t) = [peak(t, x) - 1 for x in u]
        observed(q) = (push!(calls, only(q)); f(only(q)))
        p, r = [0.0], f(0.0)
        radii = [Inf]
        J = NI._residual_jacobian(observed, p, r, [-Inf], [Inf], radii)
        @test !isnothing(J) && 4 <= length(calls) <= 12
        @test f(calls[1]) != f(calls[2])
        @test calls[1:2:end] == -calls[2:2:end]
        @test only(radii) == calls[end - 1] < calls[1]
        @test p == [0.0] && r == f(0.0)
        @test vec(J) ≈ side * a / w .+ u rtol = 5.0e-5
        @test only(2 .* J' * r) / length(r) ≈ 2side * (a - 1) * a / w rtol = 5.0e-5
        for opt in ((;), (; atol = 1.0e-16, rtol = 1.0e-12))
            s = fitmap(law, d, [0.0]; opt...)
            @test length(s.trace) > 1 && s.trace[2].accepted
            @test s.converged || (s.reason === :maxiter && s.loss < 1.0e-13)
            @test s.loss == model_loss(s.model, d) < 1.0e-10
            @test abs(only(s.parameters) / w - side / 2) < 0.003
            println("peak ", side, " ", s.reason, " ", s.loss, " p/w ", only(s.parameters) / w)
        end
    end
end

@testset "Unresolved split tails, missing probes and ordinary stationarity" begin
    # Stable drift slopes alone cannot resolve a plateau. A failed
    # refinement keeps the previous finite point and cannot certify a stop.
    for bad in (false, true)
        calls = Ref(0)
        function plateau(p)
            t = only(p)
            calls[] += 1
            if bad && 0.0 < abs(t) < 1.0e-6
                return [NaN, NaN]
            end
            c = exp(-((t / 1.0e-18) - 0.5)^2) - 1
            [c + t, c - t]
        end
        s = NI._local_lsq(plateau, [0.0], [-Inf], [Inf], 10, 1.0e-10, 1.0e-8, 10000)
        @test !s.converged && s.reason === :invalid_jacobian
        @test s.parameters == [0.0] && isfinite(s.loss) && length(s.trace) == 1
        @test calls[] == (bad ? 4 : 13)
    end
    for (f, n) in (
            (t -> [1 + t, 1 - t], 3), (t -> [t, -t], 3),
            (t -> [1 + (t / 1.0e-6)^2 + t, 1 + (t / 1.0e-6)^2 - t], 5),
        )
        calls = Ref(0)
        tracked(p) = (calls[] += 1; f(only(p)))
        s = NI._local_lsq(tracked, [0.0], [-Inf], [Inf], 3, 1.0e-10, 1.0e-8, 10000)
        @test s.converged && s.reason === :gradient && s.parameters == [0.0]
        @test calls[] == n
    end
    # Substantial curvature with an unambiguously nonstationary derivative.
    calls = Ref(0)
    curve(p) = (calls[] += 1; [1 + (p[1] / 1.0e-6)^2 + p[1]])
    J = NI._residual_jacobian(curve, [0.0], [1.0], [-Inf], [Inf], [Inf])
    @test calls[] == 2 && only(J) ≈ 1.0
    # A zero-residual row with high curvature cannot affect the score.
    calls[] = 0
    clear(p) = (calls[] += 1; [(p[1] / 1.0e-6)^2, 1 + p[1], 1 - p[1]])
    J = NI._residual_jacobian(clear, [0.0], [0.0, 1.0, 1.0], [-Inf], [Inf], [Inf])
    @test calls[] == 2 && vec(J) ≈ [0.0, 1.0, -1.0]
end

@testset "Ordinary interior stops with independent columns" begin
    for (target, noise, reason) in ((1.0e-9, 0.0, :step), (1.0e-5, 1.0, :loss))
        calls = Ref(0)
        function linear(p)
            calls[] += 1
            x, y = p .- (0.5 + target)
            [x + noise, x - noise, y + noise, y - noise]
        end
        s = NI._local_lsq(linear, [0.5, 0.5], fill(-Inf, 2), fill(Inf, 2), 1, 1.0e-10, 1.0e-8, 20000)
        @test s.converged && s.reason === reason
        @test calls[] == 6 && s.trace[end].accepted
    end
end

@testset "What is reproduced, and a step of a gain near zero" begin
    x, z, w = repeat([1.0, -1], 8), repeat([1.0, 1, -1, -1], 4), repeat([1.0, -1, -1, 1], 4)
    # One output is reproduced to 1e-12 and the other is at its minimum. Nothing is left to do.
    spec = NARX([[U(0, 1)], [U(0, 1)]]; contemporaneous = [1])
    d = Experiment(permutedims([2x .+ 1.0e-12z 3x .+ w]), permutedims(x), 1.0)
    done = refine(Model(spec, d, [[2 + 1.0e-12 / 3], [3.0]]), d; objective = :prediction)
    @test done.converged && done.reason === :gradient && length(done.trace) == 1
    # The gain of a strong input is zero. A step of 1e-10 is short, though not relative to the gain.
    law = ParametricMap(:two_gains, (p, a, b) -> p[1] * a + p[2] * b, [U(0, 1), U(0, 2)]; contemporaneous = [1, 2])
    r = fitmap(law, Experiment(z, permutedims([z 1.0e3x]), 1.0), [1.0, 1.0e-7])
    @test r.converged && r.reason === :step && 1.0e-12 < last(r.trace).step < 1.0e-10
    @test abs(last(r.parameters)) < 1.0e-12
end

end
