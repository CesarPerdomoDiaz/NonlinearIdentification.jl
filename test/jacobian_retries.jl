module JacobianRetries
using LinearAlgebra
using Test, NonlinearIdentification

@testset "Equal off-centre residual probes" begin
    function probe(f; x = 0.0, lo = -Inf, hi = Inf)
        calls = Float64[]
        function tracked(p)
            t = only(p)
            @assert lo <= t <= hi && isfinite(t) && t != x
            push!(calls, t)
            f(t)
        end
        p = [x]
        r = f(x)
        J = NonlinearIdentification._residual_jacobian(tracked, p, r, [lo], [hi])
        @assert only(p) == x && r == f(x)
        (; J, calls)
    end

    z = [0.25, 0.5, 0.75, 1.0]
    target = exp.(-((z .- 0.2) .^ 2))
    gaussian(p, x) = exp(-((x - p[1]) / 1.0e-7)^2)
    spec = ParametricMap(:center, gaussian, [U(0)]; contemporaneous = [1])
    d = Experiment(target, z .* 1.0e-7, 1.0)

    @testset "Analytic derivatives and signed recovery" begin
        for width in (1.0e-7, 1.0e-8, 1.0e-10)
            f(t) = (exp.(-((z .- t / width) .^ 2)) - target) / 2
            q = probe(f)
            @test !isnothing(q.J)
            @test 4 <= length(q.calls) <= 12
            @test all(diff(q.calls[1:2:end]) .< 0)
            @test q.calls[1:2:end] == -q.calls[2:2:end]
            @test length(unique(q.calls)) == length(q.calls)
            exact = z .* exp.(-z .^ 2) ./ width
            err = maximum(abs, vec(q.J) - exact) / maximum(abs, exact)
            @test err <= 5.0e-5
            @test only(2 .* q.J' * f(0.0)) ≈ sum(2 .* exact .* f(0.0)) rtol = 5.0e-5
            println("width=", width, " probes=", length(q.calls), " relative Jacobian error=", err)
        end
        fit = fitmap(spec, d, [0.0])
        @test fit.converged && length(fit.trace) > 1
        @test isapprox(only(fit.parameters), 2.0e-8; rtol = 5.0e-6, atol = 0.0)
        @test fit.loss < 1.0e-12
        @test fit.loss == model_loss(fit.model, d)
        println(
            "Gaussian fit centre=", only(fit.parameters), " loss=", fit.loss,
            " reason=", fit.reason, " steps=", length(fit.trace) - 1
        )

        # Both clipped starting probes are saturated. Their distances differ.
        opposite = Experiment(target, -z .* 1.0e-7, 1.0)
        reflected = fitmap(spec, opposite, [0.0]; lower = [-5.0e-6], upper = [4.0e-6], objective = :simulation)
        @test reflected.converged && reflected.loss < 1.0e-12
        @test isapprox(only(reflected.parameters), -2.0e-8; rtol = 5.0e-6, atol = 0.0)
        clipped = probe(t -> [gaussian((t,), 5.0e-8) - 1]; lo = -5.0e-6, hi = 4.0e-6)
        @test clipped.calls[1:2] == [4.0e-6, -5.0e-6]
        @test length(clipped.calls) <= 12 && all(x -> -5.0e-6 <= x <= 4.0e-6, clipped.calls)
        @test only(clipped.J) ≈ exp(-0.25) / 1.0e-7 rtol = 5.0e-5
    end

    @testset "Exact fits, genuine stationary points and ordinary calls" begin
        for (f, n) in ((t -> [1.0], 2), (t -> [t^2], 2), (t -> [1 + t^2], 4))
            q = probe(f)
            @test iszero(q.J) && length(q.calls) == n
        end
        ridge = probe(t -> [exp(-(t / 1.0e-7)^2) - 2])
        @test iszero(ridge.J) && 4 <= length(ridge.calls) <= 12
        plain = probe(t -> [2t + 1])
        @test only(plain.J) ≈ 2 && length(plain.calls) == 2
        fixed = probe(t -> [2t + 1]; lo = 0.0, hi = 0.0)
        @test iszero(fixed.J) && isempty(fixed.calls)
        lower = probe(t -> [2t + 1]; lo = 0.0)
        @test only(lower.J) ≈ 2 && length(lower.calls) == 1
        upper = probe(t -> [2t + 1]; hi = 0.0)
        @test only(upper.J) ≈ 2 && length(upper.calls) == 1
        half = probe(t -> [t < 0 ? Inf : 2t + 1])
        @test only(half.J) ≈ 2 && length(half.calls) == 2

        function at_origin(f, y)
            law = ParametricMap(:stationary, f, [U(0)]; contemporaneous = [1])
            fitmap(law, Experiment(y, ones(length(y)), 1.0), [0.0])
        end
        for sol in (
                at_origin((p, x) -> p[1]^2, -ones(4)),
                at_origin((p, x) -> p[1]^2, zeros(4)),
                at_origin((p, x) -> p[1], [1.0, -1.0, 1.0, -1.0]),
                at_origin((p, x) -> exp(-(p[1] / 1.0e-7)^2), fill(2.0, 4)),
                at_origin((p, x) -> 1.0, zeros(4)),
            )
            @test sol.converged && sol.reason === :gradient
            @test sol.parameters == [0.0] && length(sol.trace) == 1
        end
        # A zero column must not hide a second, active coordinate.
        g = ParametricMap(:joint, (p, x) -> p[1]^2 + p[2] * x, [U(0)]; contemporaneous = [1])
        coupled = fitmap(g, Experiment(2z, z, 1.0), [0.0, 0.0])
        @test coupled.converged && coupled.parameters ≈ [0.0, 2.0]
    end

    @testset "Unresolved probes fail closed" begin
        narrow(p, x) = exp(-((x - p[1]) / 1.0e-18)^2)
        bad = ParametricMap(:unresolved, narrow, [U(0)]; contemporaneous = [1])
        unresolved = fitmap(bad, Experiment(target, z .* 1.0e-18, 1.0), [0.0])
        @test !unresolved.converged && unresolved.reason === :invalid_jacobian
        @test unresolved.parameters == [0.0] && length(unresolved.trace) == 1
        @test isfinite(unresolved.loss) && unresolved.loss > 0
        # An even, shrinking row must not hide another row stuck on a plateau.
        for f in (
                t -> [iszero(t) ? 1.0 : 2.0],
                t -> [1.0e18 * t^2 + 1, iszero(t) ? 1.0 : 2.0],
            )
            q = probe(f)
            @test isnothing(q.J) && length(q.calls) == 12
        end
        invalid = probe(t -> [iszero(t) ? 1.0 : abs(t) < 1.0e-6 ? Inf : 2.0])
        @test isnothing(invalid.J) && length(invalid.calls) == 3
        # Near a representability boundary no distinct interior pair exists.
        tight = probe(t -> [t == 1.0 ? 1.0 : 2.0]; x = 1.0, lo = prevfloat(1.0), hi = nextfloat(1.0))
        @test isnothing(tight.J) && length(tight.calls) == 2
        # Two unequal inner probes alone are insufficient when secants disagree.
        oscillatory = probe(t -> [iszero(t) ? 1.0 : abs(t) > 1.0e-6 ? 2.0 : sign(t)])
        @test isnothing(oscillatory.J) && length(oscillatory.calls) == 12
        lost = probe(t -> [abs(t) > 1.0e-6 ? 2.0 : abs(t) > 1.0e-8 ? 1.0 + t : 1.0])
        @test isnothing(lost.J) && length(lost.calls) == 6
        println(
            "Unresolved fit reason=", unresolved.reason, " loss=", unresolved.loss,
            " cap=", length(oscillatory.calls)
        )
    end
end

using Test, NonlinearIdentification

@testset "Interior probe failures preserve the accepted point" begin
    NI = NonlinearIdentification
    holes = Any[
        nothing, [NaN, 0.0], [1.0, Inf], [-Inf, 0.0], Float64[],
        [1.0], [1.0, 2.0, 3.0], reshape([1.0, 2.0], 2, 1), 1.0,
        Any[1.0, missing], Any[nothing, 1.0], Vector{Any}(undef, 2),
    ]
    @testset "Malformed or absent pair member" begin
        # The outer probes agree. A bad value on either side of either
        # the first or the second inner pair ends the attempt immediately.
        for hole in holes, fail_at in 3:6
            count = Ref(0)
            function f(q)
                count[] += 1
                @assert count[] <= fail_at
                count[] == fail_at && return hole
                t = only(q)
                abs(t) > 1.0e-6 ? [2.0, 3.0] : [1 + t, 2 + 2t]
            end
            p, r = [0.0], [1.0, 2.0]
            J = NI._residual_jacobian(f, p, r, [-Inf], [Inf])
            @test isnothing(J) && count[] == fail_at && p == [0.0] && r == [1.0, 2.0]
        end
        for hole in holes
            @test isnothing(NI._residual_jacobian(_ -> hole, [0.0], [1.0, 2.0], [-Inf], [Inf]))
        end
        @test NI._jacobian_probe_ok(view([1.0, 2.0, 3.0], 1:2), [0.0, 0.0])
    end

    @testset "Zero scratch and independent slope changes" begin
        h = cbrt(eps(Float64))
        # Neither an unassigned reference nor a stale matching slope should
        # act as a previous derivative. Each test calls the helper directly.
        col = Vector{Real}(undef, 1)
        n = Ref(0)
        even(q) = (n[] += 1; [1 + 256 * only(q)^2])
        @test NI._retry_equal_probes!(col, even, [0.0], 1, [1.0], [h], [-h], [1 + 256h^2])
        @test n[] == 2 && only(col) === 0.0

        stale = [2.0]
        n[] = 0
        linear(q) = (n[] += 1; [abs(only(q)) > 1.0e-6 ? 2.0 : 1 + 2 * only(q)])
        @test NI._retry_equal_probes!(stale, linear, [0.0], 1, [1.0], [h], [-h], [2.0])
        @test n[] == 4 && isapprox(only(stale), 2.0; rtol = 1.0e-7)
    end

    scale = 2.0^-40
    y = exp(-0.3^2)
    @testset "Accepted iterate survives internal failures" begin
        for hole in holes, side in (-1, 1)
            function residual(q)
                b = q[2] / scale
                if b == 0.0 && 1.0e-8 < side * q[1] < 1.0e-6
                    return hole
                end
                [b - 1, (1 + b) * exp(-((0.5 - q[1] / 1.0e-7)^2)) - y]
            end
            start = [0.0, -scale]
            s = NI._local_lsq(residual, start, [-Inf, -Inf], [Inf, 0.0], 5, 1.0e-10, 1.0e-8, 1_000_000)
            @test !s.converged && s.reason === :invalid_jacobian && length(s.trace) == 2
            @test start == s.initial == s.trace[1].parameters == [0.0, -scale]
            @test s.trace[2].accepted && s.parameters == s.trace[2].parameters == [0.0, 0.0]
            @test s.loss == s.trace[2].loss == sum(abs2, residual(s.parameters)) < s.trace[1].loss
        end
    end

    @testset "Real-valued map with a hole after clipping" begin
        for side in (-1, 1)
            function response(p, x)
                b = p[2] / scale
                x < 0 && return b
                b == 0.0 && 1.0e-8 < side * p[1] < 1.0e-6 && throw(DomainError(p[1]))
                (1 + b) * exp(-((x - p[1] / 1.0e-7)^2))
            end
            spec = ParametricMap(:hole, response, [U(0)]; contemporaneous = [1])
            d = Experiment([1.0, y], [-1.0, 0.5], 1.0)
            s = fitmap(spec, d, [0.0, -scale]; upper = [Inf, 0.0])
            @test !s.converged && s.reason === :invalid_jacobian
            @test length(s.trace) == 2 && s.trace[2].accepted
            @test s.parameters == s.trace[2].parameters == [0.0, 0.0]
            @test s.loss == s.trace[2].loss == model_loss(s.model, d) < s.trace[1].loss
            println(
                "domain hole side=", side, " accepted=", s.parameters,
                " reason=", s.reason, " saved loss=", s.loss
            )
        end
    end
end

@testset "Recomputed derivative when clipping activates a parameter" begin
    # Channel x < 0 measures a scaled offset b directly. For x >= 0,
    # offset -1 switches the Gaussian off. Its centre cannot matter until
    # the first constrained step lands at b = 0. That step is smaller
    # than the default absolute tolerance despite its large effect.
    scale = 2.0^-40
    function activate(width, z, target)
        function response(p, x)
            b = p[2] / scale
            x < 0 && return b
            (1 + b) * exp(-((x - p[1] / width)^2))
        end
        spec = ParametricMap(:activation, response, [U(0)]; contemporaneous = [1])
        d = Experiment([1.0, target], [-1.0, z], 1.0)
        s = fitmap(spec, d, [0.0, -scale]; upper = [Inf, 0.0])
        println(
            "width=", width, " z=", z, " first=", s.trace[2].parameters,
            " final=", s.parameters, " reason=", s.reason, " converged=", s.converged,
            " steps=", length(s.trace) - 1, " loss=", s.loss
        )
        @test s.trace[2].parameters == [0.0, 0.0]
        @test s.trace[2].accepted && s.trace[2].step == scale < 1.0e-10
        @test s.loss == model_loss(s.model, d)
        s
    end
    good = activate(1.0e-7, 0.5, exp(-0.3^2))
    @test good.converged && length(good.trace) > 2
    @test good.parameters[2] == 0.0
    @test isapprox(good.parameters[1], 2.0e-8; rtol = 5.0e-5, atol = 0.0)
    @test abs(good.loss - 0.5) <= 1.0e-11
    failed = activate(1.0e-18, 0.5, exp(-0.3^2))
    @test !failed.converged && failed.reason === :invalid_jacobian
    @test length(failed.trace) == 2 && failed.loss > 0.5
    stationary = activate(1.0e-7, 0.0, 2.0)
    @test stationary.converged && stationary.reason === :gradient
    @test length(stationary.trace) == 2 && stationary.parameters == [0.0, 0.0]
end

end
