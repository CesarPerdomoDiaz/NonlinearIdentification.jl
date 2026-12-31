module ActiveBoundInputs
using LinearAlgebra, Test, NonlinearIdentification
const NI = NonlinearIdentification

@testset "Inward derivatives on both faces" begin
    phase = repeat([0.0, 0.5, 1.0, 1.5], 16)
    delayed = Experiment([0.0;sinpi.(phase .+ 0.2)], [phase;0.0], 2.5e-6)
    x = repeat([-1.0, 1.0], 32)
    convex = Experiment([0.0;x .- 1], [x;0.0], 1.0)
    square = Experiment(zeros(3), [1.0e6, 1.0e6, 0.0], 1.0)
    z = repeat([0.75, 1.0, 1.25, 1.5, 1.75, 2.0], 4)
    spot = Experiment([0.0;exp.(-0.5 .* (z .- 0.5) .^ 2)], [1.0e-6 .* z;0.0], 0.01)

    for sign in (-1.0, 1.0)
        # Reflect each model in p=0 to exchange the upper and lower bounds.
        box(w) = (; lower = [min(0.0, sign * w)], upper = [max(0.0, sign * w)])
        law(f) = ParametricMap(:response, (p, x) -> f(sign * p[1], x), [U(1)])
        solve(s, d, w) = fitmap(s, d, [0.0]; box(w)...)
        amplitude = law((p, t) -> (1 - p * t)^2)
        a = solve(amplitude, square, 1.0e-5)
        @test a.loss < 1.0e-12 && abs(sign * 1.0e6 * only(a.parameters) - 1) < 0.001
        @test solve(law((q, t) -> (1 - q * (t / 1.0e6))^2), square, 10.0).loss < 1.0e-12

        gaussian = law((p, v) -> exp(-0.5 * ((v - p) / 1.0e-6)^2))
        g = solve(gaussian, spot, 8.0e-6)
        @test g.loss < 1.0e-12 && abs(sign * 1.0e6 * only(g.parameters) - 0.5) < 1.0e-5

        # Balanced phases give loss 1 - cospi(2e5*(delay-1e-6)).
        delay = law((p, t) -> sinpi(t + 2.0e5 * p))
        d = solve(delay, delayed, 7.0e-6)
        @test d.loss < 1.0e-10 && abs(sign * 1.0e6 * only(d.parameters) - 1) < 1.0e-4
        @test solve(delay, delayed, 5.0e-6).loss < 1.0e-10
        @test solve(law((q, t) -> sinpi(t + 0.2q)), delayed, 7.0).loss < 1.0e-16

        # L(q) = (q-1)^2 + (q^2+1)^2 has L'' >= 6 everywhere.
        parabola(c) = law((p, t) -> (c * p) * t + (c * p)^2)
        b = solve(parabola(1.0e6), convex, 5.0e-6)
        q = sign * 1.0e6 * only(b.parameters)
        @test b.loss ≈ (q - 1)^2 + (q^2 + 1)^2
        @test b.loss < 1.68 && abs(q - 0.3129084) < 0.01
        @test solve(parabola(1.0), convex, 5.0).loss < 1.68
        for r in (a, g, d, b)
            @test length(r.trace) > 1 && any(step -> step.accepted, r.trace[2:end])
            @test all(step -> sign * only(step.parameters) >= 0, r.trace)
        end
        println(
            "face=", sign, " losses=", (a.loss, g.loss, d.loss, b.loss),
            " stops=", (a.reason, g.reason, d.reason, b.reason)
        )
    end
end

@testset "Genuine optima, fixed coordinates and probe limits" begin
    for side in (-1.0, 1.0)
        lo, hi = [min(0.0, side)], [max(0.0, side)]
        for (f, n) in ((t -> 1 + t, 2), (t -> 1 - t, 1), (t -> 0.0, 1))
            seen = Float64[]
            residual(p) = (push!(seen, only(p)); [f(side * only(p))])
            J = NI._residual_jacobian(residual, [0.0], [f(0.0)], lo, hi, [Inf])
            @test !isnothing(J) && length(seen) == n
            @test all(t -> 0 < side * t <= 1, seen)
        end
        data = Experiment([0.0, -side, -side], ones(3), 1.0)
        gain = ParametricMap(:gain, (p, x) -> p[1] * x, [U(1)])
        best = fitmap(gain, data, [0.0]; lower = lo, upper = hi)
        @test best.converged && best.reason === :gradient && best.parameters == [0.0]
        fixed = fitmap(gain, data, [0.0]; lower = [0.0], upper = [0.0])
        @test fixed.converged && fixed.parameters == [0.0]
        for bad in (nothing, [Inf], [NaN], Float64[], [1.0, 2.0], Any[missing])
            calls = Ref(0)
            hole(p) = (calls[] += 1; abs(p[1]) < 1.0e-6 ? bad : [2.0])
            @test isnothing(NI._residual_jacobian(hole, [0.0], [1.0], lo, hi, [Inf]))
            @test calls[] == 2
        end
        calls = Ref(0)
        unresolved(p) = (calls[] += 1; [iszero(p[1]) ? 1.0 : 2.0])
        r = NI._local_lsq(unresolved, [0.0], lo, hi, 4, 1.0e-10, 1.0e-8, 10000)
        @test !r.converged && r.reason === :invalid_jacobian
        @test calls[] == 7 && r.parameters == [0.0] && length(r.trace) == 1
        # A large slope must not overflow the projected gradient before scaling.
        strong(p) = [1.0e120 + 1.0e200 * side * p[1]]
        s = NI._local_lsq(strong, [0.0], lo, hi, 1, 1.0e-10, 1.0e-8, 10000; level = [1.0e120])
        @test s.converged && s.reason === :gradient && s.parameters == [0.0]
        # Only the opposite endpoint is representable. Never retry a duplicate.
        tight = side > 0 ? ([1.0], [nextfloat(1.0)]) : ([prevfloat(1.0)], [1.0])
        seen = Float64[]
        edge(p) = (push!(seen, p[1]); [2.0])
        @test isnothing(NI._residual_jacobian(edge, [1.0], [1.0], tight..., [Inf]))
        @test length(seen) == 1 && only(seen) != 1.0
    end
end

@testset "Numeric parameters and bounds before map evaluation" begin
    d = Experiment([0.0, 1.0, 1.0], ones(3), 1.0)
    count = Ref(0)
    f = ParametricMap(:gain, (p, x) -> (count[] += 1; p[1] * x), [U(1)])
    base = Model(NARX([U(1)]), d, [1.0])
    for bad in (
            "1", ['1'], Any['1'], missing, [missing], [true], [1 + 0im], [:a],
            [NaN], Dict(:a => 1.0), Set([1.0]), reshape([1.0], 1, 1), Iterators.repeated(1.0),
        )
        @test_throws ArgumentError map_residuals(f, d, bad)
        @test_throws ArgumentError map_loss(f, d, bad)
        @test_throws ArgumentError fitmap(f, d, bad)
        @test_throws ArgumentError fitmap(f, d, [1.0]; lower = bad)
        @test_throws ArgumentError fitmap(f, d, [1.0]; upper = bad)
        @test_throws ArgumentError refine(base, d; lower = bad)
        @test_throws ArgumentError refine(base, d; upper = bad)
    end
    @test_throws ArgumentError fitmap(f, d, "1"; lower = "0", upper = "1")
    @test_throws ArgumentError map_loss(f, d, [Inf])
    @test_throws ArgumentError fitmap(f, d, [1.0]; upper = [big(2)^1100])
    @test_throws DimensionMismatch fitmap(f, d, [1.0]; upper = (1.0, 2.0))
    @test count[] == 0
    for p in ([1.0], (1,), 1:1, (i for i in [1.0]), Float32[1], Any[1 // 1])
        @test iszero(map_loss(f, d, p))
    end
    @test fitmap(f, d, (1,); lower = [-Inf], upper = (Inf,)).parameters == [1.0]
    @test fitmap(f, d, [1.0]; lower = 0:0, upper = 2:2).converged
end
end
