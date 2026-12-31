# How accurately does the package evaluate the equation it stores?
#
# Large coefficients of opposite sign appear whenever neighbouring lags of a
# smooth input are fitted without regularization. Their products then cancel.
# The reference below evaluates the same stored Float64 coefficients on the same
# stored samples in rational arithmetic, so any difference is evaluation error.
# All signals are synthetic.
using NonlinearIdentification: Term

@testset "Equation evaluation under cancellation" begin
    exact(c, x) = sum(Rational{BigInt}(a) * Rational{BigInt}(b) for (a, b) in zip(c, x))
    # Twice-working-precision summation followed by one rounding. The first term
    # is the final rounding, the second the residual error of the compensated sum.
    function bound(T, c, x)
        size = sum(abs(Rational{BigInt}(a) * Rational{BigInt}(b)) for (a, b) in zip(c, x))
        u = Rational{BigInt}(eps(T)) / 2
        2u * abs(exact(c, x)) + 4 * length(c)^2 * u^2 * size
    end

    smooth(n, bandwidth) = [sum(sin(bandwidth * h * k + h^2) / h for h in 1:9) for k in 1:n]
    conditions = Float64[]
    for bandwidth in (0.3, 0.1, 0.04, 0.02)
        n = 240
        u = smooth(n, bandwidth)
        y = [k <= 12 ? 0.0 : sum(0.8^l * u[k - l] for l in 1:12) + 1.0e-3 * sin(1.7k^2) for k in 1:n]
        d = Experiment(y, u, 0.1; id = "smooth")
        m = fit(NARX(vcat(Term[constant()], Term[U(l) for l in 1:12])), d)
        q = only(m.equations)
        push!(conditions, q.condition)
        p = simulate(m, d.u; history = prefix(d, m.warmup))
        one = predict(m, d)
        row(k) = Float64[t.kind === :one ? 1.0 : u[k - t.lag] for t in q.terms]
        @test all(13:n) do k
            x = row(k)
            r, b = exact(q.coefficients, x), bound(Float64, q.coefficients, x)
            abs(Rational{BigInt}(p.values[1, k]) - r) <= b && abs(Rational{BigInt}(one.values[1, k]) - r) <= b
        end
        # The order in which terms are declared must not change a prediction by
        # more than its own rounding.
        order = [7, 13, 1, 10, 4, 2, 12, 5, 9, 3, 11, 6, 8]
        shuffled = Model(NARX(q.terms[order]), d, q.coefficients[order])
        ps = simulate(shuffled, d.u; history = prefix(d, m.warmup))
        @test all(k -> abs(ps.values[1, k] - p.values[1, k]) <= 2eps(p.values[1, k]), 13:n)
    end
    # The fixtures must reach the regime that motivates the check.
    @test minimum(conditions) < 1.0e8 && maximum(conditions) > 1.0e11

    # Exact cancellation of large products leaves the small remainder intact.
    d = Experiment(zeros(4), [1.0, 1.0, 1.0, 1.0], 1.0; id = "cancel")
    spec = NARX([U(1), U(2), constant()]; warmup = 2)
    for (c, value) in (([2.0^60, -2.0^60, 1.0], 1.0), ([2.0^60, 1.0, -2.0^60], 1.0), ([1.0e16, -1.0e16, 0.1], 0.1))
        p = simulate(Model(spec, d, c), d.u; history = prefix(d, 2))
        @test p.values[1, 3:4] == [value, value]
    end

    # Single precision keeps its type and gets the same protection. The large
    # terms must not meet first, or a plain sum would pass too.
    s = Experiment(zeros(Float32, 4), ones(Float32, 4), 1.0; id = "single")
    for c in (Float32[2.0f0^30, 0.1f0, -2.0f0^30], Float32[2.0f0^60, 0.1f0, -2.0f0^60], Float32[0.1f0, -2.0f0^90, 2.0f0^90])
        p = simulate(Model(NARX([U(1), constant(), U(2)]; warmup = 2), s, c), s.u; history = prefix(s, 2))
        @test eltype(p.values) === Float32 && p.values[1, 3:4] == [0.1f0, 0.1f0]
    end
    # Products of Float32 numbers can exceed the Float32 range and still cancel.
    # The answer is the representable exact sum. Three or more magnitudes that
    # are each 1e16 apart are beyond the limit stated in the manual.
    wide = NARX([U(1, 1), U(1, 2), U(1, 3)])
    for (c, x) in (
            (Float32[-1, 3.0f38, -1.0f19], Float32[3.4028235f38, -1.0f19, -3.0f38]),
            (Float32[3.0f38, -3.0f38, 1], Float32[2, 2, 1]),
        )
        w = Experiment(zeros(Float32, 3), repeat(x, 1, 3), 1.0; id = "wide")
        p = simulate(Model(wide, w, c), w.u; history = prefix(w, 1))
        @test p.status === :ok && p.values[1, 2:3] == fill(Float32(exact(c, x)), 2)
    end

    @testset "Direct and rolling paths use the same sum" begin
        n = 240
        u = smooth(n, 0.02)
        y = [k <= 12 ? 0.0 : sum(0.8^l * u[k - l] for l in 1:12) + 1.0e-3 * sin(1.7k^2) for k in 1:n]
        d = Experiment(y, u, 0.1; id = "paths")
        spec = NARX(vcat(Term[constant()], Term[U(l) for l in 1:12]))
        m = fitdirect(spec, d; horizon = 3)
        q = only(m.model.equations)
        p = predict(m, d)
        @test all(
            k -> p.valid[k] && let x = Float64[t.kind === :one ? 1.0 : u[k - t.lag] for t in q.terms]
                abs(Rational{BigInt}(p.values[1, k]) - exact(q.coefficients, x)) <= bound(Float64, q.coefficients, x)
            end, (m.model.warmup + 1):n
        )
        recursive = fit(spec, d)
        @test isequal(predict(recursive, d; horizon = 3).values[:, 40:n], predict(recursive, d).values[:, 40:n])
    end

    @testset "A product inside a term is rounded as in the fit" begin
        # The sum is accurate for those rounded regressors. It is not for
        # exact powers, and the manual says so.
        n = 240
        u = smooth(n, 0.02)
        y = [k <= 12 ? 0.0 : sum(0.8^l * u[k - l] for l in 1:12) + 1.0e-3 * sin(1.7k^2) for k in 1:n]
        d = Experiment(y, u, 0.1; id = "paths")
        cubic = NARX([constant(); [U(l)^p for l in 1:4 for p in 1:3]])
        m = fit(cubic, d)
        q = only(m.equations)
        p = predict(m, d)
        powers(k) = [
            t.kind === :one ? (1.0, big(1) // 1) : let a = t.kind === :mul ? t.args : (t,)
                    v = [u[k - f.lag] for f in a]
                    (prod(v), prod(Rational{BigInt}.(v)))
            end for t in q.terms
        ]
        rounded = Bool[]
        for k in (m.warmup + 1):n
            x = powers(k)
            r = first.(x)
            @test abs(Rational{BigInt}(p.values[1, k]) - exact(q.coefficients, r)) <= bound(Float64, q.coefficients, r)
            push!(
                rounded, abs(Rational{BigInt}(p.values[1, k]) - exact(q.coefficients, last.(x))) >
                    bound(Float64, q.coefficients, r)
            )
        end
        @test any(rounded)
    end

    # An overflowed sum ends the trajectory.
    d = Experiment(zeros(4), ones(4), 1.0; id = "overflow")
    spec = NARX([U(1), U(2), constant()]; warmup = 2)
    p = simulate(Model(spec, d, [1.0e308, 1.0e308, 0.0]), 2 .* d.u; history = prefix(d, 2))
    @test p.status === :diverged && :nonfinite in p.warnings
end
