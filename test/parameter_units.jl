module ParameterUnitTests
using Test, LinearAlgebra, Random, NonlinearIdentification

# Least squares in 256-bit normal equations, independent of the solver.
function minimum_loss(X, y)
    A, b = big.(X), big.(y)
    return Float64(sum(abs2, A * ((A' * A) \ (A' * b)) - b) / length(b))
end

const CHARGE = (
    one = (law = (p, v) -> p[1] * v, design = v -> [v;;], truth = [1.0e-12]),
    two = (law = (p, v) -> p[1] * v + p[2] * v^2, design = v -> [v v .^ 2], truth = [1.0e-12, -5.0e-14]),
)

function charge_record(name, noise; seed, truth = CHARGE[name].truth, n = 260)
    rng = Xoshiro(seed)
    v = name === :one ? 4 .* (2rand(rng, n) .- 1) : 5 .+ randn(rng, n)
    X = CHARGE[name].design(v)
    q = X * truth
    return (; v, X, q = q .+ noise * maximum(abs, q) .* randn(rng, n))
end

@testset "A converged charge law is at the least-squares minimum" begin
    # Charge q = C0*V + C1*V^2 with C0 = 1 pF. The same record in coulombs and
    # picocoulombs, from no charge at all to a start of one farad.
    for name in (:one, :two), noise in (1.0e-3, 1.0e-5), seed in (90210, 90211)
        z = charge_record(name, noise; seed)
        lowest = minimum_loss(z.X, z.q)
        spec = ParametricMap(name, CHARGE[name].law, [U(0)]; contemporaneous = [1])
        for unit in (1.0, 1.0e12), first in (0.0, 1.0e-13, 2.0e-11, 1.0e-10, 1.0e-9, 1.0e-6, 1.0e-3, 1.0)
            d = Experiment(unit .* z.q, z.v, 1.0)
            start = unit .* (name === :one ? [first] : [first, 0.0])
            r = fitmap(spec, d, start)
            @test r.converged
            @test r.loss / unit^2 <= (1 + 1.0e-6) * lowest
        end
    end
end

@testset "Small parameters that are zero, bounded or known exactly" begin
    law = ParametricMap(:two, CHARGE.two.law, [U(0)]; contemporaneous = [1])
    # The curvature is absent. Its estimate is only noise around zero.
    z = charge_record(:two, 1.0e-3; seed = 77, truth = [1.0e-12, 0.0])
    for unit in (1.0, 1.0e12), start in ([0.0, 0.0], [2.0e-11, 1.0e-12], [1.0, 1.0])
        r = fitmap(law, Experiment(unit .* z.q, z.v, 1.0), unit .* start)
        @test r.converged && r.loss / unit^2 <= (1 + 1.0e-6) * minimum_loss(z.X, z.q)
    end
    # The curvature stops at zero. The remaining capacitance has a closed form.
    z = charge_record(:two, 1.0e-3; seed = 78)
    for unit in (1.0, 1.0e12), start in ([2.0e-11, 0.0], [2.0e-11, 1.0e-13], [1.0, 1.0])
        r = fitmap(law, Experiment(unit .* z.q, z.v, 1.0), unit .* start; lower = [-Inf, 0.0])
        @test r.converged && r.parameters[2] == 0
        @test r.loss / unit^2 <= (1 + 1.0e-6) * minimum_loss(z.X[:, 1:1], z.q)
    end
    # Without noise only rounding is left, whatever the start.
    z = charge_record(:two, 0.0; seed = 79)
    for unit in (1.0, 1.0e12), start in ([0.0, 0.0], [2.0e-11, 0.0], [1.0, 1.0])
        r = fitmap(law, Experiment(unit .* z.q, z.v, 1.0), unit .* start)
        @test r.converged && sqrt(r.loss) / unit <= 1.0e-9 * norm(z.q) / sqrt(length(z.q))
        @test r.parameters ./ unit ≈ CHARGE.two.truth rtol = 1.0e-6
    end
end

@testset "An RC discharge of ten picofarads" begin
    n, rng = 220, Xoshiro(4411)
    u = [isodd(k ÷ 23) ? 1.0 : 0.0 for k in 1:n]
    rc(c, y, u) = (a = exp(-1.0e-6 / (1.0e6 * c)); a * y + (1 - a) * u)
    y = zeros(n)
    for k in 2:n
        y[k] = rc(1.0e-11, y[k - 1], u[k - 1]) + 0.005randn(rng)
    end
    d = Experiment(y, u, 1.0e-6)
    farads = ParametricMap(:rc, (p, y, u) -> rc(p[1], y, u), [Y(1), U(1)])
    scaled = ParametricMap(:rc, (p, y, u) -> rc(1.0e-11p[1], y, u), [Y(1), U(1)])
    for objective in (:prediction, :simulation)
        ref = fitmap(scaled, d, [2.0]; objective, maxiter = 200)
        # The scaled reference is itself checked by a scan and golden section.
        loss(c) = map_loss(scaled, d, [c]; objective)
        lo, hi = 0.5, 2.0
        for _ in 1:90
            a, b = lo + 0.381966(hi - lo), hi - 0.381966(hi - lo)
            loss(a) < loss(b) ? (hi = b) : (lo = a)
        end
        @test ref.converged && ref.loss <= (1 + 1.0e-8) * loss((lo + hi) / 2)
        for start in (3.0e-11, 1.5e-11, 5.0e-12, 2.0e-12, 1.0e-10, 1.0e-13, 1.0e-6, 1.0e-3)
            # A start of the wrong order needs time, or a word about the size.
            hint = start in (1.0e-6, 1.0e-3) ? (; typical = [1.0e-11], maxiter = 60) :
                start == 1.0e-13 ? (; maxiter = 60) : (;)
            r = fitmap(farads, d, [start]; objective, hint...)
            @test r.converged
            @test r.loss <= 1.001 * ref.loss
            @test 1.0e11 * only(r.parameters) ≈ only(ref.parameters) rtol = 1.0e-5
        end
        # A step that follows the start of 1e-6 is as wide as the parameter.
        r = fitmap(farads, d, [1.0e-6]; objective)
        @test r.converged && isempty(r.warnings)
        @test 1.0e11 * only(r.parameters) ≈ only(ref.parameters) rtol = 1.0e-5
    end
end

# Best loss of a*g(c*x) over both gains, by a scan of c and golden section.
function best_gain(g, x, y)
    function loss(c)
        s = g.(c .* x)
        return sum(abs2, dot(s, y) / dot(s, s) .* s .- y) / length(y)
    end
    grid = range(0.05, 6.0; length = 2000)
    c = grid[argmin(loss.(grid))]
    lo, hi = c - 0.01, c + 0.01
    for _ in 1:80
        a, b = lo + 0.381966(hi - lo), hi - 0.381966(hi - lo)
        loss(a) < loss(b) ? (hi = b) : (lo = a)
    end
    return loss((lo + hi) / 2)
end

@testset "Saturating laws with gains from 1.5 down to 1.5e-12" begin
    n, rng = 200, Xoshiro(731)
    v = 2 .* rand(rng, n) .- 1
    noise = 0.01 .* randn(rng, n)
    laws = (tanh = tanh, ratio = x -> x / (1 + abs(x)), expo = x -> exp(x) - 1)
    for (name, g) in pairs(laws)
        y = g.(1.5 .* v) .+ noise
        lowest = best_gain(g, v, y)
        spec = ParametricMap(name, (p, x) -> p[1] * g(p[2] * x), [U(0)]; contemporaneous = [1])
        count = zeros(Int, 2)
        for unit in (1.0, 1.0e4, 1.0e6, 1.0e8, 1.0e10, 1.0e12), s in (0.2, 0.5, 0.9, 1.1, 2.0, 4.0), box in (false, true)
            bounds = box ? (; lower = [0.1, 0.05 / unit], upper = [10.0, 10 / unit]) : (;)
            r = fitmap(spec, Experiment(y, v .* unit, 1.0), [0.8, 1.5s / unit]; bounds...)
            count .+= (r.converged && r.loss <= (1 + 1.0e-6) * lowest, r.converged)
        end
        @test count == [72, 72]
    end
end

@testset "Difference steps lost in rounding or without a scale" begin
    # An offset of one on a signal of 300. A step relative to a start of
    # 1e-12 would vanish in the sum and certify a zero gradient.
    x = collect(300.0:330.0)
    d = Experiment(x .+ 1, x, 1.0)
    offset = ParametricMap(:offset, (p, x) -> x + p[1], [U(0)]; contemporaneous = [1])
    for start in (0.0, 1.0e-300, 1.0e-15, 1.0e-12, 1.0e-9, 1.0e-6, 1.0e-3), objective in (:prediction, :simulation)
        r = fitmap(offset, d, [start]; objective)
        @test r.converged
        @test only(r.parameters) ≈ 1 atol = 1.0e-9
    end
    # From zero the output has to show the size of the step, with or without
    # a hint in the call.
    rng = Xoshiro(812)
    v = 2 .* rand(rng, 200) .- 1
    y = tanh.(1.5 .* v) .+ 0.01 .* randn(rng, 200)
    lowest = best_gain(tanh, v, y)
    law = ParametricMap(:tanh, (p, x) -> p[1] * tanh(p[2] * x), [U(0)]; contemporaneous = [1])
    for unit in (1.0, 1.0e8, 1.0e12)
        d = Experiment(y, v .* unit, 1.0)
        for hint in ((;), (; typical = [1.0, 1 / unit]), (; lower = [0.0, 0.0], upper = [10.0, 10 / unit]))
            r = fitmap(law, d, [0.8, 0.0]; maxiter = 100, hint...)
            @test r.converged && r.loss <= (1 + 1.0e-6) * lowest
        end
    end
    @test_throws DimensionMismatch fitmap(law, Experiment(y, v, 1.0), [0.8, 1.0]; typical = [1.0])
    for bad in ([1.0, 0.0], [1.0, -1.0], [1.0, Inf], [1.0, NaN], [true, true], "11", missing, 1.0)
        @test_throws ArgumentError fitmap(law, Experiment(y, v, 1.0), [0.8, 1.0]; typical = bad)
    end
end

@testset "Free-run refinement of a quadratic pressure model in bar and Pa" begin
    for seed in 41:43
        rng = Xoshiro(seed)
        n = 400
        u = [0.5 + 0.4sign(sin(k / 17)) + 0.1randn(rng) for k in 1:n]
        x = ones(n)
        for k in 2:n
            x[k] = 0.8x[k - 1] - 0.05x[k - 1]^2 + 0.4u[k - 1]
        end
        x .+= 0.05 .* randn(rng, n)
        spec = NARX([Y(1), Y(1)^2, U(1)])
        bar = Experiment(x, u, 1.0)
        ref = refine(fit(spec, bar), bar; maxiter = 100)
        @test ref.converged
        for q in (1.0e2, 1.0e5)
            d = Experiment(q .* x, u, 1.0)
            # Start from the same law. Plain least squares in Pa may drop a term.
            m = Model(spec, d, only(fit(spec, bar).equations).coefficients .* [1, 1 / q, q])
            r = refine(m, d; maxiter = 100)
            @test r.converged
            @test r.loss / q^2 ≈ ref.loss rtol = 1.0e-6
        end
    end
end
end
