module LocalIdentifiabilityTests
using Test, LinearAlgebra, Random, NonlinearIdentification

unit_columns(J) = J ./ [norm(c) for c in eachcol(J)]'
current(name, f, terms = [U(0)]) = ParametricMap(name, f, terms; contemporaneous = [1])

# A first-order recursion y[k] = law(p,y[k-1],u[k-1]) with sensor-free noise.
function recursion(law, p; seed, n = 400, amplitude = 1.5, limit = Inf)
    rng = Xoshiro(seed)
    u = clamp.(amplitude .* randn(rng, n), -limit, limit)
    y = zeros(n)
    for k in 2:n
        y[k] = law(p, y[k - 1], u[k - 1]) + 0.05randn(rng)
    end
    return Experiment(y, u, 1.0)
end

@testset "A product of two gains" begin
    law(p, y, u) = p[1] * y + p[2] * p[3] * u
    spec = ParametricMap(:product, law, [Y(1), U(1)])
    d = recursion(law, (0.6, 1.0, 2.0); seed = 1201)
    for objective in (:prediction, :simulation), start in ([0.1, 1.0, 1.0], [0.1, 10.0, 0.1], [0.1, 0.01, 5.0])
        r = fitmap(spec, d, start; objective, maxiter = 200)
        a = r.identifiability
        @test r.converged
        @test r.parameters[2] * r.parameters[3] ≈ 2 rtol = 0.01
        @test r.warnings == [:unidentified]
        @test a.rank == 2 && a.unidentified == [2, 3]
        @test last(a.singular_values) <= a.cutoff < 1.0e-6
        # Only (p2*s, p3/s) leaves the product alone. In parameter units the
        # direction must therefore be proportional to (p2, -p3).
        @test abs.(a.weakest) ≈ [0, 1, 1] / sqrt(2) atol = 1.0e-6
        move = a.weakest ./ a.column_norms
        @test move[2] / r.parameters[2] ≈ -move[3] / r.parameters[3] rtol = 1.0e-6
        far = map_loss(spec, d, [r.parameters[1], 7r.parameters[2], r.parameters[3] / 7]; objective)
        @test far ≈ r.loss rtol = 1.0e-10
    end
    # Fixing one gain settles the other. A bound that merely stops one of
    # them does not: the data still cannot tell the two apart.
    fixed = fitmap(spec, d, [0.1, 1.0, 1.0]; lower = [-1.0, 1.0, -9.0], upper = [1.0, 1.0, 9.0])
    @test isempty(fixed.warnings) && fixed.identifiability.rank == 2
    @test isnan(fixed.identifiability.column_norms[2]) && fixed.identifiability.weakest[2] == 0
    stopped = fitmap(spec, d, [0.1, 1.0, 1.0]; lower = [-1.0, 0.0, 0.0], upper = [1.0, 1.0, 9.0])
    @test stopped.converged && stopped.parameters[2] == 1
    @test stopped.warnings == [:unidentified] && stopped.identifiability.unidentified == [2, 3]
end

@testset "A threshold that is never reached" begin
    # Forces in newtons and in meganewtons, so thresholds from 4 down to 4e-6.
    for unit in (1.0, 1.0e-3, 1.0e-6), objective in (:prediction, :simulation)
        law(p, y, u) = p[1] * y + p[2] * u / unit + max(0.0, u - p[3]) / unit
        spec = ParametricMap(:threshold, law, [Y(1), U(1)])
        d = recursion((p, y, u) -> 0.6y + 0.5u, nothing; seed = 1202, limit = 1.0)
        d = Experiment(d.y, unit .* d.u, 1.0)
        r = fitmap(spec, d, [0.5, 0.4, 4unit]; objective)
        a = r.identifiability
        @test r.converged && r.parameters[3] == 4unit
        @test r.warnings == [:unidentified] && a.unidentified == [3]
        @test a.rank == 2 && a.column_norms[3] == 0 && a.condition == Inf
        @test abs.(a.weakest) == [0, 0, 1]
        # Once the input crosses it, the same threshold is well determined.
        seen = recursion((p, y, u) -> law((0.6, 0.5, 0.8unit), y, unit * u), nothing; seed = 1203)
        seen = Experiment(seen.y, unit .* seen.u, 1.0)
        r = fitmap(spec, seen, [0.5, 0.4, 1.1unit]; objective)
        @test r.converged && isempty(r.warnings) && r.identifiability.rank == 3
        @test r.parameters[3] ≈ 0.8unit rtol = 0.05
    end
end

@testset "An identifiable saturation law against its analytic Jacobian" begin
    law(p, y, u) = p[1] * y + p[2] * tanh(p[3] * u)
    d = recursion(law, (0.6, 1.2, 0.9); seed = 1204)
    y, u, n = vec(d.y), vec(d.u), length(d)
    for unit in (1.0, 1.0e9), objective in (:prediction, :simulation), bounded in (false, true)
        spec = ParametricMap(:saturation, (p, y, u) -> law(p, y, u), [Y(1), U(1)])
        box = bounded ? (; lower = [-1.0, 0.0, 0.0], upper = [0.5, 5.0, 5 / unit]) : (;)
        r = fitmap(spec, Experiment(y, unit .* u, 1.0), [0.4, 1.0, 0.7 / unit]; objective, box...)
        p = r.parameters
        # Sensitivities by the chain rule, with p[3] in natural units.
        J, s, past = zeros(n - 1, 3), zeros(3), y[1]
        for k in 2:n
            z = tanh(p[3] * unit * u[k - 1])
            objective === :prediction && (s = zeros(3); past = y[k - 1])
            s = [past, z, p[2] * u[k - 1] * (1 - z^2)] + p[1] * s
            past = p[1] * past + p[2] * z
            J[k - 1, :] = s
        end
        a = r.identifiability
        @test r.converged && isempty(r.warnings) && a.rank == 3
        @test a.column_norms ≈ [norm(c) for c in eachcol(J)] .* [1, 1, unit] / sqrt(n - 1) rtol = 1.0e-5
        # The stated argument: no singular value is wrong by the cutoff.
        exact = svdvals(unit_columns(J))
        @test maximum(abs, a.singular_values - exact) <= a.cutoff < 1.0e-3
        @test a.condition ≈ first(exact) / last(exact) rtol = 1.0e-4
        @test isempty(a.unidentified)
    end
end

@testset "From a clear contrast to none" begin
    # Two gains on z and z + c*w, where w is orthogonal to z and as long. The
    # cosine is 1/s with s = sqrt(1+c^2), and the smaller singular value of
    # the unit columns is sqrt(1-1/s) = c/sqrt(s*(s+1)).
    rng = Xoshiro(1205)
    z, w = randn(rng, 300), randn(rng, 300)
    w .-= dot(w, z) / dot(z, z) .* z
    w .*= norm(z) / norm(w)
    y = z .+ 0.1 .* randn(rng, 300)
    for power in 1:15
        c = 10.0^-power
        x = [z z + c * w]
        spec = NARX([U(0, 1), U(0, 2)]; contemporaneous = [1, 2])
        d = Experiment(y, permutedims(x), 1.0)
        r = refine(Model(spec, d, [0.5, 0.5]), d; objective = :prediction)
        a = r.identifiability
        root = sqrt(1 + c^2)
        @test last(a.singular_values) ≈ c / sqrt(root * (root + 1)) atol = a.cutoff rtol = 0
        power <= 8 && @test a.rank == 2 && isempty(r.warnings)
        power >= 12 && @test a.rank == 1 && r.warnings == [:unidentified]
        # A borderline case must say so and expose the distance.
        ratio = last(a.singular_values) / a.cutoff
        @test r.warnings == (ratio <= 1 ? [:unidentified] : ratio <= 10 ? [:rank_ambiguous] : Symbol[])
    end
end

@testset "Too few samples, aliased regressors and flat starting points" begin
    law(p, y, u) = p[1] * y + p[2] * tanh(p[3] * u)
    spec = ParametricMap(:saturation, law, [Y(1), U(1)])
    short = Experiment([0.0, 0.8, 1.1], [1.0, 0.7, 0.2], 1.0)
    r = fitmap(spec, short, [0.4, 1.0, 0.7])
    @test r.warnings == [:unidentified] && r.identifiability.rank == 2
    @test length(r.identifiability.singular_values) == 3
    @test last(r.identifiability.singular_values) == 0

    # A binary drive cannot separate u from u^2.
    rng = Xoshiro(1206)
    u = Float64.(rand(rng, Bool, 200))
    y = zeros(200)
    for k in 2:200
        y[k] = 0.7y[k - 1] + 0.5u[k - 1] + 0.02randn(rng)
    end
    d = Experiment(y, u, 1.0)
    alias = NARX([Y(1), U(1), U(1)^2])
    for objective in (:prediction, :simulation)
        r = refine(Model(alias, d, [0.6, 0.2, 0.2]), d; objective)
        @test r.warnings == [:unidentified] && r.identifiability.unidentified == [2, 3]
        r = refine(Model(NARX([Y(1), U(1)]), d, [0.6, 0.2]), d; objective)
        @test isempty(r.warnings) && r.identifiability.rank == 2
    end

    # A start of one lands where tanh is flat. A gradient of zero on a plateau
    # is a stop, but it must not pass for an estimate.
    v = 2 .* rand(rng, 200) .- 1
    y = tanh.(1.5 .* v) .+ 0.01 .* randn(rng, 200)
    flat = current(:tanh, (p, x) -> p[1] * tanh(p[2] * x))
    r = fitmap(flat, Experiment(y, 1.0e12 .* v, 1.0), [0.8, 1.0])
    @test r.warnings == [:unidentified] && r.identifiability.unidentified == [2]
    # The record determines the gain. Zero is not on the plateau, so the fit
    # must find it instead of calling it unidentified.
    r = fitmap(flat, Experiment(y, 1.0e12 .* v, 1.0), [0.8, 0.0])
    @test r.converged && isempty(r.warnings)
    @test r.parameters ./ [1, 1.0e-12] ≈ [1, 1.5] rtol = 0.02
end

@testset "No free parameter, no valid start and no usable derivative" begin
    d = Experiment(ones(8), collect(1.0:8.0), 1.0)
    gain = current(:gain, (p, x) -> p[1] * x)
    r = fitmap(gain, d, [1.0]; lower = [1.0], upper = [1.0])
    @test r.identifiability.rank == 0 && isempty(r.warnings)
    # The input of a disconnected channel is zero throughout.
    r = fitmap(gain, Experiment(ones(8), zeros(8), 1.0), [1.0])
    @test r.identifiability.rank == 0 && r.identifiability.condition == Inf
    @test r.warnings == [:unidentified] && r.identifiability.unidentified == [1]
    r = fitmap(gain, d, [1.0]; limit = 2.0)
    @test r.reason === :invalid_start && r.identifiability.rank == -1
    @test isnan(r.identifiability.condition) && r.warnings == [:rank_ambiguous]
    # The map exists only at the starting value itself.
    point = current(:point, (p, x) -> p[1] == 1 ? x : throw(DomainError(p[1])))
    r = fitmap(point, d, [1.0])
    @test r.reason === :invalid_jacobian && r.identifiability.rank == -1
    @test r.warnings == [:rank_ambiguous]
end
end
