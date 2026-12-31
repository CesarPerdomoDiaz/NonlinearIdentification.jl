module FalseConvergenceTests
using Test, LinearAlgebra, Random, NonlinearIdentification

# A fit that says `converged` away from the minimum gives no reason to look
# further. The references are 256-bit least squares or fits of one output.
function least_squares(X, y)
    A, b = big.(X), big.(y)
    c = (A' * A) \ (A' * b)
    return Float64.(c), Float64(sum(abs2, A * c - b) / length(b))
end

at_minimum(r, lowest) = r.converged && r.loss <= (1 + 1.0e-6) * lowest

@testset "Linear laws from zero, whatever the unit" begin
    # Zero is the usual start for a correction. The size of the parameter is
    # then unknown: 200 GPa, 1e9 ohm, 1e12 counts per ampere, 1e-15 farad.
    for size in exp10.(-15:3:18), seed in (510, 511)
        rng = Xoshiro(seed)
        x = (1 .+ rand(rng, 60)) ./ size
        y = 1.3size .* x .+ 1.0e-3 .* randn(rng, 60)
        lowest = last(least_squares(reshape(x, :, 1), y))
        spec = ParametricMap(:gain, (p, x) -> p[1] * x, [U(0)]; contemporaneous = [1])
        for box in ((;), (; lower = [0.0], upper = [1.0e3size]))
            r = fitmap(spec, Experiment(y, x, 1.0), [0.0]; box...)
            @test at_minimum(r, lowest) && isempty(r.warnings)
        end
    end
    # A pressure drop a*Q + b*Q^2 in Pa and m^3/s, a flexure k*x + c*x^3 in N
    # and m, a capacitance C*V + D*V^2 in C and V.
    laws = (
        (law = (p, x) -> p[1] * x + p[2] * x^2, design = x -> [x x .^ 2], truth = [1.0e8, 2.0e12], span = 2.0e-4, power = 2),
        (law = (p, x) -> p[1] * x + p[2] * x^3, design = x -> [x x .^ 3], truth = [2.0e5, 1.0e13], span = 1.0e-4, power = 3),
        (law = (p, x) -> p[1] * x + p[2] * x^2, design = x -> [x x .^ 2], truth = [1.0e-12, -5.0e-14], span = 5.0, power = 2),
    )
    for (law, design, truth, span, power) in laws
        rng = Xoshiro(520)
        x = span .* rand(rng, 200)
        X = design(x)
        y = X * truth
        y .+= 1.0e-3maximum(abs, y) .* randn(rng, 200)
        best, lowest = least_squares(X, y)
        d = Experiment(y, x, 1.0)
        spec = ParametricMap(:law, law, [U(0)]; contemporaneous = [1])
        for start in ([truth[1], 0.0], [1.5truth[1], 0.0], [0.0, 0.0])
            r = fitmap(spec, d, start)
            @test at_minimum(r, lowest) && isempty(r.warnings)
            @test r.parameters ≈ best rtol = 1.0e-5
        end
        r = refine(Model(NARX([U(0), U(0)^power]; contemporaneous = [1]), d, [truth[1], 0.0]), d)
        @test at_minimum(r, lowest) && isempty(r.warnings)
    end
end

@testset "Curved laws from zero" begin
    # y = a*g(b*x) with b = 0 at the start and a true b from 1e-15 to 1e15.
    # The square root ends at b*x = -1, so one side of zero is soon invalid.
    rng = Xoshiro(530)
    v, noise = 0.1 .+ 0.8 .* rand(rng, 150), 1.0e-3 .* randn(rng, 150)
    for (g, b) in ((tanh, 1.5), (log1p, 2.0), (x -> expm1(x), 1.0), (x -> sqrt(1 + x) - 1, 2.0)), size in exp10.(-15:3:15)
        y = g.(b .* v) .+ noise
        spec = ParametricMap(:curve, (p, x) -> p[1] * g(p[2] * x), [U(0)]; contemporaneous = [1])
        known = fitmap(spec, Experiment(y, v, 1.0), [1.0, b]; maxiter = 200)
        @test known.converged
        r = fitmap(spec, Experiment(y, v ./ size, 1.0), [0.8, 0.0]; maxiter = 200)
        @test at_minimum(r, known.loss) && isempty(r.warnings)
    end
end

@testset "Zero is reported as unidentified only if nothing responds" begin
    x = collect(range(0.1, 1.0; length = 80))
    y = 2 .* x .+ 0.01 .* sin.(1:80)
    d = Experiment(y, x, 1.0)
    # The input never enters the range where the second gain acts.
    dead = ParametricMap(:dead, (p, x) -> p[1] * x + p[2] * max(x - 2, 0.0), [U(0)]; contemporaneous = [1])
    r = fitmap(dead, d, [0.0, 0.0])
    @test r.converged && r.warnings == [:unidentified] && r.identifiability.unidentified == [2]
    # A law may refuse the values that only the search for a step came up with.
    strict = ParametricMap(
        :strict, (p, x) -> abs(p[1]) > 10 ? error("outside the law") : p[1] * x,
        [U(0)]; contemporaneous = [1]
    )
    r = fitmap(strict, Experiment(1.0e-9 .* x, 1.0e-9 .* x, 1.0), [0.0])
    @test r.converged
    @test only(r.parameters) ≈ 1 rtol = 1.0e-6
end

@testset "Two outputs in unlike units" begin
    # Two uncoupled first-order outputs in free run. The second one shrinks
    # until the sum of squares cannot see it. Its fit must not change.
    n = 800
    spec, solo = NARX([[Y(1, 1), U(1)], [Y(1, 2), U(1)]]), NARX([Y(1), U(1)])
    rng = Xoshiro(540)
    u = [sign(sin(k / 19)) + 0.3randn(rng) for k in 1:n]
    a, b = zeros(n), zeros(n)
    for k in 2:n
        a[k] = 0.9a[k - 1] + 0.1u[k - 1]
        b[k] = 0.8b[k - 1] + 0.2u[k - 1]
    end
    a .+= 0.01 .* randn(rng, n)
    b .+= 0.3 .* randn(rng, n)
    alone(y) = refine(fit(solo, Experiment(y, u, 0.1)), Experiment(y, u, 0.1); maxiter = 100)
    first_alone, second_alone = alone(a), alone(b)
    @test first_alone.converged && second_alone.converged
    for ratio in (1.0, 1.0e3, 1.0e6, 1.0e9, 1.0e12), swapped in (false, true)
        small = b ./ ratio
        d = Experiment(swapped ? [small';a'] : [a';small'], u, 0.1)
        order = swapped ? [3, 4, 1, 2] : [1, 2, 3, 4]
        fresh = fit(spec, d)
        # The large output may already sit at its own minimum.
        done = [first_alone.parameters, (swapped ? first(fresh.equations) : last(fresh.equations)).coefficients]
        for m in (fresh, Model(spec, d, swapped ? reverse(done) : done))
            r = refine(m, d; maxiter = 100)
            @test r.converged
            @test r.parameters[order] ≈ [first_alone.parameters;second_alone.parameters ./ [1, ratio]] rtol = 1.0e-4
            @test r.parameters[order[4]] * ratio ≈ second_alone.parameters[2] rtol = 1.0e-4
            @test r.parameters[order[3]] ≈ second_alone.parameters[1] rtol = 1.0e-4
        end
    end
end

@testset "A small step of a parameter with a large offset" begin
    # An onset in Unix seconds: a move of 18 s is 1e-8 of the time itself.
    rng = Xoshiro(550)
    t = 1.7666e9 .+ collect(0.0:0.05:20)
    spec = ParametricMap(:onset, (p, t) -> 2(t - p[1]), [U(0)]; contemporaneous = [1])
    for noise in (1.0e-2, 1.0e-3), late in (0.0, -3.0, -12.0, 40.0)
        y = 2 .* (t .- (1.7666e9 + 4)) .+ noise .* randn(rng, length(t))
        best, _ = least_squares(fill(-2.0, length(t), 1), y .- 2 .* t)
        r = fitmap(spec, Experiment(y, t, 0.05), [1.7666e9 + 4 + late])
        @test r.converged
        # The time stamps themselves are rounded to 2.4e-7 s.
        @test abs(only(r.parameters) - only(best)) <= 1.0e-3noise + 5.0e-7
    end
    # A clock in Unix seconds against elapsed time. The offset hides the rate.
    tau = collect(0.0:600.0)
    clock = ParametricMap(:clock, (p, t) -> p[1] + p[2] * t, [U(0)]; contemporaneous = [1])
    for start in ([0.0, 1.0], [1.7e9, 1.0], [1.7666e9, 1.0])
        y = 1.7666e9 .+ 3.2 .+ (1 + 4.0e-5) .* tau .+ 1.0e-2 .* randn(rng, length(tau))
        _, lowest = least_squares([ones(length(tau)) tau], y)
        r = fitmap(clock, Experiment(y, tau, 1.0), start)
        @test r.converged && r.loss <= (1 + 1.0e-4) * lowest
    end
end

@testset "A small gain where a large one was promised" begin
    # Zero of a differential pressure transmitter with the valve closed. The
    # root is steep at its zero, so full steps jump from side to side.
    signed_root(x) = sign(x) * sqrt(abs(x))
    spec = ParametricMap(:zero, (p, x) -> 0.05signed_root(x - p[1]), [U(0)]; contemporaneous = [1])
    rng = Xoshiro(560)
    for zero_at in (0.3, 35.0), start in (0.0, 1.0), noise in (0.0, 1.0e-6)
        d = Experiment(noise .* randn(rng, 200), fill(zero_at, 200), 1.0)
        r = fitmap(spec, d, [start]; maxiter = 100)
        @test !r.converged || abs(only(r.parameters) - zero_at) <= 1.0e-3
    end
end

@testset "A parameter without effect does not end the search" begin
    # Capacitance in farads. The fourth term acts only above 10 V, which the
    # record never reaches, or its rate starts at zero. The column of zeros
    # gives a singular value of about 1e-17 and says nothing about progress.
    rng = Xoshiro(570)
    for s in 1:10
        v = 1 .+ 8 .* rand(rng, 60)
        A = [v v .^ 2 v .^ 3]
        y = A * [1.0e-12, -5.0e-14, 2.0e-15] .+ 1.0e-14 .* randn(rng, 60)
        _, lowest = least_squares(A .* [1.0e-12 1.0e-14 1.0e-15], y)
        spec = ParametricMap(:charge, (p, v) -> p[1] * v + p[2] * max(v - 10, 0) + p[3] * v^2 + p[4] * v^3, [U(0)]; contemporaneous = [1])
        r = fitmap(spec, Experiment(y, v, 1.0), [3.0e-12, 1.0e-12, -1.0e-13, 1.0e-15])
        @test r.converged && r.loss <= (1 + 1.0e-6) * lowest
        @test r.warnings == [:unidentified] && r.identifiability.unidentified == [2]

        # Charge against voltage and light, both in SI units.
        law(p, v, f) = p[1] * v + p[2] * (1 - exp(-p[3] * f)) + p[4] * v^2
        spec = ParametricMap(:light, law, [U(0, 1), U(0, 2)]; contemporaneous = 1:2)
        f, truth = 5.0e19 .* rand(rng, 60), [1.0e-12, 2.0e-12, 6.0e-20, -5.0e-14]
        d = Experiment(law.(Ref(truth), v, f) .+ 1.0e-14 .* randn(rng, 60), permutedims([v f]), 1.0)
        near = fitmap(spec, d, truth)
        r = fitmap(spec, d, [2.0e-12, 1.0e-12, 0.0, 0.0]; maxiter = 100)
        @test near.converged && r.converged && r.loss <= (1 + 1.0e-6) * near.loss
    end
end

@testset "A weak effect on a large steady reading" begin
    # A crystal of 5 MHz falls by 0.5 Hz. The unit of the pressure must not matter.
    rng = Xoshiro(571)
    law(p, x) = p[1] - p[2] * p[3] * x / (1 + p[3] * x)
    spec = ParametricMap(:uptake, law, [U(0)]; contemporaneous = [1])
    for s in 1:5
        bar = 3 .* rand(rng, 150)
        y = law.(Ref([5.0e6, 0.5, 1.0]), bar) .+ 0.0025 .* randn(rng, 150)
        fits = [fitmap(spec, Experiment(y, unit .* bar, 1.0), [y[1], 0.65, 1.3 / unit]; maxiter = 100) for unit in (1.0e-6, 1.0, 1.0e2, 1.0e5, 1.0e9)]
        @test all(r -> r.converged && isempty(r.warnings), fits)
        # The loss of a reading of 5 MHz is rounded to about 1e-7 of its value here.
        @test maximum(r.loss for r in fits) <= (1 + 1.0e-5) * minimum(r.loss for r in fits)
        @test maximum(r.parameters[2] for r in fits) ≈ minimum(r.parameters[2] for r in fits) rtol = 1.0e-3
        # Nor must it change the accuracy of the derivative.
        errors = map(Iterators.product((1.0e-6, 0.5, 1.0, 2.0, 1.0e3, 1.0e9, 1.0e12), (0.65, 3.0e-5))) do (unit, change)
            p = [y[1], change, 1.3 / unit]
            d = Experiment(y, unit .* bar, 1.0)
            residual(q) = NonlinearIdentification._objective_residuals(NonlinearIdentification._map_model(spec, [d], q), [d])
            J = NonlinearIdentification._residual_jacobian(
                residual, p, residual(p), fill(-Inf, 3), fill(Inf, 3), fill(Inf, 3);
                sizes = abs.(p), reach = ones(3), level = [norm(y) / sqrt(150)], directional = false
            )
            exact = -(p[2] * unit .* bar ./ (1 .+ 1.3 .* bar) .^ 2) ./ sqrt(150)
            norm(J[:, 3] - exact) / norm(exact)
        end
        @test maximum(errors[:, 1]) < 1.0e-5
        # An effect of 6e-12 of the reading leaves a poor derivative, but the same one in every unit.
        @test all(maximum(e) <= 1.01minimum(e) for e in eachcol(errors[[1, 5, 6, 7], :]))
    end
end

@testset "A free run that grows without bound has no solution" begin
    # Started with a pole outside the unit circle, the last samples decide everything. The
    # search rests where rounding hides any further gain, far above the signal.
    law(p, y, u) = p[1] * y + p[2] * u
    spec = ParametricMap(:growing, law, [Y(1), U(1)])
    diverged = 0
    for seed in 1:4, pole in (1.5, 2.0, 3.0), gain in (0.0, 0.3)
        rng = Xoshiro(seed)
        u, y = randn(rng, 150), ones(150)
        for k in 2:150
            y[k] = 0.8y[k - 1] + 0.5u[k - 1]
        end
        d = Experiment(y, u, 1.0)
        r = fitmap(spec, d, [pole, gain]; objective = :simulation, maxiter = 100)
        diverged += r.reason === :diverged
        @test r.converged == (r.reason in (:gradient, :step, :loss))
        @test !r.converged || r.loss * length(y) <= sum(abs2, y)
        # The remedy: the one-step equation first.
        q = fitmap(spec, d, fitmap(spec, d, [pole, gain]).parameters; objective = :simulation)
        @test q.converged && isempty(q.warnings) && q.parameters ≈ [0.8, 0.5]
    end
    @test diverged >= 12
    # Two outputs that share nothing. The large one, in Pa, must not hide that the small one runs away.
    pair = NARX([[Y(1, 1), U(1)], [Y(1, 2), U(1)]])
    # If it is the large one, every search ends as :stalled instead.
    for (scales, least) in (([1.0, 1.0], 3), ([1.0e5, 1.0], 3), ([1.0e5, 1.0e-3], 3), ([1.0e-3, 1.0e5], 0))
        runaway = 0
        for seed in 1:3, pole in (1.5, 2.0, 3.0), gain in (0.0, 0.3)
            rng = Xoshiro(seed)
            u, y = randn(rng, 1, 150), ones(2, 150)
            for k in 2:150
                y[:, k] = [0.7, 0.8] .* y[:, k - 1] .+ [0.6, 0.5] .* u[1, k - 1] .+ 0.01 .* randn(rng, 2)
            end
            d = Experiment(y .* scales, u, 1.0)
            start = NonlinearIdentification.with_parameters(fit(pair, d), [[0.7, 0.6scales[1]], [pole, gain * scales[2]]], Float64)
            r = refine(start, d; maxiter = 100)
            z = simulate(r.model, d.u; history = prefix(d, 1)).values
            far = maximum(norm(z[k, 2:end] - d.y[k, 2:end]) / norm(d.y[k, 2:end]) for k in 1:2) > 2.0e3
            runaway += r.reason === :diverged
            @test scales != [1.0e-3, 1.0e5] || (r.reason === :stalled && !r.converged)
            @test !(r.converged && far) && !(r.reason === :diverged && r.converged)
        end
        @test runaway >= least
    end
    # The limit is 1000 times the size of the signal, and other reasons stay.
    offset(p) = [1.0e4, p[1] - 1]
    for (level, reason) in (([1.0], :diverged), ([9.0], :diverged), ([11.0], :loss))
        r = NonlinearIdentification._local_lsq(offset, [0.0], [-Inf], [Inf], 10, 1.0e-10, 1.0e-8, 10000; level)
        @test r.reason === reason && r.converged == (reason === :loss)
        r = NonlinearIdentification._local_lsq(offset, [0.0], [-Inf], [Inf], 0, 1.0e-10, 1.0e-8, 10000; level)
        @test r.reason === :maxiter && !r.converged
    end
end

@testset "A law that bends on a finer scale than its parameter" begin
    # A line at 780 nm, 0.26 nm wide, takes 1e-7 of a steady signal.
    law(p, x) = p[1] - p[2] / (1 + ((x - p[3]) / p[4])^2)
    spec = ParametricMap(:line, law, [U(0)]; contemporaneous = [1])
    for s in 1:4
        rng = Xoshiro(580 + s)
        width = 0.78 / 3000
        x = 0.78 .+ width .* (12 .* rand(rng, 300) .- 6)
        y = law.(Ref([5.0e6, 0.5, 0.78, width]), x) .+ 0.01 .* randn(rng, 300)
        start = [maximum(y), 0.6, 0.78 + 0.2width, 1.2width]
        fits = [fitmap(spec, Experiment(y, unit .* x, 1.0), start .* [1, 1, unit, unit]; maxiter = 100) for unit in (1.0e-6, 1.0, 1.0e3)]
        @test all(r -> r.converged && isempty(r.warnings), fits)
        # The loss is rounded to about 1e-7 of its value here.
        @test maximum(r.loss for r in fits) <= (1 + 1.0e-5) * minimum(r.loss for r in fits)
        centres = [r.parameters[3] / unit for (r, unit) in zip(fits, (1.0e-6, 1.0, 1.0e3))]
        @test maximum(centres) - minimum(centres) < 1.0e-3width
    end
end

@testset "An output that a larger one hides says so" begin
    # Two states drive each other. The sum of squares decides, so the second
    # one in large units leaves the first almost free. `order` names the outputs.
    function coupled(rng, ratio, order = [1, 2])
        u, y = [isodd(k ÷ 17) ? 1.4 : -0.6 for k in 1:160] .+ 0.4 .* randn(rng, 160), zeros(2, 160)
        for k in 2:160
            y[1, k] = 0.9y[1, k - 1] + 0.1u[k - 1] - 0.1y[2, k - 1]
            y[2, k] = 0.8y[2, k - 1] + 0.15y[1, k - 1]
        end
        y .+= [0.02, 0.02] .* randn(rng, 2, 160)
        d = Experiment((y .* [1, ratio])[order, :], u, 1.0)
        a, b = invperm(order)
        terms = [[Y(1, a), U(1), Y(1, b)], [Y(1, b), Y(1, a)]]
        fit(NARX(terms[order]), d), d
    end
    # The warning starts between these ratios and names the small output, whichever
    # comes first and whether the fit converges or not.
    for s in 1:6, (order, small) in (([1, 2], 1), ([2, 1], 2)), ratio in (1.0e3, 1.0e5)
        m, d = coupled(Xoshiro(590 + s), ratio, order)
        r = refine(m, d; maxiter = 100)
        @test r.identifiability.unresolved_outputs == (ratio > 1.0e4 ? [small] : Int[])
        @test (:unresolved_output in r.warnings) == (ratio > 1.0e4)
    end
    warned = 0
    for s in 1:6
        m, d = coupled(Xoshiro(590 + s), 1.0e7)
        r = refine(m, d; maxiter = 100)
        r.converged && (warned += :unresolved_output in r.warnings)
        r.converged && @test r.identifiability.unresolved_outputs == [1]
        # One-step prediction has no parameter in common.
        r = refine(m, d; objective = :prediction)
        @test r.converged && isempty(r.warnings) && isempty(r.identifiability.unresolved_outputs)
        # The remedy: units in which both have a similar size.
        m, d = coupled(Xoshiro(590 + s), 1.0)
        r = refine(m, d; maxiter = 100)
        @test r.converged && isempty(r.warnings) && isempty(r.identifiability.unresolved_outputs)
    end
    @test warned >= 3
    # The squares of these outputs leave the range of Float64.
    for unit in (1.0e-200, 1.0, 1.0e160)
        m, d = coupled(Xoshiro(591), 1.0e7)
        d = Experiment(unit .* d.y, unit .* d.u, 1.0)
        r = refine(fit(NARX([eq.terms for eq in m.equations]), d), d; maxiter = 100)
        @test r.identifiability.unresolved_outputs == [1]
    end
end

@testset "An output that is about to rise is not settled" begin
    # A fit with a large residual can approach its minimum from alternating sides. On
    # every second step the small output is below its value at the minimum.
    stopped = 0
    for s in (28, 32, 144, 1:12...)
        rng, n = Xoshiro(s), 160
        u, y = [isodd(k ÷ 17) ? 1.0 : -1.0 for k in 1:n] .+ 0.4 .* randn(rng, n), zeros(2, n)
        for k in 2:n
            y[1, k] = 0.9y[1, k - 1] + 0.1u[k - 1] - 0.1y[2, k - 1]
            y[2, k] = 0.8y[2, k - 1] + 0.2u[k - 1] + 1.0e-3y[1, k - 1]
        end
        d = Experiment([1, 300.0] .* (y .+ [1.0e-3, 0.1] .* randn(rng, 2, n)), u, 1.0)
        r = refine(fit(NARX([[Y(1, 1), U(1), Y(1, 2)], [Y(1, 2), U(1), Y(1, 1)]]), d), d; maxiter = 400)
        r.converged && isempty(r.warnings) || continue
        stopped += 1
        errors(m) = [sum(abs2, row) for row in eachrow((simulate(m, d.u; history = prefix(d, 1)).values .- d.y)[:, 2:end])]
        q = refine(r.model, d; maxiter = 1000, rtol = 1.0e-13)
        @test q.loss <= r.loss && maximum(errors(r.model) ./ errors(q.model)) < 1.001
    end
    @test stopped >= 3
end

@testset "Losses below the smallest number" begin
    # The square of 1e-170 is zero, and zero would accept every point.
    x = collect(range(0.1, 1.0; length = 50))
    spec = ParametricMap(:gain, (p, x) -> p[1] * x, [U(0)]; contemporaneous = [1])
    for gain in (1.0e-150, 1.0e-160, 1.0e-170, 1.0e-250), start in (3.0, 0.1, -2.0)
        r = fitmap(spec, Experiment(gain .* x, x, 1.0), [start * gain])
        @test r.converged
        @test only(r.parameters) ≈ gain rtol = 1.0e-6
    end
end

@testset "A small gradient along two nearly equal inputs is no minimum" begin
    # Two sensors on one quantity. The gradient is small everywhere along their
    # difference, although an undamped step still promises most of the loss. The
    # error of the derivatives leaves up to 0.05 % here, as the manual says.
    trusted = 0
    for i in 1:40
        rng, n = Xoshiro(590 + i), 100
        shared, own, gap = randn(rng, n) .+ rand(rng, (0.0, 3.0)), randn(rng, n), 10.0^-(5 + 5rand(rng))
        x = [shared shared .+ gap .* own]
        y = 0.7 .* shared .+ 10.0^(2rand(rng) - 1) .* own .+ 0.1 .* randn(rng, n)
        d = Experiment(y, permutedims(x), 1.0)
        r = refine(Model(NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2), d, [0.5, 0.2] .* (1 .+ rand(rng, 2))), d; maxiter = 200)
        r.converged && isempty(r.warnings) || continue
        trusted += 1
        @test r.loss <= (1 + 1.0e-3) * last(least_squares(x, y))
    end
    @test trusted >= 20
end

@testset "A refused step ends the search only next to the minimum" begin
    # A strongly damped step that fails, or one that raises the loss, proves little.
    peak(p, x) = p[1] / (1 + (p[2] * x - p[3])^2)
    spec = ParametricMap(:peak, peak, [U(0)]; contemporaneous = [1])
    for seed in (10, 15, 17, 21, 108, 118, 148, 498)
        rng = Xoshiro(seed)
        x = 3 .* rand(rng, 40) .- 1.5
        d = Experiment(2sin.(4 .* x) .+ randn(rng, 40), x, 1.0)
        box = (; lower = fill(-3.0, 3), upper = fill(3.0, 3))
        r = fitmap(spec, d, 1 .+ 2 .* rand(rng, 3); box..., maxiter = 300)
        q = fitmap(spec, d, r.parameters; box..., maxiter = 3000, rtol = 1.0e-14)
        # At the minimum rounding decides whether the last step counts as one, so that
        # the same search can end as stalled on another system.
        @test r.converged || r.reason === :stalled
        @test r.loss <= (1 + 2.0e-8) * q.loss
    end
end

@testset "What a step must not do, and what it must be" begin
    # A gain in a large output does not pay for a small one that leaves its signal.
    improves = NonlinearIdentification._improves
    r, level = [10.0, 0.1, 10.0, 0.1], [20.0, 1.0]
    @test improves([5.0, 0.1, 5.0, 0.1], r, level)
    @test improves([5.0, 0.3, 5.0, 0.3], r, level)
    @test !improves([5.0, 3.0, 5.0, 3.0], r, level)
    # Each output is judged by its own tolerance. The first one does not feel the parameter.
    tolerance = NonlinearIdentification._score_tolerance
    @test tolerance([0.0, 3.0, 0.0, 4.0], [1.0e3, 1.0e-6]) ≈ 5.0e-6
    # A parameter without effect stays where it is, to the last digit.
    law(p, v) = p[1] * v + p[2] * max(v - 10, 0) + p[3] * v^2 + p[4] * sqrt(v)
    spec = ParametricMap(:charge, law, [U(0)]; contemporaneous = [1])
    for seed in 1:12
        rng = Xoshiro(600 + seed)
        v = 1 .+ 8 .* rand(rng, 50)
        q = fitmap(spec, Experiment(2v .- 0.1v .^ 2 .+ 0.05 .* randn(rng, 50), v, 1.0), [1.0, 0.3, 0.1, rand(rng)])
        @test q.converged && q.parameters[2] == 0.3 && q.warnings == [:unidentified]
    end
    # The best gain of 1e309 is no Float64.
    spec = ParametricMap(:gain, (p, x) -> p[1] * x, [U(0)]; contemporaneous = [1])
    x = 1.0e-307 .* (1 .+ (1:20) ./ 20)
    q = fitmap(spec, Experiment(100 .* (1 .+ (1:20) ./ 20), x, 1.0), [1.0e305])
    @test !q.converged && q.reason === :invalid_step
end
end
