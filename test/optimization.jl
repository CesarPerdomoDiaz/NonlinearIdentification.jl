using Test, NonlinearIdentification

@testset "Parametric lag map" begin
    θ = [0.39, 1.4, 1.13]
    saturate(p, y, u) = p[1] * y + p[2] * tanh(p[3] * u)
    spec = ParametricMap(:saturate, saturate, [Y(1), U(2)])
    data = map(1:2) do id
        n = 145 + 30 * id
        u = [1.8 * sin(i / 9 + id) + 0.6 * cos(i / 4) + 0.1 * sin(2.1 * i) for i in 1:n]
        y = zeros(n)
        y[1:2] .= id
        for i in 3:n
            y[i] = saturate(θ, y[i - 1], u[i - 2])
        end
        Experiment(y, u, 0.05; id = "trial$id")
    end
    d = first(data)
    p = [0.22, 1.0, 0.8]
    @test maximum(abs, map_residuals(spec, data, θ)) < 1.0e-14
    @test map_loss(spec, data, θ; objective = :simulation) < 1.0e-26
    @test map_loss(spec, data, p; weighting = :records) ≈
        sum(z -> map_loss(spec, z, p), data) / 2
    @test map_loss(spec, data, p) ≈
        sum(z -> (length(z) - 2) * map_loss(spec, z, p), data) / sum(z -> length(z) - 2, data)
    @test length(map_residuals(spec, d, p; objective = :horizon, horizon = 5)) == length(d) - 6
    @test length(map_residuals(spec, d, p; objective = :simulation, start = 10)) == length(d) - 9
    @test_throws ArgumentError map_loss(spec, d, p; objective = :horizon, horizon = 5, start = 3)
    @test_throws ArgumentError map_loss(spec, d, p; objective = :simulation, horizon = 2)
    @test_throws ArgumentError map_loss(spec, d, p; weighting = :bad)
    @test_throws ArgumentError ParametricMap(:noise, identity, [E(1)])

    # Independent sensitivity recursion for the smooth map. Compare both the
    # optimizer's numerical Jacobian and a difference of scalar loss values.
    for mode in (:prediction, :simulation)
        prev, s, g = d.y[1, 2], zeros(3), zeros(3)
        for i in 3:length(d)
            x = d.u[1, i - 2]
            v = tanh(p[3] * x)
            s = [prev, v, p[2] * x * (1 - v^2)] + p[1] * s
            yhat = saturate(p, prev, x)
            g .+= 2 * (yhat - d.y[1, i]) .* s ./ (length(d) - 2)
            if mode === :simulation
                prev = yhat
            else
                prev = d.y[1, i]
                fill!(s, 0)
            end
        end
        residual = q -> map_residuals(spec, d, q; objective = mode)
        r = residual(p)
        J = NonlinearIdentification._residual_jacobian(residual, p, r, zeros(3), fill(2.0, 3))
        @test 2 * J' * r ≈ g atol = 1.0e-7
        for j in eachindex(p)
            dp = zeros(3)
            dp[j] = 1.0e-5
            diff = (
                map_loss(spec, d, p + dp; objective = mode) -
                    map_loss(spec, d, p - dp; objective = mode)
            ) / (2 * dp[j])
            @test diff ≈ g[j] atol = 1.0e-7
        end
    end

    controls = (lower = [0.0, 0.5, 0.4], upper = [0.8, 2.0, 2.0], starts = 3, seed = 571820)
    sol = fitmap(spec, data, p; controls...)
    @test sol.converged
    @test sol.parameters ≈ θ atol = 1.0e-6
    @test length(sol.searches) == 3
    @test sol.searches[1].initial == p
    @test sol.loss == minimum(x -> x.loss, sol.searches)
    @test all(x -> issorted([t.loss for t in x.trace]; rev = true), sol.searches)
    @test model_loss(sol.model, data) ≈ sol.loss
    @test model_loss(sol.model, data; objective = :simulation) < 1.0e-12
    again = fitmap(spec, data, p; controls..., maxiter = 0)
    @test [x.initial for x in again.searches] == [x.initial for x in sol.searches]
    @test !again.converged && again.reason === :maxiter
    @test_throws ArgumentError fitmap(spec, data, p; starts = 2)
    @test_throws ArgumentError fitmap(spec, data, p; lower = ones(3))
    @test_throws DimensionMismatch fitmap(spec, data, p; upper = [2.0])
    @test_throws ArgumentError fitmap(spec, data, p; max_bytes = 32)
    @test_throws ArgumentError fitmap(spec, data, p; maxiter = -1)

    # One parameter can be fixed. Projected stationarity should also recognize
    # an optimum strictly constrained by the upper box face.
    linear = ParametricMap(:linear, (p, x) -> p[1] * x + p[2], [U(1)])
    gain = Experiment([0.0, 4, 8, 12], [1.0, 2, 3, 4], 0.1)
    capped = fitmap(linear, gain, [0.0, 0.0]; lower = [0.0, 0.0], upper = [2.0, 0.0])
    @test capped.converged
    @test capped.parameters == [2.0, 0.0]
    @test capped.loss > 0
    bad = fitmap(linear, gain, [2.0, 0.0]; objective = :simulation, limit = 1.0)
    @test !bad.converged && bad.reason === :invalid_start && isinf(bad.loss)
    @test isinf(model_loss(bad.model, gain; objective = :simulation, limit = 1.0))
    narrow = ParametricMap(:narrow, (p, x) -> sqrt(-p[1]^2) * x, [U(1)])
    invalid = fitmap(narrow, gain, [0.0])
    @test !invalid.converged && invalid.reason === :invalid_jacobian
    positive = ParametricMap(:positive, (p, x) -> sqrt(p[1]) * x, [U(1)])
    zero_target = Experiment(zeros(4), [1.0, 2.0, 3.0, 4.0], 0.1)
    rejected = fitmap(positive, zero_target, [1.0]; maxiter = 1)
    @test !rejected.trace[end].accepted && isinf(rejected.trace[end].trial_loss)
    @test rejected.parameters == [1.0] && rejected.loss == rejected.trace[1].loss

    mktempdir() do dir
        path = joinpath(dir, "bound-map.toml")
        save_model(path, sol.model)
        @test_throws ArgumentError load_model(path)
        loaded = load_model(path; registry = Dict(:saturate => saturate))
        @test model_loss(loaded, data; objective = :simulation) ≈
            model_loss(sol.model, data; objective = :simulation)
    end
end

@testset "Refinement preserves support and record boundaries" begin
    u = [sin(i / 6) + 0.6 * cos(1.7 * i) for i in 1:180]
    y = zeros(length(u))
    for i in 2:length(y)
        y[i] = 0.84 * y[i - 1] + 0.31 * u[i - 1]
    end
    observed = y .+ 0.18 .* (-1.0) .^ (1:length(y))
    d = Experiment(observed, u, 0.1)
    spec = NARX([Y(1), U(1)])
    m = fit(spec, d, LeastSquares())
    old = copy(m.equations[1].coefficients)
    prediction = refine(m, d; objective = :prediction)
    simulation = refine(m, d; objective = :simulation, maxiter = 50)
    @test simulation.converged
    @test simulation.loss < 0.9 * model_loss(m, d; objective = :simulation)
    @test prediction.loss <= model_loss(simulation.model, d; objective = :prediction)
    @test m.equations[1].coefficients == old
    @test simulation.model.equations[1].terms == m.equations[1].terms
    rolling = refine(m, d; objective = :horizon, horizon = 5)
    @test rolling.loss <= model_loss(m, d; objective = :horizon, horizon = 5)
    @test simulation.trace[1].loss == model_loss(m, d; objective = :simulation)
    @test simulation.trace[end].loss == simulation.loss
    @test_throws ArgumentError refine(m, d; objective = :unknown)
    @test_throws ArgumentError refine(m, [d, d])
    stochastic = Model(NARX([Y(1), U(1), E(1)]), d, [0.5, 0.2, 0.1])
    @test_throws ArgumentError refine(stochastic, d)

    # Coupled equations with unequal parameter counts. All channels advance
    # synchronously during the fit and the coefficient groups stay separate.
    z = zeros(2, length(u))
    for i in 2:length(u)
        z[1, i] = 0.52 * z[1, i - 1] + 0.12 * z[2, i - 1] + 0.18 * u[i - 1]
        z[2, i] = -0.2 * z[1, i - 1] + 0.1 * u[i - 1]^2
    end
    joint = Experiment(z, u, 0.1)
    coupled = NARX([[Y(1), Y(1, 2), U(1)], [Y(1), U(1)^2]])
    initial = Model(coupled, joint, [[0.4, 0.2, 0.1], [-0.1, 0.15]])
    refined = refine(initial, joint)
    @test refined.parameters ≈ [0.52, 0.12, 0.18, -0.2, 0.1] atol = 1.0e-5
    @test refined.loss < 1.0e-12
end

@testset "Noisy saturation against independent least squares" begin
    result = redirect_stdout(devnull) do
        include(joinpath(@__DIR__, "support", "saturation.jl"))
    end
    # SciPy 1.17.1, scipy.optimize.least_squares, trust-region reflective.
    reference = (
        (
            result.prediction, [0.37926556, 1.42344761, 1.12955532], 0.003382027530833498,
            0.0578991174176583, 0.042958706208022675,
        ),
        (
            result.simulation, [0.39073532, 1.39794579, 1.13085136], 0.001808700542125538,
            0.05821697852223132, 0.042440005903375454,
        ),
    )
    for (i, (solution, parameters, mse, prediction, simulation)) in enumerate(reference)
        @test solution.converged
        @test solution.parameters ≈ parameters atol = 2.0e-5
        @test solution.loss ≈ mse atol = 1.0e-9
        @test result.scores[i].one ≈ prediction atol = 2.0e-6
        @test result.scores[i].free ≈ simulation atol = 2.0e-6
    end
end

@testset "Small optimizer perturbations survive large Float32 measurements" begin
    for T in (Float32, Float64)
        u = T.(300:330)
        d = Experiment(u .+ one(T), u, 1.0)
        s = ParametricMap(:offset, (p, x) -> x + p[1], [U(0)]; contemporaneous = [1])
        fixed = Model(NARX([U(0), constant()]; contemporaneous = [1]), d, [1, 0])
        @test eltype(only(fixed.equations).coefficients) == T
        for objective in (:prediction, :simulation)
            a = fitmap(s, d, [0.0]; objective)
            b = refine(fixed, d; objective, lower = [1.0, -2.0], upper = [1.0, 2.0])
            for res in (a, b)
                @test res.converged
                @test last(res.parameters) ≈ 1.0 atol = 1.0e-6
                @test res.loss < 1.0e-12
                @test model_loss(res.model, d; objective) ≈ res.loss atol = 1.0e-14
            end
        end
    end
end
