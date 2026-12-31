using NonlinearIdentification, Test, Random, LinearAlgebra, RecipesBase
using NonlinearIdentification: _KernelBasis

module VolterraSystems
    using Random, NonlinearIdentification
    # A slow process of second order, and its response to one push.
    function slow(x)
        y = zeros(length(x))
        for k in 3:length(x)
            y[k] = 1.6y[k - 1] - 0.63y[k - 2] + 0.1x[k - 1]
        end
        return y
    end
    push(n) = slow([0.0; 0.0; 1.0; zeros(n)])[4:(n + 3)]
    curve_after(u) = (x = slow(u); x .+ 0.3 .* x .^ 2)        # memory first: kernel 2 is 0.3 g g'
    curve_before(u) = slow(u .+ 0.5 .* u .^ 2)                # curve first: kernel 2 is diagonal
    function drifting(rng, n, a = 0.98)
        e = zeros(n)
        for k in 2:n
            e[k] = a * e[k - 1] + sqrt(1 - a^2) * randn(rng)
        end
        return e
    end
    spread(x) = sqrt(sum(abs2, x .- sum(x) / length(x)) / length(x))
    function noisy(system, seed; n = 1500, level = 0.1, input = randn, id = "run $seed")
        rng = Xoshiro(seed)
        u = input(rng, n)
        y = system(u)
        return Experiment(y .+ level * spread(y) .* randn(rng, n), u, 0.1; id)
    end
end
const VS = VolterraSystems
distance(a, b) = norm(a - b) / norm(b)
warned(m, name) = name in m.series[1].warnings

@testset "Kernels with a known answer" begin
    g = VS.push(60)
    spec = Volterra(ulags = 1:60, degree = 2)
    after, before = fit(spec, VS.noisy(VS.curve_after, 1)), fit(spec, VS.noisy(VS.curve_before, 2))
    for (m, truth) in ((after, 0.3g * g'), (before, Diagonal(0.5g)))
        @test distance(kernel(m, 1; around = 0), g) < 0.04
        @test distance(kernel(m, 2), truth) < 0.12
        @test kernel(m, 2) ≈ kernel(m, 2)' && isempty(m.series[1].warnings)
        # The noise is a tenth of the output, and the fit says so. It also knows how far it is off.
        @test 0.2 < distance(kernel(m, 1; around = 0), g) / m.series[1].uncertainty[1] < 3
        @test 0.2 < distance(kernel(m, 2), truth) / m.series[1].uncertainty[2] < 3
    end
    # On a new run without noise the error is far below the noise of the fit.
    for (m, system) in ((after, VS.curve_after), (before, VS.curve_before))
        test = VS.noisy(system, 3; level = 0, id = "test")
        @test only(metrics(simulate(m, test), test)).fit > 95
    end
    @test abs(after.series[1].correlation) < 0.3
end

@testset "A linear response agrees with a ridge fit written by hand" begin
    quick(u) = accumulate((y, x) -> 0.6y + x, [0; u[1:(end - 1)]])
    d = VS.noisy(quick, 4; n = 300, level = 0.3)
    m = fit(Volterra(ulags = 1:20, degree = 1), d, SmoothDecay(decay = 10, smoothness = 30))
    s = m.series[1]
    # The same estimate as the conditional mean of a normal distribution, with all lags and without any filter.
    @test s.correlation < 0.2
    P = [exp(-(i + j) / 10 - abs(i - j) / 30) for i in 0:19, j in 0:19]
    X, y = [d.u[1, k - l] for k in 22:300, l in 1:20], d.y[1, 22:300]
    X, y = X .- sum(X; dims = 1) ./ length(y), y .- sum(y) / length(y)
    noise = s.noise^2
    # Only the size of the prior is found by the fit. Take the one for which the evidence is largest.
    evidence(c) = (S = Symmetric(c .* X * P * X' + noise * I); -logdet(S) - dot(y, S \ y))
    c = argmax(evidence, exp.(range(-12, 5; length = 2000)))
    h = c .* P * X' * (Symmetric(c .* X * P * X' + noise * I) \ y)
    @test distance(kernel(m, 1), h) < 0.01
end

@testset "Errors that resemble each other, by generalized least squares" begin
    # The covariance of such errors is known, so the estimate can be written down without taking differences of neighbours.
    n, rho = 250, 0.9
    rng = Xoshiro(5)
    u = randn(rng, n)
    y = VS.slow(u) .+ 0.1 .* VS.drifting(rng, n, rho)
    block = NonlinearIdentification._KernelBlock(reshape(u, 1, :), y, 17:n, 1.0)
    fitted = NonlinearIdentification._fit_kernels((8.0, 20.0), rho, 1:15, 1, [15], [block])
    h = fitted.basis.filters * fitted.found.w
    # Make the errors independent with the full covariance matrix and take off the offset.
    R = [rho^abs(i - j) for i in 1:(n - 15), j in 1:(n - 15)] ./ (1 - rho^2)
    root = inv(cholesky(Symmetric(R)).L)
    offset = normalize(root * ones(n - 15))
    clean(x) = (z = root * x; z .- offset * (offset' * z))
    X, t = clean([u[k - l] for k in 16:n, l in 1:15]), clean(y[16:n])
    P = [exp(-(i + j) / 8 - abs(i - j) / 20) for i in 0:14, j in 0:14]
    S(c) = Symmetric(c .* X * P * X' + fitted.found.noise * I)
    c = argmax(c -> -logdet(S(c)) - dot(t, S(c) \ t), exp.(range(-12, 5; length = 500)))
    @test distance(h, c .* P * X' * (S(c) \ t)) < 0.01
end

@testset "The kernels are the model" begin
    rng = Xoshiro(5)
    n = 500
    u = [randn(rng, 1, n) .+ 0.5; 2rand(rng, 1, n)]
    y = zeros(2, n)
    for k in 7:n
        a, b = (l -> u[1, k - l]), (l -> u[2, k - l])
        y[1, k] = 1 + 0.5a(1) + 0.3a(2) - 0.2b(1) + 0.4a(1) * b(2) + 0.1a(2)^2 + 0.05a(1)^2 * b(1)
        y[2, k] = -b(1) + 0.2b(1) * b(2)
    end
    d = Experiment(y .+ 0.01 .* randn(rng, 2, n), u, 0.5; ynames = ["p", "q"], unames = ["a", "b"], yunits = ["bar", ""])
    m = fit(Volterra(ulags = 1:5, degree = 3), d)
    p = predict(m, d)
    # Sum the kernels by hand, around any level. This is the formula in the docstring of `kernel`.
    for level in (m.ucenter, [0.0, 0.0], [1.0, 0.3]), output in 1:2, k in (10, 200)
        x = [u[i, k - l] - level[i] for l in 1:5, i in 1:2]
        total = kernel(m, 0; around = level, output)
        for i in 1:2
            total += dot(kernel(m, 1; around = level, output, inputs = (i,)), x[:, i])
            for j in 1:2
                total += dot(x[:, i], kernel(m, 2; around = level, output, inputs = (i, j)), x[:, j])
                for l in 1:2
                    h = kernel(m, 3; around = level, output, inputs = (i, j, l))
                    total += sum(h[a, b, c] * x[a, i] * x[b, j] * x[c, l] for a in 1:5, b in 1:5, c in 1:5)
                end
            end
        end
        @test total ≈ p.values[output, k]
    end
    @test kernel(m, 1; around = 0) ≈ [0.5, 0.3, 0, 0, 0] atol = 0.02
    @test kernel(m, 0; around = 0) ≈ 1 atol = 0.02
    @test kernel(m, 2; around = 0, inputs = (1, 2))[1, 2] ≈ 0.2 atol = 0.02      # half of 0.4, since (2, 1) has the other half
    @test kernel(m, 2; inputs = (1, 2)) ≈ kernel(m, 2; inputs = (2, 1))'
    @test kernel(m, 2; lags = 2:3) ≈ kernel(m, 2)[2:3, 2:3]
    # Inner products of the weights and of the arrays are the same number.
    b = m.series[1].basis
    w = randn(rng, length(m.series[1].weights))
    arrays = NonlinearIdentification._kernel_arrays(b, w)
    for (degree, g) in enumerate(last(NonlinearIdentification._groups(b)))
        all_inputs = Iterators.product(ntuple(_ -> 1:2, degree)...)
        @test dot(w[g], NonlinearIdentification._kernel_gram(b, degree), w[g]) ≈
            sum(t -> sum(abs2, NonlinearIdentification._kernel_values(b, arrays..., t, 1:5)), all_inputs)
    end
    # With many inputs the products that form before the memory get fewer functions. The formula still holds.
    b = NonlinearIdentification._kernel_basis(20, 4, 20.0, 0.5, [20, 4, 2]; limit = 300)
    @test b.early[2] < b.early[1]
    v, w = randn(rng, 4, 30), randn(rng, sum(NonlinearIdentification._group_sizes(b)))
    total = only(reduce(hcat, NonlinearIdentification._kernel_columns(b, v, 25:25, 1:20)) * w)
    arrays = NonlinearIdentification._kernel_arrays(b, w)
    by_hand = sum(Iterators.flatten(Iterators.product(ntuple(_ -> 1:4, degree)...) for degree in 1:3)) do inputs
        h = NonlinearIdentification._kernel_values(b, arrays..., inputs, 1:20)
        sum(h[l] * prod(v[i, 25 - a] for (i, a) in zip(inputs, Tuple(l))) for l in CartesianIndices(h))
    end
    @test total ≈ by_hand
    # Three inputs have the same resolution as one, as long as the number of weights allows it.
    rng = Xoshiro(6)
    three = randn(rng, 3, 1500)
    late(x) = VS.slow([zeros(7); x[1:(end - 7)]])
    z = sum(late(x .+ 0.5 .* x .^ 2) for x in eachrow(three))
    m3 = fit(Volterra(ulags = 1:60), Experiment(z .+ 0.1VS.spread(z) .* randn(rng, 1500), three, 1.0))
    truth = Diagonal([zeros(7); 0.5 .* VS.push(53)])
    @test all(i -> distance(kernel(m3, 2; inputs = (i, i)), truth) < 0.15, 1:3)
    # An output in other units has the same kernels in these units.
    other = Experiment(1000 .* d.y, d.u ./ 100, 0.5)
    @test kernel(fit(Volterra(ulags = 1:5, degree = 3), other), 2) ≈ 1.0e7 .* kernel(m, 2) rtol = 1.0e-4
end

@testset "Several runs" begin
    spec, g = Volterra(ulags = 1:60, degree = 2), VS.push(60)
    runs = [VS.noisy(VS.curve_after, s; n = 400) for s in 11:14]
    m = fit(spec, runs)
    @test distance(kernel(m, 1), g) < 0.06
    # The end of one run never acts on the next, so the order of the runs does not matter.
    @test kernel(fit(spec, reverse(runs)), 2) ≈ kernel(m, 2) rtol = 1.0e-6
    # Runs of equal length weigh the same either way.
    @test kernel(fit(spec, runs; weighting = :records), 2) ≈ kernel(m, 2) rtol = 1.0e-6
    short = Experiment(runs[1], 1:61)
    @test_throws "needs" fit(spec, [short, runs[2]])
end

@testset "Prediction, simulation and forecast" begin
    d, new = VS.noisy(VS.curve_after, 21), VS.noisy(VS.curve_after, 22; n = 300, id = "new")
    m = fit(Volterra(ulags = 2:50, degree = 2), d)
    one, five, alone = predict(m, new), predict(m, new; horizon = 5), simulate(m, new)
    @test one.initialization == 50 && five.initialization == 54 && alone.initialization == 50
    @test one.values[:, 51:300] ≈ alone.values[:, 51:300] && five.values[:, 55:300] ≈ alone.values[:, 55:300]
    @test one.input_leads == [0] && five.input_leads == [3] && alone.input_leads == [248]
    @test isequal(simulate(m, new.u).values, alone.values)
    @test simulate(m, new.u; history = prefix(new, 60)).values[:, 61:300] ≈ alone.values[:, 61:300]
    plan = InputPlan(new.u, new.Ts; id = "new", issued_at = -Inf)
    planned = predict(m, new; horizon = 5, plan)
    @test planned.mode === :forecast && isequal(planned.valid, five.valid) && planned.values[:, 55:300] ≈ five.values[:, 55:300]
    ahead = forecast(m, Experiment(new, 1:200; id = "new"), plan; horizon = 10)
    @test ahead.values[:, 201:210] ≈ alone.values[:, 201:210]
    @test forecast(m, new; horizon = 2).values[1, 301:302] |> x -> all(isfinite, x)
    @test_throws "supply an input plan" forecast(m, new; horizon = 3)
    @test only(input_requirements(m; horizon = 5)).max_lead == 3
    @test innovations(m, new)[:, 51:300] == new.y[:, 51:300] - one.values[:, 51:300]
    # Both prints of errors come from the same numbers as for an equation.
    @test simulate(m, new; noise = ones(1, 250)).values[:, 51:300] ≈ alone.values[:, 51:300] .+ 1
    far = simulate(m, 10 .* new.u; limit = 5.0)
    @test far.status === :diverged && :limit_exceeded in far.warnings && :outside_range in far.warnings
    @test isempty(one.warnings)
    @test only(diagnostics(one, new)).band[1] > 0
end

@testset "tune and scorecard" begin
    runs = [VS.noisy(VS.curve_after, s; n = 500) for s in 31:33]
    test = VS.noisy(VS.curve_after, 34; id = "test")
    line = (NARX(ylags = Int[], ulags = 1:10), LeastSquares())
    search = tune((; one = Volterra(ulags = 1:40, degree = 1), two = (Volterra(ulags = 1:40), SmoothDecay()), line), runs; refit = true)
    @test search.names[search.best] == "two" && search.warmup == 40
    @test search.model isa VolterraModel && search.chosen isa Tuple{Volterra, SmoothDecay}
    @test kernel(search.model, 1) == kernel(fit(search.chosen[1], runs, search.chosen[2]), 1)
    @test occursin("SmoothDecay", sprint(show, MIME("text/plain"), search))
    table = scorecard((; series = search, line = fit(line[1], runs)), test; horizons = [1, 3])
    free = filter(r -> r.evaluation === :simulation, table)
    @test length(table) == 6 && allequal(r.n for r in table) && free[1].rmse < free[2].rmse / 2
    @test predict(search, test).values[1, 100] == predict(search.model, test).values[1, 100]
    # An equation and a series that are equally good: the equation is shorter, the series is not.
    @test isnothing(NonlinearIdentification._shorter(search))
end

@testset "Scaled records" begin
    d = VS.noisy(VS.curve_after, 41)
    s = fit_scaling(d)
    m = fit(Volterra(ulags = 1:40), apply_scaling(s, d))
    p = undo_scaling(s, predict(m, apply_scaling(s, d)))
    q = predict(fit(Volterra(ulags = 1:40), d), d)
    @test p.values[1, 41:end] ≈ q.values[1, 41:end] rtol = 1.0e-3
end

@testset "Files" begin
    d = VS.noisy(VS.curve_before, 51)
    m = fit(Volterra(ulags = 0:40, contemporaneous = 1), d)
    mktempdir() do folder
        path = joinpath(folder, "series.toml")
        save_model(path, m)
        back = load_model(path)
        @test kernel(back, 2) == kernel(m, 2) && back.series[1].uncertainty == m.series[1].uncertainty
        @test isequal(simulate(back, d).values, simulate(m, d).values)
        text = read(path, String)
        for (old, new) in ("degree = 2" => "degree = 3", "warmup = 40" => "warmup = 4", "counts = [" => "counts = [500, ", "schema_version = 1" => "schema_version = 9")
            write(path, replace(text, old => new; count = 1))
            @test_throws "invalid model" load_model(path)
        end
    end
end

@testset "It says when the recording cannot answer" begin
    spec = Volterra(ulags = 1:60, degree = 2)
    good = VS.noisy(VS.curve_after, 61)
    @test isempty(fit(spec, good).series[1].warnings)
    @test warned(fit(spec, VS.noisy(VS.curve_after, 62; input = (rng, n) -> rand(rng, [-1.0, 1.0], n))), :few_levels)
    @test warned(fit(spec, VS.noisy(VS.curve_after, 63; input = (rng, n) -> sin.(0.1 .* (1:n)))), :weak_excitation)
    @test warned(fit(spec, Experiment(randn(Xoshiro(64), 1500), good.u, 0.1)), :weak_excitation)
    @test warned(fit(Volterra(ulags = 1:10), good), :short_memory)
    @test warned(fit(Volterra(ulags = 1:30), good), :short_memory)
    # A tank without a drain never forgets. One of the two warnings comes, and both ask for a longer memory.
    for level in (0, 0.01, 0.1, 0.3)
        tank = VS.noisy(u -> 0.1 .* accumulate(+, [0; u[1:(end - 1)]]), 66; level)
        m = fit(Volterra(ulags = 1:60, degree = 1), tank)
        @test warned(m, :short_memory) || warned(m, :dependent_errors)
    end
    # Without noise nothing is left over that could mean something.
    @test isempty(fit(spec, VS.noisy(VS.curve_after, 67; level = 0)).series[1].warnings)
    # Single lags, far apart: no smooth function of the lag has such peaks.
    taps(u) = [k > 50 ? u[k - 3] * u[k - 45] + u[k - 20] : 0.0 for k in eachindex(u)]
    @test warned(fit(spec, VS.noisy(taps, 65)), :rough_kernel)
    @test_throws EstimationError fit(spec, Experiment(good.y, ones(1, 1500), 0.1))
    # A valve that is open or closed, without noise: the squares are nearly constant, and rounding is all that is left of them.
    for seed in 1:5
        valve = rand(Xoshiro(seed), (0.0, 1.0), 1000)
        @test warned(fit(spec, Experiment(VS.slow(valve), valve, 1.0)), :few_levels)
    end
    # Hardly longer than the memory: a clear answer instead of a failed factorization.
    held = repeat([1.0, 2.0, 0.5, 3.0], inner = 12)
    @test_throws "30 are the least" fit(Volterra(ulags = 1:25), Experiment(randn(Xoshiro(1), 48), held, 1.0))
    @test fit(Volterra(ulags = 1:10), Experiment(randn(Xoshiro(1), 48), held, 1.0)) isa VolterraModel
    # A constant output has nothing to explain and nothing to warn of.
    flat = fit(Volterra(ulags = 1:10, degree = 1), Experiment(fill(2.0, 1500), good.u[1, :], 0.1))
    @test all(iszero, kernel(flat, 1)) && kernel(flat, 0) == 2 && flat.series[1].noise == 0
    @test_throws "needs an input" fit(spec, Experiment(good.y, 0.1))
    m = fit(Volterra(ulags = 1:20, degree = 1), good)
    for _ in 1:4
        @test (@test_logs (:warn, r"never came near") kernel(m, 1; around = 50)) isa Vector
    end
end

@testset "Noise that changes slowly" begin
    clean = VS.noisy(VS.curve_after, 71; level = 0)
    d = Experiment(clean.y .+ 0.3VS.spread(vec(clean.y)) .* VS.drifting(Xoshiro(72), 1500)', clean.u, 0.1)
    m = fit(Volterra(ulags = 1:60), d)
    @test m.series[1].correlation > 0.9 && warned(m, :dependent_errors)
    @test distance(kernel(m, 1), VS.push(60)) < 0.06
end

# What the model leaves out must not pass for slow noise, or it bends the kernels.
@testset "Effects that the model cannot have" begin
    steps(rng, n) = repeat(randn(rng, n ÷ 5); inner = 5)
    better(m, d, spec) = (
        test = VS.noisy(VS.slow, 99; level = 0, input = steps, id = "test");
        line = fit(spec, d); only(metrics(simulate(m, test), test)).fit - only(metrics(simulate(line, test), test)).fit
    )
    # The last four inputs are left out, as in a forecast five steps ahead. Least squares on the same lags is no worse off.
    d = VS.noisy(VS.slow, 101; input = steps)
    m = fit(Volterra(ulags = 5:60, degree = 1), d)
    @test better(m, d, NARX(ylags = Int[], ulags = 5:60)) > -3 && warned(m, :dependent_errors) && warned(m, :late_start)
    # A dead time that is guessed one sample too long, with an input that changes at every sample.
    delayed(u) = VS.slow([zeros(14); u[1:(end - 14)]])
    @test warned(fit(Volterra(ulags = 17:75, degree = 1), VS.noisy(delayed, 104)), :late_start)
    @test isempty(fit(Volterra(ulags = 15:75, degree = 1), VS.noisy(delayed, 104)).series[1].warnings)
    # A relay and play in a gear depend on the way that led there.
    relay(u) = (s = -1.0; VS.slow([s = x > 1 ? 1.0 : x < -1 ? -1.0 : s for x in u]))
    play(u) = (z = 0.0; VS.slow([z = clamp(z, x - 0.5, x + 0.5) for x in u]))
    for (system, degree) in ((relay, 3), (play, 2))
        m = fit(Volterra(ulags = 1:60; degree), VS.noisy(system, 102; level = 0.05))
        test = VS.noisy(system, 103; level = 0, id = "test")
        @test warned(m, :dependent_errors) && only(metrics(simulate(m, test), test)).fit > 5
    end
end

@testset "A controller answers the output" begin
    function loop(seed; gain, target = 1.0, delay = 0, n = 2000)
        rng = Xoshiro(seed)
        wanted, disturbance = target .* repeat(randn(rng, n ÷ 20); inner = 20), 0.3 .* VS.drifting(rng, n, 0.95)
        x, y, u = zeros(n), zeros(n), zeros(n)
        for k in 2:n
            x[k] = 0.8x[k - 1] + 0.2 * (k > delay + 1 ? u[k - 1 - delay] : 0.0)
            y[k] = x[k] + disturbance[k]
            u[k] = wanted[k] - gain * y[k]
        end
        return Experiment(y, u, 1.0)
    end
    for seed in 1:3
        rests, moves = (fit(Volterra(ulags = 1:60, degree = 1), loop(seed; gain = 2, target)) for target in (0.05, 1.0))
        @test warned(rests, :feedback) && warned(moves, :feedback)
        # If the set point moves the input enough, the kernels are right all the same.
        @test distance(kernel(moves, 1), 0.2 .* 0.8 .^ (0:59)) < 0.3
        @test warned(fit(Volterra(ulags = 6:60, degree = 1), loop(seed; gain = 0.5, delay = 5, target = 0.05)), :feedback)
        @test !warned(fit(Volterra(ulags = 1:60, degree = 1), loop(seed; gain = 0)), :feedback)
        # An input that changes slowly and a degree that is too low look nothing like a controller.
        lazy = VS.noisy(VS.curve_after, seed; input = (rng, n) -> VS.drifting(rng, n, 0.95))
        @test !warned(fit(Volterra(ulags = 1:60, degree = 1), lazy), :feedback)
    end
end

@testset "Requests that make no sense" begin
    @test_throws "ulags=1:5" Volterra(ulags = 5)
    @test_throws "one range" Volterra(ulags = [1, 3])
    @test_throws "one range" Volterra(ulags = [1:3, 1:2])
    @test_throws "downsample" Volterra(ulags = 1:5000)
    @test_throws "1, 2 or 3" Volterra(ulags = 1:5, degree = 4)
    @test_throws "positive" SmoothDecay(decay = -1)
    @test_throws "three numbers" SmoothDecay(functions = (10, 20, 5))
    d = VS.noisy(VS.slow, 81; n = 200)
    @test_throws "contemporaneous=1" fit(Volterra(ulags = 0:5), d)
    @test_throws "no keyword" fit(Volterra(ulags = 1:5), d; blockrows = 5)
    m = fit(Volterra(ulags = 1:20, degree = 1), d)
    @test_throws "kernel(model, 1)" coef(m)
    @test_throws "Fit a NARX" equation(m)
    @test_throws "Fit a NARX" refine(m, d)
    @test_throws "simulate(model, d; noise)" ensemble(m, d; seed = 1)
    @test_throws "0 to 1" kernel(m, 2)
    @test_throws "each of the 1" kernel(m, 1; inputs = (1, 1))
    @test_throws "lags within" kernel(m, 1; lags = 0:5)
    @test_throws "Ask for a part" kernel(fit(Volterra(ulags = 1:600, degree = 3), VS.noisy(VS.slow, 82; n = 800), SmoothDecay(decay = 10, smoothness = 30, functions = (5, 3, 2))), 3)
    text(f) = sprint(
        showerror, try
            f()
        catch err
            err
        end
    )
    @test occursin("are fitted by SmoothDecay()", text(() -> fit(Volterra(ulags = 1:5), d, LeastSquares())))
    @test occursin("ulags=5:200", text(() -> fitdirect(Volterra(ulags = 1:5), d; horizon = 5)))
    @test occursin("uncertainty", text(() -> design_report(Volterra(ulags = 1:5), d)))
    @test occursin("have a name", text(() -> Volterra(200)))
end

@testset "What the console and a plot show" begin
    d = Experiment(VS.noisy(VS.curve_after, 91).y, VS.noisy(VS.curve_after, 91).u, 0.1; ynames = "level", unames = "valve", yunits = "m")
    m = fit(Volterra(ulags = 1:60), d)
    text = sprint(show, MIME("text/plain"), m)
    @test occursin("level from valve, lags 1 to 60", text) && occursin("likely error of the kernel", text) && occursin("[m]", text)
    @test occursin("Volterra series up to degree 2, input lags 1 to 60", sprint(show, MIME("text/plain"), Volterra(ulags = 1:60)))
    @test length(sprint(show, m)) < 100
    line, map = RecipesBase.apply_recipe(Dict{Symbol, Any}(), m)
    n = length(line.args[1])
    @test line.args[2] == kernel(m, 1; lags = 1:n) && line.args[1] ≈ 0.1 .* (1:n) && n < 60
    @test map.args[3] == kernel(m, 2; lags = 1:n) && map.plotattributes[:seriestype] === :heatmap
    @test length(RecipesBase.apply_recipe(Dict{Symbol, Any}(:lags => 1:60), m)[1].args[1]) == 60
    @test_throws "1 output" RecipesBase.apply_recipe(Dict{Symbol, Any}(:output => 3), m)
    # The end of the memory comes from the kernels: nearly all of their squares lie before it.
    h = kernel(m, 1)
    @test 15 < m.series[1].memory < 40 && sum(abs2, h[1:m.series[1].memory]) > 0.98sum(abs2, h)
end
