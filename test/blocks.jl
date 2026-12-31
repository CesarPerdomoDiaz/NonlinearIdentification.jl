using NonlinearIdentification, Test, Random, LinearAlgebra, RecipesBase

module BlockSystems
    using Random, NonlinearIdentification
    # A slow process of second order with the gain one, and its response to one push.
    function slow(x)
        y = zeros(length(x))
        for k in 3:length(x)
            y[k] = 1.6y[k - 1] - 0.63y[k - 2] + 0.03x[k - 1]
        end
        return y
    end
    push(n) = slow([0.0; 0.0; 1.0; zeros(n)])[4:(n + 3)]
    spread(x) = sqrt(sum(abs2, x .- sum(x) / length(x)) / length(x))
    steps(rng, n) = 1.5 .* repeat(randn(rng, cld(n, 5)); inner = 5)[1:n]
    function noisy(system, seed; n = 1500, level = 0.1, input = steps, id = "run $seed", kwargs...)
        rng = Xoshiro(seed)
        u = input(rng, n)
        y = system(u)
        return Experiment(y .+ level * spread(y) .* randn(rng, n), u, 0.1; id, kwargs...)
    end
    stop(x) = clamp(x, -0.5, 0.5)
    dead(x) = abs(x) < 0.5 ? 0.0 : x - 0.5sign(x)
end
const BS = BlockSystems
away(a, b) = norm(a - b) / norm(b)
flagged(m, name) = name in m.series[1].warnings
new_run(m, system) = (d = BS.noisy(system, 99; level = 0, id = "new"); only(metrics(simulate(m, d), d)).fit)

@testset "Curves and memories with a known answer" begin
    # A hard stop, a dead zone, a square without any linear part, and a gentle saturation.
    for (f, place, seed) in ((BS.stop, :before, 1), (BS.dead, :after, 2), (abs2, :before, 3), (abs2, :after, 4), (tanh, :after, 5))
        system = place === :before ? u -> BS.slow(f.(u)) : u -> f.(BS.slow(u))
        m = fit(Blocks(ulags = 1:60, curve = place), BS.noisy(system, seed))
        c = curve(m)
        truth = [f(r.input) for r in c]
        @test away(kernel(m), BS.push(60)) < 0.08
        @test BS.spread([r.output for r in c] .- truth) < 0.06BS.spread(truth)
        # The curve lies within two likely errors nearly everywhere.
        @test count(abs.([r.output for r in c] .- truth) .<= 2 .* [r.error for r in c]) >= 85
        @test sum(kernel(m)) ≈ 1 && isempty(m.series[1].warnings) && new_run(m, system) > 93
    end
end

@testset "The data tell where the curve is" begin
    before, after = u -> BS.slow(BS.stop.(u)), u -> BS.stop.(BS.slow(u))
    candidates = (; before = Blocks(ulags = 1:60, curve = :before), after = Blocks(ulags = 1:60, curve = :after), series = Volterra(ulags = 1:60))
    for (name, system) in (("before", before), ("after", after))
        runs = [BS.noisy(system, s; n = 700) for s in 11:13]
        search = tune(candidates, runs; refit = true)
        @test search.names[search.best] == name && search.model isa BlockModel
        wrong = fit(Blocks(ulags = 1:60, curve = name == "before" ? :after : :before), runs)
        @test flagged(wrong, :dependent_errors)
    end
end

@testset "Short recordings" begin
    # One of the two starts of the fit is noise here. It must not win because it fits the noise best.
    for seed in 1:6
        m = fit(Blocks(ulags = 1:60, curve = :before), BS.noisy(u -> BS.slow(tanh.(u)), seed; n = 220, level = 0.15))
        @test away(kernel(m), BS.push(60)) < 0.4
    end
end

@testset "A memory that adds up to zero, or nearly" begin
    # The sign belongs to neither the curve nor the memory alone. The largest number of the memory is positive by convention.
    change(u) = [0; diff(BS.slow(tanh.(u)))]
    for seed in 1:4
        m = fit(Blocks(ulags = 1:60, curve = :before), BS.noisy(change, seed))
        c = curve(m)
        @test !m.series[1].steady && c[1].output < c[end].output && maximum(kernel(m)) > -minimum(kernel(m))
    end
    # A system that swings for long settles all the same: the parts cancel, but not completely.
    function swing(x)
        y = zeros(length(x))
        for k in 3:length(x)
            y[k] = 1.65y[k - 1] - 0.94y[k - 2] + 0.29x[k - 1]
        end
        return y
    end
    m = fit(Blocks(ulags = 1:120, curve = :before), BS.noisy(u -> swing(tanh.(u)), 5; n = 3000, level = 0.02))
    @test m.series[1].steady
    @test curve(m, 1.0) ≈ tanh(1.0) rtol = 0.15
end

@testset "One step of the fit, written by hand" begin
    # With the memory given, the curve follows from a ridge fit with three sizes.
    d = BS.noisy(u -> BS.slow(BS.dead.(u)), 21; n = 400)
    m = fit(Blocks(ulags = 1:40, curve = :before), d)
    s = m.series[1].model
    v = (d.u[1, :] .- m.ucenter[1]) ./ m.uscale[1]
    x = [only(NonlinearIdentification._fixed_output(s, v, k:k, 1:40)) for k in 42:400]
    by_hand = map(42:400) do k
        s.offset + sum(1:40) do l
            t = (v[k - l] - s.low) / (s.high - s.low) * 100
            i = clamp(floor(Int, t) + 1, 1, 100)
            s.memory[l] * (s.values[i] + (t - i + 1) * (s.values[i + 1] - s.values[i]))
        end
    end
    @test x ≈ by_hand
    @test predict(m, d).values[1, 42:400] ≈ m.series[1].center .+ m.series[1].scale .* by_hand
    # The curve is the steady state: hold the input, and the model settles there.
    for level in (-1.0, 0.2, 1.3)
        @test simulate(m, fill(level, 1, 60)).values[1, end] ≈ curve(m, level) atol = 1.0e-3
    end
    after = fit(Blocks(ulags = 1:40, curve = :after), BS.noisy(u -> tanh.(BS.slow(u)), 22))
    for level in (-1.0, 0.2, 1.0)
        @test simulate(after, fill(level, 1, 60)).values[1, end] ≈ curve(after, level) atol = 1.0e-2
    end
end

@testset "Units, levels, runs and outputs" begin
    system(u) = BS.slow(BS.stop.(u))
    d = BS.noisy(system, 31)
    m = fit(Blocks(ulags = 1:60, curve = :before), d)
    other = fit(Blocks(ulags = 1:60, curve = :before), Experiment(1000 .* d.y .+ 5, d.u ./ 100 .+ 300, 0.1))
    @test kernel(other) ≈ kernel(m) rtol = 1.0e-4
    @test curve(other, 300.002) ≈ 1000curve(m, 0.2) + 5 rtol = 1.0e-4
    falling = fit(Blocks(ulags = 1:60, curve = :after), BS.noisy(u -> -tanh.(BS.slow(u)), 32))
    c = curve(falling)
    @test issorted(r.input for r in c) && c[1].output > 0.5 && c[end].output < -0.5 && sum(kernel(falling)) ≈ 1
    runs = [BS.noisy(system, s; n = 400) for s in 33:36]
    many = fit(Blocks(ulags = 1:60, curve = :before), runs)
    @test away(kernel(many), BS.push(60)) < 0.08
    @test kernel(fit(Blocks(ulags = 1:60, curve = :before), reverse(runs))) ≈ kernel(many) rtol = 1.0e-3
    two = Experiment([d.y; -2 .* d.y], d.u, 0.1; ynames = ["a", "b"])
    both = fit(Blocks(ulags = 1:60, curve = :before), two)
    @test curve(both, 0.2; output = 2) ≈ -2curve(both, 0.2) rtol = 1.0e-3
    @test_throws "2 outputs" curve(both; output = 3)
    # The difference of neighbouring outputs forgets a constant input.
    change = fit(Blocks(ulags = 1:60, curve = :before), BS.noisy(u -> [0; diff(BS.slow(BS.stop.(u)))], 37))
    @test !change.series[1].steady && sum(abs, kernel(change)) ≈ 1 && occursin("only the shape of the curve is known", sprint(show, MIME("text/plain"), change))
end

@testset "Predictions, scores and files" begin
    system(u) = tanh.(2 .* BS.slow(u))
    d, new = BS.noisy(system, 41), BS.noisy(system, 42; n = 300, id = "new")
    m = fit(Blocks(ulags = 2:50, curve = :after), d)
    alone = simulate(m, new)
    @test predict(m, new; horizon = 5).values[:, 55:300] ≈ alone.values[:, 55:300]
    plan = InputPlan(new.u, new.Ts; id = "new", issued_at = -Inf)
    @test forecast(m, Experiment(new, 1:200; id = "new"), plan; horizon = 10).values[:, 201:210] ≈ alone.values[:, 201:210]
    @test length(scorecard((; m, line = fit(NARX(ylags = Int[], ulags = 1:10), d)), new)) == 4
    # Both ends of the curve can be left although every single input is within its range.
    held = simulate(m, fill(maximum(d.u), 1, 200))
    @test :outside_range in held.warnings && !(:outside_range in alone.warnings)
    mktempdir() do folder
        path = joinpath(folder, "blocks.toml")
        save_model(path, m)
        back = load_model(path)
        @test isequal(simulate(back, new).values, alone.values) && curve(back) == curve(m) && kernel(back) == kernel(m)
        @test sprint(show, MIME("text/plain"), back) == sprint(show, MIME("text/plain"), m)
        text = read(path, String)
        for (old, wrong) in ("curve = \"after\"" => "curve = \"above\"", "ulags = [2, 50]" => "ulags = [2, 49]", "steady = true" => "steady = 1")
            write(path, replace(text, old => wrong; count = 1))
            @test_throws "invalid model" load_model(path)
        end
    end
end

@testset "It says when the recording cannot answer" begin
    spec(place = :before; lags = 1:60) = Blocks(ulags = lags, curve = place)
    system(u) = BS.slow(tanh.(u))
    levels(values) = (rng, n) -> repeat(rand(rng, values, n ÷ 5); inner = 5)
    @test flagged(fit(spec(), BS.noisy(system, 51; input = levels([0.0, 1.0]))), :few_levels)
    # A sensor for the input adds a little noise, so that no two readings are the same. There are still only three levels.
    three = BS.noisy(system, 60; input = levels([-1.0, 0.0, 1.0]))
    @test flagged(fit(spec(), Experiment(three.y, three.u .+ 0.002 .* randn(Xoshiro(61), 1, 1500), 0.1)), :few_levels)
    @test !flagged(fit(spec(), BS.noisy(system, 62; input = levels(-1.75:0.5:1.75))), :few_levels)
    # Behind the memory: hardly any sample leaves the dead zone.
    seldom(rng, n) = (u = levels(-0.4:0.01:0.4)(rng, n); u[701:740] .= 2; u)
    @test flagged(fit(spec(:after), BS.noisy(u -> BS.dead.(BS.slow(u)), 63; input = seldom, level = 0.02)), :weak_excitation)
    @test flagged(fit(spec(), BS.noisy(system, 52; input = (rng, n) -> sin.(0.1 .* (1:n)))), :weak_excitation)
    @test flagged(fit(spec(; lags = 1:10), BS.noisy(system, 53)), :short_memory)
    @test flagged(fit(spec(; lags = 4:60), BS.noisy(system, 54)), :late_start)
    noise = Experiment(randn(Xoshiro(55), 1500), BS.noisy(system, 55).u, 0.1)
    @test flagged(fit(spec(), noise), :weak_excitation) && flagged(fit(spec(:after), noise), :weak_excitation)
    relay(u) = (s = -1.0; BS.slow([s = x > 1 ? 1.0 : x < -1 ? -1.0 : s for x in u]))
    @test flagged(fit(spec(), BS.noisy(relay, 56)), :dependent_errors)
    d = BS.noisy(system, 57)
    @test_throws EstimationError fit(spec(), Experiment(d.y, ones(1, 1500), 0.1))
    @test_throws EstimationError fit(spec(), Experiment(fill(2.0, 1500), d.u[1, :], 0.1))
    @test_throws EstimationError fit(spec(:after), Experiment(fill(2.0, 1500), d.u[1, :], 0.1))
    @test_throws "100 are the least" fit(spec(), Experiment(d, 1:150))
    # A controller holds the output while a disturbance drifts.
    rng, y, u, x, e = Xoshiro(58), zeros(2000), zeros(2000), 0.0, 0.0
    for k in 2:2000
        x, e = 0.8x + 0.2tanh(u[k - 1]), 0.95e + 0.1randn(rng)
        y[k] = x + e
        u[k] = 0.05randn(rng) - 2y[k]
    end
    @test flagged(fit(spec(), Experiment(y, u, 0.1)), :feedback)
end

@testset "Requests that make no sense" begin
    @test_throws "curve=:before" Blocks(ulags = 1:5, curve = :inside)
    @test_throws "ulags=1:5" Blocks(ulags = 5, curve = :before)
    d = BS.noisy(BS.slow, 61; n = 300)
    m = fit(Blocks(ulags = 1:20, curve = :before), d)
    two = Experiment(d.y, [d.u; d.u .^ 2], 0.1)
    @test_throws "one input" fit(Blocks(ulags = 1:20, curve = :before), two)
    @test_throws "contemporaneous=1" fit(Blocks(ulags = 0:20, curve = :before), d)
    @test_throws "curve(model)" coef(m)
    @test_throws "choose curve=:before" Blocks(ulags = 1:20)
    @test kernel(m, 1) == kernel(m)
    @test_throws "one memory" kernel(m, 2)
    @test_throws "Fit a NARX" equation(m)
    @test (@test_logs (:warn, r"Outside it is a guess") curve(m, 1000.0)) isa Float64
    text(f) = sprint(
        showerror, try
            f()
        catch err
            err
        end
    )
    @test occursin("SmoothDecay()", text(() -> fit(Blocks(ulags = 1:5, curve = :before), d, LeastSquares())))
end

@testset "What the console and a plot show" begin
    d = BS.noisy(u -> BS.slow(tanh.(u)), 71; ynames = "speed", yunits = "m/s", unames = "throttle")
    m = fit(Blocks(ulags = 1:60, curve = :before), d)
    text = sprint(show, MIME("text/plain"), m)
    @test occursin("steady output for a constant throttle", text) && occursin("speed [m/s]", text) && occursin("memory ends after about", text)
    @test occursin("a curve before the memory", sprint(show, MIME("text/plain"), Blocks(ulags = 1:60, curve = :before)))
    @test occursin("Curve with 101 points", sprint(show, MIME("text/plain"), curve(m)))
    bent, memory = RecipesBase.apply_recipe(Dict{Symbol, Any}(), m)
    @test bent.args[2] == [r.output for r in curve(m)] && bent.plotattributes[:ribbon] == 2 .* [r.error for r in curve(m)]
    @test memory.args[2] == kernel(m; lags = 1:length(memory.args[1]))
end
