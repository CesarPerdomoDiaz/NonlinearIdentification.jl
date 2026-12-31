using Test, LinearAlgebra, Random, NonlinearIdentification

# An online fit with forgetting while one input stays at zero, against the weighted least
# squares solution in 4000-bit arithmetic. Every snapshot agrees with it or warns.
@testset "Idle inputs in an online fit with forgetting" begin
    forgetting, last_move, return_at, n = 0.5, 60, 2300, 2500
    rng = Xoshiro(20261226)
    valve = [k <= last_move || k >= return_at ? randn(rng) : 0.0 for k in 1:n]
    load, y = randn(rng, n), zeros(n)
    for k in 2:n
        y[k] = 0.7y[k - 1] + valve[k - 1] + 0.5load[k - 1] + 0.1randn(rng)
    end
    d = Experiment(y, permutedims([valve load load]), 1.0)
    value = Dict(
        constant() => k -> 1.0, Y(1) => k -> y[k - 1], U(1, 1) => k -> valve[k - 1],
        U(1, 2) => k -> load[k - 1], U(1, 3) => k -> load[k - 1]
    )
    function exact(terms, ridge, at)
        setprecision(BigFloat, 4000) do
            p = length(terms)
            G, b, out = zeros(BigFloat, p, p), zeros(BigFloat, p), Dict{Int, Vector{Float64}}()
            for k in 2:maximum(at)
                x = [big(value[t](k)) for t in terms]
                G .= big(forgetting) .* G .+ x .* x'
                b .= big(forgetting) .* b .+ x .* y[k]
                k in at || continue
                s = sqrt.(diag(G))
                out[k] = Float64.((Symmetric((G + big(ridge) * I) ./ (s .* s')) \ (b ./ s)) ./ s)
            end
            out
        end
    end
    at = [100:20:300;400:100:2200;2310:20:n]
    law = [Y(1), U(1, 1), U(1, 2)]
    valve_first = [U(1, 1), constant(), Y(1), U(1, 2)]
    solvers = (LeastSquares(), LeastSquares(method = :qr), LeastSquares(method = :svd), FROLS(max_terms = 4))
    for (terms, support) in ((law, law), (valve_first, valve_first), (law, [U(1, 1), U(1, 2)]), (valve_first, [U(1, 2), U(1, 1)]))
        reference = exact(support, 0, at)
        state = OnlineQR(NARX(terms), d; forgetting)
        plan = OnlineSubset(state, NARX(support))
        idle = findfirst(==(U(1, 1)), support)
        dropped, worst = zeros(Int, length(solvers)), 0.0
        for k in 1:n
            push!(state, y[k], d.u[:, k])
            k in at || continue
            for (i, solver) in enumerate(solvers)
                eq = only(fit(plan, solver).equations)
                found = zeros(length(support))
                found[eq.selected] = eq.coefficients
                lost = :rank_deficient in eq.warnings || !(idle in eq.selected)
                dropped[i] += lost
                # The warning comes long before the drop and ends after the return.
                last_move + 90 < k < return_at && @test lost || :ill_conditioned in eq.warnings
                k > return_at + 20 && @test isempty(eq.warnings)
                # A dropped input has the coefficient zero, the others stay right.
                lost && @test iszero(found[idle])
                kept = lost ? setdiff(eachindex(support), idle) : eachindex(support)
                worst = max(worst, norm(found[kept] - reference[k][kept], Inf))
                k >= return_at && @test !lost
            end
        end
        @test worst < 1.0e-11
        # Selection may stop before a term whose share of the response is not a number any more.
        @test 0 < dropped[1] == dropped[2] == dropped[3] <= dropped[4]
    end

    # A penalty takes the coefficient to zero by itself.
    reference = exact(law, 1.0e-3, at)
    state = OnlineQR(NARX(law), d; forgetting)
    for k in 1:n
        push!(state, y[k], d.u[:, k])
        k in at || continue
        eq = only(fit(state, LeastSquares(ridge = 1.0e-3)).equations)
        @test eq.coefficients ≈ reference[k] atol = 1.0e-11
        @test :ill_conditioned ∉ eq.warnings
    end

    # Beside an exact copy the fit warns, and the idle input gets no arbitrary value.
    state = OnlineQR(NARX([law;U(1, 3)]), d; forgetting)
    for k in 1:(return_at - 1)
        push!(state, y[k], d.u[:, k])
        k in at || continue
        eq = only(fit(state).equations)
        @test :rank_deficient in eq.warnings
        @test abs(eq.coefficients[2]) < 3
        @test eq.coefficients[3] ≈ eq.coefficients[4] rtol = 1.0e-8
    end

    # Without forgetting nothing is dropped, however long the input rests.
    state = OnlineQR(NARX(law), d)
    foreach(k -> push!(state, y[k], d.u[:, k]), 1:(return_at - 1))
    eq = only(fit(state).equations)
    @test eq.rank == 3
    @test eq.coefficients ≈ only(fit(NARX(law), Experiment(y[1:(return_at - 1)], d.u[:, 1:(return_at - 1)], 1.0)).equations).coefficients rtol = 1.0e-10
end

# Seven ways in which rounding reached the light rows of a resting input. The gains were
# wrong without a warning. Each snapshot is now right or has one.
@testset "A gain that rests on faded rows carries a warning" begin
    told(eq) = :ill_conditioned in eq.warnings || :rank_deficient in eq.warnings
    # Returns the number of silent snapshots and the largest effect of a silent error.
    function silent(terms, columns, y, u, forgetting, at; support = eachindex(terms), solver = LeastSquares())
        state = OnlineQR(NARX(terms), Experiment(y, u, 1.0); forgetting)
        plan = OnlineSubset(state, NARX(terms[support]; warmup = 1))
        p, count_, worst = length(terms), 0, 0.0
        setprecision(BigFloat, 2500) do
            G, b, top = zeros(BigFloat, p, p), zeros(BigFloat, p), zeros(p)
            for k in eachindex(y)
                push!(state, y[k], u[:, k])
                k > 1 || continue
                x = columns(k)
                top .= max.(top, abs.(x))
                G .= big(forgetting) .* G .+ big.(x) .* big.(x)'
                b .= big(forgetting) .* b .+ big.(x) .* y[k]
                k in at || continue
                eq = only(fit(plan, solver).equations)
                told(eq) && continue
                count_ += 1
                c = support[eq.selected]
                s = sqrt.(diag(G)[c])
                exact = Float64.((G[c, c] ./ (s .* s')) \ (b[c] ./ s) ./ s)
                worst = max(worst, maximum(abs.(eq.coefficients - exact) .* top[c]) / maximum(abs, y[1:k]))
            end
        end
        count_, worst
    end
    λ, rows = 0.8, x -> round(Int, x / log(1 / 0.8))
    rng = Xoshiro(20261227)
    noise(n) = randn(rng, n)
    simulate_(f, n) = (y = zeros(n); foreach(k -> (y[k] = f(y[k - 1], k - 1)), 2:n); y)

    @testset "Two valves close and one opens again" begin
        back = 100 + rows(700); n = back + 300
        a, b, e = noise(n), noise(n), noise(n)
        v1 = [k <= 100 || k >= back ? a[k] : 0.0 for k in 1:n]
        v2 = [k <= 100 ? 0.8a[k] + 0.6b[k] : 0.0 for k in 1:n]
        y = simulate_((z, k) -> 0.7z + v1[k] + 2v2[k] + 0.1e[k], n)
        at = [150:50:(back - 50);(back + 10):20:n]
        count_, worst = silent([U(1, 2), Y(1), U(1, 1)], k -> [v2[k - 1], y[k - 1], v1[k - 1]], y, [v1 v2]', λ, at)
        @test count_ > 0 && worst < 1.0e-3
    end
    @testset "A heater held at a level beside a closed valve" begin
        n = 200 + rows(450)
        h, v, a, e = [[k <= 200 ? rand(rng) : r for k in 1:n] for r in (0.6, 0.0)]..., noise(n), noise(n)
        y = simulate_((z, k) -> 2 + 0.5h[k] + v[k] + 0.4a[k] + 0.1e[k], n)
        terms, columns = [constant(), U(1, 1), U(1, 2), U(1, 3)], k -> [1.0, h[k - 1], a[k - 1], v[k - 1]]
        for (support, solver) in (([1, 3, 4], LeastSquares()), (1:4, FROLS(max_terms = 4)))
            count_, worst = silent(terms, columns, y, [h a v]', λ, 210:20:n; support, solver)
            @test count_ > 0 && worst < 1.0e-3
        end
    end
    @testset "A valve that rests at $rest" for rest in (1.0e-6, 1.0e-4, 1.0e-2, 0.1)
        n = 100 + rows(100)
        v, e = [k <= 100 ? rand(rng) : rest for k in 1:n], noise(n)
        y = simulate_((z, k) -> 1 + 0.6z + v[k] + 0.1e[k], n)
        count_, worst = silent([constant(), Y(1), U(1)], k -> [1.0, y[k - 1], v[k - 1]], y, v', λ, 110:3:n)
        @test count_ > 0 && worst < 1.0e-2
    end
    # The rounding of an input at a level is the same in every row, and so is the sign of the
    # residual after the load has changed.
    @testset "A valve that rests at a level while the load changes" begin
        for forgetting in (0.8, 0.9)
            stop, r = 40, x -> round(Int, x / log(1 / forgetting))
            n = stop + r(45)
            v = [k <= stop ? 0.523 + (iseven(k) ? 0.4 : -0.4) : 0.523 for k in 1:n]
            y = simulate_((z, k) -> 1 + v[k] + (k > stop + r(32) ? 5.0 : 0.0), n) .+ 0.01noise(n)
            count_, worst = silent([constant(), U(1)], k -> [1.0, v[k - 1]], y, v', forgetting, (stop + r(10)):n)
            @test count_ > r(20) && worst < 1.0e-2
        end
    end
    @testset "One input returns after a stop of the whole plant" begin
        back = 200 + rows(800); n = back + 200
        on(k) = k <= 200 || k >= back
        a, b, e = noise(n), noise(n), noise(n)
        u1, u2 = [on(k) ? a[k] : 0.0 for k in 1:n], [k <= 200 ? 0.8a[k] + 0.6b[k] : 0.0 for k in 1:n]
        y = zeros(n)
        foreach(k -> on(k) && (y[k] = 0.6y[k - 1] + u1[k - 1] + 2u2[k - 1] + 0.1e[k]), 2:n)
        count_, worst = silent([Y(1), U(1, 1), U(1, 2)], k -> [y[k - 1], u1[k - 1], u2[k - 1]], y, [u1 u2]', λ, [210:100:back;(back + 2):10:n])
        # During the first part of the stop everything fades together, and the gains stay right.
        @test count_ > 0 && worst < 1.0e-3
    end
    @testset "A noise-free signal that has died away" begin
        n = 100 + rows(300)
        u1, u2 = noise(n), noise(n)
        u1[101:end] .= 0; u2[101:(100 + rows(160))] .= 0
        y = simulate_((z, k) -> 0.93z + u1[k] + 0.5u2[k], n)
        count_, worst = silent([Y(1), U(1, 1), U(1, 2)], k -> [y[k - 1], u1[k - 1], u2[k - 1]], y, [u1 u2]', λ, 110:20:n)
        @test count_ > 0 && worst < 1.0e-3
    end
    @testset "A subset in which every term has faded" begin
        n = 100 + rows(300)
        v, a, e = noise(n), noise(n), noise(n)
        v[101:end] .= 0
        y = simulate_((z, k) -> 0.5z + v[k] + a[k] + 0.1e[k], n)
        count_, worst = silent([U(1, 2), Y(1), U(1, 1)], k -> [a[k - 1], y[k - 1], v[k - 1]], y, [v a]', λ, 102:10:n; support = [3])
        @test 0 < count_ < 40 && worst < 1.0e-3
    end
    # Rows after the stop until the first warning, times log(1/λ).
    @testset "The warning comes in time and not much earlier" begin
        function onset(level, forgetting; unit = 1.0)
            stop, r = 60, x -> round(Int, x / log(1 / forgetting))
            n = stop + r(80)
            v, a, e = [unit * (level + (k <= stop ? randn(rng) : 0.0)) for k in 1:n], noise(n), noise(n)
            y = simulate_((z, k) -> 1 + 0.5z + v[k] / unit + a[k] + 0.1e[k], n)
            state = OnlineQR(NARX([constant(), Y(1), U(1, 1), U(1, 2)]), Experiment(y, [v a]', 1.0); forgetting)
            for k in 1:n
                push!(state, y[k], [v[k], a[k]])
                k > stop + 2 && !isempty(only(fit(state).equations).warnings) && return (k - stop) * log(1 / forgetting)
            end
            Inf
        end
        # At zero the rounding of the response counts, which grows with the length of the memory.
        @test 54 < onset(0, 0.5) < 60
        @test 53 < onset(0, 0.8) < 58
        @test 51 < onset(0, 0.95) < 56
        @test 47 < onset(0, 0.99) < 52
        @test 53 < onset(0, 0.8; unit = 1.0e6) < 58
        @test 53 < onset(0, 0.8; unit = 1.0e-6) < 58
        # At a level the rounding of the column itself counts.
        @test all(29 < onset(1, f) < 35 for f in (0.5, 0.8, 0.95, 0.99))
        @test 21 < onset(293, 0.8) < 25.5
    end
    @testset "Large values long ago do not cause a warning" begin
        n = 100 + rows(300)
        for change in (:start, :glitch, :smaller)
            u = noise(n)
            change === :start && (u[1:20] .*= 1000)
            change === :glitch && (u[50] = -9999)
            change === :smaller && (u[100:end] .*= 1.0e-3)
            y = simulate_((z, k) -> 1 + 0.5z + u[k] + u[k]^2 + u[k]^3, n) .+ 0.05noise(n)
            state = OnlineQR(NARX([constant(), Y(1), U(1), U(1) * U(1), U(1) * U(1) * U(1)]), Experiment(y, u, 1.0); forgetting = λ)
            warned = 0
            for k in 1:n
                push!(state, y[k], u[k])
                k > 200 && k % 20 == 0 && (warned += !isempty(only(fit(state).equations).warnings))
            end
            @test warned == 0
        end
    end
    @testset "A signal that decays without end does not block the state" begin
        # A filter ends at the smallest number above zero and stays there.
        n, u, e = 8000, 1.0, noise(8000)
        state = OnlineQR(NARX([constant(), U(1)]), Experiment(e, e, 1.0); forgetting = 0.5)
        for k in 1:n
            u = k <= 50 ? randn(rng) : 0.9u
            push!(state, 1 + u + 0.1e[k], u)
        end
        @test !iszero(u)
        @test state.nrows == n - 1
        @test only(fit(state).equations).warnings == [:rank_deficient]
        push!(state, 2.0, 0.0); push!(state, 2.0, 1.0)
        @test all(isfinite, only(fit(state).equations).coefficients)
    end
    # The recorder wrote one fill value. A limit relative to the largest value would take the
    # cubes of ordinary speeds for zero, for good. Its square weighs nothing after 500/log(1/λ) rows.
    @testset "A fill value in a cubic term" begin
        g = 60; n = g + rows(700)
        for fan_stops in (false, true)
            speed = [3000 + 3000rand(rng) for _ in 1:n]
            fan_stops && (speed[(g + rows(530)):(g + rows(532))] .= 0)
            y = [0.0; 0.2 .+ (speed[1:(n - 1)] ./ 6000) .^ 3] .+ 0.01noise(n)
            speed[g] = 9.96921e36
            state = OnlineQR(NARX([constant(), U(1) * U(1) * U(1)]), Experiment(y, speed, 1.0); forgetting = λ)
            found = Int[]
            for k in 1:n
                push!(state, y[k], speed[k])
                eq = k > g + rows(500) ? only(fit(state).equations) : continue
                isempty(eq.warnings) || continue
                push!(found, k)
                # Forgotten at 0.8 per row, 100 rows hold every digit.
                old = (k - 100):k
                w = 0.8 .^ ((k .- old) ./ 2)
                @test eq.coefficients ≈ (w .* [ones(101) speed[old .- 1] .^ 3]) \ (w .* y[old]) rtol = 1.0e-6
            end
            @test length(found) > 0.9 * (n - g - rows(500))
        end
    end
    # A gain does not depend on the zero point of the output, and neither does its warning.
    @testset "The level of the output does not hide a wrong gain" begin
        stop, n = 40, 40 + rows(45)
        v = [k <= stop ? 0.523 + (iseven(k) ? 0.4 : -0.4) : 0.523 for k in 1:n]
        base = simulate_((z, k) -> 21 + v[k] + (k > stop + rows(32) ? 5.0 : 0.0), n) .+ 0.01noise(n)
        for (level, scale) in ((0.0, 1.0), (273.15, 1.0), (101304.0, 1.0), (0.0, 1.0e-6))
            y = scale .* (base .+ level)
            state = OnlineQR(NARX([constant(), U(1)]), Experiment(y, v, 1.0); forgetting = λ)
            first_, worst = 0, 0.0
            exact = setprecision(BigFloat, 1000) do
                G, b, out = zeros(BigFloat, 2, 2), zeros(BigFloat, 2), zeros(n)
                for k in 2:n
                    x = big.([1.0, v[k - 1]])
                    G .= big(λ) .* G .+ x .* x'; b .= big(λ) .* b .+ x .* y[k]
                    k > 3 && (out[k] = Float64((G \ b)[2]))
                end
                out
            end
            for k in 1:n
                push!(state, y[k], v[k])
                k > stop + rows(10) || continue
                eq = only(fit(state).equations)
                told(eq) ? (first_ == 0 && (first_ = k)) : (worst = max(worst, abs(eq.coefficients[2] - exact[k]) / scale))
            end
            @test worst < 0.01
            @test rows(22) < first_ - stop < rows(36)
        end
    end
    @testset "The spread of the output is its weighted deviation" begin
        y = 300 .+ [noise(200); zeros(100)]
        for terms in ([U(1)], [constant(), U(1)])
            state = OnlineQR(NARX(terms), Experiment(y, noise(300), 1.0); forgetting = 0.9)
            for k in 1:300
                push!(state, y[k], randn(rng))
                k in (2, 3, 50, 200, 300) || continue
                w = 0.9 .^ (k .- (2:k)); m = sum(w .* y[2:k]) / sum(w)
                @test only(state.center) ≈ m rtol = 1.0e-13
                @test only(state.spread) ≈ sum(w .* (y[2:k] .- m) .^ 2) atol = 1.0e-10
                @test state.weight ≈ sum(w)
            end
        end
        # The largest number as a fill value of the output fades like any other.
        state = OnlineQR(NARX([constant(), U(1)]), Experiment(y, noise(300), 1.0); forgetting = 0.5)
        for k in 1:3000
            push!(state, k == 5 ? floatmax() : 300 + iseven(k), randn(rng))
        end
        @test only(state.center) ≈ 300 + 2 / 3
        @test only(state.spread) / state.weight ≈ 2 / 9
        # A plant that has not started has no deviation. This is no reason for a warning.
        state = OnlineQR(NARX([constant(), U(1, 1), U(1, 2)]), Experiment(fill(293.15, 3), noise(3)' .* [1;1], 1.0); forgetting = 0.9)
        for k in 1:200
            push!(state, 293.15, randn(rng, 2))
            k > 6 && @test isempty(only(fit(state).equations).warnings)
        end
    end
    # The smallest size that still counts is relative for signals that were never larger.
    @testset "Signals in very small units are kept" begin
        u, state = 1.0e-110 .* noise(400), nothing
        y = [0.0; 2 .+ 1.0e110 .* u[1:399]]
        state = OnlineQR(NARX([constant(), U(1)]), Experiment(y, u, 1.0); forgetting = 0.9)
        foreach(k -> push!(state, y[k], u[k]), 1:400)
        eq = only(fit(state).equations)
        @test eq.coefficients ≈ [2, 1.0e110] && isempty(eq.warnings)
    end
    @testset "The state counts its bytes" begin
        d = Experiment(zeros(3), zeros(3), 1.0)
        size_(s) = sizeof(s.y) + sizeof(s.u) + sum(x -> sum(sizeof, x), (s.factors, s.scratch, s.rows, s.largest, s.next_largest, s.rounding, s.arrived, s.digits, s.next_digits, reduce(vcat, s.hidden), reduce(vcat, s.arrived_hidden), s.shown, (getfield(o, f) for o in (s.origin, s.arrival) for f in fieldnames(typeof(o))))) + sizeof(s.center) + sizeof(s.spread)
        for forgetting in (1, 0.9)
            s = OnlineQR(NARX([constant(), Y(1), U(2)]), d; forgetting)
            @test OnlineQR(NARX([constant(), Y(1), U(2)]), d; forgetting, max_bytes = size_(s)) isa OnlineQR
            @test_throws ArgumentError OnlineQR(NARX([constant(), Y(1), U(2)]), d; forgetting, max_bytes = size_(s) - 1)
        end
    end
end
