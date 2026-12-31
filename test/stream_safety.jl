using Test, LinearAlgebra, Random, NonlinearIdentification

@testset "Long streaming fits with redundant sensors" begin
    # y = 0.25 + 1.5x + e, with e orthogonal to the intercept and x.
    # Among all solutions b₁ + scale*b₂ = 1.5 the SVD must return the
    # minimum-norm pair. No numerical rank decision from a second QR is needed.
    n = 8192
    x = repeat([1.0, -1.0, 1.0, -1.0], n ÷ 4)
    e = repeat([1.0, 1.0, -1.0, -1.0], n ÷ 4)
    y = 0.25 .+ 1.5x .+ 0.125e
    spec = NARX([constant(), U(0), U(0, 2)]; contemporaneous = [1, 2])
    reversed = NARX([U(0, 2), U(0)]; contemporaneous = [1, 2])
    for scale in (1.0, -1.0, 2.0, -0.5)
        d = Experiment(y, permutedims(hcat(x, scale * x)), 1.0)
        s = OnlineQR(spec, d)
        plan = OnlineSubset(s, reversed)
        push!(s, d)
        saved = deepcopy(s.factors)
        @test s.nrows == n
        for solver in (
                LeastSquares(), LeastSquares(method = :svd),
                LeastSquares(method = :qr), LeastSquares(ridge = 0.25),
            )
            b = 1.5 / (1 + scale^2 + solver.ridge / n)
            q = only(fit(s, solver).equations)
            @test q.rank == 2 && q.condition == Inf && q.stop === :rank_deficient
            @test q.coefficients ≈ [0.25, b, b * scale] rtol = 0 atol = 2.0e-12
            subset = only(fit(plan, solver).equations)
            @test subset.rank == 1
            @test subset.coefficients ≈ [b * scale, b] rtol = 0 atol = 2.0e-12
        end
        @test_throws EstimationError fit(s, FROLS(max_terms = 3, forced = 1:3))
        @test s.factors == saved
    end

    # A translated or rescaled copy need not remain bit-identical during
    # rotations. Reduce first to the independent columns 1 and x, then use
    # the analytic minimum-norm solution in the larger dictionary.
    rng = MersenneTwister(78)
    z = randn(rng, n)
    response = z .+ 0.1 .* randn(rng, n)
    for (offset, scale) in ((0.0, 3.0), (1.0, 1.0), (0.2, 0.1)), decay in (1.0, 0.999)
        input = permutedims(hcat(z, offset .+ scale .* z))
        d = Experiment(response, input, 1.0)
        s = OnlineQR(spec, d; forgetting = decay)
        push!(s, d)
        w = decay .^ (((n - 1):-1:0) ./ 2)
        a, b = (w .* [ones(n) z]) \ (w .* response)
        c = (offset * a + scale * b) / (1 + offset^2 + scale^2)
        q = only(fit(s).equations)
        @test q.rank == 2 && q.stop === :rank_deficient
        @test q.coefficients ≈ [a - offset * c, b - scale * c, c] rtol = 0 atol = 2.0e-12
    end

    # A small independent excitation must survive. Its inverse amplifies
    # roundoff, so check the coefficients and the better-conditioned signal.
    u = x .+ 2.0^-16 .* e
    d = Experiment(0.25 .+ 0.5x .+ u, permutedims(hcat(x, u)), 1.0)
    s = OnlineQR(spec, d)
    push!(s, d)
    q = only(fit(s).equations)
    @test q.rank == 3 && isfinite(q.condition)
    @test q.coefficients ≈ [0.25, 0.5, 1.0] rtol = 0 atol = 1.0e-8
    @test norm([ones(n) x u] * q.coefficients - vec(d.y), Inf) < 2.0e-12
end

@testset "Compressed objectives with several dependent inputs" begin
    rng = MersenneTwister(201)
    n = 8192
    Z = hcat(ones(n), randn(rng, n, 5))
    H = hcat(Matrix{Float64}(I, 6, 6), randn(rng, 6, 4))
    X = Z * H
    y = Z * randn(rng, 6) .+ 0.05 .* randn(rng, n)
    d = Experiment(y, permutedims(X[:, 2:end]), 1.0)
    spec = NARX([constant(); [U(0, i) for i in 1:9]]; contemporaneous = 1:9)
    cols = [7, 3, 1, 6, 9]
    support = NARX(only(spec.terms)[cols]; contemporaneous = 1:9)
    for decay in (1.0, 0.999)
        s = OnlineQR(spec, d; forgetting = decay)
        push!(s, d)
        w = decay .^ (((n - 1):-1:0) ./ 2)
        # Solve on independent columns first. H has full row rank, so its
        # minimum-norm backsolve lifts the solution to all ten regressors.
        b = H \ ((w .* Z) \ (w .* y))
        q = only(fit(s).equations)
        @test q.rank == 6
        @test q.coefficients ≈ b rtol = 0 atol = 2.0e-12
        sub = only(fit(s, support).equations)
        @test sub.rank == 5
        @test sub.coefficients ≈ (w .* X[:, cols]) \ (w .* y) rtol = 0 atol = 2.0e-12
        # Only the upper triangle belongs to the augmented least-squares objective.
        A = w .* [X y]
        R = UpperTriangular(only(s.factors))
        @test R' * R ≈ A' * A rtol = 2.0e-12 atol = 0
    end
end

@testset "Failed samples leave the online fit and next update intact" begin
    d = Experiment(zeros(2, 1), zeros(2, 1), 1.0)
    spec = NARX(
        [[constant(), U(1), Y(2)], [constant(), basis(:root, sqrt, U(0, 2))]];
        contemporaneous = [2]
    )
    state() = OnlineQR(spec, d; forgetting = 0.91, on_gap = :reset)
    s, clean = state(), state()
    sample!(a, k) = push!(a, [sin(k), cos(k)], [sin(k / 2), abs(cos(k / 2))]; timestamp = k)
    stamp(a) = (a.nrows, a.seen, a.gaps, a.slot, a.t0, a.last_time)
    for k in [1:12;20:28]
        if k == 12 || k == 21 || k == 28
            before, factors = stamp(s), deepcopy(s.factors)
            @test_throws ArgumentError push!(s, [1.0, 2.0], [3.0, 4.0]; timestamp = k - 1)
            @test_throws DimensionMismatch push!(s, [1.0, 2.0], [3.0]; timestamp = k)
            @test_throws ArgumentError push!(s, [1.0, 2.0], [3.0, Inf]; timestamp = k + 20)
            @test_throws ArgumentError push!(s, [1.0, 2.0], [3.0, 4.0])
            if k != 21
                # Equation one has already updated its scratch factor.
                @test_throws EstimationError push!(s, [1.0, 2.0], [3.0, -4.0]; timestamp = k)
            end
            @test stamp(s) == before
            @test s.factors == factors
        end
        sample!(s, k)
        sample!(clean, k)
        @test stamp(s) == stamp(clean)
        @test s.factors == clean.factors
    end
    @test s.gaps == 1 && s.nrows == 17

    # The norm of two individually finite observations can overflow.
    law = NARX([[constant()], [U(0)]]; contemporaneous = [1])
    a = OnlineQR(law, Experiment(zeros(2, 1), [0.0], 1.0))
    push!(a, [1.0, 1.0], floatmax(Float64); timestamp = 1)
    saved = deepcopy(a.factors)
    @test_throws EstimationError push!(a, [3.0, 2.0], floatmax(Float64); timestamp = 2)
    @test a.nrows == 1 && a.last_time == 1 && a.factors == saved
    push!(a, [5.0, 3.0], 0.0; timestamp = 2)
    @test a.nrows == 2
    @test only(first(fit(a).equations).coefficients) ≈ 3.0

    # The norm of two least-positive inputs cannot represent their rotation.
    # Reject the update before the computed gain silently changes.
    tiny = nextfloat(0.0)
    a = OnlineQR(law, Experiment(zeros(2, 1), [0.0], 1.0))
    push!(a, [1.0, 2tiny], tiny; timestamp = 1)
    saved = deepcopy(a.factors)
    failure = try
        push!(a, [3.0, 2tiny], tiny; timestamp = 2)
        nothing
    catch err
        err
    end
    @test failure isa EstimationError && failure.reason === :underflow
    @test a.nrows == 1 && a.last_time == 1 && a.factors == saved
    push!(a, [5.0, 2.0], 1.0; timestamp = 2)
    @test only(last(fit(a).equations).coefficients) ≈ 2.0
end

@testset "Online direct fit with out-of-order receipts and a common output prefix" begin
    rng = MersenneTwister(731)
    n = 384
    grid = collect(1:n)
    acquired = collect(1:3:n)
    arrival = acquired .+ repeat([0, 5, 0, 1], length(acquired) ÷ 4)
    sensor = randn(rng, length(acquired))
    sensor[[22, 45, 46, 74, 95]] .= NaN
    held = align_input(grid, acquired, sensor; received_at = arrival, max_age = 4)
    # Independent brute-force receipt audit, including stale and invalid intervals.
    for t in grid
        i = findlast(<=(t), arrival)
        @test held.source[t] == i
        expected = t - acquired[i] > 4 ? :stale : isfinite(sensor[i]) ? :ok : :invalid
        @test held.status[t] === expected
        @test isequal(held.values[t], expected === :ok ? sensor[i] : missing)
    end
    @test issetequal(held.status, [:ok, :invalid, :stale])
    valid = held.status .== :ok
    y = randn(rng, 2, n)
    u = permutedims(hcat(randn(rng, n), coalesce.(held.values, NaN)))
    # Each sensor can arrive ahead of its own previous packet. Training
    # waits for every label up to the common contiguous prefix.
    receipt = max.(grid .+ mod.(3grid, 5), grid .+ mod.(grid, 3))
    template = Experiment(zeros(2, 1), zeros(2, 1), 1.0)
    spec = NARX(
        [
            [constant(), U(1), U(1, 2)^2, Y(3, 2)],
            [constant(), Y(4) * U(2), U(2, 2)],
        ]
    )
    horizon = 3
    decay = 0.985
    s = OnlineQR(spec, template; horizon, forgetting = decay, on_gap = :reset)
    @test s.warmup == 6
    # Construct raw rows by origin, independently of the model's lag shifter.
    x1(t) = [1.0, u[1, t], u[2, t]^2, y[2, t - 2]]
    x2(t) = [1.0, y[1, t - 3] * u[1, t - 1], u[2, t - 1]]
    eligible = [k for k in 7:n if all(valid[(k - 6):k])]
    delivered = issued = unavailable = 0
    for t in 1:(n + 4)
        while delivered < n && receipt[delivered + 1] <= t
            delivered += 1
            valid[delivered] || continue
            push!(s, view(y, :, delivered), view(u, :, delivered); timestamp = delivered)
        end
        @test delivered == something(findfirst(>(t), receipt), n + 1) - 1
        m = count(<=(delivered), eligible)
        @test s.nrows == m
        if (t % 7 != 0 && t != n + 4) || m < 20
            continue
        end
        model = fit(s)
        w = decay .^ (((m - 1):-1:0) ./ 2)
        targets = eligible[1:m]
        beta = map(enumerate((x1, x2))) do (channel, features)
            X = reduce(hcat, features.(targets .- horizon))'
            b = (w .* X) \ (w .* y[channel, targets])
            @test model.model.equations[channel].coefficients ≈ b rtol = 0 atol = 2.0e-12
            b
        end
        t <= n && all(valid[(t - 3):t]) || continue
        age = t - delivered
        pred = forecast(model, y[:, (t - 3):delivered], u[:, (t - 3):t]; output_age = age)
        @test pred.target - pred.origin == horizon
        if age <= 2
            issued += 1
            @test pred.status === :ok
            @test pred.values ≈ [dot(x1(t), beta[1]), dot(x2(t), beta[2])] rtol = 0 atol = 2.0e-12
        else
            unavailable += 1
            @test pred.status === :unavailable && pred.reason === :output_not_delivered
            @test all(isnan, pred.values)
        end
    end
    @test delivered == n && s.nrows == length(eligible)
    @test s.gaps == count(diff(Int.(valid)) .== 1) > 0
    @test issued > 0 && unavailable > 0
end

@testset "A value outside the domain of a term" begin
    y, u = 1 .+ 0.1 .* (1:10), [1.0, 2, 3, -1, 2, 3, 4, 2, 3, 2]
    state = OnlineQR(NARX([constant(), basis(:log_level, log, U(1))]), Experiment(y, u, 1.0))
    foreach(k -> push!(state, y[k], u[k]), 1:4)
    for k in 5:7
        err = try
            push!(state, y[k], u[k]); nothing
        catch e
            e
        end
        @test err isa EstimationError && err.reason == :undefined_term
        @test occursin("reset_history!", err.message)
    end
    @test state.nrows == 3
    reset_history!(state)
    foreach(k -> push!(state, y[k], u[k]), 5:10)
    @test state.nrows == 8
end
