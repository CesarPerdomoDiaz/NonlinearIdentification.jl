module LinearInferenceTests
using LinearAlgebra, Random, Test, NonlinearIdentification
using NonlinearIdentification: Term

# Construct a completely observed contemporaneous regression with no row loss.
function curve(A, y)
    p = size(A, 2)
    s = NARX([U(0, j) for j in 1:p]; contemporaneous = collect(1:p))
    return s, Experiment(y, permutedims(A), 1.0)
end

# Independent mathematical reference for the stored binary input, never
# the unrounded generating parameters. Only small systems are formed.
function reference(A, y; lags = 0, counts = [length(y)])
    return setprecision(BigFloat, 512) do
        X, b = BigFloat.(A), BigFloat.(y)
        n, p = size(X)
        @assert sum(counts) == n
        gram = X' * X
        inverse = inv(gram)
        P = inverse * X'
        beta = P * b
        e = b - X * beta
        sigma2 = dot(e, e) / (n - p)
        ols = sigma2 * inverse
        # Explicit Bartlett pairs, with no cross-record pairs.
        cov = zeros(BigFloat, p, p)
        offset = 0
        for count in counts
            for i in (offset + 1):(offset + count)
                for j in max(i - lags, offset + 1):min(i + lags, offset + count)
                    w = BigFloat(lags + 1 - abs(i - j)) / (lags + 1)
                    for h in 1:p, k in 1:p
                        cov[h, k] += w * P[h, i] * e[i] * P[k, j] * e[j]
                    end
                end
            end
            offset += count
        end
        (;
            beta, sigma = sqrt(sigma2), ols, ols_se = sqrt.(diag(ols)),
            hac = cov, hac_se = sqrt.(diag(cov)), e,
        )
    end
end

function weak_case(T, k; n = 64, noise = 2.0^-20)
    x = repeat(T[1, 1, -1, -1], n ÷ 4)
    z = repeat(T[1, -1, 1, -1], n ÷ 4)
    w = x .* z
    δ = T(k) * eps(T)
    A = hcat(ones(T, n), x, x .+ δ .* z)
    y = z .+ T(noise) .* w
    # The 2x2 block has normalized eigenvalues with sum 2+δ² and product δ².
    ratio = setprecision(BigFloat, 512) do
        d = BigFloat(δ)
        d / ((2 + d^2 + sqrt(4 + d^4)) / 2)
    end
    return (; A, y, ratio, δ)
end

function ranges()
    axis(a, b) = (fill(a, 8, 1), repeat([b, b / 2], 4))
    balanced(a, b) = (fill(a, 8, 1), repeat([b, -b], 4))
    return (
        moderate = axis(1.0, 1.0), tiny_y = balanced(1.0, 1.0e-200), huge_y = balanced(1.0, 1.0e200),
        both_huge = axis(1.0e308, 1.0e308), large_rhs = axis(1.0e307, 1.0e308),
        large_norm = balanced(1.0e155, 1.0e308), both_tiny = axis(1.0e-310, 1.0e-310),
        large_x = axis(1.0e200, 1.0), tiny_x = axis(1.0e-200, 1.0),
        subnormal_variance = balanced(1.0, 2.0e-161), coefficient_overflow = axis(1.0e-310, 1.0),
    )
end

function ordinary()
    x = [-3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0]
    e = [3.0, -1.0, -2.0, 0.0, 0.0, -2.0, -1.0, 3.0]
    return hcat(ones(8), x), 1 .+ 2x .+ e
end

function failure_reason(f)
    try
        f()
    catch err
        err isa EstimationError || rethrow()
        return err.reason
    end
    return nothing
end

function evaluate(A, y; lags = 0, counts = [length(y)], kwargs...)
    s, d = curve(A, y)
    records = if length(counts) == 1
        [d]
    else
        ends = cumsum(counts)
        [
            Experiment(y[r], permutedims(A[r, :]), 1.0; id = "piece$i")
                for (i, r) in enumerate(((b - k + 1):b for (b, k) in zip(ends, counts)))
        ]
    end
    ref = reference(A, y; lags, counts)
    ols = ols_uncertainty(A, y; kwargs...)
    hac = hac_uncertainty(s, records; lags, kwargs...)
    return (; ref, ols, hac)
end

# Compare marginal errors individually. A matrix norm alone can hide a
# badly computed small entry when variances have very different scales.
function check_fit(f; tol = 2.0e-13)
    (; ref, ols, hac) = f
    @test ols.dof == hac.dof
    @test ols.coefficients == hac.coefficients
    @test isapprox(ols.coefficients, Float64.(ref.beta); rtol = tol, atol = tol)
    @test ols.sigma ≈ Float64(ref.sigma) rtol = tol
    for (r, se, cov) in ((ols, ref.ols_se, ref.ols), (hac, ref.hac_se, ref.hac))
        @test all(isfinite, r.coefficients)
        @test all(isfinite, r.stderr)
        @test all(isfinite, r.covariance)
        @test issymmetric(r.covariance)
        @test all(isapprox.(r.stderr, Float64.(se); rtol = tol))
        @test isapprox(r.covariance, Float64.(cov); rtol = tol)
    end
    return
end

@testset "fixed-design covariance audit" begin
    @testset "OLS, HC0, and explicit within-record Bartlett sums" begin
        A, y = ordinary()
        f = evaluate(A, y)
        check_fit(f)
        @test keys(f.ols) == (:coefficients, :stderr, :covariance, :dof, :sigma)
        @test keys(f.hac) == (
            :coefficients, :stderr, :covariance, :terms, :names, :lags, :nrows, :dof,
            :warmup, :output, :horizon,
        )
        @test f.ols.coefficients ≈ [1.0, 2.0]
        @test f.ols.sigma^2 ≈ 14 / 3
        @test f.ols.covariance ≈ Diagonal([7 / 12, 1 / 6])
        @test f.hac.covariance ≈ Diagonal([7 / 16, 89 / 392])
        # Opposite directions for the two HC0 vs OLS differences.
        @test f.hac.stderr[1] < f.ols.stderr[1]
        @test f.hac.stderr[2] > f.ols.stderr[2]
        alt = A * [1.0, 2.0] + [1.0, -2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        g = evaluate(A, alt)
        check_fit(g)
        @test g.hac.covariance[1, 2] ≈ -3 / 56
        @test abs(g.ols.covariance[1, 2]) < 1.0e-14
        for L in (0, 1, 2, 4)
            split = evaluate(A, y; lags = L, counts = [2, 6])
            check_fit(split)
            whole = evaluate(A, y; lags = L)
            check_fit(whole)
            if L == 0
                @test split.hac.covariance ≈ whole.hac.covariance
            else
                @test !isapprox(split.hac.covariance, whole.hac.covariance)
            end
        end
    end

    @testset "extreme scales and finite output contract" begin
        data = ranges()
        for key in (:moderate, :both_huge, :large_rhs, :large_norm, :both_tiny, :subnormal_variance)
            f = evaluate(data[key]...)
            check_fit(f)
            @test all(>(0), diag(f.ols.covariance))
            @test all(>(0), diag(f.hac.covariance))
        end
        for (key, reason) in (
                (:tiny_y, :underflow), (:huge_y, :overflow), (:large_x, :underflow),
                (:tiny_x, :overflow), (:coefficient_overflow, :overflow),
            )
            A, y = data[key]
            s, d = curve(A, y)
            g = reference(A, y)
            @test all(>(0), g.ols_se) && all(>(0), g.hac_se)
            @test failure_reason(() -> ols_uncertainty(A, y)) == reason
            @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) == reason
        end
        for level in (1.0e-200, 1.0, 1.0e200)
            exact = evaluate(ones(8, 1), fill(level, 8))
            @test all(iszero, exact.ols.stderr)
            @test all(iszero, exact.hac.stderr)
            @test only(exact.ols.coefficients) == level
            @test only(exact.hac.coefficients) == level
        end
        for (k, reason) in ((-1500, :underflow), (1500, :overflow))
            x = ldexp(BigFloat(1), k)
            @test failure_reason(() -> ols_uncertainty(ones(4, 1), [x, -x, x, -x])) == reason
            @test failure_reason(() -> ols_uncertainty(fill(x, 4, 1), [1, -1, 1, -1])) == reason
        end
        f = evaluate(ones(8, 1), zeros(8))
        check_fit(f)
        @test all(iszero, f.ols.stderr) && all(iszero, f.hac.stderr)
        # Reproduce the earlier Bartlett dynamic-range regressions.
        a = 2.4e155
        s, d = curve(ones(16, 1), [a;-a;zeros(14)])
        h = hac_uncertainty(s, d; lags = 15)
        @test only(h.covariance) ≈ Float64((BigFloat(a) / 16)^2 / 8) rtol = 64eps()
        a = 2.0e-160
        s, d = curve(ones(1024, 1), repeat([a, -a], 512))
        h = hac_uncertainty(s, d; lags = 0)
        @test only(h.covariance) == Float64((BigFloat(a) / 32)^2)
        @test only(h.stderr) ≈ a / 32 rtol = 64eps()
        @test_throws ArgumentError ols_uncertainty(ones(8, 2), ones(8))
        @test_throws ArgumentError ols_uncertainty(ones(8, 1), fill(Inf, 8))
        @test_throws ArgumentError ols_uncertainty(ones(8, 1), ones(8); rtol = NaN)
    end

    @testset "hand-constructed shifts, leverage, and one-ulp responses" begin
        A, y = ordinary()
        s = NARX([constant(), U(1)])
        # h=2 consumes the two leading outputs. Final two inputs have no target.
        ds = [
            Experiment([17.0, -19.0, y[rr]...], [A[rr, 2]..., 41.0, -39.0], 1.0; id = "d$i")
                for (i, rr) in enumerate((1:2, 3:8))
        ]
        for L in (0, 1, 4)
            h = hac_uncertainty(s, ds; lags = L, horizon = 2)
            g = reference(A, y; lags = L, counts = [2, 6])
            @test h.nrows == 8 && h.warmup == 2 && h.dof == 6 && h.horizon == 2
            @test h.coefficients ≈ Float64.(g.beta) rtol = 2.0e-13
            @test h.covariance ≈ Float64.(g.hac) rtol = 2.0e-13
        end
        # A saturated row identifies beta exactly in the fitted sample.
        # Its HC0 score is identically zero despite nonzero residual variance.
        x = reshape([1.0;zeros(7)], 8, 1)
        f = evaluate(x, ones(8))
        check_fit(f)
        @test only(f.ols.stderr) == 1
        @test iszero(only(f.hac.stderr))
        for δ in (eps(), 16eps(), 2.0^-30)
            x = ones(8, 1)
            y = repeat([1.0, 1 + δ], 4)
            check_fit(evaluate(x, y))
            @test only(ols_uncertainty(x, y).stderr) ≈ δ / (2sqrt(7)) rtol = 2.0e-13
        end
        z = nextfloat(0.0)
        x = ones(4, 1)
        y = [z, -z, z, -z]
        s0, d0 = curve(x, y)
        @test failure_reason(() -> hac_uncertainty(s0, d0; lags = 0)) == :underflow
        @test failure_reason(() -> ols_uncertainty(x, y)) == :underflow
    end

    @testset "numerical zeros, range loss and unsupported directions" begin
        A, y = ordinary()
        alias = hcat(A, A[:, 2])
        s, d = curve(alias, y)
        @test_throws ArgumentError ols_uncertainty(alias, y)
        @test_throws ArgumentError hac_uncertainty(s, d; lags = 0)
        # Some LAPACK versions resolve an exact zero in the SVD itself.
        # A tiny positive computed singular value must not license inference.
        for f in (
                () -> ols_uncertainty(alias, y; rtol = 0.0),
                () -> hac_uncertainty(s, d; lags = 0, rtol = 0.0),
            )
            err = try
                f()
            catch ex
                ex
            end
            @test err isa ArgumentError || (err isa EstimationError && err.reason === :unsupported)
        end
        # A caller choosing a smaller threshold can still recover an
        # exactly independent direction expressed in much smaller units.
        scaled = hcat(A[:, 1], A[:, 2] .* 1.0e-20)
        check_fit(evaluate(scaled, y; rtol = 0.0))

        # A computed exact zero, a small positive residual and unresolved
        # cancellation are distinct. 1/3 cannot be represented in Float64.
        C = fill(3.0, 8, 1)
        s, d = curve(C, ones(8))
        @test failure_reason(() -> ols_uncertainty(C, ones(8))) == :unsupported
        @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) == :unsupported
        (; A, y) = weak_case(Float64, 129; noise = 0.0)
        s, d = curve(A, y)
        @test failure_reason(() -> ols_uncertainty(A, y)) == :unsupported
        @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) == :unsupported
        (; A, y) = weak_case(Float64, 129; noise = eps())
        check_fit(evaluate(A, y); tol = 2.0e-8)

        # The second column selects one row exactly. A numerically
        # contaminated HC0 score must never be treated as evidence.
        C = hcat([0.0;ones(7)], [1.0;zeros(7)])
        _, y = ordinary()
        s, d = curve(C, y)
        value = try
            hac_uncertainty(s, d; lags = 0).stderr[2]
        catch err
            err isa EstimationError || rethrow()
            err.reason
        end
        @test value === :unsupported || value == 0.0

        # The common binary shift must round-trip every element, including
        # nonzero subnormals. A representable covariance does not imply a
        # representable OLS residual scale.
        mixed = [1.0e308, nextfloat(0.0), zeros(6)...]
        C = ones(8, 1)
        for (X, z) in ((C, mixed), (reshape(mixed, 8, 1), ones(8)))
            s, d = curve(X, z)
            @test failure_reason(() -> ols_uncertainty(X, z)) == :underflow
            @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) == :underflow
        end
        X = fill(1.0e155, 8, 1)
        z = repeat([floatmax(), -floatmax()], 4)
        s, d = curve(X, z)
        @test failure_reason(() -> ols_uncertainty(X, z)) == :overflow
        @test only(hac_uncertainty(s, d; lags = 0).stderr) ≈ Float64(only(reference(X, z).hac_se))
    end

    @testset "Long Float32 records with an intercept and a line" begin
        # The condition number is about 400, far from any rounding limit.
        rng, n = Xoshiro(4401), 100_000
        x = Float32.(20 .+ randn(rng, n))
        z = [0.0f0;0.5f0 .* x[1:(end - 1)]] .+ 0.1f0 .* randn(rng, Float32, n)
        s = NARX([constant(), U(1)])
        single = Experiment(z, x, 1.0)
        double = Experiment(Float64.(z), Float64.(x), 1.0)
        @test only(fit(s, single).equations).rank == 2
        # Closed form for a line, from centered sums.
        u, v = Float64.(x[1:(end - 1)]), Float64.(z[2:end])
        ubar, vbar = sum(u) / length(u), sum(v) / length(v)
        c = u .- ubar
        S = sum(abs2, c)
        slope = dot(c, v) / S
        r = v .- vbar .- slope .* c
        hc0 = [norm(r .* (1 / length(u) .- ubar .* c ./ S)), norm(r .* c) / S]
        for lags in (0, 3)
            h = hac_uncertainty(s, single; lags)
            g = hac_uncertainty(s, double; lags)
            @test h.stderr == g.stderr && h.covariance == g.covariance
            @test h.coefficients == g.coefficients
            lags == 0 && @test h.stderr ≈ hc0 rtol = 1.0e-9
        end
        # An exact alias stays rejected at any length.
        twice = Experiment(z, permutedims([x 2x]), 1.0)
        @test_throws ArgumentError hac_uncertainty(NARX([constant(), U(1, 1), U(1, 2)]), twice; lags = 0)
    end

    @testset "A Float32 design whose weak direction is mostly rounding" begin
        # Two columns that differ by g*z, stored in Float32. Compare with the
        # errors of the design before it was rounded.
        n = 200
        rng = Xoshiro(4431)
        x, z, y = 1 .+ rand(rng, n), randn(rng, n), randn(rng, n)
        for (g, resolved) in ((1.0e-5, true), (1.0e-6, true), (1.0e-7, false), (3.0e-8, false), (1.0e-8, false))
            X = [x x .+ g .* z]
            truth = ols_uncertainty(X, y).stderr
            error_of(f) = maximum(abs.(f.stderr ./ truth .- 1))
            if resolved
                @test error_of(ols_uncertainty(Float32.(X), y)) < 0.01
            else
                # A smaller tolerance still answers, for the stored values.
                @test error_of(ols_uncertainty(Float32.(X), y; rtol = n * eps())) > 0.05
                @test_throws ArgumentError ols_uncertainty(Float32.(X), y)
            end
        end
        # Units are no lack of information. Each of these was refused, though its
        # answer agrees with the design before rounding.
        m = 400
        w = rand(rng, m)
        T, rpm, P = 280 .+ 40w, 1000 .+ 5000w, 9.0e4 .+ 2.0e4w
        for X in (
                [ones(m) T T .^ 2], [ones(m) rpm rpm .^ 2], [ones(m) P P .^ 2], [ones(m) 1.0e-7 .* randn(rng, m)],
                [ones(m) 2.0e7 .+ 1.0e6w], [ones(2000) 1:2000 (1:2000) .^ 2],
            )
            v = randn(rng, size(X, 1))
            @test ols_uncertainty(Float32.(X), v).stderr ≈ ols_uncertainty(X, v).stderr rtol = 1.0e-5
        end
        # Nor does the number of rows bring the units back.
        for rows in (400, 2000, 100_000)
            s = rand(rng, rows)
            pascal, farad, v = 9.0e4 .+ 2.0e4s, 1.0e-11 .* (1 .+ 0.05s), 1 .+ s .+ 0.1randn(rng, rows)
            for (X, units) in (([ones(rows) pascal pascal .^ 2], [1, 1.0e5, 1.0e10]), ([ones(rows) farad], [1, 1.0e-11]))
                a = ols_uncertainty(X, v)
                b = ols_uncertainty(X ./ units', v)
                @test a.stderr .* units ≈ b.stderr rtol = 1.0e-11
                @test maximum(abs.(a.coefficients .* units .- b.coefficients) ./ b.stderr) < 1.0e-8
                @test ols_uncertainty(Float32.(X), v).stderr ≈ a.stderr rtol = 1.0e-4
            end
        end
        # A given tolerance counts on columns of unit length as well.
        pair = [ones(200) 1 .+ 1.0e-3 .* randn(rng, 200)]
        for units in ([1, 1], [1, 1.0e6], [1.0e-9, 1])
            @test ols_uncertainty(pair .* units', y; rtol = 1.0e-4).dof == 198
            @test_throws ArgumentError ols_uncertainty(pair .* units', y; rtol = 1.0e-2)
        end
        # A zero column has no length. The message names it.
        @test occursin(
            "column 2", try
                ols_uncertainty([ones(8) zeros(8)], 1:8); ""
            catch err
                err.msg
            end
        )
        # The same check applies to a matrix with an abstract element type.
        @test_throws ArgumentError ols_uncertainty(Matrix{Real}(Float32.([x x .+ 1.0e-8 .* z])), y)
        P32 = Float32.(P)
        d = Experiment(Float32.(randn(rng, m)), P32, 1.0)
        quadratic = NARX(Term[constant(), U(1), U(1)^2])
        @test hac_uncertainty(quadratic, d; lags = 2).stderr ≈
            hac_uncertainty(quadratic, Experiment(Float64.(d.y), Float64.(d.u), 1.0); lags = 2).stderr rtol = 1.0e-4
        message = try
            ols_uncertainty(Float32.([x x .+ 1.0e-8 .* z]), y); ""
        catch err
            err.msg
        end
        @test occursin("rank-deficient", message) && occursin("Float32", message) && occursin("rtol", message)
        # Integer and Float32 dummies are exact and far from the threshold.
        D = [ones(Int, 8) repeat([0, 1], 4)]
        @test ols_uncertainty(D, 1:8).stderr == ols_uncertainty(Float32.(D), 1:8).stderr
    end

    @testset "weak but estimable columns and public fit / predict" begin
        for k in (5, 7, 127, 129, 1024, 2^20, 2^28)
            (; A, y, ratio, δ) = weak_case(Float64, k)
            s, d = curve(A, y)
            model = fit(s, d)
            eq = only(model.equations)
            @test eq.rank == (ratio > 3eps() ? 3 : 2)
            @test eq.stop == (eq.rank == 3 ? :fixed : :rank_deficient)
            output = predict(model, d)
            @test all(output.valid)
            if ratio <= 64eps()
                @test_throws ArgumentError ols_uncertainty(A, y)
                @test_throws ArgumentError hac_uncertainty(s, d; lags = 0)
                continue
            end
            f = evaluate(A, y)
            check_fit(f; tol = 2.0e-8)
            @test f.ols.stderr[3] ≈ 2.0^-20 / (sqrt(61) * δ) rtol = 2.0e-8
            @test f.hac.stderr[3] ≈ 2.0^-20 / (8 * δ) rtol = 2.0e-8
            if k == 129
                # A numerical replication diagnostic. Identical repeated
                # rows would not justify an inferential sample size of 128.
                A2, y2 = vcat(A, A), vcat(y, y)
                s2, d2 = curve(A2, y2)
                @test only(fit(curve(A2, y2)...).equations).rank == 3
                @test_throws ArgumentError ols_uncertainty(A2, y2)
                @test_throws ArgumentError hac_uncertainty(s2, d2; lags = 0)
                a = [0.0, 1.0, 1.0]
                # A contrast can have tiny variance even when both individual
                # variances are enormous. Compare with (1,x,z) coordinates.
                Z = hcat(A[:, 1:2], (A[:, 3] - A[:, 2]) / δ)
                g = evaluate(Z, y)
                # A nonzero common slope can be smaller than one step at
                # either physical slope. Rounded individual coefficients
                # cannot then encode the correct common slope.
                common = 2.0^-10
                target = y + common * A[:, 2]
                truth = reference(A, target)
                rounded = Float64.(truth.beta)
                @test common == eps(rounded[3]) / 4
                @test rounded[2] + rounded[3] != common
                @test abs(Float64(truth.beta[2] + truth.beta[3]) - common) < 1.0e-100
                stable, record = curve(Z, target)
                pred = predict(fit(stable, record), record)
                @test norm(target - vec(pred.values)) ≈ Float64(norm(truth.e)) rtol = 2.0e-8
                check_fit(evaluate(A, target); tol = 2.0e-8)
                for (V, reparam) in ((f.ref.ols, g.ols), (f.ref.hac, g.hac))
                    gold = Float64(dot(BigFloat.(a), V * BigFloat.(a)))
                    @test reparam.covariance[2, 2] ≈ gold rtol = 2.0e-8
                end
            end
        end
        (; A, y, ratio) = weak_case(Float32, 10)
        s, d = curve(A, y)
        @test only(fit(curve(A, y)...).equations).rank == 3
        @test 64eps() < ratio < 64eps(Float32)
        @test ols_uncertainty(A, y).dof == 61
        @test hac_uncertainty(s, d; lags = 0).stderr ≈ Float64.(reference(A, y).hac_se) rtol = 2.0e-8
        @test_throws ArgumentError hac_uncertainty(s, d; lags = 0, rtol = 64eps(Float32))
        @test_throws ArgumentError ols_uncertainty(A, y; rtol = 64eps(Float32))
        # Below three spacings the stored regressors no longer resolve the
        # direction. The default then agrees with the rank of a fit.
        below = weak_case(Float32, 5)
        @test 64eps() < below.ratio < 3eps(Float32)
        @test only(fit(curve(below.A, below.y)...).equations).rank == 2
        @test_throws ArgumentError hac_uncertainty(curve(below.A, below.y)...; lags = 0)
        check_fit(evaluate(A, y; rtol = 64eps()); tol = 2.0e-8)
    end
end

# Preserve the original rank, input and numerical-range tests above.
# The independent reference uses 512-bit arithmetic and explicit lag pairs.
const NI = NonlinearIdentification

@testset "Bounded certification of ambiguous standard errors" begin
    @testset "Exactly representable interpolants, including zero coefficients" begin
        for n in (8, 20, 64, 100)
            x = Float64.(1:n)
            A = hcat(ones(n), x)
            for c in ([1.0, 0.0], [0.0, 2.0], [1.0, 2.0])
                y = A * c
                s, d = curve(A, y)
                for f in (
                        ols_uncertainty(A, y), hac_uncertainty(s, d; lags = 0),
                        hac_uncertainty(s, d; lags = 2),
                    )
                    @test f.coefficients == c
                    @test all(iszero, f.stderr)
                    @test all(iszero, f.covariance)
                end
                @test iszero(ols_uncertainty(A, y).sigma)
            end
        end
        A = hcat(ones(8), Float64.(1:8))
        for (u, v) in ((600, 600), (-600, -600), (700, -374), (-512, 410))
            X, y = ldexp.(A, u), fill(ldexp(1.0, v), 8)
            s, d = curve(X, y)
            for f in (ols_uncertainty(X, y), hac_uncertainty(s, d; lags = 0))
                @test f.coefficients == [ldexp(1.0, v - u), 0.0]
                @test all(iszero, f.stderr)
            end
        end
        # A nonrepresentable interpolant remains a refusal. Multiplying
        # both operands by the same binary shift cannot change this.
        for k in (-600, 0, 600)
            X, y = fill(ldexp(3.0, k), 8, 1), fill(ldexp(1.0, k), 8)
            s, d = curve(X, y)
            @test failure_reason(() -> ols_uncertainty(X, y)) === :unsupported
            @test failure_reason(() -> hac_uncertainty(s, d; lags = 2)) === :unsupported
        end
        # A weak, exactly interpolated design with dyadic physical slopes.
        weak = weak_case(Float64, 1024; noise = 0.0)
        s, d = curve(weak.A, weak.y)
        for f in (ols_uncertainty(weak.A, weak.y), hac_uncertainty(s, d; lags = 3))
            @test f.coefficients == [0.0, -2.0^42, 2.0^42]
            @test all(iszero, f.stderr)
        end
        for δ in (eps(), 16eps(), 2.0^-30)
            y = ones(8)
            y[5] += δ
            f = evaluate(A, y; lags = 2, counts = [3, 5])
            check_fit(f)
            @test all(>(0), f.ols.stderr) && all(>(0), f.hac.stderr)
        end
    end

    @testset "Near unit leverage versus exact saturation" begin
        # x'y = 0. First leverage 1/(1+8d²) is strictly below one when d>0.
        # HC0 error sqrt(8)*d/(1+8d²) can be far below working epsilon.
        y = [0.0;repeat([1.0, -1.0], 4)]
        for k in (42, 48, 50, 52, 60)
            d = 2.0^-k
            X = reshape([1.0;fill(d, 8)], 9, 1)
            f = evaluate(X, y)
            check_fit(f)
            @test only(f.hac.stderr) ≈ sqrt(8) * d / (1 + 8d^2) rtol = 2.0e-14
            @test only(f.hac.covariance) > 0
            g = evaluate(X, y; lags = 3, counts = [2, 3, 4])
            check_fit(g)
        end
        saturated = reshape([1.0;zeros(8)], 9, 1)
        f = evaluate(saturated, y)
        @test only(f.ols.stderr) == 1
        @test only(f.hac.stderr) == only(f.hac.covariance) == 0
        # The singleton's HC0 error is zero, while other coefficients
        # remain estimable. Change basis before forming a contrast.
        singleton = [1.0;zeros(7)]
        Z = hcat(1 .- singleton, singleton)
        _, b = ordinary()
        T = [1.0 0.0;1.0 1.0]
        for L in (0, 1, 4)
            g = evaluate(Z, b; lags = L, counts = [2, 6])
            h = evaluate(Z * T, b; lags = L, counts = [2, 6])
            check_fit(g)
            check_fit(h)
            @test g.hac.stderr[2] == 0
            @test all(iszero, g.hac.covariance[2, :])
            @test g.hac.stderr[1] > 0
            @test g.hac.coefficients ≈ T * h.hac.coefficients
            @test g.hac.covariance ≈ T * h.hac.covariance * T'
        end
    end

    @testset "Interpolation and singleton leverage after a change of basis" begin
        for (n, k) in ((8, -5), (8, -20), (63, -40))
            t = collect(1.0:n)
            x = mod.(t, 5) .- 2
            w = mod.(t, 3) .- 1
            g = 2.0^k
            # Integer entries and dyadic shifts keep all these
            # transformations exact in the stored design.
            for (A, c, y) in (
                    (hcat(ones(n), x, x .+ g .* w), [1.0, 0.0, 0.0], ones(n)),
                    (hcat(ones(n), 1 .+ g .* w, x), [0.0, 0.0, 1.0], x),
                )
                s, d = curve(A, y)
                for f in (ols_uncertainty(A, y), hac_uncertainty(s, d; lags = 2))
                    @test f.coefficients == c
                    @test all(iszero, f.stderr)
                end
            end
            # In either basis the intercept is y[1]. The first row
            # has unit leverage, so its score vanishes algebraically.
            z = [0.0;ones(n - 1)]
            y = sin.(t)
            B = hcat(ones(n), w, z)
            T = [1.0 0.0 0.0;0.0 1.0 1.0;0.0 0.0 g]
            for L in (0, 2)
                plain = evaluate(B, y; lags = L)
                rotated = evaluate(B * T, y; lags = L)
                @test first(plain.hac.stderr) == first(rotated.hac.stderr) == 0
                @test first(rotated.hac.coefficients) ≈ y[1]
                @test all(iszero, rotated.hac.covariance[1, :])
                @test rotated.hac.covariance[2:3, 2:3] ≈ Float64.(rotated.ref.hac[2:3, 2:3]) rtol = 2.0e-12
            end
        end
    end

    @testset "HC0 row order and a tiny genuine OLS residual" begin
        # The first coefficient in the two-column equation is unchanged
        # by adding any multiple of column two to column one. In column
        # one, a nonbinary small value in the leading row can lose digits
        # in a Householder reflection when the large entry moves.
        n = 4
        for i in (1, 2, n), k in (30, 44, 48)
            d = ldexp(0.7, -k)
            x = fill(d, n)
            x[i] = 1.0
            B = hcat([x;zeros(4)], [zeros(n);ones(4)])
            for a in (0.0, ldexp(1.0, k))
                y = ones(n)
                y[i] = a
                gold = setprecision(BigFloat, 512) do
                    b = BigFloat(d)
                    Float64(sqrt(BigFloat(n * (n - 1))) * b * abs(1 - a * b) / (1 + (n - 1) * b * b)^2)
                end
                s, r = curve(reshape(x, n, 1), y)
                @test only(hac_uncertainty(s, r; lags = 0).stderr) == gold
                for shift in (0.0, 64.0, 2.0^14)
                    Z = B * [1.0 0.0;shift 1.0]
                    s, r = curve(Z, [y;1.0;-1.0;1.0;-1.0])
                    @test first(hac_uncertainty(s, r; lags = 0).stderr) == gold
                end
            end
        end
        # Exact slope 1/3, but a real nonzero residual on a zero-design
        # row. This is not interpolation, even at subnormal variance.
        for i in (1, 2, 9), k in (85, 100, 525)
            X, y = fill(3.0, 9, 1), ones(9)
            X[i] = 0
            y[i] = ldexp(0.7, -k)
            o = ols_uncertainty(X, y)
            @test o.sigma ≈ y[i] / sqrt(8) rtol = 2.0e-14
            @test only(o.stderr) ≈ y[i] / 24 rtol = 2.0e-14
            @test only(o.covariance) > 0
        end
    end

    @testset "Translation, rescaling and range boundaries" begin
        X = reshape([1.0;fill(2.0^-52, 8)], 9, 1)
        y = [0.0;repeat([1.0, -1.0], 4)]
        # The translated responses are exactly representable. The first
        # is large, but residuals and standard errors must be unchanged.
        z = y + 2.0^52 .* vec(X)
        for L in (0, 3)
            f = evaluate(X, y; lags = L, counts = [3, 6])
            for (u, v, sign) in ((0, 0, 1.0), (600, 600, -1.0), (-600, -600, 1.0), (10, 45, -1.0))
                Xu, yv = ldexp.(X, u), sign .* ldexp.(z, v)
                g = evaluate(Xu, yv; lags = L, counts = [3, 6])
                check_fit(g)
                @test only(g.hac.coefficients) ≈ sign * ldexp(1.0, 52 + v - u)
                @test only(g.hac.stderr) ≈ ldexp(only(f.hac.stderr), v - u)
                @test only(g.ols.stderr) ≈ ldexp(only(f.ols.stderr), v - u)
            end
        end
        for k in (-486, 562)
            z = ldexp.(y, k)
            s, d = curve(X, z)
            h = hac_uncertainty(s, d; lags = 0)
            ref = reference(X, z)
            @test only(h.covariance) == Float64(only(ref.hac)) > 0
            @test only(h.stderr) == Float64(only(ref.hac_se))
        end
        for (k, reason) in ((-487, :underflow), (563, :overflow))
            s, d = curve(X, ldexp.(y, k))
            @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) === reason
        end
    end

    @testset "Independent exact-path checks and work limits" begin
        A, y = ordinary()
        for X in (A, A * [1.0 2.0;0.0 1.0], A * Diagonal([2.0^450, 2.0^-450]))
            for L in (0, 1, 4)
                counts = [2, 6]
                ref = reference(X, y; lags = L, counts)
                ols = NI._inference_exact(X, y)
                h = NI._inference_exact(X, y, counts, L)
                @test ols.coefficients == Float64.(ref.beta)
                @test ols.sigma == Float64(ref.sigma)
                @test ols.stderr == Float64.(ref.ols_se)
                @test h.stderr == Float64.(ref.hac_se)
                @test all(isapprox.(h.covariance, Float64.(ref.hac); rtol = 2.0e-14, atol = 1.0e-145))
            end
        end
        # Midpoints go to the even significand. Roots are rounded
        # independently, including around the minimum subnormal.
        b = big(1) << 53
        for (i, want) in ((1, 1.0), (3, nextfloat(1.0, 2)))
            @test NI._inference_round(b + i, b, 0) == want
            @test NI._inference_round((b + i)^2, b^2, 0; root = true) == want
        end
        @test NI._inference_round(big(3), big(2), -1074) == 2 * nextfloat(0.0)
        @test NI._inference_round(big(9), big(4), -1074; root = true) == 2 * nextfloat(0.0)
        # A small one-column problem can spend spare work on wider
        # exponents, up to the covariance rounding boundary.
        for k in (255, 256, 500, 538, 539, 600, 1074)
            X = reshape([1.0;fill(2.0^-k, 8)], 9, 1)
            y = [0.0;repeat([1.0, -1.0], 4)]
            s, d = curve(X, y)
            if k <= 538
                h = hac_uncertainty(s, d; lags = 0)
                ref = reference(X, y)
                @test only(h.covariance) == Float64(only(ref.hac)) > 0
                @test only(h.stderr) == Float64(only(ref.hac_se))
            else
                @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) === :underflow
            end
        end
        # Four singleton indicators leave just the final four residuals
        # to contribute. At p=5 only one 256-bit block fits the budget.
        for k in (255, 256)
            X = hcat([1.0;fill(2.0^-k, 8)], Matrix{Float64}(I, 9, 5)[:, 2:5])
            s, d = curve(X, [0.0;repeat([1.0, -1.0], 4)])
            if k == 255
                @test first(hac_uncertainty(s, d; lags = 0).stderr) ≈ 2.0^(1 - k)
            else
                @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) === :unsupported
            end
        end
        # An apparent zero in working units is insufficient after
        # coefficient restoration or if a product rounded to zero.
        X = fill(2.0^1000, 8, 1)
        for y in (fill(2.0^-74, 8), fill(3.0 * 2.0^-75, 8))
            s, d = curve(X, y)
            if first(y) == 2.0^-74
                for f in (ols_uncertainty(X, y), hac_uncertainty(s, d; lags = 0))
                    @test only(f.coefficients) == nextfloat(0.0)
                    @test iszero(only(f.stderr))
                end
            else
                @test failure_reason(() -> ols_uncertainty(X, y)) === :unsupported
                @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) === :unsupported
            end
        end
        X = reshape([1.0;2.0^-600;zeros(6)], 8, 1)
        y = [2.0^-500;zeros(7)]
        s, d = curve(X, y)
        @test failure_reason(() -> ols_uncertainty(X, y)) === :underflow
        @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) === :underflow
        @test all(iszero, ols_uncertainty(X, vec(X)).stderr)
        # Clear large inputs do not need a large exact solve.
        X = ones(8192, 1)
        @test only(ols_uncertainty(X, ones(8192)).stderr) == 0
        @test only(ols_uncertainty(X, repeat([1.0, 2.0], 4096)).stderr) > 0
        # Structural saturation has a linear-time certificate.
        singleton = reshape([1.0;zeros(8191)], 8192, 1)
        s, d = curve(singleton, ones(8192))
        @test only(hac_uncertainty(s, d; lags = 1).stderr) == 0
        # Size guards run before building any integer matrices.
        for (n, p, counts, L) in (
                (4097, 1, nothing, 0), (10, 9, nothing, 0),
                (257, 8, nothing, 0), (4096, 1, [96;ones(Int, 4000)], 8),
            )
            @test failure_reason(() -> NI._inference_exact(zeros(n, p), ones(n), counts, L)) === :unsupported
        end
        X = reshape([1.0;fill(eps(), 4096)], 4097, 1)
        s, d = curve(X, [0.0;repeat([1.0, -1.0], 2048)])
        @test failure_reason(() -> hac_uncertainty(s, d; lags = 0)) === :unsupported
        @test failure_reason(() -> ols_uncertainty(fill(3.0, 4097, 1), ones(4097))) === :unsupported
    end
end

end # module
