using Test, LinearAlgebra, NonlinearIdentification, Random

# Exact least squares for a full-rank design, from the stored bits.
function exact_fit(X, y)
    A, b = Rational{BigInt}.(X), Rational{BigInt}.(y)
    return A * ((A'A) \ (A'b))
end
lastmodel(m) = m isa DirectModel ? m.model : m
only_equation(m) = only(lastmodel(m).equations)

# One valve law, y[k] = 0.6 y[k-1] + a cubic in a supply pressure around 2 bar.
function pressure_record(T, unit; n = 240, id = "valve")
    bar = [2 + 0.8sin(0.37k) + 0.5cos(0.11k^2) for k in 1:n]
    y = zeros(n)
    for k in 2:n
        p = bar[k - 1]
        y[k] = 0.6y[k - 1] + 0.3p - 0.12p^2 + 0.02p^3 + 1.0e-3sin(3.1k^2)
    end
    return Experiment(T.(y), T.(bar .* unit), 0.1; id)
end
cubic = NARX([constant(), Y(1), U(1), U(1)^2, U(1)^3])
square = NARX([constant(), Y(1), U(1), U(1)^2])

@testset "The unit of a channel does not decide which terms are kept" begin
    for (T, spec, units, tol) in (
            (Float64, cubic, (1.0, 1.0e2, 1.0e5, 1.0e8), 1.0e-9),
            (Float32, square, (1.0, 1.0e3), 1.0e-4),
        )
        for unit in units
            d = pressure_record(T, unit)
            D = designmatrix(spec, d)
            reference = exact_fit(D.X, D.y)
            rms = norm(D.y) / sqrt(length(D.y))
            online = OnlineQR(spec, d)
            push!(online, d)
            fits = Any[fit(spec, d, LeastSquares(; method)) for method in (:auto, :qr, :svd)]
            append!(fits, [fit(spec, d, LeastSquares(); blockrows) for blockrows in (16, 64)])
            push!(fits, fit(online), fitdirect(spec, d, LeastSquares(); horizon = 1))
            for m in fits
                eq = only_equation(m)
                @test eq.rank == length(eq.terms)
                @test eq.stop === :fixed
                @test isfinite(eq.condition)
                values = Float64.(D.X) * Float64.(eq.coefficients)
                @test maximum(abs, values - Float64.(reference)) <= tol * rms
            end
        end
    end
end

@testset "Model comparison picks the same candidate in every unit" begin
    chosen = map((1.0, 1.0e2, 1.0e5, 1.0e8)) do unit
        ds = [pressure_record(Float64, unit; n = 120 + k, id = "run$k") for k in 1:3]
        candidates = (affine = NARX([constant(), Y(1), U(1)]), cubic = cubic)
        compare_direct(candidates, ds; horizon = 1).chosen
    end
    @test allequal(chosen) && first(chosen) === :cubic
end

@testset "Aliases keep the fit in every unit and the split in similar ones" begin
    n = 120
    x = [sin(0.7k) + 0.3cos(0.05k^2) for k in 1:n]
    z = [cos(1.3k) for k in 1:n]
    y = 1.5x + 0.25z
    spec = NARX([U(0, 1), U(0, 2), U(0, 3)]; contemporaneous = 1:3)
    # The second column repeats the first at another scale. The third is
    # independent but tiny or huge in its unit.
    for ratio in (3.0, -0.5, 1.0e3, 2.0^20, 1.0e-7), unit in (1.0, 1.0e-6, 1.0e-12, 1.0e-18, 1.0e12, 1.0e-150)
        X = [x ratio * x unit * z]
        d = Experiment(y, permutedims(X), 1.0)
        online = OnlineQR(spec, d)
        push!(online, d)
        for m in (fit(spec, d), fit(spec, d, LeastSquares(method = :qr)), fit(spec, d; blockrows = 17), fit(online))
            eq = only_equation(m)
            @test eq.rank == 2 && eq.stop === :rank_deficient && eq.condition == Inf
            @test eq.coefficients[3] ≈ 0.25 / unit rtol = 1.0e-12
            @test maximum(abs, X * eq.coefficients - y) <= 1.0e-13
            # Least norm in physical units: b1 and b2 share the gain as 1 to
            # ratio. Rounding fixes that split only if the units are similar.
            if unit == 1 && abs(ratio) in (0.5, 3.0)
                @test eq.coefficients ≈ [1.5 / (1 + ratio^2), 1.5ratio / (1 + ratio^2), 0.25] rtol = 1.0e-13
            end
        end
    end
    # A term that never moves must not disturb the others.
    d = Experiment(y, permutedims([x zeros(n) 1.0e-18z]), 1.0)
    @test only_equation(fit(spec, d)).coefficients ≈ [1.5, 0.0, 0.25e18] rtol = 1.0e-12
end

# Penalized objective at c over its minimum, both in extended precision.
function ridge_excess(D, c, ridge, free)
    X, y, b = BigFloat.(D.X), BigFloat.(D.y), BigFloat.(c)
    P = Diagonal([j == free ? big(0.0) : big(ridge) for j in axes(X, 2)])
    J(b) = sum(abs2, y - X * b) + dot(b, P * b)
    return Float64(J(b) / J((X'X + P) \ (X'y)) - 1)
end

@testset "A ridge fit reaches the minimum of its objective in every unit" begin
    cubic0 = NARX([Y(1), U(1), U(1)^2, U(1)^3])
    square0 = NARX([Y(1), U(1), U(1)^2])
    for (T, spec, free, units, tol) in (
            (Float64, cubic, 1, (1.0, 1.0e2, 1.0e5, 1.0e8), 1.0e-6), (Float64, cubic0, 0, (1.0, 1.0e5, 1.0e8), 1.0e-6),
            (Float32, cubic, 1, (1.0, 1.0e2, 1.0e5), 1.0e-2), (Float32, square0, 0, (1.0, 1.0e3), 1.0e-2),
        )
        for unit in units, ridge in (1.0e-34, 1.0e-9, 1.0e-2)
            T === Float32 && ridge == 1.0e-34 && continue
            d = pressure_record(T, unit)
            D = designmatrix(spec, d)
            solvers = [LeastSquares(; ridge, method) for method in (:auto, :qr, :svd)]
            online = OnlineQR(spec, d)
            push!(online, d)
            fits = Any[fit(spec, d, solver) for solver in solvers]
            append!(fits, [fit(spec, d, solvers[1]; blockrows) for blockrows in (16, 64)])
            push!(fits, fit(online, solvers[1]), fitdirect(spec, d, solvers[1]; horizon = 1))
            for m in fits
                eq = only_equation(m)
                @test eq.rank == length(eq.terms) && eq.stop === :ridge
                @test !(:rank_deficient in eq.warnings || :rank_ambiguous in eq.warnings)
                @test ridge_excess(D, eq.coefficients, ridge, free) < tol
            end
        end
    end
end

@testset "A ridge comparison picks the same candidate in every unit" begin
    solver = LeastSquares(ridge = 1.0e-6)
    candidates = (affine = (NARX([constant(), Y(1), U(1)]), solver), cubic = (cubic, solver))
    for (T, units) in ((Float64, (1.0, 1.0e5, 1.0e8)), (Float32, (1.0, 1.0e3, 1.0e5)))
        chosen = map(units) do unit
            ds = [pressure_record(T, unit; n = 120 + k, id = "run$k") for k in 1:3]
            compare_direct(candidates, ds; horizon = 1).chosen
        end
        @test all(==(:cubic), chosen)
    end
end

@testset "A ridge does not hide a duplicated channel" begin
    n = 20_000
    x = [sin(0.37k) + 0.5cos(0.011k^2) for k in 1:n]
    y = [0.8sin(0.37k) + 0.4cos(0.011k^2) + 0.01cos(1.7k) for k in 1:n]
    spec = NARX([U(0, 1), U(0, 2)]; contemporaneous = 1:2)
    for ratio in (1.0, 1 / 1024, 1.0e3), blockrows in (0, 3, 64, 4096)
        d = Experiment(y, permutedims([x ratio * x]), 1.0)
        eq = only_equation(fit(spec, d, LeastSquares(ridge = 1.0e-6); blockrows))
        report = design_report(spec, d; blockrows)
        # ratio*x is rounded unless ratio is a power of two. Either way the
        # second column adds nothing above the cutoff.
        @test eq.rank == report.rank == 1
        @test eq.stop === :rank_deficient && :rank_deficient in eq.warnings
        # The penalty shares the gain as 1 to ratio, whatever the route.
        @test eq.coefficients[2] ≈ ratio * eq.coefficients[1] rtol = 1.0e-6
    end
end

# A ridge objective in extended precision. Return the excess of c over the
# minimum, relative to it, or zero at the rounding level of the response.
function ridge_miss(X, y, c, ridge, free, T)
    penalty = [j == free ? big(0.0) : big(ridge) for j in axes(X, 2)]
    J(b) = sum(abs2, y - X * b) + sum(penalty .* abs2.(b))
    best = J((X'X + Diagonal(penalty)) \ (X'y))
    excess = J(BigFloat.(c)) - best
    return excess <= 1.0e4 * (eps(T) * norm(y))^2 ? 0.0 : Float64(excess / best)
end
function every_route(spec, d, ridge)
    solver(method) = LeastSquares(; ridge, method)
    online = OnlineQR(spec, d)
    push!(online, d)
    fits = Any[fit(spec, d, solver(method)) for method in (:auto, :qr, :svd)]
    append!(fits, [fit(spec, d, solver(method); blockrows) for (method, blockrows) in ((:auto, 1), (:auto, 9), (:svd, 9))])
    push!(fits, fit(online, solver(:auto)))
    return only_equation.(fits)
end
# A pressure in Pa, the same pressure from a second channel and a flow in m3/s.
function doubled_pressure(T, second; n = 120)
    p = [2.0e5 + 4.0e4sin(0.05k) + 1.5e4cos(0.9k^2) for k in 1:n]
    q = [1.2e-4 + 3.0e-5sin(0.21k) + 1.0e-5cos(1.7k^2) for k in 1:n]
    y = [1 + 1.5e-5p[k] + 8.0e3q[k] + 0.02sin(3.1k^2) for k in 1:n]
    return Experiment(T.(y), permutedims([T.(p) T.(second.(T.(p))) T.(q)]), 0.1)
end

@testset "A duplicated channel leaves the ridge fit at its minimum in every unit" begin
    # Powers of two keep the copy exact.
    linear = NARX([constant(), U(0, 1), U(0, 2), U(0, 3)]; contemporaneous = 1:3)
    cubed = NARX([constant(), U(0, 1), U(0, 1)^2, U(0, 1)^3, U(0, 2)^3, U(0, 3)]; contemporaneous = 1:3)
    bare = NARX([U(0, 1), U(0, 2), U(0, 3)]; contemporaneous = 1:3)
    for (T, tol) in ((Float64, 1.0e-6), (Float32, 1.0e-2)), (spec, free) in ((linear, 1), (cubed, 1), (bare, 0)),
            ratio in (1.0, 2.0^-10, -128.0), ridge in (1.0e-10, 1.0e-6, 1.0e-4, 1.0e-2, 1.0)
        d = doubled_pressure(T, p -> ratio * p)
        D = designmatrix(spec, d)
        X, y = BigFloat.(D.X), BigFloat.(D.y)
        eqs = every_route(spec, d, ridge)
        @test all(eq -> eq.rank == length(eq.terms) - 1 && :rank_deficient in eq.warnings, eqs)
        @test maximum(ridge_miss(X, y, eq.coefficients, ridge, free, T) for eq in eqs) < tol
        # The objective is strictly convex, so equal objectives mean equal fits.
        # Check them on their own as well.
        values = [X * BigFloat.(eq.coefficients) for eq in eqs]
        spread = maximum(sum(abs2, v - first(values)) for v in values)
        @test spread <= max(4tol * sum(abs2, y - first(values)), 4.0e4 * (eps(T) * norm(y))^2)
    end
end

@testset "A ridge fit of a nearly duplicated channel drops only the difference" begin
    # The copy is rounded, or differs below the cutoff. The data cannot tell
    # the two apart, so the reference has their difference removed exactly.
    spec = NARX([constant(), U(0, 1), U(0, 2), U(0, 3)]; contemporaneous = 1:3)
    for (T, tol) in ((Float64, 1.0e-6), (Float32, 1.0e-2)), ridge in (1.0e-6, 1.0e-4, 1.0e-2, 1.0),
            second in (p -> p / 1000, p -> 7p, p -> p * (1 + eps(T) * sin(p) / 4))
        d = doubled_pressure(T, second)
        D = designmatrix(spec, d)
        X, y = BigFloat.(D.X), BigFloat.(D.y)
        pair = X[:, 2:3]
        len = [norm(c) for c in eachcol(pair)]
        unit = pair ./ transpose(len)
        s = sign(dot(unit[:, 1], unit[:, 2]))
        common = (unit[:, 1] + s * unit[:, 2]) / 2
        X[:, 2:3] = [common s * common] .* transpose(len)
        eqs = every_route(spec, d, ridge)
        for eq in eqs[1:6]
            @test eq.rank == 3 && :rank_deficient in eq.warnings
            @test ridge_miss(X, y, eq.coefficients, ridge, 1, T) < tol
        end
        # The online factor is in Float64. It can resolve Float32 rounding, and
        # then the difference stays in the fit.
        @test eqs[7].rank == 3 || T === Float32
        A = eqs[7].rank == 3 ? X : BigFloat.(D.X)
        @test ridge_miss(A, y, eqs[7].coefficients, ridge, 1, T) < tol
    end
end

# X without the direction in which `columns`, scaled to unit length, are closest to
# dependent. Inverse iteration in extended precision gives it.
function without_smallest(X, columns)
    len = [norm(c) for c in eachcol(X)]
    Y = X ./ transpose(len)
    Z = Y[:, columns]
    v = ones(BigFloat, length(columns))
    for _ in 1:20
        v = (Z'Z) \ v
        v /= norm(v)
    end
    Y[:, columns] -= (Z * v) * v'
    return Y .* transpose(len)
end
# Coefficients are stored in T. Contributions far above the response cancel, and
# then rounding them alone moves the objective by about (eps*norm(contributions))^2.
function removed_miss(d, spec, eq, ridge, T, columns; allowance = 1)
    D = designmatrix(spec, d)
    X, y = BigFloat.(D.X), BigFloat.(D.y)
    A = without_smallest(X, columns)
    J(b) = sum(abs2, y - A * b) + ridge * sum(abs2, b)
    best = J((A'A + big(ridge) * I) \ (A'y))
    b = BigFloat.(eq.coefficients)
    stored = eps(T) * norm(b .* [norm(c) for c in eachcol(X)])
    excess = J(b) - best
    return excess <= allowance * stored^2 ? 0.0 : Float64(excess / best)
end

@testset "A weak direction next to a copy stays in the ridge fit" begin
    # b differs from x by about 1.4 times the cutoff, the copy by rounding only.
    n = 60
    spec = NARX([U(0, 1), U(0, 2), U(0, 3)]; contemporaneous = 1:3)
    for (T, tol) in ((Float64, 1.0e-6), (Float32, 1.0e-2)), wiggle in (1, 4), ridge in (1.0e-16, 1.0e-12, 1.0e-10), ratio in (1.0, 2.0^-10)
        x = T[2 + sin(0.37k) for k in 1:n]
        copied = T(ratio) .* (x .+ T[wiggle * eps(T) * (-1)^k for k in 1:n])
        b = x .+ T[84eps(T) * cos(k^2) for k in 1:n]
        y = T[cos(k^2) + 1.0e-4sin(3.1k^2) for k in 1:n]
        d = Experiment(y, permutedims([x copied b]), 1.0)
        for eq in every_route(spec, d, ridge)
            eq.rank == 2 || continue
            @test removed_miss(d, spec, eq, ridge, T, 1:3) < tol
        end
    end
end

@testset "What a dropped direction adds to the residual is not fitted again" begin
    # Forty terms put the cutoff at 40 eps. The copy differs by less, in the direction
    # of a regressor in a smaller unit. The direction to drop lies on the first three
    # columns, whose penalty is lightest. The response needs contributions a thousand
    # times its size, so the difference is far above the rounding of coefficients.
    # That rounding alone costs less than 1 %, so it gets no allowance here.
    n, p = 160, 40
    T = Float32
    x = [1.5 + sin(0.37k) for k in 1:n]
    others = [cos((0.05 + 0.075j) * k + j) for k in 1:n, j in 1:(p - 3)]
    v = [cos(1.3k^2) for k in 1:n]
    copied = (x + 30eps(T) * norm(x) / norm(others[:, 1]) * others[:, 1]) / 4
    X = [x copied x + 1.0e-3v others / 1024]
    y = [v[k] + 0.1others[k, 1] + 1.0e-3sin(3.1k^2) for k in 1:n]
    d = Experiment(T.(y), permutedims(T.(X)), 1.0)
    spec = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
    for ridge in (1.0e-12, 1.0e-10), eq in every_route(spec, d, ridge)[1:6]
        @test eq.rank == p - 1
        @test removed_miss(d, spec, eq, ridge, T, 1:3; allowance = 0) < 1.0e-2
    end
end

@testset "A copy in a far smaller unit takes no part in the ridge fit" begin
    # The penalty on the copy is up to 1e120 times that on the original, so any
    # rounding left on it would dominate the objective.
    n = 60
    spec = NARX([U(0, j) for j in 1:4]; contemporaneous = 1:4)
    for power in (20, 60, 150), (flip, ridge) in ((1, 1.0e-6), (1, 1.0e8), (-1, 1.0))
        x, v, q = ([cos(f * k^2 + f) for k in 1:n] for f in (1.3, 0.7, 2.1))
        big1 = 2.0^(flip * power)
        d = Experiment(1.5x - v + 0.5q + [0.1sin(3.1k^2) for k in 1:n], permutedims([big1 * x v / big1 q x / big1]), 1.0)
        D = designmatrix(spec, d)
        for eq in every_route(spec, d, ridge)
            @test eq.rank == 3
            @test setprecision(() -> ridge_miss(BigFloat.(D.X), BigFloat.(D.y), eq.coefficients, ridge, 0, Float64), 1024) < 1.0e-6
        end
    end
end

# An input that never moves, such as a heater that is off, next to channels in Pa, K, V
# and W. It explains nothing, so every route has to drop it, give it a coefficient of
# exactly zero and leave the others as they are without it.
@testset "An idle input beside channels in large units" begin
    units = (1.0e5, 300.0, 5.0, 1.0e3)
    function idle_record(T, seed, live, pos, n = 200)
        rng = Xoshiro(seed)
        X = zeros(n, live + 1)
        for (k, j) in enumerate(setdiff(1:(live + 1), pos))
            X[:, j] = units[k] .* (1 .+ 0.3 .* randn(rng, n))
        end
        T.(X), T.(sum(X[:, j] ./ maximum(X[:, j]) for j in setdiff(1:(live + 1), pos)) .+ 0.05 .* randn(rng, n))
    end
    inputs(p, free) = NARX(free ? [constant();[U(0, j) for j in 1:p]] : [U(0, j) for j in 1:p]; contemporaneous = 1:p)
    for T in (Float64, Float32), free in (false, true), live in 1:4, pos in 1:(live + 1), seed in 1:3
        X, y = idle_record(T, 1000live + seed, live, pos)
        keep = setdiff(1:(live + 1), pos)
        d, rest = Experiment(y, permutedims(X), 1.0), Experiment(y, permutedims(X[:, keep]), 1.0)
        for ridge in (0.0, 1.0e-3), (eq, ref) in zip(every_route(inputs(live + 1, free), d, ridge), every_route(inputs(live, free), rest, ridge))
            @test eq.rank == live + free && eq.rank_range == eq.rank:eq.rank
            @test eq.warnings == [:rank_deficient]
            @test eq.coefficients[pos + free] == 0
            others = setdiff(eachindex(eq.coefficients), pos + free)
            @test eq.coefficients[others] ≈ ref.coefficients rtol = (T === Float64 ? 1.0e-9 : 2.0e-3)
        end
    end
    # A product with a factor that stays at zero, and a long stream near one.
    X, y = idle_record(Float64, 1, 4, 2)
    d = Experiment(y, permutedims(X), 1.0)
    spec = NARX([U(0, 1), U(0, 1) * U(0, 2), U(0, 3) * U(0, 2), U(0, 3), U(0, 4), U(0, 5)]; contemporaneous = 1:5)
    for ridge in (0.0, 1.0e-3), eq in every_route(spec, d, ridge)
        @test eq.rank == 4 && eq.coefficients[2:3] == [0, 0]
    end
    for seed in 1:3
        X, y = idle_record(Float64, seed, 3, 2, 100_000)
        d = Experiment(y, permutedims(X ./ [1.0e5 1 300 5]), 1.0)
        o = OnlineQR(inputs(4, false), d)
        push!(o, d)
        for eq in (only(fit(o, LeastSquares()).equations), only(fit(inputs(4, false), d; blockrows = 16).equations))
            @test eq.rank == 3 && eq.coefficients[2] == 0
        end
    end
end

# Stress in Pa, a small strain or flow measured twice or as a sum, and a heater that
# is off. The rounding residue of the heater lay below the range of the data, and the
# fit was refused for underflow.
@testset "A ridge fit with an idle input, a lost direction and units far apart" begin
    for T in (Float32, Float64), kind in (:copy, :sum, :setpoint), seed in 1:20
        rng = Xoshiro(seed)
        gauge(unit) = unit .* (1 .+ 0.3 .* randn(rng, 200))
        a, b, free = gauge(1.0e-5), gauge(1.0e-5), kind != :sum
        live = kind === :copy ? [gauge(1.0e8) a a] : kind === :sum ? [gauge(1.0e8) a b a .+ b] : [gauge(1.0e8) a fill(300.0, 200)]
        L = size(live, 2)
        y = T.(sum(live[:, j] ./ maximum(live[:, j]) for j in 1:L) .+ 0.05 .* randn(rng, 200))
        # One idle input, or two next to each other.
        pos = isodd(seed) ? [mod1(seed, L + 1)] : mod1(seed ÷ 2, L + 1) .+ [0, 1]
        P = L + length(pos)
        full = zeros(200, P)
        full[:, setdiff(1:P, pos)] = live
        spec(p) = NARX(free ? [constant();[U(0, j) for j in 1:p]] : [U(0, j) for j in 1:p]; contemporaneous = 1:p)
        record(X) = Experiment(y, permutedims(T.(X)), 1.0)
        for ridge in (1.0e-3, 1.0), (eq, ref) in zip(every_route(spec(P), record(full), ridge), every_route(spec(L), record(live), ridge))
            @test all(iszero, eq.coefficients[pos .+ free]) && eq.rank == ref.rank
            others = setdiff(eachindex(eq.coefficients), pos .+ free)
            scale = maximum(abs, [free ? ones(200) : zeros(200, 0) live] .* transpose(ref.coefficients))
            @test maximum(abs, [free ? ones(200) : zeros(200, 0) live] * (eq.coefficients[others] - ref.coefficients)) <= (T === Float64 ? 1.0e-9 : 1.0e-3) * scale
        end
    end
end

# A heater that is off beside two channels that were each recorded twice, or beside one.
# The null space mixed the column of zeros with the lost directions, and up to all fits of
# one column order had many times the residual they have without the heater.
@testset "An idle input beside copied channels changes no fitted value" begin
    # Copies in unlike units share the gain by the least norm, also beside an idle input.
    for T in (Float32, Float64), unit in (2.0^-17, 2.0^-40), ridge in (0.0, 1.0e-3), seed in 1:4
        rng = Xoshiro(seed)
        p = 100 .* (1 .+ 0.3 .* randn(rng, 200))
        X, y = T.([p unit .* p]), T.(p ./ 100 .+ 0.02 .* randn(rng, 200))
        spec(p) = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
        alone = every_route(spec(2), Experiment(y, permutedims(X), 1.0), ridge)
        for at in 1:3
            others = setdiff(1:3, at)
            full = zeros(T, 200, 3)
            full[:, others] = X
            for (eq, ref) in zip(every_route(spec(3), Experiment(y, permutedims(full), 1.0), ridge), alone)
                gain = ref.coefficients[1]
                @test eq.coefficients[others] ≈ gain .* [1, unit] rtol = 1.0e-5
                @test eq.coefficients[others[2]] ≈ gain * unit rtol = 1.0e-3
                @test ref.coefficients[2] ≈ gain * unit rtol = 1.0e-3
            end
        end
    end
    # One channel in two units far below one. The penalty system was singular for a fifth of these.
    ridge_fit(y, X, ridge) = only(fit(NARX([U(0, j) for j in axes(X, 2)]; contemporaneous = axes(X, 2)), Experiment(y, permutedims(X), 1.0), LeastSquares(; ridge)).equations)
    for seed in 1:100, ridge in (1.0e-2, 1.0e-9)
        a = 1 .+ 0.3 .* randn(Xoshiro(seed), 40)
        ref = ridge_fit(a, [1.0e-26 .* a 1.0e-37 .* a], ridge)
        e = ridge_fit(a, [1.0e-26 .* a zeros(40) 1.0e-37 .* a zeros(40)], ridge)
        @test iszero(e.coefficients[2]) && iszero(e.coefficients[4])
        @test e.coefficients[[1, 3]] ≈ ref.coefficients rtol = 1.0e-9
    end
    for T in (Float32, Float64), copies in (1, 2), idle in (1, 2), seed in 1:6
        rng = Xoshiro(seed)
        gauge(unit) = unit .* (1 .+ 0.3 .* randn(rng, 200))
        force, strain = gauge(1.0e5), gauge(copies == 2 ? 1.0e-5 : 1.0e-6)
        live = copies == 2 ? [force force strain strain] : [force strain strain]
        y = T.(force ./ maximum(force) .+ strain ./ maximum(strain) .+ 0.02 .* randn(rng, 200))
        L = size(live, 2)
        P = L + idle
        spec(p) = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
        values(eq, X) = Float64.(X) * Float64.(eq.coefficients)
        for order in (1:L, L:-1:1, [2:L;1])
            X = T.(live[:, order])
            alone = Dict(ridge => every_route(spec(L), Experiment(y, permutedims(X), 1.0), ridge) for ridge in (0.0, 1.0e-3))
            for at in 1:P
                pos = mod1.(at:(at + idle - 1), P)
                others = setdiff(1:P, pos)
                full = zeros(T, 200, P)
                full[:, others] = X
                for ridge in (0.0, 1.0e-3), (eq, ref) in zip(every_route(spec(P), Experiment(y, permutedims(full), 1.0), ridge), alone[ridge])
                    @test all(iszero, eq.coefficients[pos]) && eq.rank == ref.rank
                    @test norm(values(eq, full) - values(ref, X)) <= (T === Float64 ? 1.0e-9 : 2.0e-4) * norm(y)
                    iszero(ridge) && @test norm(values(ref, X) - y) <= 0.05norm(y)
                end
            end
        end
    end
end

# Two pressure sensors that nearly agree, beside a displacement in m. The penalty settles
# the weak direction. Single precision in the decomposition found the wrong one, and the
# coefficients were up to twice the right ones.
@testset "Nearly equal sensors beside a channel in another unit" begin
    for unit in (1.0, 1.0e-3, 1.0e-6), agree in (1.0e-4, 1.0e-5), seed in 1:4
        rng = Xoshiro(1_360_000 + seed)
        p1, x = 101325 .* (1 .+ 0.05 .* randn(rng, 500)), 1.0e-4 .* (1 .+ 0.3 .* randn(rng, 500))
        p2 = p1 .* (1 .+ agree .* randn(rng, 500))
        y = 1.0e-5 .* p1 .+ 2.0e3 .* x .+ 0.02 .* randn(rng, 500)
        for T in (Float32, Float64), ridge in (0.0, 1.0e-6, 1.0e-2, 1.0), idle in (0, 2)
            X, b = T.([unit .* p1 unit .* p2 x]), T.(y)
            A = big.(X)
            exact = (A'A + ridge * I) \ (A'big.(b))
            spec = NARX([U(0, j) for j in 1:(3 + idle)]; contemporaneous = 1:(3 + idle))
            eqs = every_route(spec, Experiment(b, permutedims([X zeros(T, 500, idle)]), 1.0), ridge)
            miss = [Float64(norm(A * (eq.coefficients[1:3] - exact)) / norm(b)) for eq in eqs]
            # Large coefficients cancel here, and storing them in T rounds each one.
            stored = Float64(eps(T) * maximum(norm(A[:, j]) * abs(exact[j]) for j in 1:3) / norm(b))
            @test maximum(miss) <= (T === Float32 ? 2stored : 1.0e-10)
        end
    end
end

# Two force sensors that agree to 1 ppm, a strain and heaters that are off. The rank rule
# counts idle columns in its limit. The penalty has to use the same limit, or it settles
# a direction that is not the lost one.
@testset "Idle inputs do not change which direction the penalty settles" begin
    for idle in (0, 1, 2, 8), ridge in (1.0e-8, 1.0e-3), seed in 1:25
        rng = Xoshiro(seed)
        force, strain = 1.0e5 .* (1 .+ 0.3 .* randn(rng, 200)), 1.0e-6 .* (1 .+ 0.3 .* randn(rng, 200))
        X = Float32.([force force .* (1 .+ 1.0e-6 .* randn(rng, 200)) strain zeros(200, idle)])
        y = Float32.(force ./ 1.0e5 .+ 0.05 .* randn(rng, 200))
        spec(p) = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
        fits(X) = every_route(spec(size(X, 2)), Experiment(y, permutedims(X), 1.0), ridge)
        error(eq, X) = norm(Float64.(X) * Float64.(eq.coefficients) - y)
        single = error(first(fits(X[:, [1, 3]])), X[:, [1, 3]])
        @test maximum(eq -> error(eq, X), fits(X)) <= 1.01single
    end
end

# The closeness of the two sensors is drawn around the limit. The pair alone can then lie just
# above it and the whole design just below. Every direction that was lost has to be the pair.
@testset "A pair of sensors on the rank limit is still the lost direction" begin
    residual(X, y, ridge) = begin
        e = only(fit(NARX([U(0, j) for j in axes(X, 2)]; contemporaneous = axes(X, 2)), Experiment(y, permutedims(X), 1.0), LeastSquares(; ridge)).equations)
        norm(Float64.(X) * Float64.(e.coefficients) - y), e.rank
    end
    lost = 0
    for (n, idle, scale, seeds) in ((30, 0, 1.0, 1:800), (200, 1, 1.0, 1:800), (200, 1, 0.0, 1:60)), seed in seeds
        rng = Xoshiro(seed)
        close = iszero(scale) ? 5.0 : (3 + idle) * (0.9 + 0.9rand(rng))
        force = 1.0e5 .* (1 .+ 0.3 .* randn(rng, n))
        twin = force .* (1 .+ close * 2 * eps(Float32) .* randn(rng, n))
        strain = 1.0e-6 .* (1 .+ 0.3 .* randn(rng, n))
        y = Float32.(force ./ 1.0e5 .+ (iszero(scale) ? strain ./ 1.0e-6 : zeros(n)) .+ 0.05 .* randn(rng, n))
        X = Float32.([force twin strain zeros(n, idle)])
        ridge = iszero(scale) ? 1.0e-10 : 1.0e-8
        found, rank = residual(X, y, ridge)
        rank == 2 || continue
        lost += 1
        @test found <= 1.05first(residual(X[:, [1, 3]], y, ridge))
    end
    @test lost > 300
end

# Pressure and temperature that never changed, beside a stress and a strain. The constant
# explains both, so their coefficients are zero. A residue near 1e-99 was taken for a loss.
@testset "A steady channel in a ridge fit with a constant term is no underflow" begin
    for T in (Float32, Float64), idle in 0:1, ridge in (1.0e-9, 1.0e-3, 1.0, 1.0e5), seed in 1:8
        rng = Xoshiro(seed)
        gauge(unit) = unit .* (1 .+ 0.3 .* randn(rng, 100))
        stress, strain = gauge(1.0e8), gauge(1.0e-6)
        X = T.([fill(101325.0, 100) fill(293.15, 100) stress strain zeros(100, idle)])
        order = randperm(rng, size(X, 2))
        y = T.(stress ./ 1.0e8 .+ strain ./ 1.0e-6 .+ 0.02 .* randn(rng, 100))
        spec(p) = NARX([constant();[U(0, j) for j in 1:p]]; contemporaneous = 1:p)
        fits(X) = every_route(spec(size(X, 2)), Experiment(y, permutedims(X), 1.0), ridge)
        values(eq, X) = [ones(100) Float64.(X)] * Float64.(eq.coefficients)
        for (eq, ref) in zip(fits(X[:, order]), fits(X[:, 3:4]))
            @test norm(values(eq, X[:, order]) - values(ref, X[:, 3:4])) <= (T === Float64 ? 1.0e-7 : 1.0e-3) * norm(y)
        end
    end
end

# The gain of the first channel lies below the range of Float64, but half of the response
# needs it. That is a loss, and setting it to zero would hide it.
@testset "A ridge coefficient that the data need is never dropped in silence" begin
    for seed in 1:5
        rng = Xoshiro(seed)
        a, b = 1 .+ 0.3 .* randn(rng, 100), 1 .+ 0.3 .* randn(rng, 100)
        spec = NARX([constant(), U(0, 1), U(0, 2)]; contemporaneous = 1:2)
        d = Experiment(1.0e-20 .* (a .+ b), permutedims([1.0e306 .* a b]), 1.0)
        for rows in (0, 9)
            err = try
                fit(spec, d, LeastSquares(; ridge = 1.0e-3); blockrows = rows); nothing
            catch e
                e
            end
            @test err isa EstimationError && err.reason === :underflow
        end
    end
end

# Two channels that agree to 0.1 or 0.3 %, the second recorded twice. After the correction
# step only the rounding of the stored coefficients is left, half an epsilon in each.
@testset "A blocked Float32 fit beside a copy is as accurate as one without it" begin
    for agree in (3.0e-3, 1.0e-3), seed in 1:6
        rng = Xoshiro(1_370_000 + seed)
        a = 1 .+ 0.3 .* randn(rng, 2000)
        b = a .* (1 .+ agree .* randn(rng, 2000))
        y = Float32.(a .+ 50 .* (b .- a) .+ 0.02 .* randn(rng, 2000))
        X = Float32.([a b b])
        A = big.(X[:, 1:2])
        exact = (A'A) \ (A'big.(y))
        limit = eps(Float32) * maximum(norm(A[:, j]) * abs(exact[j]) for j in 1:2)
        for p in (2, 3), blockrows in (0, 16)
            m = fit(NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p), Experiment(y, permutedims(X[:, 1:p]), 1.0), LeastSquares(); blockrows)
            eq = only(m.equations)
            @test eq.rank == 2 && norm(big.(X[:, 1:p]) * eq.coefficients - A * exact) <= limit
        end
    end
end

# Exact copies of channels in units about 2^70 to 2^95 apart. Float64 was not enough for
# these problems, and the solver threw.
@testset "Exact copies in units far apart reach the minimum" begin
    function copies(seed)
        rng = Xoshiro(seed); p = rand(rng, 3:7); k = rand(rng, 1:min(3, p - 1)); n = rand(rng, 8:70); s = rand(rng, 70:95)
        from = [j <= p - k ? j : rand(rng, 1:(p - k)) for j in 1:p]
        e = rand(rng, 0:s, p); e[1], e[p] = rand(rng, Bool) ? (0, s) : (s, 0)
        unit = 2.0 .^ (e .- s ÷ 2)
        X = (randn(rng, n, p) .+ rand(rng, (0.0, 2.0, 50.0)))[:, from]
        y = X * randn(rng, p) .+ 0.1 .* randn(rng, n)
        X .* unit', y, 10.0^(16rand(rng) - 10) * rand(rng, (1.0, minimum(abs2, unit), maximum(abs2, unit)))
    end
    for seed in [941;1591;2788;1:40]
        X, y, ridge = copies(seed)
        p = size(X, 2)
        spec, d = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p), Experiment(y, permutedims(X), 1.0)
        for eq in every_route(spec, d, ridge)
            @test setprecision(() -> ridge_miss(big.(X), big.(y), eq.coefficients, ridge, 0, Float64), 1536) < 1.0e-6
        end
    end
end

@testset "Ridge with one column of zeros, and with units far apart" begin
    y = [1.0, 2, 3, 4, 5, 6, 7, 8]
    for T in (Float32, Float64), method in (:auto, :qr, :svd), blockrows in (0, 3), weighting in (:rows, :records)
        idle = Experiment(T.(y), zeros(T, 8), 1.0; id = "idle")
        solver = LeastSquares(; ridge = 1.0e-3, method)
        q = only(fit(NARX([U(1)]), idle, solver; blockrows, weighting).equations)
        @test q.coefficients == [0] && q.rank == 0 && :rank_deficient in q.warnings
        # One idle record among others must not end a comparison.
        run = Experiment(T.([0;0.5 .* y[1:7]]), T.(y), 1.0; id = "run")
        @test last(tune([(NARX([U(1)]), solver)], [idle, run]).chosen) === solver
    end
    idle = Experiment(y, zeros(8), 1.0)
    o = OnlineQR(NARX([U(1)]), idle)
    push!(o, idle)
    @test only(only(fit(o, LeastSquares(ridge = 1.0e-3)).equations).coefficients) == 0
    # Copies of a channel in units up to 1e45 apart: the shares follow from the
    # penalty alone, c = unit*s/(sum(unit^2)+ridge/|x|^2) for the slope s.
    rng = Xoshiro(20271399)
    x = randn(rng, 40)
    v = 2 .* x .+ 0.1 .* randn(rng, 40)
    for span in (60, 80, 100, 150), ridge in (1.0e-6, 1.0, 1.0e6)
        units = big(2.0) .^ [span, -span, span ÷ 2]
        X = Float64.(x .* units')
        share = dot(big.(x), big.(v)) .* units ./ (dot(big.(x), big.(x)) * sum(abs2, units) + ridge)
        fitted = share[1] * units[1] + share[2] * units[2] + share[3] * units[3]
        for method in (:auto, :qr, :svd)
            q = only(fit(NARX([U(0, 1), U(0, 2), U(0, 3)]; contemporaneous = [1, 2, 3]), Experiment(v, permutedims(X), 1.0), LeastSquares(; ridge, method)).equations)
            @test dot(big.(q.coefficients), units) ≈ fitted rtol = 1.0e-9
        end
    end
end

include("support/lost_rank.jl")
@testset "Lost rank changes no fitted value of a Float32 record on a high level" begin
    # A thermostat in K and in mK beside a pressure in Pa. The residual without the copy is 0.0005.
    n = 200
    T = [293.15 + 0.03sin(k / 7) + 0.01cos(k / 2.3) for k in 1:n]
    P = [101325 + 200cos(k / 5) for k in 1:n]
    y = zeros(n)
    for k in 2:n
        y[k] = 0.5y[k - 1] + (T[k - 1] - 293.15) / 0.03 + 0.5(P[k - 1] - 101325) / 200
    end
    d = Experiment(Float32.(y), permutedims(Float32.([T 1000T P])), 1.0)
    for lags in 1:2, options in ((;), (; blockrows = 20), (; weighting = :records)), method in (:auto, :qr, :svd)
        spec = NARX([[constant(), Y(1)];[U(l, j) for j in 1:3 for l in 1:lags]])
        eq = only(fit(spec, d, LeastSquares(; method); options...).equations)
        m = designmatrix(spec, d)
        @test :rank_deficient in eq.warnings
        @test LostRank.rms(Float64.(m.y) - Float64.(m.X) * eq.coefficients) < 0.002
    end
    # Random records, against the best solution of the same rank.
    for (T, count_) in ((Float32, 40), (Float64, 4)), kind in eachindex(LostRank.KINDS)
        e = filter(!isnothing, [LostRank.excess(kind, T, seed) for seed in 90001:(90000 + count_)])
        @test length(e) >= 0.6count_
        @test all(r -> maximum(r) < 0.01, e)
    end
    # A temperature that moves by 1e-12 of itself, in two units, in Float64.
    slow = [sin(k / 7) + 0.3cos(k / 2.3) for k in 1:n]
    for spread in (1.0e-11, 1.0e-12, 1.0e-13)
        a = 293.15 .* (1 .+ spread .* slow)
        response = 0.5P .- 0.5 * 101325 .+ (a .- 293.15) ./ (293.15spread)
        spec = NARX([constant();[U(0, j) for j in 1:3]]; contemporaneous = 1:3)
        d = Experiment(response, permutedims([a 1000a P]), 1.0)
        eq = only(fit(spec, d).equations)
        X = [ones(n) a 1000a P]
        best = LostRank.reference(X, response, Float64)
        @test :rank_deficient in eq.warnings
        # In a column that moves by some hundred roundings the last digits of the factorization show, and they depend on the processor.
        isnothing(best) || @test LostRank.rms(big.(response) - big.(X) * eq.coefficients) <= best[2] + 1.0e-2
    end
    # Rounding of the new coefficients counts, even if the step itself moves nothing.
    NI = NonlinearIdentification
    b, V, shifts, lengths = Float32[1, 0], [1.0;0.0;;], [0, 3], [1.0, 1.0]
    @test NI._least_norm(b, V, shifts, lengths, Float64(eps(Float32)), d -> 0.0, 2eps(Float32)) == b
    pair = [1 / sqrt(2);1 / sqrt(2);;]
    c = Float32[1, 1]
    @test NI._least_norm(c, pair, shifts, lengths, Float64(eps(Float32)), d -> 0.0, Inf) != c
    @test NI._least_norm(c, pair, shifts, lengths, Float64(eps(Float32)), d -> 0.0, 0.5eps(Float32)) == c
    @test NI._least_norm(c, pair, shifts, lengths, Float64(eps(Float32)), d -> 1.0, 0.5) == c
end

@testset "Inputs at rest beside long columns change no rank" begin
    # The computed directions hold rounding in the columns of zeros. Beside long columns that would count as a regressor of its own.
    for seed in 5521001:5521060
        rng = Xoshiro(seed); T = rand(rng, (Float32, Float64)); n = rand(rng, 20:200); long = 10.0^rand(rng, 0:(T === Float32 ? 12 : 60))
        live, idle = rand(rng, 1:4), rand(rng, 1:6); x, gap = randn(rng, n), 10.0^(-rand(rng, 1:4)); order = randperm(rng, live + idle)
        u = [reduce(hcat, [long .* (x .+ (i > 1) * gap .* randn(rng, n)) for i in 1:live]) zeros(n, idle)][:, order]; y = T.(randn(rng, n))
        solver = LeastSquares(; ridge = rand(rng, (0.0, 0.0, 1.0e-6, 1.0)), method = rand(rng, (:auto, :qr, :svd)))
        function answer(columns)
            d = Experiment(y, T.(u[:, columns]), 1.0; orientation = :samples)
            only(fit(NARX([constant();[U(1, j) for j in eachindex(columns)]]), d, solver).equations)
        end
        whole = answer(1:(live + idle))
        @test whole.rank == answer(findall(<=(live), order)).rank == live + 1
        @test all(iszero, whole.coefficients[1 .+ findall(>(live), order)])
    end
end
