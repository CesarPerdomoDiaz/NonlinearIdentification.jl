# Fits without a ridge that lost rank. Do the fitted values stay those of the data?
# Channels on a high level, copies in another unit, sensors with their mean, totals. The reference is
# the solution of the stored design without the lost directions, from singular values in Float64 for
# Float32 records and in 256 bits for Float64 ones, with coefficients rounded to the record's precision.
#
#   julia --project=. test/support/lost_rank.jl Float32|Float64 FIRST_SEED COUNT
#
# For each kind of record and each route it prints how many fits lost rank, in how many the root mean
# square of the residual is above the reference by more than 0.01 and 0.05 of the deviation of the
# output, and the largest such excess.
module LostRank
    using LinearAlgebra, Random, Printf, NonlinearIdentification

    rms(v) = sqrt(sum(abs2, v) / length(v))
    function slow(rng, n, m)
        v = cumsum(randn(rng, n + m))
        w = [sum(view(v, k:(k + m - 1))) / m for k in 1:n]
        w .-= sum(w) / n
        return w ./ rms(w)
    end
    # Level, deviation and course of a channel with a unit that is in use.
    function channel(rng, n)
        level, spread = rand(rng, ((293.15, 0.03), (293.15, 1.0), (101325.0, 200.0), (1500.0, 30.0), (0.0, 1.0), (0.0, 1.0e-6), (5.0e4, 10.0), (24.0, 0.001)))
        return level .+ spread .* (rand(rng, Bool) ? slow(rng, n, 20) : randn(rng, n))
    end
    const KINDS = ("one temperature in K and mK", "two temperatures and their mean", "mixed channels, one copied", "mixed channels and a total")
    function record(kind, T, seed)
        rng = Xoshiro(seed)
        n = rand(rng, (40, 200, 1000))
        lags = rand(rng, 1:2)
        if kind <= 2
            a = 293.15 .+ rand(rng, (1.0, 0.3, 0.1, 0.03)) .* slow(rng, n, 20)
            b = a .+ slow(rng, n, 30)
            U = kind == 1 ? [a 1000a] : [a b (a .+ b) ./ 2]
            U = [U 101325 .+ 200 .* slow(rng, n, 20)]
            used = kind == 1 ? [1, 3] : [1, 2, 4]
        else
            m = rand(rng, 2:4)
            U = reduce(hcat, [channel(rng, n) for _ in 1:m])
            used = collect(1:m)
            U = [U (kind == 3 ? rand(rng, (1.0e-3, 1.0e-5, 3.7, 1.0e3, 14.5037738)) .* U[:, 1] : U[:, 1] .+ U[:, 2])]
        end
        x = [(U[:, j] .- sum(U[:, j]) / n) ./ rms(U[:, j] .- sum(U[:, j]) / n) for j in used]
        y = zeros(n)
        for k in 2:n
            y[k] = 0.5y[k - 1] + sum(v[k - 1] for v in x) + 0.05randn(rng)
        end
        return NARX([[constant(), Y(1)];[U_ for U_ in (NonlinearIdentification.U(l, j) for j in axes(U, 2) for l in 1:lags)]]), Experiment(T.(y), permutedims(T.(U)), 1.0)
    end

    # Residual of the best solution without the lost directions, and its rank. Missing if the rank is close.
    function reference(X, y, T)
        W = T === Float32 ? Float64 : BigFloat
        A, z = W.(X), W.(y)
        lengths = [norm(c) for c in eachcol(A)]
        any(iszero, lengths) && return nothing
        A ./= transpose(lengths)
        p = size(A, 2)
        # Eigenvectors of the Gram matrix would lose half of the digits. One-sided rotations keep them.
        V = Matrix{W}(I, p, p)
        for _ in 1:60
            worst = zero(W)
            for i in 1:(p - 1), j in (i + 1):p
                a, b, c = dot(view(A, :, i), view(A, :, i)), dot(view(A, :, j), view(A, :, j)), dot(view(A, :, i), view(A, :, j))
                abs(c) <= eps(W) * sqrt(a * b) && continue
                worst = max(worst, abs(c) / sqrt(a * b))
                t = (b - a) / 2c
                t = (t >= 0 ? 1 : -1) / (abs(t) + sqrt(1 + t^2))
                co = 1 / sqrt(1 + t^2)
                for M in (A, V)
                    u, v = M[:, i], M[:, j]
                    M[:, i], M[:, j] = co .* (u .- t .* v), co .* (v .+ t .* u)
                end
            end
            worst <= 4eps(W) && break
        end
        s = [norm(c) for c in eachcol(A)]
        cut = p * eps(T) * maximum(s)
        any(v -> cut / 2 < v < 2cut, s) && return nothing
        kept = findall(>(cut), s)
        b = V[:, kept] * ((transpose(A[:, kept]) * z) ./ s[kept] .^ 2) ./ lengths
        return length(kept), Float64(rms(z - W.(X) * W.(T.(b))))
    end

    const ROUTES = ("dense" => (;), "blocks" => (; blockrows = 20), "records" => (; weighting = :records))
    # Excess of the residual over the reference, by the deviation of the output, for each route.
    function excess(kind, T, seed)
        spec, d = record(kind, T, seed)
        m = designmatrix(spec, d)
        best = reference(m.X, m.y, T)
        (isnothing(best) || best[1] == size(m.X, 2)) && return nothing
        y = Float64.(m.y)
        return map(ROUTES) do (_, options)
            q = only(fit(spec, d; options...).equations)
            :rank_deficient in q.warnings && q.rank == best[1] || return Inf
            W = T === Float32 ? Float64 : BigFloat
            (Float64(rms(W.(m.y) - W.(m.X) * W.(q.coefficients))) - best[2]) / rms(y .- sum(y) / length(y))
        end
    end

    function main(T, first_seed, count_)
        for kind in eachindex(KINDS)
            runs = filter(!isnothing, [excess(kind, T, seed) for seed in first_seed:(first_seed + count_ - 1)])
            for (j, (route, _)) in enumerate(ROUTES)
                e = [r[j] for r in runs]
                isempty(e) && continue
                @printf(
                    "%s, %-32s %-8s lost rank %5d   above 0.01: %4d   above 0.05: %4d   largest %.2g\n",
                    T, KINDS[kind], route, length(e), count(>(0.01), e), count(>(0.05), e), maximum(e)
                )
            end
        end
        return
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    LostRank.main(ARGS[1] == "Float32" ? Float32 : Float64, parse(Int, ARGS[2]), parse(Int, ARGS[3]))
end
