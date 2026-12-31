using Test, LinearAlgebra, Random, NonlinearIdentification

module IVSafety
    using Test, LinearAlgebra, Random, NonlinearIdentification

    function fitrows(X, Z, y; kwargs...)
        n, p = size(X, 1), size(X, 2)
        M = hcat(X, Z)
        d = Experiment([zero(eltype(y));y], permutedims([M;zeros(eltype(M), 1, size(M, 2))]), 1.0)
        s = NARX([U(1, j) for j in 1:p])
        return fitiv(s, d; instruments = [U(1, p + j) for j in 1:size(Z, 2)], kwargs...)
    end
    coeff(v) = only(v.model.equations).coefficients
    function failure(f)
        return try
            f()
            :accepted
        catch err
            err isa EstimationError || rethrow()
            err.reason
        end
    end

    # Independent dense reference. QR of the raw instruments followed by
    # least squares on fitted regressors, without the package's scaling or SVD.
    function oracle(X, Z, y)
        Q = Matrix(qr(BigFloat.(Z)).Q)
        P = Q * (Q' * BigFloat.(X))
        b = qr(P) \ BigFloat.(y)
        C = Q' * Matrix(qr(BigFloat.(X)).Q)
        projected = P ./ maximum(abs, BigFloat.(X); dims = 1)
        return (; b = Float64.(b), angles = svdvals(Float64.(C)), condition = cond(Float64.(projected)))
    end

    function exactrank(A)
        B, r = Rational{BigInt}.(A), 0
        for j in axes(B, 2)
            i = findfirst(!iszero, view(B, (r + 1):size(B, 1), j))
            isnothing(i) && continue
            r += 1
            B[[r, r + i - 1], :] = B[[r + i - 1, r], :]
            for k in (r + 1):size(B, 1)
                B[k, :] .-= (B[k, j] / B[r, j]) .* B[r, :]
            end
            r == size(B, 1) && break
        end
        return r
    end

    @testset "Numerical IV identification" begin
        @testset "Orthogonality and resolvable small angles" begin
            for T in (Float32, Float64), n in (2, 256), br in (0, 1, 13)
                z = repeat(T[1, -1], n ÷ 2)
                v = ones(T, n)
                for tol in (nothing, 0.0)
                    @test failure(() -> fitrows(v, z, z; blockrows = br, rtol = tol)) === :weak_instruments
                end
                δ = 2eps(T)
                x = v .+ δ .* z
                r = fitrows(x, z, z; blockrows = br)
                exact = Float64(BigFloat(δ) / sqrt(1 + BigFloat(δ)^2))
                @test r.strength ≈ exact rtol = 2.0e-13
                @test only(coeff(r)) ≈ inv(Float64(δ)) rtol = 2.0e-13
                @test r.projected_condition == 1
            end
            z = [1.0, -1.0]
            x = [nextfloat(1.0), 1.0]
            @test failure(() -> fitrows(x, z, z)) === :weak_instruments
            tiny = fitrows(x, z, z; rtol = 0.0)
            @test only(coeff(tiny)) == 2 / eps()
            @test tiny.strength > 0
            @test fitrows(x, z, z; rtol = 0.0, min_strength = tiny.strength).strength == tiny.strength
            @test failure(() -> fitrows(x, z, z; rtol = tiny.strength)) === :weak_instruments
            @test failure(() -> fitrows(x, z, z; rtol = 0.0, min_strength = nextfloat(tiny.strength))) === :weak_instruments
            # A real component below machine epsilon survives in a separate row.
            v = fitrows([1.0, 1.0e-20], [0.0, 1.0], [0.0, 1.0]; rtol = 0.0)
            @test v.strength == 1.0e-20
            @test only(coeff(v)) == 1.0e20
        end

        @testset "Peak scales before QR and the dense rank decision" begin
            # Peak-scaled orthogonal columns, norms 2 and 1. Rank uses
            # strict >, whereas the separate minimum strength is inclusive.
            for T in (Float32, Float64), br in (0, 1, 6)
                X = zeros(T, 24, 2)
                X[1:4, 1] .= one(T)
                X[5, 2] = one(T)
                at(tol) = fitrows(X, X, X * T[2.0, 3.0]; rtol = tol, blockrows = br)
                @test at(prevfloat(0.5)).projected_condition == 2.0
                @test failure(() -> at(0.5)) === :unidentified
                @test failure(() -> at(nextfloat(0.5))) === :unidentified
            end
            for (δ, tol) in ((1.0, 1.0e-10), (6.0e-10, 1.0e-10), (4.0e-15, nothing), (1.0e-8, 1.0e-10))
                X = zeros(64, 3)
                X[1:62, 1] .= 1
                X[63, 2:3] .= 1
                X[64, 3] = δ
                y = X * [1.0, 2.0, 3.0]
                # Two-by-two block has determinant δ² and trace 2+δ².
                d = BigFloat(δ)
                λ = (2 + d * d + sqrt(4 + d^4)) / 2
                ratio = d / sqrt(62λ)
                for br in (0, 1, 8, 31, 64)
                    trial() = fitrows(X, X, y; rtol = tol, blockrows = br)
                    if ratio <= something(tol, 3eps())
                        @test failure(trial) === :unidentified
                    else
                        r = trial()
                        @test r.projected_condition ≈ Float64(inv(ratio)) rtol = 2.0e-12
                        @test coeff(r) ≈ [1.0, 2.0, 3.0] atol = 3.0e-12
                    end
                end
            end
        end

        @testset "Column rank, projected rank and missing combinations" begin
            n = 64
            a = ones(n)
            b, c = repeat([1.0, -1.0], n ÷ 2), repeat([1.0, 1.0, -1.0, -1.0], n ÷ 4)
            X, Z = hcat(a, b), hcat(a, c)
            y = 2a + 3b
            for br in (0, 3)
                opt = (blockrows = br,)
                @test failure(() -> fitrows(hcat(a, a), X, y; opt..., rtol = 0.0)) === :unidentified
                @test failure(() -> fitrows(X, hcat(a, a), y; opt..., rtol = 0.0)) === :unidentified
                @test failure(() -> fitrows(X, Z, y; opt..., rtol = 0.0)) === :weak_instruments
                # A redundant instrument is allowed if the retained space identifies X.
                good = fitrows(X, hcat(X, a + b), y; opt..., min_strength = 1.0)
                @test good.instrument_rank == 2
                @test coeff(good) ≈ [2.0, 3.0] atol = 1.0e-13
                for k in (3, 5, 12)
                    δ = k * eps()
                    weak = hcat(a, a + δ * b)
                    if k == 3
                        @test failure(() -> fitrows(weak, X, b; opt...)) === :unidentified
                        @test failure(() -> fitrows(X, weak, b; opt...)) === :unidentified
                    else
                        @test coeff(fitrows(weak, X, b; opt...)) ≈ [-1 / δ, 1 / δ] rtol = 1.0e-13
                        @test coeff(fitrows(X, weak, y; opt...)) ≈ [2.0, 3.0] atol = 1.0e-13
                        @test failure(() -> fitrows(weak, Z, y; opt...)) === :weak_instruments
                        @test failure(() -> fitrows(Z, weak, y; opt...)) === :weak_instruments
                        other = hcat(a, a + δ * c)
                        @test failure(() -> fitrows(weak, other, y; opt..., rtol = 0.0)) === :weak_instruments
                    end
                end
                # Nonzero marginal projections can have rank one.
                @test failure(() -> fitrows(hcat(a + b, a - b), Z, y; opt...)) === :weak_instruments
                δ = 1.0e-12
                aligned = fitrows(X, hcat(a, c + δ * b), y; opt...)
                @test coeff(aligned) ≈ [2.0, 3.0] atol = 1.0e-13
                @test aligned.strength ≈ (1 + δ - (1 - δ)) / 2 rtol = 1.0e-12
                # Regressor and instrument spaces can have adequate marginal
                # rank and angle but lose a direction after the first stage.
                uneven = hcat(a, a + 0.02b)
                partial = hcat(a, c + 0.02b)
                @test failure(() -> fitrows(uneven, partial, y; opt..., rtol = 1.0e-3)) === :unidentified
                @test failure(
                    () -> fitrows(
                        uneven, partial, y; opt..., rtol = 1.0e-5,
                        min_strength = 0.025
                    )
                ) === :weak_instruments
                @test coeff(fitrows(uneven, partial, y; opt..., rtol = 1.0e-5)) ≈ [-148.0, 150.0] rtol = 2.0e-11
                # Overidentified, very weak and with response outside the fit.
                W = hcat(a, c + δ * b, b .* c)
                yy = y + 0.125c + b .* c
                ref = oracle(X, W, yy)
                @test coeff(fitrows(X, W, yy; opt...)) ≈ ref.b rtol = 2.0e-13
                # A deliberately truncated direction cannot change a solution
                # satisfying every original moment exactly.
                truncated = fitrows(X, hcat(X, a + 1.0e-9c), a; opt..., rtol = 1.0e-6)
                @test truncated.instrument_rank == 2
                @test coeff(truncated) ≈ [1.0, 0.0] atol = 1.0e-14
            end
            # A wide dictionary can span the entire sample space.
            wide = fitrows([1.0, 2.0], [1.0 0.0 1.0;0.0 1.0 1.0], [2.0, 4.0]; min_strength = 1.0)
            @test wide.instrument_rank == 2
            @test only(coeff(wide)) ≈ 2.0
        end

        @testset "Two weak links count as two open directions" begin
            # Both dictionaries are orthonormal, and two regressors hardly meet the instruments, at 1.35
            # times the limit. Rounding can take away both, although no other rank is open.
            for T in (Float64, Float32), seed in 1:3
                Q = Matrix(qr(randn(Xoshiro(seed), 200, 5)).Q)
                link = 1.35 * 3eps(T)
                x = [Q[:, 1] Q[:, 4] .+ link .* Q[:, 2] Q[:, 5] .+ link .* Q[:, 3]]
                d = Experiment(T.(x * [1.0, 2.0, 3.0]), permutedims(T.([x Q[:, 1:3]])), 1.0)
                f = fitiv(
                    NARX([U(0, j) for j in 1:3]; contemporaneous = 1:3), d;
                    instruments = [U(0, j) for j in 4:6], contemporaneous_instruments = 4:6
                )
                @test f.rank_range == 1:3 && f.instrument_rank_range == 3:3 && :rank_ambiguous in f.warnings
            end
        end

        @testset "Fewer rows than columns of both dictionaries" begin
            # Four instruments span the four rows, so the answer is least squares. Pulses make exact
            # copies among the columns, and the near copy asks for the precise replay.
            X = [1.0 0;0 1;1 1;0 0]
            near(z) = z .+ 2.0^-30 * [1.0, 0, 0, 1]
            z, y = [1.0, 2, 0, 1], [1.0, 2, 4, 3]
            r = fitrows(X, hcat(X, z, near(z)), y)
            @test r.instrument_rank == 4 && r.instrument_rank_range == 4:4
            @test coeff(r) ≈ [4 / 3, 7 / 3] rtol = 1.0e-13
            for seed in 1:200
                rng = Xoshiro(seed)
                p = rand(rng, 1:3)
                q = p + rand(rng, 2:3)
                n = rand(rng, q:(p + q - 1))
                X, extra = Float64.(rand(rng, 0:2, n, p)), Float64.(rand(rng, 0:2, n, q - p))
                extra[:, end] .= extra[:, 1] .+ 2.0^-rand(rng, (26, 30)) .* rand(rng, 0:2, n)
                y = X * randn(rng, p) + randn(rng, n)
                Z = hcat(X, extra)
                # The instruments contain the regressors, so the answer is least squares again.
                rank(X) == p && all(!iszero, eachcol(Z)) || continue
                r = fitrows(X, Z, y)
                @test r.instrument_rank == exactrank(Z)
                @test coeff(r) ≈ Float64.(qr(big.(X)) \ big.(y)) rtol = 1.0e-9
            end
        end

        @testset "Ranks that rounding of the data could change" begin
            a, b, c = ones(64), repeat([1.0, -1.0], 32), repeat([1.0, 1.0, -1.0, -1.0], 16)
            message(f) = try
                f(); ""
            catch err
                sprint(showerror, err)
            end
            # The columns [a a+δb] have the singular value ratio δ/2. The cutoff is 2eps, and
            # rounding of the entries moves the ratio by eps/2.
            for T in (Float32, Float64), br in (0, 3)
                near(k) = T.(hcat(a, a + k * eps(T) * b))
                X, y, u = T.(hcat(a, b)), T.(2a + 3b), inv(sqrt(eps(T)))
                for k in (5, 12)
                    r = fitrows(near(k), X, T.(b); blockrows = br)
                    d = Experiment([zero(T);T.(b)], permutedims([near(k);zeros(T, 1, 2)]), 1.0)
                    fixed = only(fit(NARX([U(1), U(1, 2)]), d; blockrows = br).equations)
                    @test r.rank_range == fixed.rank_range == (k == 5 ? (1:2) : (2:2))
                    @test r.instrument_rank_range == 2:2
                    @test Set(r.warnings) == Set(fixed.warnings) == Set(k == 5 ? [:rank_ambiguous, :ill_conditioned] : [:ill_conditioned])
                    # The model carries the warning on, into a printout and into a file.
                    @test only(r.model.equations).warnings == r.warnings
                    @test occursin("ill_conditioned", sprint(show, r.model)) && !occursin("(rank", sprint(show, r.model))
                    kept = mktempdir(dir -> (f = joinpath(dir, "m.toml"); save_model(f, r.model); load_model(f)))
                    @test only(kept.equations).warnings == r.warnings
                    # The same doubt about the instruments. Two of them must stay.
                    r = fitrows(X, near(k), y; blockrows = br)
                    @test (r.rank_range, r.instrument_rank_range) == (k == 5 ? (1:2, 1:2) : (2:2, 2:2))
                    @test r.warnings == (k == 5 ? [:rank_ambiguous] : Symbol[])
                    # One regressor needs a single instrument, but the choice of the space is open.
                    r = fitrows(T.(a), near(k), y; blockrows = br)
                    @test (r.rank_range, r.instrument_rank_range) == (1:1, k == 5 ? (1:2) : (2:2))
                    @test r.warnings == (k == 5 ? [:rank_ambiguous] : Symbol[])
                end
                for (f, name) in ((M -> fitrows(M, X, y; blockrows = br), "regressors"), (M -> fitrows(X, M, y; blockrows = br), "instruments"))
                    @test occursin("rank of the $name is 1", message(() -> f(near(3))))
                    @test occursin("rounding allows 1 to 2", message(() -> f(near(3))))
                    @test !occursin("rounding", message(() -> f(near(2))))
                end
                # A single pair at a small angle. The limit is eps, and rounding turns each column by eps/2.
                v, z = ones(T, 64), T.(b)
                weak(k) = fitrows(v .+ k * eps(T) .* z, z, z; blockrows = br)
                @test weak(2).rank_range == 0:1 && weak(2).warnings == [:rank_ambiguous, :weak_instruments]
                @test weak(4).rank_range == 1:1 && weak(4).warnings == [:weak_instruments]
                @test occursin("within rounding from the limit", message(() -> weak(1)))
                @test !occursin("rounding", message(() -> fitrows(v, z, z; blockrows = br)))
                # Both spaces and the angle are clear, but together they leave a projected design
                # with the ratio α*β/2 next to the cutoff.
                both(α, β) = fitrows(T.(hcat(a, a + α * b)), T.(hcat(a, c + β * b)), y; blockrows = br)
                α = T(2)^round(Int, log2(eps(T)) / 3)
                r = both(α, 5eps(T) / α)
                @test r.rank_range == 1:2 && r.instrument_rank_range == 2:2 && :rank_ambiguous in r.warnings
                r = both(α, 64 * eps(T) / α^2)
                @test r.rank_range == 2:2 && !(:rank_ambiguous in r.warnings)
                @test occursin("projected design, within rounding", message(() -> both(α, 3eps(T) / α)))
                @test endswith(message(() -> both(α, eps(T) / 2α)), "projected design")
            end
            # Two instruments that nearly agree leave the space uncertain by more than the size of the
            # weak regressor direction. It contains both regressors all the same.
            for br in (0, 3)
                r = fitrows(hcat(a, a + 1.0e-7b), hcat(a, b, c, c + 1.0e-9 * b .* c), b; blockrows = br)
                @test r.rank_range == 2:2 && r.instrument_rank_range == 4:4 && isempty(r.warnings)
            end
            # Near underflow rounding is a fixed amount. At 2^-1060 the entries 1±2^-14 are neighbours.
            for br in (0, 3), (scale, range) in ((2.0^-1060, 1:2), (1.0, 2:2))
                X = scale * hcat(a, a + 2.0^-14 * b)
                r = fitrows(X, X, scale * b; blockrows = br)
                d = Experiment([0.0;scale * b], permutedims([X;zeros(1, 2)]), 1.0)
                fixed = only(fit(NARX([U(1), U(1, 2)]), d; blockrows = br).equations)
                @test r.instrument_rank_range == fixed.rank_range == range
                @test last(r.rank_range) == 2 && (first(r.rank_range) < 2) == (length(range) > 1)
                @test r.warnings == fixed.warnings == (length(range) > 1 ? [:rank_ambiguous] : Symbol[])
            end
            # A weak link through 16 of 64 rows. At 2^-1060 rounding moves every row by up to 2^-15, so it
            # can remove a link of 2^-16 and not one of 2^-8. The other side has ordinary size.
            for br in (0, 3), (gap, range) in ((2.0^-16, 0:1), (2.0^-8, 1:1)), flip in (false, true)
                tiny = 2.0^-1060 * (a + 4gap * b .* (1:64 .<= 16))
                r = flip ? fitrows(b, tiny, b; blockrows = br) : fitrows(tiny, b, 2.0^-1000 * b; blockrows = br)
                @test r.strength ≈ gap rtol = 1.0e-3
                @test r.rank_range == range && setdiff(r.warnings, [:weak_instruments]) == (length(range) > 1 ? [:rank_ambiguous] : Symbol[])
                @test :weak_instruments in r.warnings
            end
            for br in (0, 3)
                # Two signals that are stored as the same small numbers need not be equal.
                X = 2.0^-1060 * hcat(a, a + 2.0^-16 * b)
                @test X[:, 1] == X[:, 2]
                @test occursin(
                    "rank of the regressors is 1 and must be 2, but rounding allows 1 to 2",
                    message(() -> fitrows(X, hcat(a, b), b; blockrows = br))
                )
                # Two pairs of nearly equal regressors. Their common parts have a weak link to the
                # instruments and their differences a strong one, so the projected design looks sound.
                w(k) = [iseven(count_ones(i & k)) ? 1.0 : -1.0 for i in 0:63]
                for (k, range) in ((9, 2:4), (20, 4:4))
                    X = hcat(w(1), w(1) + k * eps() * w(2), w(3), w(3) + k * eps() * w(4))
                    r = fitrows(X, hcat(w(1) / 4 + w(5), w(2), w(3) / 4 + w(6), w(4)), w(2); blockrows = br)
                    @test r.rank_range == range && (:rank_ambiguous in r.warnings) == (length(range) > 1)
                end
                # The limit of the caller applies to both dictionaries, and the first one is named.
                X, Z = hcat(a, a + 2.0e-8b), hcat(a, b)
                @test fitrows(X, Z, b; blockrows = br).rank_range == 2:2
                @test occursin("rank of the regressors is 1", message(() -> fitrows(X, Z, b; blockrows = br, rtol = 1.0e-6)))
                @test occursin("rank of the instruments is 1", message(() -> fitrows(Z, X, b; blockrows = br, rtol = 1.0e-6)))
                @test occursin("rank of the regressors is 1", message(() -> fitrows(X, X, b; blockrows = br, rtol = 1.0e-6)))
            end
            @test occursin("fewer observations", message(() -> fitrows([1.0 2.0], [1.0 2.0], [1.0])))
            # Four instruments of rank three. The third direction is kept and the fourth is dropped,
            # both next to the cutoff, so rounding can turn the third far. A weak link through it is
            # in doubt.
            d = repeat([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], 8)
            Z = hcat(a, a + 10eps() * b, c, c + 6eps() * d)
            for br in (0, 3), (link, range) in ((0.25, 0:1), (0.6, 1:1))
                r = fitrows(link * b + b .* c, Z, b; blockrows = br)
                @test r.instrument_rank_range == 3:3 && r.strength ≈ link / hypot(1, link)
                @test r.rank_range == range && setdiff(r.warnings, [:weak_instruments]) == (length(range) > 1 ? [:rank_ambiguous] : Symbol[])
            end
        end

        @testset "Same first stage, lag window, weights and response" begin
            function trial(id, n, T)
                t = T.(1:n)
                u = hcat(sin.(t), cos.(t / 3), sin.(2t))
                Experiment(T.(cos.(t / 2) + t / 10), permutedims(T.(u)), 1.0; id)
            end
            ds = [trial("a", 19, Float32), trial("b", 37, Float64)]
            s = NARX([U(1), U(1, 2)])
            terms = [U(1, 2), U(3, 3), U(1)^2, constant()]
            for weight in (:rows, :records)
                rows = map(ds) do d
                    t = 4:length(d)
                    u = Float64.(d.u)
                    w = weight === :rows ? 1.0 : inv(sqrt(length(t)))
                    w .* hcat(
                        u[1, t .- 1], u[2, t .- 1], u[2, t .- 1], u[3, t .- 3], u[1, t .- 1] .^ 2,
                        ones(length(t)), Float64.(d.y[1, t])
                    )
                end
                M = reduce(vcat, rows)
                ref = oracle(M[:, 1:2], M[:, 3:6], M[:, 7])
                for br in (0, 1, 5, 100)
                    r = fitiv(s, ds; instruments = terms, weighting = weight, blockrows = br)
                    @test r.warmup == 3 && r.nrows == 50 && r.weighting === weight
                    @test coeff(r) ≈ ref.b rtol = 2.0e-12
                    @test r.canonical_cosines ≈ ref.angles atol = 2.0e-12
                    @test r.projected_condition ≈ ref.condition rtol = 2.0e-12
                end
            end
            # Equal trial weights cancel exactly. Row weights leave a genuine signal.
            pair = [
                Experiment(fill(sign, n + 1), permutedims(hcat(ones(n + 1), fill(sign, n + 1))), 1.0; id = n)
                    for (n, sign) in ((4, 1.0), (16, -1.0))
            ]
            for br in (0, 2)
                f(w) = fitiv(NARX([U(1)]), pair; instruments = [U(1, 2)], weighting = w, blockrows = br)
                @test failure(() -> f(:records)) === :weak_instruments
                @test only(coeff(f(:rows))) ≈ -5 / 3
            end
        end

        @testset "Range and memory contracts" begin
            x = repeat([1.0, -1.0], 32)
            for br in (0, 4)
                uniform = ones(length(x))
                @test iszero(only(coeff(fitrows(1.0e-200uniform, uniform, 1.0e200x; blockrows = br))))
                # A tiny spurious component must not be amplified by undoing
                # physical units next to a well-resolved component.
                for scale in (1.0e-200, 1.0e200)
                    u = hcat(uniform, scale * x)
                    @test coeff(fitrows(u, hcat(uniform, x), uniform; blockrows = br)) == [1.0, 0.0]
                end
                # Keep a genuine unit contribution between cancelling extremes.
                response = [1.0e200, 1.0, -1.0e200, zeros(length(x) - 3)...]
                @test only(coeff(fitrows(uniform, uniform, response; blockrows = br))) == 1 / length(x)
                for (sx, sz) in ((1.0e308, 1.0e-300), (1.0e-300, -1.0e308), (1.0, 1.0e-150))
                    v = fitrows(sx * x, sz * x, (-0.5sx) * x; blockrows = br)
                    @test only(coeff(v)) ≈ -0.5
                    @test v.strength ≈ 1.0
                end
                @test failure(() -> fitrows(1.0e-300x, x, 1.0e300x; blockrows = br)) === :overflow
                @test failure(() -> fitrows(1.0e300x, x, 1.0e-300x; blockrows = br)) === :underflow
                @test only(coeff(fitrows(x, x, zero(x); blockrows = br))) == 0.0
            end
            @test_throws ArgumentError fitrows(x, x, x; blockrows = 1, max_bytes = 95)
            @test only(coeff(fitrows(x, x, x; blockrows = 1, max_bytes = 96))) ≈ 1.0
        end

        @testset "Second-stage cancellation under an instrument basis change" begin
            a = ones(64)
            b = repeat([1.0, -1.0], 32)
            b[(end - 1):end] .= 0
            shifted = 1.0e200b
            shifted[end] = 1.0
            for br in (0, 4), Z in (hcat(a, b), hcat(a, a + b), hcat(a + b, a - 2b), hcat(a, a + b, 2a))
                zero_fit = fitrows(a, Z, 1.0e200b; blockrows = br)
                @test iszero(only(coeff(zero_fit)))
                tiny_fit = fitrows(a, Z, shifted; blockrows = br)
                @test only(coeff(tiny_fit)) == 1 / 64
            end
            # A domain failure on block replay retains the public error type.
            calls = Ref(0)
            f(t) = (calls[] += 1; calls[] > 64 ? throw(DomainError(t)) : t)
            s = NARX([basis(:repeat_check, f, U(1))])
            d = Experiment([0.0;b], permutedims([a b;zeros(1, 2)]), 1.0)
            @test failure(() -> fitiv(s, d; instruments = [U(1, 2)], blockrows = 3)) === :undefined_term
            @test calls[] == 65
            # A zero coefficient in a well-conditioned fit with ordinary
            # units should not force another pass over the observations.
            calls[] = 0
            regular = NARX([basis(:repeat_check, f, U(1)), U(1, 2)])
            ok = fitiv(regular, d; instruments = [U(1), U(1, 2)], blockrows = 3)
            @test coeff(ok) ≈ [0.0, 1.0] atol = 1.0e-12
            @test calls[] == 64
        end
    end
end
