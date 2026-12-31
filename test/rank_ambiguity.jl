using Test, LinearAlgebra, Random, NonlinearIdentification

# Two columns of unit length at a chosen angle, so that the ratio of the
# singular values is known: ratio = tan(angle/2).
function pair(T, ratio; n = 64, scale = (1.0, 1.0))
    x = repeat([1.0, 1.0, -1.0, -1.0], n ÷ 4)
    e = repeat([1.0, -1.0, 1.0, -1.0], n ÷ 4)
    X = hcat(x + ratio * e, x - ratio * e) .* [scale...]'
    return Experiment(T.(x + 0.5e), permutedims(T.(X)), 1.0)
end
inputs2 = NARX([U(0, 1), U(0, 2)]; contemporaneous = [1, 2])
equation_of(m) = only(m.equations)

@testset "Close decisions are marked, clear ones are not" begin
    # The cutoff for two columns is 2eps. Powers of two keep the ratio exact.
    for scale in ((1.0, 1.0), (1.0, 2.0^17), (2.0^-30, 2.0^20))
        for (ratio, ranks, ambiguous) in (
                (0.0, 1:1, false), (2.0^-54, 1:1, false), (2.0^-51, 1:2, true),
                (2.0^-49, 2:2, false), (2.0^-40, 2:2, false), (2.0^-10, 2:2, false),
            )
            d = pair(Float64, ratio; scale)
            report = design_report(inputs2, d)
            online = OnlineQR(inputs2, d)
            push!(online, d)
            for eq in (
                    equation_of(fit(inputs2, d)), equation_of(fit(inputs2, d; blockrows = 9)),
                    equation_of(fit(inputs2, d, LeastSquares(method = :qr))), equation_of(fit(online)),
                )
                @test eq.rank_range == ranks
                @test eq.rank in ranks
                @test (:rank_ambiguous in eq.warnings) == ambiguous
                @test (:rank_deficient in eq.warnings) == (eq.rank == 1)
                @test (:ill_conditioned in eq.warnings) == (eq.rank == 2 && ratio < 2.0^-26)
            end
            @test report.rank_range == ranks
            @test (:rank_ambiguous in report.warnings) == ambiguous
        end
    end
    for (ratio, ambiguous) in ((2.0f0^-25, false), (2.0f0^-22, true), (2.0f0^-20, false))
        # x ± ratio*e rounds in Float32 only below the last bit of one.
        d = pair(Float32, ratio)
        @test (:rank_ambiguous in equation_of(fit(inputs2, d)).warnings) == ambiguous
        @test (:rank_ambiguous in equation_of(fit(inputs2, d; blockrows = 9)).warnings) == ambiguous
        @test (:rank_ambiguous in design_report(inputs2, d).warnings) == ambiguous
    end
end

@testset "No wrong or reversible rank is called clear" begin
    # Reference: 400-bit singular values of the exactly normalized stored design.
    function reference_ratio(X)
        setprecision(BigFloat, 400) do
            A = BigFloat.(X)
            A = A ./ [sqrt(sum(abs2, c)) for c in eachcol(A)]'
            G = A'A
            # Two columns: the eigenvalues of [1 c; c 1] are 1 ± c.
            c = abs(G[1, 2])
            Float64(sqrt((1 - c) / (1 + c)))
        end
    end
    rng = Xoshiro(20271223)
    for T in (Float64, Float32), trial in 1:300
        n = rand(rng, 8:80)
        x, e = randn(rng, n), randn(rng, n)
        ratio = eps(T) * 2 * exp(3 * (2rand(rng) - 1))
        X = T.(hcat(x, x + 2ratio * norm(x) / norm(e) * e) .* exp10.(4 * (2rand(rng, 2) .- 1))')
        d = Experiment(T.(x + e), permutedims(X), 1.0)
        truth = 1 + (reference_ratio(X) > 2eps(T))
        nudged = copy(X)
        nudged[rand(rng, 1:n), rand(rng, 1:2)] *= 1 + eps(T)
        moved = 1 + (reference_ratio(nudged) > 2eps(T))
        for eq in (equation_of(fit(inputs2, d)), equation_of(fit(inputs2, d; blockrows = 7)))
            :rank_ambiguous in eq.warnings || @test eq.rank == truth == moved
            @test truth in eq.rank_range
        end
        report = design_report(inputs2, d)
        :rank_ambiguous in report.warnings || @test report.rank == truth == moved
    end
end

@testset "Warnings reach the comparison, the display and the file" begin
    # Eight lags of a slow sine have rank two, up to a ripple of 1e-9.
    wavy(k) = sin(0.01k) + 1.0e-9cos(1.7k^2)
    slow(n, id) = Experiment([0.4wavy(k) + 0.1sin(k^2) for k in 1:n], [wavy(k) for k in 1:n], 1.0; id)
    fir = NARX(vcat(constant(), [U(i) for i in 1:8]))
    plain = NARX([constant(), U(1)])
    ds = [slow(200 + k, "r$k") for k in 1:3]
    m = fit(fir, ds)
    @test :ill_conditioned in equation_of(m).warnings
    @test occursin("ill_conditioned", repr(MIME("text/plain"), m))
    @test !occursin("ill_conditioned", equation(m))
    @test all(s -> occursin("ill_conditioned", s), (string(m), "$([m])", sprint(println, m)))
    clean = fit(plain, ds)
    @test isempty(equation_of(clean).warnings)
    @test !occursin("warnings", repr(MIME("text/plain"), clean)) && string(clean) == equation(clean)
    cv = tune([(fir, LeastSquares()), (plain, LeastSquares())], ds; objective = :prediction)
    @test :ill_conditioned in cv.history[1].estimator_warnings
    @test isempty(cv.history[2].estimator_warnings)
    direct = compare_direct((fir = fir,), ds; horizon = 1)
    @test :ill_conditioned in direct.history.fir.estimator_warnings
    @test :ill_conditioned in direct.refit_warnings
    @test all(r -> :ill_conditioned in r.warnings, scorecard(direct.model, ds))
    @test all(r -> !(:ill_conditioned in r.warnings), scorecard(clean, ds))
    # A penalty that settles the weak directions removes the warning.
    @test isempty(equation_of(fit(fir, ds, LeastSquares(ridge = 1.0))).warnings)

    alias = Experiment(ones(6), ones(2, 6), 1.0)
    for model in (m, clean, fit(inputs2, alias), fit(inputs2, pair(Float64, 2.0^-51)))
        mktempdir() do dir
            file = joinpath(dir, "m.toml")
            save_model(file, model)
            back = equation_of(load_model(file))
            @test back.warnings == equation_of(model).warnings
            @test back.rank_range == equation_of(model).rank_range
        end
    end
end

@testset "Rounding near underflow counts as doubt" begin
    # The second and third regressors are the same subnormal signal, so the
    # rank is two. Row-by-row factors round that signal in every update.
    spec = NARX([constant(), U(0, 1), U(0, 2)]; contemporaneous = [1, 2])
    for T in (Float32, Float64), size in (1, 3, 2^10, 2^22, 2^30, 2^40), order in (identity, reverse)
        m = nextfloat(zero(T))
        # The response is as small as the signal, so its gain is representable.
        ds = order(
            [
                Experiment(
                    size * m * (T(2)^20 .+ 4repeat(T[1, -1], n ÷ 2)),
                    repeat(size * m * repeat(T[1, -1], n ÷ 2)', 2), 1.0; id = "run$n"
                ) for n in (1024, 64, 300)
            ]
        )
        # The online estimator may refuse such a signal, but not guess.
        streamed = try
            online = OnlineQR(spec, first(ds))
            foreach(d -> push!(online, d), ds)
            [equation_of(fit(online))]
        catch err
            err isa EstimationError && err.reason === :underflow || rethrow()
            []
        end
        ridge = LeastSquares(ridge = Float64(m))
        for q in [
                equation_of(fit(spec, ds));equation_of(fit(spec, ds; blockrows = 17));
                equation_of(fit(spec, ds, ridge; blockrows = 17, weighting = :records));streamed
            ]
            @test 2 in q.rank_range
            @test q.rank == 2 || :rank_ambiguous in q.warnings
            @test !isnan(q.condition)
        end
        r = design_report(spec, ds)
        @test 2 in r.rank_range && r.rank == 2
    end
end

@testset "Near underflow a strong design can be open too" begin
    # The columns x and x+gap*e. Their entries are neighbours for the small gap, far from any
    # relative cutoff, and rounding could make them equal. Sixteen steps apart it cannot.
    x, e = repeat([1.0, 1.0, -1.0, -1.0], 16), repeat([1.0, -1.0], 32)
    near(T, unit, gap) = Experiment(T.(unit * x), permutedims(T.(unit * [x x + gap * e])), 1.0)
    for T in (Float64, Float32), (gap, range) in ((2.0^-6, 1:2), (2.0^-2, 2:2))
        unit = ldexp(Float64(nextfloat(zero(T))), 6)
        d = near(T, unit, gap)
        report = design_report(inputs2, d)
        @test (:rank_ambiguous in report.warnings) == (length(range) > 1)
        for eq in (
                equation_of(fit(inputs2, d)), equation_of(fit(inputs2, d; blockrows = 9)),
                equation_of(fit(inputs2, d, LeastSquares(method = :svd))),
            )
            @test eq.rank == 2 && eq.rank_range == report.rank_range == range
            @test (:rank_ambiguous in eq.warnings) == (length(range) > 1)
        end
        # Blocks and record weights work on shifted columns.
        for options in ((; blockrows = 9), (; weighting = :records), (; weighting = :records, blockrows = 9))
            @test design_report(inputs2, d; options...).rank_range == range
        end
        # A selection needs a response whose energy is a normal number.
        d = Experiment(T.(ldexp(1.0, T === Float64 ? -200 : -40) * cos.(1:64)), d.u, 1.0)
        for eq in (
                equation_of(fit(inputs2, d, FROLS(max_terms = 2))),
                equation_of(fit(inputs2, d, FROLS(max_terms = 2); blockrows = 9)),
            )
            @test (:rank_ambiguous in eq.warnings) == (length(range) > 1)
        end
    end
    # Both columns are stored as the same numbers, but the signals need not be equal. The screen
    # of the selection for short columns must not take that for a copy.
    for (T, unit, gap, size) in ((Float64, -1070, 2.0^-9, -200), (Float32, -129, 2.0^-22, -40)), blockrows in (0, 9)
        d = near(T, ldexp(1.0, unit), gap)
        @test d.u[1, :] == d.u[2, :]
        d = Experiment(T.(ldexp(1.0, size) * cos.(1:64)), d.u, 1.0)
        q = equation_of(fit(inputs2, d, FROLS(max_terms = 2); blockrows))
        @test length(q.selected) == 1 && q.stop === :numerical_failure && :rank_ambiguous in q.warnings
    end
end

@testset "One pulse near underflow, seen by two channels" begin
    # Both channels store the same tiny number, so half a step can part them. With record weights
    # the length of the column is itself below the smallest number.
    for T in (Float64, Float32), steps in (1, 2, 4), n in (2, 4, 30, 400)
        pulse = zeros(T, n)
        pulse[2] = steps * nextfloat(zero(T))
        d = Experiment(pulse, permutedims([pulse pulse]), 1.0)
        # The copy is one step larger in the second case. Its rank is two, and open as well.
        y = [i == 2 ? 1.0 : 0.1cos(i) / sqrt(n) for i in 1:n]
        larger = Experiment(
            T.(ldexp(1.0, T === Float64 ? -200 : -40) * y),
            permutedims([pulse pulse .+ [i == 1 ? nextfloat(zero(T)) : zero(T) for i in 1:n]]), 1.0
        )
        for blockrows in (0, 3), weighting in (:rows, :records)
            for r in (equation_of(fit(inputs2, d; weighting, blockrows)), design_report(inputs2, d; weighting, blockrows))
                @test r.rank_range == 1:2 && :rank_ambiguous in r.warnings
            end
        end
        # The other channel is left over, whatever the limit for the gain.
        for blockrows in (0, 3), min_err in (0.0, 0.5)
            q = equation_of(fit(inputs2, Experiment(larger.y, d.u, 1.0), FROLS(; max_terms = 2, min_err); blockrows))
            @test (length(q.selected), q.stop, q.warnings) == (1, :numerical_failure, [:rank_ambiguous])
            q = equation_of(fit(inputs2, larger, FROLS(; max_terms = 2, min_err); blockrows))
            @test :rank_ambiguous in q.warnings && (length(q.selected) == 2 || q.stop === :numerical_failure)
        end
    end
end

@testset "Very short designs on the cutoff" begin
    # Another design that rounds to the same numbers has another rank, in 768-bit
    # arithmetic. Without a QR factorization first, LAPACK errs by about one
    # rounding of the largest value if there are fewer than 11/6 rows per column. The first
    # design shows this in the last decomposition of a fit, which is always square.
    designs = (
        [
            -0.43901441947865233 -0.0301992572579883 0.3294927210754729 0.6035113777244807 -0.5128987265748832
            0.7288289774099146 -0.657113875244766 -0.32747907111405206 -0.5951835420511837 0.6725561063556997
            -0.15818495262939206 -0.17665371218606 -0.4495083397177496 0.17843618889911844 -0.2553041985949434
            0.07873378493352254 0.40408844776988534 -0.18908389036887346 -0.2973357042088184 0.253998269589831
            -0.006335314091403136 -0.21888365827046968 0.13584722448157527 0.08508225144611456 -0.1529232765973292
            -0.3451376890673407 0.33744667840303155 -0.0737083984384962 0.3366725172996679 -0.14777962840344772
            0.01891703266350909 -0.24026636337318522 0.5783399350246649 0.08819647501977278 -0.2177547969473178
            0.3540270587186036 -0.3915189780585394 0.4336093435613135 -0.18142927575328538 0.24953221558908384
        ],
        [
            -1772.4268254861965 -10.422215370870722 -10553.091897157095 -4.045524641722185e-5
            118.55333505738442 -21.316011259650498 1435.779379431145 2.023131516875644e-5
            -564.7751209960235 65.17992346052019 -6226.521020576279 -7.760268710244942e-5
            2296.808795453857 -21.335649669564887 1927.302478201942 -0.00014145298799722117
            1022.6750306976969 135.76619282521483 1611.9639716377328 -8.295942194246131e-5
        ],
        [
            0.04536456175653072 0.0668702555997867 3.206173889962872 0.3128581769674487
            0.03760590167558708 -0.09911725631836385 -3.345952256016962 -0.09855827533499759
            -0.02087442024099519 0.15617364536627654 1.1224255337274183 -0.047724933297594925
            0.0008391210097931692 0.3405315096170049 0.3712337797539435 -0.13735787917654343
            0.003289152081157876 -0.5273549812389359 -1.7808934513856267 0.1372029611759791
        ],
        Float32[
            -771.63135 -6.8905883f-6 -0.46958917 0.027719963 59.017044
            -30.466797 7.776298f-6 -0.35437107 0.15405542 0.922354
            920.55634 -6.1374326f-6 0.45195666 0.044566464 -8.018083
            -1185.9152 7.1466534f-6 0.20837925 0.08502941 -25.799149
            34.490513 -3.8623357f-6 0.96722406 0.00074912264 -42.921627
            -371.99313 -9.4410125f-6 0.51119095 0.062462088 9.929084
        ],
        Float32[
            11.141778 0.0020867658 0.0068544145 -3588.7136 3.369292f-5
            7.848326 0.00055941317 0.039765075 3865.9338 4.0797948f-7
            10.63142 -0.002186038 0.17449905 -750.2365 -3.1373844f-7
            17.851637 -0.0017879836 0.1266972 928.7312 -2.0193504f-5
            -19.579521 -0.0041554 0.09304719 -745.10864 -1.9345965f-5
            -0.28892505 0.0014104081 -0.2136931 278.59985 -3.53395f-5
            -42.144554 -0.0010834698 -0.031281378 1207.4849 2.1531703f-5
            6.726655 0.0021344998 -0.05475175 3617.836 3.3382823f-6
        ],
        # As many rows as terms. LAPACK errs by three roundings of the largest value.
        Float32[-0.00022895438 0.001333779; 0.28925294 -1.6840447],
    )
    for (X, ranks) in zip(designs, (4:5, 3:4, 3:4, 4:5, 4:5, 1:2))
        n, p = size(X)
        d = Experiment(eltype(X).(1:n), permutedims(X), 1.0)
        spec = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
        for q in (
                design_report(spec, d), equation_of(fit(spec, d)),
                equation_of(fit(spec, d, LeastSquares(method = :svd))), equation_of(fit(spec, d; blockrows = 3)),
            )
            @test q.rank_range == ranks
            @test :rank_ambiguous in q.warnings
        end
    end
    # Fewer rows than terms. The rank is one, also after rounding, and LAPACK alone finds two.
    X = Float32[0.106456004 0.23235689 0.24758787; 0.27958596 0.6102407 0.65024275]
    d, spec = Experiment(Float32[1, 2], permutedims(X), 1.0), NARX([U(0, j) for j in 1:3]; contemporaneous = 1:3)
    for q in (design_report(spec, d), equation_of(fit(spec, d)), equation_of(fit(spec, d, LeastSquares(method = :svd))))
        @test q.rank == 1 || :rank_ambiguous in q.warnings
    end
    # With as many rows as terms or fewer, a clear case stays clear. The weakest direction is at a
    # quarter of the cutoff or at four times the cutoff.
    for seed in 1:60, T in (Float64, Float32), strong in (false, true)
        rng = Xoshiro(seed)
        p = rand(rng, 2:6)
        n = rand(rng, 2:p)
        s = [1;exp10.(-rand(rng, n - 2));p * Float64(eps(T)) * (strong ? 4 : 1 / 4)]
        X = Matrix(qr(randn(rng, n, n)).Q) * Diagonal(s) * Matrix(qr(randn(rng, p, p)).Q)[1:n, :]
        lengths = norm.(eachcol(X))
        minimum(lengths) > 0.2maximum(lengths) || continue
        d = Experiment(randn(rng, T, n), permutedims(T.(X)), 1.0)
        spec = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
        for q in (design_report(spec, d), equation_of(fit(spec, d)), equation_of(fit(spec, d, LeastSquares(method = :svd))))
            @test q.rank_range == ((n - !strong):(n - !strong))
        end
    end
end

@testset "An online fit rounds the regressors once more" begin
    # Reversible in 768-bit arithmetic. The triangle of the state needs twice the allowance.
    for X in (
            [
                -0.03942120215947512 -0.40365389703262256 -0.17461057271087632 -0.4965186516898471 -0.18343111764092504 -0.8485512928133387
                -0.2655862193766998 -0.11307973774255244 -0.16956981388911002 -0.39349465561690417 -0.06224259651744013 0.14880579340707248
                -0.3626326821162794 0.3076792039410009 0.31882626573438755 0.06034443761564111 -0.16182695061314256 -0.15906907681621968
                0.5283247602942586 0.08545977734297924 0.4434321219923922 -0.13320870624268508 -0.18343229737105962 -0.2605734258296946
                -0.3183050562679147 -0.25737310606173935 -0.6002068474242132 0.029867033009246754 0.2772354303302807 0.06766980018149647
                -0.2694701419105884 0.3667064704569922 0.25659024579043077 0.026317722325997894 -0.029505264993933994 0.22649613565581397
                -0.1931312310773719 0.35570078164165586 -0.34986076695571716 0.1708383710414567 0.7171382979796465 -0.09616089838638078
                0.5030579796651979 0.5662577561190868 0.2791057839151629 -0.4720516289925147 0.4765112579684176 -0.07717885982042899
                -0.23017633429467974 -0.27280248279070446 -0.12682895087059443 -0.5688954405962868 -0.2890729193536271 0.30583142703168603
            ],
            [
                -3.1547290361276823 0.11534863663506931 -3.24438236248598
                -43.21963400147803 -0.1481870888151744 -2.5972563740165877
                -31.27381871187636 -0.3242937097001832 3.376354039544818
                2.905849263592052 0.009767312362318276 0.17937008098286913
            ],
        )
        n, p = size(X)
        d = Experiment(Float64.(1:n), permutedims(X), 1.0)
        state = OnlineQR(NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p), d)
        push!(state, d)
        @test :rank_ambiguous in only(fit(state).equations).warnings
    end
end

@testset "Rank decisions with more than 25 terms" begin
    # Above 25 columns the default decomposition of LAPACK blurs values of the size of the cutoff. Lags of
    # a slow temperature with noise near the resolution of Float32. For Float32 columns the values of a
    # Float64 QR and SVD are exact enough.
    smooth(rng, n) = sum(randn(rng) .* sin.(2pi * rand(rng) .+ 2pi .* (1:n) ./ rand(rng, 40:200)) for _ in 1:6)
    open = 0
    for p in (28, 40), seed in 1:150
        rng = Xoshiro(1000p + seed)
        n = p + rand(rng, (60, 200))
        noise = 293p * eps(Float32) * exp10(1.5rand(rng) - 0.3)
        u = Float32.(293.15 .+ smooth(rng, n) .+ noise .* randn(rng, n))
        d = Experiment(Float32.(randn(rng, n)), u, 1.0)
        spec = NARX([U(l) for l in 1:p])
        X = Float64.(designmatrix(spec, d).X)
        s = svdvals(qr(X ./ norm.(eachcol(X))').R)
        ratios = s ./ (p * Float64(eps(Float32)) * first(s))
        doubt = norm(s) / first(s) / 2p
        doubtful = any(r -> abs(r - 1) < doubt, ratios)
        open += doubtful
        for f in (() -> fit(spec, d), () -> fit(spec, d; blockrows = p + 5), () -> fit(spec, d, LeastSquares(ridge = 1.0e-6)))
            q = only(f().equations)
            @test :rank_ambiguous in q.warnings || !doubtful && q.rank == count(>(1), ratios)
        end
    end
    @test open >= 30
end

@testset "Record weights round the regressors once more" begin
    # In a single record all weights are equal, so they cannot change which ranks are possible. Two
    # channels that switch in opposite directions between close codes, around the limit of the rank.
    for T in (Float32, Float64), a in T.((1.15625, 1.03, 1.41)), codes in (1:12..., 40), n in (3, 5, 7)
        b = a * (1 + codes * eps(T))
        d = Experiment(T.(1:n), permutedims([[isodd(k) ? a : b for k in 1:n] [isodd(k) ? b : a for k in 1:n]]), 1.0)
        terms = [U(0, 1), U(0, 2)]
        spec = NARX(terms; contemporaneous = 1:2)
        for blockrows in (0, 1), solver in (LeastSquares(), LeastSquares(method = :svd), LeastSquares(ridge = 1.0e-3), FROLS(max_terms = 2))
            plain, weighted = (only(fit(spec, d, solver; weighting, blockrows).equations) for weighting in (:rows, :records))
            @test !(:rank_ambiguous in plain.warnings) || :rank_ambiguous in weighted.warnings
            # Two terms this close may not improve a selection any more, which ends it as the manual says.
            codes == 40 && @test (weighted.rank == 2 || weighted.stop === :numerical_failure) && !(:rank_ambiguous in weighted.warnings)
        end
        plain, weighted = (design_report(spec, d; weighting) for weighting in (:rows, :records))
        @test issubset(plain.rank_range, weighted.rank_range) && (codes < 40 || length(weighted.rank_range) == 1)
        function doubtful(weighting)
            try
                q = fitiv(spec, d; instruments = terms, contemporaneous_instruments = 1:2, weighting)
                :rank_ambiguous in q.warnings
            catch err
                err isa EstimationError || rethrow()
                occursin("rounding", sprint(showerror, err))
            end
        end
        @test !doubtful(:rows) || doubtful(:records)
        codes == 40 && @test !doubtful(:records)
    end
end

@testset "A weighted selection does not turn an open term away in silence" begin
    # The double rounding opens ranks from half of the limit on, where a selection had not asked yet.
    for T in (Float32, Float64)
        open = 0
        for seed in 1:3000
            rng = Xoshiro(seed)
            n = rand(rng, 3:12)
            a = randn(rng, n) .+ rand(rng, (0, 3))
            b = a .+ norm(a) / sqrt(n) * 2eps(T) * exp2(2rand(rng) - 1) .* randn(rng, n)
            d = Experiment(T.(randn(rng, n)), permutedims(T.([a b])), 1.0)
            q, r = (only(fit(inputs2, d, solver; weighting = :records).equations) for solver in (LeastSquares(), FROLS(max_terms = 2)))
            length(q.rank_range) == 2 && length(r.selected) == 1 || continue
            open += 1
            @test :rank_ambiguous in r.warnings || r.stop === :numerical_failure
        end
        @test open > 300
    end
end

@testset "A value on the edge of the bound is computed exactly enough" begin
    # Channels that switch between two states a few units in the last place apart. Rounding then uses almost
    # all that the decision allows for, so an error of the decomposition itself could hide an open rank.
    for (C, ranks) in (
            ([4 12 12 4; -12 -4 -4 -12; 12 -12 4 -4; -12 -4 -4 -12; 12 4 4 12; 12 4 -12 -4; 4 -4 12 -12], 3:4),
            (
                [
                    12 -4 12 -12 4 4; -4 -4 12 -12 -12 4; 12 12 -4 4 4 -12; -12 -12 4 12 -4 -4; -4 12 12 -12 4 4; -12 4 -12 -4 -4 12
                    4 -12 4 -4 12 12; -4 12 12 -12 4 4; 4 -12 -12 -4 -4 12; -12 -12 4 12 -4 -4; -4 -4 12 -12 -12 4; -12 4 -12 -4 -4 12
                ], 4:5,
            ),
        )
        n, p = size(C)
        d = Experiment(collect(1.0:n), permutedims(sign.(C) .* (1 .+ abs.(C) .* eps())), 1.0)
        spec = NARX([U(0, j) for j in 1:p]; contemporaneous = 1:p)
        for blockrows in 0:(n - 1)
            @test equation_of(fit(spec, d; blockrows)).rank_range == ranks
            @test design_report(spec, d; blockrows).rank_range == ranks
        end
    end
end

@testset "The edge of the bound in extreme units" begin
    # Squares of short columns leave the number range for signals near 1e-150 or 1e150.
    C = [12 -12 4; 4 -4 12; 4 12 -4]
    X = sign.(C) .* (1 .+ abs.(C) .* eps())
    spec = NARX([U(0, j) for j in 1:3]; contemporaneous = 1:3)
    for k in (-498, -450, -430, 0, 430, 511), blockrows in (0, 1, 2)
        d = Experiment([1.0, 2.0, 3.0], permutedims(ldexp.(X, k)), 1.0)
        q = equation_of(fit(spec, d; blockrows))
        @test q.rank == 3 && q.rank_range == 2:3 && :rank_ambiguous in q.warnings
        @test design_report(spec, d; blockrows).rank_range == 2:3
    end
end
