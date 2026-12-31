module IVSignalPrecisionTests
using Test, LinearAlgebra, NonlinearIdentification

gain(v) = only(only(v.model.equations).coefficients)
plant(t; kw...) = NARX([t]; contemporaneous = [1], kw...)
fitone(s, d, z = U(0, 2); kw...) =
    fitiv(s, d; instruments = [z], contemporaneous_instruments = [2], kw...)
sample(u, z, y; id = "test") = Experiment(y, permutedims(hcat(u, z)), 0.05; id)
function failure(f)
    return try
        f()
        nothing
    catch err
        err
    end
end

# Just-identified oracle. x and z are independent physical calculations.
# Measure the moment of the actual returned equation on the original record.
function check_moment(v, d, x, z)
    p = predict(v.model, d)
    @test p.status === :ok && all(p.valid)
    @test eltype(p.values) === Float64
    @test v.nrows == length(x) == length(z) == length(d)
    zz, xx, yy = BigFloat.(z), BigFloat.(x), BigFloat.(vec(d.y))
    expected = Float64(dot(zz, yy) / dot(zz, xx))
    @test gain(v) ≈ expected rtol = 2.0e-12
    @test vec(p.values) ≈ expected .* x rtol = 2.0e-12
    gap = abs(dot(zz, yy .- BigFloat.(vec(p.values)))) / sum(abs, zz .* yy)
    @test gap < 2.0e-12
    return Float64(gap)
end

counts(u) = 10 * u
gate(c) = c >= 7 ? one(c) : zero(c)
adc(t) = basis(:relay, gate, basis(:counts, counts, t))

@testset "Float64 evaluation of both IV dictionaries" begin
    @testset "ADC, current permissions, strength and buffer size" begin
        u = repeat(Float32[0.2, 0.7, 0.8], 4)
        z = repeat(Float32[0, 1, 1], 4)
        x = repeat([0.0, 0.0, 1.0], 4)
        d = sample(u, z, 2z)
        s = plant(adc(U(0, 1)))
        @test counts(u[2]) == 7 > counts(Float64(u[2]))
        @test_throws ArgumentError fitiv(s, d; instruments = [U(0, 2)])
        @test_throws ArgumentError fitone(NARX([adc(U(0, 1))]), d)
        for blockrows in (0, 2)
            cap = (blockrows == 0 ? 12 : 5) * 3 * sizeof(Float64)
            err = failure(() -> fitone(s, d; blockrows, max_bytes = cap - 1))
            @test err isa ArgumentError && occursin("design needs $cap bytes", sprint(showerror, err))
            v = fitone(s, d; blockrows, max_bytes = cap)
            gap = check_moment(v, d, x, z)
            @test v.rtol === eps(Float32)
            @test gain(v) ≈ 4 && v.strength ≈ inv(sqrt(2))
            @test v.model.contemporaneous == [1] && v.instrument_terms == [U(0, 2)]
            weak = failure(() -> fitone(s, d; blockrows, min_strength = 0.9))
            @test weak isa EstimationError && weak.reason === :weak_instruments
            # Switch only the instrument. A rounded narrow instrument gives gain 4.
            di = sample(z, u, repeat(Float32[0, 6, 2], 4))
            vi = fitone(plant(U(0, 1)), di, adc(U(0, 2)); blockrows)
            igap = check_moment(vi, di, Float64.(z), x)
            @test gain(vi) ≈ 2
            # Explicitly request native sensor quantization. The strength boundary
            # forces the precision replay, which must use identical term semantics.
            rounded = basis(:adc32, gate, basis(:counts32, v -> 10 * Float32(v), U(0, 1)))
            vr = fitone(plant(rounded), d; blockrows, min_strength = 1.0)
            check_moment(vr, d, Float64.(z), z)
            @test gain(vr) ≈ 2 && vr.strength == 1
            println(
                "ADC blockrows=$blockrows buffer=$cap gains=", (gain(v), gain(vi), gain(vr)),
                " relative moments=", (gap, igap)
            )
        end
    end

    @testset "Two small-angle ranges and independent reference" begin
        lift(t) = 1.0e6 * (1 - cos(t))
        stable(t) = 2.0e6 * sin(t / 2)^2
        for (angles, levels) in (
                (Float32[0.00025, 0.00043], Float32[1, 2]),
                (Float32[0.00016, 0.00021, 0.00032], Float32[1, 4, 2]),
            )
            theta, z = repeat(angles, 5), repeat(levels, 5)
            y = Float32.(4.0e6 .* sin.(Float64.(theta) ./ 2) .^ 2)
            d = sample(theta, z, y)
            for (key, f) in ((:lift, lift), (:versine, stable)), blockrows in (0, 1)
                v = fitone(plant(basis(key, f, U(0, 1))), d; blockrows)
                gap = check_moment(v, d, f.(Float64.(theta)), z)
                @test abs(gain(v) - 2) < 1.0e-6
                @test v.instrument_rank == 1 && v.projected_condition ≈ 1
                println(
                    "angle levels=", length(levels), " form=$key blockrows=$blockrows gain=", gain(v),
                    " relative moment=", gap
                )
            end
        end
    end

    @testset "Products beyond Float32 range before either projection" begin
        for scale in (2.0f0^70, 2.0f0^(-80)), blockrows in (0, 1, 4)
            u = scale .* repeat(Float32[1, 2, -1, -2], 4)
            z = scale .* repeat(Float32[1, -1, 1, -1], 4)
            y = repeat(Float32[1, 9, 3, 7], 4)
            d = sample(u, z, y)
            x64, z64 = Float64.(u) .^ 2, Float64.(z) .^ 2
            @test !isfinite(scale * scale) || iszero(scale * scale)
            v = fitone(plant(U(0, 1)^2), d, U(0, 2)^2; blockrows)
            gap = check_moment(v, d, x64, z64)
            @test gain(v) ≈ 2 / Float64(scale)^2 rtol = 2.0e-12
            println("product scale=$scale blockrows=$blockrows gain=", gain(v), " relative moment=", gap)
        end
    end

    @testset "Nested callable signatures and domain errors" begin
        narrow(x::Float32) = x
        pair(x::Float64, y::Float32) = x + y
        positive(x::Float64) = x > 0 ? x : throw(DomainError(x))
        twice(x::Float64, y::Float64) = x + y
        bug(x::Float64) = narrow(x)
        t = basis(:positive, positive, U(0, 1))
        z = basis(:twice, twice, U(0, 2), basis(:positive, positive, U(0, 2)))
        for T in (Float32, Float64), blockrows in (0, 1)
            u = repeat(T[1, 2, 3], 3)
            d = sample(u, reverse(u), 2u)
            v = fitone(plant(t), d, z; blockrows)
            check_moment(v, d, Float64.(u), 2 .* Float64.(reverse(u)))
            for (s, i, key) in (
                    (plant(basis(:only32, narrow, U(0, 1))), z, "only32"),
                    (plant(t), U(0, 2) * basis(:nested, identity, basis(:pair32, pair, U(0, 2), U(0, 2))), "pair32"),
                )
                err = failure(() -> fitone(s, d, i; blockrows))
                @test err isa ArgumentError
                @test occursin(key, sprint(showerror, err)) && occursin("Float64", sprint(showerror, err))
            end
            invalid = sample(-u, reverse(u), 2u)
            err = failure(() -> fitone(plant(t), invalid, z; blockrows))
            @test err isa EstimationError && err.reason === :undefined_term
            @test_throws MethodError fitone(plant(basis(:bug, bug, U(0, 1))), d, z; blockrows)
        end
    end

    @testset "Lagged sensor, two current instruments, independent matrix moments" begin
        y = [0.8f0;repeat(Float32[0.2, 0.7, 0.8], 5)]
        u = [0.0f0;repeat(Float32[0, 1, 1], 5)]
        z1 = [0.0f0;repeat(Float32[1, 1, 0], 5)]
        z2 = [0.0f0;repeat(Float32[0.7, 0.2, 0.8], 5)]
        d = Experiment(y, permutedims(hcat(u, z1, z2)), 0.05)
        s = NARX([adc(Y(1)), U(0, 1)]; contemporaneous = [1])
        X = repeat([1.0 0;0 1;0 1], 5, 1)
        Z = repeat([1.0 0;1 0;0 1], 5, 1)
        yy = Float64.(y[2:end])
        beta = (Z' * X) \ (Z' * yy)
        for blockrows in (0, 2)
            v = fitiv(s, d; instruments = [U(0, 2), adc(U(0, 3))], contemporaneous_instruments = [2, 3], blockrows)
            @test v.rtol === 2eps(Float32) && v.nrows == 15 && v.warmup == 1
            @test only(v.model.equations).coefficients ≈ beta atol = 2.0e-12
            p = predict(v.model, d)
            @test p.status === :ok && all(p.valid[2:end])
            yh = vec(p.values)[2:end]
            @test yh ≈ X * beta atol = 2.0e-12
            @test norm(Z' * (yy - yh), Inf) < 2.0e-12
        end
    end

    @testset "Source cutoff, mixed records and unequal weights" begin
        s = plant(adc(U(0, 1)); warmup = 1)
        function pulse(T, n, level, id)
            x = [T(0.7);repeat(T[0.2f0, 0.7f0, 0.8f0], n)]
            z = [one(T);repeat(T[0, 1, 1], n)]
            sample(x, z, [T(100);level .* z[2:end]]; id)
        end
        for T in (Float32, Float64), blockrows in (0, 1), weight in (:rows, :records)
            ds = [pulse(Float32, 1, 2, "short"), pulse(T, 2, 4, "long")]
            v = fitone(s, ds; blockrows, weighting = weight)
            # The coarsest record decides, also beside one in Float64.
            @test v.rtol == eps(Float32) && v.rtol isa T && v.nrows == 9
            @test gain(v) ≈ (weight === :rows ? 20 / 3 : 6)
            m = sum(ds) do d
                yhat = vec(predict(v.model, d).values)[2:end]
                e = Float64.(d.y[1, 2:end]) .- yhat
                dot(Float64.(d.u[2, 2:end]), e) / (weight === :rows ? 1 : length(e))
            end
            @test abs(m) < 2.0e-12
        end
        u = repeat(Float32[1, prevfloat(1.0f0)], 5)
        z = repeat(Float32[1, -1], 5)
        d = sample(u, z, z)
        for blockrows in (0, 1)
            err = failure(() -> fitone(plant(U(0, 1)), d; blockrows))
            @test err isa EstimationError && err.reason === :weak_instruments
            v = fitone(plant(U(0, 1)), d; blockrows, rtol = 0.0)
            @test v.rtol === 0.0 && 0 < v.strength < eps(Float32)
            @test gain(v) == 2.0^25
            check_moment(v, d, Float64.(u), z)
        end
    end

    @testset "Record weighting keeps existing precision guards" begin
        # Exercise the existing record_weights.jl:52-64 IV contract on both widths.
        for T in (Float32, Float64), factor in (1, 33), blockrows in (0, 16)
            a = T(factor) * nextfloat(zero(T))
            u = repeat(T[a, -a], 512)
            d = Experiment(u, u, 1.0)
            err = failure(() -> fitiv(NARX([U(1)]), d; instruments = [U(1)], weighting = :records, blockrows))
            @test err isa EstimationError && err.reason === :underflow
        end
        m = nextfloat(0.0f0)
        for blockrows in (0, 2)
            x = repeat(Float32[1, -1], 4)
            for (u, z, y) in ((m * x, x, x), (x, m * x, x), (x, x, m * x))
                d = sample(u, z, y)
                err = failure(() -> fitone(plant(U(0, 1)), d; weighting = :records, blockrows))
                @test err isa EstimationError && err.reason === :underflow
            end
            # 1/sqrt(16) maps 4m to exactly one minimum Float32 subnormal.
            u = repeat(Float32[4m, -4m], 8)
            exact = sample(u, u, 2u)
            v = fitone(plant(U(0, 1)), exact; weighting = :records, blockrows, min_strength = 1.0)
            @test v.weighting === :records && gain(v) ≈ 2
            check_moment(v, exact, Float64.(u), u)
            # Wide-only terms remain usable. A precision guard cannot replace
            # a weighted value by a rounded projection, zero, or infinity.
            for scale in (2.0f0^70, 2.0f0^(-80))
                d = sample(scale * x, scale * x, fill(2.0f0, length(x)))
                r = fitone(plant(U(0, 1)^2), d, U(0, 2)^2; weighting = :records, blockrows, min_strength = 1.0)
                col = Float64.(d.u[1, :]) .^ 2
                check_moment(r, d, col, col)
            end
        end
    end
end
end
