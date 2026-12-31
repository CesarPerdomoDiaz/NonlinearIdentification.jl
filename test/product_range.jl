using Test, NonlinearIdentification

# The exact small-signal multiplier here is known without evaluating the
# polynomial numerically. The neutral form has the same physical multiplier.
function growth_case(N, T; neutral = false, n = 16)
    degree, x = T === Float32 ? (149, T(1 / 2)) : (179, T(1 / 64))
    neutral && (x = one(T))
    u = repeat(T[x, 11 / 8, inv(x)], 1, n)
    y = ones(T, n)
    for k in 2:n
        y[k] = T(77 / 64) * y[k - 1]
    end
    trial = N.Experiment(y, u, 0.125)
    term = N.U(1, 1)^degree * N.U(1, 2) * N.U(1, 3)^degree * N.Y(1)
    spec = N.NARX([term])
    model = N.Model(spec, trial, T[7 / 8])
    return (; trial, spec, model)
end

function direct_product(N, T, factors)
    u = reshape(T[factors...], :, 1)
    d = N.Experiment(T[0], u, 1.0)
    term = prod(N.U(0, j) for j in axes(u, 1))
    s = N.NARX([term]; contemporaneous = collect(axes(u, 1)))
    model = N.Model(s, d, T[1])
    x = only(N.designmatrix(s, d).X)
    p = N.simulate(model, u)
    @assert p.status === :ok
    return (; x, value = only(p.values))
end

@testset "Polynomial range and terminal rounding" begin
    for T in (Float32, Float64)
        @testset "Known gain and fit $T" begin
            (; trial, spec, model) = growth_case(NonlinearIdentification, T)
            neutral = growth_case(NonlinearIdentification, T; neutral = true).record
            p = simulate(model, trial.u; history = prefix(trial, 1))
            @test p.status === :ok && p.values[1, 2] == T(77 / 64)
            @test p.values[:, 2:end] ≈ trial.y[:, 2:end] rtol = 16eps(T)
            @test predict(model, trial).values[:, 2:end] ==
                predict(model, neutral).values[:, 2:end]
            X = designmatrix(spec, trial).X
            @test X == designmatrix(spec, neutral).X
            @test vec(X) == T(11 / 8) .* vec(trial.y[:, 1:(end - 1)])
            dense = fit(spec, trial)
            blocked = fit(spec, trial; blockrows = 3)
            online = fit(push!(OnlineQR(spec, trial), trial))
            for m in (dense, blocked, online)
                @test only(only(m.equations).coefficients) ≈ T(7 / 8) rtol = 16eps(T)
                @test predict(m, neutral).values[1, 2] ≈ T(77 / 64) rtol = 16eps(T)
            end
        end
        @testset "Final subnormals and rescue $T" begin
            tiny = nextfloat(zero(T))
            bigpower = ldexp(one(T), T === Float32 ? 127 : 1023)
            a, b = T === Float32 ? (-74, -75) : (-537, -537)
            u1, u2 = ldexp(one(T), a), ldexp(T(11 / 8), b)
            # Some exact answers round to zero, others to a nonzero subnormal.
            # The last case lies just below the 1.5-unit rounding boundary.
            cases = (
                (tiny, T(1.375)), (tiny, T(0.5)), (tiny, T(1.5)),
                (tiny, T(1.375), T(8)), (-tiny, T(1.375), T(8)),
                (tiny, T(0.5), T(2)), (tiny, T(0.5), T(3)),
                (tiny, T(-0.25), T(2)), (tiny, T(2), T(1.5)),
                (tiny, T(1), ldexp(one(T), precision(T) - 1) - one(T)),
                (u1, u2, bigpower), (-u1, u2, bigpower),
                (tiny, tiny, bigpower, bigpower),
                (tiny, T(1.5) + 2eps(T), prevfloat(one(T), 3)),
            )
            for factors in cases
                exact = setprecision(BigFloat, 256) do
                    T(prod(BigFloat(x) for x in factors))
                end
                out = direct_product(NonlinearIdentification, T, factors)
                @test isequal(out.x, exact)
                @test out.value == exact
            end
            @test direct_product(NonlinearIdentification, T, last(cases)).x == tiny
            # A correctly representable final column may consist entirely
            # of subnormals. It must remain usable by the ordinary LS path.
            u = T[tiny tiny tiny tiny; 0.5 0.5 0.5 0.5; 2 4 6 8]
            d = Experiment(tiny .* T[1, 2, 3, 4], u, 1.0)
            s = NARX([U(0, 1) * U(0, 2) * U(0, 3)]; contemporaneous = [1, 2, 3])
            @test vec(designmatrix(s, d).X) == vec(d.y)
            @test only(only(fit(s, d).equations).coefficients) ≈ one(T) rtol = 8eps(T)
        end
        @testset "Single-pass callbacks and final range failures $T" begin
            tiny = nextfloat(zero(T))
            seen = Int[]
            function runterm(vals)
                empty!(seen)
                u = ones(T, 1, 1)
                d = Experiment(T[0], u, 1.0)
                fe = [basis(Symbol("x", i), x -> (push!(seen, i); vals[i]), U(0)) for i in eachindex(vals)]
                s = NARX([prod(fe)]; contemporaneous = [1])
                p = simulate(Model(s, d, T[1]), u)
                @test seen == collect(eachindex(vals))
                p
            end
            @test only(runterm(T[tiny, 1.375, 2, 4]).values) == 11tiny
            @test iszero(only(runterm(T[tiny, 1.375, 0, 4]).values))
            @test iszero(only(runterm(T[tiny, 1.375, 4, -0.0]).values))
            for bad in (
                    T[tiny, 1.375, Inf, 0], T[tiny, 1.375, 0, NaN],
                    T[tiny, 1.375, floatmax(T), floatmax(T), floatmax(T)],
                    T[floatmax(T), 2],
                )
                p = runterm(bad)
                @test p.status === :diverged && :nonfinite in p.warnings
            end
            d = Experiment(T[1], T[floatmax(T)], 1.0)
            err = try
                designmatrix(NARX([U(0)^2]; contemporaneous = [1]), d)
            catch e
                e
            end
            @test err isa EstimationError && err.reason === :undefined_term
        end
    end
end
