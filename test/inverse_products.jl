module InverseProductTests
using Test, NonlinearIdentification

function unresolved(d, terms, c, at)
    m = Model(NARX(terms), d, c)
    @test all(iszero, innovations(m, d))
    p = innovation_check(m, d)
    @test p.status === :underresolved && p.first_invalid == at
    return @test isnan(p.peak_gain) && isnan(p.tail_gain)
end

@testset "Cancellation in the inverse innovation response" begin
    # The only origin is k=2. The exact first multiplier is -t² and the
    # following 95 multipliers are -(3+t)/2. Evaluate the original scalar
    # inverse in rational arithmetic independently of the probe.
    t = big(1) // 2^27
    c = Float64(1 + t)
    u = fill(-0.5, 98)
    u[2] = Float64(1 - t)
    d = Experiment(zeros(98), u, 1.0)
    g = big(1) // 1
    for i in 2:97
        g *= (1 + t) * Rational{BigInt}(u[i]) - 1
    end
    @test c * u[2] == 1.0 && (1 + t) * (1 - t) != 1
    @test abs(g) == t^2 * ((3 + t) / 2)^95
    @test 2.972 < abs(g) < 2.973
    e, xu = E(1), E(1) * U(1)
    unresolved(d, [e, xu], [1.0, -c], 3)
    unresolved(d, [xu, e], [-c, 1.0], 3)
    unresolved(d, [e, xu], [nextfloat(1.0, 4), -c], 3)
    # The rounded product by itself is benign away from cancellation.
    ok = Model(NARX([e, xu]), d, [nextfloat(1.0, 16), -c])
    @test innovation_check(ok, d).status === :persistent

    # Place the same multiplication inside a monomial or a user basis.
    x, z = U(1, 1), U(1, 2)
    d2 = Experiment(zeros(98), permutedims([fill(c, 98) u]), 1.0)
    for term in (
            e * x * z, e * basis(:mul, *, x, z),
            basis(:moving, (v, a, b) -> v * (a * b), e, x, z),
        )
        unresolved(d2, [e, term], [1.0, -1.0], 3)
    end

    # A product rounded at step two only cancels at step three, when
    # both current multiplications are exact. The true tail exceeds one.
    a, b = fill(1.5, 100), zeros(100)
    a[4:6] = [c, Float64(1 - t), 1.0]
    b[6] = 1.0
    delayed = Experiment(zeros(100), permutedims([a b]), 1.0)
    @test t^2 * (big(3) // 2)^93 > 1
    unresolved(delayed, [x * e, z * E(3)], [-1.0, 1.0], 7)

    # A Float32 callback can round its output before the Float64
    # difference quotient. The exposed product still resolves this gain.
    h = 2.0f0^-13
    v = fill(-0.5f0, 50)
    v[2] = 1.0f0 - h
    single = Experiment(zeros(Float32, 50), v, 1.0)
    weights = Float32[1, -(1 + h)]
    visible = Model(NARX([e, xu]), single, weights)
    result = innovation_check(visible, single)
    @test result.status === :persistent && result.horizon == 48
    @test result.tail_gain ≈ Float64(h)^2 * (1.5 + Float64(h) / 2)^47 rtol = 2.0e-14
    unresolved(single, [e, basis(:mul, *, e, U(1))], weights, 3)

    # Each origin starts with zero change before its own impulse.
    # Only the middle origin encounters the cancellation at input 114.
    middle = fill(-0.5, 322)
    middle[114] = Float64(1 - t)
    unresolved(Experiment(zeros(322), middle, 1.0), [e, xu], [1.0, -c], 115)

    for T in (Float32, Float64)
        # Exact response -1, 0, 1 repeats. The zero must survive the
        # cancellation check so the next lag can restore a nonzero gain.
        trial = Experiment(zeros(T, 99), fill(T(2), 99), 1.0)
        s = NARX([U(1) * E(1), U(1)^2 * E(2), basis(:flat, zero, E(1))])
        m = Model(s, trial, T[0.5, 0.25, 0])
        q = innovation_check(m, trial)
        @test q.status === :persistent && q.tail_gain == q.peak_gain == 1
        @test isnothing(q.first_invalid)

        # A basis with an ordinary non-cancelling gain remains usable.
        m = Model(NARX([basis(:mul, *, E(1), U(1))]), trial, T[0.5])
        @test innovation_check(m, trial).tail_gain ≈ 1
        # A rounded opaque output can be indistinguishable from an exact
        # product even when the exposed coefficient multiplication is exact.
        unresolved(trial, [e, basis(:mul, *, e, U(1))], T[1, -0.5], 3)
    end
end
end
