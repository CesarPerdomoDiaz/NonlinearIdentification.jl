using Test, NonlinearIdentification

@testset "Physical origin zero has an exact deadline" begin
    t = 2.0^30 + 1
    g = eps(t)
    for (first_time, dt, late, excess) in (
            (t, 5g / 4, t - g, g / 4),
            (1.0, 0.1, 0.9, 2.0^-55),
            (1.0, 1.0, nextfloat(0.0), nextfloat(0.0)),
        )
        d = Experiment(zeros(2), ones(2), dt; id = "clock", timestamps = [first_time, first_time + dt])
        m = Model(NARX([U(0)]; contemporaneous = [1]), d, [1.0])
        Q = Rational{BigInt}
        @test Q(late) - Q(first_time) + Q(dt) == Q(excess)
        fixed(at, bound) = InputPlan([42.0, 43.0], dt; id = d.id, issued_at = at, clock_tolerance = bound)
        varying(at, bound) = InputPlan(
            [
                (origin = 0, issued_at = at, values = [42.0]),
                (origin = 1, issued_at = first_time, values = [43.0]),
            ],
            dt; id = d.id, clock_tolerance = bound
        )
        for plan in (fixed, varying)
            @test_throws ArgumentError predict(m, d; plan = plan(late, 0.0))
            @test_throws ArgumentError predict(m, d; plan = plan(late, prevfloat(excess)))
            @test_throws ArgumentError scorecard(m, d; plans = plan(late, 0.0), simulation = false)
            early = predict(m, d; plan = plan(prevfloat(late), 0.0))
            @test early.status === :ok && early.lateness == 0 && !(:late_inputs in early.warnings)
            @test predict(m, d; plan = plan(-Inf, 0.0)).lateness == 0
            good = plan(late, excess)
            result = predict(m, d; plan = good)
            @test vec(result.values) == [42.0, 43.0]
            @test result.lateness == excess && :late_inputs in result.warnings
            replay, issued = scorecard(m, d; plans = good, simulation = false)
            @test replay.lateness == 0 && issued.lateness == excess
            @test :late_inputs in issued.warnings
            @test predict(m, d; first_origin = 1, plan = plan(late, 0.0)).lateness == 0

            # Even with a cached parent clock, local zero here is true origin zero.
            seg = NonlinearIdentification._plan_segment(plan(late, 0.0), d, 1:2, d.id)
            @test_throws ArgumentError predict(m, d; plan = seg)
        end
    end

    # A later segment has a measured origin at the previous row, including jitter.
    d = Experiment(zeros(4), ones(4), 1.0; timestamps = [0.0, 1.02, 2.0, 3.0], atol = 0.05)
    sub = NonlinearIdentification._validation_segment(d, 3:4)
    m = Model(NARX([U(0)]; contemporaneous = [1]), d, [1.0])
    function segment(at)
        p = InputPlan(
            [
                (origin = 2, issued_at = at, values = [7.0]),
                (origin = 3, issued_at = 2.0, values = [8.0]),
            ], 1.0; id = d.id
        )
        NonlinearIdentification._plan_segment(p, d, 3:4, sub.id)
    end
    @test vec(predict(m, sub; plan = segment(1.02)).values) == [7.0, 8.0]
    @test_throws ArgumentError predict(m, sub; plan = segment(nextfloat(1.02)))

    # A finite pre-record deadline can be below the Float64 range.
    huge = floatmax(Float64)
    neg = Experiment([0.0], [1.0], huge; timestamps = [-huge])
    memoryless = Model(NARX([U(0)]; contemporaneous = [1]), neg, [1.0])
    prior = InputPlan([1.0], huge; id = neg.id, issued_at = -Inf)
    @test predict(memoryless, neg; plan = prior).lateness == 0
    @test_throws ArgumentError predict(
        memoryless, neg;
        plan = InputPlan([1.0], huge; id = neg.id, issued_at = -huge)
    )
end

@testset "Future timestamps are usable before evaluating equations" begin
    t = 2.0^30 + 1
    g = eps(t)
    calls = Ref(0)
    count_calls(v) = (calls[] += 1; v + 1)
    # The first period repeats a timestamp. The second skips a tick by
    # more than half a period even though the extension is increasing.
    for dt in (3g / 4, 5g / 4)
        d = Experiment([1.0, 2.0], dt; timestamps = [t, t + g])
        m = Model(NARX([basis(:count, count_calls, Y(1))]), d, [1.0])
        @test_throws ArgumentError forecast(m, d; horizon = 2)
        @test_throws ArgumentError simulate(m, 4; history = prefix(d, 2))
        @test calls[] == 0
        local_d = Experiment([1.0, 2.0], dt; timestamps = [0.0, dt])
        for p in (forecast(m, local_d; horizon = 2), simulate(m, 4; history = prefix(local_d, 2)))
            @test p.timestamps == [0.0, dt, 2dt, 3dt]
            @test p.status === :ok && p.values[1, 3:4] == [3.0, 4.0]
            @test Experiment([1.0, 2.0, 3.0, 4.0], dt; timestamps = p.timestamps).timestamps == p.timestamps
        end
        calls[] = 0
    end
    # Check the measured-to-generated join, a zero-length prefix, and overflow.
    for (start, period) in ((t, g / 4), (floatmax(Float64), floatmax(Float64)))
        d = Experiment([1.0], period; timestamps = [start])
        m = Model(NARX([constant()]), d, [1.0])
        @test_throws ArgumentError forecast(m, d; horizon = 1)
        for n in 0:1
            @test_throws ArgumentError simulate(m, 2; history = prefix(d, n))
        end
    end
    d = Experiment([1.0], floatmax(Float64))
    m = Model(NARX([constant()]), d, [1.0])
    @test_throws ArgumentError simulate(m, 3)
    jitter = Experiment([0.0, 1.0], 1.0; timestamps = [0.0, 1.02], atol = 0.05)
    law = Model(NARX([Y(1)]), jitter, [1.0])
    for p in (forecast(law, jitter; horizon = 2), simulate(law, 4; history = prefix(jitter, 2)))
        @test p.timestamps == [0.0, 1.02, 2.0, 3.0]
    end
end

@testset "Complete nullable simulation controls keep their precision" begin
    d = Experiment(zeros(Float32, 2), fill(1.0f6, 2), 1.0)
    m = Model(NARX([U(0), constant()]; contemporaneous = [1]), d, Float32[64, -64_000_000])
    u = [1.0e6 + 1 / 64, 1.0e6 - 1 / 64]
    v = Union{Missing, Float64}[u...]
    @test u == v
    @test_throws ArgumentError simulate(m, Union{Missing, Float64}[u[1], missing])
    plain = simulate(m, u)
    @test vec(plain.values) == [1.0, -1.0]
    @test predict(m, Experiment(d.y, v, 1.0)).values == plain.values
    limited = simulate(m, u; limit = 0.5)
    @test limited.status === :diverged && limited.first_invalid == 1
    @test_throws ArgumentError simulate(m, BigFloat[big"1e-500", 1])
    @test_throws ArgumentError simulate(m, Real[big"1e-500", 1.0])
    @test eltype(simulate(m, Any[1.0f0, 2.0f0]).values) === Float32
    for x in (v, reshape(v, 1, :), view(v, 1:2), Any[u...], Real[u...])
        q = simulate(m, x)
        @test q.values == plain.values && eltype(q.values) === Float64
        stopped = simulate(m, x; limit = 0.5)
        @test stopped.status === limited.status && stopped.first_invalid == 1
        @test stopped.failed_step == limited.failed_step && stopped.valid == limited.valid
        @test stopped.warnings == limited.warnings && isequal(stopped.values, limited.values)
    end
    @test eltype(simulate(m, Union{Missing, Float32}[1, 2]).values) === Float32

    counts = Float64.(2^24 .+ [0, 0, 1, 2, 3])
    delivered = align_input(0:4, 0:4, counts; received_at = 0:4, max_age = 0)
    @test all(==(:ok), delivered.status)
    enc = Experiment(zeros(Float32, 2), fill(Float32(2^24), 2), 1.0)
    delta = Model(NARX([U(1), U(2)]), enc, Float32[1, -1])
    h = prefix(enc, 2)
    dense = simulate(delta, counts; history = h)
    aligned = simulate(delta, delivered.values; history = h)
    @test aligned.values[1, 3:5] == [0.0, 1.0, 1.0]
    @test eltype(aligned.values) === Float64 && isequal(aligned.values, dense.values)
    @test aligned.valid == dense.valid && aligned.warnings == dense.warnings
end

@testset "Generated steps near a trigger and an epoch boundary" begin
    for (start, dt, n) in ((-5.0, 0.1, 56), (-1.0, 0.01, 105))
        d = Experiment([1.0], dt; timestamps = [start])
        m = Model(NARX([Y(1)]), d, [1.0])
        for p in (forecast(m, d; horizon = n - 1), simulate(m, n; history = prefix(d, 1)))
            @test all(diff(p.timestamps) .> 0)
            @test first(p.timestamps) < 0 < last(p.timestamps)
            @test p.timestamps == [start + (k - 1) * dt for k in 1:n]
        end
    end
    # The anchor's resolution must never allow a half-period discrepancy.
    epoch = 2.0^31 + 1
    step = eps(epoch)
    d = Experiment([1.0], 2step / 3; timestamps = [epoch])
    m = Model(NARX([Y(1)]), d, [1.0])
    @test_throws ArgumentError forecast(m, d; horizon = 1)
    @test_throws ArgumentError simulate(m, 2; history = prefix(d, 1))
end
