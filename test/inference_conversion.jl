using Test, NonlinearIdentification

@testset "Known zero, missing input and signal conversion failure" begin
    # Half of the smallest Float64 subnormal rounds to zero. A subnormal
    # that survives conversion is a valid sample, including at the boundary.
    tiny = BigFloat(nextfloat(0.0))
    model = DirectModel(Model(NARX([U(1)]), Experiment([1.0, 2.0], [1.0, 2.0], 1.0), [1.0]), 1)
    for x in (tiny / 2, -tiny / 2, big"1e500")
        online = OnlineQR(NARX([U(1)]), Experiment([1.0], [1.0], 1.0))
        push!(online, 1.0, 1.0; timestamp = 0)
        @test_throws ArgumentError push!(online, x, 1.0; timestamp = 1)
        @test_throws ArgumentError push!(online, [1.0], [x]; timestamp = 1)
        @test online.last_time == 0 && online.seen == 1
        push!(online, 2.0, 2.0; timestamp = 1)
        @test online.nrows == 1
        u = BigFloat[1, x, 2]
        @test_throws ArgumentError Experiment([1, 2, 3], u, 1.0)
        @test_throws ArgumentError Experiment(u, nothing, 1.0)
        @test_throws ArgumentError InputPlan(u, 1.0; id = "bound", issued_at = -Inf)
        @test_throws ArgumentError InputPlan([(origin = 2, issued_at = 1.0, values = [x])], 1.0; id = "bound")
        @test_throws ArgumentError forecast(model, [0.0], [x])
        @test_throws ArgumentError forecast(model, [x], [1.0])
        split = split_gaps([1, 2, 3], u, 1.0)
        @test split.ranges == [1:1, 3:3]
        @test split.dropped == [(index = 2, reason = :invalid_signal)]
        a = align_input(1:3, 1:3, u; received_at = 1:3, max_age = 1)
        @test a.status == [:ok, :invalid, :ok] && ismissing(a.values[2])
        @test a.source[2] == 2 && a.age[2] == 0
        @test forecast(model, [0.0, 0.0], a.values[1:2]).reason === :unknown_input
        @test forecast(model, [0.0, 0.0, 0.0], a.values).values == [2.0]
    end
    u = BigFloat[0, -tiny, tiny]
    valid = Experiment([0, 1, 2], u, 1.0; id = "valid")
    @test vec(valid.u) == Float64.(u)
    @test align_input(1:3, 1:3, u; received_at = 1:3, max_age = 0).status == fill(:ok, 3)
    @test forecast(model, [0.0], [tiny]).values == [nextfloat(0.0)]
    fixed = InputPlan(u, 1.0; id = "valid", issued_at = -Inf)
    @test only(fixed.blocks) == valid.u
    @test_throws ArgumentError Experiment([0, 1], [missing, 1], 1.0)
    @test_throws ArgumentError Experiment([0, 1], ["x", "y"], 1.0)

    # Keep Float32 arithmetic with nullable columns. Raw windows are checked
    # before scaling, including when some output samples are undelivered.
    d = Experiment(Float32[0, 1, 4, 9, 16, 25], Float32[1, 2, 3, 4, 5, 6], 1.0)
    a = align_input(1:3, [1, 3], Float32[1, 3]; received_at = [1, 3], max_age = 0)
    @test a.status == [:ok, :stale, :ok]
    for preprocess in (:none, :standardize)
        m = fitdirect(NARX([U(1)^2]), d; horizon = 1, preprocess)
        @test forecast(m, Float64[], a.values[1:2]; output_age = 2).reason === :unknown_input
        q = forecast(m, Float64[], a.values; output_age = 3)
        @test q.status === :ok && q.values == forecast(m, d; origin = 3, output_age = 3).values
        @test eltype(q.values) === (preprocess === :none ? Float32 : Float64)
    end
end
