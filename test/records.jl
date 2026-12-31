using Test
using NonlinearIdentification

@testset "Explicit axes and owned metadata" begin
    y = [2.0, 3.0]
    u = [1 2; 3 4; 5 6]
    d = Experiment(
        y, u, 0.02; id = 17, ynames = :rate, yunits = "rad/s",
        unames = [:speed, :power, :brake], uunits = ["m/s", "W", ""],
        availability = [:measured, :forecast, :scheduled], timestamps = [1.0, 1.02]
    )
    @test size(d.y) == (1, 2) && size(d.u) == (3, 2)
    @test d.id == "17" && d.ynames == ["rate"]
    @test d.unames == ["speed", "power", "brake"]
    @test d.yunits == ["rad/s"] && d.uunits == ["m/s", "W", ""]
    @test d.availability == [:measured, :forecast, :scheduled]
    other = Experiment(y, permutedims(u), 0.02; orientation = :samples)
    @test other.u == d.u && other.y == d.y
    @test other.availability == fill(:measured, 3)
    y[1] = 100
    u[1] = 100
    @test d.y[1] == 2 && d.u[1] == 1
    h = prefix(d, 1)
    @test h.t0 == 1 && h.timestamps == [1.0]
    @test !hasproperty(h, :u) && h.y == d.y[:, 1:1]
    d.y[1] = 99
    d.ynames[1] = "changed"
    @test h.y[1] == 2 && h.ynames == ["rate"]
    @test length(prefix(d, 0)) == 0
    @test_throws ArgumentError prefix(d, -1)
    @test_throws ArgumentError prefix(d, length(d) + 1)
    a = Experiment(Float32[1, 2], 0.1)
    @test a isa Experiment{Float32}
    @test size(a.u) == (0, 2) && isempty(a.availability)
    @test Experiment(Float32[1, 2], Float32[2, 3], 0.1) isa Experiment{Float32}
    @test Experiment(Float32[1, 2], [2.0, 3.0], 0.1) isa Experiment{Float64}
end

@testset "Reject malformed records before constructing lags" begin
    y = [1.0, 2.0, 3.0]
    for bad in (nothing, missing, NaN, Inf, 0.0, -0.5)
        @test_throws ArgumentError Experiment(y, y, bad)
    end
    @test_throws ArgumentError Experiment(y, y, 0.1; orientation = :guess)
    @test_throws ArgumentError Experiment(y, y, 0.1; availability = :unknown)
    @test_throws ArgumentError Experiment(y, y, 0.1; ynames = :speed, unames = :speed)
    @test_throws ArgumentError Experiment(y, y, 0.1; ynames = :speed, id = "")
    @test_throws ArgumentError Experiment(y, [NaN, 2, 3], 0.1)
    @test_throws ArgumentError Experiment([missing, 2, 3], y, 0.1)
    @test_throws ArgumentError Experiment(Float64[], Float64[], 0.1)
    @test_throws DimensionMismatch Experiment(y, zeros(3, 1), 0.1)
    @test_throws DimensionMismatch Experiment(y, y, 0.1; unames = ["a", "b"])
    @test_throws DimensionMismatch Experiment(y, y, 0.1; timestamps = [0, 1])
    @test_throws ArgumentError Experiment(y, y, 0.1; timestamps = [0, 0.1, 0.3])
    @test_throws ArgumentError Experiment(y, y, 0.1; timestamps = [0, 0.1, 0.1])
    @test_throws ArgumentError Experiment(y, y, 0.1; timestamps = [0, 0.1, 0.3], atol = 0.1)
    epoch = [1.583e9, 1.583e9 + 0.1, 1.583e9 + 0.2]
    d = Experiment(y, y, 0.1; timestamps = epoch, id = "a")
    @test d.timestamps == epoch
    NI = NonlinearIdentification
    @test NI._records(d) == [d]
    @test_throws ArgumentError NI._records([])
    @test_throws ArgumentError NI._records([d, d])
    @test_throws ArgumentError NI._records([d, Experiment(y, y, 0.1; yunits = "s")])
    @test_throws ArgumentError NI._records([d, Experiment(y, y, 0.1; unames = "power")])
    @test_throws ArgumentError NI._records([d, Experiment(y, y, 0.2)])
    scheduled = Experiment(y, y, 0.1; availability = :scheduled)
    @test_throws ArgumentError NI._records([d, scheduled])
    @test isnothing(NI._checklayout(d, prefix(scheduled, 2)))
end

@testset "Gap boundaries and sample audit" begin
    t = [0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, NaN, 5.0]
    z = Union{Float64, Missing}[1, 2, 3, 4, 5, missing, 7, 8, 9, 10, NaN, 12, 13]
    log = split_gaps(z, 1:13, 1; timestamps = t, min_samples = 2, id = "run")
    @test log.ranges == [1:3, 4:5, 7:8, 9:10]
    @test [r.id for r in log.records] == ["run[1-3]", "run[4-5]", "run[7-8]", "run[9-10]"]
    @test [r.timestamps for r in log.records] == [t[r] for r in log.ranges]
    @test getproperty.(log.dropped, :index) == [6, 11, 12, 13]
    @test getproperty.(log.dropped, :reason) ==
        [:invalid_signal, :invalid_signal, :invalid_time, :short_segment]
    @test log.breaks == [(index = 4, reason = :irregular_step), (index = 9, reason = :clock_reset)]
    @test length(log.dropped) + sum(length, log.records) == length(t)
    @test isempty(split_gaps([NaN, missing], nothing, 1).records)
    @test_throws ArgumentError split_gaps([1.0, 2.0], nothing, 1; min_samples = 0)
end

if Base.get_extension(NonlinearIdentification, :NonlinearIdentificationTablesExt) !== nothing
    @testset "Table column order and time" begin
        table = (t = [10.0, 10.5, 11.0], y = [1.0, 2.0, 3.0], u = [7.0, 9.0, 8.0], v = [5.0, 4.0, 3.0])
        d = from_table(table, 0.5; outputs = :y, inputs = [:v, :u], time = :t)
        @test d.u == [5 4 3; 7 9 8] && d.unames == ["v", "u"]
        @test d.timestamps == table.t
        @test size(from_table(table, 0.5; outputs = "y").u) == (0, 3)
        @test_throws ArgumentError from_table(table, 0.5; outputs = :y, inputs = :y)
        @test_throws ArgumentError from_table(table, 0.5; outputs = :z)
    end
end

@testset "Grid drift is caught before a valid record reaches scoring" begin
    t = [0.0, 1.006, 2.012, 3.018]
    y = [1.0, 2.0, 3.0, 4.0]
    @test_throws ArgumentError Experiment(y, 1.0; timestamps = t, atol = 0.01)
    audit = split_gaps(y, nothing, 1.0; timestamps = t, atol = 0.01)
    @test audit.ranges == [1:2, 3:4]
    @test audit.breaks == [(index = 3, reason = :clock_drift)]
    for d in audit.records
        m = Model(NARX([Y(1)]), d, [1.0])
        @test only(metrics(simulate(m, d.u; history = prefix(d, 1)), d)).rmse == 1
    end
    stamps = collect(0.0:11.0) .+ [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.009, 0.003, -0.003, -0.009, 0.0, 0.0]
    d = Experiment(collect(1.0:12.0), 1.0; timestamps = stamps, atol = 0.01)
    fold = NonlinearIdentification._validation_segment(d, 7:12)
    @test fold.timestamps ≈ collect(6.0:11.0)
    @test d.timestamps == stamps
end

@testset "Every tenth reading" begin
    u = repeat([0.4, -1.0, 2.0, 0.3, -0.7, 1.1], inner = 20)
    y = zeros(120)
    for k in 2:120
        y[k] = 0.98y[k - 1] + 0.1u[k - 1]
    end
    d = Experiment(y, u, 0.1; id = "run", ynames = "speed", yunits = "m/s", unames = "valve")
    t = Experiment(d, 1:10:120)
    @test (t.Ts, length(t), t.id) == (1.0, 12, "run[1-111]") && t.timestamps == d.timestamps[1:10:120]
    @test (t.y, t.u, t.ynames, t.yunits, t.unames) == (d.y[:, 1:10:120], d.u[:, 1:10:120], d.ynames, d.yunits, d.unames)
    # The input holds its value in between, so the slower equation follows from the fast one.
    @test coef(fit(NARX([Y(1), U(1)]), t)) ≈ [0.98^10, 0.1sum(0.98^i for i in 0:9)]
    @test Experiment(d, 11:10:120).origin.start == 11
    same = Experiment(d, 5:1:50)
    @test same.Ts == 0.1 && same.id == "run[5-50]" && same.y == Experiment(d, 5:50).y
    # A clock that wanders stays within the tolerance that it needs.
    wandering = Experiment(y, u, 0.1; timestamps = [0.1(k - 1) + 0.01sin(k) for k in 1:120], atol = 0.02)
    thin = Experiment(wandering, 1:10:120)
    @test thin.timestamps == wandering.timestamps[1:10:120] && 0.02 <= thin.atol < 0.5
    @test_throws "count upwards" Experiment(d, 120:-10:1)
    @test_throws "within 1 to 120" Experiment(d, 1:10:200)
    @test_throws "or thin it out" Experiment(d, [1, 5, 9])
end
