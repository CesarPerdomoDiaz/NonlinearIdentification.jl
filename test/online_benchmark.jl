using Test
include(joinpath(@__DIR__, "..", "examples", "online_benchmark.jl"))

@testset "Online QR burst timing and numerical checks" begin
    immediate = OnlineBenchmark.bench(2048,1)
    delayed = OnlineBenchmark.bench(2048,32)
    @info "Online QR smoke benchmark" immediate delayed
    for r in (immediate, delayed)
        @test r.rows == 2043
        @test r.delivery_ns.count == 1920 ÷ r.block
        @test r.snapshot_ns.count == 60
        for d in (r.delivery_ns,r.snapshot_ns)
            @test 0 <= d.p50 <= d.p95 <= d.p99 <= d.worst
            @test d.budget_ns == 1_000_000
            @test 0 <= d.over_budget <= d.count
            @test (d.worst > d.budget_ns) == (d.over_budget > 0)
        end
        @test r.retained_bytes.reachable >= r.retained_bytes.numeric == 704
        @test r.delivery_bytes_per_sample >= 0
        @test r.bytes_per_snapshot >= 0
        @test length(r.forecast_errors) == 3
        @test maximum(r.forecast_errors) < 1e-10
        @test r.coefficient_error < 1e-10
    end
    @test immediate.coefficients == delayed.coefficients
    @test OnlineBenchmark.latency(collect(100:-1:1),95) ==
        (count=100,p50=50,p95=95,p99=99,worst=100,budget_ns=95,over_budget=5)

    # At t=144, sample 140 exists but its response arrives only at t=160.
    y,u = OnlineBenchmark.signals(256)
    before = OnlineBenchmark.replay(y,u,32,Val(true))
    y[140] += 100
    after = OnlineBenchmark.replay(y,u,32,Val(true))
    @test before.initial == after.final == immediate.retained_bytes == delayed.retained_bytes
    @test before.forecasts[1] == after.forecasts[1]
    @test abs(before.forecasts[2]-after.forecasts[2]) > 1e-8
    @test_throws ArgumentError OnlineBenchmark.bench(255,1)
    @test_throws ArgumentError OnlineBenchmark.bench(257,32)
    @test_throws ArgumentError OnlineBenchmark.bench(512,0)
    @test_throws ArgumentError OnlineBenchmark.bench(512,1;budget_ns=0)
end
