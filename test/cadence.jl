using NonlinearIdentification, Test

@testset "Forecast cadence and baseline sensitivity" begin
    # Training target at o+2 equals input at o. The fresh record has a
    # periodic input error at one of four origin phases.
    t = Float64.(1:42)
    train = Experiment(t, t .+ 2, 0.01; id="train")
    m = fitdirect(NARX([U(1)]), train; horizon=2)
    u = t .+ 2
    u[1:4:end] .+= 3
    d = Experiment(t, u, 0.01; id="periodic")
    rows = cadence_report(m, d; stride=4)
    pooled, phases = first(rows), rows[2:end]
    @test ismissing(pooled.offset)
    @test pooled.n == 40 == sum(x -> x.n, phases)
    @test pooled.rmse ≈ 1.5
    @test pooled.baseline_rmse == pooled.baseline_p99 == 2
    @test pooled.p99 ≈ 3
    @test pooled.rmse < pooled.baseline_rmse && pooled.p99 > pooled.baseline_p99
    @test [x.offset for x in phases] == 0:3
    @test all(x -> x.n == 10, phases)
    @test first(phases).rmse ≈ 3
    @test all(x -> x.rmse < 1e-10, phases[2:end])
    @test [x.first_target for x in phases] == 3:6
    @test [x.last_target for x in phases] == 39:42
    @test pooled.rmse ≈ only(scorecard(m, d)).rmse
    @test length(cadence_report(m, d)) == 1 + m.horizon

    # Velocity needs two samples. Phases stay anchored to the acquisition,
    # even with unequal group sizes, unequal record lengths and later starts.
    other = Experiment(t[1:9], t[1:9] .+ 2, 0.01; id="clean")
    v = cadence_report(m, [d, other]; stride=4, baseline=:velocity)
    @test length(v) == 10
    @test all(x -> x.baseline_rmse == x.baseline_p99 == 0, v)
    @test [x.n for x in v] == [39,9,10,10,10,6,1,2,2,1]
    @test [x.first_target for x in v[2:5]] == [7,4,5,6]
    @test v[2].rmse ≈ 3
    @test all(x -> x.trial == "clean" && x.rmse < 1e-10, v[6:end])
    @test v[6].last_target == 9
    @test first(v).rmse ≈ sqrt(81/39)
    for stride in (true, 0, -1, 1.5, 41)
        @test_throws ArgumentError cadence_report(m, d; stride)
    end
    @test_throws ArgumentError cadence_report(m, d; baseline=:future)
    @test_throws ArgumentError cadence_report(m, d; limit=10)
    @test_throws ArgumentError cadence_report(m, [d, d])
end

@testset "Cadence baselines use only delivered outputs" begin
    u = collect(1.:12.)
    train = Experiment(u .- 2.,u,0.125;id="train")
    d = Experiment(u,u,0.125;id="separate")
    m = fitdirect(NARX([constant(),U(1)];warmup=3),train;horizon=1,output_age=2)
    immediate = first(cadence_report(m,d))
    delayed = cadence_report(m,d;output_age=2,stride=3)
    @test immediate.baseline_rmse == 1
    @test immediate.rmse ≈ 2
    @test first(delayed).n == immediate.n == 9
    @test all(r -> r.baseline_rmse == r.baseline_p99 == 3 && r.rmse ≈ 2,delayed)
    v = cadence_report(m,d;output_age=2,baseline=:velocity,stride=2)
    @test first(v).first_target == 5 && first(v).n == 8
    @test all(r -> iszero(r.baseline_rmse) && iszero(r.baseline_p99),v)
    lag = fitdirect(NARX([Y(1)]),d;horizon=2)
    @test_throws ArgumentError cadence_report(lag,d;output_age=1)
    for age in (true,-1,1.5,typemax(Int)-1,12)
        @test_throws ArgumentError cadence_report(m,d;output_age=age,baseline=:velocity)
    end
end

include("../examples/offset_table.jl")
@testset "Published table of errors by origin offset" begin
    rows = OffsetTable.table()
    @test OffsetTable.matches(rows,readlines(OffsetTable.STORED))
    pair(r,name) = join((rpad(string(round(r[Symbol(name,x)];digits=3)),5,'0') for x in ("_rmse","_p99"))," / ")
    page = read(joinpath(@__DIR__,"..","docs","src","grouped.md"),String)
    for r in rows
        @test occursin("| $(r.offset) | $(r.n) | $(pair(r,"model")) | $(pair(r,"last")) | $(pair(r,"velocity")) |",page)
    end
end
