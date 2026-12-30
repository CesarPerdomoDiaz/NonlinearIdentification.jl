module FieldDiagnosticChecks
using NonlinearIdentification, Test
include(joinpath(@__DIR__,"..","examples","field_diagnostics.jl"))
const D = FieldDiagnostics

@testset "Raw logger to plotted targets" begin
    s = D.study()
    raw = s.raw
    model = s.result.comparison.model
    # Expected raw indices from the logger schedule, independently of split_gaps.
    fragments = [2:12,14:33,37:72,290:300,302:330,331:360]
    expected = reduce(vcat,[f[4:end] for f in fragments])
    @test length(s.rows) == 2*length(expected) == 238
    @test count(<=(72),expected) == 58
    @test [r.row for r in s.rows if r.output == "pressure"] == expected
    @test [r.row for r in s.rows if r.output == "flow"] == expected
    @test all(r -> r.state == :ok && r.run == raw.run[r.row],s.rows)
    @test all(r -> r.origin == r.row-2 && r.packet == r.row-3,s.rows)
    @test all(r -> r.time == raw.t[r.row] == raw.t[r.origin]+0.5,s.rows)
    @test all(r -> raw.ready[r.packet] == r.received <= raw.t[r.origin] < raw.ready[r.origin],s.rows)
    @test all(r -> r.inlet == raw.inlet[r.packet] && r.drive == raw.drive[r.origin],s.rows)
    @test all(r -> r.error == r.measured-r.forecast,s.rows)
    @test model.warmup == 2 && model.horizon == 2
    @test_throws ArgumentError D.summarize(s.rows)
    # A two-column history at each raw origin must give the same physical
    # result as the rolling prediction aligned via scorecard in the report.
    for (j,output,unit,y) in ((1,"pressure","kPa",raw.pressure),(2,"flow","L/min",raw.flow))
        rows = filter(r -> r.output == output,s.rows)
        @test all(r -> r.unit == unit && r.measured == y[r.row] && r.hold == y[r.row-2],rows)
        function direct(k)
            ix = k-3:k-2
            delivered = [i in (331,403) ? i : i-1 for i in ix]
            u = [raw.drive[ix]';raw.inlet[delivered]']
            outputs = [raw.pressure[ix]';raw.flow[ix]']
            forecast(model,outputs,u).values[j]
        end
        @test getproperty.(rows,:forecast) ≈ direct.(expected) rtol=2e-14
        for low in (true,false)
            ix = filter(k -> (raw.drive[k-2] <= 2.5) == low,expected)
            result = only(g for g in s.regimes if g.output == output && g.low == low)
            @test result.n == length(ix) == (low ? 49 : 70)
            @test result.bad == 0
            @test result.rmse ≈ sqrt(sum(k -> (direct(k)-y[k])^2,ix)/length(ix)) atol=1e-13
            @test result.hold ≈ sqrt(sum(k -> (y[k-2]-y[k])^2,ix)/length(ix))
        end
    end

    @testset "Rendered geometry and original clock" begin
        svg = sprint(D.render,s)
        @test startswith(svg,"<svg ") && endswith(strip(svg),"</svg>")
        @test !occursin(r"NaN|\bInf\b|<script|href=",svg)
        for text in ("Pressure (kPa)","Flow (L/min)","Row 13  stale","Row 35  short_segment",
                     "Clock gap before row 331","Packet 20 arrived after the decision",
                     "Forecast  71.9399 kPa","Hold  69.1773 kPa","All targets scored")
            @test occursin(text,svg)
        end
        # Each line belongs to one fragment only. Check both endpoints
        # and every x coordinate, including the two absent ticks before 331.
        lines = collect(eachmatch(r"<polyline data-series=\"(\w+)\" data-fragment=\"(\d+)\" points=\"([^\"]+)\"",svg))
        @test length(lines) == 24
        for (start,offset,run) in ((0,104,"C1"),(12,778,"C2"))
            block = lines[start+1:start+12]
            indices = run == "C1" ? (1:3) : (4:6)
            for (n,item) in enumerate(block)
                f = fragments[indices[mod1(cld(n,2),3)]]
                @test item[1] == (isodd(n) ? "hold" : "forecast")
                points = [parse.(Float64,split(pair,',')) for pair in split(item[3])]
                x = [offset + (4*raw.t[k]+0.5)*568/74 for k in f[4:end]]
                @test length(points) == length(x)
                @test maximum(abs.(first.(points).-x)) <= 0.0051
                if n <= 6
                    y = isodd(n) ? raw.pressure[f[4:end] .- 2] :
                        [r.forecast for r in s.rows if r.output == "pressure" && r.row in f]
                    @test maximum(abs.(last.(points) .- (218 .+ 108 .* (100 .- y)./40))) <= 0.0051
                end
            end
        end
        mktempdir() do dir
            file = joinpath(dir,"new.svg")
            @test D.save(file,s) == file
            @test read(file,String) == svg
            @test_throws ErrorException D.save(file,s)
        end
    end

@testset "Failure markers and denominator" begin
        # A nonfinite square breaks the direct path at target 9. Subsequent
        # targets are still planned, and the next fragment starts afresh.
        bad = deepcopy(raw)
        bad.drive[7] = 1e200
        failed = D.study(bad)
        @test failed.result.status == :forecast_failed
        @test length(failed.rows) == length(s.rows)
        @test getproperty.(failed.rows,:hold) == getproperty.(s.rows,:hold)
        @test count(r -> r.state == :diverged,failed.rows) == 2
        @test all(r -> ismissing(r.forecast) && ismissing(r.error),filter(r -> 9 <= r.row <= 12,failed.rows))
        @test all(r -> r.state == :stopped,filter(r -> 10 <= r.row <= 12,failed.rows))
        @test all(r -> r.state == :ok,filter(r -> r.row > 12,failed.rows))
        @test all(g -> g.low ? g.bad == 0 && isfinite(g.rmse) :
            g.bad == 4 && g.n == 70 && g.rmse == Inf,failed.regimes)
        @test [g.hold for g in failed.regimes] == [g.hold for g in s.regimes]
        svg = sprint(D.render,failed)
        @test occursin("Assessment failed",svg) && occursin("Forecast RMSE  failed",svg)
        @test occursin("origin 7   inlet row 6   forecast —",svg)
        @test !occursin(r"NaN|\bInf\b",svg)
        # A finite trajectory can have a nonfinite residual in one channel.
        extreme = deepcopy(raw)
        extreme.drive[7] = 1.22346e154
        extreme.pressure[9] = -1.75e305
        metric = D.study(extreme)
        r = only(r for r in metric.rows if r.state == :metric_overflow)
        @test r.row == 9 && r.output == "pressure" && ismissing(r.error) && isfinite(r.forecast)
        @test sum(g.bad for g in metric.regimes) == 1
        @test !occursin(r"NaN|\bInf\b",sprint(D.render,metric))
        rejected = deepcopy(raw)
        rejected.drive[150:151] = [1e308,-1e308]
        @test_throws ErrorException D.study(rejected)
    end
end
end
