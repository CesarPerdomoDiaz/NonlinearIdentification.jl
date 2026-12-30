# Synthetic pressure measurements in two sessions with one shared zero error.
# Use the optional metrology project. No dependency is loaded by the core.
using DataFrames, Unitful, Measurements, Tables, NonlinearIdentification, Test

module PressureLog
using DataFrames, Unitful, Measurements, NonlinearIdentification

function logbook()
    # The SAME calibration variable appears in every reading. Independent
    # draws per row would imply a different instrument model.
    zero_error = measurement(0.0,12.0) * u"Pa"
    log = DataFrame(run=String[], clock=typeof(1u"ms")[],
                    command=typeof(1u"mV")[], pressure=typeof(zero_error)[])
    for run in ("fit", "check")
        u = 0.
        p = 3.
        for k in 0:159
            v = round(Int,1000*sin(k/7+(run=="check" ? 0.9 : 0.0)))
            if k > 0
                p = 0.7p + 0.9 + 0.2u + 0.05u^2
            end
            push!(log,(run,20k*u"ms",v*u"mV",1000p*u"Pa" + zero_error))
            u = v/1000
        end
    end
    allowmissing!(log,:pressure)
    log.pressure[67] = missing
    log
end

function prepare(log)
    # Convert to explicit units before stripping them. Keep one row per
    # original timestamp and a sidecar of the correlated sensor readings.
    pressure = passmissing_pressure.(log.pressure)
    # This logger records integer milliseconds relative to each reset.
    # Choose the nearest Float64 second only after verifying that rounding
    # back to the logger ticks preserves every original timestamp.
    seconds = Float64.(ustrip.(u"s",log.clock))
    round.(Int,1000 .* seconds) == ustrip.(u"ms",log.clock) ||
        throw(ArgumentError("rebase the measurement clock to preserve millisecond ticks"))
    tbl = DataFrame(run=log.run,
                    seconds=seconds,
                    command=ustrip.(u"V",log.command),
                    pressure=Measurements.value.(pressure))
    data = split_gaps(tbl,0.02;outputs=:pressure,inputs=:command,
                      time=:seconds,run=:run,yunits="kPa",uunits="V",
                      min_samples=3,id="bench")
    (;pressure,tbl,data)
end

passmissing_pressure(p) = ismissing(p) ? missing : ustrip(u"kPa",p)

function study(log=logbook())
    info = prepare(log)
    # Keep both segments of the first acquisition together. No row from
    # the second session enters fitting, including its initial condition.
    groups = [only(unique(info.tbl.run[r])) for r in info.data.ranges]
    train = info.data.records[groups .== "fit"]
    held = only(info.data.records[groups .== "check"])
    spec = NARX([constant(),Y(1),U(1),U(1)^2])
    model = fit(spec,train)
    replay = simulate(model,held.u;history=prefix(held,model.warmup))
    result = only(metrics(replay,held))
    (;info,groups,model,replay,result)
end
end

@testset "Pressure log, units and calibration dependence" begin
    raw = PressureLog.logbook()
    r = PressureLog.study(raw)
    @test Tables.istable(typeof(r.info.tbl))
    @test r.info.data.ranges == [1:66,68:160,161:320]
    @test r.groups == ["fit","fit","check"]
    @test r.info.tbl.seconds[3] ≈ 0.04
    @test eltype(r.info.tbl.seconds) === Float64
    @test round.(Int,1000 .* r.info.tbl.seconds) == ustrip.(u"ms",raw.clock)
    shifted = copy(raw)
    # At 2^59 ms adjacent Float64 millisecond values are 128 ms apart.
    shifted.clock .+= (2^59)*u"ms"
    @test_throws ArgumentError PressureLog.prepare(shifted)
    @test r.info.tbl.command[3] ≈ ustrip(u"V",raw.command[3])
    @test r.info.tbl.pressure[1] ≈ 3.0
    @test ismissing(r.info.tbl.pressure[67])
    a,b = r.info.pressure[1:2]
    @test Measurements.uncertainty(a) ≈ 0.012
    @test iszero(Measurements.uncertainty(a-b))
    @test Measurements.uncertainty((a+b)/2) ≈ 0.012
    @test_throws Unitful.DimensionError ustrip(u"kPa",raw.command[1])
    @test only(r.model.equations).coefficients ≈ [0.9,0.7,0.2,0.05] atol=1e-12
    @test r.result.n == 159 && r.result.rmse < 1e-12
    @test r.replay.yunits == ["kPa"]
    # Re-expressing measurements in compatible units leaves the estimate unchanged.
    converted = copy(raw)
    converted.command = uconvert.(u"V",raw.command)
    converted.clock = uconvert.(u"s",raw.clock)
    converted.pressure = map(x -> ismissing(x) ? missing : uconvert(u"MPa",x), raw.pressure)
    q = PressureLog.study(converted)
    @test q.info.data.ranges == r.info.data.ranges
    @test only(q.model.equations).coefficients ≈ only(r.model.equations).coefficients atol=1e-12
    @test Measurements.uncertainty(q.info.pressure[1]) ≈ 0.012
    @test q.result.rmse < 1e-12
    println(equation(r.model))
    println("Held replay RMSE = ",r.result.rmse," kPa on ",r.result.n," targets")
end
