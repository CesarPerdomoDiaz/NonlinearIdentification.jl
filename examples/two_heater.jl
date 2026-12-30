# Run manually with the two byte-exact public files in docs/two_heater.md.
using NonlinearIdentification, SHA

function read_heater(path, digest, id)
    bytes = read(path)
    header = collect(codeunits("blob $(length(bytes))\0"))
    bytes2hex(sha1(vcat(header,bytes))) == digest || error("unexpected TCLab input for $id")
    lines = readlines(IOBuffer(bytes))
    length(lines) == 202 || error("incomplete acquisition")
    samples = hcat([parse.(Float64,split(line,',')) for line in lines[2:end]]...)
    size(samples) == (5,201) && all(isfinite,samples) || error("invalid data")
    intervals = diff(samples[1,:])
    all(t -> 2.75 <= t <= 3.25,intervals) || error("bad acquisition interval")
    println((;id, interval_seconds=extrema(intervals)))
    # Nominal Ts=3 s. Only step indices enter this fit. Timing jitter is reported above.
    Experiment(samples[4,:],samples[2:3,:],3.;id,ynames="T1",yunits="degC",
               unames=["H1","H2"],uunits=["%","%"])
end

function check_heater(paths)
    length(paths) == 2 || error("pass training and assessment data.txt paths in order")
    train = read_heater(paths[1],"b34ac66c551257f0c173adbe30c95f28b5e023a9","GEKKO")
    test = read_heater(paths[2],"98a8e0097fc2c64cb5cd516c18735702434ef412","Hybrid")
    expected = readlines(joinpath(@__DIR__,"two_heater_reference.csv"))[2:end]
    base = [constant(), Y(1), U(1,1), U(1,2)]
    index = 0
    worst = 0.0
    for terms in (base, [base; Y(1)^2])
        m = fitdirect(NARX(terms),train; horizon=4,preprocess=:standardize)
        for row in cadence_report(m,test;stride=4)
            index += 1
            ref = parse.(Float64,split(expected[index],','))
            @assert [length(terms),coalesce(row.offset,-1),row.n] == ref[1:3]
            errors = abs.([row.rmse,row.p99,row.baseline_rmse,row.baseline_p99] .- ref[4:end])
            worst = max(worst,maximum(errors))
            println(row)
        end
    end
    @assert index == length(expected) == 10
    @assert worst <= 1e-8
    println((;worst,units="degC"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_heater(ARGS)
end
