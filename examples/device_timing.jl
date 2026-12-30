# Time one saved direct model on the computer that will run it.
#
#     julia --threads=1 --project=. examples/device_timing.jl MODEL PERIOD BUDGET SECONDS OUT
#
# PERIOD is the sample period, BUDGET the time allowed from the arrival of a
# sample to the finished forecast, both in seconds. docs/device_timing.md
# explains what the result means.
module DeviceTiming
using NonlinearIdentification, Dates, LinearAlgebra, Printf, Random, SHA, TOML

bad(message) = throw(ArgumentError(message))
rank(x,q) = x[ceil(Int,q*length(x))]                        # nearest rank, x sorted
quantiles(x) = (s=sort(x); Dict("p50" => rank(s,1//2),"p95" => rank(s,19//20),"p99" => rank(s,99//100),"worst" => last(s)))

# Plausible values are enough, because the same terms are evaluated for any of them.
function signals(m,n)
    rng = Xoshiro(1)
    draw(names,center,scale) = center.+scale.*randn(rng,length(names),n)
    s = m.scaling
    isnothing(s) && return draw(m.model.ynames,0,1),draw(m.model.unames,0,1)
    draw(m.model.ynames,s.ycenter,s.yscale),draw(m.model.unames,s.ucenter,s.uscale)
end

shift!(window,x,k) = (copyto!(window,1,window,size(window,1)+1,length(window)-size(window,1)); window[:,end].=view(x,:,k))

# Each sample is due at a fixed time. A late forecast does not move the next one.
function measure(m,y,u,period,ticks)
    w = m.warmup
    a,b = y[:,1:w],u[:,1:w]
    start,finish,gc = zeros(Int,ticks),zeros(Int,ticks),zeros(Int,ticks)
    values = zeros(size(y,1),ticks)
    epoch = time_ns()
    for k in 1:ticks
        while time_ns()-epoch < k*period end
        start[k] = time_ns()-epoch
        before = Base.gc_time_ns()
        shift!(a,y,w+k)
        shift!(b,u,w+k)
        values[:,k] = forecast(m,a,b).values
        finish[k] = time_ns()-epoch
        gc[k] = Base.gc_time_ns()-before
    end
    (;start,finish,gc,values)
end

function streak(missed)
    longest = now_ = 0
    for x in missed
        now_ = x ? now_+1 : 0
        longest = max(longest,now_)
    end
    longest
end

allocated(m,a,b) = (forecast(m,a,b); @allocated forecast(m,a,b))

function main(args)
    length(args) == 5 || bad("give MODEL PERIOD BUDGET SECONDS OUT")
    path,out = args[1],args[5]
    period_s,budget_s,seconds = parse.(Float64,args[2:4])
    all(x -> isfinite(x) && x > 0,(period_s,budget_s,seconds)) || bad("period, budget and duration must be positive")
    period,budget = round(Int,1e9period_s),round(Int,1e9budget_s)
    ticks = round(Int,seconds/period_s)
    period > 0 && ticks >= 20 || bad("measure at least 20 periods of at least 1 ns")
    ispath(out) && bad("$out exists. Keep earlier runs and choose a new folder")
    m = load_model(path)
    m isa DirectModel || bad("save a model from fitdirect")
    y,u = signals(m,m.warmup+ticks)
    mkpath(out)
    declared = Dict("model" => abspath(path),"model_sha256" => bytes2hex(open(sha256,path)),"period_s" => period_s,"budget_s" => budget_s,
        "seconds" => seconds,"declared_utc" => string(now(UTC)),"cpu" => Sys.cpu_info()[1].model,"system" => string(Sys.MACHINE),
        "kernel" => Sys.isunix() ? readchomp(`uname -sr`) : string(Sys.windows_version()),
        "julia" => string(VERSION),"threads" => Threads.nthreads(),"blas_threads" => BLAS.get_num_threads())
    # Windows has no load average and Julia reports zeros there.
    Sys.iswindows() || (declared["load_average"] = collect(Sys.loadavg()))
    open(io -> TOML.print(io,declared;sorted=true),joinpath(out,"declared.toml"),"w")
    measure(m,y[:,1:m.warmup+20],u[:,1:m.warmup+20],1000,20)  # compile first
    GC.gc()
    r = measure(m,y,u,period,ticks)
    for k in (1,cld(ticks,2),ticks)
        window = k+1:k+m.warmup
        isequal(r.values[:,k],forecast(m,y[:,window],u[:,window]).values) || error("forecast $k used other samples")
    end
    a,b = y[:,1:m.warmup],u[:,1:m.warmup]
    due = period .* (1:ticks)
    latency = r.finish .- due
    missed = latency .> budget
    summary = Dict{String,Any}("ticks" => ticks,"misses" => count(missed),"longest_streak" => streak(missed),"within_budget" => !any(missed),
        "latency_ns" => quantiles(latency),"computation_ns" => quantiles(r.finish .- r.start),"start_delay_ns" => quantiles(r.start .- due),
        "ticks_with_gc" => count(>(0),r.gc),"bytes_per_forecast" => allocated(m,a,b))
    open(joinpath(out,"ticks.csv"),"w") do io
        println(io,"tick,due_ns,start_ns,finish_ns,gc_ns")
        foreach(k -> println(io,k,',',due[k],',',r.start[k],',',r.finish[k],',',r.gc[k]),1:ticks)
    end
    open(io -> TOML.print(io,summary;sorted=true),joinpath(out,"summary.toml"),"w")
    @printf("%d forecasts, one every %g s, budget %g s\n",ticks,period_s,budget_s)
    for (label,key) in (("From sample to forecast","latency_ns"),("Computation alone","computation_ns"),("Delay of the start","start_delay_ns"))
        q = summary[key]
        @printf("  %-24s p50 %.3g  p95 %.3g  p99 %.3g  worst %.3g ms\n",label,(q[k]/1e6 for k in ("p50","p95","p99","worst"))...)
    end
    println("  Late: $(summary["misses"]) of $ticks, at most $(summary["longest_streak"]) in a row. ",
            summary["within_budget"] ? "This run stayed within the budget." : "This run did not stay within the budget.")
    summary
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    DeviceTiming.BLAS.set_num_threads(1)
    DeviceTiming.main(ARGS)
end
