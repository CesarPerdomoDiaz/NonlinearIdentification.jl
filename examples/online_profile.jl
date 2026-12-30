# See docs/online_profile.md for the fixed measurement protocol.
if !isdefined(@__MODULE__, :OnlineBenchmark)
    include("online_benchmark.jl")
end

module OnlineProfile
using LinearAlgebra, NonlinearIdentification
using ..OnlineBenchmark: deliver!, reference, signals, latency
using ..DelayedOnline: SPEC

const LIMIT = 1_000_000  # ns, descriptive only

function project(model,u,t)
    f = forecast(model, Float64[], view(u,t-2:t); output_age=3)
    f.status === :ok || error("failed online forecast")
    only(f.values)
end

# Read the process GC counter inside the outer clock interval. Fit and
# forecast share a boundary. Write traces only after both clocks stop.
function delivery(::Val{true},state,y,u,t,block)
    w0 = time_ns()
    g0 = Base.gc_time_ns()
    deliver!(state,y,u,t,block)
    g1 = Base.gc_time_ns()
    w1 = time_ns()
    (Int(w1-w0), Int(g1-g0))
end
function delivery(::Val{false},state,y,u,t,block)
    @allocated deliver!(state,y,u,t,block)
end

function snapshot(::Val{true},state,u,t)
    w0 = time_ns()
    g0 = Base.gc_time_ns()
    model = fit(state)
    g1 = Base.gc_time_ns()
    w1 = time_ns()
    pred = project(model,u,t)
    g2 = Base.gc_time_ns()
    w2 = time_ns()
    ((Int(w1-w0),Int(g1-g0)), (Int(w2-w1),Int(g2-g1)), pred)
end
function snapshot(::Val{false},state,u,t)
    a = @allocated (model = fit(state))
    b = @allocated (pred = project(model,u,t))
    (a,b,pred)
end

function replay(y,u,block,mode::Val{timed}) where timed
    n = length(y)
    T = timed ? Tuple{Int,Int} : Int
    updates = Vector{T}(undef,(n-128)÷block)
    fits = Vector{T}(undef,(n-128)÷32)
    forecasts = similar(fits)
    pred = zeros(length(fits))
    state = OnlineQR(SPEC, Experiment([0.],[0.],1.); horizon=3)
    for t in block:block:128
        deliver!(state,y,u,t,block)
    end
    for t in 129:n
        if t % block == 0
            updates[(t-128)÷block] = delivery(mode,state,y,u,t,block)
        end
        if t % 32 == 16
            state.nrows == (t÷block)*block-5 || error("incorrect delivery prefix")
            j = (t-128)÷32+1
            fits[j], forecasts[j], pred[j] = snapshot(mode,state,u,t)
        end
    end
    state.nrows == n-5 || error("incomplete replay")
    (;updates,fits,forecasts,pred,coefficients=only(fit(state).model.equations).coefficients)
end

function summarize(times,allocations)
    wall, gc = first.(times), last.(times)
    residual = max.(0,wall .- gc)
    raw = latency(wall,LIMIT)
    net = latency(residual,LIMIT)
    with_gc = count((wall .> LIMIT) .& (gc .> 0))
    (;events=raw.count, p99=raw.p99, worst=raw.worst, gc_ns=sum(gc),
      gc_events=count(>(0),gc), clipped=count(gc .> wall),
      over_with_gc=with_gc, over_no_gc=raw.over_budget-with_gc,
      residual_over=net.over_budget, residual_p99=net.p99, residual_worst=net.worst,
      bytes_per_call=sum(allocations)/raw.count)
end

function measure(n::Int,block::Int)
    n >= 256 && n % 32 == 0 && block in (1,32) ||
        throw(ArgumentError("choose a multiple of 32 >= 256 and block 1 or 32"))
    y,u = signals(n)
    for mode in (Val(true), Val(false))
        replay(y[1:256],u[1:256],block,mode)
    end
    run = replay(y,u,block,Val(true))
    bytes = replay(y,u,block,Val(false))
    run.pred == bytes.pred || error("allocation pass changed predictions")
    run.coefficients == bytes.coefficients || error("allocation pass changed final coefficients")
    m = length(run.pred)
    forecast_error = maximum((1,cld(m,2),m)) do j
        t = 144+32*(j-1)
        b = reference(y,u,(t÷block)*block)
        abs(run.pred[j] - dot(b,[1.,u[t],u[t-1],u[t-2]^2]))
    end
    coefficient_error = norm(run.coefficients-reference(y,u,n),Inf)
    max(forecast_error,coefficient_error) <= 1e-9 || error("online/batch disagreement")
    combined = map((a,b) -> a .+ b, run.fits,run.forecasts)
    kernels = (delivery=summarize(run.updates,bytes.updates),
               fit=summarize(run.fits,bytes.fits),
               forecast=summarize(run.forecasts,bytes.forecasts),
               snapshot=summarize(combined,bytes.fits .+ bytes.forecasts))
    (;kernels,forecast_error,coefficient_error)
end

function study(io=stdout)
    header = true
    for i in 1:5, n in (2048,32768,262144), block in (isodd(i) ? (1,32) : (32,1))
        r = measure(n,block)
        for (kernel,s) in pairs(r.kernels)
            row = (;i,n,block,kernel,s...,r.forecast_error,r.coefficient_error)
            header && println(io,join(keys(row),","))
            header = false
            println(io,join(values(row),","))
        end
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    OnlineProfile.BLAS.set_num_threads(1)
    @info "Online profile" VERSION Sys.CPU_NAME Sys.KERNEL Threads.nthreads() OnlineProfile.BLAS.get_config()
    OnlineProfile.study()
end
