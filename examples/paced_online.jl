# See docs/paced_online.md. One synthetic host study takes about 49 minutes.
if !isdefined(@__MODULE__, :OnlineProfile)
    include("online_profile.jl")
end
module PacedOnline
using NonlinearIdentification, LinearAlgebra, SHA
import ..OnlineProfile as OP
import ..OnlineBenchmark as OB
using ..DelayedOnline: SPEC

const PERIOD = 1_000_000
const Event = NTuple{6,Int}
elapsed(epoch) = Int(time_ns()-epoch)

function trace(y,u,block)
    n = length(y)
    n >= 256 && n%32==0 && block in (1,32) && length(u)==n ||
        throw(ArgumentError("invalid study shape"))
    rows = Vector{Event}(undef,n-128+(n-128)÷32)
    pred = zeros((n-128)÷32)
    state = OnlineQR(SPEC, Experiment([0.],[0.],1.); horizon=3)
    OB.deliver!(state,y,u,128,128)
    i = j = 0
    epoch = time_ns()
    for t in 129:n
        push_due = t%block==0
        forecast_due = t%32==16
        (push_due || forecast_due) || continue
        while elapsed(epoch)<(t-128)*PERIOD
            # Fixed wall schedule. Do not shift later releases on overruns.
        end
        if push_due
            start = elapsed(epoch)
            gc = Base.gc_time_ns()
            for k in t-block+1:t
                push!(state,y[k],u[k];timestamp=k)
                stop = elapsed(epoch)
                i += 1
                rows[i] = (0,k,start,stop,Int(Base.gc_time_ns()-gc),state.nrows)
            end
        end
        if forecast_due
            state.nrows == (t÷block)*block-5 || error("incorrect label prefix")
            start = elapsed(epoch)
            gc = Base.gc_time_ns()
            j += 1
            pred[j] = OB.snapshot(state,u,t)
            stop = elapsed(epoch)
            i += 1
            rows[i] = (1,t,start,stop,Int(Base.gc_time_ns()-gc),state.nrows)
        end
    end
    @assert i==length(rows) && j==length(pred) && state.nrows==n-5
    (;rows,pred,coefficients=only(fit(state).model.equations).coefficients)
end

function verify(run,y,u,block)
    n = length(y)
    bytes = OP.replay(y,u,block,Val(false))
    run.pred == bytes.pred && run.coefficients == bytes.coefficients ||
        error("allocation pass disagreement")
    m = length(run.pred)
    for j in (1,cld(m,2),m)
        t = 144+32*(j-1)
        b = OB.reference(y,u,(t÷block)*block)
        abs(run.pred[j]-dot(b,[1.,u[t],u[t-1],u[t-2]^2])) <= 1e-9 ||
            error("dense forecast disagreement")
    end
    norm(run.coefficients-OB.reference(y,u,n),Inf)<=1e-9 ||
        error("dense coefficient disagreement")
    true
end

function study(dir)
    Threads.nthreads()==1 && BLAS.get_num_threads()==1 || error("use one thread")
    mkdir(dir) # preserve prior attempts
    manifest = String[]
    for i in 1:5, n in (2048,32768,262144), block in (isodd(i) ? (1,32) : (32,1))
        file = joinpath(dir,"$i-$n-$block.csv")
        @info "Starting case" i n block
        y,u = OB.signals(n)
        verify(trace(y[1:256],u[1:256],block),y[1:256],u[1:256],block)
        run = trace(y,u,block)
        open(file,"w") do io
            println(io,"kind,k,start_ns,finish_ns,gc_ns,nrows_after")
            for row in run.rows
                println(io,join(row,","))
            end
        end
        verify(run,y,u,block)
        digest = bytes2hex(open(SHA.sha256,file))
        push!(manifest,digest*"  "*basename(file))
    end
    write(joinpath(dir,"verified"),join(manifest,"\n")*"\n")
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    PacedOnline.BLAS.set_num_threads(1)
    @info "Paced host" VERSION Sys.CPU_NAME Sys.KERNEL Threads.nthreads() PacedOnline.BLAS.get_config()
    PacedOnline.study(only(ARGS))
end
