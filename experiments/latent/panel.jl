# Separate entry point. Merely including this file never starts a panel.
using SHA, LinearAlgebra, NonlinearIdentification
include("latent.jl")
include("fixtures.jl")
include("juliacontrol_adapter.jl")

module ActuatorPanel
using SHA, LinearAlgebra
import Main: Latent, DevSignals, JuliaControlAdapter, NonlinearIdentification
const G = Latent.LatentPlant
const fitpem = JuliaControlAdapter.fit_pem
const ARMS = (:saturation,:linear)

function uniform(seed,device,label,i)
    digest = sha256("$seed/$device/$label/$i")
    x = foldl((u,b)->(u<<8)+b,view(digest,1:6);init=UInt64(0))
    ldexp(Float64(x)+0.5,-48)
end

function record(seed,i,band,arm)
    u(label,j) = uniform(seed,i,label,j)
    a,c,b = (lo + (hi-lo)*u("plant",k-1) for (k,(lo,hi)) in
             enumerate(((0.64,0.86),(0.18,0.48),(0.10,0.24))))
    n = band == :train ? 386 : 258
    phases = ntuple(k->u("$band-phase",k-1),3)
    v = G.command(band,phases,n)
    draw(j) = u("$band-shock",j)
    normal(j) = sqrt(-2log(draw(2j))) * cospi(2draw(2j+1))
    noise = [normal(3t+r) for r in 0:2, t in 0:n-3]
    G.generate((a,c,b),v,noise;arm)
end

cell(v) = ismissing(v) || isnothing(v) ? "NA" : string(v)
line(io,args...) = println(io,join(cell.(args),'\t'))
function report_fit(io,i,arm,r)
    w = r.cost
    θ = isnothing(r.fit) ? (missing,missing,missing) : r.fit.θ
    p = isnothing(r.fit) || isnothing(r.fit.state) ? (missing,missing,missing) : r.fit.state
    radius = isnothing(r.fit) ? missing : r.fit.radius
    line(io,i,arm,r.method,r.status,θ...,p...,radius,w.attempts,w.design_rank,w.ls_solves,
         w.transitions,w.observations,w.cap,w.iterations,w.f_calls,w.g_calls,
         w.convergence,w.seconds,w.bytes,w.gc_seconds)
    r.status === :ok || println(stderr,(; i,arm,r.method,r.status,r.detail))
end

function report_score(io,paths,i,arm,r)
    line(io,i,arm,r.method,r.endpoint,r.status,r.n,r.nfinite,r.first_failed,r.rmse,r.p95,r.bias)
    for (tick,v) in zip(r.targets,r.values)
        line(paths,i,arm,r.method,r.endpoint,tick,v)
    end
    r.status === :ok || println(stderr,(; i,arm,r.method,r.endpoint,r.status,r.detail))
end

digest(path) = bytes2hex(open(sha256,path))

function panel(dest,devices,getrecord)
    # Fit the whole roster before requesting any changed-band observations.
    frozen = Dict{Tuple{Int,Symbol},Any}()
    ledger = joinpath(dest,"fits.tsv")
    open(ledger,"w") do io
        line(io,split("device arm method status t1 t2 t3 a c b radius attempts rank solves transitions observations cap iterations f_calls g_calls convergence seconds bytes gc_seconds")...)
        for i in devices, arm in ARMS
            fits = Latent.fit_all(getrecord(i,:train,arm);pem=fitpem)
            all(r -> r.status !== :not_run && r.cost.attempts == 1, fits) ||
                error("incomplete fit roster")
            frozen[i,arm] = fits
            foreach(r -> report_fit(io,i,arm,r), fits)
            flush(io)
        end
    end
    hash = digest(ledger)
    write(joinpath(dest,"fit.sha256"),hash*"\n")
    println("Training ledger ",hash)
    flush(stdout)
    open(joinpath(dest,"scores.tsv"),"w") do io
        open(joinpath(dest,"traces.tsv"),"w") do paths
            line(io,split("device arm method endpoint status n nfinite first_failed rmse p95 bias")...)
            line(paths,split("device arm method endpoint tick value")...)
            for i in devices, arm in ARMS
                rows = Latent.score_all(frozen[i,arm],getrecord(i,:changed,arm))
                @assert length(rows)==6
                foreach(r -> report_score(io,paths,i,arm,r),rows)
                flush(io)
                flush(paths)
            end
        end
    end
    @assert digest(ledger) == hash
    for name in ("scores.tsv","traces.tsv")
        println(name," ",digest(joinpath(dest,name)))
    end
end

function main(args)
    length(args) in (2,3) || error("use --fixture DIR or --registered DIR SEED")
    mode,dest = args[1:2]
    fixture = mode == "--fixture" && length(args)==2
    fixture || (mode == "--registered" && length(args)==3 &&
                occursin(r"^[0-9a-f]{64}$",args[3])) || error("invalid arguments")
    isabspath(dest) && !ispath(dest) || error("use a new absolute destination")
    @assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
    @assert realpath(pathof(NonlinearIdentification)) ==
        realpath(joinpath(@__DIR__,"..","..","src","NonlinearIdentification.jl"))
    versions = JuliaControlAdapter.versions()
    @assert Tuple(versions) == (v"2.14.0",v"0.8.10",v"1.9.26")
    println((;VERSION,versions,blas=BLAS.get_config(),cpu=Sys.CPU_NAME))
    # Exercise decimal addressing without invoking the assessment generator.
    @assert uniform("demo",1,"train-phase",0) == (0x8d946acae68c + 0.5)/2.0^48
    samples(i,band,arm) = DevSignals.fixture(band;arm)
    mkdir(dest)
    if fixture
        return panel(dest,1:1,samples)
    end
    for arm in ARMS
        f = Latent.fit_all(samples(1,:train,arm);pem=fitpem)
        @assert all(r->r.status===:ok,Latent.score_all(f,samples(1,:changed,arm)))
    end
    write(joinpath(dest,"attempt.txt"),args[3]*"\n")
    panel(dest,1:20,(i,band,arm)->record(args[3],i,band,arm))
end
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && ActuatorPanel.main(ARGS)
