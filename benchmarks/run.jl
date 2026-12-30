# Run from the package root. Every result directory must be new.
include("loaders.jl")
include("models.jl")
using Dates
import LibGit2

# Read only the checkout containing these scripts. An extracted source archive
# inside a different project must never inherit its enclosing repository's ID.
function source_revision(root=dirname(@__DIR__))
    ispath(joinpath(root, ".git")) || return "unavailable"
    repo = LibGit2.GitRepo(root)
    try
        string(LibGit2.head_oid(repo))
    finally
        close(repo)
    end
end

function csvline(io,args...)
    fields = [isnothing(a) || ismissing(a) ? "" : string(a) for a in args]
    any(x->occursin(r"[,\r\n]",x),fields) && error("Unsafe CSV value")
    println(io,join(fields,","))
end
function write_toml(path,data)
    open(io->TOML.print(io,data; sorted=true),path,"w")
end

function train_models(folder,s,amp,train,external)
    scores,budgets = validation(s,train)
    open(joinpath(folder,"validation.csv"),"w") do io
        println(io,"budget,prediction_rmse,simulation_rmse,fit_seconds,fit_bytes")
        for r in scores
            csvline(io,r.budget,r.pred,r.sim,r.seconds,r.bytes)
        end
    end
    names = collect(STANDARD_MODELS)
    if external
        push!(names,"compressed")
        budgets["compressed"] = budgets["selected_simulation"]
    end
    frozen = Dict("system"=>s, "amplitude"=>amp,"models"=>names, "budgets"=>budgets,
        "domain"=>DOMAIN[s], "n_init"=>RULES[s].n, "unit"=>RULES[s].unit,
        "factor"=>RULES[s].factor,"source_sha256"=>dataset_digest(s), "limit"=>LIMIT,
        "prediction_sweep_failed"=>all(r->!isfinite(r.pred),scores),
        "simulation_sweep_failed"=>all(r->!isfinite(r.sim),scores),
        "fold"=>s=="mirror" ? "fit realizations 1:3, validate 4:6" : "chronological 80/20",
        "weighting"=>"pooled rows after independent warm-up", "randomness"=>"none",
        "files"=>Dict(name=>filedigest(joinpath(@__DIR__,name))
                      for name in ("models.jl","run.jl","loaders.jl","readers.jl","compressed.jl")))
    config = joinpath(folder,"frozen.toml")
    write_toml(config,frozen)
    models = map(names) do kind
        timed = @timed fitkind(s,kind,train,get(budgets,kind,0))
        m = timed.value
        save_model(joinpath(folder,kind*".toml"),m)
        open(joinpath(folder,kind*".txt"),"w") do io
            println(io,equation(m))
            for (j,q) in enumerate(m.equations)
                println(io,"output=",j," rank=",q.rank," condition=",q.condition,
                        " selected=",q.selected," stop=",q.stop)
                println(io,"path=",q.path)
            end
        end
        (;kind,m,seconds=timed.time,bytes=timed.bytes)
    end
    models,filedigest(config)
end

function evaluate(folder,s,amp,models,config,test)
    rule = RULES[s]
    n = rule.n
    open(joinpath(folder,"scores.csv"),"w") do scores
        open(joinpath(folder,"summary.csv"),"w") do summary
            open(joinpath(folder,"residuals.csv"),"w") do resid
                println(scores,"system,amplitude,split,model,trial,output,unit,n_init,scored,finite,first_invalid,status,rmse,mae,bias,p95,fit_percent,terms,fit_seconds,fit_bytes,simulation_seconds,simulation_bytes,dataset_sha256,config_sha256,prediction_sha256")
                println(summary,"system,amplitude,model,test,unit,rmse")
                println(resid,"model,trial,output,input,lag,residual_acf,input_corr,squared_residual_acf,squared_input_corr")
                for item in models
                    kind,m = item.kind,item.m
                    checkpoison(m,test,n)
                    allscores = Float64[]
                    for d in test
                        timed = @timed blind_simulation(m,d,n)
                        result = timed.value
                        @assert result.initialization == n
                        p = Matrix{Float64}(result.values[:,n+1:end])
                        if !isnothing(result.first_invalid)
                            p[:,result.first_invalid-n:end] .= NaN
                        end
                        path = joinpath(folder,"$(kind)__$(d.id).f64")
                        write(path,reinterpret(UInt8,vec(p)))
                        values = metrics(result,d)
                        diag = diagnostics(result,d; maxlag=10)
                        for (j,v) in enumerate(values)
                            push!(allscores,v.rmse)
                            csvline(scores,s,amp,"test",kind,d.id,j,rule.unit,n,v.n,v.nfinite,
                                result.first_invalid,result.status,v.rmse,v.mae,v.bias,v.p95,v.fit,
                                count(!iszero,m.equations[j].coefficients),item.seconds,item.bytes,
                                timed.time,timed.bytes,dataset_digest(s),config,filedigest(path))
                            r = diag[j]
                            for k in 0:10, i in axes(d.u,1)
                                csvline(resid,kind,d.id,j,i,k,r.acf[k+1],r.input[i,k+1],
                                        r.squared_acf[k+1],r.squared_input[i,k+1])
                            end
                        end
                        s!="mirror" && csvline(summary,s,amp,kind,d.id,rule.unit,only(values).rmse)
                    end
                    s=="mirror" && csvline(summary,s,amp,kind,"all",rule.unit,avg(allscores))
                end
            end
        end
    end
end

function study(root,out,s,amp,external)
    folder = mkpath(joinpath(out,s,amp))
    training = loadsplit(root,s,"train",amp)
    models,config = train_models(folder,s,amp,[x.d for x in training],external)
    # First use of test arrays is after model selection, refitting and persistence.
    testing = loadsplit(root,s,"test",amp)
    @assert isempty(intersect([x.y_sha for x in training],[x.y_sha for x in testing]))
    open(joinpath(folder,"signals.csv"),"w") do io
        println(io,"trial,samples,raw_Ts,model_Ts,max_time_jitter,dropped,u_sha,y_sha")
        for x in vcat(training,testing)
            csvline(io,x.d.id,length(x.d),x.raw_Ts,x.d.Ts,x.jitter,0,x.u_sha,x.y_sha)
        end
    end
    evaluate(folder,s,amp,models,config,[x.d for x in testing])
    filedigest(joinpath(folder,"frozen.toml")) == config || error("Configuration changed")
    println(read(joinpath(folder,"summary.csv"),String))
end

function main(args)
    length(args)>=2 || error("usage: julia --project=. benchmarks/run.jl CACHE NEW_RUN [systems...] [--compressed]")
    root,out = abspath.(args[1:2])
    ispath(out) && error("Run directory must be new")
    isdir(root) || error("No cache. Run benchmarks/fetch.jl first.")
    external = "--compressed" in args
    systems = filter(!=("--compressed"),args[3:end])
    isempty(systems) && append!(systems,SYSTEMS)
    all(in(SYSTEMS),systems) && allunique(systems) || error("Unknown or repeated system")
    mkpath(out)
    BLAS.set_num_threads(1)
    commit = source_revision()
    write_toml(joinpath(out,"run.toml"),Dict("julia"=>string(VERSION),"git"=>commit,
        "utc"=>string(now(UTC)),"systems"=>systems,"compressed"=>external,
        "os"=>string(Sys.KERNEL),"arch"=>string(Sys.ARCH),"blas"=>string(BLAS.get_config()),
        "blas_threads"=>BLAS.get_num_threads(),"threads"=>Threads.nthreads(),
        "code"=>Dict(basename(p)=>filedigest(p) for p in readdir(joinpath(@__DIR__,"..","src");join=true) if endswith(p,".jl"))))
    failures = String[]
    for s in systems, amp in amplitudes(s)
        try
            study(root,out,s,amp,external)
        catch err
            err isa InterruptException && rethrow()
            push!(failures,"$s/$amp")
            message = sprint(showerror,err,catch_backtrace())
            write(joinpath(out,s,amp,"FAILED.txt"),message)
            @error "Study failed" s amp message
        end
    end
    isempty(failures) || error("Failed studies: $(join(failures,", "))")
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    "--compressed" in ARGS && include("compressed.jl")
    main(ARGS)
end

