module KiteStudy

using NonlinearIdentification, LinearAlgebra, SHA, TOML, Dates, Printf

include("data.jl")
include("models.jl")
include("figures.jl")
include("evaluation.jl")

const NAMES = sort([REFERENCES...,:bilinear8,:persistence,:sim_narx,:tuned_nfir])
const MODELFILES = [string(f,".toml") for f in NAMES]

function codehash()
    root = normpath(joinpath(@__DIR__,"..",".."))
    src = joinpath(root,"src")
    realpath(dirname(pathof(NonlinearIdentification))) == realpath(src) || error("activate the project root")
    paths = [joinpath(root,"Project.toml"); filter(p->endswith(p,".jl"),readdir(src;join=true));
             [joinpath(@__DIR__,f) for f in ("run.jl","data.jl","models.jl","figures.jl",
                       "evaluation.jl","source_fields.txt","validation_blobs.csv","targets.toml")]]
    # Use the exact bytes so an implementation change invalidates a prior freeze.
    bytes2hex(sha256(join([digest(p) for p in paths],"\n")))
end

function contract()
    Dict("source"=>REVISION,"extract"=>CSVHASH,"code"=>codehash(),
         "julia"=>string(VERSION),"blas_threads"=>BLAS.get_num_threads(),
         "fit"=>[1,40],"development"=>[41,55],"validation"=>[56,65],"final"=>[66,87],
         "refit"=>false,"families"=>String.(NAMES),"terms_fixed"=>8,
         "terms_tuned"=>[6,8,10],"delays"=>collect(1:10),
         "preprocessing"=>"pp-ro, wrapped backward rate, realized steering / 100, measured speed",
         "warmup"=>GUARD,"horizons"=>collect(HORIZONS),"runaway_abs_limit"=>LIMIT,
         "failure"=>"infinite whole-cycle loss, no restarts",
         "seed"=>SEED,"bootstrap_blocks"=>[2,3,5],"bootstrap_draws"=>5000)
end

function recordconfig(out,settings)
    open(joinpath(out,"run.toml"),"w") do io
        TOML.print(io,settings;sorted=true)
    end
    return digest(joinpath(out,"run.toml"))
end

function seal(out)
    copycredit(out)
    paths = String[]
    for (dir,_,files) in walkdir(out), f in files
        push!(paths,relpath(joinpath(dir,f),out))
    end
    open(joinpath(out,"SHA256SUMS"),"w") do io
        for p in sort(paths)
            println(io,digest(joinpath(out,p)),"  ",replace(p,'\\'=>'/'))
        end
    end
    digest(joinpath(out,"SHA256SUMS"))
end
copycredit(out) = cp(joinpath(@__DIR__,"ATTRIBUTION.md"),joinpath(out,"ATTRIBUTION.md"))

function checkseal(dir, expected=nothing)
    list = joinpath(dir,"SHA256SUMS")
    actual = digest(list)
    isnothing(expected) || actual==expected || error("incorrect freeze digest")
    included = Set{String}()
    for line in eachline(list)
        hash,name = split(line,"  ";limit=2)
        (isabspath(name) || ".." in splitpath(name)) && error("invalid manifest path")
        digest(joinpath(dir,name)) == hash || error("modified $name")
        push!(included,String(name))
    end
    @assert "run.toml" in included && all("models/$f" in included for f in MODELFILES)
    cfg = TOML.parsefile(joinpath(dir,"run.toml"))
    cfg["protocol"] == contract() || error("code, runtime or settings changed")
    return cfg,actual
end

function prepare(out; raw=nothing)
    start = string(now(UTC))
    records = development()
    data = trial.(records)
    train, dev = data[1:40], data[41:55]
    # All settings and coefficient fits depend only on training data.
    speed = sort(vcat([e.v[GUARD+1:end] for e in records[1:40]]...))
    cuts = [speed[ceil(Int,length(speed)*p)] for p in (1/3,2/3)]
    models,attempts = fitreferences(train)
    pilot = mkdir(joinpath(out,"development"))
    writetable(joinpath(pilot,"grid.csv"),attempts)
    auditrecords(records,pilot)
    results = evaluate(models,records[41:55],pilot,cuts)
    err = checkpilot(models,train,dev,results)
    summarize(results,pilot)
    archive(models,pilot)
    sensitivity(records,pilot)

    # Additional comparisons use only training records, after pilot reproduction.
    comparators!(models,train,out)
    @assert sort(collect(keys(models))) == NAMES
    settings = Dict{String,Any}("protocol"=>contract(),"speed_cuts"=>cuts,
        "max_pilot_difference"=>err,"start_utc"=>start,
        "mode"=>isnothing(raw) ? "pilot" : "validate")
    recordconfig(out,settings)
    archive(models,out)
    for f in NAMES
        # The final command will reload these exact models with trusted callbacks.
        m = load_model(joinpath(out,"models","$f.toml");registry=FUNCTIONS)
        @assert isequal(roll(m,dev[1]).values,roll(models[f].m,dev[1]).values)
    end
    scored = records[41:55]
    if !isnothing(raw)
        scored, checks = nextcycles(raw,56:65)
        @assert first(scored).t[1] > last(records).t[end]
        auditrecords(scored,out; sourcechecks=checks)
    end
    summarize(evaluate(models,scored,out,cuts),out)
    println("Sealed results ",seal(out))
end

function freeze(out,validation)
    cfg,sha = checkseal(validation)
    cfg["mode"] == "validate" || error("must validate 56–65 first")
    @assert cfg["max_pilot_difference"] <= 1e-8
    for f in ("coefficients.csv","selection.csv","source_checks.csv","refinement.csv","early_blocks.csv")
        cp(joinpath(validation,f),joinpath(out,f))
    end
    cp(joinpath(validation,"models"),joinpath(out,"models"))
    cfg["validation_manifest"] = sha
    cfg["mode"] = "frozen"
    cfg["freeze_utc"] = string(now(UTC))
    recordconfig(out,cfg)
    println("Freeze digest ",seal(out))
end

function finalrun(out,frozen,expected,raw)
    cfg,sha = checkseal(frozen,expected)
    cfg["mode"] == "frozen" || error("requires a frozen configuration")
    @assert isfile(joinpath(frozen,"source_checks.csv"))
    # Complete all verification and reload every model before touching final data.
    models = Dict(f=>(m=load_model(joinpath(frozen,"models","$f.toml");
                                   registry=FUNCTIONS),) for f in NAMES)
    cp(joinpath(frozen,"models"),joinpath(out,"models"))
    cp(joinpath(frozen,"coefficients.csv"),joinpath(out,"coefficients.csv"))
    cfg["mode"] = "final"
    cfg["frozen_manifest"] = sha
    cfg["final_utc"] = string(now(UTC))
    recordconfig(out,cfg)
    # mkdir is exclusive. A failed run leaves a marker for disclosure.
    mkdir(joinpath(frozen,"final_started"))
    scored, checks = nextcycles(raw,66:87;approved_digest=sha)
    auditrecords(scored,out; sourcechecks=checks)
    summarize(evaluate(models,scored,out,cfg["speed_cuts"]),out)
    println("Sealed final results ",seal(out))
end

function main(args)
    BLAS.set_num_threads(1)
    isempty(args) && error("see examples/kite/README.md")
    mode = args[1]
    expected = Dict("pilot"=>2,"validate"=>3,"freeze"=>3,"final"=>5)
    length(args) == get(expected,mode,0) || error("see examples/kite/README.md")
    out = abspath(args[2])
    ispath(out) && error("refusing to overwrite an existing run")
    mkpath(out)
    mode=="pilot" && return prepare(out)
    mode=="validate" && return prepare(out;raw=args[3])
    mode=="freeze" && return freeze(out,args[3])
    return finalrun(out,args[3],args[4],args[5])
end

end # module
abspath(PROGRAM_FILE)==abspath(@__FILE__) && KiteStudy.main(ARGS)
