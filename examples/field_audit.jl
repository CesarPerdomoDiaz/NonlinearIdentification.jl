# From the package root, use "create DIR" once and "verify DIR [AUDIT_SHA256]" to replay.
module FieldAudit
using NonlinearIdentification, LinearAlgebra, SHA, TOML
include("field_workflow.jl")
const F = FieldWorkflow
const RUNS = ["C1","A1","B1","A2","C2","B2"]
const SOURCES = ["Project.toml"; "src/" .* split("""
    NonlinearIdentification.jl blocked_refinement.jl cadence.jl design_report.jl direct.jl
    direct_workflow.jl display.jl fitting.jl forecasting.jl hints.jl innovations.jl instruments.jl
    linear_inference.jl online.jl optimization.jl persistence.jl precompile.jl prediction.jl
    rank_refinement.jl record_precision.jl record_weights.jl records.jl run_calibration.jl scaling.jl scorecard.jl
    terms.jl uncertainty.jl validation.jl wide_blocks.jl""")]
const LIMIT = 64 * 1024
table(;kw...) = Dict{String,Any}(string(k)=>v for (k,v) in kw)
fail(msg) = throw(ArgumentError("field audit: $msg"))
digest(bytes) = bytes2hex(sha256(bytes))

# Frame each sorted relative name and its exact bytes with decimal byte lengths.
function fingerprint(root, names)
    io = IOBuffer()
    for name in sort(names)
        bytes = read(joinpath(root,name))
        print(io,ncodeunits(name),':',name,length(bytes),':')
        write(io,bytes)
    end
    digest(take!(io))
end

function recipe()
    channel(name,column,unit,op,factor) = table(;name,column,unit,op,factor)
    linear = ["one","drive_now","inlet_delivered"]
    table(format="NonlinearIdentification.FieldAudit",schema_version=1,recipe="pump-v1",
          access=table(period_s=F.Ts,atol_s=0.0,clock="run_local",clock_columns=["t_ms","ready_ms"],
              clock_divisor=1000,immediate=["drive","pressure","flow"],input_leads=[0,0],
              availability=["measured","measured"],inlet="latest_acquired_received_by_origin",
              max_age_s=0.375,interpolate=false,cross_run=false,sort_observations=false),
          channel=[channel("drive","drive_V","V","identity",1.0),
                   channel("inlet","inlet_Pa","kPa","divide",1000.0),
                   channel("pressure","pressure_Pa","kPa","divide",1000.0),
                   channel("flow","flow_mL_s","L/min","multiply",0.06)],
          run=[table(id=id,rig=string(F.rig[id])) for id in RUNS],
          selection=table(held_groups=["C"],fold_groups=["A","B"],horizon_samples=F.horizon,
              history_samples=2,training_weighting="rows",loss_order=["outputs","fragments","folds"],
              scale_outputs=["pressure","flow"],scales=[1.0,0.2],margin=0.02,max_loss="unbounded",
              limit="unbounded",preprocess="standardize",solver="LeastSquares",method="auto",
              transform=table(order=["drive","inlet","pressure","flow"],samples="all_training",
                  spread="population_sd",constant_scale=1.0,forward="subtract_center_then_divide",
                  inverse="multiply_scale_then_add_center"),
              ridge=0.0,blockrows=0,max_bytes=512*1024^2),
          candidate=[table(name="linear",terms=linear),
                     table(name="dynamic",terms=[linear;"previous_drive";"drive_now_squared"])])
end

function environment()
    table(julia=string(VERSION),package=string(Base.pkgversion(NonlinearIdentification)),
          numeric_type="Float64",threads=Threads.nthreads(),blas_threads=BLAS.get_num_threads(),
          blas=[basename(lib.libname) for lib in BLAS.get_config().loaded_libs])
end

function lineage!(doc,raw,data)
    a = data.audit
    rows = [reduce(vcat,a.ranges); getproperty.(a.dropped,:index)]
    sort!(rows) == collect(eachindex(raw.run)) || fail("incomplete or overlapping source ranges")
    packets = IOBuffer()
    for (i,s) in zip(data.source,data.status)
        print(packets,coalesce(i,0),'\t',s,'\n')
    end
    doc["sha256"]["packets"] = digest(take!(packets))
    counts = Dict(string(s)=>count(==(s),data.status) for s in (:ok,:invalid,:stale,:unavailable))
    doc["import"] = table(header=F.header,rows=length(rows),min_samples=2+F.horizon,packets=counts)
    doc["fragment"] = map(eachindex(a.records)) do i
        r, run, rig = a.ranges[i], a.groups[i], data.groups[i]
        all(==(run),view(raw.run,r)) && F.rig[run] == rig || fail("run at fragment $i")
        table(id=a.records[i].id,first_row=first(r),last_row=last(r),run=run,rig=string(rig),
              role=rig == :C ? "held" : "development")
    end
    events(xs) = [table(row=x.index,reason=string(x.reason)) for x in xs]
    doc["drop"],doc["break"] = events(a.dropped),events(a.breaks)
end

# Explicit states keep missing transforms and failed metrics out of numeric fields.
measure(x) = isfinite(x) ? table(state="finite",value=x) : table(state="nonfinite")
transform(s) = isnothing(s) ? table(state="unavailable") :
    table(state="standardized",center=[s.ucenter;s.ycenter],scale=[s.uscale;s.yscale])

function scores(raw,data,rows)
    isnothing(rows) && return Dict{String,Any}[]
    a = data.audit
    expected = [(i,j) for i in findall(==(:C),data.groups) for j in 1:2]
    length(rows) == length(expected) || fail("incomplete assessment")
    map(rows,expected) do r,(i,j)
        d = a.records[i]
        r.trial == d.id && r.output == d.ynames[j] && r.unit == d.yunits[j] &&
            r.first_target == 2+F.horizon && r.last_target == length(d) &&
            r.n == r.last_target-r.first_target+1 && r.horizon == F.horizon &&
            r.input_leads == [0,0] && r.availability == [:measured,:measured] ||
            fail("unexpected assessment at fragment $i, output $j")
        source = a.ranges[i]
        k = source[r.first_target:r.last_target]
        y = (raw.pressure,raw.flow)[j]
        persistence = norm((y[k .- r.horizon] - y[k]) ./ sqrt(r.n))
        row = table(fragment=i,output=r.output,unit=r.unit,horizon=r.horizon,
                    first_row=first(k),last_row=last(k),n=r.n,nfinite=r.nfinite,
                    status=string(r.status),rmse=measure(r.rmse),persistence=measure(persistence))
        isnothing(r.first_invalid) || (row["first_invalid_row"] = source[r.first_invalid])
        isnothing(r.failed_step) || (row["failed_step"] = r.failed_step)
        row
    end
end

function results!(doc,raw,data,report,result)
    cv = result.comparison
    names = keys(cv.history)
    (names == (:linear,:dynamic) && cv.warmup == cv.horizon == 2 && cv.scales == [1.,0.2] &&
     cv.margin == 0.02 && cv.weighting == :rows && cv.preprocess == :standardize &&
     cv.split == :grouped && cv.limit == cv.max_loss == Inf) || fail("recipe changed")
    doc["status"] = string(result.status)
    doc["comparison"] = table(nrows=report.nrows,rank=report.rank,condition=measure(report.condition),
        best=string(something(cv.best,:none)),chosen=string(something(cv.chosen,:none)),
        tie_tolerance=measure(cv.tie_tolerance),
        result=[table(candidate=string(c.name),loss=measure(c.loss),failed_folds=c.failed_folds,
                      acceptable=c.acceptable,tied=c.tied,selected=c.selected) for c in cv.summary])
    index = Dict(d.id=>i for (i,d) in enumerate(data.audit.records))
    doc["fold"] = map(eachindex(cv.history.linear.folds)) do k
        fs = [cv.history[name].folds[k] for name in names]
        f = first(fs)
        train,val = [index[id] for id in f.train_ids],[index[id] for id in f.validation_ids]
        group = (:A,:B)[k]
        val == findall(==(group),data.groups) && train == findall(g -> g != group && g != :C,data.groups) ||
            fail("partition at fold $k")
        scales = [transform(x.scaling) for x in fs if !isnothing(x.scaling)]
        isempty(scales) || allequal(scales) || fail("inconsistent transforms at fold $k")
        outcomes = map(collect(names),fs) do name,x
            (x.train_ids == f.train_ids && x.validation_ids == f.validation_ids) || fail("fold IDs")
            failed = [table(fragment=index[s.id],status=string(s.status),n=s.n,nfinite=s.nfinite)
                      for s in x.scores if !isfinite(s.loss)]
            table(candidate=string(name),converged=x.converged,fit_reason=string(x.reason),
                  loss=measure(x.loss),failed=failed)
        end
        table(group=string(group),train=train,validation=val,result=outcomes,
              transform=isempty(scales) ? transform(nothing) : first(scales))
    end
    state = isnothing(cv.chosen) ? "skipped" : isnothing(cv.model) ? "failed" : "ok"
    doc["refit"] = table(;state,transform=transform(isnothing(cv.model) ? nothing : cv.model.scaling))
    isnothing(cv.refit_failure) || (doc["refit"]["reason"] = string(cv.refit_failure.reason))
    doc["score"] = scores(raw,data,result.scores)
    doc
end

# Walk the trusted reference. No file supplies field names for Julia objects,
# type names, function registries, paths, tolerances or fitting options.
function check(x,y,path,approx=false)
    if x isa AbstractDict
        y isa AbstractDict || fail("$path expected table")
        for (k,v) in x
            haskey(y,k) || fail("$path.$k is missing")
            check(v,y[k],"$path.$k",approx)
        end
        length(x) == length(y) || fail("$path unexpected field $(first(setdiff(keys(y),keys(x))))")
    elseif x isa AbstractVector
        y isa AbstractVector && length(y) == length(x) || fail("$path expected $(length(x)) entries")
        for i in eachindex(x)
            check(x[i],y[i],"$path[$i]",approx)
        end
    elseif typeof(x) !== typeof(y)
        fail("$path expected $(typeof(x)), got $(typeof(y))")
    elseif x isa Union{Number,AbstractString,Symbol,Nothing}
        if approx && x isa Float64 && isfinite(x) && isfinite(y)
            abs(x-y) <= 1e-12 + 1e-11*abs(x) && return
        end
        isequal(x,y) || fail("$path expected $(repr(x)), got $(repr(y))")
    else
        # The saved model must also match every term, channel and diagnostic.
        for k in fieldnames(typeof(x))
            check(getfield(x,k),getfield(y,k),"$path.$k",approx && k != :Ts)
        end
    end
end

function bound_toml(bytes)
    # Bound recursive TOML inputs before parsing the audit or the model.
    length(bytes) <= LIMIT && count(c -> c in (UInt8('['),UInt8('{'),UInt8('.')),bytes) <= 1024 ||
        fail("oversize or excessively nested TOML")
end

function filebytes(path; limit=LIMIT)
    isfile(path) && !islink(path) && filesize(path) <= limit || fail("missing or unsafe $(basename(path))")
    bytes = open(io -> read(io,limit+1),path)
    length(bytes) <= limit || fail("oversize $(basename(path))")
    endswith(path,".toml") && bound_toml(bytes)
    bytes
end

function read_audit(dir,expected_sha256)
    bytes = filebytes(joinpath(dir,"audit.toml"))
    id = digest(bytes)
    isnothing(expected_sha256) || check(expected_sha256,id,"audit SHA-256")
    doc = TOML.tryparse(String(bytes))
    doc isa AbstractDict || fail("malformed audit.toml")
    doc,id
end

function check_environment(current,recorded)
    text(x) = x isa String && occursin(r"\A[A-Za-z0-9._+-]{1,128}\z",x)
    recorded isa AbstractDict && keys(recorded) == keys(current) &&
        all(k -> text(recorded[k]) && !isnothing(tryparse(VersionNumber,recorded[k])),("julia","package")) &&
        all(k -> recorded[k] isa Int && recorded[k] > 0,("threads","blas_threads")) &&
        recorded["numeric_type"] == "Float64" && recorded["blas"] isa AbstractVector &&
        !isempty(recorded["blas"]) && all(text,recorded["blas"]) || fail("invalid environment")
    current == recorded
end

function check_model(path,raw,data,result)
    cv = result.comparison
    saved = load_model(path)
    check(cv.model,saved,"model",true)
    held = data.audit.records[data.groups .== :C]
    replay = scorecard(cv.chosen=>saved,held)
    check(scores(raw,data,result.scores),scores(raw,data,replay),"saved model scores",true)
end

# The same import and assessment produce the reference for writing and reading.
function study(dir,recorded)
    log,model = joinpath(dir,"pump.tsv"),joinpath(dir,"direct.toml")
    doc = recipe()
    hashes = table(input=digest(filebytes(log;limit=2LIMIT)),
                   recipe=fingerprint(@__DIR__,["field_audit.jl","field_workflow.jl"]),
                   package=fingerprint(pkgdir(NonlinearIdentification),SOURCES))
    env = environment()
    matched = true
    if isnothing(recorded)
        for path in (model,joinpath(dir,"audit.toml"))
            (ispath(path) || islink(path)) && fail("refusing to overwrite $(basename(path))")
        end
    else
        for (k,v) in doc
            check(v,get(recorded,k,nothing),k)
        end
        sha = get(recorded,"sha256",nothing)
        sha isa AbstractDict || fail("missing fingerprints")
        for k in ("input","recipe")
            check(hashes[k],get(sha,k,nothing),"sha256.$k")
        end
        build = get(sha,"package",nothing)
        build isa String && occursin(r"\A[0-9a-f]{64}\z",build) || fail("invalid package fingerprint")
        matched = check_environment(env,get(recorded,"environment",nothing)) && build == hashes["package"]
        # Report environment drift separately, even if numerical checks pass.
        env,hashes["package"] = recorded["environment"],build
        status = get(recorded,"status",nothing)
        status in ("scored","forecast_failed","refit_failed","not_selected") || fail("invalid status")
        if status in ("scored","forecast_failed")
            hashes["model"] = digest(filebytes(model))
            check(hashes["model"],get(sha,"model",nothing),"sha256.model")
        else
            (ispath(model) || islink(model) || haskey(sha,"model")) && fail("unexpected model")
        end
    end
    doc["environment"],doc["sha256"] = env,hashes
    raw = F.read_log(log)
    raw.run == repeat(RUNS;inner=72) || fail("expected six ordered 72-row acquisitions")
    data = F.prepare(raw)
    lineage!(doc,raw,data)
    report,result = F.identify(data)
    results!(doc,raw,data,report,result)
    if !isnothing(recorded)
        check(doc,recorded,"audit",true) # settings above have already passed exact checks
    end
    if !isnothing(result.comparison.model)
        if isnothing(recorded)
            save_model(model,result.comparison.model)
            hashes["model"] = digest(filebytes(model))
        end
        check_model(model,raw,data,result)
    end
    doc,matched
end

function publish(dir)
    doc,_ = study(dir,nothing)
    io = IOBuffer()
    TOML.print(io,doc;sorted=true)
    bytes = take!(io)
    bound_toml(bytes)
    check(doc,TOML.parse(String(copy(bytes))),"audit")
    write(joinpath(dir,"audit.toml"),bytes)
    (;status=doc["status"],sha256=digest(bytes))
end

function create(dir)
    mkdir(dir)
    F.write_log(joinpath(dir,"pump.tsv"))
    publish(dir)
end

function verify(dir; expected_sha256=nothing)
    recorded,id = read_audit(dir,expected_sha256)
    doc,matched = study(dir,recorded)
    (;replay=matched ? :verified : :environment_mismatch,status=doc["status"],
      chosen=doc["comparison"]["chosen"],score_rows=length(doc["score"]),sha256=id)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 2 && ARGS[1] == "create"
        println(FieldAudit.create(ARGS[2]))
    elseif length(ARGS) in (2,3) && ARGS[1] == "verify"
        replay = FieldAudit.verify(ARGS[2];expected_sha256=get(ARGS,3,nothing))
        println(replay)
        replay.replay == :verified || exit(2)
    else
        error("Use create DIR or verify DIR [AUDIT_SHA256]")
    end
end
