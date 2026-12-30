vectorfield(x) = join(x,',')
function opttext(training,fit)
    io=IOBuffer()
    emit(io,"servo-opt-v1",sha(training),fit.model_sha)
    for f in fit.fits
        for (i,r) in enumerate(f.runs)
            finite=isfinite(r.loss)
            check(finite || !r.converged,"converged nonfinite objective")
            emit(io,"start",f.kind,i,Int(r.converged),r.reason,finite ? r.loss : missing,
                 all(isfinite,r.parameters) ? vectorfield(r.parameters) : missing)
        end
        info=f.info
        extra=isnothing(info) ? (missing,missing,missing) :
              (info.rank,vectorfield(info.sv),vectorfield(Int.(info.active)))
        emit(io,"pick",f.kind,f.status,f.best,extra...)
    end
    String(take!(io))
end

function checktraining(text)
    rows=X.read_training(text)
    check(Tuple(length(d.y) for d in rows)==(211,253,237,281),"wrong training design")
    rows
end

function optread(text,training,model)
    rows=records(text)
    laws=X.laws(model,sha(training))
    check(length(rows)==15 && rows[1]==["servo-opt-v1",sha(training),sha(model)],"wrong fit binding")
    ix=2
    result=NamedTuple[]
    for f in laws
        method=f.kind
        lo,hi=S.bounds(method)
        runs=NamedTuple[]
        for j in eachindex(S.starts(method))
            r=rows[ix]; ix+=1
            check(length(r)==7 && r[1:3]==["start",String(method),string(j)] &&
                  r[4] in ("0","1"),"missing or out-of-order start")
            safeid(r[5])
            loss=r[6]=="NA" ? Inf : num(r[6])
            params=r[7]=="NA" ? nothing : num.(split(r[7],','))
            isnothing(params) || S.Law(method,params)
            check(loss>=0 && (r[4]=="0" || isfinite(loss) && !isnothing(params)),"invalid optimizer row")
            push!(runs,(;ok=r[4]=="1",loss,params))
        end
        r=rows[ix]; ix+=1
        check(length(r)==7 && r[1:3]==["pick",String(method),String(f.status)],"wrong selection")
        eligible=findall(x->x.ok,runs)
        best=isempty(eligible) ? 0 : eligible[argmin([runs[k].loss for k in eligible])]
        check(r[4]==string(best),"selected start disagrees with reported objectives")
        if best==0
            check(f.status===:no_convergence && r[5:7]==fill("NA",3),"missing convergence diagnostics")
            push!(result,(;f...,best,loss=missing,rank=missing,ratio=missing,sv=missing,active=missing))
            continue
        end
        p=runs[best].params
        sv=num.(split(r[6],','))
        check(length(sv)==length(lo) && issorted(sv;rev=true) && last(sv)>=0,"bad singular spectrum")
        rank=count(>(954*eps(Float64)*sv[1]),sv)
        ratio=rank==length(lo) ? sv[end]/sv[1] : 0.
        active=[Int(min(abs(p[j]-lo[j]),abs(hi[j]-p[j]))<=1e-6*(hi[j]-lo[j])) for j in eachindex(p)]
        check(r[5]==string(rank) && r[7]==vectorfield(active),"inconsistent rank or bound flags")
        check(f.status===(rank==length(lo) ? :ok : :singular),"wrong rank status")
        if f.status===:ok
            check(f.law.p==Tuple(p),"selection differs from sealed law")
        end
        push!(result,(;f...,best,loss=runs[best].loss,rank,ratio,sv,active))
    end
    result
end

function calibrate(b,train)
    identity(b)
    exactset(keys(train),[u*".training.tsv" for u in b.units])
    out=Files()
    for u in b.units
        text=train[u*".training.tsv"]
        frozen=X.calibrate(text;training_sha=sha(text))
        out[u*".laws.tsv"]=frozen.model
        out[u*".opt.tsv"]=opttext(text,frozen)
    end
    checkfits(b,train,out)
    out
end

function checkfits(b,train,fit;writer=nothing)
    names=[u*s for u in b.units for s in (".laws.tsv",".opt.tsv")]
    if !isnothing(writer)
        push!(names,"implementation.tsv")
        check(haskey(fit,"implementation.tsv") && fit["implementation.tsv"]==writer,"writer code or environment changed")
        row=only(records(writer))
        check(length(row)==3 && row[1]=="servo-writer-v1" && all(validsha,row[2:3]),"invalid writer")
    end
    exactset(keys(fit),names)
    [optread(fit[u*".opt.tsv"],train[u*".training.tsv"],fit[u*".laws.tsv"]) for u in b.units]
end

function checkedplan(b,u,j,text)
    d=X.plan(text)
    check(d.id==planid(u,j),"plan assigned to wrong unit")
    if b.live
        kp,kd=j in (1,3) ? (22.,1.6) : (31.,2.2)
        check(d.controller.kp==kp && d.controller.kd==kd && length(d.reference)==239,
              "wrong registered controller or horizon")
    end
    d
end

function releasepack(b,train,fit,plans)
    identity(b)
    checkfits(b,train,fit)
    exactset(keys(plans),[planid(u,j)*".plan.tsv" for u in b.units for j in 1:4])
    out=copy(plans)
    out["links.tsv"]=linktext(b)
    for u in b.units
        out[u*".laws.tsv"]=fit[u*".laws.tsv"]
        for j in 1:4
            checkedplan(b,u,j,plans[planid(u,j)*".plan.tsv"])
        end
    end
    out
end

function issuepack(b,train,fixed)
    identity(b)
    check(fixed["links.tsv"]==linktext(b),"changed unit mapping")
    exactset(keys(fixed),["links.tsv";[u*".laws.tsv" for u in b.units];
            [planid(u,j)*".plan.tsv" for u in b.units for j in 1:4]])
    out=Files()
    for u in b.units
        model=fixed[u*".laws.tsv"]
        binding=sha(train[u*".training.tsv"])
        for j in 1:4
            id=planid(u,j)
            plan=fixed[id*".plan.tsv"]
            checkedplan(b,u,j,plan)
            out[id*".issued.tsv"]=X.issue(model,plan;training_sha=binding,
                model_sha=sha(model),plan_sha=sha(plan))
        end
    end
    out
end
