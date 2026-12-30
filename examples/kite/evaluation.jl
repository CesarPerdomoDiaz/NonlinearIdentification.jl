function writetable(path, rows)
    isempty(rows) && return
    # Fields in these tables are fixed identifiers, numbers and booleans.
    open(path,"w") do io
        println(io,join(keys(first(rows)),','))
        for r in rows
            println(io,join(values(r),','))
        end
    end
end

function auditrecords(records, out; sourcechecks=NamedTuple[])
    if !isempty(sourcechecks)
        writetable(joinpath(out,"source_checks.csv"),sourcechecks)
    end
    rows = NamedTuple[]
    georows = NamedTuple[]
    signcheck = NamedTuple[]
    source_n = Dict{Int,Int}()
    if isempty(sourcechecks)
        for line in readlines(joinpath(@__DIR__,"development_blobs.csv"))[2:end]
            c,_,n = split(line,',')
            source_n[parse(Int,c)] = parse(Int,n)
        end
    end
    for e in records
        a = diff(e.h)
        r = wrapped.(a)
        if any(isfinite,e.geometry)
            dif = wrapped.(e.geometry .- e.h)
            ok = findall(isfinite,dif)
            direct,reverse = rms(dif[ok]),rms(wrapped.(e.geometry[ok] .+ e.h[ok]))
            k = ok[argmax(abs.(dif[ok]))]
            push!(signcheck,(;cycle=e.cycle,segment=e.segment,n=length(ok),
                               rms_direct_rad=direct,rms_reversed_rad=reverse,
                               sign_agrees=direct<reverse,max_abs_index=k,max_signed_rad=dif[k]))
            for i in eachindex(dif)
                push!(georows,(;cycle=e.cycle,segment=e.segment,raw_index=i,
                                  wrapped_nose_minus_heading_rad=dif[i]))
            end
        end
        push!(rows,(;cycle=e.cycle,segment=e.segment,n=length(e.t),start=e.t[1],stop=e.t[end],
                      nontraction_in_whole_file=get(source_n,e.cycle,missing)-length(e.t),
                      max_abs_delta_rad=maximum(abs,r),wraps=count(x->abs(x)>pi,a),
                      near_alias=count(x->abs(x)>0.9pi,r),
                      min_depower=minimum(e.depower),max_depower=maximum(e.depower)))
    end
    writetable(joinpath(out,"records.csv"),rows)
    writetable(joinpath(out,"geometry.csv"),georows)
    writetable(joinpath(out,"geometry_sign.csv"),signcheck)
    if !isempty(georows)
        for a in records
            dif = wrapped.(a.geometry .- a.h)
            name = "geometry_$(a.cycle)_$(a.segment).svg"
            all(isfinite,dif) && traceplot(joinpath(out,name),
                "Nose projection minus recorded heading", a.cycle, [dif], ["Wrapped difference in rad"])
        end
    end
end

function archive(models, out)
    coefficients, trace = NamedTuple[], NamedTuple[]
    dir = mkdir(joinpath(out,"models"))
    for family in sort(collect(keys(models)))
        a = models[family]
        m, eq = a.m, a.m.equations[1]
        save_model(joinpath(dir,"$family.toml"),m)
        for (i,(label,value)) in enumerate(zip(a.names,eq.coefficients))
            d = family in REFERENCES[1:4] || family == :sim_narx ? a.delay : "NA"
            push!(coefficients, (; family,delay=d,position=i,term=label,coefficient=value,
                                  rank=eq.rank,condition=eq.condition))
        end
        for (i,r) in enumerate(selectionpath(m))
            push!(trace, (;family,position=i,index=r.index,forced=r.forced,err=r.err,
                           rss=r.rss,rank=r.rank,condition=r.condition))
        end
    end
    writetable(joinpath(out,"coefficients.csv"),coefficients)
    writetable(joinpath(out,"selection.csv"),trace)
end

function sectionmetrics!(rows, family, e, y, pred, speedcuts)
    lo, hi = speedcuts
    idx = GUARD+1:length(y)
    groups = (left=e.section.==0,right=e.section.==2,
              straight=(e.section.==1) .| (e.section.==3),other=e.section.== -1,
              slow=e.v .< lo,mid=(lo .<= e.v) .& (e.v .< hi),fast=hi .<= e.v)
    for (name,mask) in pairs(groups)
        ks = idx[mask[idx]]
        isempty(ks) && continue
        score = rms(pred[ks] .- y[ks])
        push!(rows,(;family,cycle=e.cycle,segment=e.segment,stratum=name,
                     n=length(ks),rmse=score,mean_rate=avg(y[ks])))
    end
end

function scorecycle(family, model, records, trials, horizon)
    # Pool squared errors across segments of a single cycle, never across cycles.
    errors = Float64[]
    predicted = Vector{Float64}[]
    first_failure, bad_segment = 0, 0
    start = GUARD + max(horizon,1)
    n = 0
    for (e,d) in zip(records,trials)
        p = horizon == 0 ? roll(model,d) : predict(model,d; horizon,limit=LIMIT)
        @assert p.initialization == start-1
        n += length(d) - start + 1
        if p.status != :ok && first_failure == 0
            first_failure = something(p.first_invalid,start)
            bad_segment = e.segment
        end
        push!(predicted,vec(p.values))
        if p.status == :ok
            @assert all(p.valid[start:end])
            append!(errors, p.values[1,start:end] .- d.y[1,start:end])
        end
    end
    failed = first_failure > 0
    rmse,mae,bias,p95 = failed ? (Inf,Inf,missing,Inf) :
        (rms(errors),avg(abs.(errors)),avg(errors),sort(abs.(errors))[ceil(Int,0.95n)])
    r = (; family,cycle=records[1].cycle,horizon,first_eligible=start,n,
          rmse,mae,bias,p95,failed,bad_segment,first_failure)
    return r, predicted
end

function verify_no_leakage(m,d)
    expected = roll(m,d)
    before = copy(m.equations[1].coefficients)
    contam = deepcopy(d)
    contam.y[:,GUARD+1:end] .= 1e9
    check = roll(m,contam)
    @assert isequal(expected.values,check.values) && expected.status == check.status
    @assert before == m.equations[1].coefficients
end

function evaluate(models, records, out, speedcuts)
    data = trial.(records)
    results, strata, drift, residuals = NamedTuple[],NamedTuple[],NamedTuple[],NamedTuple[]
    dir = mkdir(joinpath(out,"predictions"))
    for family in sort(collect(keys(models)))
        a = models[family]
        verify_no_leakage(a.m,data[1])
        open(joinpath(dir,"$family.csv"),"w") do io
            println(io,"cycle,segment,raw_index,time,measured,step1,step5,step10,step20,simulation")
            for c in unique([e.cycle for e in records])
                indices = findall(e->e.cycle==c,records)
                episodes, trials = records[indices],data[indices]
                predictions = Dict{Int,Vector{Vector{Float64}}}()
                for h in HORIZONS
                    row, vals = scorecycle(family,a.m,episodes,trials,h)
                    predictions[h] = vals
                    push!(results,row)
                end
                for (j,(e,d)) in enumerate(zip(episodes,trials))
                    y, sim = vec(d.y), predictions[0][j]
                    idx = GUARD+1:length(d)
                    for k in idx
                        println(io,join((c,e.segment,k,e.t[k],y[k],
                                         (predictions[h][j][k] for h in HORIZONS)...),','))
                    end
                    for h in (1,0)
                        p = h == 0 ? roll(a.m,d) : predict(a.m,d;limit=LIMIT)
                        p.status == :ok || continue
                        q = diagnostics(p,d;maxlag=10)[1]
                        for lag in 0:10
                            i = lag+1
                            push!(residuals,(;family,cycle=c,segment=e.segment,horizon=h,lag,
                                acf=q.acf[i],steering=q.input[1,i],speed=q.input[2,i],
                                squared_acf=q.squared_acf[i],squared_steering=q.squared_input[1,i],
                                squared_speed=q.squared_input[2,i]))
                        end
                    end
                    if all(isfinite,sim[idx])
                        reconstructed = e.h[GUARD] .+ TS .* cumsum(sim[idx])
                        angle = wrapped.(reconstructed .- e.h[idx])
                        push!(drift,(;family,cycle=c,segment=e.segment,
                                      final_rad=last(angle),rmse_rad=rms(angle),
                                      unwrapped_drift_rad=TS*sum(sim[idx] .- y[idx])))
                        sectionmetrics!(strata,family,e,y,sim,speedcuts)
                        if family == :selected_nfir && c == records[1].cycle && j == 1
                            traceplot(joinpath(out,"heading_rate.svg"),"Conditional heading rate",
                                      c,[y[idx],sim[idx]],["Observed in rad/s","NFIR replay in rad/s"])
                        end
                    end
                end
            end
        end
    end
    for (name,rows) in (("cycles",results),("strata",strata),("angle_drift",drift),
                        ("residuals",residuals))
        writetable(joinpath(out,"$name.csv"),rows)
    end
    return results
end

function summarize(results,out)
    summary, bounds = NamedTuple[], NamedTuple[]
    valuesfor(f,h) = [r.rmse for r in results if r.family == f && r.horizon == h]
    chosen = valuesfor(:selected_nfir,0)
    baseline = valuesfor(:speed_fir10,0)
    cycles = [r.cycle for r in results if r.family == :selected_nfir && r.horizon == 0]
    for f in unique([r.family for r in results])
        for h in HORIZONS
            vals = valuesfor(f,h)
            push!(summary,(;family=f,horizon=h,cycles=length(vals),mean_rmse=avg(vals),
                            failures=count(!isfinite,vals)))
        end
        f == :selected_nfir && continue
        comparison = valuesfor(f,0)
        if all(isfinite,chosen) && all(isfinite,comparison)
            for block in (2,3,5)
                ci = paired_bootstrap(chosen,comparison; block,draws=5000,seed=SEED)
                push!(bounds,(;reference=f,block,seed=SEED,draws=5000,
                              difference=ci.estimate,lower=ci.lower,upper=ci.upper,
                              wins=sum(chosen .< comparison)))
            end
        end
    end
    writetable(joinpath(out,"scores.csv"),summary)
    writetable(joinpath(out,"paired.csv"),bounds)
    if all(isfinite,chosen) && all(isfinite,baseline)
        traceplot(joinpath(out,"per_cycle.svg"),"Free-run RMSE",first(cycles),
                  [baseline,chosen],["Speed-scaled FIR in rad/s","Selected NFIR in rad/s"];bycycle=true)
    end
end
