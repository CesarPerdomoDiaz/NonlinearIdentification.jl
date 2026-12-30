# Scoring is a separate, post-comparison step. The oracle is never an estimator input.
const Z95=1.959963984540054
function inference(k,n)
    check(0<=k<=n && 1<=n<=16,"invalid unit denominator")
    p=k/n
    a=Z95^2/n
    c=(p+a/2)/(1+a)
    radius=Z95*sqrt(p*(1-p)/n+a/(4n))/(1+a)
    numerator=sum(binomial(n,j) for j in k:n)
    denominator=2^n
    (;k,n,p,lower=k==0 ? 0. : c-radius,upper=k==n ? 1. : c+radius,
      numerator,denominator,tail=numerator/denominator)
end
function qualifies(rows)
    m=R.margins(rows)
    !ismissing(m) && all(x->isfinite(x) && x>=0,m)
end
function verdict(k,n)
    check(n==16 && 0<=k<=n,"production requires exactly 16 units")
    k>=12 ? "criterion_met" : "criterion_not_met"
end
const MARGINS=("force_fraction","force_absolute","position_fraction","position_absolute","table_allowance")
const MEASURES=("rmse","bias","peak","p95")
const CHANNELS=("measured","latent","force","logged","logged_latent")
const SCORES=([c*"_"*m for c in CHANNELS for m in MEASURES]...,
              "closed_minus_logged_rmse","closed_logged_distance","observed_sat","issued_sat")
const POWERCOLS=("steps","max_abs_balance_J","min_dissipation_W","negative_steps",
                 "zero_drive_pairs","max_zero_drive_rise_J")
as4(e)=ismissing(e) ? ntuple(_->missing,4) : (e.rmse,e.bias,e.peak,e.p95)
finiteout(xs)=check(all(x->ismissing(x) || isfinite(x),xs),"nonfinite scientific diagnostic")
function writevalues(io,prefix,xs)
    finiteout(xs)
    emit(io,prefix...,xs...)
end
function powertrace(law,o,q,u)
    check(length(q)==length(u)>0,"power port alignment")
    a,b=o.y[6:7]
    prev=o.u[6]
    worst=0.; minpower=Inf; negatives=0; zeros=0; rise=0.
    for (c,force) in zip(q,u)
        v=(c-a)/(2S.H)
        power=v*S.force(law,v)
        delta=S.energy(b,c)-S.energy(a,b)
        worst=max(worst,abs(delta-S.H*(v*(prev+force)/2-power)))
        minpower=min(minpower,power)
        negatives+=power<0
        if prev==force==0
            zeros+=1
            rise=max(rise,delta)
        end
        a,b,prev=b,c,force
    end
    (length(q),worst,minpower,negatives,zeros,zeros==0 ? missing : rise)
end

# Complete the storage square. The bound assumes both adjacent forces are zero.
function storagebound(o)
    coefficient=S.K/2*(1-S.K*S.H^2/(4S.M))
    check(coefficient>0,"invalid storage condition")
    sqrt(S.energy(o.y[6],o.y[7])/coefficient)
end
function coverage(y)
    speed=(y[8:end]-y[6:end-2])/(2S.H)
    edges=(0.,S.KNOTS...,Inf)
    bins=[count(x->edges[i]<=abs(x)<edges[i+1],speed) for i in 1:9]
    check(sum(bins)==length(y)-7,"unaccounted speed proxy")
    (minimum(speed),maximum(speed),bins...)
end

function grids!(out,u,f,truth,vmax)
    if f.status!==:ok
        emit(out["laws"],u,f.kind,f.status,ntuple(_->missing,9)...)
        return
    end
    law=f.law
    main=collect(.04:.04:1.20)
    tail=vmax .* collect(1.1:.1:1.5)
    results=NamedTuple[]
    for (label,vgrid) in (("main",main),("tail",tail))
        e=R.curve(law,truth,vgrid)
        negatives=0
        for (i,v) in enumerate(vgrid)
            force=S.force(law,v)
            power=v*force
            negatives+=power<0
            writevalues(out["grid"],(u,f.kind,label,i),(v,truth(v),force,e.error[i],abs(e.error[i]),power))
        end
        push!(results,(;e...,negatives))
    end
    m,t=results
    writevalues(out["laws"],(u,f.kind,f.status),(m.rmse,maximum(abs,m.error[1:5]),m.peak,
          m.minimum_power,m.negatives,t.rmse,t.peak,t.minimum_power,t.negatives))
end

function tables()
    out=Dict{String,IOBuffer}()
    function header(name,cols...)
        io=out[name]=IOBuffer()
        emit(io,cols...)
    end
    header("ledger","unit","arm","plan","parameters_sha","training_sha","support_sha","plan_sha",
           "target_sha","model_sha","primary_sha","writer_sha")
    header("support","unit","run","V_run","V_device","n_proxy","min_proxy","max_proxy",
           ("bin"*string(k) for k in 1:9)...,"saturated","force_count")
    header("fit","unit","method","status","best","mse","parameters","rank","sv","ratio","active")
    header("laws","unit","method","status","main_rmse","low_max","main_max","main_min_W",
           "main_negative","tail_rmse","tail_max","tail_min_W","tail_negative")
    header("grid","unit","method","grid","index","speed","truth_N","force_N","error_N","abs_error_N","power_W")
    header("origin","unit","arm","plan","position_error","mean_velocity_error","V","outside","targets",
           "fraction_outside","observed_sat_count","new_commands")
    header("runs","unit","arm","method","status","bad","logged_status","logged_bad",
           "n_position","n_force","issued_sat_count",SCORES...)
    header("power","unit","arm","method","mode","status","passive_law","zero_drive_abs_bound_m",POWERCOLS...)
    header("pairs","unit","method","contrast","left_status","right_status","left_logged","right_logged",SCORES...)
    header("denominators","arm","method","total","ok","no_convergence","singular","diverged",
           "logged_ok","logged_diverged","logged_unavailable")
    header("devices","unit","success","Fg","Fd","Qg","Qd","Qt","Qf",MARGINS...)
    header("panel","scope","successes","devices","fraction","wilson_low","wilson_high","exact_numerator",
           "exact_denominator","one_sided_p","criterion")
    out
end

function onerun!(out,u,arm,m,f,receipt,d,target)
    y,q,commands=target.y[3:end],target.q[3:end],target.u[3:end]
    ok=m.status===:ok
    closed=ok ? m.metrics.position : missing
    latent=ok ? m.metrics.latent : missing
    command=ok ? m.metrics.force : missing
    # Retain this diagnostic even for a failed closed-loop trajectory with a valid fit.
    replay=isnothing(f.law) ? nothing : S.replay(f.law,d.origin,commands)
    logstatus=isnothing(replay) ? :unavailable : replay.status
    logbad=isnothing(replay) ? missing : replay.first_bad
    logged=logstatus===:ok
    er=logged ? R.errors(replay.positions,y) : missing
    lr=logged ? R.errors(replay.positions,q) : missing
    if ok
        check(logstatus===m.metrics.logged_status && isequal(er,m.metrics.logged),"replay disagreement")
    end
    gap=ok && logged ? closed.rmse-er.rmse : missing
    dist=ok && logged ? R.errors(receipt.q,replay.positions).rmse : missing
    applied=count(==(S.SAT),abs.(commands))/length(commands)
    issued=ok ? m.metrics.saturation : missing
    countissued=ok ? count(==(S.SAT),abs.(receipt.u[2:end])) : missing
    values=(as4(closed)...,as4(latent)...,as4(command)...,as4(er)...,as4(lr)...,
            gap,dist,applied,issued)
    writevalues(out["runs"],(u,arm,m.method,m.status,m.first_bad,logstatus,logbad,
          ok ? length(y) : 0,ok ? length(commands) : 0,countissued),values)
    passive=!isnothing(f.law) && (f.kind!==:signed || all(>=(0.),f.law.p))
    bound=passive ? storagebound(d.origin) : missing
    for (mode,status,trajectory) in (("issued",m.status,receipt),("logged",logstatus,replay))
        vals=if status===:ok
            mode=="issued" ? powertrace(f.law,d.origin,trajectory.q,trajectory.u) :
                powertrace(f.law,d.origin,trajectory.positions,trajectory.forces)
        else
            ntuple(_->missing,length(POWERCOLS))
        end
        writevalues(out["power"],(u,arm,m.method,mode,status,passive),(bound,vals...))
    end
    (;status=m.status,logged=logstatus,values)
end

function scoredevice!(out,b,u,train,fixed,fit,issued,second,secret,allruns)
    training=train[u*".training.tsv"]
    model=fixed[u*".laws.tsv"]
    fits=optread(fit[u*".opt.tsv"],training,model)
    states=storedsupport(secret[u*".states.tsv"],u,training)
    vmax=maximum(states)
    p=lawparams(b,u,secret[u*".parameters.tsv"])
    truth(v)=drag(p,v)
    for (i,t) in enumerate(checktraining(training))
        writevalues(out["support"],(u,t.id),(states[i],vmax,length(t.y)-7,coverage(t.y)...,
              count(==(S.SAT),abs.(t.u)),length(t.u)))
    end
    for f in fits
        emit(out["fit"],u,f.kind,f.status,f.best,f.loss,
             isnothing(f.law) ? missing : vectorfield(f.law.p),f.rank,
             ismissing(f.sv) ? missing : vectorfield(f.sv),f.ratio,
             ismissing(f.active) ? missing : vectorfield(f.active))
        grids!(out,u,f,truth,vmax)
    end
    success=false
    for (j,arm) in enumerate(ARMS)
        id=planid(u,j)
        plan=fixed[id*".plan.tsv"]
        d=checkedplan(b,u,j,plan)
        raw=issued[id*".issued.tsv"]
        buf=bindingrow(u,j,train,fixed,secret)
        print(out["ledger"],chop(buf),'\t',line(sha(model),sha(raw),sha(second[id*".issued.tsv"])))
        target=targetread(id,secret[id*".target.tsv"],plan)
        q,y,v,a=target.q,target.y,target.v,target.u
        outside=count(x->abs(x)>vmax,v[3:end])
        n=length(y)-2
        writevalues(out["origin"],(u,arm,id),(y[2]-q[2],((y[2]-y[1])-(q[2]-q[1]))/S.H,
              vmax,outside,n,outside/n,count(==(S.SAT),abs.(a[3:end])),n-1))
        pin=(;training=sha(training),model=sha(model),plan=sha(plan),receipt=sha(raw))
        metrics=R.score(model,plan,raw,pin,y[3:end],a[3:end];latent=q[3:end],truth,vmax)
        parsed=readissue(raw,plan,model,pin.training)
        for (m,f,r) in zip(metrics,fits,parsed)
            allruns[(u,arm,f.kind)]=onerun!(out,u,arm,m,f,r,d,target)
        end
        if arm=="B"
            success=qualifies(metrics)
            m=R.margins(metrics)
            law(i)=ismissing(metrics[i].curves) ? missing : metrics[i].curves.main.rmse
            pos(i)=ismissing(metrics[i].metrics) ? missing : metrics[i].metrics.position.rmse
            dif=ismissing(m) ? ntuple(_->missing,5) : Tuple(m)
            writevalues(out["devices"],(u,success),(law(3),law(2),pos(3),pos(2),pos(4),pos(5),dif...))
        end
    end
    for kind in METHODS, (left,right) in (("B","A"),("D","C"))
        x=allruns[(u,left,kind)]
        y=allruns[(u,right,kind)]
        writevalues(out["pairs"],(u,kind,left*"-"*right,x.status,y.status,x.logged,y.logged),
                    x.values .- y.values)
    end
    success
end
function measures(b,train,fixed,fit,issued,second,secret)
    identity(b)
    expected=line(BIND_HEADER...)*join(bindingrow(u,j,train,fixed,secret) for u in b.units for j in 1:4)
    check(secret["bindings.tsv"]==expected,"private release binding mismatch")
    out=tables()
    allruns=Dict{Tuple{String,String,Symbol},NamedTuple}()
    k=sum(scoredevice!(out,b,u,train,fixed,fit,issued,second,secret,allruns) for u in b.units)
    for arm in ARMS, method in METHODS
        rows=[allruns[(u,arm,method)] for u in b.units]
        counts=[count(x->x.status===s,rows) for s in (:ok,:no_convergence,:singular,:diverged)]
        offline=[count(x->x.logged===s,rows) for s in (:ok,:diverged,:unavailable)]
        check(sum(counts)==sum(offline)==length(rows),"lost failure denominator")
        emit(out["denominators"],arm,method,length(rows),counts...,offline...)
    end
    a=inference(k,length(b.units))
    emit(out["panel"],b.live ? "registered" : "fabricated",a.k,a.n,a.p,a.lower,a.upper,
         a.numerator,a.denominator,a.tail,b.live ? verdict(k,a.n) : "no_verdict")
    files=Files()
    for (name,io) in out
        data=String(take!(io))
        rows=records(data)
        check(all(r->length(r)==length(first(rows)),rows),"malformed output $name")
        files[name*".tsv"]=data
    end
    files
end
