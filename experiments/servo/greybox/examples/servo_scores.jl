# Post-issuance diagnostics. No generator, no file reads, no model promotion.
if !isdefined(@__MODULE__, :ServoExchange)
    include("servo_exchange.jl")
end

module ServoScores
using LinearAlgebra
import ..ServoFriction as S
import ..ServoExchange as X

function errors(predicted,observed)
    n = length(predicted)
    n==length(observed)>0 || throw(DimensionMismatch("unaligned targets"))
    e = predicted-observed
    all(isfinite,e) || throw(ArgumentError("nonfinite error"))
    a = sort(abs.(e))
    (;n,rmse=norm(e)/sqrt(n),bias=sum(e)/n,p95=a[cld(19n,20)],peak=a[end])
end

function curve(law,truth,grid)
    v = collect(grid)
    force = [S.force(law,x) for x in v]
    actual = [truth(x) for x in v]
    (;errors(force,actual)...,minimum_power=minimum(v .* force),error=force-actual)
end

saturation(u) = count(==(S.SAT),abs.(u))/length(u)

"""Score a committed receipt without rerunning the forecast.

y contains H post-origin observations. u contains the H-1 newly observed
forces, excluding the common force at the origin. pin is the external
commitment to the training, model, plan and receipt byte streams.
"""
function score(model,plan,receipt,pin,y,u;latent=nothing,truth=nothing,vmax=nothing)
    X.check(X.digest(model)==pin.model && X.digest(plan)==pin.plan &&
            X.digest(receipt)==pin.receipt,"commitment mismatch")
    fits = X.laws(model,pin.training)
    d = X.plan(plan)
    h = length(d.reference)+1
    h>=2 && length(y)==h && length(u)==h-1 ||
        throw(DimensionMismatch("need H observations and H-1 newly applied forces"))
    X.check(all(isfinite,y) && all(z->isfinite(z) && abs(z)<=S.SAT,u),"invalid observations")
    isnothing(latent) || X.check(length(latent)==h && all(isfinite,latent),"invalid physical states")
    isnothing(vmax) || X.check(isfinite(vmax) && vmax>0 && !isnothing(truth),"invalid speed support")
    data = X.fields(receipt)
    X.check(data[1]==["servo-issue-v1",d.id,pin.model,pin.plan] &&
            length(data)==1+length(fits)*(h+1),"unexpected receipt")
    out = NamedTuple[]
    for (i,f) in enumerate(fits)
        index = 2+(i-1)*(h+1)
        header = data[index]
        X.check(length(header)==4 && header[1:2]==["status",String(f.kind)],"wrong method")
        bad = parse(Int,header[4])
        ok = header[3]=="ok"
        valid = f.status===:ok ? (ok ? bad==0 : header[3]=="diverged" && 1<=bad<=h) :
                                 header[3]==String(f.status) && bad==1
        X.check(valid,"inconsistent failure code")
        q,a = zeros(h),zeros(h)
        for j in 1:h
            row = data[index+j]
            X.check(length(row)==4 && row[1]==String(f.kind) && row[2]==string(S.P+j),
                    "missing or reordered forecast")
            if ok
                q[j],a[j] = X.number.(row[3:4])
                X.check(abs(q[j])<=S.LIMIT && abs(a[j])<=S.SAT,"invalid forecast")
            else
                X.check(row[3:4]==["NA","NA"],"partial trajectories cannot be scored")
            end
        end
        curves = if isnothing(truth) || isnothing(f.law)
            missing
        else
            main = curve(f.law,truth,.04:.04:1.20)
            tail = isnothing(vmax) ? missing : curve(f.law,truth,vmax .* (1.1:.1:1.5))
            (;main,tail)
        end
        metrics = if ok
            X.check(a[1]==d.origin.u[end],"incorrect force at issuance")
            offline = S.replay(f.law,d.origin,u)
            (;position=errors(q,y),force=errors(a[2:end],u),
              latent=isnothing(latent) ? missing : errors(q,latent),
              logged_status=offline.status,
              logged=offline.status===:ok ? errors(offline.positions,y) : missing,
              saturation=saturation(a[2:end]),observed_saturation=saturation(u))
        else
            missing
        end
        push!(out,(;method=f.kind,status=Symbol(header[3]),first_bad=bad,metrics,curves))
    end
    out
end

# Per-unit diagnostic differences in SI units. No dispatch or model choice.
function margins(rows)
    X.check(Tuple(x.method for x in rows)==S.METHODS,"missing comparator")
    _,d,g,t,f = rows
    all(r->r.status===:ok && !ismissing(r.metrics),(d,g,t,f)) || return missing
    (ismissing(g.curves) || ismissing(d.curves)) && return missing
    fd,fg = d.curves.main.rmse,g.curves.main.rmse
    qd,qg,qt,qf = (r.metrics.position.rmse for r in (d,g,t,f))
    (;force_fraction=.80fd-fg,force_absolute=fd-fg-.020,
      position_fraction=.80qd-qg,position_absolute=qd-qg-.00050,
      table_allowance=min(qt,qf)+.00050-qg)
end
end
