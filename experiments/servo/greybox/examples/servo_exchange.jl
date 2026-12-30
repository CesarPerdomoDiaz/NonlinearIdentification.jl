# Portable uncompressed UTF-8 TSV for the blind replay. No truth import.
if !isdefined(@__MODULE__, :ServoFriction)
    include("servo_friction.jl")
end

module ServoExchange
using SHA
import ..ServoFriction as S
digest(text::AbstractString) = bytes2hex(sha256(codeunits(text)))
check(ok,message) = ok || throw(ArgumentError(message))
row(io,items...) = println(io,join(items,'\t'))
function fields(text)
    check(endswith(text,"\n") && !occursin('\r',text),"expected LF-terminated TSV")
    [split(line,'\t';keepempty=true) for line in split(chop(text;tail=1),'\n';keepempty=true)]
end
function identifier(id)
    check(occursin(r"^[A-Za-z0-9_-]{1,48}\z",id),"invalid opaque id")
    String(id)
end
function number(x)
    check(occursin(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\z",x),
          "expected decimal value")
    n = parse(Float64,x)
    check(isfinite(n),"expected finite binary64")
    n
end

function training_text(records)
    io = IOBuffer()
    row(io,"servo-training-v1","index","position_m","applied_N")
    ids = [identifier(t.id) for t in records]
    check(!isempty(ids) && allunique(ids),"unique training ids required")
    for d in records
        S.training_record(d.id,d.y,d.u) # validate, then write the raw observation
        for k in eachindex(d.y)
            row(io,d.id,k,d.y[k],k==length(d.y) ? "NA" : d.u[k])
        end
    end
    String(take!(io))
end

# Accept observable channels only. Neither truth nor a reference schedule is
# part of the estimator input. Each run must end explicitly at its final y.
function read_training(text)
    data = fields(text)
    check(data[1]==["servo-training-v1","index","position_m","applied_N"],"bad training header")
    out = NamedTuple[]
    i = 2
    while i <= length(data)
        id = identifier(data[i][1])
        y,u = Float64[],Float64[]
        while true
            check(i<=length(data),"unterminated training record")
            entry = data[i]
            check(length(entry)==4 && entry[1]==id && entry[2]==string(length(y)+1),
                  "unordered, repeated or extra training channel")
            push!(y,number(entry[3]))
            i += 1
            entry[4]=="NA" && break
            push!(u,number(entry[4]))
        end
        S.training_record(id,y,u)
        push!(out,(;id,y,u))
    end
    check(!isempty(out) && allunique(d.id for d in out),"unique training ids required")
    out
end

function law_text(training,results)
    check(Tuple(x.kind for x in results)==S.METHODS,"missing comparator or wrong order")
    io = IOBuffer()
    row(io,"servo-laws-v1",digest(training))
    for f in results
        if f.status===:ok
            check(f.kind===f.law.kind,"mismatched method")
            row(io,f.kind,f.law.p...)
        else
            check(f.status in (:singular,:no_convergence) && isnothing(f.law),"unknown fit failure")
            row(io,f.kind,"failed",f.status)
        end
    end
    String(take!(io))
end

"""Fit and seal a complete, already acquired set of training runs."""
function calibrate(training;training_sha)
    check(digest(training)==training_sha,"changed training packet")
    rows = read_training(training)
    check(Tuple(length(d.y) for d in rows)==(211,253,237,281),"wrong calibration design")
    fits = S.train(rows)
    model = law_text(training,fits)
    (;fits,model,model_sha=digest(model))
end

function laws(text,train_sha)
    data = fields(text)
    check(length(data)==length(S.METHODS)+1 && data[1]==["servo-laws-v1",train_sha] &&
          occursin(r"^[a-f0-9]{64}\z",train_sha),"wrong training digest or incomplete bundle")
    map(enumerate(S.METHODS)) do (i,kind)
        values = data[i+1]
        check(first(values)==String(kind),"wrong method order")
        if length(values)==3 && values[2]=="failed"
            check(values[3] in ("no_convergence","singular"),"unknown fit failure")
            return (;kind,status=Symbol(values[3]),law=nothing)
        end
        (;kind,status=:ok,law=S.Law(kind,number.(values[2:end])))
    end
end

# Force at P is already available. Future commands, future observations
# and a reference at the final target have no fields in this packet.
function plan_text(id,o::S.Origin,c::S.Controller,reference)
    check(all(isfinite,reference),"nonfinite plan")
    io = IOBuffer()
    row(io,"servo-plan-v1",identifier(id),c.kp,c.kd,length(reference)+1)
    for k in 1:S.P
        row(io,"prefix",k,o.y[k],o.u[k])
    end
    for (j,r) in enumerate(reference)
        row(io,"reference",S.P+j,r)
    end
    String(take!(io))
end

function plan(text)
    rows = fields(text)
    header = rows[1]
    check(length(header)==5 && header[1]=="servo-plan-v1","wrong plan header")
    id = identifier(header[2])
    c = S.Controller(number(header[3]),number(header[4]))
    n = parse(Int,header[5])
    check(n>=1 && n==length(rows)-S.P,"incomplete or extended plan")
    y,u,r = zeros(S.P),zeros(S.P),zeros(n-1)
    for k in 1:length(rows)-1
        values = rows[k+1]
        label,width = k<=S.P ? ("prefix",4) : ("reference",3)
        check(length(values)==width && values[1]==label && values[2]==string(k),
              "unexpected channel or time index")
        if k<=S.P
            y[k],u[k] = number.(values[3:4])
        else
            r[k-S.P] = number(values[3])
        end
    end
    (;id,origin=S.Origin(y,u),controller=c,reference=r)
end

function issue(model_text,plan_text;training_sha,model_sha,plan_sha)
    check(digest(plan_text)==plan_sha,"changed plan")
    check(digest(model_text)==model_sha,"changed model")
    frozen = laws(model_text,training_sha)
    d = plan(plan_text)
    io = IOBuffer()
    row(io,"servo-issue-v1",d.id,model_sha,plan_sha)
    for fit in frozen
        out = fit.status===:ok ? S.forecast(fit.law,d.origin,d.controller,d.reference) :
            (;status=fit.status,first_bad=1)
        row(io,"status",fit.kind,out.status,out.first_bad)
        for j in 1:(length(d.reference)+1)
            if out.status===:ok
                row(io,fit.kind,S.P+j,out.positions[j],out.forces[j])
            else
                row(io,fit.kind,S.P+j,"NA","NA")
            end
        end
    end
    String(take!(io))
end
end
