# Pure mechanics. The sampler and evaluation schedule are absent from this module.
function drag(p,v)
    b,d,c,s,w,z,n=p
    b*v+d*abs(v)*v+(c+s/(1+(abs(v)/w)^n))*v/hypot(v,z)
end

# All eight endpoints matter for support. Intermediate RK stages are not endpoints.
function interval(p,q,v,u)
    h=.020/8
    endpoint=Vector{Float64}(undef,8)
    accel(x,w)=u-8*x-drag(p,w)
    for k in 1:8
        k1,l1=v,accel(q,v)
        k2,l2=v+h*l1/2,accel(q+h*k1/2,v+h*l1/2)
        k3,l3=v+h*l2/2,accel(q+h*k2/2,v+h*l2/2)
        k4,l4=v+h*l3,accel(q+h*k3,v+h*l3)
        q+=h*(k1+2k2+2k3+k4)/6
        v+=h*(l1+2l2+2l3+l4)/6
        endpoint[k]=v
    end
    check(isfinite(q) && all(isfinite,endpoint),"nonfinite RK4 state")
    q,v,endpoint
end

function parameters(u,p,settings)
    check(length(p)==7 && length(settings)==6 && all(isfinite,p),"parameter shape")
    line("servo-parameters-v1",u,"b","d","c","s","w","z","n","q0","v0","amp","freq","phase","sensor")*
        line("values",u,p...,settings...)
end
function lawparams(b,u,text)
    rows=records(text)
    check(length(rows)==2 && length(rows[2])==15,"invalid parameter record")
    p=Tuple(num.(rows[2][3:9]))
    settings=b.live ? Tuple(num.(rows[2][10:end])) : ntuple(_->missing,6)
    check(text==parameters(u,p,settings),"wrong parameter binding")
    p
end
function calibration_states(u,runs)
    io=IOBuffer()
    emit(io,"servo-calibration-states-v1",u,"k","q","v","endpoints")
    for d in runs
        check(length(d.q)==length(d.v)==length(d.y)==length(d.ends)+1,"bad hidden calibration")
        for k in eachindex(d.q)
            emit(io,"state",d.id,k,d.q[k],d.v[k],k==length(d.q) ? missing : vectorfield(d.ends[k]))
        end
    end
    String(take!(io))
end

function storedsupport(text,u,training)
    rows=records(text)
    check(rows[1]==["servo-calibration-states-v1",u,"k","q","v","endpoints"],"hidden support header")
    ix=2
    extrema_per_record=Float64[]
    for d in checktraining(training)
        vmax=0.
        for k in eachindex(d.y)
            row=rows[ix]; ix+=1
            check(length(row)==6 && row[1:3]==["state",d.id,string(k)],"wrong support order")
            num(row[4])
            v=abs(num(row[5]))
            if k<length(d.y)
                vz=num.(split(row[6],','))
                check(length(vz)==8 && vz[end]==num(rows[ix][5]),"missing or shifted RK4 endpoint")
                v=max(v,maximum(abs,vz))
            else
                check(row[6]=="NA","unexpected final substeps")
            end
            vmax=max(vmax,v)
        end
        push!(extrema_per_record,vmax)
    end
    check(ix==length(rows)+1 && maximum(extrema_per_record)>0,"invalid calibration support")
    extrema_per_record
end
function targettext(id,d)
    n=length(d.y)
    check(length(d.q)==length(d.v)==n && length(d.u)==n-1,"unaligned outcomes")
    io=IOBuffer()
    emit(io,"servo-target-v1",id,n)
    for k in 6:n
        emit(io,k,d.q[k],d.v[k],d.y[k],k==n ? missing : d.u[k])
    end
    String(take!(io))
end
function targetread(id,text,plan)
    d=X.plan(plan)
    n=8+length(d.reference)
    rows=records(text)
    check(d.id==id && rows[1]==["servo-target-v1",id,string(n)] && length(rows)==n-4,
          "wrong target or horizon")
    q,v,y,u=Float64[],Float64[],Float64[],Float64[]
    for k in 6:n
        r=rows[k-4]
        check(length(r)==5 && r[1]==string(k),"misaligned target")
        push!(q,num(r[2])); push!(v,num(r[3])); push!(y,num(r[4]))
        if k==n
            check(r[5]=="NA","unexpected terminal force")
        else
            push!(u,num(r[5]))
        end
    end
    check(Tuple(y[1:2])==d.origin.y[6:7] && Tuple(u[1:2])==d.origin.u[6:7],
          "origin does not match scored record")
    (;q,v,y,u)
end

const BIND_HEADER = ("unit","arm","plan","parameters_sha","training_sha","support_sha","plan_sha","target_sha")
function bindingrow(u,j,train,plans,secret)
    id=planid(u,j)
    line(u,ARMS[j],id,sha(secret[u*".parameters.tsv"]),sha(train[u*".training.tsv"]),
        sha(secret[u*".states.tsv"]),sha(plans[id*".plan.tsv"]),sha(secret[id*".target.tsv"]))
end

# Build the observable, embargoed and sealed packets in separate dictionaries.
function assemble(source,b)
    identity(b)
    train,plans,secret=Files(),Files(),Files()
    ledger=IOBuffer()
    emit(ledger,BIND_HEADER...)
    for (i,u) in enumerate(b.units)
        d=source(i,u)
        check(length(d.cal)==length(d.arms)==4,"incomplete device")
        text=X.training_text([(;r.id,r.y,r.u) for r in d.cal])
        checktraining(text)
        train[u*".training.tsv"]=text
        secret[u*".parameters.tsv"]=parameters(u,d.p,d.settings)
        secret[u*".states.tsv"]=calibration_states(u,d.cal)
        for (j,arm) in enumerate(d.arms)
            id=planid(u,j)
            o=S.Origin(arm.y[1:7],arm.u[1:7])
            plan=X.plan_text(id,o,arm.ctrl,arm.r[8:end])
            checkedplan(b,u,j,plan)
            plans[id*".plan.tsv"]=plan
            secret[id*".target.tsv"]=targettext(id,arm)
            print(ledger,bindingrow(u,j,train,plans,secret))
        end
    end
    secret["bindings.tsv"]=String(take!(ledger))
    (;train,plans,secret)
end
