# Nothing in this file accepts a hidden state, force oracle or outcome packet.
function readissue(text,plan,model,training_sha)
    d=X.plan(plan)
    laws=X.laws(model,training_sha)
    h=1+length(d.reference)
    rows=records(text)
    check(length(rows)==1+5*(h+1) && rows[1]==["servo-issue-v1",d.id,sha(model),sha(plan)],
          "receipt shape or header mismatch")
    out=NamedTuple[]
    for (i,f) in enumerate(laws)
        ix=2+(i-1)*(h+1)
        header=rows[ix]
        check(length(header)==4 && header[1:2]==["status",String(f.kind)],"bad receipt order")
        bad=parse(Int,header[4])
        ok=header[3]=="ok"
        valid=f.status===:ok ? (ok ? bad==0 : header[3]=="diverged" && 1<=bad<=h) :
              header[3]==String(f.status) && bad==1
        check(valid && string(bad)==header[4],"invalid status or failure index")
        q,u=Float64[],Float64[]
        for j in 1:h
            row=rows[ix+j]
            check(length(row)==4 && row[1:2]==[String(f.kind),string(7+j)],"receipt target index")
            if ok
                pos,act=num.(row[3:4])
                check(abs(pos)<=S.LIMIT && abs(act)<=S.SAT,"invalid issued position or force")
                push!(q,pos); push!(u,act)
            else
                check(row[3:4]==["NA","NA"],"partial output for failed trajectory")
            end
        end
        ok && check(u[1]==d.origin.u[end],"incorrect measured force at the origin")
        push!(out,(;kind=f.kind,status=Symbol(header[3]),bad,q,u))
    end
    out
end

function fixedloss(text,training,model,fits)
    rows=records(text)
    check(length(rows)==6 && rows[1]==["servo-fixed-v1",sha(training),sha(model)],
          "fixed objectives bound to wrong coefficients")
    loss=Union{Missing,Float64}[]
    for (i,f) in enumerate(fits)
        r=rows[i+1]
        check(length(r)==2 && r[1]==String(f.kind),"fixed objective order")
        x=r[2]=="NA" ? missing : num(r[2])
        check(f.status===:ok ? !ismissing(x) && x>=0 : ismissing(x),"fixed objective status")
        push!(loss,x)
    end
    loss
end

function replayloss(law,rows)
    total=0.
    for d in rows
        o=S.Origin(d.y[1:7],d.u[1:7])
        r=S.replay(law,o,d.u[8:end])
        r.status===:ok || return Inf
        total+=sum(abs2,r.positions-d.y[8:end])/length(r.positions)
    end
    total/length(rows)
end
lossmatch(x,v) = abs(x-v)<=1e-14+1e-8*abs(x)
better(x,v) = x-v>1e-12+1e-4*x

function compare(b,train,fit,independent,fixed,issued,second)
    identity(b)
    primary=checkfits(b,train,fit)
    writer=independent["implementation.tsv"]
    other=checkfits(b,train,independent;writer)
    check(second["implementation.tsv"]==writer,"verifier implementation changed")
    names=[planid(u,j)*".issued.tsv" for u in b.units for j in 1:4]
    exactset(keys(issued),names)
    exactset(keys(second),[names;[u*".fixed.tsv" for u in b.units];"implementation.tsv"])
    check(fixed["links.tsv"]==linktext(b),"unregistered links")
    loss=IOBuffer(); values=IOBuffer(); curves=IOBuffer()
    emit(loss,"unit","method","fit","independent","primary_loss","fixed_loss","replay_loss",
         "independent_loss","independent_replay","independent_minus_primary_parameters",
         "fixed_agrees","availability_agrees","better_independent","primary_rank","primary_ratio",
         "independent_rank","independent_ratio","primary_best","independent_best")
    emit(values,"unit","plan","method","primary_status","primary_first_bad","writer_status",
         "writer_first_bad","pairs","max_abs_m","max_abs_N","agree")
    emit(curves,"unit","method","speed","primary_N","independent_N","independent_minus_primary_N")
    blocked=review=false
    for (i,u) in enumerate(b.units)
        model=fit[u*".laws.tsv"]
        training=train[u*".training.tsv"]
        data=checktraining(training)
        check(model==fixed[u*".laws.tsv"],"primary model changed")
        independent_losses=fixedloss(second[u*".fixed.tsv"],training,model,primary[i])
        for (f,g,x) in zip(primary[i],other[i],independent_losses)
            have=f.status===:ok
            alt=g.status===:ok
            both=have && alt
            a=have ? replayloss(f.law,data) : missing
            c=alt ? replayloss(g.law,data) : missing
            match=!have || (lossmatch(f.loss,x) && lossmatch(f.loss,a))
            improve=both && (better(f.loss,g.loss) || better(f.loss,c))
            blocked |= !match
            review |= (have!=alt || improve || (alt && !isfinite(c)))
            delta=both ? vectorfield(g.law.p .- f.law.p) : missing
            emit(loss,u,f.kind,f.status,g.status,f.loss,x,a,g.loss,c,delta,match,have==alt,improve,
                 f.rank,f.ratio,g.rank,g.ratio,f.best,g.best)
            for v in .04:.04:1.20
                p=have ? S.force(f.law,v) : missing
                q=alt ? S.force(g.law,v) : missing
                emit(curves,u,f.kind,v,p,q,q-p)
            end
        end
        for j in 1:4
            id=planid(u,j)
            plan=fixed[id*".plan.tsv"]
            checkedplan(b,u,j,plan)
            a=readissue(issued[id*".issued.tsv"],plan,model,sha(training))
            c=readissue(second[id*".issued.tsv"],plan,model,sha(training))
            for (p,q) in zip(a,c)
                same=p.status===q.status && p.bad==q.bad
                full=same && p.status===:ok
                dx=full ? maximum(abs,p.q-q.q) : missing
                du=full ? maximum(abs,p.u-q.u) : missing
                agrees=same && (!full || dx<=1e-9 && du<=1e-7)
                blocked |= !agrees
                emit(values,u,id,p.kind,p.status,p.bad,q.status,q.bad,full ? length(p.q) : 0,dx,du,agrees)
            end
        end
    end
    state=blocked ? "blocked" : review ? "review" : "agree"
    Files("state.tsv"=>line("servo-comparison-v1",state),"loss.tsv"=>String(take!(loss)),
          "trajectories.tsv"=>String(take!(values)),"curves.tsv"=>String(take!(curves)))
end
