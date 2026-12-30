using Test
include("fabricated.jl")
const B=ServoBatch
const F=Fabricated
const S=B.S
const X=B.X
const R=B.R

haserror(x)=x isa Expr && (x.head in (:incomplete,:error) || any(haserror,x.args))
function replacecell(text,row,col,value)
    rows=String.(split(chop(text),'\n'))
    cells=String.(split(rows[row],'\t'))
    cells[col]=string(value)
    rows[row]=join(cells,'\t')
    join(rows,'\n')*"\n"
end
function decimalshift(text,row,col,delta)
    x=parse(Float64,B.records(text)[row][col])
    replacecell(text,row,col,x+delta)
end
function rowdict(files,name)
    table=B.records(files[name*".tsv"])
    [Dict(zip(first(table),x)) for x in table[2:end]]
end
function fake(Fd,Fg,Qd,Qg,Qt,Qf)
    [(;method=k,status=:ok,metrics=(position=(rmse=x,),),curves=(main=(rmse=y,),))
     for (k,x,y) in zip(B.METHODS,(0.,Qd,Qg,Qt,Qf),(0.,Fd,Fg,0.,0.))]
end

@testset "Lock, protocol arithmetic and no sampling" begin
    @test isnothing(B.REGISTERED)
    @test !isdefined(CoordinatorOnly,:prepare_private)
    @test_throws ArgumentError B.authorization()
    @test_throws ArgumentError B.Batch("not-a-file")
    @test_throws ArgumentError CoordinatorOnly.command(["prepare"])
    @test_throws ArgumentError CoordinatorOnly.command(["score"])
    @test !haserror(Meta.parseall(read(joinpath(@__DIR__,"registered.jl"),String)))
    @test B.validsha(B.fingerprints().code)
    @test B.validsha(B.fingerprints().environment)
    @test B.verdict(12,16)=="criterion_met"
    @test B.verdict(11,16)=="criterion_not_met"
    @test_throws ArgumentError B.verdict(12,15)
    @test B.inference(12,16).tail==2517/65536
    @test B.inference(0,16).lower==0
    @test B.inference(16,16).upper==1
    for k in 0:16
        s=B.inference(k,16)
        @test s.numerator==sum(binomial(16,j) for j in 0:16-k)
        for t in (s.lower,s.upper)
            @test isapprox((k-16t)^2,16t*(1-t)*B.Z95^2;atol=5e-14)
        end
    end
    a=fake(.20,.14,.010,.0065+.00050,.0065,.008)
    @test R.margins(a).table_allowance==0.
    @test !B.qualifies(fake(.20,.14,.010,nextfloat(.0065+.00050),.0065,.008))
    @test B.qualifies(a)
    for x in (fake(.20,.161,.010,.007,.008,.008),fake(.06,.041,.010,.007,.008,.008),
              fake(.20,.14,.010,.0081,.010,.010),fake(.20,.14,.001,.0006,.002,.002),
              fake(.20,.14,.010,.007,.0064,.008),fake(.20,.14,.010,.007,.008,.0064))
        @test !B.qualifies(x)
    end
    a[1]=merge(a[1],(status=:singular,))
    @test B.qualifies(a)
    a[5]=merge(a[5],(status=:singular,))
    @test !B.qualifies(a)
    @test R.errors(collect(1.:240.),zeros(240)).p95==228.
    @test B.lossmatch(1.,1. + .99e-8)
    @test !B.lossmatch(1.,1. + 1.01e-8)
    @test !B.better(1.,1. - .99e-4)
    @test B.better(1.,1. - 1.01e-4)
    @test_throws ArgumentError B.records("abc\r\n")
    @test_throws ArgumentError B.records("a\t\tb\n")
    @test_throws ArgumentError B.filecell("../data.tsv")
    @test_throws ArgumentError B.filecell("manifest.tsv")
    @test_throws ArgumentError B.filecell("x/y.tsv")
    @test B.coverage(zeros(8))[3]==1
end

const D=F.runcheck()
const b=D.b
const train=D.bundle.train
const secret=D.bundle.secret
const plans=D.bundle.plans
const model=D.fit["dev1.laws.tsv"]
const training=train["dev1.training.tsv"]
const firstid=B.planid("dev1",1)
const firstplan=plans[firstid*".plan.tsv"]
const fname=firstid*".issued.tsv"

@testset "All stages with fabricated responses" begin
    @test length(D.receipts)==7
    @test length(unique(D.receipts))==7
    @test B.chain(b,D.root,7,D.receipts[7])==D.pins
    @test_throws ArgumentError B.chain(b,D.root,6,D.receipts[7])
    @test_throws ArgumentError B.chain(b,D.root,7,B.sha("uncommitted"))
    @test_throws ArgumentError B.advance(b,D.root,"release",D.receipts[3])
    @test_throws ArgumentError B.prepare(()->error("must not start"),b,D.root)
    @test_throws ArgumentError B.loadpack(joinpath(D.root,"fixed"),"fixed",D.pins["fit"],D.pins["fixed"])
    @test_throws ArgumentError B.savepack(joinpath(D.dir,"mock-fit"),"pyfit",D.pins["train"],D.independent)
    @test B.packet("train",b.root,train)==B.packet("train",b.root,Dict(reverse(collect(train))))
    @test all(endswith(n,".training.tsv") for n in keys(train))
    @test all(n=="links.tsv" || endswith(n,".laws.tsv") || endswith(n,".plan.tsv") for n in keys(D.fixed))
    @test all(endswith(n,".issued.tsv") for n in keys(D.issued))
    @test all(isempty(intersect(keys(secret),keys(d))) for d in (train,D.fixed,D.issued))
    @test_throws ArgumentError X.laws(model,B.sha(train["dev2.training.tsv"]))
    @test_throws ArgumentError B.checkedplan(b,"dev2",1,firstplan)
    @test_throws ArgumentError B.checkfits(b,train,D.independent;writer="no")
    @test_throws ArgumentError B.checkfits(b,train,D.fit;writer=F.WRITER)
    @test_throws ArgumentError B.issuepack(b,train,merge(D.fixed,B.Files("links.tsv"=>"wrong\n")))
    @test_throws ArgumentError B.releasepack(b,train,D.fit,merge(plans,B.Files("unused.tsv"=>"x\n")))
    @test_throws ArgumentError B.checktraining(X.training_text(X.read_training(training)[1:3]))
    snap=B.fetchpack(D.root,D.pins,"comparison")
    @test snap["state.tsv"]==B.line("servo-comparison-v1","agree")
    @test all(r["agree"]=="true" for r in rowdict(snap,"trajectories"))
    @test length(rowdict(snap,"loss"))==10
    @test length(rowdict(snap,"curves"))==300
    @test length(rowdict(snap,"trajectories"))==40
    @test D.results["panel.tsv"]==B.fetchpack(D.root,D.pins,"results")["panel.tsv"]
    @test all(B.sha(B.fetchpack(D.root,D.pins,"train")[u*".training.tsv"])==
              B.sha(train[u*".training.tsv"]) for u in b.units)
    @test_throws ArgumentError B.reviewcheck(b,snap,D.receipts[6],"unexpected",B.sha("unexpected"))
end

function audit(second;independent=D.independent)
    B.compare(b,train,D.fit,independent,D.fixed,D.issued,second)
end
function vary(key,value)
    merge(D.second,B.Files(key=>value))
end
function disabled(fit,unit,kind)
    # Invent an agreed optimizer failure without running a different fit.
    out=copy(fit)
    modelname=unit*".laws.tsv"; optname=unit*".opt.tsv"
    newlaws=IOBuffer()
    for r in B.records(out[modelname])
        if r[1]==kind
            B.emit(newlaws,kind,"failed","no_convergence")
        else
            B.emit(newlaws,r...)
        end
    end
    out[modelname]=String(take!(newlaws))
    io=IOBuffer()
    for r in B.records(out[optname])
        if r[1]=="servo-opt-v1"
            B.emit(io,r[1],r[2],B.sha(out[modelname]))
        elseif r[2]!=kind
            B.emit(io,r...)
        elseif r[1]=="start"
            B.emit(io,"start",kind,r[3],0,"fabricated_failure",missing,missing)
        else
            B.emit(io,"pick",kind,"no_convergence",0,missing,missing,missing)
        end
    end
    out[optname]=String(take!(io))
    out
end

@testset "Independent optimizer and trajectory disagreements" begin
    raw=D.issued[fname]
    @test B.readissue(raw,firstplan,model,B.sha(training))[1].bad==0
    for (row,col,x) in ((1,4,B.sha("swapped")),(2,4,"1"),(3,2,"9"),(3,3,"Inf"),
                        (3,4,"8"),(4,4,"NA"),(4,3,"1.6"))
        @test_throws ArgumentError B.readissue(replacecell(raw,row,col,x),firstplan,model,B.sha(training))
    end
    @test_throws ArgumentError B.readissue(raw,firstplan,model,B.sha("swap"))
    @test_throws ArgumentError B.readissue(raw*"extra\n",firstplan,model,B.sha(training))
    for (col,step) in ((3,1e-9),(4,1e-7))
        agree=audit(vary(fname,decimalshift(raw,4,col,step*.9)))
        @test agree["state.tsv"]==B.line("servo-comparison-v1","agree")
        block=audit(vary(fname,decimalshift(raw,4,col,step*1.1)))
        @test block["state.tsv"]==B.line("servo-comparison-v1","blocked")
        @test count(r->r["agree"]=="false",rowdict(block,"trajectories"))==1
        @test_throws ArgumentError B.reviewcheck(b,block,D.receipts[6],nothing,nothing)
    end
    fixedname="dev1.fixed.tsv"
    fixedloss=D.second[fixedname]
    changed=audit(vary(fixedname,decimalshift(fixedloss,2,2,1e-8)))
    @test changed["state.tsv"]==B.line("servo-comparison-v1","blocked")
    @test_throws ArgumentError audit(vary(fixedname,replacecell(fixedloss,1,3,B.sha("other"))))
    @test_throws ArgumentError audit(vary("implementation.tsv","writer changed\n"))
    @test_throws ArgumentError audit(vary("extra.tsv","unauthorized\n"))
    @test_throws ArgumentError audit(vary(fname,D.second["dev2p1.issued.tsv"]))
    # The complete divergent status must disagree, even with no numeric pairs.
    rows=B.records(raw)
    h=1+length(X.plan(firstplan).reference)
    io=IOBuffer()
    B.emit(io,rows[1]...); B.emit(io,"status","viscous","diverged",2)
    for k in 8:7+h
        B.emit(io,"viscous",k,"NA","NA")
    end
    for row in rows[3+h:end]
        B.emit(io,row...)
    end
    failed=String(take!(io))
    @test audit(vary(fname,failed))["state.tsv"]==B.line("servo-comparison-v1","blocked")
    @test_throws ArgumentError audit(vary(fname,replacecell(failed,3,3,"0.0")))
    opt=D.fit["dev1.opt.tsv"]
    for (r,c,value) in ((1,2,B.sha("changed")),(2,3,"2"),(2,7,"1.2"),(3,4,"0"),(3,5,"0"),
                        (3,6,"0"),(3,7,"1"),(4,6,"NaN"))
        @test_throws ArgumentError B.optread(replacecell(opt,r,c,value),training,model)
    end
    lower=copy(D.independent)
    lower["dev1.opt.tsv"]=replacecell(opt,2,6,"0.0")
    review=audit(D.second;independent=lower)
    @test review["state.tsv"]==B.line("servo-comparison-v1","review")
    @test_throws ArgumentError B.reviewcheck(b,review,D.receipts[6],nothing,nothing)
    text=B.line("servo-review-v1",b.root,D.receipts[6],"retain-original",B.sha("fabricated only"))
    @test B.reviewcheck(b,review,D.receipts[6],text,B.sha(text))==B.sha(text)
    @test_throws ArgumentError B.reviewcheck(b,review,D.receipts[5],text,B.sha(text))
    @test_throws ArgumentError B.reviewcheck(b,changed,D.receipts[6],text,B.sha(text))
end

@testset "Failure denominator and guard against partial scoring" begin
    fail=disabled(D.fit,"dev1","table")
    fixed=B.releasepack(b,train,fail,plans)
    issued=B.issuepack(b,train,fixed)
    second=F.mockissue(train,fixed,issued)
    loss=B.compare(b,train,fail,D.independent,fixed,issued,second)
    @test loss["state.tsv"]==B.line("servo-comparison-v1","review")
    agree=B.compare(b,train,fail,F.mockfit(fail),fixed,issued,second)
    @test agree["state.tsv"]==B.line("servo-comparison-v1","agree")
    output=B.measures(b,train,fixed,fail,issued,second,secret)
    m=first(rowdict(output,"devices"))
    @test m["success"]=="false" && m["Qt"]=="NA"
    @test m["table_allowance"]=="NA"
    @test count(r->r["no_convergence"]=="1",rowdict(output,"denominators"))==4
    @test count(r->r["status"]=="no_convergence" && r["n_position"]=="0" &&
                r["measured_rmse"]=="NA",rowdict(output,"runs"))==4
    @test count(r->r["method"]=="table" && r["measured_rmse"]=="NA",rowdict(output,"pairs"))==2
    for key in ("bindings.tsv","dev1.parameters.tsv","dev1.states.tsv",firstid*".target.tsv")
        corrupt=merge(secret,B.Files(key=>secret[key]*"extra\n"))
        @test_throws ArgumentError B.measures(b,train,D.fixed,D.fit,D.issued,D.second,corrupt)
    end
    target=secret[firstid*".target.tsv"]
    @test_throws ArgumentError B.targetread(firstid,replacecell(target,3,4,".11"),firstplan)
    @test_throws ArgumentError B.targetread(firstid,replacecell(target,4,1,"10"),firstplan)
    @test_throws ArgumentError B.storedsupport(replacecell(secret["dev1.states.tsv"],2,6,"0.0"),
                                             "dev1",training)
end

@testset "Every ancillary table and paired denominator" begin
    getrows(name)=rowdict(D.results,name)
    panel=only(getrows("panel"))
    @test panel["scope"]=="fabricated" && panel["criterion"]=="no_verdict"
    @test panel["devices"]=="2"
    for (name,count) in (("ledger",8),("support",8),("fit",10),("laws",10),("grid",350),
                         ("origin",8),("runs",40),("power",80),("pairs",20),
                         ("denominators",20),("devices",2))
        @test length(getrows(name))==count
    end
    @test all(r["issued_sat_count"]!="NA" && r["logged_status"]=="ok" for r in getrows("runs"))
    @test all(r["total"]==r["ok"]==r["logged_ok"]=="2" for r in getrows("denominators"))
    @test all(r["passive_law"]=="true" && r["negative_steps"]=="0" for r in getrows("power"))
    @test maximum(B.num(r["max_abs_balance_J"]) for r in getrows("power"))<1e-11
    @test all(B.num(r["zero_drive_abs_bound_m"])>=0 for r in getrows("power"))
    @test all(B.num(r["fraction_outside"])==0 for r in getrows("origin"))
    @test all(B.num(r["n_position"])==B.num(r["n_force"])+1 for r in getrows("runs"))
    for unit in b.units
        support=filter(x->x["unit"]==unit,getrows("support"))
        @test sum(B.num(r["n_proxy"]) for r in support)==954
        @test sum(B.num(r["saturated"]) for r in support)==68
        @test [sum(B.num(r["bin"*string(k)]) for r in support) for k in 1:9]==[76,95,93,134,122,145,135,145,9]
        v=B.num(support[1]["V_device"])
        @test v==maximum(B.num(r["V_run"]) for r in support)
        @test all(r["grid"]!="tail" || B.num(r["speed"])>v for r in getrows("grid") if r["unit"]==unit)
    end
    runs=getrows("runs")
    for p in getrows("pairs")
        find(arm)=only(filter(t->t["unit"]==p["unit"] && t["method"]==p["method"] && t["arm"]==arm,runs))
        left,right=find.(split(p["contrast"],'-'))
        @test all(B.num(p[k])==B.num(left[k])-B.num(right[k]) for k in B.SCORES)
    end
    for p in getrows("laws")
        rows=filter(x->x["unit"]==p["unit"] && x["method"]==p["method"],getrows("grid"))
        for label in ("main","tail")
            xs=filter(x->x["grid"]==label,rows)
            @test all(B.num(x["abs_error_N"])==abs(B.num(x["force_N"])-B.num(x["truth_N"])) for x in xs)
            @test B.num(p[label*"_rmse"])≈sqrt(sum(B.num(x["abs_error_N"])^2 for x in xs)/length(xs))
            @test B.num(p[label*"_min_W"])==minimum(B.num(x["power_W"]) for x in xs)
        end
        @test B.num(p["low_max"])==maximum(B.num(x["abs_error_N"]) for x in rows[1:5])
    end
    # Invented scalar data only. Check both directions of the power sign.
    o=S.Origin([zeros(6);.01],zeros(7))
    active=S.Law(:signed,fill(-.35,8))
    q=S.advance(active,.01,0.,0.,0.)
    audit_power=B.powertrace(active,o,[q],[0.])
    @test audit_power[3]<0 && audit_power[4]==audit_power[5]==1 && audit_power[6]>0
    @test audit_power[2]<1e-14
    passive=S.Law(:viscous,[.5])
    z=S.advance(passive,.01,0.,0.,0.)
    @test abs(z)<=B.storagebound(o)
    @test B.powertrace(passive,o,[z],[0.])[6]==0.
end

@testset "Blocked comparison cannot open outcomes" begin
    wrong=vary(fname,decimalshift(D.issued[fname],4,3,2e-8))
    # Rebuild the *public* stages only. No secret directory exists here.
    dir=joinpath(D.dir,"blocked")
    mkdir(dir)
    for i in 1:5
        name=B.receiptname(i)
        B.create(joinpath(dir,name),B.readfile(D.root,name))
    end
    pins=B.chain(b,dir,5,D.receipts[5])
    for name in ("train","fit","pyfit","fixed","issued")
        data=B.fetchpack(D.root,pins,name)
        @test B.savepack(joinpath(dir,name),name,pins[B.PARENT[name]],data)==pins[name]
    end
    incoming=joinpath(D.dir,"bad-return")
    digest=B.savepack(incoming,"pyissue",pins["fixed"],wrong)
    commit=B.advance(b,dir,"compare",D.receipts[5];incoming,incoming_sha=digest)
    @test commit!=D.receipts[6]
    @test !ispath(joinpath(dir,"secret"))
    reason=try
        B.advance(b,dir,"score",commit)
        "unexpected success"
    catch ex
        sprint(showerror,ex)
    end
    @test occursin("unresolved fixed-model disagreement",reason)
    @test !ispath(joinpath(dir,"results"))
    @test !ispath(joinpath(dir,B.receiptname(7)))
    @test_throws ArgumentError B.advance(b,dir,"score",D.receipts[6])
end
