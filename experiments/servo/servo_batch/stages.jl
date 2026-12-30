# Each stage publishes one receipt last. Its SHA-256 must come from an external ledger.
const STEPS=("prepare","fit","commit","release","issue","compare","score")
const PACKS=(("train","deferred","secret"),("fit",),("pyfit",),("fixed",),("issued",),
             ("pyissue","comparison"),("results",))
const PARENT=Dict("train"=>"root","deferred"=>"train","secret"=>"deferred","fit"=>"train",
    "pyfit"=>"train","fixed"=>"pyfit","issued"=>"fixed","pyissue"=>"fixed",
    "comparison"=>"pyissue","results"=>"comparison")
function stepnumber(tag)
    i=findfirst(==(tag),STEPS)
    check(!isnothing(i),"unknown stage")
    i
end
receiptname(i)=string(i)*"-"*STEPS[i]*".tsv"
function chain(b,path,through,pin)
    identity(b)
    pins=Dict("root"=>b.root)
    for i in through:-1:1
        doc=readfile(path,receiptname(i))
        check(sha(doc)==pin,"receipt does not match external commitment")
        rows=records(doc)
        head=rows[1]
        check(length(rows)==1+length(PACKS[i]) && length(head)==4 &&
              head[1:3]==["servo-stage-v1",STEPS[i],b.root] && validsha(head[4]),
              "wrong receipt or registered run")
        for (r,tag) in zip(rows[2:end],PACKS[i])
            check(length(r)==2 && r[1]==tag && validsha(r[2]),"wrong receipt pack")
            pins[tag]=String(r[2])
        end
        pin=head[4]
    end
    check(pin==b.root,"broken commitment chain")
    pins
end
function publish(b,path,i,prev,pins)
    data=line("servo-stage-v1",STEPS[i],b.root,prev)*join(line(n,pins[n]) for n in PACKS[i])
    create(joinpath(path,receiptname(i)),data)
    sha(data)
end
function put!(root,pins,name,files)
    pins[name]=savepack(joinpath(root,name),name,pins[PARENT[name]],files)
end
function fetchpack(root,pins,name)
    loadpack(joinpath(root,name),name,pins[PARENT[name]],pins[name])
end
function prepare(build,b,dir)
    identity(b)
    check(isabspath(dir) && !ispath(dir) && !islink(dir),"choose a new absolute run directory")
    mkdir(dir)
    bundle=build()
    pins=Dict("root"=>b.root)
    put!(dir,pins,"train",bundle.train)
    put!(dir,pins,"deferred",bundle.plans)
    put!(dir,pins,"secret",bundle.secret)
    publish(b,dir,1,b.root,pins)
end
function reviewcheck(b,doc,pin,decision,decision_sha)
    state=doc["state.tsv"]
    if state==line("servo-comparison-v1","agree")
        check(isnothing(decision) && isnothing(decision_sha),"unexpected review override")
        return "clear"
    end
    check(state==line("servo-comparison-v1","review"),"unresolved fixed-model disagreement")
    check(!isnothing(decision) && validsha(decision_sha) && sha(decision)==decision_sha,
          "coordinator review required before opening targets")
    r=only(records(decision))
    check(length(r)==5 && r[1:4]==["servo-review-v1",b.root,pin,"retain-original"] &&
          validsha(r[5]),"review belongs to another run or comparison")
    decision_sha
end

function advance(b,dir,stage,pin;incoming=nothing,incoming_sha=nothing,
                 writer=nothing,decision=nothing,decision_sha=nothing)
    identity(b)
    root=absdir(dir)
    i=stepnumber(stage)
    check(i>1 && validsha(pin),"expected preceding stage pin")
    pins=chain(b,root,i-1,pin)
    check(!ispath(joinpath(root,receiptname(i))) &&
          all(n->!ispath(joinpath(root,n)),PACKS[i]),"stage already exists, including partial outputs")
    check((stage in ("commit","compare")) == (!isnothing(incoming) && validsha(incoming_sha)),
          "wrong external packet arguments")
    check((stage=="commit")==!isnothing(writer),"writer binding required only at commitment")
    check(stage=="score" || (isnothing(decision) && isnothing(decision_sha)),"premature review")
    getpack(n)=fetchpack(root,pins,n)
    storepack(n,f)=put!(root,pins,n,f)
    train=getpack("train")
    if stage=="fit"
        storepack("fit",calibrate(b,train))
    elseif stage=="commit"
        independent=loadpack(incoming,"pyfit",pins["train"],incoming_sha)
        checkfits(b,train,independent;writer)
        storepack("pyfit",independent)
        check(pins["pyfit"]==incoming_sha,"writer commitment changed")
    elseif stage=="release"
        independent=getpack("pyfit")
        checkfits(b,train,independent;writer=independent["implementation.tsv"])
        storepack("fixed",releasepack(b,train,getpack("fit"),getpack("deferred")))
    elseif stage=="issue"
        fixed=getpack("fixed")
        fit=getpack("fit")
        check(all(u->fixed[u*".laws.tsv"]==fit[u*".laws.tsv"],b.units),"wrong primary bundle")
        storepack("issued",issuepack(b,train,fixed))
    elseif stage=="compare"
        second=loadpack(incoming,"pyissue",pins["fixed"],incoming_sha)
        doc=compare(b,train,getpack("fit"),getpack("pyfit"),getpack("fixed"),getpack("issued"),second)
        storepack("pyissue",second)
        check(pins["pyissue"]==incoming_sha,"issued commitment changed")
        storepack("comparison",doc)
    else
        doc=getpack("comparison")
        review=reviewcheck(b,doc,pin,decision,decision_sha)
        fit=getpack("fit"); independent=getpack("pyfit"); fixed=getpack("fixed")
        issued=getpack("issued"); second=getpack("pyissue")
        check(compare(b,train,fit,independent,fixed,issued,second)==doc,"comparison changed")
        # First read of the target pack since private generation.
        results=measures(b,train,fixed,fit,issued,second,getpack("secret"))
        results["release.tsv"]=line("servo-scored-v1",b.root,pin,review)*
            join(line(k,pins[k]) for k in sort(collect(keys(pins))))
        !isnothing(decision) && (results["review.tsv"]=decision)
        storepack("results",results)
    end
    publish(b,root,i,pin,pins)
end
