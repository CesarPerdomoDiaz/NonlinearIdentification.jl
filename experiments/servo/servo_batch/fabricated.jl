# Reuse only the four public calibration records. The two labels and writer
# responses below are artificial. No held controller, new signal or key.
include("batch.jl")
module Fabricated
import ..ServoBatch as B
const ServoFriction=B.S
const ServoExchange=B.X
include(joinpath(B.SEALED,"examples","servo_training.jl"))
const T=ServoTraining
const WRITER=B.line("servo-writer-v1",B.sha("fabricated local echo"),B.sha("development only"))

function traced(row,i)
    n,x,w,_,_,phase=T.TRAIN[i]
    p=(.28,.08,.25,.55,.20,.040,2.)
    q=[x]; v=[w]; ends=Vector{Float64}[]
    for force in row.u
        x,w,z=B.interval(p,x,w,force)
        push!(q,x); push!(v,w); push!(ends,z)
    end
    for k in 1:n
        B.check(abs(row.y[k]-q[k]-T.perturb((k-1)*B.S.H,phase))<1e-12,
                "development RK4 disagreement")
    end
    (;row...,q,v,ends,ctrl=T.CTRL)
end
function inputs()
    b=B.Batch()
    rows=[traced(d,i) for (i,d) in enumerate(T.training())]
    B.assemble(b) do i,u
        cal=[merge(r,(id=u*"r"*string(j),)) for (j,r) in enumerate(rows)]
        # Repackage the same four recordings. Reverse only their order under the second label.
        arms=i==1 ? rows : reverse(rows)
        (;p=(.28,.08,.25,.55,.20,.040,2.),settings=ntuple(_->missing,6),cal,arms)
    end
end

function mockfit(fit)
    out=copy(fit)
    out["implementation.tsv"]=WRITER
    out
end
function mockissue(train,fixed,issued)
    out=copy(issued)
    out["implementation.tsv"]=WRITER
    for u in B.Batch().units
        model=fixed[u*".laws.tsv"]
        training=train[u*".training.tsv"]
        rows=B.checktraining(training)
        tag=B.sha(training)
        s=B.line("servo-fixed-v1",tag,B.sha(model))
        for f in B.X.laws(model,tag)
            loss=isnothing(f.law) ? missing : B.replayloss(f.law,rows)
            s*=B.line(f.kind,loss)
        end
        out[u*".fixed.tsv"]=s
    end
    out
end
function workspace()
    B.check(isnothing(B.REGISTERED),"run fabricated checks in the locked tree only")
    i=1
    while ispath(joinpath(@__DIR__,"check-"*string(i)))
        i+=1
    end
    dir=joinpath(@__DIR__,"check-"*string(i))
    mkdir(dir)
    dir
end
function runcheck()
    b=B.Batch()
    dir=workspace()
    root=joinpath(dir,"fabricated")
    bundle=inputs()
    receipts=String[]
    record(x)=push!(receipts,x)
    record(B.prepare(()->bundle,b,root))
    record(B.advance(b,root,"fit",last(receipts)))
    pins=B.chain(b,root,2,last(receipts))
    fit=B.fetchpack(root,pins,"fit")
    independent=mockfit(fit)
    path1=joinpath(dir,"mock-fit")
    sha1=B.savepack(path1,"pyfit",pins["train"],independent)
    record(B.advance(b,root,"commit",last(receipts);incoming=path1,incoming_sha=sha1,writer=WRITER))
    record(B.advance(b,root,"release",last(receipts)))
    record(B.advance(b,root,"issue",last(receipts)))
    pins=B.chain(b,root,5,last(receipts))
    fixed=B.fetchpack(root,pins,"fixed")
    issued=B.fetchpack(root,pins,"issued")
    second=mockissue(bundle.train,fixed,issued)
    path2=joinpath(dir,"mock-issue")
    sha2=B.savepack(path2,"pyissue",pins["fixed"],second)
    record(B.advance(b,root,"compare",last(receipts);incoming=path2,incoming_sha=sha2))
    record(B.advance(b,root,"score",last(receipts)))
    pins=B.chain(b,root,7,last(receipts))
    results=B.fetchpack(root,pins,"results")
    println("FABRICATED ONLY. Shared development records and echo writer. No inference.")
    for (name,pin) in zip(B.STEPS,receipts)
        print(B.line(name,pin))
    end
    println("Output folder ",basename(dir))
    (;b,dir,root,bundle,fit,independent,fixed,issued,second,results,pins,receipts)
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    isempty(ARGS) || error("development fixtures only")
    Fabricated.runcheck()
end
