# Synthetic survey, including ties and range failures. Keep all outcomes.
using NonlinearIdentification, LinearAlgebra, SHA
BLAS.set_num_threads(1)
@assert BLAS.get_num_threads()==Threads.nthreads()==1
const PAIR=NARX([U(0),U(0,2)];contemporaneous=[1,2])
function cases(io)
    println(io,"precision,n,delay,level,delta,block,truth,rank,condition,common,weak,report_rank,report_condition")
    for T in (Float32,Float64), n in (1024,8192), delay in (0,512)
        x,z=repeat(T[1,-1,0,0],n÷4),repeat(T[0,0,1,-1],n÷4)
        x[1:delay].=z[1:delay].=zero(T)
        tie=T(2eps(T))
        for level in (0.,0.5,0.75,:below,1.,:above,1.25,1.5,2.,4.,8.,:weak)
            delta=level===:below ? prevfloat(tie) : level===:above ? nextfloat(tie) :
                  level===:weak ? sqrt(eps(T))/T(4) : T(level)*tie
            d=Experiment(z,permutedims([x .+ delta*z x .- delta*z]),1.)
            truth=1+Int(delta>tie)
            for blockrows in (0,16,256)
                e=only(fit(PAIR,d;blockrows).equations)
                r=design_report(PAIR,d;blockrows)
                a,b=e.coefficients
                println(io,join((T,n,delay,level,delta,blockrows,truth,e.rank,e.condition,
                    a+b,delta*(a-b),r.rank,r.condition),","))
            end
        end
    end
end

function scales(io)
    println(io,"precision,power,block,kind,rank,gain1,gain2,report_rank")
    for (T,powers) in ((Float64,(-1074,-1060,-1030,-1022,-600,0,600,1000,1022)),
                       (Float32,(-149,-140,-130,-126,-80,0,80,110,126)))
        for power in powers, blockrows in (0,16,256)
            x=ldexp(one(T),power)*repeat(T[1,-1,1,-1],256)
            d=Experiment(x,permutedims([x x]),1.)
            kind,rank,a,b,rr=:ok,-1,NaN,NaN,-1
            try
                e=only(fit(PAIR,d;blockrows).equations)
                rank=e.rank
                a,b=e.coefficients
                rr=design_report(PAIR,d;blockrows).rank
            catch err
                err isa EstimationError || rethrow()
                kind=err.reason
            end
            println(io,join((T,power,blockrows,kind,rank,a,b,rr),","))
        end
    end
end
function aliases(io)
    println(io,"precision,n,offset,slope,block,rank,error,report_rank")
    full= NARX([constant(),U(0),U(0,2)];contemporaneous=[1,2])
    for T in (Float32,Float64), n in (1024,8192,65536)
        x = T.([((1253k+17)%2048 - 1024)/1024 for k in 1:n])
        e = T.([((2039k+37)%8192 - 4096)/32768 for k in 1:n])
        y = T(0.25) .+ T(1.5)*x .+ e
        c,g=[ones(n) Float64.(x)] \ Float64.(y)
        for (a,b) in ((0.,1.),(0.,2.),(0.,3.),(1.,1.)), blockrows in (0,16,256,1024)
            t=(a*c+b*g)/(1+a^2+b^2)
            ref=[c-a*t,g-b*t,t]
            d=Experiment(y,permutedims([x T(a) .+ T(b)*x]),1.)
            eq=only(fit(full,d;blockrows).equations)
            rr=design_report(full,d;blockrows)
            println(io,join((T,n,a,b,blockrows,eq.rank,norm(eq.coefficients-ref,Inf),rr.rank),","))
        end
    end
end
dir=only(ARGS)
mkdir(dir)
open(joinpath(dir,"versions.txt"),"w") do io
    println(io,VERSION," ",Sys.KERNEL," ",Sys.MACHINE," ",Sys.CPU_NAME)
    println(io,BLAS.get_config())
    for name in ("blocked_refinement.jl","fitting.jl","design_report.jl","rank_refinement.jl","instruments.jl")
        println(io,bytes2hex(open(sha256,joinpath(dirname(pathof(NonlinearIdentification)),name))),"  ",name)
    end
end
for (name,study) in (("range",scales),("threshold",cases),("aliases",aliases))
    open(study,joinpath(dir,name*".csv"),"w")
    println(VERSION," ",name)
end
