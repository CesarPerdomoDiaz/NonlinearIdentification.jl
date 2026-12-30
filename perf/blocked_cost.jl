# Opt in from a package root. Use a fresh output directory for each run.
# julia --threads=1 --startup-file=no --project=. -O1 perf/blocked_cost.jl OUT LABEL
using NonlinearIdentification, LinearAlgebra, SHA, TOML
BLAS.set_num_threads(1)
@assert Threads.nthreads()==BLAS.get_num_threads()==1

const REPS = 5
const H = 1024
const PAIRS = [(i,j) for i in 1:5 for j in i:5]
const RHO = 1 - 2.0^-10
rel(x,y) = all(isfinite,x) ? norm(x-y)/norm(y) : Inf
med(x) = sort(x)[cld(length(x),2)]

# Fixed binary inputs. Identical Float64 generation on both Julia versions.
function inputs(n,seed::UInt32)
    u=Matrix{Float64}(undef,2,n)
    for i in eachindex(u)
        seed ⊻= seed<<13
        seed ⊻= seed>>17
        seed ⊻= seed<<5
        u[i]=Int(seed>>20)/2048-1
    end
    u
end
function quadratic(n,seed)
    u=inputs(n+2,seed)
    y=zeros(n+2)
    y[1],y[2]=.125,-.25
    for i in 3:n+2
        a,b,c,d,e=y[i-1],y[i-2],u[1,i-1],u[1,i-2],u[2,i-1]
        y[i]=1/32 + .5a - .125b + .375c - .0625d - .25e +
             .125a*e + .0625c*c - .125d*e
    end
    y,u
end
function wide(T)
    x=[Y(1),Y(2),U(1),U(2),U(1,2)]
    spec=NARX([constant();x;[x[i]*x[j] for (i,j) in PAIRS]])
    beta=[1/32,.5,-.125,.375,-.0625,-.25]
    append!(beta,[get(Dict((1,5)=>.125,(3,3)=>.0625,(4,5)=>-.125),ij,0.) for ij in PAIRS])
    y,u=quadratic(8192,0x7143fb15)
    target,v=quadratic(H,0x93d01e25)
    train=Experiment(T.(y),T.(u),1)
    evaldata=Experiment(T.(target),T.(v),1;id="heldout")
    (;name=:quadratic,train,evaldata,spec,beta,w=2,target=target[3:end],blocks=(0,8,64,512))
end
function arx(T)
    x=repeat(T[1,1,-1,-1],16384)
    z=circshift(x,-1)
    train=Experiment([x;first(x)],[z.-T(RHO).*x;zero(T)],1)
    target=RHO.^(1:H)
    evaldata=Experiment(T[1;target],zeros(T,H+1),1;id="decay")
    spec=NARX([constant(),Y(1),U(1)])
    (;name=:arx,train,evaldata,spec,beta=[0.,RHO,1.],w=1,target,blocks=(0,1,512))
end

# Independent references for the actual stored rows. In the ARX case
# x and z are orthogonal with squared norms n and u=z-rho*x.
function features!(v,y,u,i)
    x=(y[i-1],y[i-2],u[1,i-1],u[1,i-2],u[2,i-1])
    v[1]=1
    for j in 1:5
        v[1+j]=x[j]
    end
    for (j,(a,b)) in enumerate(PAIRS)
        v[6+j]=x[a]*x[b]
    end
    v
end
function reference(c,λ)
    n=length(c.train)-c.w
    if c.name===:arx
        δ=λ/n
        g=(1+δ)*(1+RHO^2+δ)-RHO^2
        return [0.,RHO/g,(1+δ)/g]
    end
    p=length(c.beta)
    X=zeros(n+p-1,p)
    for i in 1:n
        features!(view(X,i,:),vec(c.train.y),c.train.u,i+c.w)
    end
    for j in 2:p
        X[n+j-1,j]=sqrt(λ)  # intercept stays free
    end
    qr!(X) \ [Float64.(vec(c.train.y)[c.w+1:end]);zeros(p-1)]
end
function roll(c,b)
    if c.name===:arx
        return [b[2]^i + b[1]*(b[2]==1 ? i : (1-b[2]^i)/(1-b[2])) for i in 1:H]
    end
    y=Float64.(vec(c.evaldata.y))
    u=Float64.(c.evaldata.u)
    v=similar(b)
    for i in c.w+1:length(y)
        y[i]=dot(features!(v,y,u,i),b)
    end
    y[c.w+1:end]
end

function job(c,λ,k)
    n,p=length(c.train)-c.w,length(c.beta)
    T=eltype(c.train.y)
    cap=(p+1)*sizeof(T)*(iszero(k) ? n : min(n,k+p+1))
    id=(case=c.name,T=string(T),n=n,p=p,ridge=λ,blockrows=k)
    (;c,k,cap,id,opt=LeastSquares(ridge=λ))
end
# Include the ordinary fit entry point and budget check. Keep data creation,
# reference fits, numerical diagnostics and output formatting outside the timer.
@noinline function measure(j)
    @timed fit(j.c.spec,j.c.train,j.opt;blockrows=j.k,max_bytes=j.cap)
end
function accuracy(j,m,dense,ref)
    c=j.c
    d,w=c.evaldata,c.w
    e=only(m.equations)
    b=Float64.(e.coefficients)
    @assert e.rank==length(b) && eltype(e.coefficients)===eltype(d.y)
    obs=Experiment(d.y[:,1:w],d.u[:,1:w],1;id=d.id)
    plan=InputPlan(d.u,1;issued_at=-Inf,id=d.id)
    post(p)=Float64.(vec(p.values)[w+1:end])
    step=post(predict(m,d))
    fc=post(forecast(m,obs,plan;horizon=H))
    sim=post(simulate(m,d.u;history=prefix(d,w)))
    star=roll(c,ref)
    pole=c.name===:arx ? b[2] : NaN
    (;rank=e.rank,condition=e.condition,coef_truth=rel(b,c.beta),coef_opt=rel(b,ref),
      coef_dense=rel(b,dense),step_truth=rel(step,c.target),forecast_truth=rel(fc,c.target),
      sim_truth=rel(sim,c.target),sim_opt=rel(sim,star),eval_roundoff=rel(sim,roll(c,b)),
      terminal_drift=abs(sim[end]-star[end]),max_drift=maximum(abs,sim-star),
      forecast_vs_sim=rel(fc,sim),pole,pole_opt=c.name===:arx ? ref[2] : NaN,
      paths_finite=all(isfinite,step)&&all(isfinite,fc)&&all(isfinite,sim))
end

function csv(path,rows)
    open(path,"w") do io
        println(io,join(keys(first(rows)),','))
        for r in rows
            println(io,join(values(r),','))
        end
    end
end
function run_cost(dir,label)
    ispath(dir) && error("Choose a fresh output directory")
    mkpath(dir)
    source=dirname(pathof(NonlinearIdentification))
    hashes=Dict(f=>bytes2hex(sha256(read(joinpath(source,f)))) for f in readdir(source) if endswith(f,".jl"))
    open(joinpath(dir,"run.toml"),"w") do io
        TOML.print(io,Dict("label"=>label,"julia"=>string(VERSION),"blas"=>string(BLAS.get_config()),
            "blas_threads"=>BLAS.get_num_threads(),"julia_threads"=>Threads.nthreads(),
            "cpu"=>Sys.CPU_NAME,"arch"=>string(Sys.ARCH),"opt"=>Int(Base.JLOptions().opt_level),
            "repeats"=>REPS,"horizon"=>H,"source"=>hashes,"script_sha256"=>bytes2hex(sha256(read(@__FILE__)))))
    end
    jobs=Any[]
    for T in (Float32,Float64), c in (arx(T),wide(T)), λ in (0.,1.), k in c.blocks
        push!(jobs,job(c,λ,k))
    end
    models=[measure(j).value for j in jobs]  # warm every configuration
    raw=NamedTuple[]
    sizehint!(raw,REPS*length(jobs))
    GC.gc()
    for r in 1:REPS, i in 1:length(jobs)
        q=mod1((isodd(r) ? i : 1-i)+5*(r-1),length(jobs))
        j=jobs[q]
        a=measure(j)
        @assert only(a.value.equations).coefficients==only(models[q].equations).coefficients
        compiled=hasproperty(a,:compile_time) ? a.compile_time : NaN
        push!(raw,(;j.id...,rep=r,position=i,sec=a.time,bytes=a.bytes,gc_sec=a.gctime,compile_sec=compiled))
    end
    csv(joinpath(dir,"samples.csv"),raw)
    summary=NamedTuple[]
    dense=ref=Float64[]
    for (j,m) in zip(jobs,models)
        if j.k==0
            dense=Float64.(only(m.equations).coefficients)
            ref=reference(j.c,j.id.ridge)
        end
        a=filter(t->all(k->t[k]==j.id[k],keys(j.id)),raw)
        t=[r.sec for r in a]
        @assert length(t)==REPS
        push!(summary,(;j.id...,design_bytes=j.cap,sec=med(t),min_sec=minimum(t),max_sec=maximum(t),
                       bytes=med([r.bytes for r in a]),gc_calls=count(r->r.gc_sec>0,a),
                       accuracy(j,m,dense,ref)...))
    end
    csv(joinpath(dir,"summary.csv"),summary)
    println(label,"  Julia ",VERSION,"  ",length(summary)," fits x ",REPS," warmed calls  ",BLAS.get_config())
end
if abspath(PROGRAM_FILE)==@__FILE__
    length(ARGS)==2 || error("Provide OUT and LABEL")
    run_cost(ARGS...)
end
