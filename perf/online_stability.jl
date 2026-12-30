# From the package root, choose a fresh directory. See docs/online_numerics.md.
# julia --threads=1 --startup-file=no --project=. -O1 perf/online_stability.jl DIR
module OnlineStability

using LinearAlgebra, NonlinearIdentification, SHA

function write_rows(path, rows)
    open(path,"w") do io
        println(io,join(keys(first(rows)),","))
        for row in rows
            println(io,join(values(row),","))
        end
    end
end

const PAIR = NARX([U(0),U(0,2)];contemporaneous=[1,2])
const OFFSET = NARX([constant(),U(0),U(0,2)];contemporaneous=[1,2])

function streaming(spec,d,decay)
    s = OnlineQR(spec,d;forgetting=decay)
    push!(s,d)
    only(fit(s).equations)
end

# Dyadic inputs keep all four affine relations exact in Float64. The
# reference solves only the two independent columns before a minimum-norm lift.
function aliases()
    rows = NamedTuple[]
    for n in (1024,8192,65536)
        x = [((1253k+17)%2048 - 1024)/1024 for k in 1:n]
        e = [((2039k+37)%8192 - 4096)/32768 for k in 1:n]
        y = 0.25 .+ 1.5x .+ e
        for (a,b) in ((0.,1.),(0.,2.),(0.,3.),(1.,1.))
            d = Experiment(y,permutedims(hcat(x,a .+ b .* x)),1.)
            for decay in (1.,0.999,0.97)
                w = decay .^ ((n-1:-1:0) ./ 2)
                c,g = (w .* [ones(n) x]) \ (w .* y)
                t = (a*c + b*g)/(1 + a^2 + b^2)
                reference = [c-a*t,g-b*t,t]
                function record(eq,method,blockrows)
                    error = norm(eq.coefficients-reference,Inf)
                    push!(rows,(;n,a,b,method,blockrows,decay,rank=eq.rank,expected=2,error))
                end
                if decay == 1
                    for blockrows in (0,16,256,1024)
                        record(only(fit(OFFSET,d;blockrows).equations),:batch,blockrows)
                    end
                end
                record(streaming(OFFSET,d,decay),:online,0)
            end
        end
    end
    rows
end

# In the right-singular basis (1,1) and (1,-1) the two columns are
# sqrt(2)*x and sqrt(2)*delta*z. They are orthogonal by construction.
function boundary()
    rows = NamedTuple[]
    for T in (Float32,Float64), n in (1024,8192), shape in (:spread,:separate)
        if shape === :spread
            x,z = repeat(T[1,-1,1,-1],n÷4),repeat(T[1,1,-1,-1],n÷4)
            levels = (0.,0.5,1.,1.5,2.,4.,8.)
        else
            x,z = repeat(T[1,-1,0,0],n÷4),repeat(T[0,0,1,-1],n÷4)
            levels = (0.,0.5,0.75,:below,1.,:above,1.25,1.5,2.,4.,8.)
        end
        decays = T === Float64 && shape === :separate ? (1.,0.999,0.97) : (1.,)
        for decay in decays, level in levels
            # For disjoint supports, the weak component is two samples newer.
            # The weighted norm ratio is therefore delta/decay.
            tie = T(2eps(T)*decay)
            delta = level === :below ? prevfloat(tie) :
                    level === :above ? nextfloat(tie) : T(level)*tie
            expected = 1 + Int(delta > tie)
            d = Experiment(z,permutedims(hcat(x .+ delta .* z,x .- delta .* z)),1.)
            function record(eq,method,blockrows)
                a,b = eq.coefficients
                push!(rows,(;precision=T,n,shape,method,blockrows,decay,level,delta,
                             expected,rank=eq.rank,condition=eq.condition,
                             common=a+b,weak=delta*(a-b)))
            end
            if decay == 1
                for blockrows in (0,16,256)
                    record(only(fit(PAIR,d;blockrows).equations),:batch,blockrows)
                end
            end
            # OnlineQR always uses Float64, even for a Float32 template.
            T === Float64 && record(streaming(PAIR,d,decay),:online,0)
        end
    end
    rows
end

function scales()
    rows = NamedTuple[]
    spec = NARX([U(0)];contemporaneous=[1])
    for power in (-1074,-1022,-600,-100,0,500,900,1018,1022)
        input = ldexp(1.,power)
        state = OnlineQR(spec,Experiment([0.],[0.],1.))
        status,gain = :ok,NaN
        try
            for k in 1:16
                u = isodd(k) ? input : -input
                push!(state,2u,u;timestamp=k)
            end
            gain = only(only(fit(state).equations).coefficients)
        catch err
            err isa EstimationError || rethrow()
            status = err.reason
        end
        push!(rows,(;power,status,accepted=state.nrows,gain,expected=2.))
    end
    rows
end

numeric_bytes(s) = sizeof(s.y) + sizeof(s.u) + sum(sizeof,s.factors) +
                   sum(sizeof,s.scratch) + sum(sizeof,s.rows) + sum(sizeof,s.rounding) + sum(sizeof,s.arrived) + 2sum(sizeof,s.digits) + 2sum(terms -> sum(sizeof,terms),s.hidden) +
                   sum(sizeof,s.largest) + sum(sizeof,s.next_largest) +
             sizeof(s.center) + sizeof(s.spread)

function deliver!(s,y,u,indices)
    for k in indices
        input = u isa AbstractVector ? u[k] : view(u,:,k)
        push!(s,y[k],input;timestamp=k)
    end
    nothing
end

function storage(s,y,u,warmup,kind)
    n = length(y)
    deliver!(s,y,u,1:warmup)
    fit(s)
    initial = Base.summarysize(s)
    update_bytes = @allocated deliver!(s,y,u,warmup+1:n)
    fit_bytes = @allocated fit(s)
    final = Base.summarysize(s)
    @assert initial == final && s.nrows == n-s.warmup
    (;kind,n,terms=length(only(s.spec.terms)),decay=s.forgetting,updates=n-warmup,
      numeric=numeric_bytes(s),initial,final,update_bytes,fit_bytes)
end

function memory()
    rows = NamedTuple[]
    n = 16384
    y = [sin(0.017k) for k in 1:n]
    u = [sin(0.13k)+cos(0.48k) for k in 1:n]
    scalar = NARX([constant(),U(1),U(2),U(3)^2])
    s = OnlineQR(scalar,Experiment([0.],[0.],1.);horizon=3)
    push!(rows,storage(s,y,u,512,:scalar))
    for p in (4,16,64,128), decay in (1.,0.999)
        spec = NARX([constant(); [U(0,i) for i in 1:p-1]];contemporaneous=1:p-1)
        u = [sin(0.013i*k)+cos(0.037i*k) for i in 1:p-1, k in 1:2048]
        s = OnlineQR(spec,Experiment([0.],zeros(p-1,1),1.);forgetting=decay)
        push!(rows,storage(s,y[1:2048],u,256,:vector))
    end
    rows
end

function run(dir)
    Threads.nthreads() == 1 && BLAS.get_num_threads() == 1 || error("use one thread")
    mkdir(dir)
    open(joinpath(dir,"environment.txt"),"w") do io
        println(io,VERSION," ",Sys.KERNEL," ",Sys.ARCH," ",Sys.CPU_NAME)
        println(io,"Julia threads ",Threads.nthreads(),", BLAS threads ",BLAS.get_num_threads())
        println(io,BLAS.get_config())
        src = dirname(pathof(NonlinearIdentification))
        for path in (@__FILE__,joinpath(src,"online.jl"),joinpath(src,"fitting.jl"))
            println(io,bytes2hex(open(sha256,path)),"  ",basename(path))
        end
    end
    for (name,study) in (("aliases",aliases),("boundary",boundary),
                         ("scales",scales),("memory",memory))
        rows = study()
        write_rows(joinpath(dir,name*".csv"),rows)
        println(name," rows ",length(rows))
        if study === aliases || study === boundary
            println("  rank disagreements ",count(r->r.rank != r.expected,rows))
        end
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    OnlineStability.BLAS.set_num_threads(1)
    OnlineStability.run(only(ARGS))
end
