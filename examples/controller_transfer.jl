# Cross-language check of a linear subcase of the closed-loop problem.
# The tiny deterministic generator is only for matching the independent
# reference in verify_controller_transfer.js. It is not used by any package estimator.
module ControllerTransfer
using NonlinearIdentification, LinearAlgebra

const A = 0.65
const B = 0.7
const K = 0.55
const SIGMA = 0.4
const NEW_GAIN = 2.2
const SPEC = NARX([Y(1),U(1)];warmup=2)
const Z = [U(1,2),U(2,2)]

function uniform!(seed)
    x = seed[]
    x = xor(x,x << 13)
    x = xor(x,x >> 17)
    x = xor(x,x << 5)
    seed[] = x
    (Float64(x)+0.5)/4294967296.0
end
normal!(seed) = sqrt(-2*log(uniform!(seed)))*cos(2*pi*uniform!(seed))

function population(rho)
    f = A-B*K
    c = -rho*B*K*SIGMA^2/(1-rho*f)
    vx = (B^2+(B*K*SIGMA)^2-2*f*B*K*c)/(1-f^2)
    A+(rho-A)*(c+SIGMA^2)/(vx+2*c+SIGMA^2)
end

function trial(seed,rho)
    t = -200:1500
    y,u,r = zeros(length(t)),zeros(length(t)),zeros(length(t))
    x,e = 0.,SIGMA*normal!(seed)
    for i in eachindex(t)
        y[i] = x+e
        # The terminal observation closes the last target. Its input is unused.
        if i==length(t)
            u[i] = -K*y[i]
            break
        end
        r[i] = normal!(seed)
        u[i] = r[i]-K*y[i]
        x = A*x+B*u[i]
        e = rho*e+SIGMA*sqrt(1-rho*rho)*normal!(seed)
    end
    keep = 200:length(t) # t = -1:1500, including two warm-up observations
    held = align_input(t[keep],t,r;received_at=t .+ 1,max_age=1)
    @assert all(==(:ok),held.status)
    @assert held.values == r[keep .- 1]
    record(z) = Experiment(y[keep],permutedims(hcat(u[keep],z)),1.;timestamps=t[keep],
                           unames=["command","reference"])
    d = record(r[keep])
    ls = fit(SPEC,d)
    iv = fitiv(SPEC,d;instruments=Z)
    late = fitiv(SPEC,record(Float64.(held.values));instruments=Z)
    @assert iv.nrows == late.nrows == 1500
    coefficients(m) = only(m.equations).coefficients
    (;ols=coefficients(ls),iv=coefficients(iv.model),late=coefficients(late.model),
      clean_alignment=iv.strength,late_alignment=late.strength)
end

function study(io=stdout)
    seed = Ref(UInt32(20261214))
    @assert abs(A-NEW_GAIN*B)<1
    println(io,"rho,method,mean_a,mean_b,unstable_training,unstable_changed")
    for rho in (0.,0.65,0.8)
        draws = [trial(seed,rho) for _ in 1:1000]
        middle(v) = sum(sort(v)[500:501])/2
        clean = middle([d.clean_alignment for d in draws])
        late = middle([d.late_alignment for d in draws])
        println(stderr,(;rho,clean,late))
        @assert late < 0.1 && clean > 0.5
        for method in (:ols,:iv,:late)
            fits = [getproperty(d,method) for d in draws]
            unstable(k) = count(b -> abs(b[1]-k*b[2]) >= 1,fits)
            changed = unstable(NEW_GAIN)
            # With a delayed reference the population moment matrix loses
            # rank. Avoid attributing a population mean to the estimates.
            avg = method === :late ? nothing : sum(fits)/length(fits)
            if !isnothing(avg)
                reference = method === :ols ? population(rho) : A
                @assert abs(avg[1]-reference) < 0.005 && abs(avg[2]-B) < 0.005
            end
            means = isnothing(avg) ? ["",""] : avg
            println(io,join((rho,method,means...,unstable(K),changed),','))
        end
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    ControllerTransfer.BLAS.set_num_threads(1)
    if isempty(ARGS)
        ControllerTransfer.study()
    else
        path = only(ARGS)
        ispath(path) && error("supply a new results file")
        open(ControllerTransfer.study,path,"w")
    end
end
