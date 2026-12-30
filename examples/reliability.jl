# Independent synthetic checks. This file is deliberately separate from Pkg.test.
module ReliabilityStudy
using LinearAlgebra, Random, NonlinearIdentification

function coverage(; draws=400,n=1000,seed=421)
    rng = MersenneTwister(seed)
    spec = NARX([constant(),U(1)])
    ar = 0.8
    covered = zeros(Int,3)
    for _ in 1:draws
        u,e = randn(rng,n),randn(rng,n)
        for t in 2:n
            u[t] = ar*u[t-1] + sqrt(1-ar^2)*u[t]
            e[t] = ar*e[t-1] + sqrt(1-ar^2)*e[t]
        end
        y = e + 1.2 .* [0.;u[1:end-1]]
        d = Experiment(y,u,0.1)
        a = designmatrix(spec,d)
        for (j,m) in enumerate((ols_uncertainty(a.X,a.y),hac_uncertainty(spec,d;lags=8),
                                hac_uncertainty(spec,d;lags=30)))
            covered[j] += abs(m.coefficients[2]-1.2) <= 1.96m.stderr[2]
        end
    end
    (;draws,n,seed,ols=covered[1]/draws,hac8=covered[2]/draws,hac30=covered[3]/draws)
end

function stability(;draws=200)
    function trial(i)
        rng = MersenneTwister(i)
        u = randn(rng,80)
        # Gain differs between units, noise is serially correlated within a run.
        v = randn(rng,80)
        for k in 2:80
            v[k] += 0.55v[k-1]
        end
        x = u[1:78]
        y = [0.;0.;(0.7+0.12randn(rng)) .* x .+ 0.045 .* x.^2] + 0.12 .* v
        Experiment(y,u,0.1;id=i,yunits=["V"])
    end
    candidates = (linear=NARX([constant(),U(1)]),quadratic=NARX([constant(),U(1),U(1)^2]))
    probe = Experiment([0.],[1.],0.1;id="fixed",yunits=["V"])
    r = selection_stability(candidates,trial.(1:10);probe,horizon=2,seed=57,draws,
                            preprocess=:standardize,margin=0.01)
    (;r.accepted,r.summary,r.spread)
end

function drift(;n=20000,seed=64)
    rng = MersenneTwister(seed)
    u = randn(rng,n)
    y = 0.05 .* randn(rng,n)
    for k in 2:n
        y[k] += (k<=n÷2 ? 0.4 : 1.1)*u[k-1] + 0.07u[k-1]^2
    end
    d = Experiment(y,u,0.01)
    s = NARX([U(1),U(1)^2])
    batch = fit(s,d)
    states = [OnlineQR(s,d;forgetting=f) for f in (1.,0.99)]
    memory = Int[]
    errors = zeros(2,2)
    counts = zeros(Int,2)
    for k in 1:n
        # Freeze the current fit before observing the upcoming sample.
        period = k in (n÷2-999:n÷2) ? 1 : k in (n÷2+1:n÷2+1000) ? 2 : 0
        if period > 0 && k%10==0
            counts[period] += 1
            for (j,state) in enumerate(states)
                b = only(fit(state).equations).coefficients
                pred = b[1]*u[k-1]+b[2]*u[k-1]^2
                errors[period,j] += (pred-y[k])^2
            end
        end
        for state in states
            push!(state,y[k],u[k])
        end
        k in (100,n) && push!(memory,Base.summarysize(first(states)))
    end
    delta = norm(only(fit(first(states)).equations).coefficients-only(batch.equations).coefficients)
    @assert delta < 1e-10 && allequal(memory)
    (;seed,n,delta,memory,rmse=sqrt.(errors ./ counts))
end

function outages(;n=20000,seed=94)
    rng = MersenneTwister(seed)
    u = randn(rng,n)
    y = [zeros(4);1.25 .* u[1:end-4]] + 0.05 .* randn(rng,n)
    kept = findall(>(0.1),rand(rng,n))
    time = kept .* 0.01
    s = NARX([U(2)])
    parts = split_gaps(y[kept],u[kept],0.01;timestamps=time,min_samples=5)
    template = first(parts.records)
    checked = OnlineQR(s,template;horizon=3,on_gap=:reset)
    naive = OnlineQR(s,template;horizon=3)
    for (i,k) in enumerate(kept)
        push!(checked,y[k],u[k];timestamp=time[i])
        push!(naive,y[k],u[k])
    end
    coefficient(m) = only(only(m.model.equations).coefficients)
    reference = coefficient(fitdirect(s,parts.records;horizon=3))
    timed = coefficient(fit(checked))
    @assert checked.gaps == length(parts.breaks)
    @assert checked.nrows == sum(length(d)-4 for d in parts.records)
    @assert isapprox(reference,timed;rtol=1e-11)
    (;n,seed,retained=length(kept),checked.gaps,checked.nrows,
      true_gain=1.25,naive=coefficient(fit(naive)),timed,reference)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    ReliabilityStudy.BLAS.set_num_threads(1)
    for n in (250,1000,5000)
        println(ReliabilityStudy.coverage(;n))
    end
    println(ReliabilityStudy.stability())
    println(ReliabilityStudy.drift())
    println(ReliabilityStudy.outages())
end
