# How much may two least-squares refits differ through rounding alone? The rule
# and the pass criteria are in benchmarks/audit/REFIT.md. Synthetic data only.
# From the package root run
#
#     julia --project=. --threads=4 benchmarks/refit_allowance.jl
module RefitAllowance
using LinearAlgebra, Printf, Random, NonlinearIdentification

rms(x) = norm(x)/sqrt(length(x))

# Largest RMS difference between the predictions X*b of two refits of A*b = y.
# The factor grows with the rows, as in the worst-case bound for Householder QR.
# Assuming independent errors gives sqrt(n), which a plant at rest violates.
function allowance(A,y,b,X)
    p = size(A,2)
    g = p*size(A,1)*eps(eltype(b))
    d = [norm(c) for c in eachcol(A)]
    R = UpperTriangular(qr(A./d').R)
    S = X./d'/R                      # X*pinv(A) apart from an orthogonal factor
    solution = opnorm(S)*(norm(y)+sum(abs.(b).*d))+sqrt(p)*opnorm(S/R')*norm(A*b-y)
    2g*(solution/sqrt(size(X,1))+rms(abs.(X)*abs.(b)))
end

const LAGS = 12
const SPEC = NARX([constant();[U(j) for j in 1:LAGS]])

# A slow input barely excites twelve lags. Lower frequencies are worse.
function design(rng,frequency;n=1300)
    a,phase,f = randn(rng,14),2pi.*rand(rng,14),frequency.*(0.1.+0.9.*rand(rng,14))
    u = [sum(a[i]*sin(2pi*f[i]*k+phase[i]) for i in 1:14) for k in 1:n]
    u .= 2.5.+u./maximum(abs,u)
    y = zeros(n)
    for k in LAGS+1:n
        y[k] = 0.2+sum(0.3*0.8^(j-1)*u[k-j] for j in 1:LAGS)+0.05randn(rng)
    end
    record(r) = Experiment(y[r],u[r],1.;id="rows $(first(r))")
    [record(r) for r in (1:300,301:600,601:900)],record(901:n)
end

normal_solution(A,y) = lu(A'A;check=false)\(A'y)
exact_solution(A,y) = (R=rationalize.(BigInt,A;tol=0); Float64.(big.((R'R)\(R'*rationalize.(BigInt,y;tol=0)))))

function check(;frequencies=(0.22,0.17,0.13,0.10,0.08,0.065),seed=4)
    rng = Xoshiro(seed)
    rows = NamedTuple[]
    for frequency in frequencies
        train,test = design(rng,frequency)
        M,V = designmatrix(SPEC,train),designmatrix(SPEC,test)
        refits = (fit(SPEC,train),fit(SPEC,train,LeastSquares();blockrows=32),
                  fit(SPEC,reverse(train)),fit(SPEC,train,LeastSquares(method=:svd)))
        all(m -> only(m.equations).rank == LAGS+1,refits) || error("a refit lost rank")
        predicted = [vec(predict(m,test).values)[LAGS+1:end] for m in refits]
        b = copy(only(refits[1].equations).coefficients)
        limit = allowance(M.X,vec(M.y),b,V.X)
        exact = setprecision(() -> Float64.(big.(V.X)*big.(exact_solution(M.X,vec(M.y)))),256)
        j = argmax(abs.(b))
        changed = predicted[1].+1e-6b[j].*V.X[:,j]
        poor = V.X*normal_solution(M.X,vec(M.y))
        push!(rows,(;condition=cond(M.X),limit,normal=rms(poor-predicted[1]),
            refits=maximum(rms(p-q) for p in predicted, q in predicted),
            exact=maximum(rms(p-exact) for p in predicted),
            changed=rms(changed-predicted[1])))
    end
    rows
end
# The normal equations are printed for comparison and have no pass criterion.
passed(r) = r.refits <= r.limit && r.exact <= r.limit/2 && r.changed > r.limit

# Long records: rounding accumulates over the rows, and differently per route.
function long_record(n,terms,seed)
    rng = Xoshiro(seed)
    u,y = 2.5.+0.02.*randn(rng,n),zeros(n)
    for k in 2:n
        y[k] = 0.5y[k-1]+0.3u[k-1]+0.05randn(rng)
    end
    spec = NARX(terms == 2 ? [constant(),U(1)] : [constant(),Y(1),U(1)])
    d = Experiment(y,u,1.;id="long")
    online = OnlineQR(spec,d)
    foreach(k -> push!(online,y[k],u[k]),1:n)
    refits = (fit(spec,[d]),fit(spec,[d],LeastSquares();blockrows=2048),fit(online))
    M = designmatrix(spec,[d])
    b = [only(m.equations).coefficients for m in refits]
    limit = allowance(M.X,vec(M.y),first(b),M.X)
    (;n,terms,seed,condition=cond(M.X),limit,refits=maximum(rms(M.X*(p-q)) for p in b, q in b))
end
long_check(;rows=(10^4,10^5,10^6),seeds=1:8) = [long_record(n,t,s) for n in rows for t in (2,3) for s in seeds]

# Intercept and slope from sums with the default 256 bits, which are exact here.
function exact_line(x,y)
    n,sx,sy,sxx,sxy = big(length(x)),big(0.),big(0.),big(0.),big(0.)
    for i in eachindex(x)
        a,b = big(x[i]),big(y[i])
        sx += a; sy += b; sxx += a*a; sxy += a*b
    end
    slope = (n*sxy-sx*sy)/(n*sxx-sx^2)
    Float64[(sy-slope*sx)/n,slope]
end

# A plant that rests at a few set points, read by a 12 bit converter. The same
# numbers are added thousands of times, so rounding errors do not average out.
function steady_record(n,points,seed)
    rng = Xoshiro(seed)
    level = [0.1rand(rng,20:60) for _ in 1:points]
    u = [level[(k-1)÷cld(n,points)+1] for k in 1:n]
    y = zeros(n)
    for k in 2:n
        y[k] = 0.9y[k-1]+0.07u[k-1]
    end
    y .= 0.0123.*round.(y./0.0123)
    spec = NARX([constant(),U(1)])
    d = Experiment(y,u,1.;id="steady")
    online = OnlineQR(spec,d)
    foreach(k -> push!(online,y[k],u[k]),1:n)
    refits = (fit(spec,[d]),fit(spec,[d],LeastSquares();blockrows=1000),fit(online))
    M = designmatrix(spec,[d])
    b = [only(m.equations).coefficients for m in refits]
    limit = allowance(M.X,vec(M.y),first(b),M.X)
    line = exact_line(M.X[:,2],vec(M.y))
    j = argmax(abs.(first(b)))
    (;n,points,seed,condition=cond(M.X),limit,refits=maximum(rms(M.X*(p-q)) for p in b, q in b),
      exact=maximum(rms(M.X*(p-line)) for p in b),changed=1e-6abs(first(b)[j])*rms(M.X[:,j]))
end
function steady_check(;cases=((10^6,3),(10^6,10),(10^6,30),(3*10^6,10)),seeds=[1:8;101:108])
    jobs = vec([(n,k,s) for s in seeds, (n,k) in cases])
    found = Vector{Any}(undef,length(jobs))
    Threads.@threads for i in eachindex(jobs)
        found[i] = steady_record(jobs[i]...)
    end
    identity.(found)
end

# Raw SI units: an intercept, a small output and a pressure or a voltage.
function units_record(kind,seed;n=300)
    rng = Xoshiro(seed)
    offset,amplitude,gain,noise = kind == "pressure to flow" ? (1e5,50.,1e-5,1e-7) : (0.,1.,1e-6,1e-8)
    u,y = offset.+amplitude.*randn(rng,n+1),zeros(n+1)
    for k in 2:n+1
        y[k] = 0.8y[k-1]+gain*(u[k-1]-offset)/amplitude+noise*randn(rng)
    end
    spec,d = NARX([constant(),Y(1),U(1)]),Experiment(y,u,1.;id="units")
    M = designmatrix(spec,d)
    A,target = Matrix(M.X),vec(M.y)
    b,size_ = only(fit(spec,d).equations).coefficients,[norm(c) for c in eachcol(A)]
    limit = allowance(A,target,b,A)
    exact = exact_solution(A,target)
    # LAPACK overwrites its arguments, and a negative cutoff means its own precision.
    svd_solution(X) = first(LAPACK.gelsd!(copy(X),copy(target),-1.0))[1:3]
    distance(x) = rms(A*(x-exact))/(limit/2)
    (;kind,seed,package=distance(b),scaled=distance(svd_solution(A./size_')./size_),raw=distance(svd_solution(A)))
end
units_check(;seeds=1:20) = [units_record(k,s) for k in ("pressure to flow","voltage to strain") for s in seeds]

function main()
    println("condition   allowance   worst pair   worst from exact   changed coefficient   normal equations   passed")
    rows = check()
    for r in rows
        @printf("%.1e   %.2e    %.2e     %.2e           %.2e              %.2e           %s\n",r.condition,r.limit,
                r.refits,r.exact,r.changed,r.normal,passed(r))
    end
    long = long_check()
    println("rows      terms   condition   allowance   worst pair of 8 seeds   passed")
    for n in unique(r.n for r in long), t in (2,3)
        q = [r for r in long if r.n == n && r.terms == t]
        w = q[argmax([r.refits/r.limit for r in q])]
        @printf("%-9d %d       %.0f         %.2e    %.2e                %d of %d\n",n,t,w.condition,w.limit,w.refits,
                count(r -> r.refits <= r.limit,q),length(q))
    end
    steady = steady_check()
    println("rows      set points  condition   worst pair / allowance   worst from exact / half   smallest change / allowance   passed")
    ok(r) = r.refits <= r.limit && r.exact <= r.limit/2 && r.changed > r.limit
    for (n,k) in unique((r.n,r.points) for r in steady)
        q = [r for r in steady if (r.n,r.points) == (n,k)]
        @printf("%-9d %-3d         %.0f          %.4f                   %.4f                    %.0f                           %d of %d\n",n,k,
                maximum(r.condition for r in q),maximum(r.refits/r.limit for r in q),maximum(2r.exact/r.limit for r in q),
                minimum(r.changed/r.limit for r in q),count(ok,q),length(q))
    end
    println("raw SI units        distance from exact / half the allowance: package   gelsd, scaled columns   gelsd, raw columns   passed")
    units = units_check()
    fine(r) = r.package <= 1 && r.scaled <= 1
    for k in unique(r.kind for r in units)
        q = [r for r in units if r.kind == k]
        @printf("%-18s  %.5f   %.5f   %.1f   %d of %d\n",k,(maximum(getproperty(r,f) for r in q) for f in (:package,:scaled,:raw))...,count(fine,q),length(q))
    end
    all(passed,rows) && all(r -> r.refits <= r.limit,long) && all(ok,steady) && all(fine,units) || error("the refit allowance failed its check")
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    RefitAllowance.main()
end
