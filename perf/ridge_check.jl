# Compare two revisions of the ridge solver on records designed to break earlier ridge
# rules, families 1 to 26, and on two families built later. Synthetic only.
#   julia --project=REVISION --threads=4 perf/ridge_check.jl --measure FILE FIRST COUNT
#   julia perf/ridge_check.jl --compare NEW_FILE OLD_FILE
# Each line holds the family, the seed and the figures of one fit. Its penalized loss and the
# exact minimum are evaluated in 512-bit arithmetic. The error is that of the prediction for
# 200 new samples with new signals and a target without noise.
using LinearAlgebra, Printf, Random
const FAM, NAME = Dict{Int,Any}(), Dict{Int,String}()
within(rng, a, b) = exp10(a+(b-a)*rand(rng))
precision_of(rng) = rand(rng,(Float32,Float32,Float64))
ridge_of(rng) = exp10(rand(rng,-12:2:0))
family(f, k, name) = (FAM[k] = f; NAME[k] = name)
# `make(n)` gives n samples and the response without noise, `noisy(t)` adds it.
function design(make, n, noisy, ridge; free=false, fresh=() -> make(200))
    X, t = make(n)
    (;X,y=eltype(X).(noisy(t)),ridge,free,fresh)
end
plus(rng, s) = t -> t .+ s .* randn(rng,length(t))

# Families 1 to 10: ten random families, 11 to 15: plain short records, 16: repeated rows.
family(1,"difference of two channels beside others") do rng
    T = precision_of(rng); q = rand(rng,2:20); n = rand(rng,3:q+1)
    unit = [within(rng,-3,3) for _ in 1:q]; pu = within(rng,-2,6); d = within(rng,-4.5,-1); mix = rand(rng,(0.0,0.3))
    make(n) = (a = randn(rng,n,q); r1 = 1 .+ 0.1 .* randn(rng,n); r2 = randn(rng,n);
               (T.([a .* unit' pu .* r1 pu .* r1 .* (1 .+ d .* r2)]), r2 .+ mix .* a[:,1]))
    design(make,n,plus(rng,0.02),ridge_of(rng))
end
family(2,"lags of a slow input") do rng
    T = precision_of(rng); m = rand(rng,1:2); L = rand(rng,8:40); p = m*L; n = rand(rng,3:p-1)
    a = rand(rng,(0.9,0.99,0.999)); off = rand(rng,(0.0,3.0,100.0)); unit = [within(rng,-4,5) for _ in 1:m]
    h = [exp(-l/5)*cos(l/3*i) for l in 1:L, i in 1:m]
    function make(n)
        X = zeros(n,p)
        for i in 1:m
            u = zeros(n+L+50); u[1] = randn(rng)
            for k in 2:length(u); u[k] = a*u[k-1]+sqrt(1-a^2)*randn(rng); end
            u .+= off
            for l in 1:L; X[:,(i-1)*L+l] = u[50+L-l+1:50+L-l+n]; end
        end
        T.(X .* repeat(unit;inner=L)'), X*vec(h)
    end
    design(make,n,t -> t .+ 0.02norm(t)/sqrt(n) .* randn(rng,n),ridge_of(rng))
end
family(3,"polynomial terms of channels on an offset") do rng
    T = precision_of(rng); k = rand(rng,2:4); D = rand(rng,2:3); spread = [within(rng,-3,0) for _ in 1:k]; unit = [within(rng,-4,5) for _ in 1:k]
    ex = [e for e in Iterators.product(ntuple(_ -> 0:D,k)...) if 1 <= sum(e) <= D]; free = rand(rng,Bool)
    p = length(ex)+free; n = rand(rng,3:p-1); g = randn(rng,k)
    make(n) = (z = randn(rng,n,k); x = T.((1 .+ spread' .* z) .* unit');
               (hcat(free ? ones(T,n,1) : zeros(T,n,0),[reduce((a,b) -> a .* b,[x[:,i] for i in 1:k for _ in 1:e[i]]) for e in ex]...), z*g .+ 0.3 .* z[:,1] .* z[:,2]))
    design(make,n,plus(rng,0.02),ridge_of(rng);free)
end
family(4,"one to three samples") do rng
    T = precision_of(rng); n = rand(rng,1:3); p = rand(rng,n+1:60); level = rand(rng,(0.0,1.0)); unit = [within(rng,-4,5) for _ in 1:p]; g = randn(rng,p) ./ sqrt(p)
    make(n) = (z = level .+ 0.3 .* randn(rng,n,p); (T.(z .* unit'), z*g))
    design(make,n,plus(rng,0.02),ridge_of(rng))
end
family(5,"held set points, equal sensors") do rng
    T = precision_of(rng); q = rand(rng,2:5); s = rand(rng,2:4,q); p = sum(s); owner = reduce(vcat,[fill(i,s[i]) for i in 1:q])
    m = rand(rng,2:p-1); hold = cld(p,m)+rand(rng,0:10); agree = eps(T)*within(rng,0,1.8)
    unit = [within(rng,-5,5) for _ in 1:q]; g = rand(rng,(1.0,-1.0,0.3),q)
    make(m,hold=1) = (a = 1 .+ 0.3 .* randn(rng,m,q); x = T.(a[:,owner] .* unit[owner]' .* (1 .+ agree .* randn(rng,m,p))); (repeat(x;inner=(hold,1)), repeat(a*g;inner=hold)))
    design(m -> make(m,hold),m,plus(rng,0.05),ridge_of(rng);fresh=() -> make(100))
end
family(6,"one-hot channels, a constant and sensors") do rng
    T = precision_of(rng); k = rand(rng,3:12); q = rand(rng,1:4); s = rand(rng,1:3); free = rand(rng,Bool); p = 1+k+q*s; n = rand(rng,3:p+3)
    unit = [within(rng,-4,5) for _ in 1:q]; g = randn(rng,q); gk = randn(rng,k); agree = 5eps(T)
    make(n) = (c = rand(rng,1:k,n); a = 1 .+ 0.3 .* randn(rng,n,q);
               x = reduce(hcat,[a[:,i] .* unit[i] .* (1 .+ agree .* randn(rng,n)) for i in 1:q for _ in 1:s]);
               (T.([ones(n) [Float64(c[i] == j) for i in 1:n, j in 1:k] x]), a*g .+ gk[c]))
    design(make,n,plus(rng,0.05),ridge_of(rng);free)
end
family(7,"many terms with a common level") do rng
    p = rand(rng,80:200); n = rand(rng,5:50); unit = [within(rng,-4,5) for _ in 1:p]; g = randn(rng,p) ./ sqrt(p); spread = rand(rng,(0.3,0.01))
    make(n) = (z = randn(rng,n,p); (Float32.((1 .+ spread .* z) .* unit'), z*g))
    design(make,n,plus(rng,0.02),ridge_of(rng))
end
family(8,"exact copies in other units") do rng
    T = precision_of(rng); q = rand(rng,2:6); s = rand(rng,2:3); p = q*s; n = rand(rng,1:p-1); e = rand(rng,-30:30,p); g = randn(rng,q)
    make(n) = (a = 1 .+ 0.3 .* randn(rng,n,q); (ldexp.(T.(a)[:,repeat(1:q;inner=s)],e'), a*g))
    design(make,n,plus(rng,0.05),ridge_of(rng))
end
family(9,"cheap columns with small variations beside expensive ones") do rng
    T = precision_of(rng); m = rand(rng,2:6); q = rand(rng,2:15); p = m+q; n = rand(rng,2:p-1); d = within(rng,-4.5,-1); pu = within(rng,0,8)
    g = randn(rng,m); h = rand(rng,(0.0,1.0)) .* randn(rng,q)
    make(n) = (z = randn(rng,n,m); b = randn(rng,n,q); l = 1 .+ 0.1 .* randn(rng,n); (T.([pu .* l .* (1 .+ d .* z) b]), z*g+b*h))
    design(make,n,plus(rng,0.02),ridge_of(rng))
end
family(10,"a total and its parts") do rng
    T = precision_of(rng); k = rand(rng,3:40); n = rand(rng,1:k); unit = within(rng,-4,5); w = [within(rng,-3,0) for _ in 1:k]
    make(n) = (a = 1 .+ 0.3 .* randn(rng,n,k); (T.([a (a*w) .* unit]), a*w ./ norm(w)))
    design(make,n,plus(rng,0.05),ridge_of(rng))
end
family(11,"flow from two pressure taps, 12 other channels, 10 samples") do rng
    make(n) = (a = randn(rng,n,12) .* [5,5,5,.3,.3,.3,1,1,1,10,10,10]'; r = randn(rng,n); s = 2e5 .* (1 .+ 0.1 .* randn(rng,n)); (Float32.([s (s .+ 200 .* r) a]),r))
    design(make,10,plus(rng,0.02),exp10(rand(rng,-10:2:0)))
end
family(12,"total power and 16 sub-meters, 8 samples") do rng
    make(n) = (a = 1000 .* (1 .+ 0.3 .* randn(rng,n,16)); t = vec(sum(a,dims=2)); (Float32.([a t]),t ./ 16000))
    design(make,8,plus(rng,0.02),exp10(rand(rng,-10:2:0)))
end
family(13,"terms to degree 3 of a temperature and a pressure, 7 samples") do rng
    make(n) = (z = randn(rng,n,2); x = Float32.([(293 .+ 5 .* z[:,1]) (2 .+ 0.2 .* z[:,2])]); a = x[:,1]; b = x[:,2];
               (hcat(a,b,a.^2,a .* b,b.^2,a.^3,a.^2 .* b,a .* b.^2,b.^3),1 .+ 0.3 .* z[:,1] .+ 0.5 .* z[:,2]))
    design(make,7,plus(rng,0.02),exp10(rand(rng,-10:2:0)))
end
family(14,"three pressures beside 9 channels of order one, 8 samples") do rng
    make(n) = (z = randn(rng,n,3); (Float32.([(1e5 .* (1 .+ 0.02 .* z)) randn(rng,n,9)]),z*[1.0,-1.0,0.5]))
    design(make,8,plus(rng,0.02),exp10(rand(rng,-10:2:0)))
end
family(15,"20 lags of a slow pressure, 12 samples") do rng
    L = 20; h = exp.(-(1:L) ./ 4) .* 1e-4
    make(n) = (u = accumulate((a,b) -> 0.95a+0.31b,randn(rng,n+L+80))[81:end]; U = [1e5+2e3*u[L+i-l] for i in 1:n, l in 1:L]; (Float32.(U),U*h))
    design(make,12,t -> t .+ 0.002norm(t)/sqrt(12) .* randn(rng,12),exp10(rand(rng,-10:2:0)))
end
family(16,"few different samples, each repeated") do rng
    Q,S = rand(rng,((3,3),(6,2))); M = rand(rng,2:8); hold = rand(rng,(1,10,25)); apart = rand(rng,(1e5,1e7,1e9)); p = Q*S
    unit = exp10.(range(log10(apart)/2,-log10(apart)/2;length=Q)); g = repeat([1.0,-1.0,0.3],4)[1:Q]
    make(m) = (a = 1 .+ 0.3 .* randn(rng,m,Q); (Float32.(repeat(a .* unit';inner=(1,S)) .* (1 .+ 8eps(Float32) .* randn(rng,m,p))),a*g))
    design(m -> (x = make(m); (repeat(x[1];inner=(hold,1)),repeat(x[2];inner=hold))),M,plus(rng,0.05),rand(rng,(1e-8,1e-4));fresh=() -> make(200))
end
# Families 21 to 26: nearly equal terms beside channels in other units.
family(21,"equal pressures beside channels, not aimed at the limit") do rng
    s, k = rand(rng,2:3), rand(rng,2:20); n = ceil(Int,1.2*5^rand(rng)*(s+k))
    agree = exp10(-7+3rand(rng)); ridge = exp10(rand(rng,-8:-1)); unit = exp10.(rand(rng,(-6,-3,-3,-2,0),k))
    a, b, g = rand(rng,(0.3,0.05)), rand(rng,(0,1,1)), randn(rng,k) ./ sqrt(k)
    make(n) = (P = 1 .+ a .* randn(rng,n); Q = b .+ 0.3 .* randn(rng,n,k); (Float32.([1e5 .* P .* (1 .+ agree .* randn(rng,n,s)) Q .* unit']),P .+ Q*g))
    design(make,n,plus(rng,0.05),ridge)
end
function sensor_groups(rng, short)
    G = rand(rng,2:6); m = rand(rng,1:4,G); m[1] = max(m[1],2); p = sum(m)
    n = short ? rand(rng,2:p-1) : rand(rng,p:p+2)
    unit = exp10.(rand(rng,(5,3,0,-3,-6),G)); unit[1] = 1e5
    level, spread = rand(rng,(1.0,1.0,0.0),G), rand(rng,(0.3,0.05),G)
    agree = exp10(-7.2+2.5rand(rng)); owner = reduce(vcat,[fill(i,m[i]) for i in 1:G]); g = randn(rng,G)
    make(n) = (S = level' .+ spread' .* randn(rng,n,G); (Float32.(S[:,owner] .* (1 .+ agree .* randn(rng,n,p)) .* unit[owner]'),S*g))
    design(make,n,plus(rng,0.05),exp10(rand(rng,-8:0)))
end
family(rng -> sensor_groups(rng,true),22,"groups of sensors, fewer samples than terms")
family(rng -> sensor_groups(rng,false),23,"groups of sensors, up to two more samples than terms")
family(24,"two equal pressures, ten small channels, 36 samples") do rng
    agree = 4e-6+3e-6rand(rng)
    make(n) = (P = 1 .+ 0.3 .* randn(rng,n); Q = 1 .+ 0.3 .* randn(rng,n,10); (Float32.([1e5 .* P .* (1 .+ agree .* randn(rng,n,2)) 1e-3 .* Q]),P .+ Q*ones(10) ./ sqrt(10)))
    design(make,36,plus(rng,0.05),rand(rng,(1e-6,1e-4,1e-2)))
end
family(25,"lags of a slow pressure beside quick channels") do rng
    L, k, n = rand(rng,((2,2,40),(3,2,40),(2,5,40),(4,5,50),(3,8,60))); step = rand(rng,(1e-6,2e-6,4e-6,8e-6,1.6e-5,3.2e-5))
    phase = 2pi*rand(rng)
    function make(n)
        t = (1:n+L) .+ rand(rng,0:1000)
        slow = 1 .+ 0.2 .* sin.(phase .+ 5step .* t .* (1 .+ 0.3 .* sin.(t ./ 17))) .+ step/3 .* randn(rng,n+L)
        quick = 1 .+ 0.3 .* randn(rng,n+L,k)
        X = reduce(hcat,[[1e5 .* slow[L+1-l:n+L-l] for l in 1:L];[1e-6 .* quick[L+1-l:n+L-l,j] for j in 1:k for l in 1:2]])
        Float32.(X), slow[L:n+L-1] .+ quick[L:n+L-1,:]*ones(k) ./ sqrt(k)
    end
    design(make,n,plus(rng,0.05),1e-6)
end
family(26,"steady sensors beside a free constant") do rng
    s, k = rand(rng,1:3), rand(rng,1:8); p = s+k; n = ceil(Int,(p+1)*1.3*4^rand(rng))
    level = rand(rng,(101325.0,293.15,2.4e4),s); u = exp10.(rand(rng,(-6,-3,0),k)); m = exp10(-7+3rand(rng)); b, c = rand(rng,(0,1)), rand(rng,(0,3))
    make(n) = (Q = b .+ 0.3 .* randn(rng,n,k); (Float32.([ones(n) level' .* (1 .+ m .* randn(rng,n,s)) Q .* u']),c .+ Q*ones(k) ./ sqrt(k)))
    design(make,n,plus(rng,0.05),exp10(rand(rng,-8:0));free=true)
end

# A design of families 5, 16 and 21 to 26 with a free constant, a high mean of the response,
# channels at rest, operating modes and a column in another unit. The error on new signals is
# not measured, the design itself stands in for them.
family(27,"nearly equal terms with a level, channels at rest and modes") do rng
    d = FAM[rand(rng,(5,16,21,22,23,24,25,26))](rng)
    X, y, free = d.X, Float64.(d.y), d.free
    T, n = eltype(X), size(X,1)
    y ./= max(norm(y)/sqrt(n),floatmin())
    if !free && rand(rng) < 0.7
        X, free = [ones(T,n) X], true
    end
    if free
        y .+= rand(rng,(0.0,3.0,30.0,300.0,3e3,3e4))
        for _ in 1:rand(rng,0:3); X = [X fill(T(within(rng,-6,6)),n)]; end
        if rand(rng) < 0.3
            modes = rand(rng,2:4); mode = rand(rng,1:modes,n)
            X = [X T.([mode[i] == j for i in 1:n, j in 1:modes])]
            y .+= randn(rng,modes)[mode]
        end
    end
    rand(rng) < 0.4 && (X = [X X[:,rand(rng,1+free:size(X,2))] ./ T(2)^rand(rng,-12:12)])
    X = X[:,[j == 1 || any(!iszero,X[:,j]) for j in axes(X,2)]]
    (;X,y=T.(y),d.ridge,free,fresh=() -> (X,y))
end

# Two absolute pressures whose difference the model needs, or two lags of a slow temperature,
# beside one channel recorded twice and small channels. No reference of shared gains, which
# would also remove that difference.
family(28,"a difference that the model needs beside a channel recorded twice") do rng
    k = rand(rng,2:40); near = exp10(-5+3rand(rng)); agree = exp10(-6.3+1.8rand(rng)); g = randn(rng,k) ./ sqrt(k)
    unit = exp10.(-6 .+ 5 .* rand(rng,k)); slow = rand(rng,Bool); level = rand(rng,(0.0,0.0,300.0))
    function make(n)
        d = randn(rng,n+1); P = 1 .+ 0.3 .* randn(rng,n); Q = 1 .+ 0.3 .* randn(rng,n,k)
        S = slow ? 1 .+ near .* accumulate((a,b) -> 0.98a+b,d) : 1 .+ 0.1 .* randn(rng,n+1)
        two = slow ? 300 .* [S[2:end] S[1:end-1]] : 2e5 .* [S[2:end] S[2:end] .* (1 .- near .* d[2:end])]
        change = slow ? (S[2:end]-S[1:end-1]) ./ near : d[2:end]
        Float32.([ones(n) two 1e5 .* P .* (1 .+ agree .* randn(rng,n,2)) Q .* unit']), 2 .* change .+ P .+ Q*g .+ level
    end
    design(make,rand(rng,(k+10,3k+5,100)),plus(rng,0.05),exp10(rand(rng,-8:0));free=true)
end

function minimum_of(A, z, w)
    s = [sqrt(sum(abs2,view(A,:,j))+w[j]^2) for j in axes(A,2)]
    s[iszero.(s)] .= 1
    B = [A;Diagonal(w)] ./ s'
    (cholesky(Symmetric(B'B)) \ (B'*[z;zeros(length(w))])) ./ s
end
# One gain for each group of columns whose unit vectors differ by less than 1e-3, split as the
# penalty wants for exact copies. Columns like a free constant belong to it.
function shared_gains(A, free)
    size_ = [Float64(norm(v)) for v in eachcol(A)]
    unit = [Float64.(v) ./ max(s,floatmin()) for (v,s) in zip(eachcol(A),size_)]
    left, groups = collect(axes(A,2)), Vector{Int}[]
    while !isempty(left)
        push!(groups,filter(j -> norm(unit[j]-unit[left[1]]) < 1e-3,left))
        setdiff!(left,last(groups))
    end
    M = zeros(BigFloat,size(A,2),length(groups))
    for (g,J) in enumerate(groups)
        free && 1 in J ? (M[1,g] = 1) : (M[J,g] = big.(size_[J]) ./ sum(abs2,big.(size_[J])))
    end
    M
end
function measure(k, seed)
    d = FAM[k](Xoshiro(1_000_000_000+20_000_000k+seed))
    X, y, (n,p) = d.X, d.y, size(d.X)
    ts = [d.free ? [constant()] : [];[U(0,j) for j in 1+d.free:p]]
    e = only(fit(NARX(ts;contemporaneous=1:p),Experiment(y,permutedims(X),1.0),LeastSquares(;ridge=d.ridge,penalize_intercept=!d.free)).equations)
    A, z, w = big.(X), big.(y), [d.free && j == 1 ? big(0.0) : sqrt(big(d.ridge)) for j in 1:p]
    root(c) = Float64(sqrt(sum(abs2,A*c-z)+sum(abs2,w .* c))/norm(z))
    c, best = big.(e.coefficients), minimum_of(A,z,w)
    # Families of nearly equal terms have one shared gain for each group as a reference.
    M = k in (5,16,21:27...) ? shared_gains(A,d.free) : nothing
    group = isnothing(M) ? NaN : root(M*minimum_of([A*M;Diagonal(w)*M],[z;zeros(p)],zeros(BigFloat,size(M,2))))
    B, t = d.fresh()
    miss(c) = Float64(norm(big.(B)*c-t)/norm(t))
    largest(c) = Float64(maximum(abs.(c) .* [norm(v) for v in eachcol(A)])/norm(z))
    join((k,seed,Int(eltype(X) == Float32),n,p,e.rank,d.ridge,root(c),root(best),miss(c),miss(best),largest(c),Int(:rank_ambiguous in e.warnings),group,Float64(norm(z .- sum(z)/n)/norm(z))),';')
end
# Field 14 is the root for one shared gain in each group, 15 the deviation of the response over
# its size. Older files have 13 fields, and those of the refused warnings 16.
load(file) = Dict((parse(Int,a[1]),parse(Int,a[2])) => a[1:13] for a in split.(readlines(file),';'))
# Ends of the 95 % Wilson interval of a share.
function wilson(k, n)
    s = 1.96^2; f = k/n; half = 1.96sqrt(f*(1-f)/n+s/4n^2)
    (f+s/2n-half)/(1+s/n), (f+s/2n+half)/(1+s/n)
end
# Fits of nearly equal terms whose root of the loss is more than 2 % above that of shared gains.
function far_from_shared(file)
    bad = [a for a in (parse.(Float64,split(line,';')) for line in eachline(file)) if length(a) == 15 && a[6] < a[5] && a[8] > 1.02a[14]]
    excess(a) = sqrt(a[8]^2-a[14]^2)/a[15]
    println(length(bad)," fits of nearly equal terms lost rank and are more than 2 % above shared gains, ",count(a -> excess(a) > 0.01,bad)," of them by more than 1 % of the deviation of the response")
    for k in sort(unique(Int(a[1]) for a in bad)); println("   ",count(a -> a[1] == k,bad)," in family $k, ",NAME[k]); end
end
function compare(newfile, oldfile)
    new, old = load(newfile), load(oldfile)
    keys(new) == keys(old) || error("the files hold different designs")
    value(a, i) = parse(Float64,a[i])
    println("Far above the minimum: the root of the loss by more than 5 % and by 1 % of the response. Worse and better: the error on new signals by more than 10 % and 0.1 % of the target.")
    total, rise, full = zeros(Int,7), -Inf, 0
    for k in sort(unique(first.(keys(new))))
        s = sort([x for x in keys(new) if x[1] == k])
        changed = filter(x -> new[x] != old[x],s)
        full += count(x -> value(old[x],6) == value(old[x],5),changed)
        far(d) = count(x -> value(d[x],8) > 1.05value(d[x],9) && value(d[x],8)-value(d[x],9) > 0.01,s)
        ratio = [max(value(new[x],10),1e-3)/max(value(old[x],10),1e-3) for x in changed]
        up = maximum(x -> value(new[x],8)-value(old[x],8),changed;init=-Inf)
        rise = max(rise,up)
        worse, better = count(>(1.1),ratio), count(<(1/1.1),ratio)
        row = [length(s),count(x -> value(old[x],6) < value(old[x],5),s),length(changed),far(old),far(new),worse,better]
        total .+= row
        @printf("%2d %-60s %5d designs, %5d lost rank, %4d changed, far above the minimum %4d -> %4d, worse %3d, better %4d, upper limit of worse minus better %+.2f %%, ratio %.3g to %.3g\n",
                k,NAME[k],row...,100*(last(wilson(worse,length(s)))-first(wilson(better,length(s)))),minimum(ratio;init=1.0),maximum(ratio;init=1.0))
    end
    @printf("   all %d designs, %d lost rank, %d changed, far above the minimum %d -> %d, worse %d, better %d\n",total...)
    println("   designs of full rank that changed: ",full)
    println("   largest change of the root of the loss in a changed design: ",round(rise;sigdigits=2)," of the response")
    worst = sort([(value(new[x],10)-value(old[x],10),x) for x in keys(new) if new[x] != old[x]];rev=true)
    for (d,x) in first(worst,3); println("   largest rise of the error on new signals: ",round(d;sigdigits=3)," of the target, ",x); end
end
if ARGS[1] == "--measure"
    @eval using NonlinearIdentification
    BLAS.set_num_threads(1); setprecision(BigFloat,512)
    first_seed, count_ = parse.(Int,ARGS[3:4])
    jobs = [(k,s) for k in sort(collect(keys(FAM))) for s in first_seed:first_seed+count_-1]
    out = Vector{String}(undef,length(jobs))
    Threads.@threads :dynamic for i in eachindex(jobs); out[i] = Base.invokelatest(measure,jobs[i]...); end
    open(io -> foreach(l -> println(io,l),out),ARGS[2],"w")
else
    compare(ARGS[2],ARGS[3])
    far_from_shared(ARGS[2])
end
