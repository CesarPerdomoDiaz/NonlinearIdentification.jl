# Is every rank that rounding of the data could change reported as open? Synthetic designs only.
# julia --project=. perf/rank_check.jl PART PRECISION COUNT SEED
#   designs      2 to 8 terms and up to 200 rows, near the rank cutoff
#   short        the same with as many rows as terms or fewer
#   long         12 terms and 5,000 rows
#   wide         26 to 60 terms and up to 200 rows more than terms, half of them lags of a slow signal with
#                noise near its resolution, also with record weights, and `FROLS` in one design of ten
#   mixed        2 to 60 terms in one to four records of unequal length, up to 200 rows more than terms: lags
#                of inputs that rest apart from small pulses, channels that switch between two codes and
#                the kinds of `designs`, with and without record weights, also a ridge together with
#                blocks, and `FROLS` in one design of five
#   states       online states of 20 to 300 terms, on 2 to 8 of them near the cutoff: subsets and a ridge, a third with
#                forgetting, and in every second design a selection and a forced pair
#   records      1 to 12 terms whose records hide how coarse they are: standardized, some records in Float32 beside
#                others in Float64, outputs and inputs of unlike precision with lags of both, or two of these, with row
#                and record weights. PRECISION is that of the coarse signals
#   compound     terms of two sensors of one quantity and of other signals, raw or standardized with statistics of the
#                same or of livelier records: 3 to 7 terms with products, powers and functions of one or two
#                signals or on/off functions of a switch, or 20 to 45 plain ones. One design in twelve has an exact
#                copy. With PRECISION Float32 the sensors or the third signal are in Float64 in one of four.
#                `ELS` runs in every fourth design with a single precision, in half of them with the two sensor terms
#                times the innovation. Then the second sensor has no term of its own
#   pairs        two close channels, their difference and another channel, up to 50,000 rows and
#                blocks down to one row, for `fit` and `FROLS`
#   instruments  `fitiv` with nearly equal regressors or instruments, in two sets of units
#   links        `fitiv` with weak links between regressors and instruments, also short records, with
#                the gains and both ranges
#   underflow    signals within 6 to 20 bits of the smallest number of the precision, for Float32 also on the routes
#                that work in Float64: online, `fitiv`, beside an output in Float64, standardized and in products
# The parts `designs`, `short`, `long` and `wide` cover `fit` with every method, a ridge, blocks, online fits, `FROLS` and the design
# report. Not covered: `weighting=:records` outside `underflow`, `wide`, `mixed`, `records` and `compound`.
# PRECISION is Float64 or Float32. Problem i uses the seed SEED+i. The exit code is 1 if an open
# rank or a wrong one has no warning, or if `rank_range` leaves out a rank that rounding can reach, which
# is counted as `outside`. In `mixed`, `states`, `records` and `compound` a refusal gives that exit code too. So does `other`, a rank that
# differs from that of the stored numbers by more than the arithmetic explains, with or without a warning, and `early`,
# a selection that ends although a clearly independent term with a gain above its threshold is left. It is looked for in
# the selections counted as `judged`, those that end with all the terms that they may take or whose kept terms are not nearly
# dependent themselves. In the others, `beside` counts an independent term that is left. `records` judges the rank of the kept
# terms only. Run several processes for more speed, not threads.
# A design is clear if its rank is not open and every deciding value is farther than a factor 2 from the
# cutoff. A warning there is needless. In `compound` the reference for `other` is the design as the package forms it, since
# functions and products round in their own arithmetic, and a value of zero opens a rank if moves that were tried reach the cutoff.
# In `records` and `compound` rounding can move a value by far more than the
# cutoff. There a design is clear only if each value is also farther from it than twice what rounding can do, and
# `plainly` counts the needless warnings of the designs that are clear by the first rule alone, `plain` those designs.
# The reference uses 768-bit arithmetic, 320 bits for `wide` and `mixed`, and no function of the package. It goes by the first order of
# a change, so near underflow it calls some ranks open that no change of the data can reach.
using LinearAlgebra, NonlinearIdentification, Printf, Random
setprecision(BigFloat,768)

# Eigenvalues and eigenvectors of a small symmetric matrix by Jacobi rotations. A larger one starts from
# vectors in Float64, made orthogonal to all digits, which saves most rotations and changes no result.
function jacobi(G)
    p = size(G,1)
    A, V = copy(G), Matrix{BigFloat}(I,p,p)
    digits = precision(BigFloat)
    if p > 12
        digits -= 90 # still 1e-30 of the smallest square that matters
        V = BigFloat.(eigen(Symmetric(Float64.(G))).vectors)
        while (E = I-V'V; maximum(abs,E) > big(2.0)^(20-precision(BigFloat)))
            V += V*E/2
        end
        A = V'G*V
        A = (A+A')/2
    end
    for _ in 1:200
        (p == 1 || maximum(abs(A[i,j]) for i in 2:p for j in 1:i-1) < big(2.0)^(28-digits)) && return diag(A), V
        for a in 1:p-1, b in a+1:p
            abs(A[a,b]) < big(2.0)^(23-digits) && continue
            z = (A[b,b]-A[a,a])/(2A[a,b])
            t = (z >= 0 ? 1 : -1)/(abs(z)+sqrt(z^2+1))
            c = 1/sqrt(t^2+1)
            R = [c t*c; -t*c c]
            A[:,[a,b]] = A[:,[a,b]]*R
            A[[a,b],:] = R'*A[[a,b],:]
            V[:,[a,b]] = V[:,[a,b]]*R
        end
    end
    error("no convergence")
end

# A stored design, its exact Gram matrix and the distances between neighbours at each entry.
struct Design
    X::Matrix{BigFloat}
    G::Matrix{BigFloat}
    unit::Matrix{BigFloat}
end
function Design(X)
    B, p = BigFloat.(X), size(X,2)
    G = [i > j ? big(0.) : dot(view(B,:,i),view(B,:,j)) for i in 1:p, j in 1:p]
    Design(B,Matrix(Symmetric(G)),BigFloat.(eps.(X)))
end
# The same rows with weights. The entries before the weighting are the ones that are rounded.
function Design(X, weights)
    B = weights.*BigFloat.(X)
    Design(B,B'B,weights.*BigFloat.(eps.(X)))
end

# Rank of the columns `js` at `cutoff` times the largest singular value, and the ranks `lo:hi` of all
# designs that round to the stored one. To first order a change H moves a singular value with the
# vectors u and v by u'H*v, and each entry of H is at most half the distance to the next number.
# With `grades` a column that is finer by 2^grade is longer by that factor, so that rounding is as large in every column, and the
# limit is that of the columns of unit length.
spectra = Dict{Tuple{UInt,Vector{Int},Bool},Any}() # of one problem, several routes ask for the same columns
function reference(d::Design, js, cutoff; lengths=nothing, grades=nothing)
    own = isnothing(lengths)
    own && (lengths = [sqrt(d.G[j,j]) for j in js])
    live = findall(!iszero,lengths)
    isempty(live) && return (rank=0,lo=0,hi=0,open=false,far=true,beyond=true,ratios=Float64[])
    k, len = js[live], lengths[live]
    decompose() = jacobi(d.G[k,k]./(len*len'))
    values, V = own ? get!(decompose,spectra,(objectid(d.G),k,false)) : decompose()
    limit = cutoff*sqrt(maximum(values))
    if !isnothing(grades) && !allequal(grades[live])
        # The rotations stop at an absolute size, so shorten the coarse columns there instead.
        top = big(2.0)^maximum(grades[live])
        len = len./big(2.0).^grades[live]
        values, V = get!(() -> ((v,W) = jacobi(d.G[k,k]./(len*len')./top^2); (v.*top^2,W)),spectra,(objectid(d.G),k,true))
    end
    s = sqrt.(max.(values,0))
    widest = sqrt(sum(sum(abs2,view(d.unit,:,k[i]))/len[i]^2 for i in eachindex(k)))/2
    rank, up, down, beyond = count(>(limit),s), 0, 0, true
    for i in eachindex(s)
        abs(s[i]-limit) > 2widest && continue
        U = (d.X[:,k]./len')*V[:,i]
        reach = sum(abs.(U).*((d.unit[:,k]./len')*abs.(V[:,i])))/(2norm(U))
        beyond &= abs(s[i]-limit) > 2reach
        abs(s[i]-limit) <= reach && (s[i] > limit ? (down += 1) : (up += 1))
    end
    far = all(x -> !(0.5 <= x <= 2),Float64.(s./limit))
    (;rank,lo=rank-down,hi=rank+up,open=up+down > 0,far=far && length(live) == length(js),beyond,ratios=sort!(Float64.(s./limit);rev=true))
end
# Is the computed rank another one than that of the stored numbers? The arithmetic rounds in Float64. In 2,070 development
# designs with `Float64` records that changed a rank only where a value was within 0.005/sqrt(p) of the cutoff. For
# `Float32` records without record weights it is nothing worth mentioning.
const run_type = Ref{DataType}(Float64)
function another(rank, e, route)
    rank == e.rank && return false
    lo, hi = minmax(rank,e.rank)
    hi <= length(e.ratios) || return true
    slack = run_type[] === Float32 && !occursin("records",route) ? 0.01 : 0.1/sqrt(length(e.ratios))
    maximum(v -> abs(v-1),e.ratios[lo+1:hi]) > slack
end

counts = Dict{String,Dict{Symbol,Int}}()
examples = String[]
spans = Dict{Int,Int}() # number of ranks in `rank_range`
const apart = [0.0,0.0] # largest relative distance between a value of the reference and of the report, and how many were compared
const skipped = Ref(0) # problems with a column of zeros, which are not counted
skip_() = (skipped[] += 1; nothing)
function hit(route, key, seed=nothing, note="")
    c = get!(counts,route,Dict{Symbol,Int}())
    c[key] = get(c,key,0)+1
    isnothing(seed) || length(examples) >= 10 || push!(examples,"seed $seed, $route, $key: $note")
end
ambiguous(q) = :rank_ambiguous in q.warnings
# `spec` with a fit that may refuse. A refusal is a result, any other exception is not.
attempt(f) = try f() catch err; err isa EstimationError ? err : rethrow() end
single(m) = only(m.equations)

function compare(route, q, e, seed)
    q isa EstimationError && return hit(route,:refused)
    hit(route,:fits)
    hasproperty(q,:rank_range) && (spans[length(q.rank_range)] = get(spans,length(q.rank_range),0)+1)
    e.open && hit(route,:open)
    e.open && !ambiguous(q) && hit(route,:silent,seed,"rank $(q.rank), exact $(e.lo):$(e.hi)")
    e.open || q.rank == e.rank || ambiguous(q) || hit(route,:wrong,seed,"rank $(q.rank), exact $(e.rank)")
    hasproperty(q,:rank_range) && !issubset(e.lo:e.hi,q.rank_range) && hit(route,:outside,seed,"range $(q.rank_range), exact $(e.lo):$(e.hi)")
    formed = hasproperty(e,:formed) ? e.formed : e
    another(q.rank,formed,route) && hit(route,:other,seed,"rank $(q.rank), exact $(formed.rank), ratios $(formed.ratios)")
    e.far && !e.open && hit(route,:clear)
    e.far && !e.open && ambiguous(q) && hit(route,:needless)
    if hasproperty(e,:plain) && e.plain && !e.open
        hit(route,:plain)
        ambiguous(q) && hit(route,:plainly)
    end
end

# Follow the path of a selection. A rank is open if rounding could make the kept terms dependent, or
# a term that was left out at the end independent. Two cases are counted apart, because the rank did
# not decide there. `passed`: an open term with a larger gain was passed over on the way, since the
# computed gains said otherwise. `stopped`: a step with a clear rank did not reduce the residual. That
# ends the search with `:numerical_failure`, before the open terms are tried. The stop reason counts
# too: `:threshold` needs a term that could be added among those left. `:exhausted` allows none that is
# clearly independent or has an open rank, and `:numerical_failure` needs one or a warning. In columns of unit length that
# means a distance from the kept ones above sqrt(eps) and above eps*(1+c), where c is the size of the
# coefficients closest to the term. Within a factor of 2 of that distance either reason is right.
function follow(route, q, d, h, T, seed, search, energy; relative=true, forced=Int[])
    q isa EstimationError && return hit(route,:refused)
    hit(route,:fits)
    p, kept, warned = size(d.X,2), Int[], ambiguous(q)
    decide(js) = reference(d,js,length(js)*big(eps(T)))
    gain(j) = begin
        isempty(kept) && return h[j]^2/d.G[j,j]
        F = cholesky(Symmetric(d.G[kept,kept]))
        w = F\d.G[kept,j]
        rest = d.G[j,j]-dot(d.G[kept,j],w)
        rest <= 0 ? big(-1.0) : (h[j]-dot(h[kept],w))^2/rest
    end
    outside = false
    open, wrong, passed, far = false, false, false, relative && decide(collect(1:p)).far
    for j in q.selected
        e = decide([kept;j])
        far &= e.far
        open |= e.open && e.lo <= length(kept)
        wrong |= e.hi <= length(kept)
        own = gain(j)
        for i in (length(kept) < length(forced) ? Int[] : setdiff(1:p,kept,j))
            gain(i) > 1.0000001own || continue
            f = decide([kept;i])
            passed |= f.lo <= length(kept) < f.hi
        end
        push!(kept,j)
        e.open || q.rank_range == 0:0 || j != last(q.selected) || issubset(e.lo:e.hi,q.rank_range) || (outside = true)
        e.open && j == last(q.selected) && !issubset(e.lo:e.hi,q.rank_range) && (outside = true)
    end
    outside && hit(route,:outside,seed,"kept $(q.selected), range $(q.rank_range)")
    # The best gain among the terms that are clearly independent of the kept ones. Kept terms that are nearly dependent
    # themselves can bar such a term. Near the smallest number a block loses digits of the gains, so not there.
    best = big(0.0)
    floor_ = max(1.01big(search.min_err),1e-6)*energy
    sound = isempty(kept) || last(decide(kept).ratios)*length(kept)*eps(T) > 4sqrt(eps(T))
    if relative && sound
        for i in setdiff(1:p,kept)
            e = decide([kept;i])
            e.lo > length(kept) && last(e.ratios)*(length(kept)+1)*eps(T) > 4sqrt(eps(T)) && (best = max(best,gain(i)))
        end
    elseif relative && q.stop !== :budget
        # The rank check would take the term, and a close pair among the kept ones is not of its making.
        F = cholesky(Symmetric(d.G[kept,kept]))
        far_from(i) = (w = F\d.G[kept,i]; 1-dot(d.G[kept,i],w)/d.G[i,i] > 1e-4)
        any(i -> far_from(i) && decide([kept;i]).lo > length(kept) && gain(i) > floor_,setdiff(1:p,kept)) && hit(route,:beside)
    end
    relative && (sound || q.stop === :budget) && hit(route,:judged)
    early = q.stop === :budget ? length(kept) < min(search.max_terms,p) : best > floor_ && !(q.stop in (:zero_energy,:exact))
    early && hit(route,:early,seed,"kept $(q.selected), $(q.stop), a gain of $(Float64(best/energy)) is left")
    if q.stop in (:exhausted,:numerical_failure,:threshold)
        left = [decide([kept;i]) for i in setdiff(1:p,kept)]
        far &= all(e -> e.far,left)
        doubt = any(e -> e.lo <= length(kept) < e.hi,left)
        clear = any(e -> e.lo > length(kept),left)
        # Kept terms that are nearly dependent themselves can keep an independent one out.
        far_, near_ = false, true
        if !isempty(kept)
            F = cholesky(Symmetric(d.G[kept,kept]))
            # The distance of a term over the smallest one that is clearly independent.
            ratios = map(setdiff(1:p,kept)) do i
                w = F\d.G[kept,i]
                own = norm(w.*sqrt.(diag(d.G)[kept]))/sqrt(d.G[i,i])
                sqrt(max(1-dot(d.G[kept,i],w)/d.G[i,i],0))/max(sqrt(big(eps(T))),eps(T)*(1+own))
            end
            far_, near_ = any(>(2),ratios), all(<(0.5),ratios)
        end
        # A term that the rank check accepts is never turned away for its rank.
        if q.stop === :numerical_failure && clear
            doubt && !warned && hit(route,:stopped)
        elseif q.stop === :threshold
            open |= !clear && doubt
            wrong |= !clear && !doubt
        elseif q.stop === :exhausted && (far_ || doubt) || q.stop === :numerical_failure && near_ && !doubt && !clear
            wrong = true
        else
            open |= doubt
            wrong |= clear
        end
    end
    open && hit(route,:open)
    open && !warned && hit(route,:silent,seed,"kept $(q.selected), $(q.stop)")
    wrong && (!warned || q.stop === :exhausted) && hit(route,:wrong,seed,"kept $(q.selected), $(q.stop)")
    passed && !warned && hit(route,:passed)
    far && !open && hit(route,:clear)
    far && !open && warned && hit(route,:needless)
end

orthonormal(rng, n, p) = Matrix(qr(randn(rng,n,p)).Q)
function near_cutoff(rng, T, long, wide=false)
    p = wide ? rand(rng,26:60) : long ? 12 : rand(rng,2:8)
    n = wide ? p+rand(rng,1:200) : long ? 5000 : rand(rng,p+1:rand(rng,(20,200)))
    cutoff = p*Float64(eps(T))
    # Rounding averages out over many rows, so long designs are open only very near the cutoff.
    factor() = exp2(rand(rng,long || wide ? (0.1,0.3,4.0) : (0.6,1.5,4.0))*(2rand(rng)-1))
    family = rand(rng,1:6)
    if wide && rand(rng,Bool)
        # The noise puts one or more of the singular values near the cutoff.
        t = 1:n+p
        signal = sum(randn(rng).*sin.(2pi*rand(rng).+2pi.*t./rand(rng,40:200)) for _ in 1:6)
        u = 293.15.+signal.+293cutoff*exp10(1.5rand(rng)-0.3).*randn(rng,n+p)
        return T.([u[k+i] for k in 1:n, i in 1:p])
    end
    X = randn(rng,n,p)
    noise() = normalize(randn(rng,n))
    if family <= 2             # one or two weak directions spread over all columns
        weak = min(family,p-1)
        s = [1.0;exp10.(-2 .*rand(rng,p-1-weak));[cutoff*factor() for _ in 1:weak]]
        X = orthonormal(rng,n,p)*Diagonal(s)*orthonormal(rng,p,p)'
    elseif family == 3         # two nearly equal columns among others
        a, b = randperm(rng,p)[1:2]
        X[:,b] = normalize(X[:,a]) .+ 2rand(rng,2:p)*eps(T)*factor().*noise()
    elseif family == 4         # nearly a sum of the other columns
        X .+= 3rand(rng)
        b = rand(rng,1:p)
        X[:,b] = normalize(X[:,setdiff(1:p,b)]*randn(rng,p-1)) .+ 3cutoff*factor().*noise()
    elseif family == 5         # lags of a slow signal on a level
        size_, speed = exp10(-3.5rand(rng)*(T === Float32 ? 1 : 2.2)), 6exp10(-3rand(rng))
        X = [1+size_*sin(speed*(t+i)/n) for t in 1:n, i in 1:p]
    end                        # otherwise independent columns
    X ./= norm.(eachcol(X))'
    T.(X.*exp10.(rand(rng,(0,3,8)).*(2 .*rand(rng,p).-1))')
end

# As many rows as terms or fewer. The weakest direction of the rows lies near the cutoff.
function near_cutoff_short(rng, T)
    p = rand(rng,2:8)
    n = rand(rng,Bool) ? p : rand(rng,2:p)
    s = [1.0;exp10.(-2 .*rand(rng,n-2));p*Float64(eps(T))*exp2(rand(rng,(0.6,1.5,4.0))*(2rand(rng)-1))]
    X = orthonormal(rng,n,n)*Diagonal(s)*orthonormal(rng,p,n)'
    X ./= norm.(eachcol(X))'
    T.(X.*exp10.(rand(rng,(0,3,8)).*(2 .*rand(rng,p).-1))')
end

function check_design(T, seed, part)
    rng = Xoshiro(seed)
    wide = part == "wide"
    X = part == "short" ? near_cutoff_short(rng,T) : near_cutoff(rng,T,part == "long",wide)
    n, p = size(X)
    any(iszero,norm.(eachcol(Float64.(X)))) && return skip_()
    y = T.(randn(rng,n))
    d = Design(X)
    # Online factors use Float64 for records of either precision.
    e = reference(d,1:p,p*big(eps(T)))
    data = Experiment(y,permutedims(X),1.)
    spec = NARX([U(0,j) for j in 1:p];contemporaneous=1:p)
    blocks = rand(rng,1:n÷2)
    online = OnlineQR(spec,data)
    push!(online,data)
    ridge = LeastSquares(ridge=exp10(-8rand(rng)))
    for (route,f) in ("fit" => () -> single(fit(spec,data)),
                      "fit, QR" => () -> single(fit(spec,data,LeastSquares(method=:qr))),
                      "fit, SVD" => () -> single(fit(spec,data,LeastSquares(method=:svd))),
                      "fit, ridge" => () -> single(fit(spec,data,ridge)),
                      "fit, blocks" => () -> single(fit(spec,data;blockrows=blocks)),
                      "design report" => () -> design_report(spec,data),
                      "design report, blocks" => () -> design_report(spec,data;blockrows=blocks))
        compare(route,attempt(f),e,seed)
    end
    for (route,method) in ("online" => :auto,"online, QR" => :qr,"online, SVD" => :svd)
        compare(route,attempt(() -> single(fit(online,LeastSquares(;method)))),e,seed)
    end
    wide && compare("fit, records",attempt(() -> single(fit(spec,data;weighting=:records))),e,seed)
    # Following a selection takes one reference for each step and more.
    wide && !iszero(seed%10) && return
    h = d.X'BigFloat.(y)
    search = FROLS(max_terms=p,min_err=iszero(seed%3) ? 0.01 : 0.0)
    follow("FROLS",attempt(() -> single(fit(spec,data,search))),d,h,T,seed,search,sum(abs2,BigFloat.(y)))
    follow("FROLS, blocks",attempt(() -> single(fit(spec,data,search;blockrows=blocks))),d,h,T,seed,search,sum(abs2,BigFloat.(y)))
    follow("FROLS, online",attempt(() -> single(fit(online,search))),d,h,T,seed,search,sum(abs2,BigFloat.(y)))
end

# Move the singular value next to the cutoff, in columns of unit length, to where rounding decides. The
# bound of the package is 1/(2sqrt(p)*s[1]) of the cutoff, and twice that with record weights.
function aim!(X, rng, cutoff)
    X ./= norm.(eachcol(X))'
    F = svd(X)
    i = argmin(abs.(log.(max.(F.S,1e-300)./(cutoff*F.S[1]))))
    F.S[i] < 100cutoff*F.S[1] || return X
    target = cutoff*F.S[1]*(1+1.2(2rand(rng)-1)/(2sqrt(size(X,2))*F.S[1]))
    X .+= (target-F.S[i]).*F.U[:,i].*F.Vt[i,:]'
end
# A design near the cutoff with one row for each of the `weights`, which are those of `weighting=:records`.
const MIXED = (:pulses,:pulses,:rest,:slow,:codes,:codes,:weak,:pair,:sum,:clear)
function near_cutoff_mixed(rng, T, kind, p, weights)
    n = length(weights)
    cutoff = p*Float64(eps(T))
    # The more terms, the closer to the cutoff a rank has to be to be open.
    factor() = exp2(rand(rng,p > 8 ? (0.03,0.1,0.3,4.0) : (0.3,0.6,1.5,4.0))*(2rand(rng)-1))
    noise() = normalize(randn(rng,n))
    level() = rand(rng,(1.0,20.5,293.15,1013.25,101325.0))
    X = randn(rng,n,p)
    if kind === :pulses        # lags of one to three inputs that rest, apart from pulses of a few codes
        nu = rand(rng,1:3)
        m = cld(p,nu)
        U = zeros(n+m,nu)
        for c in 1:nu, _ in 1:rand(rng,1:6)
            i = rand(rng,1:n+m)
            U[i:min(n+m,i+rand(rng,0:30)),c] .+= rand(rng,(1,1,-1))
        end
        levels = [level() for _ in 1:nu]
        build(size_) = [levels[mod1(j,nu)]*(1+size_*U[m+i-fld1(j,nu),mod1(j,nu)]) for i in 1:n, j in 1:p]
        X = build(cutoff)
        # The small singular values follow the size of the pulses. Put one of them near the cutoff.
        v = svdvals(X./norm.(eachcol(X))')
        i = rand(rng,2:length(v))
        ratio = v[i]/(cutoff*v[1])
        1e-3 < ratio < 1e3 && (X = build(cutoff*factor()/ratio))
        return T.(X)
    elseif kind in (:rest,:slow) # lags of an input with noise near its resolution, after or before a rest
        k = rand(rng,Bool) ? p : rand(rng,cld(p,2):p)
        a, m = level(), n+k
        u = kind === :rest ? zeros(m) : a/300 .*sum(randn(rng).*sin.(2pi*rand(rng).+2pi.*(1:m)./rand(rng,40:200)) for _ in 1:6)
        u .+= a.+a*cutoff*exp10(1.5rand(rng)-0.3).*randn(rng,m)
        rest = kind === :rest ? round(Int,m*0.8rand(rng)) : 0
        rand(rng,Bool) ? (u[1:rest] .= a) : (u[m-rest+1:m] .= a)
        X[:,1:k] = [u[k+i-j] for i in 1:n, j in 1:k]
        return T.(X)
    elseif kind === :codes     # two groups of channels that switch in opposite directions between two codes
        a = T(exp2(rand(rng,0:10))*(1+3rand(rng)/p))
        codes = (p+rand(rng,-1:2))*eps(a)
        s = rand(rng,(-1,1),n)
        return [a+T(s[i]*(isodd(j) ? 1 : -1))*codes for i in 1:n, j in 1:p]
    elseif kind === :weak && n >= p # one weak direction spread over all columns
        X = orthonormal(rng,n,p)*Diagonal([1.0;exp10.(-2 .*rand(rng,p-2));cutoff*factor()])*orthonormal(rng,p,p)'
    elseif kind === :pair      # two nearly equal columns among others
        a, b = randperm(rng,p)[1:2]
        X[:,b] = normalize(X[:,a]) .+ 2rand(rng,2:p)*eps(T)*factor().*noise()
    elseif kind === :sum       # nearly a sum of the other columns
        X .+= 3rand(rng)
        b = rand(rng,1:p)
        X[:,b] = normalize(X[:,setdiff(1:p,b)]*randn(rng,p-1)) .+ 3cutoff*factor().*noise()
    end                        # otherwise independent columns
    kind in (:weak,:pair,:sum) && n >= p && rand(rng,1:4) > 1 && aim!(X,rng,cutoff)
    X ./= weights
    X ./= norm.(eachcol(X))'
    T.(X.*exp10.(rand(rng,(0,3,8)).*(2 .*rand(rng,p).-1))')
end

const kinds = Dict{Symbol,Vector{Int}}() # designs, open ones with and without record weights
function check_mixed(T, seed)
    rng = Xoshiro(seed)
    kind = rand(rng,MIXED)
    p = kind === :pulses ? rand(rng,20:60) : rand(rng,rand(rng,(2:8,9:25,26:60)))
    n = max(4,p+rand(rng,-1:200))
    # Records of unequal length, some with a row or two.
    ends = sort(randperm(rng,n-1)[1:rand(rng,0:min(3,n-1))])
    rows = [a+1:b for (a,b) in zip([0;ends],[ends;n])]
    weights = reduce(vcat,[fill(1/sqrt(big(length(r))),length(r)) for r in rows])
    X = near_cutoff_mixed(rng,T,kind,p,rand(rng,Bool) ? Float64.(weights) : ones(n))
    any(iszero,norm.(eachcol(Float64.(X)))) && return skip_()
    y = T.(randn(rng,n))
    records = [Experiment(y[r],permutedims(X[r,:]),1.;id="r$i") for (i,r) in enumerate(rows)]
    d, dw = Design(X), Design(X,weights)
    spec = NARX([U(0,j) for j in 1:p];contemporaneous=1:p)
    blocks = rand(rng,1:n÷2)
    ridge = exp10(-8rand(rng))
    whole = reference(d,1:p,p*big(eps(T)))
    online = OnlineQR(spec,first(records))
    for (i,r) in enumerate(records)
        i > 1 && reset_history!(online)
        push!(online,r)
    end
    compare("online",attempt(() -> single(fit(online))),whole,seed)
    compare("online, ridge",attempt(() -> single(fit(online,LeastSquares(;ridge)))),whole,seed)
    search = FROLS(max_terms=min(p,12),min_err=iszero(seed%3) ? 0.01 : 0.0)
    selections = iszero(seed%5)
    selections && follow("FROLS, online",attempt(() -> single(fit(online,search))),d,d.X'BigFloat.(y),T,seed,search,sum(abs2,BigFloat.(y)))
    tally = get!(kinds,kind,[0,0,0])
    tally[1] += 1
    for (weighting,design,z) in ((:rows,d,BigFloat.(y)),(:records,dw,weights.*BigFloat.(y)))
        e = reference(design,1:p,p*big(eps(T)))
        tally[weighting === :rows ? 2 : 3] += e.open
        for blockrows in (0,blocks)
            route(name) = "$name, $weighting"*(blockrows > 0 ? ", blocks" : "")
            for (name,solver) in ("fit" => LeastSquares(),"SVD" => LeastSquares(method=:svd),"ridge" => LeastSquares(;ridge))
                compare(route(name),attempt(() -> single(fit(spec,records,solver;weighting,blockrows))),e,seed)
            end
            compare(route("report"),attempt(() -> design_report(spec,records;weighting,blockrows)),e,seed)
            selections && follow(route("FROLS"),attempt(() -> single(fit(spec,records,search;weighting,blockrows))),design,design.X'z,T,seed,search,sum(abs2,z))
        end
    end
end

# Two close channels `a` and `b`, in half of the problems just above the limit, and a third one that is
# their difference, with or without a little of its own. Half of the problems have a fourth one that
# resembles `a` and has a share of its own, which is in the response or not. The kept terms are then
# nearly dependent, and many small blocks round them again and again.
function check_pairs(T, seed)
    rng = Xoshiro(seed)
    n = rand(rng,(60,600,5000,50000))
    spread = rand(rng,Bool) ? exp10(-(T === Float64 ? 15 : 6)*rand(rng)) : eps(T)*exp2(1.5+4rand(rng))
    level = rand(rng,(0,0,1,30))
    a = T.(level.+randn(rng,n))
    b = T.(a.+max(1,level)*spread.*randn(rng,n))
    c = b.-a
    iszero(c) && return skip_()
    # A third singular value near the cutoff.
    rand(rng,Bool) && (c = T.(c.+norm(c)*min(1.0,6eps(T)*norm(a)/norm(c)*exp2(rand(rng,(0.6,1.5,4.0))*(2rand(rng)-1))).*normalize(randn(rng,n))))
    w = randn(rng,n)
    X = rand(rng,Bool) ? [a b c] : [a b c T.(rand(rng,(0,1)).*a.+exp10(-3rand(rng)).*w)]
    p = size(X,2)
    order = randperm(rng,p)
    X = T.(X.*exp2.(rand(rng,(0,10)).*rand(rng,-1:1,p))')[:,order]
    forced = rand(rng,1:3) == 1 ? Int[] : [findfirst(==(1),order),findfirst(==(2),order)]
    y = T.(a.+rand(rng,(0,1)).*w.+0.1randn(rng,n))
    d = Design(X)
    e = reference(d,1:p,p*big(eps(T)))
    data = Experiment(y,permutedims(X),1.)
    spec = NARX([U(0,j) for j in 1:p];contemporaneous=1:p)
    blocks = rand(rng,(1,1,4,16,64,n÷2))
    compare("fit",attempt(() -> single(fit(spec,data))),e,seed)
    compare("fit, blocks",attempt(() -> single(fit(spec,data;blockrows=blocks))),e,seed)
    h = d.X'BigFloat.(y)
    search = FROLS(;max_terms=p,min_err=rand(rng,(0.0,1e-4,0.01)),forced)
    online() = (o = OnlineQR(spec,data); push!(o,data); single(fit(o,search)))
    follow("FROLS",attempt(() -> single(fit(spec,data,search))),d,h,T,seed,search,sum(abs2,BigFloat.(y));forced)
    follow("FROLS, blocks",attempt(() -> single(fit(spec,data,search;blockrows=blocks))),d,h,T,seed,search,sum(abs2,BigFloat.(y));forced)
    follow("FROLS, online",attempt(online),d,h,T,seed,search,sum(abs2,BigFloat.(y));forced)
end

# `fitiv` scales by the peaks of the columns. Half of the problems have nearly equal regressors, the
# others nearly equal instruments. Each is fitted a second time in other units.
function check_instruments(T, seed)
    rng = Xoshiro(seed)
    n = rand(rng,(12,60,200))
    a, g, z = randn(rng,n), randn(rng,n), randn(rng,n)
    z = normalize(z-dot(z,a)/dot(a,a)*a)*norm(a)
    pair = [a a+4eps(T)*exp2(rand(rng,Bool) ? rand(rng)-0.7 : 6rand(rng)-3)*z]
    regressors = isodd(seed)
    x, w = regressors ? (pair,pair) : ([a z],[pair g])
    q = size(w,2)
    y = T.([0;(a+0.1randn(rng,n))[1:n-1]])
    spec, instruments = NARX([U(1,1),U(1,2)]), [U(1,2+j) for j in 1:q]
    for blocks in (0,7)
        route = (regressors ? "regressors" : "instruments")*(iszero(blocks) ? "" : ", blocks")
        found = map((ones(2+q),exp10.(6 .*rand(rng,2+q).-3))) do units
            S = T.([x w].*units')
            d = Design(S[1:n-1,regressors ? (1:2) : (3:2+q)])
            e = reference(d,1:size(d.X,2),q*big(eps(T));lengths=[maximum(abs,c) for c in eachcol(d.X)])
            r = attempt(() -> fitiv(spec,Experiment(y,permutedims(S),1.);instruments,blockrows=blocks))
            refused = r isa EstimationError
            warned = refused ? occursin("rounding",r.message) : ambiguous(r)
            rank = refused ? 1 : regressors ? 2 : r.instrument_rank
            hit(route,refused ? :refused : :fits)
            e.open && hit(route,:open)
            e.open && !warned && hit(route,:silent,seed,"exact $(e.lo):$(e.hi)")
            e.open || rank == e.rank || warned || hit(route,:wrong,seed,"rank $rank, exact $(e.rank)")
            e.far && !e.open && hit(route,:clear)
            e.far && !e.open && warned && hit(route,:needless)
            (;rank,warned)
        end
        found[1].rank == found[2].rank || any(f -> f.warned,found) || hit(route,:wrong,seed,"rank depends on the units")
    end
end

# One dictionary of `fitiv` in columns scaled by their peaks, with the ranks that rounding allows.
function dictionary(S, cutoff)
    peaks = [maximum(abs,c) for c in eachcol(S)]
    B, h = BigFloat.(S)./peaks', BigFloat.(eps.(S))./2peaks'
    values, V = jacobi(Matrix(Symmetric(B'B)))
    order = sortperm(values;rev=true)
    s, V = sqrt.(max.(values[order],0)), V[:,order]
    s[s .< big(2.0)^-300*s[1]] .= 0
    U = (B*V)./[iszero(v) ? one(v) : v for v in s]'
    U[:,iszero.(s)] .= 0
    limit = cutoff*s[1]
    reach = [iszero(s[i]) ? norm(h) : sum(abs.(U[:,i]).*(h*abs.(V[:,i]))) for i in eachindex(s)]
    rank = count(>(limit),s)
    lo = rank-count(i -> s[i] > limit >= s[i]-reach[i],eachindex(s))
    hi = rank+count(i -> s[i] <= limit < s[i]+reach[i],eachindex(s))
    (;peaks,B,h,U,s,V,rank,lo,hi,ratios=s./limit)
end

# The largest first-order change of u'*P*w. P projects on the leading left vectors of the instruments
# and contains u. Each entry of the instruments moves by at most half the distance to the next number.
function turned(z, u, w)
    r = z.rank
    l = z.U[:,1:r]'u
    rest = w-z.U*(z.U'w)
    M = rest*(z.V[:,1:r]*(l./z.s[1:r]))'
    for j in 1:r, k in r+1:length(z.s)
        f = l[j]*dot(z.U[:,k],w)/(z.s[j]^2-z.s[k]^2)
        M .+= f.*(z.s[j].*z.U[:,k]*z.V[:,j]' .+ z.s[k].*z.U[:,j]*z.V[:,k]')
    end
    sum(abs.(M).*z.h)
end

# The four decisions of `fitiv`: both ranks, the smallest cosine and the rank of the projection.
function two_stages(X, Z, y, cutoff)
    p = size(X,2)
    x, z = dictionary(X,cutoff), dictionary(Z,cutoff)
    ratios = [x.ratios;z.ratios]
    far() = all(v -> !(0.5 <= v <= 2),Float64.(ratios))
    if x.rank < p || z.rank < p
        return (;fit=false,open=x.hi == p && z.hi >= p,far=far(),ranks=0:0,z,gains=nothing,condition=big(Inf),sensitivity=big(Inf))
    end
    P = z.U[:,1:z.rank]
    split(A) = begin
        values, V = jacobi(Matrix(Symmetric(A'A)))
        order = sortperm(values;rev=true)
        s = sqrt.(max.(values[order],0))
        U = (A*V[:,order])./[iszero(v) ? one(v) : v for v in s]'
        U, s, V[:,order]
    end
    U, cosines, V = split(P'x.U)
    c, w, u = cosines[p], x.U*V[:,p], P*U[:,p]
    near = turned(z,u,w)+sum(abs.(u-c*w).*(x.h*abs.(x.V*(V[:,p]./x.s))))
    U, s, V = split(P'x.B)
    limit = cutoff*s[1]
    moves = [turned(z,P*U[:,i],x.B*V[:,i])+sum(abs.(P*U[:,i]).*(x.h*abs.(V[:,i]))) for i in 1:p]
    lo, hi = count(i -> s[i]-moves[i] > limit,1:p), count(i -> s[i]+moves[i] > limit,1:p)
    append!(ratios,[c/cutoff;s./limit])
    fits = c > cutoff && s[p] > limit
    open = fits ? x.lo < p || z.lo < z.hi || c-near <= cutoff || lo < p : x.hi == p && z.hi >= p && c+near > cutoff && hi == p
    gains = V*((U'*(P'BigFloat.(y)))./s)
    # Relative change of the largest gain for a relative change of the response. It is large if the gains nearly cancel.
    sensitivity = norm(BigFloat.(y))/(s[p]*maximum(abs,gains))
    (;fit=fits,open,far=far(),ranks=lo:hi,z,gains=gains./x.peaks,condition=s[1]/s[p]*z.s[1]/z.s[z.rank],sensitivity)
end

# Largest relative change of the exact gains `b` if the exact projections of the regressors and the
# response on the instruments are rounded once in `Float64`, from ten random roundings. Beside a residual
# this acts with the square of the condition, which no solver of the last stage can avoid. Rounding of the
# data themselves would also excuse a weak link that was not resolved.
function last_stage_moves(X, Z, y, cutoff, b, size_)
    z = dictionary(Z,cutoff)
    P = z.U[:,1:z.rank]
    F0, g0 = P'BigFloat.(X), P'BigFloat.(y)
    maximum(1:10) do k
        rng = Xoshiro(k)
        round_(A) = A.*(1 .+ big(eps()/2).*(2 .*rand(rng,size(A)...).-1))
        F = round_(F0)
        c = (F'F)\(F'*round_(g0))
        Float64(maximum(abs.(c-b).*size_)/maximum(abs.(b).*size_))
    end
end

# Weak links between regressors and instruments, alone and together with weak directions of either.
function check_links(T, seed)
    rng = Xoshiro(seed)
    p = rand(rng,1:4)
    q = p+rand(rng,0:3)
    n = q+rand(rng,(0,1,3,20,60,200))
    cutoff = q*Float64(eps(T))
    factor() = exp2(rand(rng,(0.3,1.5))*(2rand(rng)-1))
    unit(v) = v./norm(v)
    other(A) = (v = randn(rng,n); for _ in 1:2; v .-= A*(A\v); end; unit(v))
    Z = randn(rng,n,q)
    X = randn(rng,n,p).+rand(rng,(0.3,1.0,3.0)).*Z[:,1:p]
    family = rand(rng,1:8)
    if family == 8 && p > 1          # close regressors, far from the limit
        X[:,p] = unit(X[:,1]).+exp10(-1-(T === Float64 ? 6 : 3)*rand(rng)).*other(X[:,1:1])
    elseif family == 1 && p > 1      # nearly equal regressors
        X[:,p] = unit(X[:,1]).+2cutoff*factor().*other(X[:,1:1])
    elseif family == 2 && q > 1      # nearly equal instruments
        Z[:,q] = unit(Z[:,1]).+2cutoff*factor().*other(Z[:,1:1])
    elseif family == 3 && n > q      # a regressor that hardly meets the instruments
        X[:,p] = other(Z).+cutoff*factor().*unit(Z[:,rand(rng,1:q)])
    elseif family == 4 && p > 1 && n > q+1    # nearly equal regressors, their difference hardly meets them
        size_ = cutoff^(0.1+0.8rand(rng))
        X[:,p] = unit(X[:,1]).+size_.*unit(other([Z X[:,1:1]]).+min(1.0,2cutoff*factor()/size_).*unit(Z[:,min(q,2)]))
    elseif family == 5 && q > p+1 && n > q+1  # the link uses a direction just kept, beside one just dropped
        kept, dropped = other(Z[:,1:q-2]), other(Z)
        Z[:,q-1] = unit(Z[:,1]).+2cutoff*(1.1+2rand(rng)).*kept
        Z[:,q] = unit(Z[:,1]).+1.8cutoff*rand(rng).*dropped
        X[:,1] = rand(rng,(0.02,0.1,0.5,1.0)).*kept.+other([Z[:,1:q-2] kept dropped])
    elseif family == 6 && q > p      # steps and pulses with exact copies, and one near copy
        X, Z = rand(rng,0:2,n,p).*1.0, rand(rng,0:2,n,q).*1.0
        Z[:,1:p] .= X
        Z[:,q] = Z[:,rand(rng,1:q-1)].+2.0^-rand(rng,T === Float64 ? (20,30,40) : (12,18)).*rand(rng,0:2,n)
    end                              # otherwise strong links
    X = T.(X[:,randperm(rng,p)].*exp10.(rand(rng,(0,3,6)).*(2 .*rand(rng,p).-1))')
    Z = T.(Z[:,randperm(rng,q)].*exp10.(rand(rng,(0,3,6)).*(2 .*rand(rng,q).-1))')
    any(c -> all(iszero,c),[eachcol(X);eachcol(Z)]) && return skip_()
    y = T.(X*(randn(rng,p)./maximum(abs,X;dims=1)[1,:]).+0.1randn(rng,n))
    e = two_stages(X,Z,y,q*big(eps(T)))
    data = Experiment(y,permutedims([X Z]),1.)
    spec, instruments = NARX([U(0,j) for j in 1:p];contemporaneous=1:p), [U(0,p+j) for j in 1:q]
    for blocks in (0,rand(rng,1:max(1,n÷2)))
        # The harmless designs would hide a high share of needless warnings in the others.
        route = (family == 8 ? "medium links" : "links")*(iszero(blocks) ? "" : ", blocks")
        r = attempt(() -> fitiv(spec,data;instruments,contemporaneous_instruments=p+1:p+q,blockrows=blocks))
        refused = r isa EstimationError
        warned = refused ? occursin("rounding",r.message) : ambiguous(r)
        hit(route,refused ? :refused : :fits)
        e.open && hit(route,:open)
        e.open && !warned && hit(route,:silent,seed,"family $family, $(refused ? r.message : r.rank_range)")
        e.open || warned || refused != e.fit || hit(route,:wrong,seed,"family $family, $(refused ? r.message : "a fit")")
        if !refused && e.fit
            z = e.z
            inside = z.lo in r.instrument_rank_range && z.hi in r.instrument_rank_range && first(e.ranks) in r.rank_range
            inside || hit(route,:wrong,seed,"family $family, ranges $(r.rank_range) $(r.instrument_rank_range), exact $(e.ranks) $(z.lo):$(z.hi)")
            if !warned
                b, size_ = BigFloat.(single(r.model).coefficients), maximum(abs,X;dims=1)[1,:]
                off = Float64(maximum(abs.(b-e.gains).*size_)/maximum(abs.(e.gains).*size_))
                off <= 100eps()*Float64(e.condition+e.sensitivity) ||
                    off <= 20last_stage_moves(X,Z,y,q*big(eps(T)),e.gains,size_) || hit(route,:wrong,seed,"family $family, gains off by $off, condition $(Float64(e.condition)), sensitivity $(Float64(e.sensitivity))")
            end
        end
        e.far && !e.open && hit(route,:clear)
        e.far && !e.open && warned && hit(route,:needless)
    end
end

# The last column is nearly a combination of the others, and all are so small that the distance
# between neighbours is fixed. The rank can then be open far from the cutoff, so nothing is counted
# as needless. An online fit refuses such records in Float64.
function check_underflow(T, seed)
    rng = Xoshiro(seed)
    n, p, bits = rand(rng,(12,60)), rand(rng,2:3), rand(rng,6:20)
    A = randn(rng,n,p-1)
    w, z = normalize(A*randn(rng,p-1)), randn(rng,n)
    z = normalize(z-A*(A\z))
    unit = BigFloat(nextfloat(zero(T)))*big(2.0)^bits
    X = T.(unit.*BigFloat.([A sqrt(n).*(w+z*exp2(4rand(rng)-2-bits))]))
    if iszero(seed%4)    # a few pulses of the smallest numbers, seen by several channels
        S = rand(rng,0:2,n).*(rand(rng,n) .< 0.1)
        S[rand(rng,1:n)] = rand(rng,1:3)
        X = T.(nextfloat(zero(T)).*(S.+(rand(rng,n,p) .< 0.02)))
    end
    y = T.(unit.*BigFloat.(randn(rng,n)))
    d = Design(X)
    any(iszero,diag(d.G)) && return skip_()
    e = merge(reference(d,1:p,p*big(eps(T))),(far=false,))
    data = Experiment(y,permutedims(X),1.)
    terms = [U(0,j) for j in 1:p]
    spec = NARX(terms;contemporaneous=1:p)
    for (route,f) in ("fit" => () -> single(fit(spec,data)),
                      "fit, SVD" => () -> single(fit(spec,data,LeastSquares(method=:svd))),
                      "fit, blocks" => () -> single(fit(spec,data;blockrows=5)),
                      "fit, records" => () -> single(fit(spec,data;weighting=:records)),
                      "design report" => () -> design_report(spec,data),
                      "design report, blocks" => () -> design_report(spec,data;blockrows=5),
                      "design report, records" => () -> design_report(spec,data;weighting=:records))
        compare(route,attempt(f),e,seed)
    end
    # The energy of the response must be a normal number for a selection.
    y = T.(randn(rng,n).*(T === Float64 ? 1e-60 : 1e-12))
    larger, h, search = Experiment(y,data.u,1.), d.X'BigFloat.(y), FROLS(max_terms=p,min_err=iszero(seed%3) ? 0.01 : 0.0)
    follow("FROLS",attempt(() -> single(fit(spec,larger,search))),d,h,T,seed,search,sum(abs2,BigFloat.(y));relative=false)
    follow("FROLS, blocks",attempt(() -> single(fit(spec,larger,search;blockrows=5))),d,h,T,seed,search,sum(abs2,BigFloat.(y));relative=false)
    # These work in Float64, where the smallest Float32 numbers are ordinary, so the record has to say how it was rounded.
    online() = (o = OnlineQR(spec,data); push!(o,data); single(fit(o)))
    samples() = (o = OnlineQR(spec,data); for k in 1:n; push!(o,y[k],data.u[:,k]); end; single(fit(o)))
    compare("online",attempt(online),e,seed)
    compare("online, samples",attempt(samples),e,seed)
    r = attempt(() -> fitiv(spec,data;instruments=terms,contemporaneous_instruments=1:p))
    compare("instruments",r isa EstimationError ? r : (;rank=p,r.warnings),e,seed)
    T === Float32 || return
    # The same signals beside an output in Float64, scaled, scaled and back, and times a signal of large codes. None of that
    # changes the ranks that rounding of the record can reach.
    y64 = randn(rng,n)
    beside = Experiment(y64,data.u,1.)
    size_ = Float64(maximum(abs,X))
    s = ChannelScaling(1.,data.ynames,data.unames,data.yunits,data.uunits,[0.],zeros(p),[1.],fill(size_,p))
    scaled = standardize(s,beside)
    # In Float32 here. A record with an output in Float64 would hold them widened, and those count as Float64.
    signals = [data.u;T(2)^100 .*permutedims(T.(rand(rng,(-1,1),n)))]
    large = Experiment(y64,signals,1.)
    products = NARX([U(0,j)*U(0,p+1) for j in 1:p];contemporaneous=1:p+1)
    for (route,f) in ("Float64 output" => () -> single(fit(spec,beside)),
                      "Float64 output, report" => () -> design_report(spec,beside),
                      "Float64 output, online" => () -> single(fit(push!(OnlineQR(spec,beside),beside))),
                      "standardized" => () -> single(fit(spec,scaled)),
                      "standardized, report" => () -> design_report(spec,scaled;blockrows=5),
                      "standardized and back" => () -> single(fit(spec,unstandardize(s,scaled))),
                      "products" => () -> single(fit(products,Experiment(T.(y64),signals,1.))),
                      "products, report" => () -> design_report(products,large),
                      "products, online" => () -> single(fit(push!(OnlineQR(products,large),large))))
        compare(route,attempt(f),e,seed)
    end
end

# A state holds many channels, and a few late ones are nearly dependent. The rows pass many rotations before they get there.
# The rows of the reference have the weights of the forgetting.
function check_states(T, seed)
    rng = Xoshiro(seed)
    P, p = rand(rng,(20,60,60,150,300)), rand(rng,2:8)
    n = P+rand(rng,50:1500)
    forgetting = rand(rng,(1.0,1.0,1-20/n))
    old = [big(forgetting)^(big(n-i)/2) for i in 1:n]
    kind = rand(rng,(:codes,:weak,:pair,:sum,:clear))
    X = near_cutoff_mixed(rng,T,kind,p,Float64.(old))
    # Channels without a level round most in the rotations.
    rest = rand(rng,1:3) == 1 ? 20 .+randn(rng,n,P-p) : randn(rng,n,P-p)
    place = rand(rng,Bool) ? collect(P-p+1:P) : sort(randperm(rng,P)[1:p])
    all_ = zeros(T,n,P)
    all_[:,place] = X
    all_[:,setdiff(1:P,place)] = T.(rest)
    any(iszero,norm.(eachcol(Float64.(X)))) && return skip_()
    y = T.(randn(rng,n))
    data = Experiment(y,permutedims(all_),1.)
    state = OnlineQR(NARX([U(0,j) for j in 1:P];contemporaneous=1:P),data;forgetting)
    push!(state,data)
    part = NARX([U(0,j) for j in place];contemporaneous=1:P)
    plan = OnlineSubset(state,part)
    d = Design(X,old)
    e = reference(d,1:p,p*big(eps(T)))
    tally = get!(kinds,kind,[0,0,0])
    tally[1] += 1; tally[2] += e.open; tally[3] += e.open
    name = forgetting < 1 ? ", forgetting" : ""
    compare("subset$name",attempt(() -> single(fit(plan))),e,seed)
    compare("subset, ridge$name",attempt(() -> single(fit(plan,LeastSquares(ridge=exp10(-8rand(rng)))))),e,seed)
    iszero(seed%2) || return
    z = old.*BigFloat.(y)
    h, energy = d.X'z, sum(abs2,z)
    search = FROLS(max_terms=p,min_err=0.0)
    follow("FROLS, subset$name",attempt(() -> single(fit(plan,search))),d,h,T,seed,search,energy)
    # Two of the terms first. A forced term with a lost rank is refused, which must say if the rank is open.
    pair = randperm(rng,p)[1:2]
    first_two = reference(d,pair,2*big(eps(T)))
    q = attempt(() -> single(fit(plan,FROLS(max_terms=2,forced=pair))))
    route = "forced pair$name"
    if q isa EstimationError
        hit(route,:fits)
        first_two.open && hit(route,:open)
        first_two.open && !occursin("rounding",q.message) && hit(route,:silent,seed,q.message)
        # A pair of rank two can be so close that its step does not reduce the residual, which the message says.
        first_two.open || first_two.rank < 2 || occursin("too close",q.message) && last(first_two.ratios) < 100 ||
            hit(route,:wrong,seed,q.message)
    else
        compare(route,q,first_two,seed)
    end
end

# Channels on a level, nearly dependent after it is gone. The reference takes the statistics of the package and scales
# the recorded numbers without rounding, so that half the distance between two of those is what each entry can be off.
function check_records(T, seed)
    rng = Xoshiro(seed)
    p, R = rand(rng,1:12), rand(rng,2:4)
    lengths = [rand(rng,p+2:p+rand(rng,(20,150))) for _ in 1:R]
    n = sum(lengths)
    ranges = [a+1:b for (a,b) in zip([0;cumsum(lengths)[1:end-1]],cumsum(lengths))]
    scaled = rand(rng,1:3) > 1
    # The first `outputs` channels are outputs of the record. Without unlike channels there is one more, the response.
    unlike = p > 1 && T === Float32 && rand(rng,1:3) == 1
    outputs = unlike ? rand(rng,1:p-1) : 0
    fine = unlike && rand(rng,Bool) # the inputs are the coarse ones
    coarse = unlike || scaled && rand(rng,Bool) ? trues(R) : rand(rng,Bool,R)
    any(coarse) || (coarse[rand(rng,1:R)] = true)
    types(i) = [!coarse[i] || unlike && (j <= outputs) == fine ? Float64 : T for j in 1:p]
    ratio = scaled ? rand(rng,(0,1,60,1000),p) : zeros(p) # level over spread
    Z = rand(rng,1:3) == 1 ? reduce(hcat,[cumsum(randn(rng,n))./sqrt(n) for _ in 1:p]) : randn(rng,n,p)
    # Among unlike channels half of the weak directions are at the limit of the fine ones.
    step = eps(unlike && rand(rng,Bool) ? Float64 : T)*exp2(-2+(3+log2(1+maximum(ratio)))*rand(rng))
    kind = p == 1 ? :clear : rand(rng,(:pair,:pair,:sum,:weak,:clear))
    if kind === :pair
        a, b = randperm(rng,p)[1:2]
        Z[:,b] = Z[:,a].+step.*randn(rng,n)
    elseif kind === :sum
        b = rand(rng,1:p)
        Z[:,b] = Z[:,setdiff(1:p,b)]*randn(rng,p-1).+step.*randn(rng,n)
    elseif kind === :weak
        F = svd(Z)
        Z = F.U*Diagonal([F.S[1:p-1];step*F.S[1]])*F.Vt
    end
    units = rand(rng,(1.0,0.01,3.7,7.5006,1e5),p)
    raw = (Z.+ratio').*units'
    y = randn(rng,n)
    channels(i,js) = (E = types(i)[first(js)]; E.(permutedims(raw[ranges[i],js])))
    records = [Experiment(unlike ? channels(i,1:outputs) : types(i)[1].(y[ranges[i]]),channels(i,outputs+1:p),1.0;id="r$i") for i in 1:R]
    spec = NARX([[Y(1,j) for j in 1:outputs];[U(1,j) for j in 1:p-outputs]])
    one(m) = first(m.equations)
    # One lag, so the last sample of each record is no regressor.
    kept = [r[1:end-1] for r in ranges]
    center, spread = zeros(p), ones(p)
    if scaled
        s = fit_scaling(records)
        center, spread = [s.ycenter[1:outputs];s.ucenter], [s.yscale[1:outputs];s.uscale]
        any(isone,spread) && return skip_()
    end
    values_(i) = permutedims([records[i].y[1:outputs,1:end-1];records[i].u[:,1:end-1]])
    X = (reduce(vcat,[BigFloat.(values_(i)) for i in 1:R]).-center')./BigFloat.(spread')
    unit = reduce(vcat,[reduce(hcat,[eps.(E.(c)) for (E,c) in zip(types(i),eachcol(values_(i)))]) for i in 1:R])./BigFloat.(spread')
    spacings = unlike ? eps.(types(1)) : fill(eps(T),p)
    grades = [round(Int,log2(eps(T)/v)) for v in spacings]
    # A standardized record is rounded once more in Float64.
    data = scaled ? standardize.(Ref(s),records) : records
    tally = get!(kinds,kind,[0,0,0])
    tally[1] += 1
    blocks = rand(rng,1:n÷2)
    for weighting in (:rows,:records)
        w = weighting === :rows ? ones(BigFloat,sum(length,kept)) : reduce(vcat,[fill(1/sqrt(big(length(k))),length(k)) for k in kept])
        B = w.*X
        d = Design(B,B'B,w.*unit)
        # A level can be a thousand times what rounding does to a signal without one, and far more than the cutoff.
        # A design is clear here if it also is farther from the cutoff than twice what rounding can do.
        clear_(e) = merge(e,(far=e.far && e.beyond,plain=e.far))
        e = clear_(reference(d,1:p,p*big(eps(T));grades))
        tally[weighting === :rows ? 2 : 3] += e.open
        for blockrows in (0,blocks)
            route(name) = "$name, $weighting"*(blockrows > 0 ? ", blocks" : "")
            compare(route("fit"),attempt(() -> one(fit(spec,data;weighting,blockrows))),e,seed)
            compare(route("SVD"),attempt(() -> one(fit(spec,data,LeastSquares(method=:svd);weighting,blockrows))),e,seed)
            compare(route("ridge"),attempt(() -> one(fit(spec,data,LeastSquares(ridge=exp10(-8rand(rng)));weighting,blockrows))),e,seed)
            compare(route("report"),attempt(() -> design_report(spec,data;weighting,blockrows)),e,seed)
        end
        scaled && compare("fitdirect, $weighting",attempt(() -> one(fitdirect(spec,records;horizon=1,preprocess=:standardize,weighting).model)),e,seed)
        # A selection counts a level without ending for it, so its stop reasons are not judged here.
        q = attempt(() -> one(fit(spec,data,FROLS(max_terms=p,min_err=0.0);weighting)))
        if q isa EstimationError
            hit("FROLS, $weighting",:refused)
        elseif !isempty(q.selected)
            compare("FROLS, $weighting",q,clear_(reference(d,q.selected,length(q.selected)*big(maximum(spacings[q.selected]));grades=grades[q.selected])),seed)
        end
        weighting === :rows || continue
        state = OnlineQR(spec,first(data))
        for (i,r) in enumerate(data)
            i > 1 && reset_history!(state)
            push!(state,r)
        end
        compare("online",attempt(() -> one(fit(state))),e,seed)
    end
end

# Terms of several signals. `value` takes the signals of one sample, in the units of the records or standardized, as big
# numbers. The reference moves each recorded number, not each entry of the design, so that a number that several terms share moves
# them together. To first order a value moves by the sum over the numbers of half their spacing times the derivative.
struct Form
    term::Any
    value::Function
end
const FUNCTIONS = (("sin",sin),("tanh",tanh),("abs",abs),("cosh",cosh),("bump",z -> 1/(1+z^2)),("cube",z -> z*abs(z)^2))
const JOINT = (("ratio",(a,b) -> a/(1+b^2)),("wave",(a,b) -> sin(a)*b),("gap",(a,b) -> a-b))
# Singular values of the columns of B in unit length, each times 2^grade, their right vectors, and the largest without grades.
function unit_spectrum(B, grades)
    len = [norm(v) for v in eachcol(B)]
    G = (B'B)./(len*len')
    values, V = jacobi(G)
    widest = sqrt(maximum(values))
    if !allequal(grades)
        w = big(2.0).^(grades.-maximum(grades))
        values, V = jacobi(G.*(w*w'))
    end
    sqrt.(max.(values,0)).*big(2.0)^maximum(grades), V, len, widest
end
function check_compound(T, seed)
    rng = Xoshiro(seed)
    R = rand(rng,1:3)
    # `quiet` has plain signals of a quiet record and the scaling of livelier ones, so that no column is long. In `apart` one
    # signal rests while the other moves, so that their products are short beside them. `crowd` has many nearly equal signals.
    # `alone` has a switch and one sensor only, in raw records, so few designs have nearly dependent terms.
    kind = rand(rng,(:powers,:products,:functions,:quiet,:apart,:joint,:switch,:alone,:crowd))
    lengths = [rand(rng,kind === :crowd ? (60:150) : 12:rand(rng,(40,150))) for _ in 1:R]
    n = sum(lengths)
    ranges = [a+1:b for (a,b) in zip([0;cumsum(lengths)[1:end-1]],cumsum(lengths))]
    scaling = kind === :alone ? :none : kind === :quiet ? :livelier : kind in (:apart,:crowd) ? :own : rand(rng,(:none,:own,:livelier))
    copied = rand(rng,1:12) == 1
    factor = rand(rng,(1.0,0.01,3.7,57.3))
    ratio = rand(rng,kind === :crowd ? (12,) : scaling === :none ? (0,1,60,1000) : (1,60,1000,1000)) # level over spread
    quiet = kind === :quiet ? exp10(-2-1.5rand(rng)) : scaling === :livelier ? exp10(-3rand(rng)) : 1.0
    m = rand(rng,1:4)
    extra = kind === :crowd ? rand(rng,17:42) : kind in (:switch,:alone) ? 1 : 0
    unlike = T === Float32 && kind !== :crowd && rand(rng,1:4) == 1
    sensors, third = unlike ? rand(rng,((Float32,Float64),(Float64,Float32))) : (T,T)
    # Signals 1 and 2 are the sensors. The third one is an output if its precision is another one.
    inputs = setdiff(1:3+extra,unlike ? 3 : 0)
    z(j) = unlike && j == 3 ? Y(1,2) : U(1,findfirst(==(j),inputs))
    plain(j) = Form(z(j),v -> v[j])
    # The second sensor in the unit of the first, unless both are standardized.
    unit_ = scaling === :none ? factor : 1.0
    forms = if kind === :quiet
        [plain(1),plain(2),plain(3)]
    elseif kind === :apart
        [plain(1),plain(3),Form(z(1)*z(3),v -> v[1]*v[3]),Form(z(2)*z(3),v -> v[2]*v[3])]
    elseif kind === :powers
        [Form(z(1)^m,v -> v[1]^m),Form(z(2)^m,v -> v[2]^m)]
    elseif kind === :products
        k = rand(rng,1:2)
        [Form(z(1)*z(3)^k,v -> v[1]*v[3]^k),Form(z(2)*z(3)^k,v -> v[2]*v[3]^k)]
    elseif kind === :joint
        name, f = rand(rng,JOINT)
        [Form(basis(Symbol(name,1),f,z(1),z(3)),v -> f(v[1],v[3])),Form(basis(Symbol(name,2),(a,b) -> f(a/unit_,b),z(2),z(3)),v -> f(v[2]/unit_,v[3]))]
    elseif kind in (:switch,:alone)
        # A valve 0/1, the steps of a selector or a converter. After a scaling zero lies between the two halves of the codes.
        name, f = scaling === :none ? rand(rng,(("is1",x -> x == 1),("from1",x -> x >= 1),("half",x -> x > 0.5))) : ("positive",x -> x > 0)
        [Form(basis(Symbol(name),f,z(4)),v -> big(f(v[4]))),plain(1),plain(2)][1:(kind === :alone ? 2 : 3)]
    elseif kind === :crowd
        plain.(1:3+extra)
    else
        name, f = rand(rng,FUNCTIONS)
        ratio >= 60 && scaling === :none && name == "cosh" && return skip_()
        [Form(basis(Symbol(name,1),f,z(1)),v -> f(v[1])),Form(basis(Symbol(name,2),x -> f(x/unit_),z(2)),v -> f(v[2]/unit_))]
    end
    others = [Form(constant(),v -> one(v[1])),plain(3),Form(z(3)^2,v -> v[3]^2),Form(z(3)^3,v -> v[3]^3),
              Form(basis(:swing,x -> sin(2x),z(3)),v -> sin(2v[3])),Form(z(1)*z(3),v -> v[1]*v[3])]
    kind === :products && k == 1 && pop!(others)
    # Quiet records without a constant have no long column at all.
    scaling === :livelier && rand(rng,1:3) > 1 && popfirst!(others)
    kind in (:quiet,:crowd) || append!(forms,kind === :apart ? others[1:1] : others[randperm(rng,length(others))[1:rand(rng,1:min(length(others)-1,7-length(forms)))]])
    # The terms of the two sensors.
    pair = kind === :apart ? forms[3:4] : kind === :switch ? forms[2:3] : forms[1:2]
    shuffle!(rng,forms)
    p = length(forms)
    spec = NARX([f.term for f in forms])
    # The first sensor moves in one half of the time and the third signal in the other, or a scaling comes from livelier
    # records. Both make columns short. The second sensor differs from the first by `step`.
    slow(x) = rand(rng,Bool) ? x : cumsum(x)./sqrt(n/3)
    a, c, h = slow(randn(rng,n)), slow(randn(rng,n)), randn(rng,n)
    if kind === :apart || kind !== :crowd && rand(rng,1:4) == 1
        still = exp10(-4rand(rng))
        a[n÷2:end] .*= still
        c[1:n÷2] .*= still
    end
    # Near the cutoff for raw signals, and up to where rounding of a level or in a function ends for the others.
    step = eps(unlike && rand(rng,Bool) ? Float64 : T)*(scaling !== :none ? exp2(-2+(3+log2(1+ratio))*rand(rng)) :
        kind in (:functions,:joint) ? (1+ratio)*exp2(4rand(rng)-3) : 1.5(1+ratio)*p*exp2(3rand(rng)-1.5)/(kind === :powers ? m : 1))
    raw = [ratio.+quiet.*a factor.*(ratio.+quiet.*a.+(copied ? 0.0 : step).*h) quiet.*c.+(scaling === :none ? rand(rng,(0,3)) : 0)]
    if kind === :crowd
        # The level does less than the cutoff here. Half of the designs are at the cutoff within 4 %, the others within a
        # factor 3. The smallest value grows in proportion to `step`, so a larger one tells where that is.
        near = exp10(-1-rand(rng))
        rest = [a.+near.*c reduce(hcat,[a.+near.*randn(rng,n) for _ in 1:extra])]
        Z = [a a.+1e-4.*h rest]
        Z .-= sum(Z;dims=1)./n
        S = svdvals(Z./[norm(v) for v in eachcol(Z)]')
        step = 1e-4p*eps(T)*first(S)/last(S)*(rand(rng,Bool) ? 1+0.08(rand(rng)-0.5) : exp2(3rand(rng)-1.5))
        raw = [ratio.+a factor.*(ratio.+a.+(copied ? 0.0 : step).*h) rest]
    elseif kind in (:switch,:alone)
        codes = scaling === :none ? rand(rng,(0:1,(0,0.25,1,3))) : rand(rng,(0:1,(10,20,90,100)))
        raw = [raw rand(rng,codes,n)]
    end
    types = [j == 3 ? third : sensors for j in 1:3+extra] # a switch is an input, like the sensors
    y = randn(rng,n)
    record(M,id) = begin # rows are samples
        response = randn(rng,size(M,1))
        unlike ? Experiment(third.(permutedims([response M[:,3]])),sensors.(permutedims(M[:,inputs])),1.0;id) :
            Experiment(T.(response),T.(permutedims(M)),1.0;id)
    end
    records = [record(raw[r,:],"r$i") for (i,r) in enumerate(ranges)]
    signals(d) = reduce(hcat,[unlike && j == 3 ? d.y[2,:] : d.u[findfirst(==(j),inputs),:] for j in 1:3+extra])
    center, spread = zeros(3+extra), ones(3+extra)
    if scaling !== :none
        source = records
        if scaling === :livelier
            both = ratio.+randn(rng,200)
            lively = [both factor.*both randn(rng,200)]
            source = [record(kind === :switch ? [lively rand(rng,codes,200)] : lively,"lively")]
        end
        s = fit_scaling(source)
        at(x,y_) = [unlike && j == 3 ? y_[2] : x[findfirst(==(j),inputs)] for j in 1:3+extra]
        center, spread = at(s.ucenter,s.ycenter), at(s.uscale,s.yscale)
        any(isone,spread) && return skip_()
    end
    data = scaling === :none ? records : standardize.(Ref(s),records)
    # One lag, so the last sample of each record is no regressor.
    samples = reduce(vcat,[signals(d)[1:end-1,:] for d in records])
    scaled = (BigFloat.(samples).-center')./BigFloat.(spread')
    half = reduce(hcat,[BigFloat.(eps.(types[j].(samples[:,j])))./(2big(spread[j])) for j in 1:3+extra])
    X = BigFloat[f.value(view(scaled,k,:)) for k in axes(scaled,1), f in forms]
    any(iszero,sum(abs2,X;dims=1)) && return skip_()
    h_ = big(2.0)^-100
    moved(f,k,j) = (v = scaled[k,:]; v[j] += h_; w = scaled[k,:]; w[j] -= h_; (f.value(v)-f.value(w))/2h_)
    # A switch is exact.
    slopes = kind === :crowd ? [f === forms[l] && forms[l].term == z(j) ? big(1.0) : big(0.0) for k in axes(scaled,1), (l,f) in enumerate(forms), j in 1:3+extra] :
        [kind in (:switch,:alone) && j == 4 ? big(0.0) : moved(f,k,j) for k in axes(scaled,1), f in forms, j in 1:3+extra]
    # The spacing of a term is that of its coarsest signal, a switch included. A finer column counts longer, and a constant
    # as the finest signal beside it.
    spacing_of(t) = t.kind === :u ? Float64(eps(types[inputs[t.channel]])) : t.kind === :y ? Float64(eps(types[3])) :
        maximum(spacing_of,t.args;init=0.0)
    spacings = [spacing_of(f.term) for f in forms]
    grades_of(js) = (known = filter(!iszero,spacings[js]); isempty(known) ? zeros(Int,length(js)) :
        [round(Int,log2(maximum(known)/(iszero(v) ? minimum(known) : v))) for v in spacings[js]])
    evaluated(ds) = reduce(vcat,[[Float64(NonlinearIdentification._evalterm(f.term,d.y,d.u,nothing,k)) for k in 2:length(d), f in forms] for d in ds])
    formed = evaluated(data)
    wide = [Experiment(Float64.(d.y),Float64.(d.u),1.0) for d in data]
    online_formed = evaluated(wide)
    tally = get!(kinds,Symbol(kind,"_",scaling),[0,0,0])
    tally[1] += 1
    # A design with a switch and one sensor should bring no doubt about its rank, and `:rank_deficient` only if the reference
    # has lost one as well. The answers for a design agree, so count designs.
    clear, heard = kind === :alone, String[]
    said(name,q,e) = begin
        compare(name,q,e,seed)
        clear &= e.far && !e.open
        q isa EstimationError || !ambiguous(q) && (:rank_deficient in q.warnings) == (e.rank < p) || push!(heard,name)
    end
    blocks = rand(rng,1:n÷2)
    # Columns `js` of the design, and with `errors` a column of the innovations and then the columns `times` multiplied by them.
    judged(rows,js,errors=nothing,times=Int[];stored=formed) = begin
        join_(M) = isnothing(errors) ? rows.*M[:,js] : rows.*[M[:,js] errors errors.*M[:,times]]
        B = join_(X)
        q = size(B,2)
        g = isnothing(errors) ? grades_of(js) : zeros(Int,q)
        # The column of the design behind each one here, zero for the innovations, and what multiplies it.
        source = isnothing(errors) ? js : [js;0;times]
        slope(k,l,j) = source[l] == 0 ? big(0.0) : slopes[k,source[l],j]*(l > length(js) ? errors[k] : 1)
        spacing = isnothing(errors) ? maximum(spacings[js];init=0.0) : Float64(eps(T))
        spacing = max(spacing,scaling === :none && !unlike ? Float64(eps(T)) : eps())
        S_, V_, len, widest = unit_spectrum(B,g)
        limit, up, down, beyond = q*big(spacing)*widest, 0, 0, true
        rank = count(>(limit),S_)
        # The columns that each number takes part in.
        parts = [(j,[l for l in 1:q if source[l] != 0 && any(!iszero,view(slopes,:,source[l],j))]) for j in axes(slopes,3)]
        filter!(v -> !isempty(last(v)),parts)
        # All moves together. No value moves farther, which saves most of the work.
        most = norm(sum(half[k,j]*rows[k]*sum(l -> abs(slope(k,l,j))*big(2.0)^g[l]/len[l],ls) for (j,ls) in parts;init=big(0.0)) for k in axes(X,1))
        W = (B./len').*big(2.0).^g'
        U_ = W*V_
        for i in 1:q
            iszero(S_[i]) || (U_[:,i] ./= S_[i])
        end
        for i in 1:q
            abs(S_[i]-limit) > 2most && continue
            left = view(U_,:,i)
            # What half a spacing of each number does to this direction, sample by sample.
            each = [sum(abs(sum(l -> slope(k,l,j)*V_[l,i]*big(2.0)^g[l]/len[l],ls))*half[k,j]*rows[k] for (j,ls) in parts;init=big(0.0)) for k in axes(X,1)]
            reach = sum(each.*abs.(left))
            if S_[i] <= limit
                # The left vector of a value near zero says little. Try the signs of the moves and keep what is new to the other directions.
                rest = [l for l in 1:q if S_[l] > limit]
                for t in 1:8
                    move = S_[i].*left.+each.*(t == 1 ? sign.(left) : rand(rng,(-1,1),length(each)))
                    isempty(rest) || (move -= U_[:,rest]*(U_[:,rest]'move))
                    reach = max(reach,norm(move)-S_[i])
                end
            end
            abs(S_[i]-limit) <= reach && (S_[i] > limit ? (down += 1) : (up += 1))
            beyond &= abs(S_[i]-limit) > 2reach
        end
        ratios = sort!(Float64.(S_./limit);rev=true)
        F, _, _, top = unit_spectrum(BigFloat.(join_(BigFloat.(stored))),g)
        found = sort!(Float64.(F./(q*big(spacing)*top));rev=true)
        plain_ = all(x -> !(0.5 <= x <= 2),ratios)
        (;rank,lo=rank-down,hi=rank+up,open=up+down > 0,far=plain_ && beyond,plain=plain_,ratios,formed=(;rank=count(>(1),found),ratios=found))
    end
    one_(m) = first(m.equations)
    for weighting in (:rows,:records)
        rows = weighting === :rows ? ones(BigFloat,size(X,1)) : reduce(vcat,[fill(1/sqrt(big(l-1)),l-1) for l in lengths])
        e = judged(rows,1:p)
        tally[weighting === :rows ? 2 : 3] += e.open
        for blockrows in (0,blocks)
            route(name) = "$name, $weighting"*(blockrows > 0 ? ", blocks" : "")
            said(route("fit"),attempt(() -> one_(fit(spec,data;weighting,blockrows))),e)
            said(route("SVD"),attempt(() -> one_(fit(spec,data,LeastSquares(method=:svd);weighting,blockrows))),e)
            said(route("ridge"),attempt(() -> one_(fit(spec,data,LeastSquares(ridge=exp10(-8rand(rng)));weighting,blockrows))),e)
            r = attempt(() -> design_report(spec,data;weighting,blockrows))
            said(route("report"),r,e)
            # Equal ranks can hide a wrong reference, so compare the smallest values as well, unless they are mere rounding. The report
            # shows those of columns without weights for their precision, and record weights would round once more.
            least = last(e.formed.ratios)
            if !unlike && weighting === :rows && !(r isa EstimationError) && least > 0.1
                apart .= max(apart[1],abs(last(r.singular_values)/r.cutoff/least-1)), apart[2]+1
            end
        end
        scaling === :own && said("report, own scaling, $weighting",attempt(() -> design_report(spec,records;weighting,preprocess=:standardize)),e)
        q = attempt(() -> one_(fit(spec,data,FROLS(max_terms=p,min_err=0.0);weighting)))
        q isa EstimationError ? hit("FROLS, $weighting",:refused) : isempty(q.selected) || compare("FROLS, $weighting",q,judged(rows,q.selected),seed)
        weighting === :rows || continue
        state = OnlineQR(spec,first(data))
        for (i,r) in enumerate(data)
            i > 1 && reset_history!(state)
            push!(state,r)
        end
        said("online",attempt(() -> one_(fit(state))),online_formed == formed ? e : judged(rows,1:p;stored=online_formed))
        iszero(seed%4) && !unlike || continue
        beside = iszero(seed%8) && !(kind in (:alone,:crowd))
        times = beside ? [findfirst(f -> f === g,forms) for g in pair] : Int[]
        kept = beside ? setdiff(1:p,times[2]) : collect(1:p)
        r = attempt(() -> fit(NARX([[forms[l].term for l in kept];E(1);[forms[l].term*E(1) for l in times]]),data,ELS()))
        (r isa EstimationError || !(r.reason in (:converged,:rank_deficient))) && continue
        errors = reduce(vcat,[vec(innovations(r.model,d))[1:end-1] for d in data])
        compare(beside ? "ELS, times innovation" : "ELS",one_(r.model),judged(rows,kept,BigFloat.(errors),times;stored=online_formed),seed)
    end
    clear && hit("alone, designs",:clear)
    clear && !isempty(heard) && hit("alone, designs",:needless,seed,join(heard,", "))
end

function main(part, precision, count_, seed0)
    T = precision == "Float32" ? Float32 : precision == "Float64" ? Float64 : error("precision $precision")
    run_type[] = T
    part in ("wide","mixed","states","records","compound") && setprecision(BigFloat,320)
    check = part in ("designs","short","long","wide") ? s -> check_design(T,s,part) :
            part == "mixed" ? s -> check_mixed(T,s) : part == "states" ? s -> check_states(T,s) : part == "records" ? s -> check_records(T,s) : part == "compound" ? s -> check_compound(T,s) :
            part == "pairs" ? s -> check_pairs(T,s) : part == "instruments" ? s -> check_instruments(T,s) :
            part == "links" ? s -> check_links(T,s) : part == "underflow" ? s -> check_underflow(T,s) :
            error("part $part")
    foreach(s -> (empty!(spectra); check(s)),seed0+1:seed0+count_)
    keys_ = (:fits,:refused,:open,:silent,:wrong,:clear,:needless,:passed,:stopped,:outside,:other,:early,:judged,:beside,:plain,:plainly)
    println("$part, $T, seeds $(seed0+1) to $(seed0+count_), $(skipped[]) $(part == "compound" ? "left out" : "without a value in some column")")
    @printf("%-26s",""); foreach(k -> @printf("%9s",k),keys_); println()
    for (route,c) in sort!(collect(counts);by=first)
        @printf("%-26s",route); foreach(k -> @printf("%9d",get(c,k,0)),keys_); println()
    end
    for (kind,c) in sort!(collect(kinds);by=first)
        println("kind $kind: $(c[1]) designs, open $(c[2]) with row weights and $(c[3]) with record weights")
    end
    part in ("mixed","states","records","compound") && println("ranks in rank_range: ",join(("$k in $(spans[k]) results" for k in sort!(collect(keys(spans)))),", "))
    part == "compound" && @printf("smallest values of reference and report: %d compared, at most %.2g apart\n",apart[2],apart[1])
    foreach(println,examples)
    haskey(counts,"alone, designs") && get(counts["alone, designs"],:needless,0) > 0 && exit(1)
    exit(any(c -> get(c,:silent,0)+get(c,:wrong,0)+get(c,:outside,0)+get(c,:other,0)+get(c,:early,0)+(part in ("mixed","states","records","compound"))*get(c,:refused,0) > 0,values(counts)) ? 1 : 0)
end
length(ARGS) == 4 || error("usage: rank_check.jl PART PRECISION COUNT SEED")
main(ARGS[1],ARGS[2],parse(Int,ARGS[3]),parse(Int,ARGS[4]))
