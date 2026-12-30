# Do all ways to fit the same records agree with an accurate solution? Synthetic records only.
# julia --project=. perf/route_agreement.jl PRECISION COUNT SEED
# Each problem draws signals of the plant kind (valves that rest, steps, pulses, saturated, quantised or
# slow signals on a level), one to four records of unequal length, up to 45 lags of each of up to three
# inputs, products and a constant. The records go through dense and blocked fits with each method, with
# and without a ridge, with row and record weights, through `FROLS`, online fits, instruments equal to
# the regressors, standard errors and design reports.
# The reference solves the stored design in Float64, with its gradient in 256 bits for Float64 records.
# The error of a fit is that of its gains in columns of unit length, relative to all gains. It is
# printed in units of eps*condition. A fit may also lose what the residual costs any stable method,
# eps*condition^2 times the residual over the size of the fit (Wedin). `Float32` records in blocks, online
# and in `fitiv` get no such allowance, since the work is done in Float64 there. The seeds count up from SEED+1 until COUNT problems were compared.
# One is left out if its condition is above 0.5/sqrt(eps), where a fit warns, a column is zero or there are
# fewer than six rows more than terms. The exit code is 1 after a fault:
# a fit whose error is above LIMIT units, plus one for each block, and above 1000eps, another rank or
# condition than the reference, a warning, a refusal, a standard error off by more than 1e-4, a condition
# in physical units off by more than 1 % where the precision can give it, or another selection than the
# dense one where the gains are no tie. A selection is judged by least squares on the terms that it kept,
# and each step by the largest gain that a term could have given. It must not end while a clearly independent
# term is left whose gain is above `min_err` and above rounding, or refuse.
module RouteAgreement
using LinearAlgebra, NonlinearIdentification, Printf, Random
const LIMIT = 100

function steps(rng, n, longest)
    x, k = zeros(n), 0
    while k < n
        q = min(n,k+rand(rng,1:longest))
        x[k+1:q] .= randn(rng)
        k = q
    end
    x
end
slow(rng, n, a) = (x = randn(rng,n); foreach(k -> x[k] = a*x[k-1]+sqrt(1-a^2)*x[k],2:n); x)
const KINDS = ("noise","slow","rests first","rests last","rests between","rests at zero first","steps","pulses",
               "saturated","quantised","two states","on a level")
function signal(rng, kind, n)
    level = rand(rng,(20.5,293.15,1013.25,0.35,-4.0))
    size_ = abs(level)*rand(rng,(0.003,0.03,0.3))
    rest = round(Int,n*(0.05+0.85rand(rng)))
    x = kind == "noise" ? randn(rng,n) :
        kind == "slow" ? slow(rng,n,rand(rng,(0.5,0.9,0.99))) :
        kind == "rests first" ? level.+size_.*[zeros(rest);steps(rng,n-rest,200)] :
        kind == "rests last" ? level.+size_.*[steps(rng,n-rest,200);zeros(rest)] :
        kind == "rests between" ? (x = steps(rng,n,60); a = rand(rng,1:n); x[a:min(n,a+rest)] .= x[a]; level.+size_.*x) :
        kind == "rests at zero first" ? [zeros(rest);randn(rng,n-rest)] :
        kind == "steps" ? level.+size_.*steps(rng,n,200) :
        kind == "pulses" ? Float64.(rand(rng,n) .< max(0.01,20/n)) :
        kind == "saturated" ? clamp.(slow(rng,n,0.9),-0.7,0.7) :
        kind == "quantised" ? round.(8 .*slow(rng,n,0.9))./8 :
        kind == "two states" ? sign.(steps(rng,n,40)) :
        level.+size_.*slow(rng,n,0.8)
    x.*rand(rng,(1.0,1.0,1.0,1e-6,1e5))
end

function problem(rng, T)
    nu = rand(rng,1:3)
    kinds = [rand(rng,KINDS) for _ in 1:nu]
    lengths = [round(Int,exp10(1.9+rand(rng)*(T === Float32 ? 2.1 : 1.4))) for _ in 1:rand(rng,(1,1,2,4))]
    lags = rand(rng,(1:5,5:24,24:45))
    ny = rand(rng,(0,0,1,3))
    u = [reduce(vcat,transpose.([signal(rng,k,n) for k in kinds])) for n in lengths]
    size_ = [max(maximum(abs,reduce(hcat,u)[i,:].-reduce(hcat,u)[i,1]),1e-300) for i in 1:nu]
    a, noise = rand(rng,(0.0,0.5,0.95)), exp10(-3rand(rng))
    records = map(enumerate(u)) do (i,v)
        y = zeros(size(v,2))
        for k in 2:length(y)
            y[k] = a*y[k-1]+sum((-1)^j*(v[j,k-1]-v[j,1])/size_[j] for j in 1:nu)+noise*randn(rng)
        end
        Experiment(T.(y),T.(v),1.0;id="r$i")
    end
    terms = reduce(vcat,[[U(l,j) for l in 1:rand(rng,lags)] for j in 1:nu])
    terms = [terms;[Y(l) for l in 1:ny]]
    rand(rng,Bool) && pushfirst!(terms,constant())
    rand(rng,1:4) == 1 && push!(terms,U(1,1)*U(2,nu))
    rand(rng,1:4) == 1 && push!(terms,U(1,1)^2)
    records, NARX(rand(rng,Bool) ? terms : shuffle(rng,terms)), join(kinds,", ")
end

# Least squares with the penalty as further rows, in columns of unit length.
function reference(X, y, penalty, exact)
    A = [X;Diagonal(penalty)[findall(!iszero,penalty),:]]
    z = [y;zeros(size(A,1)-length(y))]
    len = norm.(eachcol(A))
    any(iszero,norm.(eachcol(X))) && return nothing
    A ./= len'
    F = qr(A)
    s = svdvals(F.R)
    last(s) > 1e-9first(s) || return nothing # not judged here
    x = F\z
    B, t = exact ? (BigFloat.(A),BigFloat.(z)) : (A,z)
    for _ in 1:3
        g = Float64.(B'*(t-B*x))
        x += F.R\(F.R'\g)
    end
    condition = first(s)/last(s)
    unit = condition*(1+condition*norm(z-A*x)/(first(s)*norm(x)))
    (;x,len,condition,unit,values=svdvals(X./norm.(eachcol(X))'))
end

table = Dict{String,Vector{Float64}}()
clear = Dict{String,Int}()
faults = String[]
found = Ref(0)
fault(seed, route, note) = (found[] += 1; length(faults) < 25 && push!(faults,"seed $seed, $route: $note"))
count_(route) = clear[route] = get(clear,route,0)+1
attempt(f) = try f() catch err; err isa EstimationError ? err : rethrow() end

# Compare gains, and return the error in its unit.
function judge(route, b, warnings, rank, r, T, seed, note, extra=0; wide=false)
    p = length(r.x)
    unit = wide && T === Float32 ? r.condition : r.unit
    e = norm(r.len.*Float64.(b)-r.x)/norm(r.x)/(Float64(eps(T))*unit)
    count_(route)
    push!(get!(table,route,Float64[]),e)
    rank == p || fault(seed,route,"rank $rank of $p, condition $(r.condition), $note")
    isempty(warnings) || fault(seed,route,"$warnings at condition $(r.condition), $note")
    # Not `e > limit`, which a NaN would pass.
    e <= LIMIT+extra || e*unit <= 1000 || fault(seed,route,@sprintf("error %.1e, %.1e units, condition %.1e, %s",e*eps(T)*unit,e,r.condition,note))
end
# The gains of a selection against least squares on the terms that it kept.
function judge_kept(route, q, X, y, T, seed, note, search, extra=0; wide=false)
    q isa EstimationError && return fault(seed,route,"refused: $(q.reason), $note")
    # Each step should take the term that explains most, up to a tie.
    for k in eachindex(q.selected)
        Q = k == 1 ? zeros(size(X,1),0) : Matrix(qr(X[:,q.selected[1:k-1]]).Q)
        rest = y-Q*(Q'y)
        gains = map(axes(X,2)) do j
            j in q.selected[1:k-1] && return 0.0
            v = X[:,j]-Q*(Q'X[:,j])
            v -= Q*(Q'v)
            abs2(dot(v,rest))/sum(abs2,v)
        end
        gains[q.selected[k]] >= 0.98maximum(gains) || maximum(gains) <= 1e3*eps(T)^2*sum(abs2,y) ||
            fault(seed,route,"step $k takes $(q.selected[k]) with gain $(gains[q.selected[k]]), $(argmax(gains)) has $(maximum(gains)), $note")
    end
    if length(q.selected) < min(search.max_terms,size(X,2)) && !(q.stop in (:zero_energy,:exact))
        kept = X[:,q.selected]
        Q = isempty(q.selected) ? zeros(size(X,1),0) : Matrix(qr(kept).Q)
        rest = y-Q*(Q'y)
        best = maximum(setdiff(axes(X,2),q.selected)) do j
            v = X[:,j]-Q*(Q'X[:,j])
            v -= Q*(Q'v)
            norm(v) > 1e3sqrt(eps(T))*norm(X[:,j]) ? abs2(dot(v,rest))/sum(abs2,v) : 0.0
        end
        # Kept terms that are nearly dependent themselves can keep others out.
        sound = isempty(q.selected) || cond(kept./norm.(eachcol(kept))') < 0.1/sqrt(eps(T))
        sound && (q.stop === :budget || best > max(1.05search.min_err,1e6*eps(T)^2,1e-9)*sum(abs2,y)) &&
            fault(seed,route,"ends with $(q.stop) after $(length(q.selected)) terms, a gain of $(best/sum(abs2,y)) is left, $note")
    end
    r = reference(X[:,q.selected],y,zeros(length(q.selected)),T === Float64)
    isnothing(r) || r.condition >= 0.5/sqrt(eps(T)) || judge(route,q.coefficients,q.warnings,q.rank,r,T,seed,note,extra;wide)
end

function same_selection(route, q, c, T, seed, note)
    (q isa EstimationError || c isa EstimationError) && return fault(seed,route,"a selection refused, $note")
    count_(route)
    push!(get!(table,route,Float64[]),q.selected == c.selected ? 0.0 : 1.0)
    q.selected == c.selected && return
    k = findfirst(i -> i > min(length(q.selected),length(c.selected)) || q.selected[i] != c.selected[i],1:max(length(q.selected),length(c.selected)))
    gain(m) = k <= length(m.path) ? m.path[k].reduction : 0.0
    before = k == 1 ? Inf : q.path[k-1].rss
    # A tie, or nothing left but rounding.
    abs(gain(q)-gain(c)) <= 1e-2*max(gain(q),gain(c)) && return
    max(gain(q),gain(c)) <= 1e3*eps(T)^2*(isfinite(before) ? q.path[1].rss+q.path[1].reduction : 0) && return
    :rank_ambiguous in q.warnings || :rank_ambiguous in c.warnings || :ill_conditioned in q.warnings || :ill_conditioned in c.warnings ||
        fault(seed,route,"step $k takes $(get(q.selected,k,0)) or $(get(c.selected,k,0)), gains $(gain(q)) and $(gain(c)), $(q.stop) and $(c.stop), $note")
end

function check(T, seed)
    rng = Xoshiro(seed)
    records, spec, kinds = problem(rng,T)
    p = length(designmatrix(spec,records).terms)
    D = designmatrix(spec,records)
    X, y = Float64.(D.X), Float64.(D.y)
    n = size(X,1)
    n > p+5 || return false
    compared = false
    note = "$n rows in $(length(records)) records, $p terms, $kinds"
    ids = first.(D.rows)
    share = [1/sqrt(count(==(i),ids)) for i in ids]
    constants = [t == constant() for t in D.terms]
    blocks = rand(rng,(1,7,p,100,1000,n÷2))
    blocks = max(blocks,n÷500) # a reference for many tiny blocks would take minutes
    strong(r) = !isnothing(r) && r.condition < 0.5/sqrt(eps(T)) # beyond, a fit warns
    selection = FROLS(max_terms=min(p,rand(rng,(3,8))))
    for weighting in (:rows,:records)
        w = weighting === :rows ? ones(n) : share
        physical = cond(w.*X)
        function judge_condition(route, q)
            p > 1 && physical*eps(T) < 1e-4 && !(abs(q.condition/physical-1) < 0.01) &&
                fault(seed,route,"condition $(q.condition), exact $physical, $note")
        end
        for ridge in (0.0,exp10(-6+5rand(rng))*sum(abs2,w.*y)/n)
            penalty = [c ? 0.0 : sqrt(ridge) for c in constants]
            r = reference(w.*X,w.*y,penalty,T === Float64)
            strong(r) && last(r.values) > 2sqrt(eps(T))*first(r.values) || continue
            name = "$weighting"*(ridge > 0 ? ", ridge" : "")
            compared |= iszero(ridge)
            run(method,blockrows) = attempt(() -> only(fit(spec,records,LeastSquares(;method,ridge);weighting,blockrows).equations))
            q = run(:auto,0)
            q isa EstimationError && (fault(seed,"$name, dense","refused: $(q.reason), $note"); continue)
            judge("$name, dense",q.coefficients,q.warnings,q.rank,r,T,seed,note)
            judge_condition("$name, dense",q)
            for (method,b) in ((:qr,0),(:svd,0),(:auto,blocks),(:qr,blocks),(:svd,blocks))
                c = run(method,b)
                route = "$name, $method"*(b > 0 ? ", blocks" : "")
                c isa EstimationError && (fault(seed,route,"refused: $(c.reason), $note, blocks $b"); continue)
                judge(route,c.coefficients,c.warnings,c.rank,r,T,seed,"$note, blocks $b",b > 0 ? n/b : 0;wide=0 < b < n)
                judge_condition(route,c)
            end
            ridge > 0 && continue
            for b in (0,blocks)
                report = design_report(spec,records;weighting,blockrows=b)
                route = "$name, report"*(b > 0 ? ", blocks" : "")
                count_(route)
                push!(get!(table,route,Float64[]),abs(report.condition/r.condition-1))
                report.rank == p && isempty(report.warnings) && abs(report.condition/r.condition-1) < 0.01 || fault(seed,route,"rank $(report.rank), condition $(report.condition), exact $(r.condition), $note, blocks $b")
            end
            if weighting === :rows
                state = OnlineQR(spec,first(records))
                for (i,d) in enumerate(records)
                    i > 1 && reset_history!(state)
                    push!(state,d)
                end
                for method in (:auto,:svd)
                    c = attempt(() -> only(fit(state,LeastSquares(;method)).equations))
                    c isa EstimationError ? fault(seed,"online, $method","refused: $(c.reason), $note") :
                        judge("online, $method",c.coefficients,c.warnings,c.rank,r,T,seed,note;wide=true)
                end
                chosen = attempt(() -> only(fit(state,selection).equations))
                same_selection("FROLS, online",attempt(() -> only(fit(spec,records,selection).equations)),chosen,T,seed,note)
                judge_kept("FROLS, online, gains",chosen,X,y,T,seed,note,selection;wide=true)
                if r.condition < 1e4 && n > p
                    s = ols_uncertainty(spec,records)
                    judge("ols_uncertainty",s.coefficients,Symbol[],p,r,T,seed,note;wide=true)
                    rest = y-X*(r.x./r.len)
                    A = X./r.len'
                    exact = sqrt.(diag(inv(Symmetric(A'A)))).*norm(rest)/sqrt(n-p)./r.len
                    off = maximum(abs.(s.stderr./exact.-1))
                    norm(rest) > 1e-6norm(y) && off > 1e-4 && fault(seed,"standard errors","off by $off, $note")
                end
            end
            dense, blocked = (attempt(() -> only(fit(spec,records,selection;weighting,blockrows=b).equations)) for b in (0,blocks))
            same_selection("FROLS, $name, blocks",dense,blocked,T,seed,"$note, blocks $blocks")
            judge_kept("FROLS, $name, gains",dense,w.*X,w.*y,T,seed,note,selection)
            judge_kept("FROLS, $name, blocks, gains",blocked,w.*X,w.*y,T,seed,"$note, blocks $blocks",selection,n/blocks;wide=blocks < n)
            if !any(t -> occursin("y1",string(t)),D.terms) && p <= 40 && n <= 3000 && seed%4 == 0
                for b in (0,blocks)
                    c = attempt(() -> fitiv(spec,records;instruments=D.terms,weighting,blockrows=b))
                    route = "$name, fitiv"*(b > 0 ? ", blocks" : "")
                    c isa EstimationError ? fault(seed,route,"refused: $(sprint(showerror,c)), $note") :
                        judge(route,only(c.model.equations).coefficients,c.warnings,c.instrument_rank,r,T,seed,"$note, blocks $b",b > 0 ? n/b : 0;wide=true)
                end
            end
        end
    end
    compared
end

function main(precision, number, seed0)
    T = precision == "Float32" ? Float32 : precision == "Float64" ? Float64 : error("precision $precision")
    setprecision(BigFloat,256)
    s, compared = seed0, 0
    while compared < number
        s += 1
        try
            compared += check(T,s)
        catch err
            compared += 1
            fault(s,"abort",first(sprint(showerror,err,catch_backtrace()[1:min(end,12)]),900))
        end
    end
    println("$T, seeds $(seed0+1) to $s, $compared problems compared, $(found[]) faults")
    for (route,v) in sort!(collect(table);by=first)
        s = sort(v)
        @printf("%-34s %7d  median %.2e  99 %% %.2e  largest %.2e\n",route,length(v),s[cld(length(s),2)],s[ceil(Int,0.99length(s))],last(s))
    end
    foreach(println,faults)
    exit(iszero(found[]) ? 0 : 1)
end
end
length(ARGS) == 3 || error("usage: route_agreement.jl PRECISION COUNT SEED")
RouteAgreement.main(ARGS[1],parse(Int,ARGS[2]),parse(Int,ARGS[3]))
