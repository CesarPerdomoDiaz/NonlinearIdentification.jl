# Piecewise constant command errors in the synthetic delayed replay.
if !isdefined(@__MODULE__, :BoundedFeedback)
    include("bounded_feedback_offset.jl")
end

module JumpFeedback
using NonlinearIdentification
using ..BoundedFeedback, ..FeedbackSelection, ..DelayedFeedback
const BF = BoundedFeedback
const SIZES = (0,1,2,3,5)

# Exact extrema for at most K changes. Adjacent segments may be equal.
# Rows are recycled. Index j+1 denotes the first j lags, newest first.
function jump_range(r::BF.Response,B,K::Integer)
    0 <= K < 8 || throw(ArgumentError("choose 0 to 7 jumps"))
    lo = fill(Inf,9)
    hi = fill(-Inf,9)
    lo[1] = hi[1] = r.value
    nextlo,nexthi = similar(lo),similar(hi)
    for h in 1:K+1
        for j in h:8
            low,high = Inf,-Inf
            l = q = 0.
            for k in j:-1:h
                l += r.linear[k]
                q += r.square[k]
                a,b = BF.limits(0.,l,q,B)
                low,high = min(low,lo[k]+a),max(high,hi[k]+b)
            end
            nextlo[j+1],nexthi[j+1] = low,high
        end
        lo,nextlo = nextlo,lo
        hi,nexthi = nexthi,hi
    end
    lo[end],hi[end]
end

# One split. A change after delivery d affects exactly age commands.
function one_change(r::BF.Response,B,age)
    age in 0:7 || throw(ArgumentError("invalid delivery age"))
    l,q = sum(r.linear),sum(r.square)
    a = b = 0.
    aligned = BF.forecast_range(r,B)
    lo,hi = aligned
    for j in 1:7
        a += r.linear[j]
        b += r.square[j]
        u,v = BF.limits(r.value,a,b,B)
        x,y = BF.limits(0.,l-a,q-b,B)
        lo,hi = min(lo,u+x),max(hi,v+y)
        j == age && (aligned = (u+x,v+y))
    end
    aligned,(lo,hi)
end

loss((lo,hi),target) = max(target-lo,hi-target)
function peaks(models,terms,record,B)
    y,u = record
    worst = zeros(4)
    for d in (32,64,112), age in 0:7
        i = age+1
        r = BF.response(models[i],terms[i],y,u,d,age)
        intervals = (BF.forecast_range(r,B),one_change(r,B,age)...,
                     BF.forecast_range(r,B;varying=true))
        for j in 1:4
            worst[j] = max(worst[j],loss(intervals[j],y[d+age+3]))
        end
    end
    @assert minimum(diff(worst)) >= -1e-11
    worst
end

function replay(;difference=false,panels=512,seed=20261227,bound=0.5)
    rng = Ref(UInt64(seed))
    hits,width = zeros(Int,4,4),zeros(4)
    for _ in 1:panels
        records = [BF.simulate(rng,:mixed) for _ in 1:24]
        if difference
            records = [(diff(vcat(0.,y)),u) for (y,u) in records]
        end
        models = FeedbackSelection.train(records[1:4],0.)
        terms = [BF.command_terms(models[i],i-1) for i in 1:8]
        calibration = hcat([peaks(models,terms,r,bound) for r in records[5:23]]...)
        radius = sort(calibration;dims=2)[:,18]
        test = peaks(models,terms,records[24],bound)
        hits .+= radius .>= transpose(test)
        width .+= 2 .* radius
    end
    (;hits,width=width/panels)
end

# One training-only transform and one shared factor per fold.
function prepare(records)
    scaling = fit_scaling(records)
    bank = DelayedFeedback.bank(true;prepared=true)
    state = only(bank.states)
    for d in records
        z = standardize(scaling,d)
        reset_history!(state)
        for k in 1:length(z)
            push!(state,z.y[1,k],z.u[1,k])
        end
    end
    (;scaling,plans=bank.plans)
end

function evaluate(fold,records,size_index,B; sizes=SIZES)
    s = fold.scaling
    solver = FROLS(max_terms=2+sizes[size_index],forced=[1,2])
    models = [fit(p,solver) for p in fold.plans]
    terms = [BF.command_terms(models[i],i-1) for i in 1:8]
    bound = B/only(s.uscale)
    out = zeros(length(records),3)
    for (j,record) in enumerate(records)
        z = standardize(s,record)
        y,u = vec(z.y),vec(z.u)
        robust = clean = squared = 0.
        for d in (32,64,112), age in 0:7
            i = age+1
            r = BF.response(models[i],terms[i],y,u,d,age)
            target = y[d+age+3]
            robust = max(robust,loss(last(one_change(r,bound,age)),target))
            clean = max(clean,abs(r.value-target))
            squared += abs2(r.value-target)
        end
        out[j,:] .= (robust,clean,sqrt(squared/24))
    end
    out .* only(s.yscale)
end

function inner_scores(training,B,sizes)
    n = length(training)
    n in (20,39) && allunique(d.id for d in training) ||
        throw(ArgumentError("need 20 or 39 distinct training units"))
    scores = zeros(n,length(sizes),3)
    start = 1
    for part in 1:4
        stop = start + div(n,4) + (part <= rem(n,4)) - 1
        valid = start:stop
        fold = prepare(training[setdiff(1:n,valid)])
        for k in eachindex(sizes)
            scores[valid,k,:] .= evaluate(fold,training[valid],k,B;sizes)
        end
        start = stop+1
    end
    scores
end

function tune_sizes(training,B)
    length(training) == 20 || throw(ArgumentError("need 20 distinct training units"))
    criteria = sort(inner_scores(training,B,SIZES);dims=1)[18,:,:]
    argmin(criteria[:,1]),argmin(criteria[:,2])
end

function compare(records,B)
    length(records) == 40 && allunique(d.id for d in records) ||
        throw(ArgumentError("training, calibration and test units must be distinct"))
    training = records[1:20]
    robust,nominal = tune_sizes(training,B)
    chosen = (4,robust,nominal) # index 4 is three extra terms
    full = prepare(training)
    metrics = zeros(3,3)
    for (row,k) in enumerate(chosen)
        cal = evaluate(full,records[21:39],k,B)
        radius = sort(cal[:,1])[18]
        test = evaluate(full,records[40:40],k,B)
        metrics[row,:] .= (2*radius,test[1,1]<=radius,test[1,3])
    end
    chosen,metrics
end

function selection(;panels=32,seed=20261228,bound=0.5)
    rng = Ref(UInt64(seed))
    counts,totals = zeros(Int,3,length(SIZES)),zeros(3,3)
    for _ in 1:panels
        records = [Experiment(BF.simulate(rng,:mixed)...,1.;id=string(i)) for i in 1:40]
        chosen,metrics = compare(records,bound)
        for (row,k) in enumerate(chosen)
            counts[row,k] += 1
        end
        totals .+= metrics
    end
    (;counts,width=totals[:,1]/panels,hits=Int.(totals[:,2]),rmse=totals[:,3]/panels)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    println(JumpFeedback.replay())
    println(JumpFeedback.replay(;difference=true))
    println(JumpFeedback.selection())
end
