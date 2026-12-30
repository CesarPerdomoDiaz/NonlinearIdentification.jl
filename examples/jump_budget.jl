# Independent experimental units throughout. All errors are in original units.
if !isdefined(@__MODULE__, :JumpFeedback)
    include("feedback_bias_change.jl")
end

module JumpBudget
using NonlinearIdentification
using ..JumpFeedback, ..BoundedFeedback
const J = JumpFeedback
const GRID = 0:5
order(n) = cld(9*(n+1),10)

function decisions(scores, sizes=GRID; rank=order(size(scores,1)))
    n = size(scores,1)
    cols = collect(sizes) .+ 1
    criteria = sort(scores[:,cols,1:2];dims=1)[rank,:,:]
    error = vec(sum(scores[:,cols,3];dims=1)) ./ n
    eligible = error .<= 1.10*minimum(error)
    guarded = argmin(ifelse.(eligible,criteria[:,1],Inf))
    (;guard=sizes[guarded], reference=sizes[argmin(error)],
      robust=sizes[argmin(criteria[:,1])], nominal=sizes[argmin(criteria[:,2])])
end

function screen(proposed,reference,pilot)
    size(pilot) == (19,6) && all(isfinite,pilot) && minimum(pilot) >= 0 ||
        throw(ArgumentError("need 19 finite nonnegative pilot errors per size"))
    delta = pilot[:,proposed+1] - 1.10*pilot[:,reference+1]
    sort!(delta)[18] <= 0 ? proposed : reference
end

function checked(records,n)
    length(records) == n && allunique(d.id for d in records) ||
        throw(ArgumentError("all units must have distinct IDs and match the split"))
end

# Selection has no access to the calibration or test tail.
function freeze(development,B;rank=order(20))
    checked(development,39)
    training = development[1:20]
    small = decisions(J.inner_scores(training,B,GRID);rank)
    full = J.prepare(training)
    pilot = hcat([J.evaluate(full,development[21:39],k+1,B;sizes=GRID)[:,3]
                  for k in GRID]...)
    selected = [screen(k,small.reference,pilot) for k in (small.guard,4)]
    (;full,small,selected)
end

function assess(fit,tail,choices,B)
    n = length(tail)-1
    n in (19,38) || throw(ArgumentError("need 19 or 38 calibration units plus one test"))
    metrics = zeros(length(choices),3)
    for k in unique(choices)
        result = J.evaluate(fit,tail,k+1,B;sizes=GRID)
        radius = sort(result[1:n,1])[order(n)]
        for row in findall(==(k),choices)
            metrics[row,:] .= (2*radius,result[end,1]<=radius,result[end,3])
        end
    end
    metrics
end

function panel(records,mode,B=0.5)
    if mode in (:guard,:grid)
        checked(records,40)
        training = records[1:20]
        scores = J.inner_scores(training,B,GRID)
        old = decisions(scores,J.SIZES;rank=18)
        new = decisions(scores;rank=18)
        choices = mode === :guard ?
            [3,old.robust,old.nominal,old.guard,old.reference] :
            [old.guard,new.guard,4,old.reference,new.reference]
        return choices,assess(J.prepare(training),records[21:40],choices,B),5
    end
    mode in (:pilot,:budget) || throw(ArgumentError("unknown design"))
    checked(records,59)
    full,small,selected = freeze(records[1:39],B;rank=mode === :pilot ? 18 : order(20))
    tail = records[40:59]
    if mode === :pilot
        choices = [small.guard,first(selected),small.reference,4]
        return choices,assess(full,tail,choices,B),3
    end
    # Alternative allocations reuse the same middle units in different roles.
    large = decisions(J.inner_scores(records[1:39],B,GRID))
    cal = [small.guard,4,small.reference]
    train = [large.guard,4,large.reference]
    metrics = vcat(assess(full,tail,selected,B),
                   assess(full,records[21:59],cal,B),
                   assess(J.prepare(records[1:39]),tail,train,B))
    vcat(selected,cal,train),metrics,5
end

function study(mode,seed;panels=32,plant=:mixed)
    plant in (:mixed,:base) || throw(ArgumentError("unknown plant"))
    rng = Ref(UInt64(seed))
    n = mode in (:guard,:grid) ? 40 : 59
    rows = mode === :budget ? 8 : mode === :pilot ? 4 : 5
    choices = zeros(Int,panels,rows)
    totals = zeros(rows,3)
    violations = zeros(Int,rows)
    for i in 1:panels
        records = [Experiment(BoundedFeedback.simulate(rng,plant)...,1.;id=string(j))
                   for j in 1:n]
        chosen,m,ref = panel(records,mode)
        choices[i,:] .= chosen
        totals .+= m
        violations .+= m[:,3] .> 1.10*m[ref,3]
    end
    (;choices,hits=Int.(totals[:,2]),violations,width=totals[:,1]/panels,
      rmse=totals[:,3]/panels)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    for (plant,seed) in ((:mixed,20270101),(:base,20270102))
        println(plant, " ", JumpBudget.study(:budget,seed;plant))
    end
end
