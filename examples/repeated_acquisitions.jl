# Two distinct coverage events: every point of a run, and all points at once.
if !isdefined(@__MODULE__, :FeedbackBands)
    include("feedback_bands.jl")
end
if !isdefined(@__MODULE__, :UnitBands)
    include("unit_bands.jl")
end

module RepeatedAcquisitions
using ..FeedbackBands, ..UnitBands, ..RunBands

function sample(state,i,n)
    gain = 0.7 + 0.18 * FeedbackBands.draw!(state)
    "unit-$i" => [FeedbackBands.unit(state,"$i-$j",0.4;gain) for j in 1:n]
end

# Exact limit of perfect replication. Each position pair is equally likely.
function exact()
    unique_hits = pooled_hits = 0
    for test in 1:20, repeated in 1:20
        repeated == test && continue
        scores = filter(!=(test),1:20)
        unique_hits += test <= scores[18]
        pooled_hits += test <= sort(vcat(scores,fill(repeated,19)))[36]
    end
    unique_hits,pooled_hits
end

function study(;panels=512)
    state = Ref(UInt64(20261217))
    hits = zeros(Int,2,4)
    widths = zeros(4)
    quadratic = 0
    checksum = UInt64(0)
    for _ in 1:panels
        train = [sample(state,i,2) for i in 1:6]
        # Hold 16 additional runs aside for the imbalance diagnostic only.
        heavy = sample(state,7,20)
        cal = [sample(state,i,4) for i in 8:25]
        pushfirst!(cal,first(heavy)=>last(heavy)[1:4])
        fresh = sample(state,26,4)
        b = UnitBands.calibrate(FeedbackBands.OPTIONS,train,cal;FeedbackBands.SETTINGS...)
        data = [d for (_,runs) in train for d in runs]
        choice = FeedbackBands.check_folds(b.selection,data)
        quadratic += choice
        checksum = UInt64(131)*checksum + UInt64(choice)
        result = UnitBands.assess(b,fresh)
        extra = [RunBands.score(b.selection,d) for d in last(heavy)[5:end]]
        uneven = vcat(b.run_scores[:,1],extra,b.run_scores[1,2:end])
        radii = [sort(b.run_scores[1,:])[18],b.radius,
                 sort(vec(b.run_scores))[70],sort(uneven)[36]]
        @assert all(isfinite,radii)
        widths .+= radii
        for (i,s) in enumerate((first(result.scores),result.score)), j in 1:4
            covered = s <= radii[j]
            hits[i,j] += covered
            checksum = UInt64(131)*checksum + UInt64(covered)
        end
    end
    (;panels,quadratic,hits,widths=widths/panels,checksum)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    println(RepeatedAcquisitions.exact())
    println(RepeatedAcquisitions.study())
end
