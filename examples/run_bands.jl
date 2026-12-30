# Experimental split conformal bands for a *complete run* of rolling forecasts.
# Each record must be an independent unit. Do not segment one time series
# into nominally independent records. See docs/src/grouped.md.
module RunBands
using NonlinearIdentification, LinearAlgebra, Random

# Within one run, preserve target order and maximize over output channels.
# A failed path is unusable as a whole, including for the pointwise comparison.
function target_scores(selection,d)
    m = selection.model
    rows = (m.warmup+m.horizon):length(d)
    isempty(rows) && throw(ArgumentError("no eligible target in run"))
    prediction = predict(m,d;limit=selection.limit)
    if prediction.status !== :ok || !all(prediction.valid[rows])
        return fill(Inf,length(rows))
    end
    e = Float64.(prediction.values[:,rows]) .- Float64.(d.y[:,rows])
    peaks = vec(maximum(abs,e ./ selection.scales;dims=1))
    all(isfinite,peaks) ? peaks : fill(Inf,length(rows))
end

score(selection,d) = maximum(target_scores(selection,d))

"""
Select a direct predictor exclusively on training runs. Freeze its scaling,
output scales and failure policy. Use one maximum normalized error per
independent, equal-length calibration run. The rank includes the test run.
Set the level, experimental protocol and scales before collecting scores.
With `pointwise=true`, also rank each target separately across the same
runs. These radii do not provide simultaneous coverage across time.
"""
function calibrate(candidates,training,calibration;level=9//10,pointwise::Bool=false,kwargs...)
    train,cal = collect(training),collect(calibration)
    isempty(cal) && throw(ArgumentError("need independent calibration runs"))
    ids = [d.id for d in vcat(train,cal)]
    allunique(ids) || throw(ArgumentError("training and calibration IDs must be unique"))
    0 < level < 1 || throw(ArgumentError("level must lie strictly between 0 and 1"))
    n = length(first(cal))
    all(d -> length(d)==n,cal) || throw(ArgumentError("use equal-length calibration runs"))
    k = ceil(Int,(length(cal)+1)*level)
    k <= length(cal) || throw(ArgumentError("too few independent runs for a finite band"))
    selection = compare_direct(candidates,train;kwargs...)
    isnothing(selection.model) && throw(ArgumentError("no successful training fit"))
    paths = pointwise ? [target_scores(selection,d) for d in cal] : nothing
    scores = pointwise ? maximum.(paths) : [score(selection,d) for d in cal]
    radius = sort(scores)[k]
    widths = radius .* selection.scales
    all(isfinite,widths) || throw(ArgumentError("no finite band, too many failed forecasts"))
    band = (;selection,level,rank=k,scores,radius,widths,ids,n)
    pointwise || return band
    # Each column is one calibration unit. Never pool dependent targets.
    point_radii = [sort([p[t] for p in paths])[k] for t in eachindex(first(paths))]
    (;band...,point_radii)
end

function check_new(b,d)
    d.id in b.ids && throw(ArgumentError("supply a fresh trial"))
    nothing
end

"""Score every eligible target of a fresh run, counting failures as misses."""
function assess(b,d)
    check_new(b,d)
    length(d) == b.n || throw(ArgumentError("different assessment run length"))
    path = target_scores(b.selection,d)
    s = maximum(path)
    result = (;id=d.id,score=s,covered=s <= b.radius,failed=!isfinite(s))
    hasproperty(b,:point_radii) || return result
    (;result...,simultaneous_hits=path .<= b.radius,point_hits=path .<= b.point_radii)
end

"""Forecast a single point within the calibrated run using only its past."""
function interval(b,d;origin=length(d))
    check_new(b,d)
    origin <= b.n-b.selection.horizon || throw(ArgumentError("target beyond calibrated run"))
    p = forecast(b.selection.model,d;origin,limit=b.selection.limit)
    lower,upper = p.values .- b.widths,p.values .+ b.widths
    result = (;p...,lower,upper)
    hasproperty(b,:point_radii) || return result
    i = p.target - b.selection.model.warmup - b.selection.horizon + 1
    half = b.point_radii[i] .* b.selection.scales
    (;result...,point_lower=p.values .- half,point_upper=p.values .+ half)
end

function unit(rng,i;shift=0.)
    n = 64
    gain = 0.6 + shift + 0.12randn(rng)
    u = randn(rng,n)
    e = randn(rng,n)
    for k in 2:n
        e[k] = 0.8e[k-1] + 0.6e[k]
    end
    x = u[1:end-2]
    y = [0.;0.;gain .* x .+ 0.05 .* x.^2] + 0.1 .* e
    Experiment(y,u,0.1;id=i,yunits=["V"])
end

function study(;draws=600,seed=217)
    rng = MersenneTwister(seed)
    candidates = (linear=NARX([constant(),U(1)]),
                  quadratic=NARX([constant(),U(1),U(1)^2]))
    matched = shifted = linear = 0
    ranks = zeros(Int,40)
    widths = Float64[]
    for _ in 1:draws
        train = [unit(rng,i) for i in 1:8]
        cal = [unit(rng,i) for i in 9:47]
        b = calibrate(candidates,train,cal;horizon=2,margin=0.01,
                      preprocess=:standardize,level=9//10)
        @assert b.rank == 36
        linear += b.selection.chosen == :linear
        push!(widths,only(b.widths))
        fresh = assess(b,unit(rng,48))
        rank = 1 + count(<(fresh.score),b.scores)
        @assert fresh.covered == (rank <= b.rank)
        ranks[rank] += 1
        matched += fresh.covered
        shifted += assess(b,unit(rng,49;shift=0.25)).covered
    end
    (;seed,draws,linear,matched,shifted,mean_halfwidth=sum(widths)/draws,ranks)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    RunBands.BLAS.set_num_threads(1)
    println(RunBands.study())
    println(RunBands.study(;draws=6000,seed=218))
end
