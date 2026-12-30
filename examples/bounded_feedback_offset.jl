# Synthetic direct forecasts under command recording errors.
if !isdefined(@__MODULE__, :FeedbackSelection)
    include("feedback_selection.jl")
end

module BoundedFeedback
using NonlinearIdentification
using ..FeedbackSelection, ..SharedFeedbackQR, ..FeedbackBands

const BOUNDS = (0.1,0.5,2.0)

# Require the raw 18-column subset used by FeedbackSelection. Direct
# equation terms have target-relative lags even though indices are local.
function command_terms(m,age)
    m.horizon == 3 && m.warmup == 8 && isnothing(m.scaling) &&
        length(m.model.unames) == length(m.model.ynames) == 1 && age in 0:7 ||
        throw(ArgumentError("expected an unscaled, single-channel delayed model"))
    eq = only(m.model.equations)
    allowed = [constant(),Y(3+age),U.(3:10)...,(U.(3:10).^2)...]
    allunique(eq.selected) && length(eq.selected) == length(eq.terms) == length(eq.coefficients) ||
        throw(ArgumentError("invalid selection"))
    a = zeros(18)
    for (i,t,b) in zip(eq.selected,eq.terms,eq.coefficients)
        1 <= i <= 18 && t == allowed[i] && isfinite(b) ||
            throw(ArgumentError("unsupported term or subset order"))
        a[i] = b
    end
    (;linear=Tuple(a[3:10]),square=Tuple(a[11:18]))
end

# The command perturbation at lag i changes the forecast by l[i]*b + q[i]*b^2.
struct Response
    value::Float64
    linear::NTuple{8,Float64}
    square::NTuple{8,Float64}
end

function response(m,terms,y,u,d,age)
    value = FeedbackSelection.issue(m,y,u,d,age)
    slope = ntuple(i -> terms.linear[i]+2*terms.square[i]*u[d+age+1-i],8)
    Response(value,slope,terms.square)
end

vertex(l,q,B) = iszero(q) ? 0. : clamp(-l/(2*q),-B,B)
function limits(c,l,q,B,center=0.)
    isfinite(B) && B >= 0 || throw(ArgumentError("invalid error bound"))
    f(x) = c+x*(l+x*q)
    left,right = center-B,center+B
    a,b = minmax(f(left),f(right))
    if !iszero(q)
        x = -l/(2*q)
        if left < x < right
            v = f(x)
            a,b = min(a,v),max(b,v)
        end
    end
    isfinite(a) && isfinite(b) || throw(ArgumentError("nonfinite prediction range"))
    a,b
end

function forecast_range(r::Response,B;varying=false)
    if !varying
        return limits(r.value,sum(r.linear),sum(r.square),B)
    end
    lo = hi = r.value
    for (l,q) in zip(r.linear,r.square)
        a,b = limits(0.,l,q,B)
        lo += a
        hi += b
    end
    isfinite(lo) && isfinite(hi) || throw(ArgumentError("nonfinite prediction range"))
    lo,hi
end

# Minimum radius needed to cover a target with the union of corrected
# forecasts for every logged bias. For a convex quadratic the largest
# sliding minimum is at a boundary and the smallest sliding maximum is
# nearest the vertex. Concavity reverses those roles.
function union_scores(r,target,B)
    l,q = sum(r.linear),sum(r.square)
    function need(shift)
        lo,hi = limits(r.value,l,q,B,shift)
        max(lo-target,target-hi,0.)
    end
    grid = max(need(-B),need(0.),need(B))
    grid,max(grid,need(vertex(l,q,B)))
end

function scores(models,terms,record,offset)
    y,commands = record
    u = commands .+ offset
    # Columns are nominal, common, varying, three-shift union and continuous union.
    peaks = zeros(3,5)
    for d in (32,64,112), age in 0:7
        r = response(models[age+1],terms[age+1],y,u,d,age)
        target = y[d+age+3]
        for (i,B) in enumerate(BOUNDS)
            lo,hi = forecast_range(r,B)
            a,b = forecast_range(r,B;varying=true)
            grid,continuous = union_scores(r,target,B)
            errors = (abs(r.value-target),max(hi-target,target-lo),
                      max(b-target,target-a),grid,continuous)
            for j in eachindex(errors)
                peaks[i,j] = max(peaks[i,j],errors[j])
            end
        end
    end
    peaks
end

function calibrate(models,terms,records,offset)
    length(records) == 19 || throw(ArgumentError("need 19 independent calibration units"))
    values = Array{Float64}(undef,19,3,3)
    for (i,record) in enumerate(records)
        values[i,:,:] .= scores(models,terms,record,offset)[:,1:3]
    end
    sort!(values;dims=1)[18,:,:]
end

function simulate(rng,mode)
    gain = 0.30+0.06*FeedbackBands.draw!(rng)
    y,u = SharedFeedbackQR.feedback_record(rng,128,gain;mixed=mode === :mixed)
    mode === :difference && (y = diff(vcat(0.,y)))
    y,u
end

function study(mode;panels=512,seed=mode === :mixed ? 20261226 : 20261225)
    mode in (:base,:shift,:difference,:mixed) || throw(ArgumentError("unknown scenario"))
    offset = mode === :shift ? 2. : 0.
    rng = Ref(UInt64(seed))
    hits,widths = zeros(Int,3,7),zeros(3,3)
    misses = Tuple{Int,Float64}[]
    for panel in 1:panels
        records = [simulate(rng,mode) for _ in 1:24]
        models = FeedbackSelection.train(records[1:4],offset)
        terms = [command_terms(models[i],i-1) for i in 1:8]
        radii = calibrate(models,terms,records[5:23],offset)
        test = scores(models,terms,records[24],offset)
        widths .+= 2 .* radii
        for (i,B) in enumerate(BOUNDS)
            clean,common,varying = radii[i,:]
            e,s,v,g,h = test[i,:]
            @assert e <= s+1e-12 && s <= v+1e-12 && g <= h <= e+1e-12
            hits[i,:] .+= (e<=clean,s<=clean,s<=common,g<=clean,h<=clean,
                           v<=common,v<=varying)
            g <= clean < h && push!(misses,(panel,B))
        end
    end
    (;hits,widths=widths/panels,misses)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    for mode in (:base,:shift,:difference,:mixed)
        println(mode," ",BoundedFeedback.study(mode))
    end
end
