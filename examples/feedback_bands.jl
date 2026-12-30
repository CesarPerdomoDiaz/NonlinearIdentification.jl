# Rolling direct prediction under saturated feedback. Synthetic data only.
if !isdefined(@__MODULE__, :RunBands)
    include("run_bands.jl")
end

module FeedbackBands
using NonlinearIdentification, LinearAlgebra
using ..RunBands

# SplitMix64 for repeatable cross-language inputs. Separate from package RNGs.
function draw!(state)
    state[] += 0x9e3779b97f4a7c15
    z = state[]
    z = xor(z,z >> 30) * 0xbf58476d1ce4e5b9
    z = xor(z,z >> 27) * 0x94d049bb133111eb
    Float64(xor(z,z >> 31) >> 11) * 2.0^(-52) - 1
end

function unit(state,id,g;gain=0.7 + 0.18 * draw!(state))
    refs = [1.4 * draw!(state) for _ in 1:16]
    x = e = 0.0
    y,u = zeros(64),zeros(64)
    for k in 1:64
        e = 0.8*e + 0.08 * draw!(state)
        y[k] = x + e
        u[k] = clamp(refs[cld(k,4)] - g*y[k],-1.,1.)
        x = 0.72*x + gain*u[k] + 0.17*u[k]^2
    end
    Experiment(y[17:end],u[17:end],1.;id)
end

const OPTIONS = (linear=NARX([constant(),Y(1),Y(2),U(1),U(2)]),
                 quadratic=NARX([constant(),Y(1),Y(2),U(1),U(2),U(1)^2]))
const SETTINGS = (;horizon=2,preprocess=:standardize,margin=0.005)

# Check which samples supplied the transform, even though including an
# intercept makes predictions invariant to some scaling errors.
function check_folds(selection,runs)
    isnothing(selection.model) && error("no fit")
    for candidate in selection.history, fold in candidate.folds
        isfinite(fold.loss) || error("failed validation fold")
        training = filter(d -> d.id in fold.train_ids,runs)
        s = fit_scaling(training)
        for key in (:ycenter,:ucenter,:yscale,:uscale)
            @assert getproperty(s,key) == getproperty(fold.scaling,key)
        end
    end
    selection.chosen === :quadratic
end

function stream_error(selection,runs)
    s = selection.model.scaling
    state = OnlineQR(OPTIONS[selection.chosen],standardize(s,first(runs));horizon=2)
    for d in runs
        push!(state,standardize(s,d))
    end
    @assert state.nrows == 45 * length(runs)
    online = only(fit(state).model.equations).coefficients
    batch = only(selection.model.model.equations).coefficients
    maximum(abs,online - batch)
end

function study(io=nothing;panels=512)
    state = Ref(UInt64(20261215))
    groups = repeat(1:3;inner=3)
    quadratic = changes = unstable = 0
    complete,targets = zeros(Int,2,2),zeros(Int,2,2)
    widths,clipped = zeros(2),zeros(Int,2)
    maxdiff = 0.0
    checksum = UInt64(0)
    for _ in 1:panels
        train = [unit(state,i,0.4) for i in 1:9]
        cal = [unit(state,i,0.4) for i in 10:28]
        band = RunBands.calibrate(OPTIONS,train,cal;groups,pointwise=true,SETTINGS...)
        @assert band.rank == 18 && length(band.point_radii) == 45
        maxdiff = max(maxdiff,stream_error(band.selection,train))
        flags = Bool[check_folds(band.selection,train)]
        for drop in 1:3
            keep = groups .!= drop
            cv = compare_direct(OPTIONS,train[keep];groups=groups[keep],SETTINGS...)
            push!(flags,check_folds(cv,train[keep]))
        end
        quadratic += first(flags)
        changes += count(!=(first(flags)),flags)
        unstable += !allequal(flags)
        widths[1] += band.radius
        widths[2] += sum(band.point_radii)/45
        for (i,g) in enumerate((0.4,1.4))
            d = unit(state,28+i,g)
            clipped[i] += count(x->abs(x)==1,d.u)
            a = RunBands.assess(band,d)
            @assert a.covered == all(a.simultaneous_hits)
            for (j,hits) in enumerate((a.simultaneous_hits,a.point_hits))
                complete[i,j] += all(hits)
                targets[i,j] += count(hits)
                append!(flags,hits)
            end
        end
        for bit in flags
            checksum = checksum * UInt64(131) + UInt64(bit)
        end
        isnothing(io) || println(io,join(Int.(flags)))
    end
    (;panels,quadratic,changes,unstable,complete,targets,clipped,
      widths=widths/panels,maxdiff,checksum)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    FeedbackBands.BLAS.set_num_threads(1)
    result = isempty(ARGS) ? FeedbackBands.study() : open(FeedbackBands.study,only(ARGS),"w")
    println(result)
end
