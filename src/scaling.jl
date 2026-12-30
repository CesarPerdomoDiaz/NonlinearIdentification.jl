"""
    ChannelScaling

Training-only channel means and population standard deviations from
[`fit_scaling`](@ref). A constant channel has scale exactly one. So has a channel
whose whole range is at most 9.1e-13 of its largest value, or 9.5e-7 if any
training record is in Float32 and 7.8e-3 if one is in Float16. Rounding and a real signal look the same there.
The variation is ignored either way, and the fit carries the warning
`:variation_ignored`. If it is real, subtract the known offset before converting
or storing the records. Fitting without standardizing can also keep it, but not for
an input that `:rank_deficient` then calls dependent on the intercept, as is usual
in Float32.

Only the size of the range is checked, so not all rounding is recognized. The last
digit of a raw value exceeds the limit if a subtraction leaves less than about
1/5000 of that value, or 1/10 in Float32. So 298.15 K minus 273.15 is recognized in
Float64 but not in Float32. Numbers logged in Float32 and stored as Float64 are not
recognized either. What is left is standardized like a signal, so round such a
channel first.

Standardized records are in Float64 and remember the precision and the level that
the signals had, so that fits do not take the rounding of a record for a signal.
The transform itself does not record the training precision. In later records a channel
of scale one is therefore set to exactly zero if it is within 9.5e-7 of its center,
relative to that center, also in Float64, or within 7.8e-3 if it was recorded in Float16. A record of another
type that was trained together with one in Float16 keeps a movement between these limits, although the warning comes. [`unstandardize`](@ref) returns the
center there. Larger shifts are kept in full.
Channel order, units and sample period describe the physical record. All
calculations use Float64. Holds the fields `Ts`, `ynames`, `unames`, `yunits`,
`uunits`, `ycenter`, `ucenter`, `yscale` and `uscale`, with one entry per channel
in each list. A standardized output is `(y - ycenter) / yscale`.
"""
struct ChannelScaling
    Ts::Float64
    ynames::Vector{String}
    unames::Vector{String}
    yunits::Vector{String}
    uunits::Vector{String}
    ycenter::Vector{Float64}
    ucenter::Vector{Float64}
    yscale::Vector{Float64}
    uscale::Vector{Float64}
end

# Eight units in the last place in Float32. A Float64 value may come from
# arithmetic at a larger level, such as kelvin minus 273.15. A few instruments,
# such as frequency counters, do resolve such a spread, so the fit reports it.
_constant_spread(spacing,size) = (spacing > eps() ? 8.0 : 4096.0)*spacing*size

# Return the center, the scale and whether a nonzero spread was ignored.
function _moments(ds,field,i)
    channels = [view(getfield(d,field),i,:) for d in ds]
    lo = Float64(minimum(minimum,channels))
    hi = Float64(maximum(maximum,channels))
    # A setpoint that only rounding has moved is constant. Dividing by such a
    # spread would turn the last bit into a regressor of unit variance.
    # The coarsest record sets what rounding can do.
    spacing = maximum(d -> getfield(d.origin,field)[i],ds)
    hi-lo <= _constant_spread(spacing,max(abs(lo),abs(hi))) && return (_midrange(lo,hi),1.0,hi>lo)
    # First remove a common offset. Normalize before summing or squaring.
    mid = _midrange(lo,hi)
    peak = max(hi-mid,mid-lo)
    n = sum(length,channels)
    mu = sum(sum(x -> (Float64(x)-mid)/peak, c) for c in channels)/n
    center = muladd(mu,peak,mid)
    ss = sum(sum(x -> abs2((Float64(x)-mid)/peak - mu), c) for c in channels)
    scale = peak*sqrt(ss/n)
    isfinite(center) && isfinite(scale) && scale > 0 ||
        throw(EstimationError(:overflow,"channel spread cannot be represented in Float64"))
    # Exactly one marks a constant, unless there is no offset to round.
    center,(scale == 1 && !iszero(center) ? nextfloat(1.0) : scale),false
end

"""
    fit_scaling(training)

Learn one affine transform per measured channel from training records only.
Each sample has equal weight. Apply it with [`standardize`](@ref).
For direct model comparison use `preprocess=:standardize` in
[`compare_direct`](@ref) to re-estimate it inside each training fold.
Those fits collect the warning `:variation_ignored`. This function logs it with
the channel names instead, see [`ChannelScaling`](@ref).
"""
function fit_scaling(training)
    s,ignored = _channel_scaling(_records(training))
    isempty(ignored) || @warn _ignored_note(ignored)
    s
end
function _channel_scaling(ds)
    d = first(ds)
    stats(f) = [_moments(ds,f,i) for i in axes(getfield(d,f),1)]
    y,u = stats(:y),stats(:u)
    s = ChannelScaling(d.Ts,copy(d.ynames),copy(d.unames),copy(d.yunits),copy(d.uunits),
                       first.(y),first.(u),getindex.(y,2),getindex.(u,2))
    s,[d.ynames[last.(y)];d.unames[last.(u)]]
end
_ignored_note(names) = "standardizing ignored the variation of channel " *
    join(repr.(names),", ") * ", too small next to its level. Subtract the known offset " *
    "before converting or storing the records."

_zunit(s) = "standardized(" * s * ")"
_is_zunit(s) = startswith(s,"standardized(")

# Lazy access keeps a rolling forecast independent of unused future samples. `still` is what rounding can move a constant by.
struct _ZSignal{A<:AbstractMatrix} <: AbstractMatrix{Float64}
    data::A
    center::Vector{Float64}
    scale::Vector{Float64}
    still::Vector{Float64}
end
Base.size(a::_ZSignal) = size(a.data)
@inline function Base.getindex(a::_ZSignal,i::Int,k::Int)
    x, mu, sigma = Float64(a.data[i,k]), a.center[i], a.scale[i]
    delta = x-mu
    # Scale one marks a constant. Its rounding is zero, not a small signal that a function could turn into a large one.
    sigma == 1 && abs(delta) <= a.still[i] && return 0.0
    isfinite(delta) ? delta/sigma : x/sigma - mu/sigma
end
# The precision of the recorded channels, or of an array. A Float64 record may have been trained together with a Float32 one.
_spacings(d::Experiment) = (d.origin.y,d.origin.u)
_array_spacing(x) = (T = nonmissingtype(eltype(x)); fill(isconcretetype(T) && T <: AbstractFloat ? Float64(eps(T)) : eps(),size(x,1)))
_constant_spreads(center,spacing) = [_constant_spread(max(v,Float64(eps(Float32))),abs(c)) for (c,v) in zip(center,spacing)]
_zsignals(::Nothing,y,u,spacings) = (y,u)
function _zsignals(s::ChannelScaling,y,u,spacings)
    _check_scaling(s)
    (_ZSignal(y,s.ycenter,s.yscale,_constant_spreads(s.ycenter,first(spacings))),_ZSignal(u,s.ucenter,s.uscale,_constant_spreads(s.ucenter,last(spacings))))
end

function _scaled_record(d,y,u,yunits,uunits,origin)
    all(isfinite,y) && all(isfinite,u) ||
        throw(EstimationError(:overflow,"nonfinite transformation"))
    _experiment(y,u,d.Ts;id=d.id,ynames=d.ynames,unames=d.unames,yunits,uunits,
                timestamps=d.timestamps,availability=d.availability,atol=d.atol,origin)
end

# The rounding of a record stays what it was relative to the level that a scaling removes.
_scaled_level(old,center,scale) = [(abs(m)+_level(old,i))/s for (i,(m,s)) in enumerate(zip(center,scale))]
_scaled_origin(s,o) = _Origin(o.y,o.u,_scaled_level(o.ylevel,s.ycenter,s.yscale),_scaled_level(o.ulevel,s.ucenter,s.uscale),
                              isempty(o.yfloor) ? o.yfloor : o.yfloor./s.yscale,isempty(o.ufloor) ? o.ufloor : o.ufloor./s.uscale,
                              isempty(o.ysmall) ? o.ysmall : o.ysmall./s.yscale,isempty(o.usmall) ? o.usmall : o.usmall./s.uscale,o.start)
# The way back rounds in Float64 at the size of the center, twice. For a number far below it that is much.
_back_level(center,spacing) = all(iszero,center) ? Float64[] : 2 .*abs.(center).*eps()./spacing

"""
    standardize(s::ChannelScaling, d::Experiment)

Apply training statistics without updating them. Keep timestamps, names and
input availability. The resulting tagged units prevent accidental raw scoring.
"""
function standardize(s::ChannelScaling,d::Experiment)
    _checklayout(s,d)
    y,u = _zsignals(s,d.y,d.u,_spacings(d))
    _scaled_record(d,Matrix(y),Matrix(u),_zunit.(d.yunits),_zunit.(d.uunits),_scaled_origin(s,d.origin))
end

function _check_scaled(s,m)
    s.Ts == m.Ts && s.ynames == m.ynames && s.unames == m.unames &&
        _zunit.(s.yunits) == m.yunits && _zunit.(s.uunits) == m.uunits ||
        throw(ArgumentError("channel scaling does not match model or record"))
    _check_scaling(s)
end

# Public transforms and fitted direct models both hold mutable vectors.
# Validate the statistics once per call, without reading unused observations.
function _check_scaling(s)
    for (names,center,scale) in ((s.ynames,s.ycenter,s.yscale),(s.unames,s.ucenter,s.uscale))
        length(names)==length(center)==length(scale) && all(isfinite,center) &&
            all(v -> isfinite(v) && v>0,scale) || throw(ArgumentError("invalid channel scaling"))
    end
end

"""
    unstandardize(s::ChannelScaling, d::Experiment)

Recover physical channels from a standardized record with the same scaling.
A channel of scale one that [`standardize`](@ref) set to zero returns its center.
Use the exact original statistics. Unit tags cannot verify their provenance.
"""
function unstandardize(s::ChannelScaling,d::Experiment)
    _check_scaled(s,d)
    _scaled_record(d,muladd.(d.y,s.yscale,s.ycenter),muladd.(d.u,s.uscale,s.ucenter),
                   s.yunits,s.uunits,_Origin(d.origin.y,d.origin.u,_back_level(s.ycenter,d.origin.y),_back_level(s.ucenter,d.origin.u),
                                       isempty(d.origin.yfloor) ? d.origin.yfloor : d.origin.yfloor.*s.yscale,
                                       isempty(d.origin.ufloor) ? d.origin.ufloor : d.origin.ufloor.*s.uscale,
                                       isempty(d.origin.ysmall) ? d.origin.ysmall : d.origin.ysmall.*s.yscale,
                                       isempty(d.origin.usmall) ? d.origin.usmall : d.origin.usmall.*s.uscale,d.origin.start))
end

"""
    unstandardize(s::ChannelScaling, p::Prediction)

Return a prediction in physical units if its model was fitted on records from
[`standardize`](@ref) with the same scaling. Samples without a prediction stay
`NaN`. Direct models with `preprocess=:standardize` already predict in physical units.

```jldoctest
julia> using NonlinearIdentification

julia> u = sin.(1:60); y = [300.0; 300 .+ 5 .* u[1:59]];

julia> d = Experiment(y,u,1.0; ynames=["T"], yunits=["K"]);

julia> s = fit_scaling(d); m = fit(NARX([constant(), U(1)]),standardize(s,d));

julia> p = unstandardize(s,predict(m,standardize(s,d)));

julia> p.values[1,2:end] ≈ y[2:end], p.yunits
(true, ["K"])
```
"""
function unstandardize(s::ChannelScaling,p::Prediction)
    s.ynames == p.ynames && _zunit.(s.yunits) == p.yunits ||
        throw(ArgumentError("channel scaling does not match the prediction"))
    _check_scaling(s)
    values = muladd.(Float64.(p.values),s.yscale,s.ycenter)
    all(isfinite.(values) .| .!isfinite.(p.values)) ||
        throw(EstimationError(:overflow,"nonfinite transformation"))
    rest = (getfield(p,f) for f in fieldnames(Prediction)[12:end])
    Prediction(values,p.valid,p.initialization,p.status,p.first_invalid,p.failed_step,p.horizon,
               p.timestamps,p.ynames,copy(s.yunits),p.availability,rest...)
end

function _prepare(ds,preprocess)
    preprocess === :none && return ds,nothing,String[]
    preprocess === :standardize || throw(ArgumentError("use preprocess=:none or :standardize"))
    s,ignored = _channel_scaling(ds)
    [standardize(s,d) for d in ds],s,ignored
end
