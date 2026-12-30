# A ring with a scratch slot. k == size(buffer,2) denotes the incoming sample.
struct _LagWindow <: AbstractMatrix{Float64}
    data::Matrix{Float64}
    slot::Int
end
Base.size(a::_LagWindow) = size(a.data)
@inline Base.getindex(a::_LagWindow,i::Int,k::Int) =
    a.data[i,mod1(a.slot+k,size(a.data,2))]

"""
    OnlineQR(spec::NARX, template::Experiment; forgetting=1, horizon=nothing,
             on_gap=:error, atol=template.atol, max_bytes=512*1024^2)

Start an empty Float64 estimator using only the channel layout of `template`.
Accumulate deterministic regressors by Givens rotations of the augmented
matrix. The design factor retains rounding corrections in the unused
lower triangle. Each eligible row multiplies the weight of all previous rows by
`forgetting` in (0,1]. Warm-up samples do not age the estimate.
With `forgetting=λ` below 1 an input that stops moving loses its information in the
same way, and the rounding of new rows can then change its coefficient. A snapshot
estimates this error. It warns `:ill_conditioned` if a coefficient may be off by more than
a hundredth of itself and its effect, at the largest value of the term, by more than a
hundredth of the standard deviation of the output. An input at exactly zero is dropped after
about `460/log(1/λ)` rows. Its coefficient is then 0, with `:rank_deficient`, until it moves
again. Do not rely on the gain of an input that has stopped, with or without a warning.
Under feedback, stop updating once the response to a setpoint move has settled: with sensor noise the fit then turns to the
relation that the controller imposes, without a warning.

Call `push!` for samples or whole trials and `fit(state)` for a
snapshot. Use `fit(state, subset::NARX, solver=LeastSquares())` to fit
a subset of each equation in the requested term order. Specify lags as
at construction, before any direct shift. Each subset must have the
same effective warmup and use the same basis functions. All subsets
inherit the same data, history resets, transforms and weights.
For repeated snapshots see [`OnlineSubset`](@ref).
With a positive `horizon`, the snapshot is a direct model.
`max_bytes` bounds numeric history, triangular buffers and scratch rows.
Storage is independent of sample count and quadratic in dictionary size.
Keep one writer per state. Overlapping updates or resets, or a write
overlapping a snapshot, raise `ArgumentError` without waiting. Concurrent
readers may take snapshots between writes.
The rank is decided as in a batch fit, at the precision in which the samples came. One sample
in Float32 is enough for its channel. The arithmetic is Float64 in any case. Each function is
called again for every sample, twice for a function of one signal and 8 times or more for several, with the values next to that of the sample, to
learn what rounding does to it. That can take most of the time of an update.
For raw samples with timestamps the grid has period `template.Ts` and
absolute tolerance `atol` in seconds. By default any discontinuity fails.
With `on_gap=:reset`, a forward jump larger than 1.5 periods starts a new
history and increments `state.gaps`. No updates or decay are imputed.
"""
mutable struct OnlineQR
    # Keep timestamp checks and model construction concretely typed.
    layout::@NamedTuple{Ts::Float64, ynames::Vector{String}, unames::Vector{String},
                        yunits::Vector{String}, uunits::Vector{String}, availability::Vector{Symbol}}
    spec::NARX
    warmup::Int
    horizon::Union{Nothing,Int}
    forgetting::Float64
    y::Matrix{Float64}
    u::Matrix{Float64}
    factors::Vector{Matrix{Float64}}
    scratch::Vector{Matrix{Float64}}
    rows::Vector{Vector{Float64}} # one row and its corrections, see _insert_row!
    largest::Vector{Vector{Float64}} # largest value of each term so far, empty without forgetting
    next_largest::Vector{Vector{Float64}}
    center::Vector{Float64} # weighted mean of each target, empty without forgetting
    spread::Vector{Float64} # weighted sum of squares about it
    weight::Float64 # sum of the weights
    slot::Int
    seen::Int
    nrows::Int
    on_gap::Symbol
    atol::Float64
    t0::Float64
    last_time::Union{Nothing,Float64}
    gaps::Int
    origin::_Origin # the coarsest numbers, largest levels and smallest steps so far in each channel
    rounding::Vector{Vector{Float64}} # what rounding of the samples does to each term, see _RecordRounding
    arrived::Vector{Vector{Float64}} # the same for the incoming row
    arrival::_Origin # the same with the incoming sample
    sources::Vector{Vector{Vector{Tuple{Symbol,Int}}}} # channels in the functions of each term, and all at once
    hidden::Vector{Vector{Vector{Float64}}} # as `rounding`, but the zeros of one of them hide small numbers
    arrived_hidden::Vector{Vector{Vector{Float64}}}
    shown::NTuple{2,Vector{Bool}} # which outputs and inputs have shown small numbers, with the incoming sample
    digits::NTuple{2,Matrix{Int}} # digits in use in each output and input so far, see _count_digits!
    next_digits::NTuple{2,Matrix{Int}}
    tracked::Bool # is there more than zero in it?
    @atomic access::Int # -1 for a writer, otherwise the number of readers
end

function OnlineQR(spec::NARX,d::Experiment;forgetting::Real=1.,horizon=nothing,
                  on_gap=:error,atol=d.atol,max_bytes=512*1024^2)
    0 < Float64(forgetting) <= 1 || throw(ArgumentError("forgetting must be in (0,1]"))
    on_gap in (:error,:reset) || throw(ArgumentError("choose on_gap=:error or :reset"))
    !(atol isa Bool) && _record_finite(atol) && 0 <= Float64(atol) < d.Ts/2 ||
        throw(ArgumentError("time tolerance must be nonnegative and below half a sample"))
    h = isnothing(horizon) ? nothing : _direct_horizon(horizon)
    s = isnothing(h) ? spec : _direct_spec(spec,d,h;check_length=false)
    lists,w = _resolve(s,d)
    !any(isempty,lists) && !any(ts -> any(_noise,ts),lists) ||
        throw(ArgumentError("need nonempty deterministic dictionaries"))
    ny,nu = length(d.ynames),length(d.unames)
    sizes = length.(lists) .+ 1
    # Two numbers per term and two per target.
    tracked,targets = Float64(forgetting) < 1 ? (sizes .- 1,length(sizes)) : (zero(sizes),0)
    sources = [_hiding_sources.(ts) for ts in lists]
    parts(ts) = [zeros(length(v)) for v in ts]
    bytes = 8*((big(w)+1)*(ny+nu) + sum(p -> 2big(p)^2+2p,sizes) + 2sum(tracked) + 2targets + 2sum(sizes .- 1) + 2sum(ts -> sum(length,ts),sources) + 12(ny+nu) + 2) + (ny+nu)
    bytes <= max_bytes || throw(ArgumentError("online state requires $bytes numeric bytes"))
    resolved = NARX(_snapshot.(lists);warmup=w,contemporaneous=s.contemporaneous)
    layout = (;Ts=d.Ts,ynames=copy(d.ynames),unames=copy(d.unames),yunits=copy(d.yunits),
              uunits=copy(d.uunits),availability=copy(d.availability))
    factors = [zeros(p,p) for p in sizes]
    OnlineQR(layout,resolved,w,h,Float64(forgetting),zeros(ny,w+1),zeros(nu,w+1),
             factors,similar.(factors),[zeros(2p) for p in sizes],
             zeros.(tracked),zeros.(tracked),zeros(targets),zeros(targets),0.,0,0,0,
             on_gap,Float64(atol),0.,nothing,0,_no_origin(ny,nu),zeros.(sizes .- 1),zeros.(sizes .- 1),
             _no_origin(ny,nu),sources,parts.(sources),parts.(sources),(zeros(Bool,ny),zeros(Bool,nu)),
             (_no_digits(ny),_no_digits(nu)),(_no_digits(ny),_no_digits(nu)),any(ts -> any(_has_function,ts),lists),0)
end

@noinline _online_conflict() = throw(ArgumentError(
    "online state is busy, serialize updates and resets between snapshots"))

# Even one Julia thread can switch tasks inside a basis callback. Keep
# both the ring scratch slot and the inactive factors exclusive until
# commit. Readers need the active factors for the entire snapshot.
@inline function _online_access(f::F,a::OnlineQR,writing::Bool) where F
    if writing
        (@atomicreplace a.access 0 => -1).success || _online_conflict()
    else
        while true
            n = @atomic a.access
            n < 0 && _online_conflict()
            (@atomicreplace a.access n => (n+1)).success && break
        end
    end
    try
        f()
    finally
        if writing
            @atomic a.access = 0
        else
            @atomic a.access -= 1
        end
    end
end

"""
    reset_history!(state::OnlineQR)

Discard lag history between independent trials, retaining all fitted rows
and their weights. Construct a new state to discard the estimate as well.
"""
function reset_history!(a::OnlineQR)
    _online_access(a,true) do
        a.slot = a.seen = 0
        a.last_time = nothing
        a
    end
end

function _check_arrival(a,t)
    a.seen == 0 && return false
    isnothing(t) == isnothing(a.last_time) ||
        throw(ArgumentError("cannot mix timed and untimed samples within one history"))
    isnothing(t) && return false
    dt = a.layout.Ts
    reason = _grid_discontinuity(a.last_time,t,a.t0+a.seen*dt,dt,a.atol)
    isnothing(reason) && return false
    a.on_gap === :reset && reason === :irregular_step && t-a.last_time > 1.5dt && return true
    throw(ArgumentError("irregular timestamp ($reason), check sample order and reset_history! at known boundaries. " *
        "If the clock only jitters, is rounded or is added up as t += dt, allow that with the keyword atol of OnlineQR, in seconds"))
end

function _receive!(dest,slot,x)
    if x isa Real
        size(dest,1)==1 || throw(DimensionMismatch("expected a sample per channel, got one number for $(size(dest,1))"))
        _record_signal(x) || throw(ArgumentError("sample must be finite without underflow on conversion"))
        dest[1,slot] = x
    elseif isnothing(x)
        size(dest,1)==0 && return
        throw(DimensionMismatch("the input is missing, write push!(state, y, u)"))
    else
        x isa AbstractVector && length(x)==size(dest,1) ||
            throw(DimensionMismatch("expected a sample per channel, got " *
                (x isa AbstractVector ? "$(length(x)) values" : "a $(nameof(typeof(x)))") * " for $(size(dest,1)). push! takes " *
                "one sample or one trial, so go through whole vectors or several trials in a loop"))
        for (i,v) in enumerate(x)
            _record_signal(v) || throw(ArgumentError("samples must be finite real numbers without underflow on conversion"))
            dest[i,slot] = v
        end
    end
    nothing
end

# For an augmented n × n factor, the n(n-1)/2 entries below the diagonal
# hold a correction for each upper triangular *design* entry. Store the low
# part of R[i,j] in R[j+1,i] for i <= j < n. The last column is the response.
# Independent rounding at each insertion can otherwise give even duplicate
# regressors a spurious singular value above the solver's rank cutoff.
@inline function _qr_twosum(a,b)
    s = a+b
    v = s-a
    s,(a-(s-v)) + (b-v)
end

# c*(a+a2) + s*(b+b2) as a value and its correction. The products with the corrections need no more
# than a rounding of their own.
@inline function _rotated(c,a,a2,s,b,b2)
    x,y = c*a,s*b
    hi,err = _qr_twosum(x,y)
    _qr_twosum(hi,fma(c,a,-x) + fma(s,b,-y) + err + c*a2 + s*b2)
end

function _decay_factor!(dest,R,scale)
    isone(scale) && return copyto!(dest,R)
    n = size(R,1)
    for i in 1:n
        for j in i:n-1
            x = R[i,j]
            hi = scale*x
            lo = fma(scale,x,-hi) + scale*R[j+1,i]
            dest[i,j],dest[j+1,i] = _qr_twosum(hi,lo)
        end
        dest[i,n] = scale*R[i,n]
    end
    dest
end

# While an input stays at zero, the entries of its column above the diagonal
# shrink with the square of the factor on the diagonal. At the smallest subnormal
# number they stop, and the next rows would then change the coefficient at random.
# Forget the column long before that, so a fit reports lost rank. Inputs that
# stopped together share rows and are forgotten together. A signal that decays
# without end counts as zero at the same size. The size is absolute: beside one
# fill value in the past, ordinary data would look like zero.
@inline function _forget_idle!(R,row,largest,previous)
    @inbounds for j in eachindex(largest,previous)
        x = abs(row[j])
        top = largest[j] = ifelse(x > previous[j],x,previous[j])
        x <= 1e-100 && _forget_column!(R,row,j,min(1e-100,1e-20top))
    end
end

@noinline function _forget_column!(R,row,j,limit)
    # A column with larger entries is dependent on earlier ones or has not faded yet.
    abs(row[j]) <= limit && all(i -> abs(R[i,j]) < limit,j:-1:1) || return
    row[j] = 0
    for i in 1:j
        R[i,j] = R[j+1,i] = 0
    end
end

# Weighted mean and squares of the targets, after a row has been accepted. A value whose
# square leaves the number range counts with the largest number until it has faded.
@inline function _track_targets!(a,slot)
    before = a.forgetting*a.weight
    a.weight = before+1
    f = inv(a.weight)
    y,center,spread = a.y,a.center,a.spread
    @inbounds for i in eachindex(center,spread)
        d = clamp(y[i,slot]-center[i],-floatmax(Float64),floatmax(Float64))
        center[i] += f*d
        spread[i] = min(a.forgetting*spread[i]+before*f*d*d,floatmax(Float64))
    end
end

# Many lags of an input that rests give equal columns. Each pivot is then the rounding of the one
# before, 1e-16 of it, and after some twenty lags it leaves the range of numbers. Such a pivot is
# nothing beside the rest of its column, and leaving it out changes nothing. A channel in a tiny
# unit has no larger entry in its column.
_is_residue(R,i) = any(k -> abs(R[k,i]) > floatmin(Float64)/eps(Float64),1:i-1)

# strict=false leaves out a rotation that no longer has a normal number to work on,
# and the check for numbers out of range.
#
# The row has n values and then n corrections, zero at first. It passes one rotation for each term
# before a column. Without its corrections every one of them would round it again, and in a large
# state a subset of late columns would lose digits that its own rank decision counts on.
function _insert_row!(R,row,strict=true)
    n = size(R,1)
    size(R,2) == n && length(row) == 2n || throw(DimensionMismatch("online factor and row differ"))
    for i in 1:n
        a,b = R[i,i],row[i]
        iszero(b) && continue
        r = hypot(a,b)
        isfinite(r) || throw(EstimationError(:overflow,"nonfinite online QR norm"))
        if i == n
            R[i,i] = r
            break
        end
        if !iszero(a) && r < floatmin(Float64)
            (!strict || _is_residue(R,i)) && continue
            throw(EstimationError(:underflow,"subnormal online QR pivot, rescale channels"))
        end
        c,s = a/r,b/r
        @inbounds for j in i:n-1
            old,value,carry,rest = R[i,j],row[j],R[j+1,i],row[n+j]
            # Recover both product residuals and the addition residual.
            # Apply the same update to the pivot and all later design columns.
            R[i,j],R[j+1,i] = _rotated(c,old,carry,s,value,rest)
            row[j],row[n+j] = _rotated(c,value,rest,-s,old,carry)
        end
        old,value = R[i,n],row[n]
        R[i,n],row[n] = c*old + s*value,c*value - s*old
    end
    !strict || all(isfinite,R) || throw(EstimationError(:overflow,"nonfinite online QR factor"))
end

# Coefficients of independent columns of a factor. A row can be lighter than another by any
# factor, for example the last rows in which an idle input moved. Rotations keep the digits
# of such a row, a factorization of scaled columns does not. The last rows come first, so
# that a triangular factor stays as it is.
function _triangular_solution(A,z)
    p = size(A,2)
    istriu(A) && return UpperTriangular(view(A,1:p,:)) \ view(z,1:p)
    F,row = zeros(p+1,p+1),zeros(2p+2)
    for i in reverse(axes(A,1))
        row[1:p] .= view(A,i,:)
        row[p+1] = z[i]
        row[p+2:end] .= 0
        _insert_row!(F,row,false)
    end
    UpperTriangular(view(F,1:p,1:p)) \ view(F,1:p,p+1)
end

"""
    push!(state::OnlineQR, y, u=nothing; timestamp=nothing)
    push!(state::OnlineQR, trial::Experiment)

Append one synchronous sample in channel order, or a complete new trial.
A scalar denotes a single channel. With raw samples, call [`reset_history!`](@ref)
at a gap or new trial. An Experiment starts a new history when its first
sample succeeds. If a sample fails, no equation commits it. Earlier successful samples
remain in the state. Use `fit(state, solver)` to extract a detached model.
If a basis function is undefined for a value in the lag history, such as `log` of a negative
input, later samples fail too. Call [`reset_history!`](@ref) then. With timestamps and
`on_gap=:reset` the state starts a new history by itself.
A channel in so small a unit that a rotation has a subnormal norm raises
`EstimationError` with reason `:underflow`. Rescale such a channel before fitting. Many lags
of an input that rests do not raise it.

If supplied, `timestamp` is the acquisition time in seconds and must
be exactly representable in Float64, as for an Experiment. Within a
history, time every sample or none. Duplicates, late arrivals, excessive
jitter and accumulated clock drift always fail. Use `on_gap=:reset` at
construction to restart automatically after missing samples. Whole trials
are already time-checked by Experiment and ingested as an untimed segment.
"""
function Base.push!(a::OnlineQR,y,u=nothing;timestamp=nothing)
    _online_access(a,true) do
        isnothing(timestamp) || (!(timestamp isa Bool) && _record_finite(timestamp) && timestamp == Float64(timestamp)) ||
            throw(ArgumentError("use finite seconds representable in Float64, rebase large clocks"))
        t = isnothing(timestamp) ? nothing : Float64(timestamp)
        _push_online!(a,y,u,t,false)
    end
end

# Base takes any further argument of `push!` as one more sample. A time without its keyword would then
# enter the record as an output.
Base.push!(::OnlineQR,y,u,x,more...;kwargs...) = throw(ArgumentError(
    "push! takes one sample or one trial. Write push!(state, y, u; timestamp=t) for a time, and give several channels as vectors"))

# A lagged value outside the domain of a term makes every later sample fail.
const _STUCK = "\nIf later samples fail too, the value is in the lag history. Call reset_history!(state) to go on."

const _NO_ERRORS = zeros(0,0)
# What rounding does in one row. Raw products have a fixed share instead, unless a number is below the smallest
# normal one. The value of a function is in the row already, so the function is called for its neighbours only. Later
# samples can show that the zeros of a channel hide small numbers, so rows with one are kept in both ways.
function _arriving_rounding!(arrived,hidden,sources,ts,row,sample,k)
    leveled = _leveled(sample)
    for j in eachindex(ts)
        t = ts[j]
        if _has_function(t)
            v = t.kind === :basis ? row[j] : nothing
            arrived[j] = last(_function_spread_of(t,sample,k,v))
            for (i,source) in enumerate(sources[j])
                hidden[j][i] = _has_zero(t,sample,k,source) ? last(_function_spread_of(t,_hiding(sample,source),k,v)) : arrived[j]
            end
        else
            small = _is_small(t,sample,k)
            arrived[j] = !_compound(t) ? _extra_move(t,sample,small ? _floor_of(sample,t) : 0.0) :
                leveled || small ? last(_spread(t,sample,k)) : 0.0
        end
    end
end
_function_spread_of(t,d,k,v) = t.kind === :basis ? _function_spread(t,d,k,v) : _spread(t,d,k)
_hiding(d,source) = _Moving(d.y,d.u,d.e,d.origin,d.ydigits,d.udigits,d.small,source)
_sources(t,inside=false) = t.kind in (:y,:u) ? (inside ? [(t.kind,t.channel)] : Tuple{Symbol,Int}[]) :
    unique!(reduce(vcat,(_sources(a,inside || t.kind === :basis) for a in t.args);init=Tuple{Symbol,Int}[]))
# `u > 0 && v > 0` can change with two zeros at once and with neither alone.
_hiding_sources(t) = (v = _sources(t); length(v) > 1 ? push!(v,_ALL_HIDE) : v)
_value(t,d,k) = _channel(d,t)[1][t.channel,k-t.lag]
# Loops, since a closure would allocate in every sample.
function _is_small(t,d,k)
    t.kind in (:y,:u) && return abs(_value(t,d,k))+_level(_channel(d,t)[3],t.channel) < _floor_of(d,t)
    for a in t.args
        _is_small(a,d,k) && return true
    end
    false
end
function _has_zero(t,d,k,source,inside=false)
    t.kind in (:y,:u) && return inside && (source == _ALL_HIDE || (t.kind,t.channel) == source) && iszero(_value(t,d,k))
    for a in t.args
        _has_zero(a,d,k,source,inside || t.kind === :basis) && return true
    end
    false
end

_no_origin(ny,nu) = _Origin(fill(eps(),ny),fill(eps(),nu),zeros(ny),zeros(nu),zeros(ny),zeros(nu),fill(Inf,ny),fill(Inf,nu))
# What the state knows of its channels together with a sample, in the type in which it came.
function _sample_origin!(a,y,u)
    known,now = a.origin,a.arrival
    copyto!(now.ylevel,known.ylevel)
    copyto!(now.ulevel,known.ulevel)
    _sample_origin!(now.y,now.yfloor,now.ysmall,known.y,known.yfloor,known.ysmall,y)
    _sample_origin!(now.u,now.ufloor,now.usmall,known.u,known.ufloor,known.usmall,u)
    now
end
function _sample_origin!(spacing,floor,small,spacing0,floor0,small0,x)
    for i in eachindex(spacing)
        v = x isa Real ? x : x[i]
        spacing[i] = max(spacing0[i],_spacing(x isa Real || !isconcretetype(eltype(x)) ? typeof(v) : eltype(x)))
        floor[i] = max(floor0[i],_floor(v))
        small[i] = min(small0[i],_least(v))
    end
end
function _keep_origin!(a,origin)
    for (known,now) in ((a.origin.y,origin.y),(a.origin.u,origin.u),(a.origin.ylevel,origin.ylevel),(a.origin.ulevel,origin.ulevel),
                        (a.origin.yfloor,origin.yfloor),(a.origin.ufloor,origin.ufloor))
        isempty(now) || (known .= max.(known,now))
    end
    for (known,now) in ((a.origin.ysmall,origin.ysmall),(a.origin.usmall,origin.usmall))
        isempty(now) || (known .= min.(known,now))
    end
end

# `record` is the trial of the sample, if it came in one.
function _push_online!(a::OnlineQR,y,u,t,newtrial,record=nothing)
    gap = !newtrial && _check_arrival(a,t)
    seen = newtrial || gap ? 0 : a.seen
    k = a.warmup+1
    slot = mod1(a.slot+1,k)
    _receive!(a.y,slot,y)
    _receive!(a.u,slot,u)
    origin = isnothing(record) ? _sample_origin!(a,y,u) : record.origin
    leveled = any(any(!iszero,v) for v in (origin.ylevel,origin.ulevel,origin.yfloor,origin.ufloor))
    for (next,digits,data) in zip(a.next_digits,a.digits,(a.y,a.u))
        copyto!(next,digits)
        for i in axes(data,1)
            _count_digits!(next,i,data[i,slot])
        end
    end
    if seen >= a.warmup
        Yw,Uw = _LagWindow(a.y,slot),_LagWindow(a.u,slot)
        tracked = a.tracked || leveled
        for (shown,least,floor,small,now) in ((a.shown[1],a.origin.ysmall,a.origin.yfloor,origin.ysmall,origin.yfloor),
                                              (a.shown[2],a.origin.usmall,a.origin.ufloor,origin.usmall,origin.ufloor)), i in eachindex(shown)
            shown[i] = _shows_small(min(least[i],_smallest(small,i)),max(floor[i],_level(now,i)))
        end
        sample = _Moving(Yw,Uw,_NO_ERRORS,origin,a.next_digits...,a.shown,_NOTHING_HIDES)
        for (i,ts) in enumerate(a.spec.terms)
            row = a.rows[i]
            try
                for j in eachindex(ts)
                    row[j] = _evalterm(ts[j],Yw,Uw,nothing,k)
                end
            catch err
                err isa Union{DomainError,OverflowError,DivideError} || rethrow()
                throw(EstimationError(:undefined_term,sprint(showerror,err)*_STUCK))
            end
            n = length(ts)+1
            row[n] = a.y[i,slot]
            row[n+1:end] .= 0
            all(isfinite,row) || throw(EstimationError(:undefined_term,"nonfinite regressor"*_STUCK))
            tracked && _arriving_rounding!(a.arrived[i],a.arrived_hidden[i],a.sources[i],ts,row,sample,k)
            _decay_factor!(a.scratch[i],a.factors[i],sqrt(a.forgetting))
            a.forgetting < 1 && _forget_idle!(a.scratch[i],row,a.next_largest[i],a.largest[i])
            _insert_row!(a.scratch[i],row)
        end
        a.factors,a.scratch = a.scratch,a.factors
        a.largest,a.next_largest = a.next_largest,a.largest
        a.forgetting < 1 && _track_targets!(a,slot)
        a.nrows += 1
        # Norms over the rows, with their weights.
        if tracked
            foreach((norms,arrived) -> _add_row!(norms,arrived,a.forgetting),a.rounding,a.arrived)
            for (terms,rows) in zip(a.hidden,a.arrived_hidden)
                foreach((norms,arrived) -> _add_row!(norms,arrived,a.forgetting),terms,rows)
            end
        end
        a.tracked = tracked
    end
    a.digits,a.next_digits = a.next_digits,a.digits
    _keep_origin!(a,origin)
    # Stage in the old history's free slot first. Only after success
    # start the same ring layout as an explicit reset followed by push!.
    if newtrial && slot != 1
        for data in (a.y,a.u), i in axes(data,1)
            data[i,1] = data[i,slot]
        end
        slot = 1
    end
    a.slot = slot
    a.seen = seen+1
    a.gaps += gap
    seen == 0 && !isnothing(t) && (a.t0 = t)
    a.last_time = t
    a
end

function Base.push!(a::OnlineQR,d::Experiment)
    _online_access(a,true) do
        _checklayout(a.layout,d)
        a.layout.availability == d.availability || throw(ArgumentError("input availability changed"))
        for i in 1:length(d)
            _push_online!(a,view(d.y,:,i),view(d.u,:,i),nothing,i==1,d)
        end
        a
    end
end

# Public Term equality uses the registry key alone for a basis function.
# An online factor already embodies one specific implementation of that key.
function _same_regressor(a::Term,b::Term)
    a.kind === b.kind && a.channel == b.channel && a.lag == b.lag &&
        a.key === b.key && a.f === b.f && length(a.args) == length(b.args) &&
        all(i -> _same_regressor(a.args[i],b.args[i]),eachindex(a.args))
end

function _online_columns(ts,available)
    isempty(ts) && throw(ArgumentError("empty online subset"))
    map(ts) do t
        j = findfirst(x -> _same_regressor(t,x),available)
        isnothing(j) && throw(ArgumentError("regressor $t or its basis function is absent from the online state"))
        j
    end
end

"""
    OnlineSubset(state::OnlineQR, subset::NARX)

Prepare a fixed support for repeated `fit(plan)` or `fit(plan, solver)`
calls on the same live state. Specify lags before any direct shift.
The effective warmup must match. Solver indices follow the requested
term order. Construction validates the support, even before training.

Push samples and reset histories on the original state. A plan retains
that state and the column mapping, with no copy of the factors. Each
fit returns a detached snapshot of the current estimate. Use a new
state and new plans for an independent fold. Do not mutate the state
or plan fields directly or update the state concurrently with a fit.
"""
struct OnlineSubset
    state::OnlineQR
    columns::Vector{Vector{Int}}
    contemporaneous::Vector{Int}

    function OnlineSubset(a::OnlineQR,subset::NARX)
        s = isnothing(a.horizon) ? subset : _direct_spec(subset,a.layout,a.horizon;check_length=false)
        lists,w = _resolve(s,a.layout)
        w == a.warmup || throw(ArgumentError("online subsets must share the effective warmup"))
        issubset(s.contemporaneous,a.spec.contemporaneous) ||
            throw(ArgumentError("online subset adds zero-lag permissions"))
        columns = map(_online_columns,lists,a.spec.terms)
        new(a,columns,copy(s.contemporaneous))
    end
end

function _online_fit(a,s,columns,solver)
    _online_access(a,false) do
        _online_snapshot(a,s,columns,solver)
    end
end

function _penalized_rows(A,terms,solver)
    solver isa LeastSquares && solver.ridge > 0 || return A
    [A;Diagonal([t.kind == :one && !solver.penalize_intercept ? 0.0 : sqrt(solver.ridge) for t in terms])]
end

# Can rounding have moved a gain by more than 1 % of itself, and its effect at the largest
# value of the term by more than 1 % of the standard deviation of the output? The level of the
# output does not count, since a gain does not depend on it. `largest` holds the largest value of
# each term so far, `weight` the sum of the weights, `spread` that of the squares about the mean.
function _uncertain_gain(e,R,cols,solver,largest,spread,weight)
    any(in((:ill_conditioned,:rank_deficient)),e.warnings) && return false
    selected = cols[e.selected]
    lengths = [norm(view(R,:,j)) for j in selected]
    response = norm(view(R,:,size(R,2)))
    (isempty(selected) || iszero(response) || any(iszero,lengths)) && return false
    x = e.coefficients .* lengths
    reach = largest[selected] ./ lengths
    # Every row rounds the entries of the response again. Those of the design carry corrections.
    p = size(R,2)-1
    u,v = p*eps(),(p+2weight)*eps()
    # Beside an output that has not moved any rounding would count.
    limit = max(0.01*min(sqrt(spread),response),100v*response)/sqrt(weight)
    # Most fits are far from the limit. Columns of unit length are at most p times worse than
    # the best scaling, and the residual is not longer than all contributions together.
    if !(solver isa LeastSquares && solver.ridge > 0)
        k = length(selected)*e.condition
        size_ = response+sum(abs,x)
        (u*k*sqrt(length(selected))+v)*k*size_*maximum(reach) <= limit && return false
    end
    change = _rounding_change(R[:,selected],R[:,end],e,solver,lengths,x,u,v)
    any(j -> change[j]*reach[j] > limit && change[j] > 0.01abs(x[j]),eachindex(x))
end

# Estimate for the change of the coefficients `x` of columns of unit length by rounding.
# Rotations and QR act on the columns like an error of `u` relative to their lengths, and on
# the response like one of `v`. The decay also rounds the weight of whole rows. That moves a gain by
# no more than the part with `v`. This is the first-order change of a least squares solution, see
# Björck (1996), Numerical Methods for Least Squares Problems. Faded information makes `G` large.
function _rounding_change(A,y,e,solver,lengths,x,u,v)
    residual = norm(y .- A*e.coefficients)
    G = inv(UpperTriangular(qr!(_penalized_rows(A,e.terms,solver) ./ transpose(lengths)).R))
    M = G*G'
    [u*residual*sum(abs,view(M,j,:))+sqrt(M[j,j])*(v*norm(y)+u*sum(abs,x)) for j in eachindex(x)]
end

function _add_row!(norms,arrived,forgetting)
    for j in eachindex(norms)
        norms[j] = hypot(sqrt(forgetting)*norms[j],arrived[j])
    end
end
# The norm of a term. The zeros of the channels that have shown small numbers can be such numbers.
function _known_norm(a,i,j)
    known,parts,sources = a.rounding[i][j],a.hidden[i][j],a.sources[i][j]
    shown = [n for (n,s) in enumerate(sources) if s != _ALL_HIDE && _shows_small(a,s...)]
    isempty(shown) ? known : max(known,length(shown) == 1 ? parts[only(shown)] : last(parts))
end
_shows_small(a::OnlineQR,kind,c) = kind === :y ? _shows_small(a.origin.ysmall[c],a.origin.yfloor[c]) :
    _shows_small(a.origin.usmall[c],a.origin.ufloor[c])
function _online_snapshot(a,s,columns,solver)
    a.nrows > 0 || throw(ArgumentError("no eligible target has arrived"))
    equations = Vector{Equation{Float64}}(undef,length(a.factors))
    # Read the active buffers here. A successful insertion swaps the factors.
    for (i,packed) in enumerate(a.factors)
        R = UpperTriangular(packed) # exclude the stored rounding corrections
        available = a.spec.terms[i]
        cols = isnothing(columns) ? eachindex(available) : columns[i]
        ts = isnothing(columns) ? available : available[cols]
        spacings = _term_spacings(ts,a.origin.y,a.origin.u)
        norms = [_known_norm(a,i,j) for j in cols]
        rounding = any(!iszero,norms) || any(_compound,ts) ? _OnlineRounding(_product_shares(ts,spacings,Float64),norms) : nothing
        # Restrict columns of [X y] = Q R. Later rows can carry information
        # about a retained column even when an earlier column was dropped.
        equations[i] = if isnothing(columns) && solver isa LeastSquares
            # The solver reads the compressed design and produces its own
            # coefficient vector. No view may escape into the snapshot.
            # The response is a full column. Keep its strided view so BLAS
            # uses the same reduction order as the materialized subset path.
            _estimate(view(R,:,cols),view(packed,:,size(R,2)),ts,solver; online_factor=true,spacings,rounding)
        else
            _estimate(R[:,cols],R[:,end],ts,solver; online_factor=true,spacings,rounding)
        end
        a.forgetting < 1 && _uncertain_gain(equations[i],R,cols,solver,a.largest[i],a.spread[i],a.weight) &&
            push!(equations[i].warnings,:ill_conditioned)
    end
    m = _model(s,a.layout,equations,a.warmup)
    isnothing(a.horizon) ? m : DirectModel(m,a.horizon)
end

fit(a::OnlineQR,solver::Union{LeastSquares,FROLS}=LeastSquares()) =
    _online_fit(a,a.spec,nothing,solver)

fit(plan::OnlineSubset,solver::Union{LeastSquares,FROLS}=LeastSquares()) =
    _online_fit(plan.state,plan,plan.columns,solver)

fit(a::OnlineQR,subset::NARX,solver::Union{LeastSquares,FROLS}=LeastSquares()) =
    fit(OnlineSubset(a,subset),solver)
