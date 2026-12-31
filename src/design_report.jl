# A report normalizes each column separately. A common shift chosen
# for a tiny channel could overflow an unrelated large channel.
struct _ReportLift <: _RecordWeighting
    columns::Vector{Int}
end
_column_weight(mode::_ReportLift,s,j) = ldexp(s,mode.columns[j])
function _lift_weights!(A,carry,row,j,mode::_ReportLift,s,powers,ranges,transform)
    isnothing(transform) && iszero(mode.columns[j]) || _weight_loss()
    k = _record_lift(eltype(A))
    for i in carry+1:row-1
        v = ldexp(A[i,j],k)
        isfinite(v) || _weight_loss()
        A[i,j] = v
    end
    mode.columns[j] = k
    carry > 0 && (powers[j] += k)
    s
end

# After a lift, compute row geometry directly in the retained right
# basis when well conditioned. This keeps repeated weighted rows alike
# without storing another n-by-p array or invoking callbacks again.
function _lifted_leverage!(h,X,scales,powers,F,r)
    p = length(scales)
    x = Matrix{Float64}(undef,1,p)
    w = similar(x)
    peaks = [ldexp(scales[j][1],-powers[j]) for j in 1:p]
    for i in eachindex(h)
        for j in 1:p
            x[1,j] = iszero(peaks[j]) ? 0. : Float64(X[i,j])/peaks[j]/scales[j][2]
        end
        _rotate_design!(w,x,F.Vt)
        for j in 1:r
            h[i] += abs2(w[1,j]/F.S[j])
        end
    end
end

"""
    design_report(spec, trials; output=1, horizon=nothing, preprocess=:none,
                  rtol=nothing, leverage=false, probe=nothing, probe_leverage=false,
                  weighting=:rows, blockrows=0, max_bytes=512*1024^2)

Check whether the measured regressor columns can be separated on these
records, before fitting. Returns the fields `output`, `nrows`, `nterms`,
`warmup`, `rank`, `full_rank`, `condition`, `rtol`, `cutoff`,
`singular_values`, `columns`, `scaling`, `rank_range` and `warnings`. The
`cutoff` is `rtol` times the largest singular value and `scaling` the learned
[`ChannelScaling`](@ref), if any. By default uses the same unweighted rows as
[`designmatrix`](@ref). With `weighting=:records`, each trial contributes
equal total row weight before column normalization. Column ranges and
constant flags refer to the unweighted features in both modes.
Pass a positive `horizon` to check the exact rows of [`fitdirect`](@ref)
instead. Use `preprocess=:standardize` to inspect standardized channels.
In both cases `warmup` counts excluded targets per record.
Each nonzero column is scaled to unit Euclidean norm without centering. The
reported condition number and singular values refer to that scaled matrix.
The numerical rank counts singular values strictly above `rtol * smax`.
The default relative cutoff is `nterms * eps(T)` for the data precision T,
as in the least-squares solver, which decides the rank on the same scaled
columns. If the signals came in unlike precision, T is that of the coarsest one, and
a direction of finer signals can count although its value is below the cutoff. `rank_range` bounds the ranks that rounding of the recorded numbers
could produce, but does not see what a function loses in its own arithmetic, see [`basis`](@ref). If it holds more than one, `warnings` contains
`:rank_ambiguous`. Other entries are `:rank_deficient` and `:ill_conditioned`,
for a full-rank design whose condition exceeds `1/sqrt(eps(T))`, with the T of the finest signal
if they are unlike or that of the coarsest one for the directions that it has a part in, and
`:variation_ignored` if standardizing treated a channel with a small spread as
constant, see [`ChannelScaling`](@ref). Measurement noise is usually far larger
than rounding. Inspect the spectrum and vary the cutoff on noisy records.

The Tables-compatible `columns` report lists each term's observed range,
whether it is constant or zero and the other term most closely aligned
with it by absolute cosine. A row has the fields `index`, `term`, `minimum`,
`maximum`, `constant`, `zero`, `nearest` and `cosine`. The cosine retains its sign. It is missing if
no other nonzero column exists. High alignment is a warning, not a significance
test. Full rank alone cannot establish physical identifiability or exogeneity.
Set `blockrows` to compress rows by QR while tracking ranges on the original
regressors. Weak directions can trigger a second pass over the same
training rows, so basis callbacks must be repeatable. They are also called again for each row, dense or in
blocks, to learn what rounding of the signals does to them.
`max_bytes` bounds the design buffer only. Factorization workspace
and optional standardized copies of the input records are additional.

Set `leverage=true` for a Tables-compatible `rows` vector of trial IDs,
one-based target samples and diagonal entries of the orthogonal projector
onto the retained column space. Each entry is the squared norm of the
corresponding row of the retained left singular vectors. Their sum is
the reported rank. This option needs the original rows and thin SVD
workspace, so use `blockrows=0`. Leverage describes the selected row
weighting before fitting or selection. It does not measure residual magnitude.

Pass a separate experiment or collection as `probe` to check which new
regressor rows lie outside the retained training row space. Each entry
in `probes` gives the trial, target and relative Euclidean projection
residual in training-normalized coordinates, as `relative_residual`. A zero row has residual zero.
If a zero training column becomes nonzero the row is outside the space
and `unseen_column=true` replaces the unscalable residual with `missing`.
Choose a numerical tolerance suited to the data. A small residual does
not rule out extrapolation or quantify prediction uncertainty. Probes
reuse the training transform and never contribute to the decomposition.
Probe terms are evaluated one row at a time, promoting the record to
at least the training precision before products and callbacks. Dense
mode still checks each requested record against the uncompressed design
budget before allocating output. Choose positive `blockrows` for probes
larger than that budget. The output table retains one row per target.
Input availability must be consistent within each collection. It may
differ between training and probes. Check what will actually be available
at prediction time separately.

Set `probe_leverage=true` to append `leverage` to each probe row. With
full training column rank this is the squared norm of the linear weights
mapping the training responses to an unregularized least-squares fitted
mean at the probe. It can exceed one or overflow to `Inf`. It is `missing`
when the retained design lacks full column rank. Compare to the average
training leverage `rank/nrows`. This is a geometric sensitivity, without
an error model, domain threshold or statistical guarantee. The formula
uses the weighted response coordinates for `weighting=:records`, with
each probe representing an unweighted prediction. It does not describe
a penalized fit. When the reported
condition number is large, check sensitivity to centering, precision
and rank truncation before comparing probe values.
"""
function design_report(spec::NARX, trials; output::Integer=1, horizon=nothing, rtol=nothing,
                       preprocess=:none, leverage::Bool=false, probe=nothing,
                       probe_leverage::Bool=false, weighting=:rows, blockrows=0, max_bytes=512*1024^2)
    probe_leverage && isnothing(probe) && throw(ArgumentError("probe_leverage requires probe records"))
    training = _records(trials)
    ds,scaling,ignored = _prepare(training,preprocess)
    d = first(ds)
    !(output isa Bool) && 1 <= output <= length(d.ynames) || throw(ArgumentError("invalid output channel"))
    resolved = isnothing(horizon) ? spec : _direct_spec(spec,d,_direct_horizon(horizon))
    lists,w = _resolve(resolved,d)
    terms = lists[output]
    isempty(terms) && throw(ArgumentError("empty candidate dictionary"))
    p = length(terms)
    n = sum(length(r)-w for r in ds)
    leverage && 0 < blockrows < n &&
        throw(ArgumentError("row leverage requires an uncompressed design, use blockrows=0"))
    ranges = fill((Inf,-Inf),p)
    powers = zeros(Int,p+1)
    mode = weighting === :records ? _ReportLift(zeros(Int,p)) : weighting
    X,_ = _matrix(terms,ds,w,nothing;weighting=mode,max_bytes,blockrows,ranges,powers)
    if mode isa _ReportLift
        for i in 1:p
            powers[i] -= mode.columns[i]
        end
    end
    spacings = _term_spacings(terms,ds)
    spacing,grades = _design_spacing(eltype(X),spacings),_grades(eltype(X),spacings)
    rounding = _record_rounding(terms,ds,w,weighting)
    tol = isnothing(rtol) ? p*spacing : Float64(rtol)
    isfinite(tol) && tol >= 0 || throw(ArgumentError("rtol must be finite and nonnegative"))
    # Normalize in two stages. A finite column can have an overflowing norm.
    Z = Matrix{Float64}(X)
    nonzero = falses(p)
    scales = fill((0.0,0.0),p)
    for (i,col) in enumerate(eachcol(Z))
        peak = maximum(abs,col)
        iszero(peak) && continue
        # A binary shift avoids two inexact divisions. Dividing by a
        # non-binary peak can quantize nearly equal columns differently
        # before the singular-value calculation even starts.
        (mode isa _ReportLift || !iszero(powers[i])) && (peak = maximum(abs,ranges[i]))
        peak = ldexp(1.0,exponent(peak))
        nonzero[i] = true
        col ./= ldexp(peak,-powers[i])
        sizefactor = norm(col)
        col ./= sizefactor
        scales[i] = (peak,sizefactor)
    end
    nearest = zeros(Int,p)
    cosines = zeros(p)
    for j in 2:p, i in 1:j-1
        nonzero[i] && nonzero[j] || continue
        c = clamp(dot(view(Z,:,i),view(Z,:,j)), -1.0, 1.0)
        for (a,b) in ((i,j),(j,i))
            if iszero(nearest[a]) || abs(c) > abs(cosines[a])
                nearest[a],cosines[a] = b,c
            end
        end
    end
    columns = [(; index=i, term=_format(terms[i],d.ynames,d.unames),
                minimum=ranges[i][1], maximum=ranges[i][2],
                constant=ranges[i][1]==ranges[i][2], zero=!nonzero[i],
                nearest=iszero(nearest[i]) ? missing : nearest[i],
                cosine=iszero(nearest[i]) ? missing : cosines[i]) for i in 1:p]
    # Thin left vectors preserve original row identities. Never form the
    # n-by-n projector. The default path still computes singular values only.
    function restore!(unit=true)
        for j in 1:p
            peak,sizefactor = scales[j]
            peak = ldexp(peak,-powers[j])
            unit || (sizefactor = 1.0)
            for i in axes(Z,1)
                Z[i,j] = iszero(peak) ? 0. : Float64(X[i,j])/peak/sizefactor
            end
        end
        Z
    end
    F = leverage || !isnothing(probe) ? _svd!(restore!,Z) : nothing
    singular_values = isnothing(F) ? svdvals!(Z) : F.S
    blocked = blockrows > 0 && n > size(X,1)
    # A block has rounded the columns again. That matters for a value near the cutoff, wherever the
    # cutoff is, so those values come from the records too.
    refined = _weak_direction(blocked ? X : Z,singular_values) ||
        blocked && any(v -> tol/2 < v/first(singular_values) < 2tol,singular_values)
    if refined
        # Restore the normalized coordinates overwritten by LAPACK. A well-conditioned
        # report never needs a second design.
        restore!()
        if blocked
            source = (;ts=terms,ds,w,output=nothing,weighting=mode,errors=nothing)
            Vt = isnothing(F) ? _svd!(restore!,Z).Vt : F.Vt
            replay_scales = mode isa _ReportLift ?
                [(ldexp(a,k),b) for ((a,b),k) in zip(scales,mode.columns)] : scales
            F = _replay_report!(Z,X,source,replay_scales,Vt)
        else
            isnothing(F) && (F = _svd(Z))
            F = _refined_svd(restore!(false),F,_lengths(scales))
        end
        singular_values = F.values
    end
    cutoff = tol*first(singular_values)
    # Dividing by the lengths moves every entry once more, unless the values are refined. Near underflow
    # the sizes of the signals count, not those of the shifted columns.
    exponents = [iszero(a) ? 0 : exponent(a) for (a,b) in scales]
    extra = (refined ? 0.0 : eps()/2*norm(singular_values)) +
        _underflow_doubt(last.(scales),_stored_floor(eltype(X),n),exponents) +
        _weight_doubt(p,eltype(X),weighting === :records)
    # Every block rounds a value in proportion to itself. At the default cutoff that is far less than what
    # rounding of the data does, at a higher one it is not. The limit is for thousands of small blocks.
    blocked && tol > p*spacing &&
        (extra += min(0.5,4p*cld(n,blockrows)*Float64(eps(eltype(X))))*tol*first(singular_values))
    moves = _asked_moves(rounding,singular_values,cutoff+extra,last.(scales),exponents,grades)
    decision = if !isempty(moves) || !isempty(grades)
        # These depend on the directions too.
        G = isnothing(F) ? _svd(restore!()) : F
        basis,values = refined ? (G.basis,G.values) : (Matrix(G.V),G.S)
        isempty(grades) || (extra = ldexp(extra,maximum(grades)))
        _rank_decision(basis,values,ones(p),spacing;rtol=tol,extra,grades,moves)
    else
        _rank_decision(singular_values,p,spacing;rtol=tol,extra)
    end
    r = decision.rank
    0 < r < p && !isempty(grades) && !isnothing(F) && (F = _kept_spaces(F,r,grades))
    condition = r < p ? Inf : first(singular_values)/last(singular_values)
    report = (; output=d.ynames[output], nrows=n, nterms=p, warmup=w, rank=r, full_rank=r==p,
               condition, rtol=tol, cutoff, singular_values, columns, scaling,
               rank_range=decision.range, warnings=_rank_warnings(decision,p,spacing,_finest_spacing(eltype(X),spacings)))
    isempty(ignored) || push!(report.warnings,:variation_ignored)
    weighting === :records && (report = (;report...,weighting))
    if !isnothing(probe)
        probes = _probe_rows(probe,first(training),scaling,terms,w,eltype(X),scales,
                             view(F.Vt,1:r,:),F.S,probe_leverage,blockrows,max_bytes)
        report = (;report...,probes)
    end
    leverage || return Report(:design_report, report)
    h = zeros(n)
    if mode isa _ReportLift && any(!iszero,mode.columns) && n>=p &&
       r>0 && F.S[r] > sqrt(eps(Float64))*F.S[1]
        _lifted_leverage!(h,X,scales,powers,F,r)
    else
        for j in 1:r, i in 1:n
            h[i] += abs2(F.U[i,j])
        end
    end
    rows = NamedTuple{(:trial,:target,:leverage),Tuple{String,Int,Float64}}[]
    sizehint!(rows,n)
    for trial in ds, k in w+1:length(trial)
        push!(rows,(trial=trial.id,target=k,leverage=h[length(rows)+1]))
    end
    Report(:design_report, (;report...,rows))
end

# Among signals of unlike precision the lost directions are the last ones of the weighted columns. Return an
# orthonormal basis of the space that the kept ones span, for the rows and for the columns of unit length.
function _kept_spaces(F,r,grades)
    p = length(grades)
    W = ldexp.(Matrix{Float64}(F.V) .* transpose(Float64.(F.S)),grades)
    G = _refinement!(() -> copy(W),copy(W);left=true)
    U = F.U*((transpose(W)*view(G.left,:,1:r)) ./ transpose(view(G.values,1:r)))
    # The coefficients of a lost direction are D*x in columns of unit length, with x orthogonal to the kept
    # vectors v of the weighted ones. So v/D spans the kept space, also with fewer rows than terms.
    kept = ldexp.(G.left[:,1:r],-1 .* grades)
    kept ./= transpose([norm(c) for c in eachcol(kept)])
    (;U,F.S,Vt=permutedims(qr(kept).Q*Matrix{Float64}(I,p,r)))
end

const _ProbeRow = @NamedTuple{trial::String, target::Int, unseen_column::Bool,
                             relative_residual::Union{Missing,Float64}}
const _ProbeLeverageRow = @NamedTuple{trial::String, target::Int, unseen_column::Bool,
                                     relative_residual::Union{Missing,Float64},
                                     leverage::Union{Missing,Float64}}

# In a mixed-precision fit an entire training signal is promoted before
# _evalterm. Widen a probe the same way, without copying a long record.
struct _WidenSignal{A<:AbstractMatrix{Float32}} <: AbstractMatrix{Float64}
    data::A
end
Base.size(a::_WidenSignal) = size(a.data)
@inline Base.getindex(a::_WidenSignal,i::Int,k::Int) = Float64(a.data[i,k])
_probe_signal(::Type{Float64},a::AbstractMatrix{Float32}) = _WidenSignal(a)
_probe_signal(::Type,a) = a

function _probe_rows(probe,training,scaling,terms,w,T,scales,Vt,S,want_h,blockrows,max_bytes)
    records = _records(probe)
    for raw in records
        length(raw)>w || throw(ArgumentError("probe is too short for the requested warm-up"))
        _checklayout(training,raw)
        # Keep the dense design contract for every requested record.
        # Check the whole roster before reserving even the first output.
        if iszero(blockrows)
            bytes = big(length(raw)-w)*(length(terms)+1)*sizeof(promote_type(T,eltype(raw.y)))
            bytes <= max_bytes || throw(ArgumentError(
                "dense probe design needs $bytes bytes, set blockrows or increase max_bytes"))
        end
    end
    rows = want_h ? _ProbeLeverageRow[] : _ProbeRow[]
    sizehint!(rows,sum(d -> length(d)-w,records))
    x = zeros(length(terms))
    coeff = zeros(size(Vt,1))
    for raw in records
        y,u = _zsignals(scaling,raw.y,raw.u,_spacings(raw))
        _probe_record!(rows,x,coeff,terms,w,raw.id,_probe_signal(T,y),
                       _probe_signal(T,u),scales,Vt,S)
    end
    rows
end

# Specialize the hot loop on both signal views and the output schema.
function _probe_record!(rows::Vector{R},x,coeff,terms,w,id,y,u,scales,Vt,S) where R
    want_h = R === _ProbeLeverageRow
    full = length(coeff) == length(x)
    for k in w+1:size(y,2)
        _probe_terms!(x,terms,y,u,k,id)
        unseen,residual,h = _probe_geometry!(x,scales,Vt,S,coeff,want_h)
        # Keep the arithmetic kernel concrete. Supply missing values only
        # when constructing the table, never as numerical sentinels.
        if want_h && unseen
            push!(rows,R((id,k,true,missing,missing)))
        elseif want_h && full
            push!(rows,R((id,k,false,residual,h)))
        elseif want_h
            push!(rows,R((id,k,false,residual,missing)))
        elseif unseen
            push!(rows,R((id,k,true,missing)))
        else
            push!(rows,R((id,k,false,residual)))
        end
    end
    nothing
end

function _probe_terms!(x,terms,y,u,k,id)
    try
        for j in eachindex(terms)
            x[j] = _evalterm(terms[j],y,u,nothing,k)
            isfinite(x[j]) || throw(EstimationError(:undefined_term,"nonfinite regressor $j at $id, sample $k"))
        end
    catch err
        err isa Union{DomainError,OverflowError,DivideError} || rethrow()
        throw(EstimationError(:undefined_term,sprint(showerror,err)))
    end
end

function _probe_geometry!(x,scales,Vt,S,coeff,want_h)
    # Form (x_j / peak_j) / sizefactor_j only after extracting a common
    # power of two. Direct division can erase an entire nonzero probe row.
    shift = typemin(Int)
    for j in eachindex(x)
        iszero(x[j]) && continue
        peak = first(scales[j])
        iszero(peak) && return (true,0.0,0.0)
        shift = max(shift,exponent(x[j])-exponent(peak))
    end
    full = length(coeff)==length(x)
    shift == typemin(Int) && return (false,0.0,0.0)
    isempty(coeff) && return (false,1.0,0.0)
    for j in eachindex(x)
        iszero(x[j]) && continue
        peak,sizefactor = scales[j]
        x[j] = ldexp(significand(x[j])/significand(peak)/sizefactor,
                     exponent(x[j])-exponent(peak)-shift)
    end
    # Subtract the projection directly. Subtracting squared norms loses
    # half the available precision near a supported row.
    len = norm(x)
    mul!(coeff,Vt,x)
    mul!(x,transpose(Vt),coeff,-1.0,1.0)
    h = if want_h && full
        # V' x and S give the weights in the orthonormal left basis.
        # Apply the row exponent before squaring, without forming X'X.
        for j in eachindex(coeff)
            c = coeff[j]
            iszero(c) && continue
            coeff[j] = ldexp(significand(c)/significand(S[j]),
                             exponent(c)-exponent(S[j])+shift)
        end
        norm(coeff)^2
    else
        0.0
    end
    false,norm(x)/len,h
end
