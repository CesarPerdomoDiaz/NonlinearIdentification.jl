# A Volterra series: a model without an equation, whose output is a weighted sum of earlier inputs and of their products.
# The numbers are computed in smooth_kernels.jl, and what the user calls beside `fit` and `kernel` is in input_models.jl.

"""
    Volterra(; ulags, degree=2, contemporaneous=Int[], warmup=0)

A Volterra series: the output is a weighted sum of the last inputs, of the products of two of them, and with `degree=3` of three. The weights are the kernels. [`fit`](@ref) finds them, and [`kernel`](@ref) returns them as arrays.
Take it for a system that forgets its past and whose equation you do not know. See [Describe a system by its response](@ref).

# Keywords
- `ulags=1:200`: how far to look back, in samples. All lags of the range are used, for every input. Take it longer than the system remembers, since the fit finds out how fast the kernels die out.
- `degree`: 1 for a linear response, 2 with the products of two inputs, 3 with those of three.
- `contemporaneous=1` allows input 1 of the same instant, so that `ulags` can begin at 0. Name all inputs.
- `warmup`: leave out at least so many samples at the start of each recording, as in [`NARX`](@ref).
"""
struct Volterra
    ulags::UnitRange{Int}
    degree::Int
    contemporaneous::Vector{Int}
    warmup::Int
end
function Volterra(; ulags, degree = 2, contemporaneous = Int[], warmup = 0)
    channels = _checkoptions(contemporaneous, warmup)
    ulags isa Integer && throw(ArgumentError("a single number is no lag list, write ulags=1:$ulags for all lags up to $ulags"))
    ulags isa AbstractUnitRange{<:Integer} && !isempty(ulags) && first(ulags) >= 0 || throw(
        ArgumentError("a Volterra series takes one range of lags for all inputs, as in ulags=1:200, because its kernels run smoothly from lag to lag. For single lags use NARX")
    )
    length(ulags) <= 2000 || throw(ArgumentError("$(length(ulags)) lags are too many, 2000 are possible. Take means of the readings first, as in downsample(d, 10)"))
    degree isa Integer && !(degree isa Bool) && 1 <= degree <= 3 || throw(ArgumentError("the degree of a Volterra series is 1, 2 or 3"))
    return Volterra(ulags, degree, channels, warmup)
end

"""
    SmoothDecay(; decay=nothing, smoothness=nothing, functions=(200, 25, 10))

How [`fit`](@ref) estimates a [`Volterra`](@ref) series: with kernels that die out and change little from one lag to the next. How fast and how smoothly they do so, and how much of the output is noise, is found from the
recording itself, by the largest marginal likelihood. No data have to be held back for it.

# Keywords
- `decay`, `smoothness`: set one of them yourself, in samples. After `decay` samples a kernel is down to about a third, and lags that are `smoothness` samples apart are still alike.
- `functions`: a kernel is a sum of this many smooth functions, for degree 1, 2 and 3, shared among the inputs from degree 2 on. More of them resolve finer detail and take more time.

After Birpoutsoukis, Marconato, Lataire and Schoukens, [2017](https://doi.org/10.1016/j.automatica.2017.04.014).
"""
struct SmoothDecay
    decay::Union{Nothing, Float64}
    smoothness::Union{Nothing, Float64}
    functions::NTuple{3, Int}
    function SmoothDecay(; decay = nothing, smoothness = nothing, functions = (200, 25, 10))
        for x in (decay, smoothness)
            isnothing(x) || x isa Real && !(x isa Bool) && 0 < x < Inf || throw(ArgumentError("decay and smoothness are positive numbers of samples"))
        end
        functions isa NTuple{3, Integer} && all(>(0), functions) && issorted(functions; rev = true) && functions[1] <= 500 ||
            throw(ArgumentError("give three numbers of functions, none larger than the one before and at most 500, as in functions=(200, 25, 10)"))
        return new(decay, smoothness, functions)
    end
end
Base.broadcastable(x::Union{Volterra, SmoothDecay}) = Ref(x)

# The series of one output, for inputs in standardized units.
struct VolterraSeries
    basis::_KernelBasis
    offset::Float64
    weights::Vector{Float64}
    decay::Float64
    smoothness::Float64
    correlation::Float64
    noise::Float64
    share::Vector{Float64}
    uncertainty::Vector{Float64}
    warnings::Vector{Symbol}
end

"""
    VolterraModel

A fitted [`Volterra`](@ref) series. Print it for a summary, read its kernels with [`kernel`](@ref), draw them with `plot(model)`, and use it with [`predict`](@ref), [`simulate`](@ref), [`forecast`](@ref) and
[`scorecard`](@ref) like an equation.

- `series`: for each output an object with these fields. `share`: how much each degree moves the output, relative to the movement of the output. `uncertainty`: the likely error of the kernels of each degree, relative to
  their size, so 0.1 means 10 %. `noise`: the typical size of what the model does not explain. `decay` and `smoothness`, as in [`SmoothDecay`](@ref). `warnings`: see [Warnings and what to do](@ref).
- `ulags`, `degree`: as in [`Volterra`](@ref). `warmup`: how many earlier inputs the model needs.
- `ucenter`: the level of each input around which the kernels are written, its mean in the fit. `urange`: the smallest and largest value of each input in the fit.
- `Ts`, `ynames`, `unames`, `yunits`, `uunits`, `availability` and `contemporaneous`: the channels, as in [`Model`](@ref).
"""
struct VolterraModel <: InputModel
    series::Vector{VolterraSeries}
    ulags::UnitRange{Int}
    degree::Int
    warmup::Int
    Ts::Float64
    ynames::Vector{String}
    unames::Vector{String}
    yunits::Vector{String}
    uunits::Vector{String}
    availability::Vector{Symbol}
    contemporaneous::Vector{Int}
    ucenter::Vector{Float64}
    uscale::Vector{Float64}
    urange::Vector{Tuple{Float64, Float64}}
end
_input_lags(m::VolterraModel) = [collect(m.ulags) for _ in m.unames]
_equations(m::VolterraModel) = m.series

function _resolve(s::Volterra, d)
    nu = length(d.unames)
    nu > 0 || throw(ArgumentError("a Volterra series needs an input. For a recording without one use NARX"))
    issubset(s.contemporaneous, 1:nu) || throw(ArgumentError("unexpected input in zero-lag permissions"))
    first(s.ulags) > 0 || issetequal(s.contemporaneous, 1:nu) || throw(
        ArgumentError("lag 0 is the input of the same instant. If it is known before the output, pass contemporaneous=$(nu == 1 ? 1 : 1:nu), otherwise begin ulags at 1")
    )
    # Without a dictionary of terms nothing can be selected.
    return Vector{Term}[], max(last(s.ulags), s.warmup)
end

# The names of `tune`: it scores every candidate on the same samples.
_usual_estimator(::Volterra) = SmoothDecay()
_tuning_candidate(s::Volterra, method, terms = nothing, guard = s.warmup) = Volterra(s.ulags, s.degree, copy(s.contemporaneous), guard), method

# --- The fit ---

"""
    fit(spec::Volterra, records, method=SmoothDecay(); weighting=:rows)

Estimate the kernels of a [`Volterra`](@ref) series and return a [`VolterraModel`](@ref). `records` is one [`Experiment`](@ref) or a vector of them, and `weighting` is as for an equation. The channels are standardized inside,
so units do not matter.

```jldoctest
julia> u = [sin(k^2) for k in 1:400]; y = zeros(400);

julia> for k in 2:400; y[k] = 0.8y[k-1] + u[k-1]; end

julia> m = fit(Volterra(ulags=1:40, degree=1), Experiment(y, u, 0.1));

julia> round.(kernel(m, 1)[1:4]; digits=2)
4-element Vector{Float64}:
 1.0
 0.8
 0.64
 0.51
```
"""
function fit(spec::Volterra, records, method::SmoothDecay = SmoothDecay(); kwargs...)
    _check_keywords(:fit, (:weighting,), kwargs, "Options of the method go to it, as in SmoothDecay(functions=(200, 40, 10)).")
    return _fit_volterra(spec, records, method; kwargs...)
end
function _fit_volterra(spec, records, method; weighting = :rows)
    weighting in (:rows, :records) || throw(ArgumentError("weighting must be :rows or :records"))
    ds = _records(records)
    _, w = _resolve(spec, first(ds))
    all(d -> length(d) > w + 1, ds) || throw(ArgumentError("a record is too short for this memory" * _short_hint(ds, w + 2)))
    scaling, ignored = _channel_scaling(ds)
    all(i -> scaling.uscale[i] == 1 && all(d -> allequal(view(d.u, i, :)), ds), eachindex(scaling.unames)) &&
        throw(EstimationError(:unidentified, "the input never changes, so its effect cannot be seen"))
    d = first(ds)
    series = [_fit_series(spec, ds, method, weighting, scaling, w, j) for j in eachindex(d.ynames)]
    isempty(ignored) || foreach(s -> push!(s.warnings, :variation_ignored), series)
    urange = [Float64.((minimum(x -> minimum(view(x.u, i, :)), ds), maximum(x -> maximum(view(x.u, i, :)), ds))) for i in eachindex(d.unames)]
    return VolterraModel(
        series, spec.ulags, spec.degree, w, d.Ts, copy(d.ynames), copy(d.unames), copy(d.yunits), copy(d.uunits),
        copy(d.availability), copy(spec.contemporaneous), scaling.ucenter, scaling.uscale, urange
    )
end

_standardized(u, center, scale) = (Float64.(u) .- center) ./ scale

# Shared among the inputs, so that a second input does not multiply the number of products by four.
_function_counts(method, degree, nu) = [m == 1 ? method.functions[1] : max(1, cld(method.functions[m], nu)) for m in 1:degree]

const _KERNEL_ROWS = 2048
const _SEARCH_ROWS = 10_000
_row_blocks(rows) = Iterators.partition(rows, _KERNEL_ROWS)
function _kernel_blocks(ds, weighting, scaling, w, j)
    total = sum(d -> length(d) - w - 1, ds)
    blocks = _KernelBlock[]
    for d in ds
        v = _standardized(d.u, scaling.ucenter, scaling.uscale)
        y = vec(_standardized(view(d.y, j, :), scaling.ycenter[j], scaling.yscale[j]))
        weight = weighting === :rows ? 1.0 : total / (length(ds) * (length(d) - w - 1))
        append!(blocks, [_KernelBlock(v, y, part, weight) for part in _row_blocks((w + 2):length(d))])
    end
    return blocks
end

function _fit_series(spec, ds, method, weighting, scaling, w, j)
    lags, nu = spec.ulags, length(scaling.unames)
    blocks = _kernel_blocks(ds, weighting, scaling, w, j)
    counts = _function_counts(method, spec.degree, nu)
    # Some 10,000 samples from all over the recordings are enough to find the settings.
    part = blocks[1:max(1, fld(sum(d -> length(d.samples), blocks), _SEARCH_ROWS)):end]
    decay, smoothness, correlation = _kernel_settings(method, spec, nu, counts, part)
    basis = _kernel_basis(length(lags), nu, decay, smoothness, counts)
    M = _kernel_moments(basis, lags, blocks, correlation)
    found = _shrink(M, first(_groups(basis)))
    offset = (M.ymean - dot(M.means, found.w)) / (1 - correlation)
    parts = [_degree_response(basis, found.w, d.v, (first(d.samples) - 1):last(d.samples), lags) for d in blocks]
    errors = [_whitened(d.y[(first(d.samples) - 1):last(d.samples)] .- offset .- vec(sum(p; dims = 2)), correlation) for (d, p) in zip(blocks, parts)]
    center, scale, rest = scaling.ycenter[j], scaling.yscale[j], sqrt(found.noise / (1 - correlation^2))
    s = VolterraSeries(
        basis, center + scale * offset, scale .* found.w, decay, smoothness, correlation, scale * rest,
        _spread_of_columns(parts), _kernel_uncertainty(basis, found), Symbol[]
    )
    append!(s.warnings, _volterra_warnings(s, lags, blocks, errors, rest))
    return s
end

# Fewer products are enough to find the shape, and much faster. The shape and the correlation of the errors depend on each
# other, so look at each of them twice.
function _kernel_settings(method, spec, nu, counts, blocks)
    n = length(spec.ulags)
    few = min.(counts, (100, cld(15, nu), cld(7, nu))[1:length(counts)])
    given(shape) = (something(method.decay, shape[1]), something(method.smoothness, shape[2]))
    # A difference of 0.05 in the logarithm of the likelihood decides nothing.
    function score(shape, correlation)
        b = _kernel_basis(n, nu, given(shape)..., few)
        return _shrink(_kernel_moments(b, spec.ulags, blocks, correlation), first(_groups(b)); tolerance = 0.05).score
    end
    fixed = !isnothing(method.decay) && !isnothing(method.smoothness)
    shape = fixed ? (1.0, 1.0) : _coarse_shape(x -> score(x, 0.0), n)
    correlation = _coarse_correlation(c -> score(shape, c))
    fixed || (shape = _fine_shape(x -> score(x, correlation), n, shape))
    return given(shape)..., _fine_correlation(c -> score(shape, c), correlation)
end

# The standard deviation of each column. The output has been standardized, so this is a share of its movement.
function _spread_of_columns(parts)
    n = sum(p -> size(p, 1), parts)
    means = sum(p -> sum(p; dims = 1), parts) ./ n
    return vec(sqrt.(sum(p -> sum(abs2, p .- means; dims = 1), parts) ./ n))
end

# How far the kernels of each degree may be off, relative to their size.
function _kernel_uncertainty(b, found)
    return map(enumerate(last(_groups(b)))) do (m, g)
        w, root, G = found.w[g], found.root[g, :], _kernel_gram(b, m)
        size = dot(w, G, w)
        size > 0 ? sqrt(max(dot(root, G * root), 0.0) / size) : NaN
    end
end

# --- The response ---

# What each degree adds to the output, one column for each.
function _degree_response(b, w, v, samples, lags)
    y = Matrix{Float64}(undef, length(samples), length(b.counts))
    for part in _row_blocks(eachindex(samples))
        X = reduce(hcat, _kernel_columns(b, v, samples[part], lags))
        for (m, g) in enumerate(last(_groups(b)))
            mul!(view(y, part, m), view(X, :, g), view(w, g))
        end
    end
    return y
end
function _response(m::VolterraModel, u, samples)
    v = _standardized(u, m.ucenter, m.uscale)
    y = Matrix{Float64}(undef, length(m.series), length(samples))
    for (row, s) in zip(eachrow(y), m.series)
        row .= s.offset .+ vec(sum(_degree_response(s.basis, s.weights, v, samples, m.ulags); dims = 2))
    end
    return y
end

"""
    kernel(model, degree; inputs=ones(Int, degree), output=1, around=model.ucenter, lags=model.ulags)

The kernel of a [`VolterraModel`](@ref) as an array with one index for each factor. The first entry belongs to the first lag of `lags`.

- `kernel(model, 0)` is a number, the output while all inputs rest at their level `around`.
- `kernel(model, 1)` is a vector, the response to a short push: how much one unit of the input adds to the output so many samples later.
- `kernel(model, 2)` is a symmetric matrix, the extra response if two pushes meet.

The model is the sum over all entries: `y[k] = h0 + sum(h1[a] * x[k-a]) + sum(h2[a, b] * x[k-a] * x[k-b])`, where `x` is the input minus `around`, by default its mean in the fit. The same series can be written around any other
level, and `around=0` gives the form of the textbooks. The unit is that of the output divided by those of the inputs.

A level that the input never came near is an extrapolation, and a warning says so.

With several inputs `inputs=(1, 2)` asks for the products of input 1 and input 2. The sum above then runs over all pairs, `(1, 2)` as well as `(2, 1)`. `lags=1:50` returns a part.
"""
function kernel(m::VolterraModel, degree::Integer; inputs = ones(Int, degree), output::Integer = 1, around = m.ucenter, lags = m.ulags)
    0 <= degree <= m.degree || throw(ArgumentError("this series has the kernels 0 to $(m.degree)"))
    checkbounds(Bool, m.series, output) || throw(ArgumentError("the model has $(length(m.series)) outputs"))
    length(inputs) == degree && all(i -> i in eachindex(m.unames), inputs) ||
        throw(ArgumentError("give one input for each of the $degree factors, as in inputs=$(Tuple(ones(Int, degree)))"))
    lags isa AbstractUnitRange && !isempty(lags) && issubset(lags, m.ulags) || throw(ArgumentError("choose lags within $(m.ulags)"))
    level = around isa Real ? fill(Float64(around), length(m.unames)) : collect(Float64, around)
    length(level) == length(m.unames) && all(isfinite, level) || throw(ArgumentError("give one finite level for each input"))
    big(length(lags))^degree <= 2^27 || throw(ArgumentError("this kernel has $(big(length(lags))^degree) numbers. Ask for a part, as in lags=$(first(lags)):$(first(lags) + 99)"))
    _warn_level(m, level)
    s = m.series[output]
    offset, late, early = _shift_level(s.basis, s.offset, _kernel_arrays(s.basis, s.weights)..., (level .- m.ucenter) ./ m.uscale)
    degree == 0 && return offset
    unit = prod(i -> m.uscale[i], inputs)
    return _kernel_values(s.basis, late, early, inputs, lags .- (first(m.ulags) - 1)) ./ unit
end

function _warn_level(m, level)
    far = [i for (i, (x, (lo, hi))) in enumerate(zip(level, m.urange)) if !(lo - (hi - lo) / 10 <= x <= hi + (hi - lo) / 10)]
    return isempty(far) || @warn "In the fit $(join(m.unames[far], ", ")) never came near the level around which you ask for the kernels. They are an extrapolation" maxlog = 3
end

coef(m::VolterraModel) = throw(ArgumentError("a Volterra series has kernels instead of a list of coefficients, see kernel(model, 1) to kernel(model, $(m.degree))"))
coefnames(m::VolterraModel) = coef(m)

# --- Doubts about a fit ---

function _volterra_warnings(s, lags, blocks, errors, rest)
    found, b, degree = Symbol[], s.basis, length(s.share)
    # A degree that hardly moves the output may well be uncertain.
    uncertain = any(s.uncertainty[s.share .> 0.1maximum(s.share)] .> 0.5)
    (uncertain || _directions(b, lags, blocks) < min(5, b.counts[1])) && push!(found, :weak_excitation)
    degree > 1 && any(i -> _few_levels(blocks, i, degree), 1:b.inputs) && push!(found, :few_levels)
    # Errors that hardly change from sample to sample look as if the output never forgot an input. Below one percent of the
    # output they do not matter.
    endless = s.correlation > 0.99 && rest > 0.01
    (endless || _tail_share(b, s.weights) > 0.005 || _older_inputs_act(blocks, errors, last(lags))) && push!(found, :short_memory)
    _rough(b, s.smoothness) && push!(found, :rough_kernel)
    rest > 0.01 && _similarity(errors) > 0.3 && push!(found, :dependent_errors)
    return found
end

# Which share of a kernel of this shape is lost, because it takes more functions than there are? A kernel that jumps from one lag
# to the next loses more than the share says.
function _rough(b, smoothness)
    lost = maximum(m -> 1 - b.followed[m]^m, eachindex(b.followed))
    return lost > (smoothness < 1 ? 0.02 : 0.1)
end

# How alike neighbouring errors still are, after the correlation that the fit allowed for.
_similarity(errors) = abs(sum(e -> dot(view(e, 1:(length(e) - 1)), view(e, 2:length(e))), errors)) / max(sum(e -> sum(abs2, e), errors), floatmin())

# In how many independent ways did an input move, as the kernel sees it? A sine has two, noise as many as there are functions.
function _directions(b, lags, blocks)
    size = sqrt.(vec(sum(abs2, b.filters; dims = 1)))
    return minimum(1:b.inputs) do i
        G = sum(d -> (Z = _filtered(view(d.v, i, :), d.samples, lags, b.filters ./ size'); Z'Z), blocks)
        strength = eigvals(Symmetric(G))
        count(>(0.001maximum(strength)), strength)
    end
end

# Do inputs from before the memory, or their squares, still explain a part of the errors? Look at the next ten lags. The output
# has been standardized, so an effect below 0.0001 in the square moves it by less than one percent.
function _older_inputs_act(blocks, errors, memory)
    n, size = sum(length, errors), sum(e -> sum(abs2, e), errors)
    return any(Iterators.product(axes(first(blocks).v, 1), 1:2)) do (i, power)
        share = sum(lag -> _explained(blocks, errors, i, power, lag), (memory + 1):(memory + 10)) / max(size, floatmin())
        # Chance alone gives 10/n, and seldom more than five times that if the input changes slowly.
        share > max(0.02, 60 / n) && share * size / n > 1.0e-4
    end
end
# How much of the squared errors one older input explains.
function _explained(blocks, errors, i, power, lag)
    product = older = 0.0
    for (d, e) in zip(blocks, errors), (k, x) in zip(d.samples, e)
        k > lag || continue
        z = d.v[i, k - lag]^power - (power - 1)
        product += x * z
        older += z^2
    end
    return product^2 / max(older, floatmin())
end

# The share of the squared kernels that lies in the last tenth of the memory.
function _tail_share(b, w)
    n = size(b.filters, 1)
    late, early = _kernel_arrays(b, w)
    energy = zeros(n)
    for i in 1:b.inputs
        energy .+= abs2.(_kernel_values(b, late, early, (i,), 1:n))
        length(late) > 1 && (energy .+= vec(sum(abs2, _kernel_values(b, late, early, (i, i), 1:n); dims = 2)))
    end
    return sum(energy[(n - fld(n, 10) + 1):n]) / max(sum(energy), floatmin())
end

# Two levels of an input cannot show a square: with u either 0 or 1, u^2 is u. Is the highest power a sum of the lower ones?
function _few_levels(blocks, i, degree)
    x = reduce(vcat, [d.v[i, d.samples] for d in blocks])
    A = [a^p for a in x, p in 0:(degree - 1)]
    t = x .^ degree
    return sum(abs2, t - A * (A \ t)) < 0.02 * sum(abs2, t)
end
