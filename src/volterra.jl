# A Volterra series: a model without an equation, whose output is a weighted sum of earlier inputs and of their products.
# The numbers are computed in smooth_kernels.jl, and what the user calls beside `fit` and `kernel` is in input_models.jl.

"""
    Volterra(; ulags, degree=2, contemporaneous=Int[], warmup=0)

A Volterra series: the output is a weighted sum of the last inputs, of the products of two of them, and with `degree=3` of three. The weights are the kernels. [`fit`](@ref) finds them, and [`kernel`](@ref) returns them as arrays.
Take it for a system that forgets its past and whose equation you do not know. See [Describe a system by its response](@ref).

# Keywords
- `ulags`: how far to look back, in samples, as in `ulags=1:200`. You must give it. All lags of the range are used, for every input. Take it longer than the system remembers, since the fit finds out how fast the kernels die out. If the
  output starts to react only after a dead time, begin behind it.
- `degree`: 1 for a linear response, 2 with the products of two inputs, 3 with those of three.
- `contemporaneous=1` allows input 1 of the same instant, so that `ulags` can begin at 0. Name all inputs. Never do this if a controller computes the input from the output, because the fit then finds the controller.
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
    degree isa Integer && !(degree isa Bool) && 1 <= degree <= 3 || throw(ArgumentError("the degree of a Volterra series is 1, 2 or 3"))
    return Volterra(_smooth_lags(ulags, "a Volterra series"), degree, channels, warmup)
end
function _smooth_lags(ulags, what)
    ulags isa Integer && throw(ArgumentError("a single number is no lag list, write ulags=1:$ulags for all lags up to $ulags"))
    ulags isa AbstractUnitRange{<:Integer} && !isempty(ulags) && first(ulags) >= 0 || throw(
        ArgumentError("$what takes one range of lags, as in ulags=1:200, because it runs smoothly from lag to lag. For single lags use NARX")
    )
    length(ulags) <= 2000 || throw(ArgumentError("$(length(ulags)) lags are too many, 2000 are possible. Take means of the readings first, as in downsample(d, 10)"))
    return UnitRange{Int}(ulags)
end

"""
    SmoothDecay(; decay=nothing, smoothness=nothing, functions=(200, 25, 10))

How [`fit`](@ref) estimates a [`Volterra`](@ref) series: with kernels that die out and change little from one lag to the next. How fast and how smoothly they do so, and how much of the output is noise, is found from the
recording itself, by the largest marginal likelihood. You need not hold back data for it.

# Keywords
- `decay`, `smoothness`: what the fit expects of a kernel, in samples, if you want to set it yourself. The expected size falls to a third in `decay` samples, and lags that are `smoothness` samples apart are still alike.
- `functions`: a kernel is a sum of at most this many smooth functions, for degree 1, 2 and 3. Several inputs share them. More of them take more time and seldom help.

The idea is that of Birpoutsoukis, Marconato, Lataire and Schoukens, [2017](https://doi.org/10.1016/j.automatica.2017.04.014).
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
    memory::Int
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

- `series`: for each output an object with these fields.
  - `share`: how much each degree moves the output, relative to the movement of the output.
  - `uncertainty`: the likely error of the kernels of each degree, relative to their size, so 0.1 means 10 %. It is one number for all inputs together.
  - `noise`: the typical size of what the model does not explain, in the unit of the output. `correlation`: how alike two neighbouring errors are, from 0 to 1.
  - `memory`: the lag after which less than 1 % of the squared kernels is left.
  - `warnings`: see [Warnings and what to do](@ref).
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
    ds, w, scaling, ignored = _prepare_smooth(spec, records, weighting)
    d = first(ds)
    series = [_fit_series(spec, ds, method, weighting, scaling, w, j) for j in eachindex(d.ynames)]
    isempty(ignored) || foreach(s -> push!(s.warnings, :variation_ignored), series)
    return VolterraModel(
        series, spec.ulags, spec.degree, w, d.Ts, copy(d.ynames), copy(d.unames), copy(d.yunits), copy(d.uunits),
        copy(d.availability), copy(spec.contemporaneous), scaling.ucenter, scaling.uscale, _input_ranges(ds)
    )
end

_least_samples(::Volterra) = 30

# Check the records and standardize them.
function _prepare_smooth(spec, records, weighting)
    weighting in (:rows, :records) || throw(ArgumentError("weighting must be :rows or :records"))
    ds = _records(records)
    _, w = _resolve(spec, first(ds))
    all(d -> length(d) > w + 1, ds) || throw(ArgumentError("a record is too short for this memory" * _short_hint(ds, w + 2)))
    usable = sum(d -> length(d) - w - 1, ds)
    least = _least_samples(spec)
    usable >= least || throw(EstimationError(:unidentified, "only $usable samples are left after the first $(w + 1) of each recording, $least are the least. Record longer, or take fewer lags"))
    scaling, ignored = _channel_scaling(ds)
    all(i -> scaling.uscale[i] == 1 && all(d -> allequal(view(d.u, i, :)), ds), eachindex(scaling.unames)) &&
        throw(EstimationError(:unidentified, "the input never changes, so its effect cannot be seen"))
    return ds, w, scaling, ignored
end
_input_ranges(ds) = [Float64.((minimum(x -> minimum(view(x.u, i, :)), ds), maximum(x -> maximum(view(x.u, i, :)), ds))) for i in axes(first(ds).u, 1)]

_standardized(u, center, scale) = (Float64.(u) .- center) ./ scale

# Shared among the inputs, or the work would explode with their number.
_function_counts(functions, nu) = [m == 1 ? max(min(f, 25), cld(f, nu)) : cld(f, nu) for (m, f) in enumerate(functions)]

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
    counts = _function_counts(method.functions[1:spec.degree], nu)
    fitted = _choose_fit(method, lags, nu, counts, blocks)
    b, weights = fitted.basis, fitted.found.w
    energy = _energy_by_lag(b, weights)
    center, scale = scaling.ycenter[j], scaling.yscale[j]
    s = VolterraSeries(
        b, center + scale * fitted.offset, scale .* weights, _memory_end(lags, energy), fitted.smoothness, _similarity(fitted.errors), scale * _unexplained(fitted),
        _spread_of_columns(fitted.parts), hypot.(_kernel_uncertainty(b, fitted.found), fitted.unsettled), Symbol[]
    )
    append!(s.warnings, _volterra_warnings(s, lags, blocks, _whitened_errors(fitted), energy, _unexplained(fitted)))
    fitted.feedback && !(:feedback in s.warnings) && push!(s.warnings, :feedback)
    return s
end

# Neighbouring errors can be alike for three reasons. If the noise changes slowly, a fit that allows for it finds much better
# kernels. The same holds if a controller answers the output. If the model misses something that the inputs do, that fit takes the
# effect for noise and bends the kernels, and a plain fit is the better choice. Free runs over samples that were held back tell
# the first case from the last. In a loop they mislead, since the input knows the noise, so look for a controller before.
function _choose_fit(method, lags, nu, counts, blocks)
    n = length(lags)
    # Some 10,000 samples from all over the recordings are enough to find the settings.
    trials = _Trials(method, lags, nu, counts, _some_blocks(blocks))
    start = _coarse_shape(shape -> _score(trials, shape, 0.0), n)
    rough = _coarse_correlation(c -> _score(trials, start, c))
    shape = _fine_shape(x -> _score(trials, x, rough), n, start)
    correlation = _fine_correlation(c -> _score(trials, shape, c), rough)
    estimate(shape, correlation, data) = _fit_kernels(_given(method, shape), correlation, lags, nu, counts, data)
    slow = estimate(shape, correlation, blocks)
    slow = (; slow..., unsettled = _unsettled(trials, shape, rough), feedback = false)
    correlation > 0.2 || return slow
    plain = _fine_shape(x -> _score(trials, x, 0.0), n, start)
    held_back(shape, correlation) = (a, b) -> _free_run(estimate(shape, correlation, a), lags, b).errors
    keep_plain, feedback = _plain_is_better(_whitened_errors(slow), held_back(shape, correlation), held_back(plain, 0.0), blocks, lags)
    keep_plain || return (; slow..., feedback)
    return (; estimate(plain, 0.0, blocks)..., unsettled = _unsettled(trials, plain, 0.0), feedback = false)
end
# `slow` and `plain` fit the first data and return their errors in a free run over the second. `white` has the errors of the fit
# that allows for slow noise. Return whether the plain fit is the better one, and whether a controller was found.
function _plain_is_better(white, slow, plain, blocks, lags)
    _answers(blocks, white, lags) && return false, true
    a, b = _halves(blocks)
    missed(f) = _root_mean_square([f(a, b); f(b, a)])
    return missed(slow) > 1.1missed(plain), false
end
_some_blocks(blocks) = blocks[1:max(1, fld(sum(d -> length(d.samples), blocks), _SEARCH_ROWS)):end]
function _halves(blocks)
    cut(d) = fld(first(d.samples) + last(d.samples), 2)
    part(d, samples) = _KernelBlock(d.v, d.y, samples, d.weight)
    long = filter(d -> length(d.samples) > 1, blocks)
    return [part(d, first(d.samples):cut(d)) for d in long], [part(d, (cut(d) + 1):last(d.samples)) for d in long]
end
_given(method, shape) = (something(method.decay, shape[1]), something(method.smoothness, shape[2]))

# All settings that the search has tried, with the weights that belong to them.
struct _Trials
    method::SmoothDecay
    lags::UnitRange{Int}
    inputs::Int
    counts::Vector{Int}
    blocks::Vector{_KernelBlock}
    known::Dict{NTuple{3, Float64}, @NamedTuple{score::Float64, basis::_KernelBasis, w::Vector{Float64}}}
end
# Fewer products are enough to find the shape, and much faster.
function _Trials(method::SmoothDecay, lags, inputs, counts, blocks)
    few = min.(counts, _function_counts((100, 15, 7)[1:length(counts)], inputs))
    return _Trials(method, lags, inputs, few, blocks, Dict())
end
function _score(trials, shape, correlation)
    shape = _given(trials.method, shape)
    trial = get!(trials.known, (shape..., correlation)) do
        b = _kernel_basis(length(trials.lags), trials.inputs, shape..., trials.counts; limit = 400)
        # A difference of 0.05 in the logarithm of the likelihood decides nothing.
        found = _shrink(_kernel_moments(b, trials.lags, trials.blocks, correlation), first(_groups(b)); tolerance = 0.05)
        (; found.score, basis = b, found.w)
    end
    return trial.score
end

# An input that changes slowly does not show how smooth the kernels are, nor whether a product was formed before the memory or
# behind it. Then other settings are as likely as the best one, with other kernels. Return how far these lie from the best, for
# each degree, relative to its size.
function _unsettled(trials, shape, correlation)
    best = trials.known[(_given(trials.method, shape)..., correlation)]
    others = [t for (setting, t) in trials.known if setting[3] == correlation && t.score > best.score - 5]
    append!(others, _simpler(trials, best, correlation))
    likely = [exp(min(t.score - best.score, 0.0)) for t in others]
    n = length(trials.lags)
    return map(eachindex(trials.counts)) do m
        lags = 1:(m == 1 ? 1 : cld(n, 30)):n
        reference = _all_kernels(best, m, lags)
        size = sum(abs2, reference)
        size > 0 ? sqrt(sum(((p, t),) -> p * sum(abs2, _all_kernels(t, m, lags) .- reference), zip(likely, others)) / sum(likely) / size) : 0.0
    end
end
# The same fit without one of the groups of products.
function _simpler(trials, best, correlation)
    groups = first(_groups(best.basis))
    M = _kernel_moments(best.basis, trials.lags, trials.blocks, correlation)
    return map(groups[2:end]) do g
        G, b = copy(M.G), copy(M.b)
        G[g, :] .= 0.0
        G[:, g] .= 0.0
        b[g] .= 0.0
        found = _shrink(_KernelMoments(G, M.energy, b, M.yy, M.n, M.means, M.ymean), groups; tolerance = 0.05)
        (; found.score, best.basis, found.w)
    end
end
function _all_kernels(trial, m, lags)
    b = trial.basis
    arrays = _kernel_arrays(b, trial.w)
    return reduce(vcat, [sqrt(_orders(t)) .* vec(_kernel_values(b, arrays..., t, lags)) for t in _tuples(b.inputs, m)])
end

function _fit_kernels((decay, smoothness), correlation, lags, nu, counts, blocks)
    basis = _kernel_basis(length(lags), nu, decay, smoothness, counts)
    M = _kernel_moments(basis, lags, blocks, correlation)
    found = _shrink(M, first(_groups(basis)))
    offset = (M.ymean - dot(M.means, found.w)) / (1 - correlation)
    return _free_run((; basis, found, offset, decay, smoothness, correlation), lags, blocks)
end
# What each degree adds, and the errors of the sum, for each block with the sample before the first.
function _free_run(fitted, lags, blocks)
    parts = [_degree_response(fitted.basis, fitted.found.w, d.v, _with_neighbour(d), lags) for d in blocks]
    errors = [d.y[_with_neighbour(d)] .- fitted.offset .- vec(sum(p; dims = 2)) for (d, p) in zip(blocks, parts)]
    return (; fitted..., parts, errors)
end
# The errors without what they have in common with their neighbours.
_whitened_errors(fitted; correlation = _similarity(fitted.errors)) = [_whitened(e, correlation) for e in fitted.errors]
_root_mean_square(errors) = sqrt(sum(e -> sum(abs2, e), errors) / sum(length, errors))
# The errors of the fit are a little too small, because the weights have adapted to them. The size of the noise allows for it.
function _unexplained(fitted)
    white = _root_mean_square(_whitened_errors(fitted; correlation = fitted.correlation))
    return white > 0 ? _root_mean_square(fitted.errors) * sqrt(fitted.found.noise) / white : 0.0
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
- `kernel(model, 1)` is a vector, the response to a small push for one sample: what it adds to the output so many samples later, for each unit of the input.
- `kernel(model, 2)` is a symmetric matrix. Two pushes of the size `p` and `q` that lie `a` and `b` samples back add `2h2[a, b]*p*q` to the sum of their responses, since `(a, b)` and `(b, a)` both count. The diagonal belongs to a single
  push, which adds `h2[a, a]*p^2`.

The model is the sum over all entries: `y[k] = h0 + sum(h1[a] * x[k-a]) + sum(h2[a, b] * x[k-a] * x[k-b])`, where `x` is the input minus `around`, by default its mean in the fit. The same series can be written around any other
level, and `around=0` gives the form of the textbooks. The unit is that of the output divided by those of the inputs.

A level that the input never came near is an extrapolation, and a warning says so.

With several inputs `inputs=(1, 2)` asks for the products of input 1 and input 2. The sum above then runs over all pairs, `(1, 2)` as well as `(2, 1)`. `lags=1:50` returns a part.
"""
function kernel(m::VolterraModel, degree::Integer; inputs = ones(Int, degree), output::Integer = 1, around = m.ucenter, lags = m.ulags)
    0 <= degree <= m.degree || throw(ArgumentError("this series has the kernels 0 to $(m.degree)"))
    _check_output(m, output)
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

_check_output(m, output) = output in eachindex(m.series) || throw(ArgumentError("the model has $(length(m.series)) output$(length(m.series) == 1 ? "" : "s")"))
function _warn_level(m, level)
    far = [i for (i, (x, (lo, hi))) in enumerate(zip(level, m.urange)) if !(lo - (hi - lo) / 10 <= x <= hi + (hi - lo) / 10)]
    return isempty(far) || @warn "In the fit $(join(m.unames[far], ", ")) never came near the level around which you ask for the kernels. They are an extrapolation"
end

coef(m::VolterraModel) = throw(ArgumentError("a Volterra series has kernels instead of a list of coefficients, see kernel(model, 1) to kernel(model, $(m.degree))"))
coefnames(m::VolterraModel) = coef(m)

# --- Doubts about a fit ---

function _volterra_warnings(s, lags, blocks, white, energy, rest)
    found, b, degree = Symbol[], s.basis, length(s.share)
    # A degree that hardly moves the output may well be uncertain.
    uncertain = any(s.uncertainty[s.share .> 0.1maximum(s.share)] .> 0.4)
    (uncertain || _directions(b, lags, blocks) < min(5, b.counts[1])) && push!(found, :weak_excitation)
    degree > 1 && any(i -> _few_levels(blocks, i, degree), 1:b.inputs) && push!(found, :few_levels)
    _rough(b, s.smoothness) && push!(found, :rough_kernel)
    return append!(found, _error_warnings(s.correlation, lags, blocks, white, energy, rest))
end

# What the errors of a model tell that reads only the inputs. `white` has them without what they have in common with their
# neighbours, `energy` the squares of the kernels for each lag, and `rest` is the size of the errors relative to the output. Below
# one percent they do not matter.
function _error_warnings(correlation, lags, blocks, white, energy, rest)
    found = Symbol[]
    # Errors that hardly change from sample to sample look as if the output never forgot an input.
    endless = correlation > 0.99 && rest > 0.01
    tail = sum(energy[(end - fld(length(energy), 10) + 1):end]) > 0.005sum(energy)
    (endless || tail || _others_act(blocks, white, last(lags) .+ (1:10))) && push!(found, :short_memory)
    _skipped_act(blocks, white, lags) && push!(found, :late_start)
    correlation > 0.3 && rest > 0.01 && push!(found, :dependent_errors)
    _answers(blocks, white, lags) && push!(found, :feedback)
    return found
end

# Which share of a kernel of this shape is lost, because it takes more functions than there are? A kernel that jumps from one lag
# to the next loses more than the share says.
function _rough(b, smoothness)
    lost = maximum(m -> 1 - b.followed[m]^m, eachindex(b.followed))
    return lost > (smoothness < 1 ? 0.02 : 0.1)
end

# How alike neighbouring errors are, between 0 and 1.
_similarity(errors) = clamp(sum(e -> dot(view(e, 1:(length(e) - 1)), view(e, 2:length(e))), errors) / max(sum(e -> sum(abs2, e), errors), floatmin()), 0.0, 1.0)

# In how many independent ways did an input move, as the kernel sees it? A sine has two, noise as many as there are functions.
function _directions(b, lags, blocks)
    size = sqrt.(vec(sum(abs2, b.filters; dims = 1)))
    return minimum(1:b.inputs) do i
        G = sum(d -> (Z = _filtered(view(d.v, i, :), d.samples, lags, b.filters ./ size'); Z'Z), blocks)
        strength = eigvals(Symmetric(G))
        count(>(0.001maximum(strength)), strength)
    end
end

# Do inputs at other lags, or their squares, still explain a part of the errors? The output has been standardized, so an effect
# below 0.0001 in the square moves it by less than one percent.
function _others_act(blocks, errors, lags; surprise = 6)
    isempty(lags) && return false
    n, size = sum(length, errors), sum(e -> sum(abs2, e), errors)
    return any(Iterators.product(axes(first(blocks).v, 1), 1:2)) do (i, power)
        share = sum(lag -> _explained(blocks, errors, i, power, lag), lags) / max(size, floatmin())
        # Chance alone gives 1/n for each lag, and more if the input changes slowly.
        share > max(0.02, surprise * length(lags) / n) && share * size / n > 1.0e-4
    end
end
# How much of the squared errors the input at one other lag explains.
function _explained(blocks, errors, i, power, lag)
    product = other = 0.0
    for (d, e) in zip(blocks, errors), (k, x) in zip(d.samples, e)
        1 <= k - lag <= size(d.v, 2) || continue
        z = d.v[i, k - lag]^power - (power - 1)
        product += x * z
        other += z^2
    end
    return product^2 / max(other, floatmin())
end

_skipped_act(blocks, errors, lags) = _others_act(blocks, errors, max(1, first(lags) - 50):(first(lags) - 1))

# Does the input answer the output? The past cannot depend on what is new in the inputs that come later, unless a controller
# computes them from it. New is what the last ten samples of all inputs do not foretell. That is only roughly so if an input moves
# in steps. Lags that were left out can then look like a controller, so rule them out first.
function _answers(blocks, errors, lags)
    _skipped_act(blocks, errors, lags) && return false
    past(v, k) = vec(view(v, :, (k - 1):-1:(k - 10)))
    usable = [filter(k -> k > 10, d.samples) for d in blocks]
    sum(length, usable) > 30size(first(blocks).v, 1) || return false
    X = reduce(vcat, [stack(k -> past(d.v, k), s; dims = 1) for (d, s) in zip(blocks, usable) if !isempty(s)])
    Z = reduce(hcat, [d.v[:, s] for (d, s) in zip(blocks, usable)])
    foretold = X \ Z'
    news = map(blocks) do d
        w = zeros(size(d.v))
        foreach(k -> w[:, k] = d.v[:, k] - foretold' * past(d.v, k), 11:size(w, 2))
        spread = sqrt.(sum(abs2, w; dims = 2) ./ size(w, 2))
        _KernelBlock(w ./ max.(spread, floatmin()), d.y, d.samples, d.weight)
    end
    return _others_act(news, errors, -10:0; surprise = 10)
end

# The lag after which less than one percent of the squares is left.
_memory_end(lags, energy) = first(lags) - 1 + something(findfirst(>=(0.99sum(energy)), cumsum(energy)), length(lags))

# The squares of the kernels, summed for each lag.
function _energy_by_lag(b, w)
    n = size(b.filters, 1)
    late, early = _kernel_arrays(b, w)
    energy = zeros(n)
    for i in 1:b.inputs
        energy .+= abs2.(_kernel_values(b, late, early, (i,), 1:n))
        length(late) > 1 && (energy .+= vec(sum(abs2, _kernel_values(b, late, early, (i, i), 1:n); dims = 2)))
    end
    return energy
end

# Two levels of an input cannot show a square: with u either 0 or 1, u^2 is u. Is the highest power a sum of the lower ones?
function _few_levels(blocks, i, degree)
    x = reduce(vcat, [d.v[i, d.samples] for d in blocks])
    A = [a^p for a in x, p in 0:(degree - 1)]
    t = x .^ degree
    return sum(abs2, t - A * (A \ t)) < 0.02 * sum(abs2, t)
end
