# A block model: a curve and a memory, one after the other. What the user calls is here, the numbers are in curve_memory.jl.

"""
    Blocks(; ulags, curve, contemporaneous=Int[], warmup=0)

A model of one input that consists of a curve and a linear memory. Take it if you know, or suspect, that a system bends its input or its output at one place, such as a valve, a saturating actuator or a sensor, and is linear otherwise.
[`fit`](@ref) finds the shape of the curve and the memory. See [Find a curve and a memory](@ref).

- `curve=:before`: the curve comes first, then the memory. The books call it a Hammerstein model. Example: an actuator that saturates and drives a slow process.
- `curve=:after`: the memory comes first, then the curve, a Wiener model. Example: a slow process that is seen by a sensor with a bent characteristic.

If you do not know which, compare both with [`tune`](@ref).

# Keywords
- `ulags`, `contemporaneous` and `warmup` as in [`Volterra`](@ref). You must give `ulags`, as in `ulags=1:100`. Take the range longer than the system remembers.
"""
struct Blocks
    ulags::UnitRange{Int}
    curve::Symbol
    contemporaneous::Vector{Int}
    warmup::Int
end
function Blocks(; ulags, curve = nothing, contemporaneous = Int[], warmup = 0)
    channels = _checkoptions(contemporaneous, warmup)
    curve in (:before, :after) || throw(ArgumentError("choose curve=:before if the input is bent before the memory, or curve=:after if the result is bent"))
    return Blocks(_smooth_lags(ulags, "a memory"), curve, channels, warmup)
end
Base.broadcastable(x::Blocks) = Ref(x)

# The curve and the memory of one output. `model` works with standardized signals, all other fields are in the units of the records.
struct BlockSeries
    model::_FixedCurve
    center::Float64
    scale::Float64
    kernel::Vector{Float64}
    input::Vector{Float64}
    output::Vector{Float64}
    error::Vector{Float64}
    uncertainty::Float64
    steady::Bool
    memory::Int
    correlation::Float64
    noise::Float64
    warnings::Vector{Symbol}
end

"""
    BlockModel

A fitted [`Blocks`](@ref) model. Print it for a summary, read it with [`curve`](@ref) and [`kernel`](@ref), draw it with `plot(model)`, and use it with [`predict`](@ref), [`simulate`](@ref), [`forecast`](@ref) and
[`scorecard`](@ref) like an equation.

- `series`: for each output an object with these fields.
  - `kernel`: the memory, one number for each lag. `uncertainty`: its likely error, relative to its size.
  - `input`, `output`, `error`: points of the curve and their likely error (one standard deviation).
  - `steady`: whether the recording shows where the output settles if the input stays constant. If it is `false`, the numbers of the memory add up to about zero, and the size and the sign of the curve are a convention.
  - `noise`, `correlation`, `memory` and `warnings`: as in a [`VolterraModel`](@ref).
- `ulags`, `curve`: as in [`Blocks`](@ref). `warmup`: how many earlier inputs the model needs. `urange`: the smallest and largest value of the input in the fit.
- `Ts`, `ynames`, `unames`, `yunits`, `uunits`, `availability` and `contemporaneous`: the channels, as in [`Model`](@ref).
"""
struct BlockModel <: InputModel
    series::Vector{BlockSeries}
    ulags::UnitRange{Int}
    curve::Symbol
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
_least_samples(::Blocks) = 100      # a curve needs more
_input_lags(m::BlockModel) = [collect(m.ulags)]
_equations(m::BlockModel) = m.series

function _resolve(s::Blocks, d)
    length(d.unames) == 1 || throw(
        ArgumentError(
            "a block model has one input, and this recording has $(length(d.unames)). " *
                (isempty(d.unames) ? "For a recording without one use NARX" : "Make a recording with the one that matters, or take a Volterra series for all of them")
        )
    )
    return _resolve(Volterra(s.ulags, 1, s.contemporaneous, s.warmup), d)
end
_tuning_candidate(s::Blocks, method, terms = nothing, guard = s.warmup) = Blocks(s.ulags, s.curve, copy(s.contemporaneous), guard), method

"""
    fit(spec::Blocks, records, method=SmoothDecay(); weighting=:rows)

Find the curve and the memory of a [`Blocks`](@ref) model and return a [`BlockModel`](@ref). `records` is one [`Experiment`](@ref) or a vector of them. The memory is estimated as in a [`Volterra`](@ref) series. Of the curve the fit
expects only that it has no jumps.

```jldoctest
julia> u = [2sin(k^2) for k in 1:600]; y = zeros(600);

julia> for k in 2:600; y[k] = 0.8y[k-1] + 0.2tanh(u[k-1]); end

julia> m = fit(Blocks(ulags=1:40, curve=:before), Experiment(y, u, 0.1));

julia> round.(curve(m, [-1, 0.5, 1]); digits=2)
3-element Vector{Float64}:
 -0.76
  0.46
  0.76
```
"""
function fit(spec::Blocks, records, method::SmoothDecay = SmoothDecay(); kwargs...)
    _check_keywords(:fit, (:weighting,), kwargs, "Options of the method go to it, as in SmoothDecay(functions=(100, 25, 10)).")
    return _fit_blocks(spec, records, method; kwargs...)
end
function _fit_blocks(spec, records, method; weighting = :rows)
    ds, w, scaling, ignored = _prepare_smooth(spec, records, weighting)
    d = first(ds)
    series = [_fit_block(spec, method, _kernel_blocks(ds, weighting, scaling, w, j), scaling, j) for j in eachindex(d.ynames)]
    isempty(ignored) || foreach(s -> push!(s.warnings, :variation_ignored), series)
    return BlockModel(
        series, spec.ulags, spec.curve, w, d.Ts, copy(d.ynames), copy(d.unames), copy(d.yunits), copy(d.uunits),
        copy(d.availability), copy(spec.contemporaneous), scaling.ucenter, scaling.uscale, _input_ranges(ds)
    )
end
function _fit_block(spec, method, blocks, scaling, j)
    lags = spec.ulags
    # The series shows how fast the memory dies out, and where to begin.
    series = _choose_fit(method, lags, 1, _function_counts(method.functions[1:2], 1), blocks)
    f, feedback = _choose_curve(spec.curve === :before, method, series, lags, blocks)
    joint = _joint_fit(f, blocks)
    found = _curve_and_errors(f, joint)
    center, scale, ucenter, uscale = scaling.ycenter[j], scaling.yscale[j], scaling.ucenter[1], scaling.uscale[1]
    errors = _curve_errors(f.m, blocks)
    # The errors of the fit are a little too small, because the weights have adapted to them.
    similar, rest = _similarity(errors), _root_mean_square(errors) / sqrt(max(1 - joint.settled_weights / joint.n, 0.1))
    energy = abs2.(found.kernel)
    s = BlockSeries(
        _fixed(f.m), center, scale, found.kernel, ucenter .+ uscale .* found.input, center .+ scale .* found.output, scale .* found.error,
        found.likely, found.steady, _memory_end(lags, energy), similar, scale * rest, Symbol[]
    )
    vague = found.likely > 0.4 || _root_mean_square([found.error]) > 0.4_root_mean_square([found.output .- sum(found.output) / _CURVE_POINTS])
    still = _directions(series.basis, lags, blocks) < min(5, series.basis.counts[1]) || _samples_on_slopes(f.m, blocks) < 100
    (vague || still) && push!(s.warnings, :weak_excitation)
    _has_gap(f.m, blocks) && push!(s.warnings, :few_levels)
    f.settled || push!(s.warnings, :not_converged)
    append!(s.warnings, _error_warnings(similar, lags, blocks, [_whitened(e, similar) for e in errors], energy, rest))
    feedback && !(:feedback in s.warnings) && push!(s.warnings, :feedback)
    return s
end

function _response(m::BlockModel, u, samples)
    v = vec(_standardized(u, m.ucenter, m.uscale))
    y = Matrix{Float64}(undef, length(m.series), length(samples))
    for (row, s) in zip(eachrow(y), m.series), part in _row_blocks(eachindex(samples))
        row[part] = s.center .+ s.scale .* _fixed_output(s.model, v, samples[part], m.ulags)
    end
    return y
end

# Behind the memory the curve can leave its range although every input stays within its own.
function _leaves_range(m::BlockModel, u, samples)
    invoke(_leaves_range, Tuple{InputModel, Any, Any}, m, u, samples) && return true
    m.curve === :before && return false
    v = vec(_standardized(u, m.ucenter, m.uscale))
    return any(m.series) do s
        slack = (s.model.high - s.model.low) / 10
        any(x -> x < s.model.low - slack || x > s.model.high + slack, _filtered(v, samples, m.ulags, s.model.memory))
    end
end

"""
    curve(model; output=1)
    curve(model, x; output=1)

The curve of a [`BlockModel`](@ref): where the output settles if the input stays at a constant value.

The first form returns a table with 101 points over the range of the fit and the columns `input`, `output` and `error`, the likely error (one standard deviation). The second returns the output for one input `x` or a vector of them.
Outside the range of the fit the curve goes straight on, which is a guess, and a warning says so.

If the numbers of the memory add up to about zero, `model.series[1].steady` is `false`. Then only the shape of the curve is known. Its size and its sign are a convention, see [`kernel`](@ref).
"""
function curve(m::BlockModel; output::Integer = 1)
    _check_output(m, output)
    s = m.series[output]
    return Table(:curve, [(; input, output, error) for (input, output, error) in zip(s.input, s.output, s.error)])
end
function curve(m::BlockModel, x; output::Integer = 1)
    _check_output(m, output)
    s = m.series[output]
    low, high = s.input[1], s.input[end]
    slack = (high - low) / 100
    all(v -> low - slack <= v <= high + slack, x) || @warn "In the fit the curve saw values from $(_digits(low)) to $(_digits(high)) only. Outside it is a guess"
    return map(v -> _between(s.output, low, high, v), x)
end

"""
    kernel(model::BlockModel; output=1, lags=model.ulags)

The memory of a [`BlockModel`](@ref): how the response to one push spreads over the lags. The numbers add up to one, so that [`curve`](@ref) has the size of the response and `kernel` its course. If they add up to about zero, as in a
sensor that shows only changes, their sizes add up to one instead, and the largest number is positive.
"""
function kernel(m::BlockModel; output::Integer = 1, lags = m.ulags)
    _check_output(m, output)
    lags isa AbstractUnitRange && !isempty(lags) && issubset(lags, m.ulags) || throw(ArgumentError("choose lags within $(m.ulags)"))
    return m.series[output].kernel[lags .- (first(m.ulags) - 1)]
end

kernel(m::BlockModel, degree::Integer; kwargs...) = degree == 1 ? kernel(m; kwargs...) :
    throw(ArgumentError("a block model has one memory, see kernel(model). Its curve is in curve(model)"))

coef(m::BlockModel) = throw(ArgumentError("a block model has a curve and a memory instead of a list of coefficients, see curve(model) and kernel(model)"))
coefnames(m::BlockModel) = coef(m)
