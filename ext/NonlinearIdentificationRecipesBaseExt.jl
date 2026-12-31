module NonlinearIdentificationRecipesBaseExt

import NonlinearIdentification as NI
using RecipesBase

# A free run follows the inputs by definition. For steps ahead say where the later inputs came from.
function _label(p)
    isnothing(p.horizon) && p.mode === :replay && return "free run"
    what = isnothing(p.horizon) ? "forecast" : p.horizon == 1 ? "1 step ahead" : "$(p.horizon) steps ahead"
    any(>(0), p.input_leads) || return what
    source = p.evidence === :plan ? "planned inputs" : p.evidence === :record ? "recorded inputs" : "given inputs"
    return "$what, $source" * (p.lateness > 0 ? " (late within tolerance)" : "")
end

_guide(name, unit) = isempty(unit) ? name : "$name ($unit)"

# One panel for each channel of a record, outputs first.
@recipe function f(d::NI.Experiment)
    channels = [
        ((d.ynames[i], d.yunits[i], d.y[i, :], :gray60) for i in axes(d.y, 1))...,
        ((d.unames[i], d.uunits[i], d.u[i, :], 2) for i in axes(d.u, 1))...,
    ]
    layout := (length(channels), 1)
    legend --> false
    for (i, (name, unit, values, color)) in enumerate(channels)
        @series begin
            seriestype := :path
            subplot := i
            yguide --> _guide(name, unit)
            xguide --> (i == length(channels) ? "Time (s)" : "")
            seriescolor --> color
            copy(d.timestamps), values
        end
    end
end

# Which targets of a prediction count.
function _valid(p)
    n, bad = length(p.valid), p.first_invalid
    return [i > p.initialization && (isnothing(bad) || i < bad) && p.valid[i] && all(isfinite, view(p.values, :, i)) for i in 1:n]
end
# The rest becomes a gap in the curve.
_drawn(p, j, valid) = [valid[i] ? p.values[j, i] : oftype(p.values[j, i], NaN) for i in eachindex(valid)]

# A prediction alone, for example to add a second model to a picture with `plot!`.
@recipe function f(p::NI.Prediction)
    valid, ny = _valid(p), size(p.values, 1)
    ny > 1 && (layout := (ny, 1))
    xguide --> "Time (s)"
    for j in 1:ny
        @series begin
            seriestype := :path
            ny > 1 && (subplot := j)
            yguide --> _guide(p.ynames[j], p.yunits[j])
            label --> _label(p)
            copy(p.timestamps), _drawn(p, j, valid)
        end
    end
end

# Draw each series on its own validated clock. In particular a simulation
# has a nominal clock even when the measured timestamps have small jitter.
@recipe function f(p::NI.Prediction, d::NI.Experiment)
    n = length(d)
    length(p.timestamps) == length(p.valid) == n || throw(DimensionMismatch("prediction grid differs"))
    NI._score_window(p, d, p.initialization + 1)
    bad = p.first_invalid
    isnothing(bad) || p.initialization < bad <= n || throw(ArgumentError("invalid failure index"))
    valid = _valid(p)
    isolated = any(i -> valid[i] && (i == 1 || !valid[i - 1]) && (i == n || !valid[i + 1]), 1:n)
    ny = size(d.y, 1)
    layout := (ny, 1)
    xguide --> "Time (s)"
    for j in 1:ny
        guide = _guide(d.ynames[j], d.yunits[j])
        @series begin
            seriestype := :path
            subplot := j
            yguide --> guide
            label --> "measured"
            seriescolor --> :gray60
            copy(d.timestamps), d.y[j, :]
        end
        @series begin
            seriestype := :path
            subplot := j
            yguide --> guide
            label --> _label(p)
            seriescolor --> 1
            if isolated
                markershape --> :circle
                markersize --> 3
            end
            copy(p.timestamps), _drawn(p, j, valid)
        end
        if !isnothing(bad)
            # The failed prediction has no y coordinate. Mark the measured
            # target instead, even when an earlier intermediate step failed.
            step = p.failed_step
            detail = isnothing(step) || step == bad ? "" : " (failed at step $step of record)"
            @series begin
                seriestype := :scatter
                subplot := j
                yguide --> guide
                markershape := :xcross
                markercolor := :red
                label --> "first failed target $bad, measured value$detail"
                [d.timestamps[bad]], [d.y[j, bad]]
            end
        end
    end
end

# The curve of a block model with a band of two likely errors, and its memory over time.
@recipe function f(m::NI.BlockModel)
    output = pop!(plotattributes, :output, 1)
    NI._check_output(m, output)
    s = m.series[output]
    layout := (1, 2)
    legend --> false
    @series begin
        seriestype := :path
        subplot := 1
        xguide --> _guide("Constant " * only(m.unames), only(m.uunits))
        yguide --> _guide("Steady " * m.ynames[output], m.yunits[output])
        ribbon --> 2 .* s.error
        fillalpha --> 0.25
        copy(s.input), copy(s.output)
    end
    @series begin
        seriestype := :path
        subplot := 2
        xguide --> "Time after a push (s)"
        yguide --> "Memory"
        shown = first(m.ulags):clamp(ceil(Int, 1.5s.memory), first(m.ulags), last(m.ulags))
        shown .* m.Ts, NI.kernel(m; output, lags = shown)
    end
end

# The kernels of a Volterra series over time: the response to one push of each input, and that to two pushes as a map. The words
# `output`, `inputs` and `lags` mean the same as for `kernel`. Without `lags` the picture ends where the kernels have died out.
@recipe function f(m::NI.VolterraModel)
    output, inputs, lags = pop!(plotattributes, :output, 1), pop!(plotattributes, :inputs, (1, 1)), pop!(plotattributes, :lags, nothing)
    NI._check_output(m, output)
    # A little more than the memory, so that the end can be seen.
    shown = isnothing(lags) ? (first(m.ulags):clamp(ceil(Int, 1.5m.series[output].memory), first(m.ulags), last(m.ulags))) : lags
    layout := (1, min(m.degree, 2))
    time = shown .* m.Ts
    for i in eachindex(m.unames)
        @series begin
            seriestype := :path
            subplot := 1
            xguide --> "Time after a push (s)"
            yguide --> "Kernel 1 of " * m.ynames[output]
            label --> m.unames[i]
            time, NI.kernel(m, 1; inputs = (i,), output, lags = shown)
        end
    end
    if m.degree > 1
        values = NI.kernel(m, 2; inputs, output, lags = shown)
        top = maximum(abs, values)
        @series begin
            seriestype := :heatmap
            subplot := 2
            xguide --> "Time after a push of $(m.unames[inputs[2]]) (s)"
            yguide --> "Time after a push of $(m.unames[inputs[1]]) (s)"
            # White is zero.
            seriescolor --> :balance
            clims --> (top > 0 ? (-top, top) : (-1.0, 1.0))
            time, time, values
        end
    end
end

end
