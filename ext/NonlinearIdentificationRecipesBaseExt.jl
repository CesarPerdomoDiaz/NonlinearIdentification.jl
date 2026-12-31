module NonlinearIdentificationRecipesBaseExt

import NonlinearIdentification as NI
using RecipesBase

# A free run follows the inputs by definition. For steps ahead say where the later inputs came from.
function _label(p)
    isnothing(p.horizon) && p.mode === :replay && return "free run"
    what = isnothing(p.horizon) ? "forecast" : p.horizon == 1 ? "1 step ahead" : "$(p.horizon) steps ahead"
    any(>(0), p.input_leads) || return what
    source = p.evidence === :plan ? "planned inputs" : p.evidence === :record ? "recorded inputs" : "given inputs"
    "$what, $source" * (p.lateness > 0 ? " (late within tolerance)" : "")
end

# Draw each series on its own validated clock. In particular a simulation
# has a nominal clock even when the measured timestamps have small jitter.
@recipe function f(p::NI.Prediction, d::NI.Experiment)
    n = length(d)
    length(p.timestamps) == length(p.valid) == n || throw(DimensionMismatch("prediction grid differs"))
    NI._score_window(p, d, p.initialization + 1)
    bad = p.first_invalid
    isnothing(bad) || p.initialization < bad <= n || throw(ArgumentError("invalid failure index"))
    valid = [i > p.initialization && (isnothing(bad) || i < bad) && p.valid[i] &&
             all(isfinite,view(p.values,:,i)) for i in 1:n]
    isolated = any(i -> valid[i] && (i == 1 || !valid[i-1]) && (i == n || !valid[i+1]),1:n)
    ny = size(d.y, 1)
    layout := (ny, 1)
    xguide --> "Time (s)"
    for j in 1:ny
        unit = isempty(d.yunits[j]) ? "" : " ($(d.yunits[j]))"
        guide = d.ynames[j] * unit
        @series begin
            seriestype := :path
            subplot := j
            yguide --> guide
            label --> "measured"
            seriescolor --> :gray60
            copy(d.timestamps), d.y[j, :]
        end
        drawn = p.values[j, :]
        drawn[.!valid] .= NaN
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
            copy(p.timestamps), drawn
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
                [d.timestamps[bad]], [d.y[j,bad]]
            end
        end
    end
end

end
