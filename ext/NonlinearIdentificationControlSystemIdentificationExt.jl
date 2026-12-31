module NonlinearIdentificationControlSystemIdentificationExt

import NonlinearIdentification as NI
import ControlSystemIdentification as CSI

# InputOutputData may contain a matrix, a scalar series or a vector of channel vectors.
channels(x::AbstractMatrix) = Matrix(x)
channels(x::AbstractVector{<:Real}) = reshape(copy(x), 1, :)
function channels(x::AbstractVector{<:AbstractVector})
    isempty(x) && throw(ArgumentError("An identification record must contain observations"))
    return stack(x)
end

"""
    NonlinearIdentification.Experiment(d::ControlSystemIdentification.InputOutputData; id="record", ...)

Copy a time-domain JuliaControl record. Supply optional names, units and availability
explicitly. A known sample period is required. Time is the second matrix axis.
"""
function NI.Experiment(d::CSI.InputOutputData; id = "record", kwargs...)
    d.Ts === nothing && throw(ArgumentError("JuliaControl data requires a known sample period"))
    haskey(kwargs, :orientation) && throw(ArgumentError("JuliaControl data is already channels × samples"))
    return NI.Experiment(channels(d.y), channels(d.u), d.Ts; id, kwargs...)
end

"""
    ControlSystemIdentification.iddata(d::NonlinearIdentification.Experiment)

Copy y, u and Ts. Preserve record identity, timestamps and other metadata separately. The copy also
forgets in what precision the signals were recorded, which rank decisions need. So fit the
`Experiment` itself, and do not make a new one from the copy.
"""
function CSI.iddata(d::NI.Experiment)
    # The array overload of iddata may transpose short multichannel records.
    # Construct the concrete type because the experiment already fixes both axes.
    return CSI.InputOutputData(copy(d.y), copy(d.u), d.Ts)
end

end
