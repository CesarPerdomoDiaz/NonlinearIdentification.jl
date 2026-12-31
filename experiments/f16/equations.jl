# The candidate equations, and the free run at the full rate of 400 readings per second.
include("data.jl")

const START = 50        # readings given to every model, and left out of the error, as in the official toolbox
const STEP = 8          # the equations look back in steps of 8 readings, 20 ms. The force stays below 15 Hz.
const LIMIT = 1.0e3     # a run that leaves ±1000 has failed. The training recordings stay below 6.

"""`lags` steps of the acceleration and the force, and all cubic products of the last four steps of the acceleration with the force now and one step ago."""
function library(lags; cubic = true, errors = 0)
    near = [[Y(i) for i in 1:4]; [U(i) for i in 0:1]]
    n = length(near)
    products = [near[a] * near[b] * near[c] for a in 1:n for b in a:n for c in b:n]
    linear = [[Y(i) for i in 1:lags]; [U(i) for i in 0:lags]]
    return NARX([linear; cubic ? products : []; [E(i) for i in 1:errors]]; contemporaneous = [1])
end

"""Every `STEP`th reading."""
every(d) = Experiment(
    d.y[:, STEP:STEP:end], d.u[:, STEP:STEP:end], STEP * d.Ts; id = d.id,
    ynames = "acceleration", unames = "force", uunits = "N"
)

"""The part of a thinned training recording that is fitted: two steady periods of a multisine, or a whole sweep."""
piece(d) = startswith(d.id, "FullMSine") ? Experiment(d, 1025:3072) : d

stretch(t) = t.kind === :mul ? prod(stretch, t.args) : t.kind === :y ? Y(STEP * t.lag) : t.kind === :u ? U(STEP * t.lag) : t

"""The same equation for single readings: every lag times `STEP`. Noise terms are zero in a free run and drop out."""
function fullrate(model, d)
    q = only(model.equations)
    keep = findall(t -> t.kind !== :e, q.terms)
    return Model(NARX([stretch(t) for t in q.terms[keep]]; contemporaneous = [1]), d, q.coefficients[keep])
end

rmse(e) = sqrt(sum(abs2, e) / length(e))

"""Free run of a full-rate model. It gets the forces and the first `START` accelerations. Before the recording the aircraft hangs still, so both are zero there."""
function free_run(model, d)
    n = model.warmup
    still = Experiment([zeros(1, n) d.y[:, 1:START] zeros(1, length(d) - START)], [zeros(1, n) d.u], d.Ts; id = d.id, ynames = "acceleration", unames = "force", uunits = "N")
    return simulate(model, still; start = n + START, limit = LIMIT).values[1, (n + 1):end]
end
function free_run_error(model, d)
    ŷ = free_run(model, d)
    all(isfinite, view(ŷ, (START + 1):length(d))) || return Inf
    return rmse(ŷ[(START + 1):end] - d.y[1, (START + 1):end])
end
