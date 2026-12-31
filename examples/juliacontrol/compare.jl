# Run it as described in examples/README.md.
import NonlinearIdentification as NI
import ControlSystemIdentification as CSI
import LeastSquaresOptim  # activates JuliaControl's nonlinear_pem extension
using StaticArrays: SVector

# A sensor measures 1.4 times the latent state. The actuator saturates.
# The two transition parameters are unknown. Ts denotes one sample interval.
transition(x, u, p, t) = SVector(p[1] * x[1] + p[2] * tanh(u[1]))
measurement(x, u, p, t) = SVector(1.4 * x[1])

function trial(phase)
    Ts = 0.05
    u = [sin(0.13 * k + phase) + sin(0.57 * k) for k in 1:240]
    y = similar(u)
    x = SVector(0.0)
    truth = [0.72, 0.37]
    for k in eachindex(u)
        t = (k - 1) * Ts
        y[k] = only(measurement(x, SVector(u[k]), truth, t))
        x = transition(x, SVector(u[k]), truth, t)
    end
    return CSI.iddata(y, u, Ts)
end

train = NI.Experiment(trial(0.0); id = "identification")
test = NI.Experiment(trial(0.8); id = "validation")

# Express the same physical law directly in measurement coordinates.
terms = NI.Term[NI.Y(1), NI.basis(:saturated, tanh, NI.U(1))]
law = NI.fit(NI.NARX(terms), train, NI.LeastSquares())
println(NI.equation(law))
pred = NI.simulate(law, test.u; history = NI.prefix(test, 1))
targets = 2:240
@assert pred.status === :ok && findall(pred.valid) == targets
observed = vec(test.y)[targets]
direct_rmse = sqrt(sum(abs2, vec(pred.values)[targets] - observed) / length(targets))
@assert direct_rmse ≈ only(NI.metrics(pred, test)).rmse
@assert direct_rmse < 1.0e-10

# Supply dynamics in state coordinates to JuliaControl's UKF-based estimator.
# Small positive covariance matrices are numerical assumptions for this noiseless example.
R1 = fill(1.0e-8, 1, 1)
R2 = fill(1.0e-5, 1, 1)
pem = CSI.nonlinear_pem(
    CSI.iddata(train), transition, measurement,
    [0.62, 0.28], [0.0], R1, R2, 1; optimize_x0 = false
)
println("grey-box parameters = ", pem.p)
println(pem.res)
@assert maximum(abs, pem.p .- [0.72, 0.37]) < 1.0e-3

# Independent open-loop replay from the known reset. No observed test outputs enter.
function replay(p, u, Ts)
    x = SVector(0.0)
    y = Float64[]
    for (k, uk) in enumerate(eachcol(u))
        t = (k - 1) * Ts
        push!(y, only(measurement(x, uk, p, t)))
        x = transition(x, uk, p, t)
    end
    return y
end
sim = replay(pem.p, test.u, test.Ts)
@assert length(sim) == length(test) && sim[1] == test.y[1, 1] == 0
@assert all(isfinite, sim)
rmse = sqrt(sum(abs2, sim[targets] - observed) / length(targets))
println("shared targets = ", targets, ", equation validation RMSE = ", direct_rmse)
println("grey-box validation RMSE = ", rmse)
@assert rmse < 0.01
