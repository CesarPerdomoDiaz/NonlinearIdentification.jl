# Run this file explicitly from an environment with NonlinearIdentification.
# Keep equilibrium_ss.jl beside it. Including this file only defines the example.
module HeaterExample

import NonlinearIdentification
const NI = NonlinearIdentification
include("equilibrium_ss.jl")
using .LocalModels: equilibrium_ss

# A half-second sample, 4 ohm heater and 4 J/K thermal capacity. Heat loss
# conductance in W/K is 1 + 0.5 * flow, with flow in litres per second.
function heater(; voltage=6.0, flow=2.0)
    power = voltage^2 / 4
    ybar = [power / (1 + 0.5*flow), power]   # rise above ambient, electrical power
    ubar = [voltage, flow]
    # The single equilibrium column supplies metadata and the reset at k = -1.
    reset = NI.Experiment(reshape(ybar,2,1), reshape(ubar,2,1), 0.5;
        ynames=["rise","power"], yunits=["K","W"],
        unames=["voltage","flow"], uunits=["V","L/s"], availability=:scheduled)
    rise, watts = NI.Y(1,1), NI.Y(1,2)
    spec = NI.NARX([[rise, watts, rise*NI.U(1,2)], [NI.U(0,1)^2]];
                   contemporaneous=[1])
    # Expanded discrete law. `fitted` attaches known coefficients without estimation.
    model = NI.fitted(spec, reset, (rise=[0.875,0.125,-0.0625], power=[0.25]))
    L = equilibrium_ss(model; ybar, ubar)
    (; model, reset, L)
end

# Independent physical recurrence in absolute units. No model objects, lag
# registers or Jacobians enter this calculation. Report before storing heat.
function physical_response(rise, u)
    y = zeros(2,size(u,2))
    for k in axes(u,2)
        voltage, flow = u[:,k]
        power = voltage^2 / 4
        y[1,k], y[2,k] = rise, power
        heat_loss = (1 + 0.5*flow)*rise
        rise += 0.5*(power - heat_loss)/4
    end
    y
end

# Absolute inputs and outputs. Zero deviations mean equilibrium prehistory.
function linear_response(L, u)
    size(u,1) == length(L.ubar) || throw(DimensionMismatch("input channel count"))
    x = zeros(size(L.A,1))
    y = zeros(length(L.ybar),size(u,2))
    for k in axes(u,2)
        du = u[:,k] - L.ubar
        y[:,k] = L.ybar + L.C*x + L.D*du
        x = L.A*x + L.B*du
    end
    y
end

const HOLD = 128
const RECOVERY = 32

function pulse(system, dv, df)
    (; model, reset, L) = system
    u = repeat(L.ubar,1,HOLD+RECOVERY)
    u[1,1:HOLD] .+= dv
    u[2,1:HOLD] .+= df
    physical = physical_response(L.ybar[1],u)
    linear = linear_response(L,u)
    # simulate expects the reset input in column 1. Its output there is masked.
    sim = NI.simulate(model,hcat(reset.u,u); history=NI.prefix(reset,1))
    @assert sim.status === :ok && !sim.valid[1] && all(sim.valid[2:end])
    replay_error = maximum(abs,sim.values[:,2:end]-physical)
    @assert replay_error < 1e-12
    peak = vec(maximum(abs,physical-linear; dims=2))
    (; u, physical, linear, peak, replay_error)
end

function demo()
    hot = heater()
    L = hot.L
    println("Equilibrium ", L.ybar, " ", L.yunits, " at ", L.ubar, " ", L.uunits)
    println("Ts = ", L.Ts, " s, D = ", L.D)
    println("scale    peak rise error (K)    peak power error (W)")
    scales = (1.0,0.5,0.25,0.125,-1.0)
    responses = map(scales) do a
        r = pulse(hot,a,-0.5*a)
        println(a, "    ", r.peak[1], "    ", r.peak[2])
        r
    end
    full = first(responses)
    @assert full.physical[:,1] == [4.5,12.25] && full.linear[:,1] == [4.5,12.0]
    @assert abs(full.physical[1,HOLD]-7.0) < 1e-12
    @assert abs(full.linear[1,HOLD]-6.5625) < 1e-12

    # Cancel both individual responses to reveal the mixed finite change.
    voltage_only = pulse(hot,1.0,0.0)
    flow_only = pulse(hot,0.0,-0.5)
    mixed = full.physical - voltage_only.physical - flow_only.physical .+ L.ybar
    @assert mixed[1,1:3] == [0.0,0.0,0.0126953125]
    println("Interaction at 1 s = ", mixed[1,3], " K")

    cold = heater(voltage=0.0)
    start = pulse(cold,1.0,0.0)
    @assert iszero(start.linear) && start.physical[2,1] == 0.25
    println("From 0 V, a 1 V step gives ", start.physical[2,1], " W, linear = ",
            start.linear[2,1], " W")

    # A separate, approximate point from an external solver. Tolerances
    # refer to the one-step residual in K and W. Use the exact point above
    # for the response comparison so a constant bias cannot dominate it.
    approx = L.ybar + [2.0^-10,-2.0^-11]
    accepted = equilibrium_ss(hot.model; ybar=approx, ubar=L.ubar,
                               atol=[0.00031,0.00049], rtol=0.0)
    println("External point residual (K, W) = ", accepted.residual)
    (; hot, scales, responses, voltage_only, flow_only, mixed, cold, start, accepted)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    HeaterExample.demo()
end
