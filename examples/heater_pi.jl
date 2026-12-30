# Synthetic development tutorial. Run from the package root or include at the REPL.
module HeaterPI

import NonlinearIdentification as NI
using LinearAlgebra: eigvals

const Ts = 2.0                    # s between decisions
const ambient_C = 20.0
const capacity = 50.0             # J/K
const maximum_W = 96.0
const channels = (ynames="body", unames="heater", yunits="°C", uunits="W")

# Synthetic heater. Use kelvin for radiation and watts for every heat flow.
loss_W(T) = 1.5*(T-ambient_C) + 2e-9*((T+273.15)^4 - (ambient_C+273.15)^4)

function heat_step(T, P)
    # Zero-order hold. Integrate the energy balance with eight midpoint steps.
    h = Ts/8
    for _ in 1:8
        mid = T + (h/2)*(P-loss_W(T))/capacity
        T += h*(P-loss_W(mid))/capacity
    end
    T
end

function training_run(id, start_C, levels_W)
    u = repeat(Float64.(levels_W); inner=10)
    y = [start_C]
    for P in u
        push!(y,heat_step(last(y),P))
    end
    # The last input is recorded at the final temperature. U(1) never uses it.
    NI.Experiment(y,[u; last(u)],Ts; id, channels..., availability=:scheduled)
end

function training()
    cold = training_run("cold",20.0,[0,86,24,96,96,15,62,5,74,40,88,30])
    warm = training_run("warm",66.0,[44,12,84,66,8,90,25,48,96,18,0,66])
    [cold,warm]
end

terms() = [NI.constant(),NI.Y(1),NI.Y(1)^2,NI.U(1)]
identify() = NI.fit(NI.NARX(terms()),training())

# A strictly proper one-lag equation needs exactly the current T and applied P.
function model_step(m,T,P)
    d = NI.Experiment([T],[P],Ts; channels...)
    p = NI.forecast(m,d; horizon=1)
    p.status === :ok || error("heater forecast failed at $T °C and $P W")
    p.values[1,2]
end

"""Set two real poles for a PI loop designed with one sample of sensor delay."""
function design(m=identify(); trim_C=50.0, pair=(0.8,0.7), limit_W=maximum_W)
    equation = only(m.equations)
    m.Ts == Ts && m.warmup == 1 && m.ynames == [channels.ynames] &&
        m.unames == [channels.unames] && m.yunits == [channels.yunits] &&
        m.uunits == [channels.uunits] && equation.terms == terms() && equation.rank == 4 ||
        throw(ArgumentError("use the full-rank heater fit in °C and W"))
    c0,c1,c2,b = equation.coefficients
    T0 = Float64(trim_C)
    a = c1 + 2c2*T0
    0 < a < 1 && b > 0 || throw(ArgumentError("expected passive local heater dynamics"))
    P0 = (T0 - c0 - c1*T0 - c2*T0^2)/b
    0 < P0 < limit_W <= maximum_W || throw(ArgumentError("trim must lie inside power limits"))
    length(pair)==2 || throw(ArgumentError("specify two real poles"))
    p,q = Float64.(pair)
    r = 1 + a - p - q
    all(v -> 0 < v < 1, (p,q,r)) || throw(ArgumentError("all three poles must lie in (0,1)"))
    Kp = (p*q + r*(p+q) - a)/b
    Ki = (1-p)*(1-q)*(1-r)/(b*Ts)
    Kp > 0 || throw(ArgumentError("choose a positive proportional gain"))
    (; model=m, T0, P0, a, b, Kp, Ki, limit_W=Float64(limit_W), poles=(p,q,r))
end

function check_delay(d)
    d isa Integer && !(d isa Bool) && 0 <= d <= 4 ||
        throw(ArgumentError("choose a fixed sensor delay of 0 to 4 samples"))
    Int(d)
end

"""Poles about the unsaturated trim for the actual sensor delay, with fixed gains."""
function local_poles(c; delay=1)
    d = check_delay(delay)
    # State order is current temperature deviation, delayed copies, integral power.
    A = zeros(d+2,d+2)
    A[1,1] = c.a
    A[1,d+1] -= c.b*c.Kp
    A[1,end] = c.b
    for i in 1:d
        A[i+1,i] = 1
    end
    A[end,d+1] = -Ts*c.Ki
    A[end,end] = 1
    eigvals(A)
end

"""Recompute feedback at every decision. The returned temperature includes the final state."""
function rollout(c, reference_C::AbstractVector; plant=:heater, delay=1, antiwindup::Bool=true)
    d = check_delay(delay)
    plant in (:heater,:model,:linear) || throw(ArgumentError("choose :heater, :model or :linear"))
    all(x -> x isa Real && !(x isa Bool),reference_C) ||
        throw(ArgumentError("provide temperatures in degrees Celsius"))
    ref = collect(Float64,reference_C)
    n = length(ref)
    n > 0 && all(isfinite,ref) || throw(ArgumentError("supply finite temperatures"))
    T = zeros(n+1)
    z = zeros(n+1)
    measured,requested,applied = zeros(n),zeros(n),zeros(n)
    T[1] = c.T0
    for k in 1:n
        measured[k] = T[max(1,k-d)]  # before sample 1 the sensor was at trim
        e = ref[k] - measured[k]
        requested[k] = c.P0 + c.Kp*e + z[k]
        applied[k] = clamp(requested[k],0.0,c.limit_W)
        outward = (requested[k] >= c.limit_W && e > 0) || (requested[k] <= 0 && e < 0)
        z[k+1] = antiwindup && outward ? z[k] : z[k] + Ts*c.Ki*e
        T[k+1] = if plant === :heater
            heat_step(T[k],applied[k])
        elseif plant === :model
            model_step(c.model,T[k],applied[k])
        else
            c.T0 + c.a*(T[k]-c.T0) + c.b*(applied[k]-c.P0)
        end
        all(isfinite,(requested[k],z[k+1],T[k+1])) || error("nonfinite loop at decision $k")
    end
    (; time_s=Ts .* (0:n-1), ref_C=ref, T_C=T, measured_C=measured,
       requested_W=requested, applied_W=applied, integral_W=z, plant, delay=d, antiwindup)
end

"""Inspect a step held for 120 s followed by a return lasting 160 s."""
function step_return(c; target_C=54.0, return_C=c.T0, kwargs...)
    ref = [fill(target_C,60); fill(return_C,80)]
    path = rollout(c,ref; kwargs...)
    k = 61
    clipped = count(i -> path.applied_W[i] != path.requested_W[i],eachindex(ref))
    stats = (; peak_C=maximum(path.T_C[1:k]), clipped_s=Ts*clipped,
             return_W=path.applied_W[k], final_C=last(path.T_C),
             local_radius=maximum(abs,local_poles(c;delay=path.delay)))
    (; stats, path)
end

function demo(io=stdout)
    c = design()
    println(io,"Synthetic PI design with a two-second sample interval")
    println(io,NI.equation(c.model))
    println(io,"T0 (°C) = ",c.T0,", P0 (W) = ",c.P0,", Kp (W/K) = ",c.Kp,
            ", Ki (W/(K s)) = ",c.Ki)
    println(io,"Designed poles = ",c.poles)
    for (plant,target,delay,aw) in ((:linear,54,1,true),(:model,54,1,true),
                                   (:heater,54,1,true),(:heater,54,2,true),
                                   (:heater,85,1,true),(:heater,85,1,false))
        x = step_return(c;target_C=target,plant,delay,antiwindup=aw)
        println(io,plant,"  ",target," → ",c.T0," °C  delay=",delay,"  antiwindup=",aw,
                "  ",map(v -> round(v;digits=3),x.stats))
    end
    c
end

end # module HeaterPI

if abspath(PROGRAM_FILE) == @__FILE__
    HeaterPI.demo()
end
