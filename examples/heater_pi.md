# Design a delayed PI controller for a synthetic heater

A body at 50 °C is heated by a 0–96 W element. A temperature sample arrives two seconds late, exactly one controller tick. What happens when the same controller is asked for 54 °C, then when it is asked for more heat than the element can deliver?

This deterministic development exercise uses invented constants. It illustrates the equations and timing. It supplies no experimental evidence, hardware settings or safety guarantee.

Evidence: **synthetic evidence**. One simulated heater with invented constants.

## Start at the Julia prompt

From the package root, run `julia --project=. examples/heater_pi.jl` for the summary, or start `julia --project=.` and work through the four blocks in order. Only the package and Julia's standard library are required.

```julia
include("examples/heater_pi.jl")
const H = HeaterPI
m = H.identify()
c = H.design(m)
(c.T0, c.P0, c.a, c.b, c.Kp, c.Ki)
H.local_poles(c)
```

The fit sees two separate power schedules starting at 20 °C and 66 °C. Each has 120 two-second transitions. No regressor joins one run to the other. The synthetic generator integrates

```math
50\,\dot T=P-1.5(T-20)-2\,10^{-9}[(T+273.15)^4-(20+273.15)^4].
```

Here temperature is in °C, heat capacity in J/K, and heat flows in W. Radiation uses absolute temperature. The generator holds applied power constant between ticks. The designer gets only the fitted coefficients. In particular, the controller cannot see the heat-loss function.

## From the fitted equation to gains

Evidence: **synthetic evidence**. The gains belong to this simulated heater near 50 °C.

The dictionary is ordered as `constant(), Y(1), Y(1)^2, U(1)`. Its one-lag equation predicts the next temperature from the current temperature and applied power. There is no instantaneous input-to-temperature path.

```math
T_{k+1}=c_0+c_1 T_k+c_2 T_k^2+bP_k,\qquad
\bar P=(\bar T-c_0-c_1\bar T-c_2\bar T^2)/b .
```

At 50 °C the fitted equilibrium needs about 52.04 W. The local deviation equation is `x[k+1] = a*x[k] + b*ΔP[k]` with `a = c₁ + 2c₂*T₀` about 0.93163 and `b` about 0.03862 K/W per sample. Keep the operating point inside the power limits. A pole calculation at an actuator stop would use the wrong local law.

At decision `k`, use `e[k] = r[k] - T[k-1]`. The controller requests `P₀ + Kp*e[k] + z[k]`. Apply its clipped value now. Advance the integral power by `Ki*Ts*e[k]` for the next tick, freezing it if the error pushes the request farther into either limit. The sensor history starts at trim and `z[1] = 0`.

Away from clipping, the state consists of the temperature deviation, its previous sample and the integral power. The characteristic polynomial is

```math
(\lambda-1)\,[\lambda(\lambda-a)+bK_p]+bK_iT_s.
```

Choose two poles `p=0.8` and `q=0.7`. The fixed trace sets the third pole `s=1+a-p-q`, about 0.432. Matching coefficients gives `Kp=(p*q+s*(p+q)-a)/b` and `Ki=(1-p)*(1-q)*(1-s)/(b*Ts)`. The gains are about 7.142 W/K and 0.4415 W/(K s). The pole check is local to the unsaturated fitted equation. With a different delay `H.local_poles` augments the state and keeps those same gains.

## Change one assumption at a time

Evidence: **synthetic evidence**. Deterministic, noiseless runs of one simulated heater.

```julia
small = H.step_return(c; target_C=54)
later = H.step_return(c; target_C=54, delay=2)
predicted = H.step_return(c; target_C=54, plant=:model)
tangent = H.step_return(c; target_C=54, plant=:linear)
map(x -> x.stats.peak_C, (tangent, predicted, small, later))

hot = H.step_return(c; target_C=85)
windup = H.step_return(c; target_C=85, antiwindup=false)
(hot.stats, windup.stats)
```

Every call recomputes commands from that path's own delayed temperatures. The default plant integrates the heat balance. `:model` uses one-step package forecasts in feedback and `:linear` replaces only the plant with its local approximation. All three share the actuator limits.

The reference returns to 50 °C at decision 61 (120 s). Inspect the integrator and applied power on either side of that decision.

```julia
function inspect(x, k)
    p = x.path
    (; t=p.time_s[k], target=p.ref_C[k], actual=p.T_C[k], seen=p.measured_C[k],
       integral=p.integral_W[k], request=p.requested_W[k], watts=p.applied_W[k])
end
[inspect(x,k) for k in (60,61,62,70), x in (hot,windup)]
```

| Change | What to look for in the synthetic calculation |
|---|---|
| 54 °C, nominal delay | The three peaks are near 54.56 °C. Power never clips. |
| Same target, two ticks late | Peak rises to about 55.58 °C with fixed gains. |
| 85 °C, nominal delay | `H.loss_W(85.0) > 96` explains why tracking is impossible. The body reaches about 74.09 °C before the return. |
| Disable conditional integration | First applied power on return changes from 0 to 96 W. The accumulated integral still asks for heat after the target falls. |

To try a different schedule, pass one reference for each applied interval. Temperatures and integral powers have one extra sample for the final state. A controller set up for a two-second delay is still used when the actual delay changes.

```julia
ref = [fill(51.,20); fill(63.,30); fill(46.,50)]
x = H.rollout(c,ref; delay=2)
(x.T_C[end], extrema(x.applied_W))
retuned = H.design(m; trim_C=48., pair=(0.82,0.72), limit_W=85.)
H.step_return(retuned; target_C=57.).stats
```

`clipped_s` counts intervals whose applied power differs from the request across both segments. `return_W` is the first power after switching back. `local_radius` is the largest pole magnitude of the fitted local loop for the requested delay. Inspect the traces as well as that number. The example has a fixed clock, noiseless samples, a known delay and an ideal power clamp. It does not account for missed packets, uncertain actuator dynamics or disturbances.
