# From heater commands to a local input–output model

How much will the temperature rise when voltage increases by 1 V and fan flow falls by 0.5 L/s? At the operating point below, the local model predicts a **2.0625 K** increase. The nonlinear law gives **2.5 K**. Reducing the step makes the local approximation substantially more accurate.

Evidence: **numerically verified**. The local model is compared with a separately coded energy balance. No physical heater was measured.

## Run the opt-in example

Keep [local_equilibrium.jl](local_equilibrium.jl) and [equilibrium_ss.jl](equilibrium_ss.jl) together. In an environment where `NonlinearIdentification` is already available, run `julia local_equilibrium.jl` from the example directory, or use the following from Julia.

```julia
include("local_equilibrium.jl")     # definitions only
result = HeaterExample.demo()       # eight deterministic pulses
s = result.hot
L = s.L
```

There are no file inputs, package modifications or controller dependencies. To use your own fitted recursive polynomial model `m`, call `HeaterExample.equilibrium_ss(m; ybar=y_star, ubar=u_star)`. Supply channel vectors in the order and units of the stored equations. A standardized fit requires standardized coordinates.

## 1. Start from an energy balance

Evidence: **numerically verified**. Checks compare the matrices and steady gains with the values derived here.

Sample every 0.5 s. A 4 Ω element heats a body of thermal capacity 4 J/K. Take fan flow as a known input. The conductance to ambient is `H = 1 + 0.5 F` in W/K. This is a declared discrete energy balance for illustration.

| Row | Input | Unit | Output | Unit |
| --- | --- | --- | --- | --- |
| 1 | Voltage V | V | Temperature rise θ above ambient | K |
| 2 | Flow F | L/s | Instantaneous electrical power P | W |

```text
P[k]   = V[k]² / 4
θ[k+1] = θ[k] + (0.5 / 4) (P[k] − H[k] θ[k])
```

The example expands the temperature equation as `0.875 θ[k−1] + 0.125 P[k−1] − 0.0625 θ[k−1] F[k−1]`. It uses `NI.fitted` with known coefficients, so a single synthetic equilibrium column suffices for layout and reset. The power equation uses `U(0,1)^2` with explicit permission for current voltage. No future measurements enter the response.

At `V★ = 6 V` and `F★ = 2 L/s`, power is 9 W and the steady rise is `9 / 2 = 4.5 K`. The state before sample k stores the previous deviations in order `[θ, P, V, F]`. The analytical derivatives give

```text
C = [0.75  0.125  0  −0.28125]     D = [0  0]
    [0     0      0   0      ]         [3  0]
```

Voltage has instantaneous gain 3 W/V. A voltage change first affects temperature one step later with gain 0.375 K/V. The flow gain then is −0.28125 K per L/s. The steady gain matrix `D + C (I − A)⁻¹ B` has rows `[1.5, −1.125]` and `[3, 0]`. Check any direct feedback path for an algebraic loop. Use the existing sample period.

## 2. Drive the model with absolute inputs

Evidence: **numerically verified**. Checks compare these samples with exact values from the energy balance.

Each column is a sample. The first changed command arrives at time zero with equilibrium prehistory. Compute the current output before advancing the state.

```julia
u = [7.0 7.0 7.0; 1.5 1.5 1.5]       # V and L/s
x = zeros(size(L.A,1))
y = zeros(2,size(u,2))
for k in axes(u,2)
    du = u[:,k] - L.ubar
    y[:,k] = L.ybar + L.C*x + L.D*du
    x .= L.A*x + L.B*du
end
y[:,1:2]     # [4.5 5.015625; 12.0 12.0]
```

The independent balance gives `[4.5 5.046875; 12.25 12.25]`. The first rise is unchanged. The power discrepancy is the omitted `ΔV²/4` term. At release, power immediately returns to 9 W and the remaining temperature deviation decays by 0.75 per sample.

## 3. Find the local model's limits

Evidence: **numerically verified**. Peak errors for five simulated pulses are compared with closed-form expressions.

`demo()` holds `ΔV = a V` and `ΔF = −0.5a L/s` for 128 intervals, then restores the original inputs for 32 samples. For each pulse, it compares the energy balance, the specified model through `NI.simulate` and the linear response. The energy balance uses a single thermal state, computes power from the current voltage and never calls the package equation evaluator. The simulation includes one extra reset column. The comparison skips its masked output.

| a | Peak rise error (K) | Peak power error (W) |
| ---: | ---: | ---: |
| 1 | 0.437500 | 0.250000 |
| 0.5 | 0.102083 | 0.062500 |
| 0.25 | 0.024698 | 0.015625 |
| 0.125 | 0.006076 | 0.003906 |
| −1 | 0.340278 | 0.250000 |

The held steady rises are `(6+a)² / (4(2−0.25a))` and `4.5 + 2.0625a`. Their difference is `0.765625a² / (2−0.25a)` K. This explains the different errors for opposite signs and why halving a small step cuts the error about fourfold. A 0.05 K error budget accepts the tested quarter step and excludes the half step for this pulse.

**Coupling.** Subtract both single-input responses from the combined response, then add the equilibrium once. The result is zero for a linear system. The nonlinear interaction is zero at 0 and 0.5 s. At 1 s the new temperature multiplies the changed flow, yielding `−(1/8)² × 0.5 × (−0.5) × 3.25 = 0.0126953125 K`. Thus the product affects the local slopes and also creates a finite interaction that superposition misses.

**Zero voltage.** With 2 L/s of flow, both first-order actuator gains vanish at zero voltage. A 1 V step still produces 0.25 W and a steady rise of 0.125 K. Choose a different operating point or use the nonlinear law here.

## 4. Check an externally supplied operating point

Evidence: **numerically verified**. Checks cover the residual and both tolerance boundaries exactly.

An external solver might return rounded values. Set tolerances in output units and inspect the signed residual `f(y★,u★) − y★` before using the matrices.

```julia
approx = L.ybar + [2.0^-10, -2.0^-11]
La = HeaterExample.equilibrium_ss(s.model; ybar=approx, ubar=L.ubar,
                                  atol=[0.00031, 0.00049], rtol=0.0)
La.residual    # [−0.00030517578125 K, +0.00048828125 W]
```

The default guard rejects this point. These explicit tolerances accept it. Each bounds a **one-step residual**, which can be smaller than the offset from true equilibrium. A pure deviation model drops the residual. Refine the external solution when the resulting bias matters. All pulse results above use the exact equilibrium.

For the supplied Float64 operating point the converter evaluates the
stored polynomial and its partial derivatives in rational arithmetic.
It rounds each derivative and equilibrium residual once, then checks
the requested tolerances. This keeps small feedback terms that can
change a pole when a large product nearly cancels another term.
The degree limit is 512 per term. The matrix budget excludes temporary
integer storage. Use this calculation offline at a few operating points.

The resulting matrices are still Float64. A repeated or ill-conditioned
pole may move appreciably under small calibration or coefficient errors.
Check perturbations of the fitted law and inspect the original simulation
at the operating point. In particular a rank check cannot certify the
distance to instability, and native simulation uses floating arithmetic.

The bridge rejects innovations, callbacks, direct forecast wrappers and reported rank deficiency. Keep a direct model wrapped. Removing the wrapper loses its provenance. No equilibrium search, stability certification, controller conversion or physical validation is implied.

[Focused checks](checks/physical.jl) cover the full trajectories, both exact tolerance boundaries, the coupling onset and the cold limit. The earlier [Jacobian checks](checks/verify.jl) cover central differences separately.

## 5. Pass the perturbation model to a controller library

Evidence: **numerically verified**. The library response is compared with the linear recurrence, not with a physical heater.

Activate the [physical map environment](README.md) and run the
[control response check](control_response.jl). With `L` from step 1,
construct a discrete model and drive it with deviations from equilibrium.

```julia
import ControlSystemsBase as CS
sys = CS.ss(L.A, L.B, L.C, L.D, L.Ts)
pulse = first(result.responses)
du = pulse.u .- L.ubar
time = (0:size(du,2)-1) .* L.Ts
output = CS.lsim(sys, du, time).y .+ L.ybar
```

The pole of largest magnitude is 0.75. The steady-state temperature
sensitivities are 1.5 K/V and −1.125 K per L/s. Compare voltage and
flow changes separately before combining them. The instantaneous power
response appears in `D`, so shifting the simulated output by a sample
would hide a timing mistake. The agreement with the linear recurrence
tests the conversion. The error against the nonlinear heat balance
measures the cost of the approximation. Neither establishes robustness
under feedback or validates this model on a physical heater.

Run the checks separately from the repository root with one Julia thread.

```sh
julia --project=comparisons/physical_map comparisons/physical_map/checks/verify.jl
julia --project=comparisons/physical_map comparisons/physical_map/checks/physical.jl
julia --project=comparisons/physical_map comparisons/physical_map/control_response.jl
```
