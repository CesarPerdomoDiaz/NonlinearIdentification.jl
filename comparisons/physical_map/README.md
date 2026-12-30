# Fit a thermal law and reuse it in a control simulation

A temperature measurement arrives every 125 ms. The command at sample
`k` is held until the next sample. Suppose the temperature rise `x` in
kelvin obeys

```text
τ dx/dt = −x + K u + G u²
```

Here `u` is measured in volts. A positive time constant gives decay
towards the command-dependent equilibrium. Integrating a held interval
gives the exact recurrence

```text
a      = −expm1(−0.125/τ)
x[k+1] = x[k] + a (K u[k] + G u[k]² − x[k])
```

Evidence: **numerically verified**. The package, an ODE solver, a second optimizer and a state-space model are compared on one noiseless, simulated law.

Use [the executable example](run.jl) from a checkout. It has a separate
project so the solver packages stay optional. For an untouched checkout,
copy the comparison project file into an empty directory and change
`--project` to that directory.

```sh
julia --project=comparisons/physical_map -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=comparisons/physical_map comparisons/physical_map/run.jl
```

## Four ways to check the same model

Evidence: **implemented**. The example runs these four checks on generated signals.

1. **Build signals independently.** Use a scalar
   [SciML ODE problem](https://docs.sciml.ai/DiffEqDocs/latest/api/ordinarydiffeq/usage/)
   and Tsit5 with a fresh solve over each constant command. Check the
   return code. The generator uses `τ = 0.65 s`, `K = 1.7 K/V` and
   `G = 0.42 K/V²`. A changed command at sample 20 must first change
   sample 21.
2. **Check the available information.** A binary 0/1 V command makes
   `u² = u`. The two gains can change in opposite directions and still
   give identical outputs. A nonzero initial temperature excites the
   transient yet leaves this ambiguity intact. Check the rank of the
   lifted regressors before trying a nonlinear optimizer.
3. **Fit twice.** Give the two training runs equal weight by averaging
   their mean squared simulation errors over 80 and 124 targets.
   Initialize each run with its measured first state. Fit the bounded
   parameters with `fitmap`. Separately minimize a type-generic
   recurrence in log parameters with
   [Optimization.jl](https://docs.sciml.ai/Optimization/stable/API/optimization_function/),
   ForwardDiff and BFGS. This second objective enforces positivity only.
   Check its gradient against central differences of `map_loss` at two
   off-optimum points. The package objective itself uses Float64.
4. **Transfer the fitted parameters.** Construct a continuous
   [state-space realization](https://juliacontrol.github.io/ControlSystems.jl/stable/man/creating_systems/)
   with matrices `A = [−1/τ]`, `B = [K/τ G/τ]`, `C = [1]` and
   `D = [0 0]`. Discretize under a zero-order hold with `c2d` and run
   `lsim` on a third command sequence. Its two input rows are linked
   features of one actuator. They cannot be commanded independently.
   In particular the realization does not give a linear transfer
   function from voltage to temperature.

## What success means

Evidence: **numerically verified**. The limits below compare independent solvers for one simulated law.

The noiseless check allows relative parameter error of 1e−7 internally
and relative disagreement of 1e−5 between solvers. Their parameterizations
and stopping rules differ. The external loss must fall below 1e−12 K².
The central step is the cube root of machine epsilon, balancing truncation
and subtraction in a smooth loss. A 1e−7 relative gradient check with a
1e−9 absolute floor allows the independent finite differences to round.

For 104 held targets, require simulation RMSE below 1e−8 K. Using the
same fitted parameters, the state-space and integration paths must
agree with the recurrence within 1e−11 and 1e−10 K respectively. These
allow accumulated floating-point and ODE discretization error in this
stable, smooth fixture. The simulation assumes a known initial state
and recorded future commands. Passing these checks establishes
interoperability for this law. Unknown hold behavior, sensor delay,
hidden states and misspecified heat transfer need separate validation.

## Linearize a coupled heater at equilibrium

The [second tutorial](TUTORIAL.md) starts with known polynomial dynamics,
two physical commands and an equilibrium. It derives a local state-space
model, checks the derivatives and uses ControlSystemsBase to simulate
the response. It also shows how a zero derivative can hide heating at
a cold start.
