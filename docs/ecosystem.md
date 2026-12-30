# Choosing a modelling workflow

Use NonlinearIdentification when the engineering question can be stated
in terms of sampled signals. Which past measurements and commands can
predict an output? How does the equation behave when it must use its own
outputs? Which inputs were actually available at the time of a decision?
The package keeps trial boundaries, signal timing and scored samples
together. Those details are also the contract for a comparison.

Evidence: **implemented**. The routes in the table of crossed package boundaries were run on the stated operations, the others were not. No general accuracy or speed ranking follows.

## Choose a model before choosing a solver

Evidence: **unresolved**. Advice from documentation and publications. Several of these routes were never run here.

| Situation | First comparison | What could invalidate it |
| --- | --- | --- |
| A measured state with a saturating actuator | Fit an affine ARX and add a known actuator curve. Compare with a sparse polynomial dictionary using the same initialization. | A saturating sensor after the dynamics is a different law. Near a flat sensor response, inverting it amplifies noise. |
| Coupled outputs | Use lagged measurements from all available channels. Hold out entire devices and score each output in its own units. | Prediction can hide unstable cross-coupling. Check free simulation and the [time of the first failure](src/validation.md). |
| Colored residuals | Compare deterministic equations with a single-output [innovation model](src/innovations.md). Inspect the inverse recursion and screen omitted products. | An apparently white residual can still encode a nonlinear input interaction. A converged iteration need not be invertible. |
| Feedback or a noisy regressor | State the intervention, delay and exclusion argument before trying [instruments](src/instrument_diagnostics.md). | The [assignment study](assignment_results.md) shows why a valid-looking mean restriction alone can miss dependence. |
| A hidden state or a controller model | Start with [subspace or prediction-error identification](https://juliacontrol.github.io/ControlSystemIdentification.jl/stable/ss/). Supply a transition and observation model for [nonlinear PEM](https://juliacontrol.github.io/ControlSystemIdentification.jl/stable/nonlinear/), which its authors call experimental and which does not support multiple datasets. | A measured-output lag equation has no general observer. Share reset information and report filter and open-loop scores separately. |
| A linear block between static input or output nonlinearities | Use `newpem` in [ControlSystemIdentification](https://juliacontrol.github.io/ControlSystemIdentification.jl/stable/nonlinear/). It estimates Hammerstein–Wiener models, including parameters inside curves of known form. The [block examples](../examples/blocks/README.md) here cover only two-tap filters. | The form of each curve must be known. Input and output nonlinearities can trade gain with the linear block. |
| Continuous dynamics, irregular sampling or a differential constraint | Formulate the law in [ModelingToolkit](https://docs.sciml.ai/ModelingToolkit/stable/tutorials/ode_modeling/) or an [ODE problem](https://docs.sciml.ai/DiffEqDocs/stable/). Check input holds, units and [identifiability](https://docs.sciml.ai/StructuralIdentifiability/stable/). | Resampling can invent information. A precise numerical fit does not identify parameters that enter only as a product. |
| Unknown feature library | Use [DataDrivenDiffEq](https://docs.sciml.ai/DataDrivenDiffEq/stable/) for equation discovery or lifting, or [SymbolicRegression](https://julia.pysr.ai/stable/) for expression search. Freeze the dictionary before the final test. | A lifted linear propagator may fail to close under iteration. Check dimensions, domain, extrapolation and simulation on new runs. |

The distinction between estimating a useful response and identifying
a physical mechanism follows the questions in [Schoukens and Ljung's
nonlinear identification tutorial](https://arxiv.org/abs/1902.00683).
The [MATLAB structures guide](https://www.mathworks.com/help/ident/ug/nonlinear-model-structures.html)
and [SysIdentPy](https://sysidentpy.org/) are useful comparisons for
block models and NARMAX workflows. [NonSysId](https://arxiv.org/abs/2411.16475)
is a MATLAB package that selects NARMAX terms for simulation accuracy. No general accuracy or speed ranking
against those toolboxes follows from these examples.

## What has actually crossed a package boundary?

Evidence: **implemented**. Each row names the operation that was tested and its boundary.

| Route | Tested operation | Boundary |
| --- | --- | --- |
| [Tables](https://tables.juliadata.org/stable/), [DataFrames](https://dataframes.juliadata.org/stable/), [Unitful](https://juliaphysics.github.io/Unitful.jl/stable/) and [Measurements](https://juliaphysics.github.io/Measurements.jl/stable/) | [Two loggers](../comparisons/metrology/README.md) convert units, preserve a common calibration source and recover pressure in kPa. Both Tables load orders have tests. | Declare a numerical unit per channel before fitting. Carry the calibration relation separately. A shared bias does not become independent noise by adding rows. |
| [Plots recipes](https://docs.juliaplots.org/latest/recipes/) | Plot recipe checks and an optional headless SVG exercise time axes and masks. | Report missing and failed predictions separately. A line through a gap suggests data that were never observed. |
| [JuliaControl](https://juliacontrol.github.io/ControlSystems.jl/stable/) | [Trial conversion and nonlinear PEM](../comparisons/README.md), plus a [polynomial linearization](../comparisons/physical_map/TUTORIAL.md) passed to ControlSystemsBase for a discrete step response. | Retain IDs, units, delivery delays and reset rules outside the array adapter. A local state model can miss the entire response at a zero derivative. |
| [Optimization](https://docs.sciml.ai/Optimization/stable/) and SciML | The [thermal example](../comparisons/physical_map/README.md) cross-checks a sampled law with Tsit5, automatic derivatives, BFGS and zero-order hold. | This verifies a fully specified balance with observed temperature. It gives no general solver for a partially observed plant. |
| Sparse solvers | [Five routes](../comparisons/README.md) use the same eleven candidate terms, 457 training rows and 243 scored targets. The external routes use ControlSystemIdentification, CompressedSensing and DataDrivenSparse. | The feature set contains the truth. A threshold chosen for this noiseless fixture cannot establish superior support recovery on noisy records. The sparse test exercises a solver interface. Symbolic discovery remains untested. |

For a learning pipeline, start with the record-level split in
[choosing forecasts](src/choosing_forecasts.md). A generic
[MLJ interface](https://juliaai.github.io/MLJModelInterface.jl/stable/)
would need a row to represent a whole trial, explicit information at each
origin, and a scorer that counts failed trajectories. A shuffled table of
overlapping lags leaks targets. Keep the adapter experimental until it can
preserve group identities, support variable-length trials and reproduce
the same scored origins after resampling.

## When to add learned physics

Evidence: **unresolved**. One study of simulated devices, and one correction study that missed its 5% gain on both tasks.

1. Write down what is known, including forcing, observation, physical
   units, signs, bounds and initial conditions. Fit the unknown physical
   parameters before searching for a correction. Inspect sensitivities
   across several commands and parameter starts.
2. Compare a repaired law, a small prespecified basis, a regularized
   flexible basis and the application baseline. Use identical input
   availability, target times, device splits and failure accounting.
   In the [servo study](../experiments/servo/results.md), the joint
   criterion passed on 13 of 16 simulated devices, yet a passive table
   tied or beat the weakening law on half of them.
3. For a state derivative with a genuinely missing term, a
   [universal differential equation](https://arxiv.org/abs/2001.04385)
   can insert a constrained function there. Use [DiffEqFlux](https://docs.sciml.ai/DiffEqFlux/stable/)
   and [SciMLSensitivity](https://docs.sciml.ai/SciMLSensitivity/stable/)
   outside the core. Verify gradients against independent perturbations,
   vary integration tolerances and check energy balance along the whole
   rollout. Compare the same physical constraints and tuning budgets
   across candidate corrections.
4. Freeze seeds, margins, test devices, extrapolation regime and timing
   budget before new evidence. Report every start and every failure.
   Keep neural corrections outside the core.

## Compatibility evidence

Evidence: **unresolved**. Only the listed examples were executed. The other routes rest on version bounds from one registry snapshot.

A General registry snapshot of 15 December 2026, screened on 20 December, Git tree
`dd6f08cf3344d983427c6b43152e013bf75f1953`, gave the
Julia version bounds of the highest non-yanked entries. These bounds
are a necessary check only. They cannot establish joint resolution,
precompilation or numerical agreement.

- The executed examples used ControlSystemIdentification 2.14.0,
  ControlSystemsBase 1.25.7, Optimization 5.9.1, ForwardDiff 1.5.1,
  SciMLBase 3.59.0, Tables 1.14.0, DataFrames 1.8.3, Measurements 2.14.1
  and Unitful 1.29.0 in separate environments. The metrology and
  physical-map projects declare compatible version ranges. Consult each
  project for the actual dependencies.
- For routes assessed from metadata and documentation, the snapshot
  includes ControlSystems 1.17.0, ModelingToolkit 11.48.0,
  DifferentialEquations 8.1.1, DataDrivenDiffEq 1.16.3, MLJModelInterface
  1.12.2, StructuralIdentifiability 0.6.1, SymbolicRegression 2.7.2,
  DiffEqFlux 5.0.0 and SciMLSensitivity 7.119.15. Their direct Julia
  bounds include both 1.10.14 and 1.13.5. Keep these full stacks optional.
- RecipesBase 1.4.0 requires Julia 1.12 or later in this snapshot.
  Allow the resolver to choose a compatible earlier version on 1.10.
  Plotting, control and data-frame packages are unnecessary for a
  standard-library fit.
