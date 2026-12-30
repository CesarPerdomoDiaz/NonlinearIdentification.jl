# Fitting Hammerstein and Wiener models with two input lags

This example fits both block orders with three interpretable parameters. The example uses only NonlinearIdentification and the LinearAlgebra standard library. The tests also use Test. No change to the package or its dependencies is needed.

Evidence: **numerically verified**. The fits are compared with exact constructed responses and a separate calculation of the parameters.

## What the two orders mean

Think of a filter that mixes the last two inputs. Does the signal bend before or after mixing? Write `x = u[k-1]`, `z = u[k-2]` and `f(v) = v + a v²`. The two taps are the weights `b₁, b₂`. The example assumes dimensionless signals, zero offset, a one-sample delay, and exactly two finite impulse response (FIR) taps.

| Model | Output at sample k | Coefficient of xz |
|---|---|---|
| Hammerstein | `b₁ f(x) + b₂ f(z)` | 0 |
| Wiener | `f(b₁ x + b₂ z)` | `2a b₁ b₂` |

A mixed response distinguishes these two exact families when both taps and the quadratic coefficient are nonzero and the design resolves the terms. With a linear static map the orders coincide. With one nonzero tap `b`, a Hammerstein coefficient `a` gives the same output as a Wiener coefficient `a/b`. Choose the order explicitly. The example does not discover delays or filter length.

## Use the example

Evidence: **numerically verified**. Differences of the constructed responses give the parameters without a fit.

In a Julia session with the package project active, from this folder, run the following.

```julia
using NonlinearIdentification
include("blocks.jl")
using .BlockExamples

d = fixture(:wiener)                 # also accepts :hammerstein
r = fitblock(:wiener, d)
r.taps, r.a, r.defect, r.solution.reason
s = simulate(r.model, d.u; history=prefix(d, 2))
@assert s.status === :ok && all(s.valid[3:end])
base = baselines(d)                  # base.fir, base.arx, base.narx
```

The fixture concatenates all four-symbol words over `-1, 0, 1` and uses expanded polynomials to construct outputs. Both exact cases have taps `(-0.75, 0.5)` and `a = 0.25`. The independent check recovers each tap by differencing opposite inputs with the other input zero. The even part at `(±1, 0)` yields `a b₁` or `a b₁²`. The four-point mixed difference is zero or `-3/16`. These identities check the lag order and the factor of two.

## How the fit works

Evidence: **implemented**. The tests run these steps and their rejection cases.

1. **Fix scale and sign.** For any nonzero gain `g`, a Hammerstein model can replace `f` by `g f` and divide the taps by `g`. A Wiener model can multiply the taps by `g` and replace `f(v)` by `f(v/g)`. Even negative gains work. Choosing `f′(0) = +1` fixes both ambiguities when the original slope is nonzero. A pure square requires a different convention.
2. **Fit a larger equation.** `design_report` checks the scaled design for `[x, z, x², xz, z²]`. `fit` estimates its five coefficients `c` by least squares. The example also checks the unscaled fit rank. Binary ±1 inputs alias the two squares.
3. **Extract a starting point.** Hammerstein requires `c₄ = 0` and the rows of `[c₁ c₃; c₂ c₅]` to be multiples of `[1 a]`. Use its leading singular triplet, dividing out the static linear coefficient. Reject a tied leading direction or an unusable slope. Coefficient approximation and output least squares generally weight errors differently. See [Wang, Zhang & Ljung (2009)](https://doi.org/10.1016/j.automatica.2009.07.033).

   For Wiener, set `b = [c₁, c₂]` and `Q = [c₃ c₄/2; c₄/2 c₅]`. The requirement is `Q = a b bᵀ`. A rank-one matrix pointing along the wrong direction fails. Project onto `b bᵀ` with `a = (bᵀ Q b)/(bᵀ b)²`. This construction needs no inverse of the static map. See [Lacy & Bernstein (2003), sections 2–3](https://doi.org/10.1080/00207170310001599122).
4. **Refine and inspect.** `defect` is the relative Euclidean mismatch between the five fitted coefficients and those reconstructed from the start. It depends on units and carries no statistical threshold. `fitmap` then minimizes simulation error from that single start. The wrapper rejects a failed stop or nonfinite loss. Inspect `r.solution.trace`, the design condition and the defect even when it converges.

## What the checks establish

Evidence: **numerically verified**. The comparisons use constructed inputs with exact answers.

| Comparison | Interpretation |
|---|---|
| Linear FIR and ARX | Both include an intercept and two input lags. ARX adds two output lags. With the same prefix their first response is affine in x, so its second difference is zero. Neither can express the fixture's curvature. |
| Polynomial NARX | All 15 terms through degree two on those four lags, including the intercept, contain both exact laws. It reproduces both in free simulation. The block restriction buys interpretation and fewer parameters. |
| Disturbance | `fixture(order; disturbed=true)` adds a fixed repeating output perturbation. Tests check the solver trace and simulation loss against direct rollouts. Conventional ARX and NARX fit one-step equations. Their free simulation feeds predictions back. Every model receives the same two initial outputs, scheduled inputs and targets from row 3. |
| Extrapolation | Adding `max(abs(v) - R, 0)²` to the static law leaves every constructed observation unchanged for `R = 1` in Hammerstein or `1.25` in Wiener. At `(4, 0)` the alternative separates from both the block fit and quadratic NARX. The full-rank probe has tiny projection residual yet leverage above one. |

A local optimizer can stop at an uninformative stationary point. For mirrored inputs and a pure-square output, a zero start has zero gradient. A constructed alternative has just 1/64 of that loss. The wrapper rejects the missing linear component before optimizing. Perturbing the measured output also differs from adding noise inside a Wiener cascade. For zero-mean internal noise of variance `σ²`, the conditional mean of the quadratic shifts by `a σ²` under independence. See [Hagenblad, Ljung & Wills (2008)](https://doi.org/10.1016/j.automatica.2008.02.016).

`fitblock` is local to this example. For a full linear block with unknown nonlinearity parameters use `newpem` in [ControlSystemIdentification](https://juliacontrol.github.io/ControlSystemIdentification.jl/stable/nonlinear/). A general Wiener filter with internal feedback needs a latent state, reset semantics and a noise model. Substituting lagged measured outputs for that state changes the equation.

## Reproduction

Run `julia --project=. examples/blocks/blocks.jl` at the package root. For the deterministic tests use `julia --threads=1 --project=. -e 'using LinearAlgebra; BLAS.set_num_threads(1); include("examples/blocks/runtests.jl")'`. The checks illustrate identification and its limits on constructed inputs. They provide no physical performance estimate.
