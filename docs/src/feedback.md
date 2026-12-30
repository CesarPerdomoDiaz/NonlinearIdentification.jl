# Estimate a law under feedback

Consider a controller that acts on a noisy measurement. The actuator
command can then correlate with the disturbance in the fitted equation.
Record the independently randomized reference as a second input. When the
physics justifies it, its lagged values and functions can serve as instruments.

Evidence: **implemented**. The noiseless example recovers its known coefficients. It does not test whether an instrument is valid.

```jldoctest
julia> using NonlinearIdentification, Random

julia> r = randn(MersenneTwister(9),500); y = zeros(500); u = zeros(500);

julia> for k in 1:499
           u[k] = r[k] - 0.4y[k]
           y[k+1] = 0.7y[k] + 0.5u[k] + 0.08u[k]^2
       end

julia> d = Experiment(y,permutedims(hcat(u,r)),0.1;unames=["command","reference"]);

julia> spec = NARX([Y(1),U(1),U(1)^2]);

julia> v = fitiv(spec,d;instruments=[U(1,2),U(2,2),U(3,2),U(1,2)^2,constant()]);

julia> only(v.model.equations).coefficients ≈ [0.7,0.5,0.08]
true
```

The first stage projects each regressor onto the instrument space. The
second stage regresses the output on those projections. The implementation
uses orthonormal bases and SVD. `blockrows` compresses the joint matrix
with QR. Check `v.strength` and the full `v.canonical_cosines`. These are
sample diagnostics, with no universal cutoff. A high score cannot establish
independence from the disturbance. Document the physical justification for
every instrument, especially nonlinear transformations. An instrument
correlated with an omitted mechanism can still bias the fit.

The model retains the full channel layout, including the reference.
Only the structural terms enter its equation. Always preserve instrument
definitions separately when exporting. This fixed, single-output estimator
does not estimate a controller, infer valid instruments or provide IV
confidence intervals. See [Gilson and Van den Hof](https://publications.pvandenhof.nl/Paperfiles/Gilson%26vdHof_Automatica2005_final.pdf)
and [Staiger and Stock](https://www.nber.org/papers/t0151).

## Check the assignment before interpreting the coefficient

A strong measured projection does not establish that the reference
is independent of the disturbance. Document the controller, randomization
unit, reset procedure and any saturations or unmeasured input dynamics.
Use [Feedback experiments and assignment tests](feedback_studies.md) to distinguish
bias, power and violations of the assignment model.
