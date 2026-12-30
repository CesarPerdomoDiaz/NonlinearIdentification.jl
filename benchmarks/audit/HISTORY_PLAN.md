# Which change moved the tanks FIR(12) score, and which value is right?

Written on 23 December 2026 before running any of the comparisons below.

Evidence: **unresolved**. This page poses the question and fixes the rules. The [history](HISTORY.md) reports the outcome.

**Permitted use.** The cascaded-tanks recording is spent. It is used here only
to reproduce a recorded regression and to locate its cause. No estimator,
tolerance, lag, default or threshold may be chosen from these numbers. A change
prompted by the cause is designed and judged on synthetic designs, and the
recording is then replayed once to report the effect.

**Question.** The refit gate in [compare_linux.py](../compare_linux.py) fails for
`tanks/fir12`: the current RMSE differs from the archived Linux value
1.153123304608267 V by −3.40517 × 10⁻⁶ V against a limit of 1.15322 × 10⁻⁶ V.
Either a later change damaged the fit, or the archived value was less accurate
than the limit assumes.

**Reference.** The normal equations of the 974 × 13 training design are solved
in rational arithmetic from the stored binary numbers, as in
[tanks_resolution.jl](tanks_resolution.jl), and evaluated on the 974 scored
targets in 256-bit arithmetic. This reference does not use the package.

**Measurements**, for every commit of this repository that changed
`src/fitting.jl`, `src/rank_refinement.jl` or the evaluation in
`src/prediction.jl`, on Julia 1.10.14 and 1.13.5 under Windows with one Julia
and one BLAS thread:

1. relative 2-norm error of the coefficients against the reference
2. RMSE of the predictions as issued by the package
3. RMSE of the same stored coefficients evaluated in 256-bit arithmetic

**Decision rules.**

- The responsible commit is the first whose issued RMSE leaves the limit around
  the archived Linux value while its parent stays inside.
- The move is an *accuracy gain* if measurement 1 falls and measurement 2 moves
  towards the reference, and a *defect* otherwise.
- The archived value is *less accurate than its own limit* if its distance from
  the reference RMSE exceeds that limit.
- Whatever the outcome, the archived tables, the tolerance and the failed gate
  stay as they are. A replacement criterion is written down separately.
