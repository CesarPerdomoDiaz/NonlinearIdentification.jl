# Numerical notes

For readers who want to know how the numbers are computed, or who hit a warning about rank.

## Solving

- A fit uses a QR factorization with column pivoting, or a singular value decomposition if the terms are nearly dependent. It never forms ``X^\mathsf{T}X``.
- The rank is decided on columns of equal length, so a change of units cannot add or remove a term.
- In single precision, or if terms are nearly dependent, the solution is corrected with its exact residual until no coefficient moves by more than
  ``1.5 \cdot 10^{-5}`` of itself, at most ten times.
- Predictions add the terms with compensated sums. Large coefficients that cancel each other keep their digits.
- For long recordings, `fit(spec, runs; blockrows=2048)` compresses the rows on the way and needs little memory.

## Precision

A signal remembers in what precision it was recorded. Two copies of one `Float32` sensor in different units count as one signal, although their digits differ. If the rounding of the recorded numbers
could change the rank, the fit says `:rank_ambiguous`.

How often is that missed? In 5,508 simulated designs whose terms depended on each other exactly before rounding, no route of the package kept them without this warning (0 to 0.07 %, 95 %
interval). The price is warnings without need: `fit` gave them to 13 to 19 % of the sound designs near the limit in a separate count, a selection with weighted
recordings to 34 to 47 %, and none of 800 ordinary designs had one.

There are two blind spots. If numbers came in `Float32` and you stored them as `Float64`, their coarse rounding is no longer known, so pass them as they came. And the package cannot know what a function loses in its own arithmetic. `1 - cos(x)` of a small angle loses most of its digits. Write `2sin(x/2)^2` instead, and
`log1p(x)` instead of `log(1 + x)`.

## A small signal on a high level

Suppose a temperature of 300 K moves by a few millikelvin from sample to sample. In `Float32` its lags are the same number up to the last digit, and a fit can lose the signal. Subtracting the level
first solves this completely. It is the most useful habit in this whole page.

## Ridge

A `ridge` that is far too small does nothing, and one that is far too large replaces the data. One known fault: if nearly equal sensors have units very different from the other channels, a ridge fit with
`:rank_deficient` can be far from the best one. Bring the channels to similar size first, with their level subtracted.

## The same everywhere?

The tests run on Linux, Windows and macOS, on Intel, AMD and Apple processors. The last digits differ between them, because their linear algebra rounds differently. Results that hang on the last
digit can differ too, such as the winner between two candidates that tie, or whether a hopeless fit ends with `:maxiter` or `:diverged`.

## The likelihood behind the noise terms

[`ELS`](@ref) first iterates least squares with the errors of the previous pass as terms. From there it goes on to the maximum of a likelihood in which the errors before the start of each
recording are unknown, computed with a Kalman filter. This matters if there are many short recordings or gaps. The standard errors come from the curvature at the maximum. A fit with 3 terms and
10,000 samples takes about 0.1 s, one with 17 terms and 20 recordings of 500 samples about 6 s.

## More

The first public version had a manual with all details, tables and counts. It remains on the branch
[`research`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/tree/research/docs/src), next to the programs that produced the numbers:
[rank and rounding](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/equations.md),
[noise terms](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/innovations.md),
[nonlinear parameters](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/optimization.md),
[standard errors](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/blob/research/docs/src/linear_inference.md).

!!! details "How well is this tested? (synthetic evidence)"
    The counts come from simulated designs and are explained on the page "rank and rounding" linked above. The times were measured on one computer.
