# Choose the terms

A model is a sum of terms, each with its own coefficient. You decide which terms may appear. The fit decides the coefficients
and, if you wish, which of the terms stay.

## Write terms by hand

| Term | Meaning |
|:--|:--|
| `Y(1)` | the output one sample ago |
| `U(3)` | the input three samples ago |
| `U(3, 2)` | input 2, three samples ago |
| `Y(1) * U(1)^2` | a product with a power |
| `constant()` | a fixed offset |
| `basis(:sat, tanh, U(1))` | any function of a signal, with a name for printing and saving |
| `E(1)` | the last one-step error, for [noisy sensors](@ref "Correct for a noisy sensor") |

```@example terms
using NonlinearIdentification
NARX([constant(), Y(1), U(3), basis(:sat, tanh, U(1))])
```

Physics is the best guide. A power is current times voltage, `U(1, 1) * U(1, 2)`. A drag that grows with the square of the speed is `Y(1)^2` if the machine turns one way only. If it turns both ways, the drag changes its
sign with the speed, and a square does not: write `basis(:drag, v -> v * abs(v), Y(1))`. A short list that you can defend beats a long one.

- **Several outputs:** one list serves all outputs. For one list each, write `NARX([[Y(1, 1), U(1)], [Y(1, 2), Y(1, 1)]])`.
- **The input of the same instant** is off by default, since you often do not have it yet. Allow it with
  `NARX([U(0)]; contemporaneous=[1])`.

## Generate a library

If you do not know the terms, let the package write all products up to a degree:

```@example terms
library = NARX(ylags=1:2, ulags=1:3, basis=PolynomialBasis(2))
```

`ylags` and `ulags` say how far back to look, in samples. With several inputs, `ulags=[1:3, 1:1]` gives each its own. For a noisy sensor add `elags=1:2`, see
[Find the terms at the same time](@ref). The number of terms grows quickly:

```@example terms
[dictionary_size(signals, degree) for signals in (5, 10, 20), degree in 1:3]
```

A filter keeps a library small. This one allows no products of two outputs:

```@example terms
outputs_in(t) = t.kind === :y ? 1 : sum(outputs_in, t.args; init=0)
few = PolynomialBasis(2; allowed=t -> outputs_in(t) <= 1)
NARX(ylags=1:2, ulags=1:3, basis=few)
```

## Keep the useful ones

[`FROLS`](@ref) starts from nothing and adds the term that explains most of what is left. You can steer it:

```julia
fit(library, runs, FROLS(max_terms=5))                 # at most five
fit(library, runs, FROLS(max_terms=5, forced=[1, 2]))  # the first two candidates always stay
fit(library, runs, FROLS(min_err=1e-3))                # stop if a term adds less than 0.1 %
```

[`selectionpath`](@ref) shows the steps. To choose `max_terms`, compare several values on held-out runs with [`tune`](@ref), as in
[Your first model](@ref).

!!! warning "Subtract a high level first"
    The share that a term explains refers to the output with its level. For a temperature near 300 K the first term explains almost
    everything, and `min_err` then stops the search before the input gets its chance.

## Can the data tell the terms apart?

A search always returns an answer, also when the data cannot support one. Ask first:

```@example terms
u = repeat([0.0, 1.0], 20)                       # a valve that is only open or closed
d = Experiment([0.0; 0.8 .* u[1:end-1]], u, 0.1)
design_report(NARX([constant(), U(1), U(1)^2]), d)
```

The square of 0 or 1 is the same number, so no fit can say which of the two terms is at work. Other settings of the valve would
answer that, more of the same data would not. The column `closest` names the most similar term, and a `cosine` near 1 or −1 is a warning. So is a condition number above 30: the
fit works, but single coefficients can be uncertain.

Typical causes: an input that never changes, only two different settings, two sensors for the same thing, or neighbouring lags of a slow signal.
The fit still works, and it predicts well as long as the signals behave as before. But do not interpret the coefficients. One case is worse: a small movement on a high level, such as a temperature near 300 K that moves by
millikelvins, can be lost completely in single precision. Subtract the level first.

## Too many similar terms

A small penalty on large coefficients, `LeastSquares(ridge=0.1)`, makes a fit with similar terms calmer. It depends on the units, so bring the
channels to similar size first. Removing one of the similar terms is usually better.

!!! details "How well is this tested? (implemented)"
    The examples run whenever this page is built, and tests cover the selection and its stops.
    How the package decides that two terms are the same, and how often it is wrong, is in [Numerical notes](@ref).
