# API reference

Record construction, gap handling and table import are documented under
[Import experiments](records.md). Metrics, diagnostics, tuning and uncertainty appear
under [Validation across experiments](validation.md). See also
[Experimental workflow functions](api_workflows.md) and [Models, forecasts and simulation](api_models.md).
After `using NonlinearIdentification`, type `?fit` in the Julia REPL for
local help on a function.

Evidence: **implemented**. The repository tests exercise these functions.

```@docs
NonlinearIdentification
```

## Index

```@index
```

## Terms and specifications

```@docs
Term
Y
U
E
constant
basis
NARX
PolynomialBasis
dictionary_size
```

## Estimation

```@docs
fit
LeastSquares
FROLS
ELS
designmatrix
design_report
EstimationError
```
