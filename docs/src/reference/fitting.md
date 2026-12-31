# Fitting

## Fit a model

```@docs
fit
LeastSquares
FROLS
ELS
fitdirect
fitiv
```

## A response instead of an equation

```@docs
Volterra
SmoothDecay
VolterraModel
kernel
Blocks
BlockModel
curve
NonlinearIdentification.InputModel
```

## Laws of your own

```@docs
ParametricMap
fitmap
refine
map_residuals
map_loss
model_loss
```

## Live data

```@docs
OnlineQR
Base.push!(::OnlineQR,::Any,::Any)
OnlineSubset
reset_history!
```

## Look at a model

```@docs
Model
DirectModel
equation
coef
coefnames
selectionpath
design_report
designmatrix
EstimationError
```

!!! details "How well is this tested? (implemented)"
    Tests exercise these functions. A docstring that reports a result gives its own level.
