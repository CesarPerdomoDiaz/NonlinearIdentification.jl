# Experimental workflow functions

Evidence: **implemented**. The repository tests exercise these functions.

## Scaling, direct fits and identification under feedback

```@docs
ChannelScaling
fit_scaling
standardize
unstandardize
fitdirect
fitiv
compare_direct
assess_direct
cadence_report
```

## Uncertainty and calibration

```@docs
hac_uncertainty
selection_stability
calibrate_runs
assess_run
assess_unit
run_interval
```

## Incremental fits

```@docs
OnlineQR
OnlineSubset
Base.push!(::OnlineQR,::Any,::Any)
reset_history!
```
