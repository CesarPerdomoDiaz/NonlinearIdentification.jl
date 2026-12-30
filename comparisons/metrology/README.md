# From calibrated measurements to a pressure equation

This synthetic example takes a [DataFrame](https://dataframes.juliadata.org/stable/man/getting_started/)
with two acquisitions, a clock reset, a missing reading, sensor units
and a shared zero error. It converts the readings, preserves the gap and
holds out the second acquisition for a free simulation with recorded
commands. The optional dependencies are confined to this project.

Evidence: **numerically verified**. Coefficients and replay are compared with the known law of a noiseless simulation. No real sensor is involved.

From a checkout with Julia 1.10 or later, use a fresh copy of the
comparison project if you want to keep its environment separate.

```sh
julia --project=comparisons/metrology -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=comparisons/metrology comparisons/metrology/run.jl
```

[The example](run.jl) makes three choices explicit.

1. Convert then strip. A 20 ms clock needs seconds, command millivolts
   need volts and pressure pascals need kilopascals. Use
   [Unitful.ustrip with a target unit](https://juliaphysics.github.io/Unitful.jl/stable/manipulations/).
   Stripping the original unit alone could silently change a coefficient
   by a factor of a thousand. The test rejects a voltage used as pressure.
   The logger stores integer milliseconds since each reset. Unitful
   converts these to rational seconds. The adapter explicitly chooses
   Float64 seconds and checks that every tick converts back to the exact
   original millisecond. A large epoch that loses ticks fails this check.
   Rebase absolute clocks before conversion and retain the original times.
2. Keep the original error model. One calibration variable is shared
   across every reading. [Measurements.jl](https://juliaphysics.github.io/Measurements.jl/stable/usage/)
   retains that dependence. Subtract two readings and this shared
   contribution cancels. Average two and its standard uncertainty
   remains 0.012 kPa. The fit uses the nominal values. Neither the fitted
   coefficients nor the held-out RMSE propagate this uncertainty.
3. Preserve the acquisition. [Tables.jl](https://tables.juliadata.org/stable/using-the-interface/)
   supplies named columns. A missing pressure at row 67 splits the first
   session. Both pieces stay in training. Each session begins at zero
   seconds and each segment starts with new measured history. The held
   record contributes one initial pressure and 159 scored targets.

For a nominal 20 ms period, the input–output law is

```text
p[k] = 0.9 + 0.7 p[k-1] + 0.2 u[k-1] + 0.05 u[k-1]^2
```

The noiseless check requires absolute coefficient errors and held replay
RMSE below 1e−12 in the chosen coordinates. Re-expressing commands in volts,
clocks in seconds and pressure in MPa must give the same physical fit.
This is a numerical and metadata check. It cannot establish the uncertainty
of a real pressure measurement, identify an unknown sensor bias or justify
a forecast made before the commands are known.
