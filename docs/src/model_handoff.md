# Hand off a model to another Julia process

Use two Julia commands from the package root. Pick a fresh directory. The exporter refuses to overwrite an existing one. The example uses only invented signals and the package's public API.

Evidence: **numerically verified**. The example compares the loaded models with a separate run of the known recurrence.

```sh
julia --startup-file=no --project=. -O1 examples/model_handoff.jl export handoff
julia --startup-file=no --project=. -O1 examples/model_handoff.jl check handoff
```

The second process loads two files and performs no estimation. It checks a full conditional simulation and one direct forecast against a separate run of the known recurrence. At sample 6 the final direct prediction for sample 8 is **7.75 kPa** and **3.515625 L/min** to numerical precision, 0.50 seconds ahead. The console rounds the display.

## Import the coefficients

Evidence: **implemented**. The example and its tests use this layout.

Each column represents one 250 ms sample. Input rows are drive in V and feed in L/min. Output rows are pressure in kPa and flow in L/min. A recursive model uses the initial two output columns as measured history. For subsequent samples the recurrence is

```text
pressure[k] = 0.50 * pressure[k-2] + 2.00 * drive[k-2]
flow[k]     = 0.25 * flow[k-2]     + 0.50 * feed[k-2]
```

1. Check the sample period, channel order, units and numeric precision of the `Experiment` used as the layout for `fitted`. A Float32 layout rounds imported coefficients to Float32. Use Float64 when the source needs it.
2. Arrange one coefficient vector per output in `training.ynames` order. The example maps names explicitly, even though the supplied gains list flow first. Within each vector follow the declared term order. Confirm that a coefficient multiplies the intended lag, channel and transform. `equation` helps with inspection. Preserve actual coefficients and their type with `save_model`.
3. Save the **whole** `DirectModel`. Its horizon and learned scaling live in the wrapper. With `horizon=2` the direct dictionary's `U(1)` and `Y(1)` read the origin, two samples before the target. For a manually standardized ordinary `Model` retain the original `ChannelScaling` separately. A fresh transform with matching unit labels can change the physical answer.

## Check the consumer

Evidence: **numerically verified**. Tests compare these readings, including the swapped and the 50 V inputs, with values from the recurrence.

Use `simulate(model, log.u; history=prefix(log,2))` for the recursive model. Pass the full input sequence, including the first two samples. The initial outputs are measured. Check the first simulated column against **6 kPa** and **2.5 L/min**. A matrix has no units or channel names. Swapping the two input rows still gives `:ok` and changes that pressure to 12 kPa. This run uses the recorded inputs and makes no claim that future drive values were available at issue time.

Use `forecast(direct, observed; horizon=2)` on the named record through sample 6 for the live decision. Verify the independently expected target and status. `predict(direct, log)` evaluates targets within the log. The default origin for `forecast` is the last observed sample, so the target can be beyond the log. For a recursive forecast supply the required future inputs through a matching `InputPlan` and reapply the same issue rules.

Check the operating range in the application. Here a 50 V input, well above the 1–5 V training range, still produces a finite 104 kPa. The `limit` option bounds output magnitude. It cannot certify a model's validity for an input regime. For each new installation keep independent reference readings, check layout and timing and test a known trajectory before using outputs.

## Check the export with Python

Evidence: **numerically verified**. A separately written Python reader compares its results with the reference. Run it by hand as shown.

After the Julia export above, run a separate Python 3.11+ process from the
package root. The example uses only the standard library.

```sh
python -I -S -B examples/portable_model.py handoff
```

The script checks rows 3–8 of the conditional simulation, then prints the
forecast from row 6 to row 8. Expect **7.75 kPa** and **3.515625 L/min**.
It exits unsuccessfully on invalid input or a reference mismatch.

Use `stand` in the script as the wiring example. Supply the expected channel
names and physical units in model order, period, history length and direct
horizon independently of the file. Each call to `consume` starts a fresh run.
Use integer nanoseconds on one clock. Supply `now_ns` from the decision clock
to check the final sample time. Inputs must have arrived by their sample,
with age since acquisition at most `max_age_ns` (default zero). Measured
outputs must be current. A gap or reset requires a new run and fresh history.
The reader neither aligns packets nor fills missing samples.

For recursion give every input row and only the initial measured outputs.
For a direct forecast give inputs and outputs through the decision. Stored
lags count back from the target. For example, lag 4 at horizon 3 reads one
sample before the decision. Direct history is inner `warmup - horizon + 1`.
The reader applies the saved training scales before products and converts
each predicted output back to physical units.

Keep this example narrow. It refuses a model whose fit carries the warnings
`:rank_ambiguous`, `:ill_conditioned` or `:variation_ignored`, because such a file
has schema 2. It accepts Float64 schema 1 equations and scaled
direct wrapper 2, measured inputs, positive lags and history, constants and
products, with specified coefficients or full-rank fixed least squares.
Use Julia for other models, including selection traces, innovations, input
plans and custom bases. Numerical agreement is checked within tolerance.
The file cannot verify physical wiring, clock truth or the operating range.

For coupled polynomial checks, set `OPENBLAS_NUM_THREADS=1` in the shell
and use a fresh directory.

```sh
julia --startup-file=no --threads=1 --project=. test/portable_export.jl coupled
python -I -S -B test/test_portable.py coupled -v
```
