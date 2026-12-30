# Time a model on its target device

Evidence: **unresolved**. No target device has been measured, so this project
makes no real-time claim.

This script answers one question about your own model on your own device: how long
after a sample arrives is the forecast ready, and does that stay within the time
you allow?

```sh
julia --threads=1 --project=. examples/device_timing.jl MODEL PERIOD BUDGET SECONDS OUT
```

| Argument | Meaning |
|---|---|
| `MODEL` | A file from `save_model` with a model from `fitdirect` |
| `PERIOD` | Sample period in seconds |
| `BUDGET` | Time allowed from the arrival of a sample to the finished forecast, in seconds |
| `SECONDS` | Duration, at least ten minutes for a result you want to report |
| `OUT` | New folder for the results |

For example, a 100 Hz loop that needs its forecast within 2 ms:

```sh
julia --threads=1 --project=. examples/device_timing.jl model.toml 0.01 0.002 600 trace-1
```

## Procedure

1. Take the budget from the application and write it down before the first run,
   for example in a commit.
2. Prepare the device as in operation: same processor governor, same background
   load, same Julia version.
3. Run three times. Report all runs, also the bad ones.

`declared.toml` is stored before the measurement and records the budget, the
model, the processor and the threads. It adds the load average, except on Windows,
which has none. Note the background load there yourself. If the processor is listed
as "unknown", write down the board. `ticks.csv` has every time,
`summary.toml` the percentiles and the number of late forecasts.

## What it measures

Samples are due on a fixed schedule. A late forecast does not move the next
sample, so delays add up as they would in operation. The time from sample to
forecast contains the wait for the processor, the shift of the history, the
forecast and any garbage collection.

It does **not** contain:

- reading the sensor, communication and writing the actuator,
- the wake-up of the process. The script waits in a busy loop, which starts
  sooner than a timer or an interrupt,
- updating the model online. If you call `push!` or `fit` in the loop, add it to
  `measure` in the script and time that.

The input values are random. Three forecasts per run are compared with a direct
call, to show that each one used the right samples.

A run without a late forecast says that none was late in that run. It is not a
guarantee, because neither Julia nor a general operating system bounds its
delays. A hard deadline needs a separate safety layer.
