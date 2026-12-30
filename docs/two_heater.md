# Two-heater transfer check

Protocol locked on 15 December 2026 before calculating any forecast errors.
Use two public [APMonitor TCLab records](https://github.com/APMonitor/arduino/tree/f36e65a70dd7122d1829883899e40e56bf6c4279/2_Regression).
The associated generate_data.py scripts read the two temperatures and
then set heater levels. No raw observations are redistributed here.

Evidence: **unresolved**. One rolling assessment on another recording. Its clock and heater inputs had been looked at before the rules were fixed, so it is descriptive.

| Role | Path under 2_Regression | Git blob |
| --- | --- | --- |
| Fit | 2nd_order_MIMO/GEKKO/data.txt | b34ac66c551257f0c173adbe30c95f28b5e023a9 |
| Assess once | Hybrid_MIMO/Python_GEKKO/data.txt | 98a8e0097fc2c64cb5cd516c18735702434ef412 |

The two files have different time and heater histories. Neither establishes
a different device or laboratory. Keep each complete 201-row acquisition.
Use row index time and a four-sample horizon (about 12 s). Report timestamp
variation separately. Fail on missing samples, nonfinite values, or
interarrival times outside 2.75 to 3.25 s. Do not interpolate.

Predict sensor 1 temperature (degrees Celsius) from an intercept, its
current observation and both current heater settings. Assume both commands
are known at the origin. Use ordinary least squares and training-only
standardization. Also fit a second prespecified model adding the square
of current temperature. Keep both models, no selection. Report the RMSE
and type-7 99th absolute error against persistence on all 197 common targets
and on every origin phase modulo four. No post hoc choice of phase, horizon
or model. Compare a separate scalar QR calculation to Julia within 1e-8
degrees for every metric. One rolling assessment is descriptive. It cannot
establish device independence or a causal coefficient.

## Replay and evidence

Evidence: **unresolved**. One descriptive assessment, now spent. Three separate calculations agreed on its metrics, which is not another validation.

Use byte-exact files at the pinned revision without line-ending conversion.
Pass the two file paths in the order shown above. Both readers verify
the Git blob identifier before consuming observations.

```sh
node examples/two_heater_reference.js "$FIT" "$ASSESS"
julia --project=. examples/two_heater.jl "$FIT" "$ASSESS"
```

The V8 reference used sequential Givens rotations. Its output is in
`examples/two_heater_reference.csv` with offset −1 for the pooled row.
A separate scaled normal-equations calculation agreed on all model RMSE
and p99 values within 6.1e-13 °C. Time steps ranged from 2.99759 to
3.20509 seconds in training and 2.99048 to 3.01858 in assessment.

| Model | Pooled RMSE (°C) | p99 absolute error (°C) | Phase RMSE range (°C) |
| --- | ---: | ---: | ---: |
| Persistence | 0.91296 | 1.80120 | 0.90538–0.92126 |
| Affine | 0.52829 | 1.01421 | 0.50161–0.54624 |
| Added temperature square | 0.52207 | 1.22616 | 0.50429–0.53211 |

Both equations beat persistence on every phase. The quadratic term
reduced pooled RMSE by 0.00621 °C relative to the affine fit and raised
the tail error by 0.21195 °C. These are overlapping targets. The
assessment is spent. On 15 December 2026 Julia 1.10.14 reproduced all 40 metrics
within 1.46e-13 °C. Node 24.24.0 regenerated the CSV byte for byte.
Both input Git blob identifiers matched. This replays the locked
assessment and does not create another validation run.
