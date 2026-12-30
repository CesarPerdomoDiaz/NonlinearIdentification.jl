# Replay the pump study

The [field workflow](field_workflow.md) explains the pressure and flow
forecasts. This companion keeps a record of how the model was chosen,
which sensor packets were available and which samples were scored.
It uses only the synthetic six-run example.

Evidence: **implemented**. Tests run the audit and its failure cases on the synthetic example.

## Create a bundle once

From the package root, choose a directory that does not exist.

```sh
julia --startup-file=no --project=. -O1 examples/field_audit.jl create pump-audit
```

Keep the printed SHA-256 separately. The directory contains the original
`pump.tsv`, the fitted `direct.toml` when refitting succeeded, and a
data-only `audit.toml` written last. Keep the audit private where run
identifiers and assessment results are sensitive. [`save_model`](@ref)
continues to store the equation and its training transform separately.

## Replay in one command

Evidence: **implemented**. Tests confirm this result for the ordinary fixture.

```sh
julia --startup-file=no --project=. -O1 examples/field_audit.jl verify pump-audit
```

For a stronger check, append the original 64-character lowercase audit
digest as the final argument. Run the trusted example from your checkout.
The reader uses fixed filenames, never regenerates the log and makes no
writes to the bundle. Settings in the file cannot choose executable code,
terms, input paths or tolerances.

The ordinary fixture returns `replay = :verified`, `status = "scored"`,
`chosen = "dynamic"` and 12 score rows. Read both statuses. A successful
replay can also reproduce a failed assessment.

| Assessment | Interpretation |
|---|---|
| `not_selected` | No candidate qualified. Inspect the failed folds. |
| `refit_failed` | The chosen equation failed on the full development set. |
| `forecast_failed` | A trajectory or metric failed. Inspect every score row, including its finite count. |
| `scored` | All planned rows completed with finite RMSE. |

A mismatch stops with the differing field. If only the build or runtime
differs and all numerical checks pass, the command prints
`:environment_mismatch` and exits with code 2. In PowerShell, check
`$LASTEXITCODE` immediately after Julia returns. A recipe change always
stops verification. Run the reader with the original Julia version,
BLAS library and thread counts for a matching environment.

## Read the evidence

Evidence: **implemented**. The verifier repeats the calculation with the same package, so it is not an independent check.

- `access`, `channel` and `import` describe the clocks, receipt rule, units,
  conversions and excluded rows. The packet digest hashes one line per
  decision, with the one-based source row (zero if absent), a tab, the
  status token and LF. A stale packet retains its source.
- `run`, `fragment`, `drop` and `break` trace the six acquisitions. Row 1 is
  the first data row after the header. Each source row belongs to one
  fragment or one exclusion. Fold indices refer to the ordered fragments.
- `selection`, `candidate`, `fold` and `comparison` describe the ordered
  equations, losses and decision. The fold transform uses every training
  sample including initialization. The centers and population standard
  deviations refer to drive, inlet, pressure and flow in that order. A
  constant uses scale one. Subtract the center and divide by the scale
  before evaluating terms. Invert this transform before scoring. The
  separate fixed comparison divisors are 1 kPa and 0.2 L/min.
- `refit` records the development transform or failure. Each `score` pairs
  model and persistence RMSE on the same original targets. A path can
  finish with status `ok` while a subtraction overflows. That row keeps
  its finite prediction count and reports a nonfinite metric. When a
  forecast fails, `first_invalid_row` indexes the logger and `failed_step`
  indexes the fragment.

The verifier reimports the log, checks run membership, reconstructs the
folds and repeats selection. It compares the refit to the loaded model and
rescores both. Counts, settings and decisions must agree exactly. Computed
Float64 results allow absolute error `1e-12 + 1e-11 * abs(reference)` in
their reported units.

The recipe fingerprint covers `field_audit.jl` and `field_workflow.jl`.
The package fingerprint covers the example's fixed `SOURCES` list, including
`Project.toml` and `src/rank_refinement.jl`. In sorted order, each relative
filename and each file body is prefixed by its decimal byte count and a
colon. A change in line endings changes the digest. The audit and model
are each limited to 64 KiB for this recipe, and the log to 128 KiB.
The reader rejects symbolic links for these files and bounds TOML structure
before parsing.

Without a separately trusted digest, a coordinated replacement of the
bundle can pass an internal consistency check. Replaying a recorded
arrival time cannot establish that the logger's clock was correct.
