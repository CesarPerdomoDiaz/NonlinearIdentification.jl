# Audit of grouped direct forecasts

Pass the full `split_gaps` result to `assess_direct` when an acquisition
contains interruptions. Declare the independent unit before model selection.
For example, if acquisition `C` is held out, every fragment of `C` must stay
out of every fit. When several acquisitions share equipment, pass one
equipment label per retained fragment and hold out the equipment label.

Evidence: **implemented**. Deterministic checks of data handling. They cannot establish physical independence.

## What the regression tests protect

Evidence: **implemented**. Regression tests on small constructed records cover these failures.

- **Fragment alignment.** Reversing three equal-length records while retaining
  their run labels previously moved the reserved record into development.
  The workflow now checks the count, order, disjointness and length of source
  ranges and the corresponding suffix of each fragment ID before partitioning.
- **Run assignment.** A separate failure reproduced on `58f367b` involved
  three 20-row records with constant outputs 1, 2 and 99. Holding out C
  should give a fitted level of 1.5. Reversing only `audit.groups` used C
  for training and silently changed this to 50.5. Labeled `split_gaps`
  imports now append a `source_runs` vector pairing each original fragment
  ID with its run name. `assess_direct` checks these pairs before fitting,
  even with explicit equipment groups. Pass equipment labels via the
  `groups` keyword and leave the import untouched. The original fields,
  order and group values remain available. Code that relies on the exact
  named tuple type or field count should select the fields by name.
- **Mixed run identifiers.** Julia compares `true` equal to `1` and
  `false` equal to `0`. These pairs now start distinct fragments when
  supplied as distinct values, consistent with the assessment labels.
  Keep the original label types or use strings. Converting a column to
  integers before import can irreversibly erase the distinction.
- **Fold boundaries.** The shared fold builder in `tune` and `compare_direct`
  rejects a single string masquerading as a sequence of group labels. It
  rejects matrix cutoffs that could flatten separate schedules into one.
  Integer cutoffs, increasing ranges, tuples and finite generators retain
  the same training and validation boundaries.
- **Failures.** A domain error confined to the refit window leaves
  `status=:refit_failed` and skips assessment. A failed fold can prevent
  selection altogether. If finite predictions and observations have opposing
  magnitudes of 1.5e308, their difference can overflow. The workflow retains
  the row with infinite RMSE and reports `:forecast_failed`.

## Reproduce locally

Evidence: **implemented**. The tests use noiseless synthetic records with known offsets.

From the package root run

```sh
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. -e 'include("test/acquisition.jl"); include("test/validation.jl"); include("test/direct_workflow.jl")'
```

In a clean Julia 1.10.14 process, the example in the `assess_direct` docstring
selected `driven` and scored 98 targets per reserved run. RMSE was below
1e-12 V on both noiseless synthetic records. The multi-output regression
compares the automated scores to an explicit development-only
`compare_direct` followed by `scorecard`, including known offsets of
1.25 m and 40 N.

## Remaining limits

Older saved audits without the snapshot still use the original range
checks. They cannot detect a change to the run labels alone. Reimport
the raw records for the additional check. The snapshot guards against
accidental edits to one field and cannot detect coordinated edits to
the labels and snapshot. Passing only `audit.records` loses both.

These are deterministic checks of data handling. Internally consistent IDs
and ranges cannot establish physical independence or detect all relabeling.
Retain the original acquisition log. The lower-level `compare_direct` uses
literal group labels, while `assess_direct` trims and converts labels to
strings. Normalize identifiers consistently when reproducing a manual fit.
Use the same preprocessing explicitly in both paths.
