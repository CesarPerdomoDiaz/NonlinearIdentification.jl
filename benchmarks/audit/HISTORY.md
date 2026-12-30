# The tanks FIR(12) change was an accuracy gain

**Commit `14667f0`, "Refine weak fits and verify small OLS and Bartlett
uncertainties", moved the score. It brought the fit closer to the exact
least-squares answer. The archived Linux value is less accurate than the
limit that guards it.** The [plan](HISTORY_PLAN.md) fixed these rules before
the comparisons ran. The end point was not a surprise: the
[audit](README.md) already listed the reference RMSE, the current RMSE and its
difference from the archived value, so the net move towards the reference was known.
What the plan left open was which commit moved the score and whether the
coefficient error fell there. The archived tables, the tolerance and the failed
gate stay as they are.

The recording is spent. It was used only to locate the cause. No estimator,
lag, tolerance or default was chosen from these numbers.

Evidence: **numerically verified**. Scores and coefficients are compared with a rational solution and 256-bit sums.

## What changed

Evidence: **numerically verified**. The reference is the exact solution of the same least-squares problem.

The reference solves the same 974 × 13 least-squares problem in rational
arithmetic and has an RMSE of 1.153119600215 V. The limit allows a difference
of 1.153 × 10⁻⁶ V from the archived value, 1.153123304608 V.

The three middle columns are the measurements of the plan. RMSE values are
differences from the reference, in volts.

| Revisions | 1. Relative coefficient error | 2. As issued | 3. Same coefficients, 256-bit sum | Issued minus archived (V) | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| `a281cdb` to `3742261`, and the checkpoint `96d77ea` | 4.31 × 10⁻⁶ | +4.13 × 10⁻⁶ | +3.84 × 10⁻⁶ | +0.42 × 10⁻⁶ | inside |
| `f13f309`, `c30012d` | 1.70 × 10⁻¹⁵ | +3.92 × 10⁻⁶ | +4.79 × 10⁻⁶ | +0.21 × 10⁻⁶ | inside |
| `14667f0` to `d9c9e8c` | 1.69 × 10⁻¹⁷ | +0.30 × 10⁻⁶ | +0.63 × 10⁻⁶ | −3.41 × 10⁻⁶ | outside |

The archived value lies 3.70 × 10⁻⁶ V from the reference, more than three
times its own limit. The exact solution fails this gate, and so does every
solver whose score comes within 2.55 × 10⁻⁶ V of it. A small coefficient error
alone does not decide the outcome: `f13f309` has 1.70 × 10⁻¹⁵ and passes.
Every value was identical on Julia 1.10.14 and 1.13.5 for all 27 revisions.
See [the full table](tanks_history.csv).

## What was still sensitive

Evidence: **numerically verified**. The reference is a 256-bit sum of the same coefficients.

The design has a condition number of 3.0 × 10¹² and coefficients above
6 × 10¹⁰ of opposite sign. Two errors remained after `14667f0`. Rounding the
coefficients to Float64 moves the RMSE by +0.63 × 10⁻⁶ V, and adding the terms
in plain Float64 moved it back by 0.33 × 10⁻⁶ V. The second is a defect of
prediction, not of the fit. It is tested on synthetic designs in
[equation_evaluation.jl](../../test/equation_evaluation.jl).

With the compensated sum the issued RMSE is 1.153120228926 V, equal to the
256-bit sum of the same coefficients to 3 × 10⁻¹⁶ V. It lies 0.63 × 10⁻⁶ V from
the reference, against 0.30 × 10⁻⁶ V before, and −3.08 × 10⁻⁶ V from the
archived value, so the gate still fails. The two errors had partly cancelled.
**By measurement 2 alone, the rule of the plan would call this repair a defect.**
Yet each prediction now equals the stored equation to rounding, against an
error of 1.60 × 10⁻⁵ V RMS before. A difference between two RMSE values is
therefore a weak measure of accuracy. The rule was written for the solver and is not used for the evaluator.

## After the later corrections

Evidence: **numerically verified**. The reference is the same rational solution.

The rank and ridge corrections that followed changed the last digits of the
coefficients, so the fit was measured again at `00c47a1` on both systems. Julia
1.10.14 and 1.13.5 gave the same numbers. The rows are in
[tanks_current.csv](tanks_current.csv).

| System | Relative coefficient error | As issued | Same coefficients, 256-bit sum | Issued minus archived (V) | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Windows | 1.72 × 10⁻¹⁷ | +0.37 × 10⁻⁶ | +0.37 × 10⁻⁶ | −3.34 × 10⁻⁶ | outside |
| WSL2 Linux | 1.69 × 10⁻¹⁷ | +0.63 × 10⁻⁶ | +0.63 × 10⁻⁶ | −3.08 × 10⁻⁶ | outside |

Both lie within 1.153 × 10⁻⁶ V of the exact solution, the width the gate allows.
The gate against the archived value still fails, for the reason given above.

## Reproduction

Extract each revision with `git archive`, then run from the checkout that
holds this file. `CACHE` is the verified benchmark cache.

```sh
julia --project=REVISION_TREE benchmarks/audit/tanks_history.jl --reference CACHE reference.txt
julia --project=REVISION_TREE benchmarks/audit/tanks_history.jl --measure CACHE reference.txt REVISION
```

The second command fails if the stored or the issued RMSE is farther from the exact
solution than the limit. Its last column is the comparison with the archived value, which
stays failed.

Windows 11 x86-64, one Julia thread, one OpenBLAS thread, 23 December 2026.
