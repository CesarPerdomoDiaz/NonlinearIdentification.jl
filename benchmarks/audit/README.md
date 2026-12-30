# Replaying a fit and checking a refit

**The saved trajectories reproduced exactly. The historical Linux refit gate failed.**
These answer different questions. Reloading a saved model tests the equation,
serialization and simulation. Refitting also tests conditioning and solver
arithmetic. Neither extends the [original benchmark](../README.md) to new devices.

Evidence: **numerically verified**. The recordings are spent, so nothing here is a new test of a model.

## Five-system audit

Evidence: **numerically verified**. Python recomputed every score. One refit gate failed.

The candidate was a Git archive of `4518048237b2a1d648efa94f9d70d06ebffedcef`
on Windows x86-64, Julia 1.13.5, OpenBLAS, one thread and `-O1`.
The 17 cached benchmark inputs were checked before the run. The seven
model families, training and validation splits, selected term budgets,
units, masks and limits follow the pinned [drivers](protocol.sha256).
No additional random split or seed was used.

- The Python rescore passed all 420 component scores and 63 summaries,
  including the failed cubic EMPS trajectory. It reconstructed the first
  crossing at sample 2207, about 2.26 × 10¹⁷ mm against a 10¹² mm limit.
- Loading 49 models with 91 equations reproduced 168 prediction suffixes
  byte for byte, including the failed tail. The separate scalar evaluator
  checked lag products, valid samples and the first limit violation.
  It summed in Float64 and matched the package bit for bit, so it shared
  the rounding error described below. The current checker evaluates every
  sum with 256 bits and allows one unit in the last place. It rejects the
  plain sum of `4518048`, so repeat the recorded audit with the tools of
  revision `61a744e`.

### Against the archived Linux run

Evidence: **implemented**. Two runs of the same package were compared. That finds drift and not which run is right.

- Against archived Linux, 414 of 419 finite component scores and 57 of
  62 finite summaries agreed to 10⁻¹⁰ in their own units. Four EMPS
  differences passed their previously defined relative allowances. The
  tanks FIR(12) difference was −3.40517 × 10⁻⁶ V, outside 1.15322 × 10⁻⁶ V.
  Both comparison programs detected it. The archived tables and tolerances
  remain unchanged.

## Why the tanks result is sensitive

Evidence: **numerically verified**. The reference is a rational solution of the same problem.

The 974 training rows contain an intercept and twelve input lags.
The design condition number is approximately 3.01 × 10¹². Some coefficients
exceed 6 × 10¹⁰ in magnitude. Evaluating the sum in Float64 loses precision
when large terms cancel.

[tanks_resolution.jl](tanks_resolution.jl) reconstructs that matrix directly
from the stored binary observations. It clears the dyadic denominators,
forms an integer Gram matrix, solves in rational arithmetic and checks
the equations exactly. A separate 256-bit rectangular QR agreed in relative
coefficient norm within 10⁻⁵⁰. Both Julia 1.10.14 and 1.13.5 returned the
following values for the same saved fit and 974 validation targets.

| Coefficients and evaluation | RMSE (V) |
| --- | ---: |
| Rational solution evaluated at 256 bits | 1.153119600215 |
| Nearest Float64 coefficients evaluated at 256 bits | 1.153120231911 |
| Saved Float64 coefficients evaluated at 256 bits | 1.153120228926 |
| Saved prediction bytes | 1.153119899436 |

Relative coefficient error was 1.69 × 10⁻¹⁷. The RMS prediction difference
from substituting the saved coefficients was 8.56 × 10⁻⁶ V. Evaluating
that same fit in ordinary package arithmetic added a further difference
of 1.60 × 10⁻⁵ V RMS. These are vector differences and need not add.
The archive lacks the original Linux arithmetic trace. This check isolates
sensitivity without attributing the archived error to a particular operation.
A later [bisection over 27 revisions](HISTORY.md) found the commit that moved
the score and showed that it brought the fit closer to the exact solution.
A [rule for later refits](REFIT.md) derives the allowed difference from the
design. It does not change the failed gate above.
Use saved trajectories for exact comparisons and avoid interpreting individual
gains in this design. A shorter or regularized FIR needs a separate training
decision and independent evidence.

## Reproduction

Use an LF source archive and the [benchmark cache and verifier setup](../README.md).
Run from the root of the candidate. Set `AUDIT` to the absolute path of this
directory in the checkout containing these tools, `CACHE` to the absolute path
of the verified cache and `RUN` to a new absolute output path. Use Python
3.11 or newer. The first three commands need no measured data.

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -I -B -S "$AUDIT/test_offline_guard.py"
julia --project=. -O1 "$AUDIT/test_saved_checks.jl"
python -I -B -S "$AUDIT/offline_guard.py" preflight "$PWD"
julia --project=. -O1 benchmarks/runtests.jl "$CACHE"
julia --project=. -O1 benchmarks/run.jl "$CACHE" "$RUN"
python benchmarks/verify.py verify "$CACHE" "$RUN"
julia --project=. -O1 "$AUDIT/replay_saved.jl" --replay "$CACHE" "$RUN"
julia --project=. -O1 "$AUDIT/tanks_resolution.jl" --audit "$CACHE" "$RUN"
```

Run each comparison separately and keep both exit codes. The expected
exit code on the recorded candidate is 1 for each. Check the preflight
pin before using it. In a clean Git checkout supply the full recorded
commit instead of `unavailable`. A different source tree requires a fresh
review of its identity.

```sh
python benchmarks/compare_linux.py "$RUN"
python -I -B -S "$AUDIT/offline_guard.py" compare "$PWD" "$RUN" --pin 17827978312e207989316601b8d64cc3b32a39b7c17c172927dfff241a0985b3 --revision unavailable
```
