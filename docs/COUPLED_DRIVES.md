# Coupled drives at a 100 ms forecast horizon

**Question.** Can a model fitted to two short experiments predict the
recorded speed five samples ahead without knowing future commands? A
pulse counter loses direction. Even with linear internal dynamics, an
unsigned output need not follow a linear input-output law.

Evidence: **unresolved**. Scored once under fixed rules, but on the last samples of the two recordings used for fitting. One apparatus.

**Source.** T. Wigren and M. Schoukens, [Coupled Electric Drives Data Set
and Reference Models](https://research.tue.nl/files/88495734/2017_024_nc.pdf),
Uppsala University, 2017. See the [benchmark](https://www.nonlinearbenchmark.org/benchmarks/coupled-electric-drives),
[original archive](https://uu.diva-portal.org/smash/get/diva2:1165531/FULLTEXT01.zip)
and [pinned upstream split](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/f9fb3883086870a27b31917ccde1f78c95d53cb2/nonlinear_benchmarks/benchmarks.py).

The scripts accept only DATAUNIF.MAT, 16,096 bytes, SHA-256
`102c8d8012d6e850d50c13227b8c2280fe69f8bc4a845177f8bc3d761d152c89`.
The [pinned cache](https://github.com/Agnibha-31/AURA-Membership-Function-Neuro-Fuzzy-Process-Control-Automation/blob/91e4b5c5cbe959199ed3718a9b545bbab0c18de4/Coupled%20Eletric%20Drives%20Datasets/DATAUNIF.MAT) has these bytes.
Raw data stay outside Git. The output uses the supplied speed scale without a
conversion to a different physical unit.

## Protocol fixed before scoring

The design was written down before the run.
The two 500-sample, 20 ms records are u11/z11 and u12/z12. Keep the runs
separate. Use samples 1–400 from each for grouped comparison, holding out one
excitation condition at a time. Estimate population means and spreads within
each training fold. Use six measured samples through the origin and the same
five-step lead everywhere. Input and output lag 1 denote the current origin.

Compare a linear dictionary, six-term FROLS on a quadratic dictionary
and full quadratic. All contain an intercept, output lags 1–3 and input lags
1–5. Force the intercept within the six selected columns. Prefer the first
candidate within the package's numerical tie tolerance of the smallest mean
of the two fold RMSEs. No extra margin. Report rank and condition on
standardized development rows with unit-norm regressor columns.

Refit only the winner on both development segments, then save and reload
it. Restart histories at sample 401. Score the winner and persistence
on the same 90 targets per record, indices 411–500, using only observations
through indices 406–495. Bias is forecast minus observation. Retain any
failures and do not retune on these targets. The two records are from the
same apparatus, with overlapping rolling windows. These estimates cannot
establish transfer to another machine. This rolling task differs from an
open-loop simulation on the official leaderboard.

## Reproduce

Evidence: **implemented**. The Python check rebuilds the lag windows and refits every candidate. A rerun adds no new recording.

From the repository root use a new output directory. Use Python 3.13 in a
separate environment and Julia with one BLAS thread. If you already have
the pinned file, omit the fetch step and pass its path to the other commands.

```sh
python -m pip install -r benchmarks/requirements-verifier.txt
python -B examples/verify_coupled_drives.py outputs/DATAUNIF.MAT --fetch
julia --startup-file=no --project=. examples/coupled_drives.jl outputs/DATAUNIF.MAT outputs/drives
python -B examples/verify_coupled_drives.py outputs/DATAUNIF.MAT --results outputs/drives
```

The [Julia analysis](../examples/coupled_drives.jl) reads this one
verified uncompressed MAT v4 file. The [independent check](../examples/verify_coupled_drives.py)
uses SciPy, rebuilds the lag windows, and refits every candidate extension
at each sparse step with NumPy. It compares the development losses,
selected family, original indices, 180 physical forecasts and all four
rows of error statistics. The tolerance is 1e-8 in recorded units. The
raw file is never part of the CI artifact.

## Results and a follow-up on excitation

Evidence: **unresolved**. One scoring on later samples of the fitted recordings. An independent check reproduced all 180 forecasts but adds no recording.

The initial run
used version `b991b29`. Mean development RMSE across conditions was
0.38762 for linear, 0.25310 for sparse and 0.20538 for full quadratic.
The selected quadratic completed both assessment records. The independent
check reproduced all 180 forecasts within 1.8e-14 recorded speed units.

| Input condition | Model | RMSE | MAE | Bias |
|---|---|---:|---:|---:|
| Low | Persistence | 0.37218 | 0.24170 | -0.01671 |
| Low | Quadratic | 0.12845 | 0.10253 | 0.03336 |
| High | Persistence | 0.55431 | 0.34910 | -0.01547 |
| High | Quadratic | 0.13661 | 0.11034 | 0.01021 |

The low-condition model has a larger absolute bias than persistence.
The two input waveforms in development differ almost entirely by a
0.5 V offset (maximum discrepancy below 1e-14 V). They are not independent
excitation designs. The linear development matrix has rank 9 of 9 and
normalized condition number 49.36. The quadratic has rank 42 of 45.
The fitted coefficients are therefore nonunique.

I investigated this rank loss **after** the assessment. No model, split or
score changed. Within the five input lags, take the four first differences
in sequence. The three pairwise products of nonadjacent differences vanish
on every development row. Each gives a distinct quadratic combination
that these data cannot estimate. Products of adjacent differences are
nonzero at only one origin per product and run. The quadratic design for
each condition alone assigns unit leverage to origins 351, 352 and 353
(targets 356–358). Omitting those six rows from the joint design drops
its rank from 42 to 39. The verifier checks both ranks using a relative
singular-value cutoff of 1e-10 on unit-norm columns.

Use `design_report(spec,run;horizon=5,preprocess=:standardize,leverage=true)`
and inspect `rows` before interpreting individual terms. The next useful
test is a fresh input with different dwell times. Both assessment segments
are now spent. Do not tune a new model against them.
