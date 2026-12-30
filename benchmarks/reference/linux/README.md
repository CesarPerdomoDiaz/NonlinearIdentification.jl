# Independent replay on Linux

This run checks whether the package changes affected the five experimental benchmarks. The original [Windows results](../JULIA.md) remain available for comparison. The input files are the same in both runs. Repeated recordings provide a reproducibility check only.

Evidence: **numerically verified**. Stored predictions were rescored in Python. Repeated recordings provide a reproducibility check only.

## What was measured

Evidence: **numerically verified**. All 420 scores were recomputed in Python from the stored predictions.

The run used Julia 1.10.14 on Linux x86-64, a single Julia thread and one OpenBLAS thread. The [run manifest](run.toml) identifies the implementation at `dd3cf14`, a version from before this repository began. All nine code digests matched the source in this checkout at the time of the run. The [benchmark protocol](../../README.md) describes the seven model families, masks, scoring rules and data sources.

| Check | Outcome |
|---|---|
| Pinned downloads | 17 recordings or arrays and 4 upstream Python files matched their hashes |
| Julia loader and protocol checks | 47 passed |
| Python verifier unit tests | 9 passed |
| Independent [rescore](python-verification.txt) of stored predictions | 420 component scores and 63 summaries verified |

### Compared with the Windows run

Evidence: **implemented**. Two runs of the same package were compared. That finds drift and does not show which run is right.

| Check | Outcome |
|---|---|
| Model metadata compared with the archived runs | Ranks, selections and stopping reasons agreed for all 91 equations |
| [Component RMSE](scores.csv) compared with Windows | 414 of 419 finite scores differed by at most 1e-10 in their respective units |
| [Summary RMSE](summary.csv) compared with Windows | 57 of 62 finite summaries met the same absolute tolerance |

The one failed trajectory is the cubic EMPS model. It exceeded the divergence limit at sample 2,207, after 2,186 scored samples. Its RMSE remains infinite. The largest absolute change in a finite score was about 1.05e-6 mm for EMPS ARX. The comparison spans different Julia releases, code revisions and platforms. It cannot attribute a small difference to any one of these changes.

## How to reproduce it

Evidence: **numerically verified**. A separate Python fit agreed within 1e-10 on 25 of 27 control summaries. The other two are listed.

Follow the [run and verification commands](../../README.md) in a new directory. This replay used Python 3.12.16 with the pinned NumPy 2.4.6 and SciPy 1.17.1 for rescoring. The verifier checked the upstream metric, errors, prediction digests and divergence markers. It also passed with NumPy 2.3.5 and SciPy 1.17.0.

A separate Python control fit with the latter environment agreed with the fresh Julia fit within 1e-10 on 25 of 27 control summaries. The two remaining absolute differences were 6.17e-6 V for tanks FIR12 and 4.05e-7 mm for EMPS ARX. Independent refits may respond to conditioning and solver choice. Always compare the same predictions first.

The two CSV files concatenate the corresponding outputs by system in manifest order and then by amplitude. Per-fit timings and bytes are machine-specific. The raw recordings, fetched code and binary prediction arrays are excluded. The kite flight uses a separate protocol and was outside this replay.
