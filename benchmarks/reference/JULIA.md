# Julia experiment results

Seven fitted model families were evaluated on the five experimental systems using Julia 1.13.5 on 64-bit Windows with one OpenBLAS thread. The upstream Python scorer checked all 420 component scores and 63 summaries using the stored Julia predictions. Exactly one component failed during simulation. The EMPS cubic model crossed the numerical limit at sample 2,207, after 2,186 scored samples. Its reported RMSE is infinite. Every other trajectory remained finite.

Evidence: **numerically verified**. An independent Python scorer checked every score from the stored predictions, including the one failed simulation.

## Free-run RMSE

Evidence: **numerically verified**. The upstream Python scorer checked every value from the stored predictions. Performance beyond these records is not shown.

Both selection columns use recursive simulation for the reported test score. The columns differ in the loss that chose their term budget on an inner validation split. The domain column is the additional comparator defined for each system in the [protocol](../README.md).

| Test | Unit | Mean | ARX | FIR12 | Quadratic | Prediction-selected | Simulation-selected | Domain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Silverbox multisine | mV | 54.3012 | 7.7867 | 34.5402 | 7.7866 | 7.7860 | 7.7860 | 4.3840 |
| Silverbox full arrow | mV | 53.4817 | 15.5932 | 34.3824 | 15.5960 | 15.5949 | 15.5949 | 5.4349 |
| Silverbox shorter arrow | mV | 43.0096 | 7.0605 | 27.3991 | 7.0575 | 7.0560 | 7.0560 | 3.4271 |
| Cascaded tanks | V | 2.1324 | 0.7111 | 1.1531 | 0.7962 | 0.9919 | 0.9919 | 0.7185 |
| Wiener–Hammerstein | mV | 243.8977 | 204.6364 | 151.2131 | 205.1685 | 205.4835 | 205.4835 | 45.1794 |
| EMPS | mm | 82.6204 | 24.9038 | 91.6522 | 44.4266 | 17.8265 | 31.9285 | ∞ |
| Mirror at 100 mV | µm | 1.3538 | 1.2361 | 1.1256 | 1.2361 | 1.2215 | 1.2215 | 0.9729 |
| Mirror at 200 mV | µm | 2.7036 | 2.4779 | 2.2434 | 2.4780 | 2.4492 | 2.4492 | 1.9398 |
| Mirror at 300 mV | µm | 4.0300 | 3.6876 | 3.3288 | 3.6876 | 3.6445 | 3.6445 | 2.8651 |

The shorter Silverbox arrow is part of the full arrow. Each mirror value is the unweighted average of 18 component RMSEs. Results describe these records and dictionaries only.

## Published reference results

Evidence: **unresolved**. Published values were read, not recomputed, and their units are inferred. The modelling effort behind them differs.

**Published linear models beat every FROLS-selected model on all nine tests,
and beat the best model of any kind here on six.** The library's cubic model
wins on the three Silverbox tests. The published polynomial NARX beats the best
model here on all six tests that report one.

| Test | Unit | Best here | Selected here | Linear state space | ARX | Polynomial NARX |
|---|---|---:|---:|---:|---:|---:|
| Silverbox multisine | mV | 4.384 (domain) | 7.786 | 6.96 | 6.95 | 0.505 |
| Silverbox full arrow | mV | 5.435 (domain) | 15.59 | 14.4 | 14.3 | 1.41 |
| Silverbox shorter arrow | mV | 3.427 (domain) | 7.056 | 6.58 | 6.58 | 0.455 |
| Cascaded tanks | V | 0.7111 (ARX) | 0.9919 | 0.600 | 0.682 | 0.417 |
| Wiener–Hammerstein | mV | 45.18 (domain) | 205.5 | 43.4 | 43.4 | 30.5 |
| EMPS | mm | 17.83 (selected) | 17.83 | 5.20 | 11 | 2.65 |
| Mirror at 100 mV | µm | 0.9729 (domain) | 1.222 | 0.114 |  |  |
| Mirror at 200 mV | µm | 1.940 (domain) | 2.449 | 0.216 |  |  |
| Mirror at 300 mV | µm | 2.865 (domain) | 3.645 | 0.228 |  |  |

The first six rows quote Table 6 of
[Schoukens, Champneys, Beintema and Rogers (2026)](https://doi.org/10.1017/dce.2026.10067).
The mirror rows quote the linear state-space entry in the results sheet linked from the
[benchmark site](https://www.nonlinearbenchmark.org/results-reporting), read on
23 December 2026. Neither source prints units beside these numbers. We take
them from the paper's other tables and the site's submission template. Run
`python -I -B benchmarks/compare_published.py` to regenerate the comparison
from the [quoted values](published.csv) and the archived scores.

Test records, initialization windows and the RMSE definition match. The
modelling effort does not. The published ARX chose up to 20 lags of input and
output by an information criterion on held-out training data, and its regressors include the
current input. The state-space entries have orders 2 (Silverbox), 2 (tanks),
6 (Wiener–Hammerstein), 4 (EMPS) and 28 (mirror). The mirror entry repeats the
periodic input first to remove the initial transient, whereas the models here
start from measured lags. The published polynomial NARX uses powers of single
regressors up to orders 3 to 7 and no cross terms. These rows are the closest
relatives of the models here, not the best published results: the same paper
lists 0.241 mV on Wiener–Hammerstein. Here every family uses two lags or the fixed FIR lengths above,
fixed in advance without an order search, and only past inputs. Read this page as
a check of the software and its accounting. It does not show what the package
can reach on these systems. The tests are spent, so the models were not refitted.

## Reading the comparison

Evidence: **unresolved**. The rankings hold for these records and fixed lags. One already fails when orders are selected.

The strongest comparisons were often simpler than the selected quadratic models. The Silverbox model benefited from a cubic feedback term. Among these fixed lag choices the longer FIRs were strongest on the mirror and Wiener–Hammerstein data. That ranking does not carry over to models with selected orders: the published ARX, with 6 output and 12 input lags, scores 43.4 mV on Wiener–Hammerstein, against 204.6 mV for the two-lag ARX and 45.18 mV for FIR32. ARX won on Tanks. EMPS was the only case where the two selection losses chose different term counts. Four terms won on one-step validation loss and eight on simulation validation loss. The four-term model had the lower error on the held-out pulses. Its apparent advantage on a closed-loop dataset does not establish a causal or transferable relationship.

## Pinned upstream comparison

Evidence: **numerically verified**. An external forward solver selected the same terms on all 13 output equations, using the companion's design matrix.

The numerical forward solver from CompressedSensing v1.0.1 selected the same nonzero terms as the companion's simulation-selected FROLS on **all 13 output equations**. Eight of nine test summaries differed by less than 8e-12 in the reporting unit. The EMPS difference was 5.69e-7 mm. The independent Python scorer verified the upstream run's [60 component scores](kernel-scores.csv) and [nine summaries](kernel-summary.csv) against its own stored trajectories. See the [verification log](kernel-python-verification.txt) and [run metadata](kernel-run.toml).

This comparison used a verified source excerpt, the companion's design matrix and a common simulation routine. The first call on the 65,012-row Silverbox training matrix ran out of memory while allocating Givens rotations in UpdatableQRFactorizations. The successful run used the joint QR reduction described in the [protocol](../README.md). Each final residual norm agreed on the original and reduced rows. The tagged source experiment establishes numerical agreement for these data. Dependency resolution, package loading and the independently embedded full-package comparison are separate checks.

## SysIdentPy cross-check

Evidence: **numerically verified**. SysIdentPy source selected the same eight terms on four systems. The coupled mirror case was not exercised.

The [v0.9.1 numerical source](https://github.com/wilsonrljr/sysidentpy/tree/620eb27f01174c5a1753405b351e0646534994c6) selected the same eight terms in the same order as the Julia simulation-selected estimator on all four single-output systems. Five of six test scores agreed within 9e-11 in the reporting unit. On EMPS, the independent SysIdentPy fit gave 31.928388 mm versus 31.928525 mm for Julia. The largest coefficient difference was 2.37e-12 and the EMPS design's condition number was 3.73e7. The two recorded Python solver environments, NumPy 2.3.5 and 2.4.6, produced byte-identical predictions. NumPy 2.4.6 exceeds this tag's declared upper bound, so 2.3.5 is the primary comparison.

The independent experiment loaded a checksum-verified subset of the upstream numerical source. The NumPy 2.3.5 run used guarded imports for unused SciPy optimizers and separate SciPy-enabled loading and scoring. It did not exercise the complete package installation or the coupled mirror case. Use the [separate-environment commands](../README.md) to check a full installation.

## Verification

Evidence: **numerically verified**. Separate NumPy refits agreed within 1e-10 on 25 of 27 scores. The two larger differences are listed.

- The format, synthetic and experimental loader tests passed 47 of 47 checks on each of Julia 1.13.5 and Julia 1.10.14. On 1.10.14, the default precompilation subprocess failed with a Windows pipe error. Running the suite with `--compiled-modules=no` succeeded. The full empirical fit used 1.13.5.
- The [run environment](julia-run.toml) records source digests because a Git commit was unavailable at runtime. The optional compressed.jl adapter was inactive during the seven-model run and was subsequently updated to use the joint QR reduction. [Component results](julia-scores.csv) include instability flags, trial masks, prediction hashes and runtime observations. The [summaries](julia-summary.csv) retain full precision. The [independent verification log](julia-python-verification.txt) covers the stored trajectories.
- The [separate NumPy controls](README.md) refit their own coefficients. Of 27 matched scores, 25 agreed to absolute error below 1e-10. The Tanks FIR12 result differed by 5.36e-6 V on a poorly conditioned design with condition number 3.01e12. The EMPS ARX result differed by 1.06e-6 mm over 24,821 recursive steps. The tighter cross-language metric tolerance applies to identical prediction vectors.
- Cached recordings, raw upstream code and binary predictions are excluded from the package. Run the [reproduction commands](../README.md) to regenerate them. Refer to [attribution and access](../SOURCES.md) before sharing research data or derived material.


## Linux replay

Evidence: **numerically verified**. The scores of a repeat run under Linux were recomputed in Python. Platform, Julia release and package revision differ from the run above.

The [Julia 1.10.14 replication](linux/README.md) verifies the updated implementation on all five systems and records small differences from these results. The archived tables above retain the original Windows run.
