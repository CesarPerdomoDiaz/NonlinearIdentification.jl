# Independent control measurements

On 13 December 2026, the separate Python verifier ran the pinned upstream loaders and RMSE routines with the [recorded environment](protocol.json). The original MAT and NPY arrays were checked against [the manifest](../sources.toml). The mirror test combines three outputs, three realizations and two periods per amplitude. Its reported value averages the 18 component RMSEs. The two arrow results overlap.

Evidence: **numerically verified**. All 180 scores agreed with a direct calculation on the same prediction. The polynomial and selected models are not covered.

| Test | Unit | Training mean | ARX(2,2) | FIR(12) |
|---|---|---:|---:|---:|
| Silverbox multisine | mV | 54.30118 | 7.78665 | 34.54018 |
| Silverbox full arrow | mV | 53.48166 | 15.59322 | 34.38242 |
| Silverbox shorter arrow | mV | 43.00962 | 7.06053 | 27.39909 |
| Cascaded tanks | V | 2.13242 | 0.71107 | 1.15313 |
| Wiener–Hammerstein | mV | 243.89769 | 204.63645 | 151.21309 |
| EMPS | mm | 82.62037 | 24.90375 | 91.65217 |
| Mirror at 100 mV | µm | 1.35384 | 1.23608 | 1.12564 |
| Mirror at 200 mV | µm | 2.70361 | 2.47792 | 2.24343 |
| Mirror at 300 mV | µm | 4.03002 | 3.68764 | 3.32876 |

The control fits were made with NumPy least squares on the pooled eligible rows. Every simulator received the known inputs and only the permitted measured history. All post-prefix poison checks passed. Each of 180 output-level scores was finite and agreed with a direct calculation on the same prediction to relative tolerance 1e-9 plus absolute tolerance 1e-10. The full run contained 64 training and test trajectory entries and 27 summary values. These numbers establish a reference for the protocol. They do not measure Julia performance or validate the polynomial or selected models.

- [Summary](summary.csv) contains the unrounded scores.
- [Component values](scores.csv) include the mask, elapsed times, coefficient and prediction hashes. A fit cost repeats across affected outputs. Times are descriptive and hardware-dependent.
- [Signals](signals.csv) contains native sample intervals and raw array digests.
- [Archive checksum](controls.sha256) identifies the baseline archive of 21 coefficient matrices and 72 simulated suffixes, which is not included. The verifier read all 93 stored arrays back and checked equality. A different NumPy or BLAS build may change final bits. Compare values with tolerance when rerunning.

Use the [verification commands](../README.md) with an empty output directory to regenerate this evidence. See [source acknowledgements and modification notices](../SOURCES.md). The recordings and the generated predictions are not included.

