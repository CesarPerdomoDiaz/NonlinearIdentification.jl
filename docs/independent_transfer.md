# Silverbox excitation transfer

Locked before viewing the additional record. [Silverbox](https://www.nonlinearbenchmark.org/benchmarks/silverbox)
is an electronic realization of Duffing dynamics. This study uses a new
excitation on the same system. The additional record is separate from
the [ECC 2013 experiment](https://doi.org/10.23919/ECC.2013.6669201).
No open-loop comparison, cross-device claim or replication claim.

Evidence: **independent experimental validation**. Two systems, each scored once on a separate recording. The rules were
committed before, but one eligibility check of the Silverbox record was relaxed, see below. The device is the same, or not known to differ.

Use [pinned CSV files and README](https://github.com/biaslab/nsi-silverbox/tree/728f07e4539d4f7da76a4778b52a756260b488ac/data/Silverbox)
without redistribution. Use V1 as input and V2 as output in volts.
The [official loader](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/f9fb3883086870a27b31917ccde1f78c95d53cb2/nonlinear_benchmarks/benchmarks.py)
gives 610.35 Hz and the first SNLS multisine start. The mirror README
gives the single Schroeder period. One-based rows exclude headers.

| Role | File | Git blob | Data rows |
|---|---|---|---|
| Development only | SNLS80mV.csv | e2da84aacb3ec60959274bbe1fd8e47be66ff0b2 | 40987–49178 |
| Single assessment | Schroeder80mV.csv | f20f65d95a4d9dc49cd75f76ad74f30173dc3f5c | 10585–11608 |

Check blob identities, finite complete channels, expected row counts and
no indicated overload. Ignore an empty trailing column. Require both
Ovld2 and Ovld1 clear in the transfer window. Stop on ambiguous flags.
Reset history between records. At origins t=4 through N−4 predict
y[t+4] using outputs through t and inputs through t−1. This one-sample
input delay is imposed for evaluation. It is not a measured latency.

Compare persistence y[t], linear extrapolation y[t]+4(y[t]−y[t−1]),
affine OLS on (1,y[t],y[t−1],y[t−2],u[t−1],u[t−2],u[t−3]) and that
same design with y[t]^3. Fit only on 8,185 development rows with QR.
Permit training-only scaling with intercept. Stop on rank or finite failures.
Do not demean full records, tune, select phases or refit on the transfer.
Require agreement with a second solver to 1e-8 V per prediction.
Report count, RMSE and nearest-rank p99 absolute error in mV on all
1,017 common targets and by (t−4) mod 4. No inference from treating
overlapping rows as independent trials.

## Numerical replay of the locked record

Evidence: **independent experimental validation**. One change of excitation on one circuit.

The protocol was committed at `e4c10e7657093f00f8fe798f68c66691d637e97b`.
The original `Schroeder80mV.mat` in the same revision of the mirror has Git
blob `97147a2d2eb65913ec653fd567cec785da8de297` (2,097,520 bytes).
Its two MATLAB v5 matrices at offsets 128 and 192 contain **scalar** uint8
zeros for Ovld2 and Ovld1. The first CSV row holds both flags and the
blanks below it are padding. This checks file-level flags only.
The locked rule asked for clear flags in the transfer window, where the cells
are blank. Clear flags for the whole file were accepted instead. That departs from
the rule, and no record shows that it was decided before scoring.

Run `node examples/silverbox_transfer.js /path/to/data/Silverbox` with
the two unmodified CSV files. The study consumed the full registered
transfer window. Never tune on it. Values are RMSE / p99 in mV.

| Offset | n | Persistence | Extrapolation | Affine | Cubic |
|---|---:|---:|---:|---:|---:|
| all | 1017 | 105.55421 / 468.60000 | 212.61012 / 913.15000 | 35.44427 / 87.72229 | 35.46828 / 89.40858 |
| 0 | 255 | 88.55587 / 301.61000 | 253.90955 / 954.00200 | 34.59262 / 74.94149 | 34.89961 / 76.22646 |
| 1 | 254 | 126.26106 / 484.09000 | 248.88546 / 988.65000 | 30.31175 / 63.86001 | 30.74658 / 64.04848 |
| 2 | 254 | 120.33246 / 512.43000 | 159.78886 / 701.38600 | 32.54384 / 74.87478 | 31.61667 / 65.15760 |
| 3 | 254 | 79.47238 / 361.29000 | 169.67583 / 573.84825 | 43.02171 / 156.66507 | 43.23430 / 157.82024 |

Twice-orthogonalized QR agreed with the separately fitted Givens
coefficients to 1.98e−14 V or better in each forecast. A separate
Givens versus Jacobi SVD calculation agreed to 1.77e−14 V. The script
freezes the Givens coefficients as regression references. The
original run read verified GitHub line ranges. The [package replay](#package-replay)
later repeated the calculation in Julia on the full files.

Both fits beat both baselines at all four offsets. Adding the cubic
term improved both losses at offset 2 alone and worsened both pooled
losses. Offset 3 had the largest tails for the fits. This is physical
evidence for one change of excitation on one circuit. It says
nothing about other devices.

## Prospective battery transfer

Evidence: **unresolved**. The plan. The next section reports the outcome.

[Sheikh et al., §§6–7](https://doi.org/10.1016/j.est.2024.112581) describe
a 1 Ah NMC/graphite pouch cell at 25 °C under designed and drive-cycle
excitation. Use [TU/e PyBatteryID](https://github.com/tue-battery/PyBatteryID/tree/eea9b8cb87808e09ddeff96480c7b8fbef5b15c9/examples)
notebooks 1_1 and 1_2. Under `examples/data/nmc/` use
`identification_data.npy` (814147 bytes, Git blob
`60f9178d00cc09fb4d75a12853d98bef7496cf75`) for implementation.
Keep `validation_data.npy` (358147 bytes,
`5ab441e79501df14c15e3493751972e0eafc5a74`) sealed until independent
development parity. Exclude `drive_cycle_data.npy`. Do not redistribute
raw data or execute pickle. Require matching hashes, field names, lengths,
little-endian Float64 blocks, finite values and exact 1 s steps. Require
33900 development samples and 14900 validation samples. Stop on discrepancies.

Reset history per record. At one-based origins t=4…N−4 forecast terminal
voltage y[t+4] in V using voltage through t and current u in A through
t−1, positive charging per the authors' SOC convention. The input delay
is imposed. Use the same baselines and affine predictors as above.
The fourth model adds u[t−1]|u[t−1]| to the affine design. Fit with QR
on development only. Require full rank and independent SVD agreement
within 1e−7 V per development prediction before opening validation once.
Require the same agreement on validation. Report count, RMSE, MAE and
nearest-rank p99 absolute error in mV pooled and by (t−4) mod 4. No
tuning or exclusions. One profile transfer cannot establish cell-to-cell
generalization. Table 1 LPV simulation has full input and different
initialization. Do not rank the methods against that table.

## Battery results

Evidence: **independent experimental validation**. A negative result. The last value beat both fitted models.

The protocol was committed at `ff5bd0b503f804f7391440767c3be8edd2ea14cc`.
The development file contained 33,900 finite triples, with every clock
increment exactly one second. On 33,893 aligned training rows the
one-sided Jacobi SVD gave ranks 7 and 8. The smallest singular values
were 0.78164 and 0.78142. Independently fitted Givens QR agreed within
1.21e−13 V over every training prediction before the public validation
record was opened. Agreement on that record was within 1.96e−13 V.
Both files passed pinned Git identity, layout and clock checks. Only
the three numeric blocks were decoded, with no object deserialization.

Run `node examples/nmc_transfer.js /path/to/examples/data/nmc --replay`.
Omit `--replay` for development only. Values are RMSE / MAE / p99 in mV.

| Offset | n | Persistence | Extrapolation | Affine | Signed quadratic |
|---|---:|---:|---:|---:|---:|
| all | 14893 | 21.64308 / 12.58404 / 74.95684 | 25.22929 / 13.37259 / 87.15772 | 22.40998 / 13.27254 / 82.33385 | 22.60547 / 13.42626 / 83.79206 |
| 0 | 3724 | 21.41306 / 12.53851 / 73.16567 | 24.46612 / 13.06599 / 91.27377 | 22.25869 / 13.20215 / 80.78033 | 22.45486 / 13.35273 / 83.39135 |
| 1 | 3723 | 21.37772 / 12.55935 / 75.08354 | 25.85553 / 13.31600 / 86.55432 | 22.18989 / 13.24916 / 82.18094 | 22.39844 / 13.41442 / 84.51377 |
| 2 | 3723 | 21.78462 / 12.57886 / 76.96973 | 26.04095 / 13.54537 / 91.40997 | 22.47632 / 13.28002 / 82.98207 | 22.66640 / 13.42767 / 83.16677 |
| 3 | 3723 | 21.99087 / 12.65944 / 74.32177 | 24.51218 / 13.56308 / 82.70275 | 22.71136 / 13.35884 / 82.30835 | 22.89876 / 13.51023 / 83.80106 |

Persistence beat both fitted models on every metric at every offset.
The extra nonlinear term worsened all three pooled metrics. The
validation profile is spent. Do not select a new model or delay on it.
This is a negative physical result on one cell, under an imposed delay.
It neither evaluates the paper's simulation task nor establishes
cross-cell performance. The agreement check uses the independently
computed SVD coefficients stored in the replay. The package replay below
later confirmed alignment and metrics in Julia.

## Package replay

Evidence: **numerically verified**. The package is compared with separately computed coefficients.

Run `julia --project=. examples/physical_transfer.jl "$SILVERBOX" "$NMC"`
on the pinned original files. Alternatively pass both directories after
the two existing heater files to `examples/maturity_replay.jl`. A run
with heater files alone skips both new physical checks. The Julia code
uses the package's direct four-step fit with U(2) as the most recent
input. Require QR and full rank. Compare every package prediction with
the frozen independent coefficient vectors, including the NMC training
predictions before loading the test profile. Check all 100 loss entries
to 1e−5 mV, with no phase selection. Run `test/physical_alignment.jl`
for a synthetic check of origin alignment and tolerance boundaries.

The replay passed for both systems at `269c419` and again at `3b35921`, as
recorded in the [inventory](assessment_inventory.md). Both assessments are
spent, so a further replay checks software and adds no evidence.
