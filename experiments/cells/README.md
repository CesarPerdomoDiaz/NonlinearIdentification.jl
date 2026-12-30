# Voltage forecasts on 279 battery cells

Evidence: **independent experimental validation**. Locked before any forecast was compared with these cells. Two other programs recomputed the result, [one the forecasts](../../examples/physical_rescore.py) and [one the comparisons](recheck.py).

## Results

Evidence: **independent experimental validation**. 194 cells that played no part in fitting, selection or calibration. Each study ran once.

**Both coverage claims failed. The comparisons held on average, but at 45 °C a plain resistance is better at half of the offsets.** The [protocol](#protocol) fixed four conditions beforehand.

| Condition | Result | Met |
|---|---|---|
| 1. At least 80 % of new cells covered, 23 °C | 114 of 140, 95 % interval 74.0 to 87.5 % | **no** |
| 2. At least 75 % covered in the other laboratory, per temperature | 23 °C: 1 of 54 (0.0 to 9.9 %). 10 °C and 45 °C: 0 of 54 (0 to 6.6 %) | **no** |
| 3. Smaller error than the last voltage there, per temperature | see below | yes, at all three |
| 4. Smaller error than the resistance there, per temperature | see below | yes, at all three, on average over the offsets |

The band was the forecast ± 17.2 mV. In the two laboratories of the calibration it covered 69 of 77 cells (`HM`) and 45 of 63 (`INT`). A sound 90 % band covers 113 to 136 of
140 like cells in 95 % of studies, so 114 alone does not refute it. It does not show 80 % either.
Afterwards we also looked at the two laboratories, for which the protocol sets no limit. 45 of 63 is 71 % (58.7 to 82.1 %). If the `INT` cells were like the calibration cells, so few would have a chance of 0.2 %. So
the band does not suit `INT`, although 38 of the 79 calibration cells came from there.

**In the other laboratory the band does not hold, even at the same temperature.** There the mean error is 1.6 times as large. With the highest current,
43 of 54 cells leave the band if the charging pulse comes first and 24 if the discharging one does. At a lower current 36 cells leave it. We do not know why. A band calibrated in some laboratories need not hold in another one.

Mean RMSE per cell in mV, 10 s ahead. The differences are equation minus the other forecast. In each comparison the intervals hold together for the three temperatures.

| Cells | Equation | Last voltage | Resistance (fitted at 23 °C) | Difference to the last voltage | Difference to the resistance |
|---|---:|---:|---:|---:|---:|
| 140 new ones, 23 °C | 2.54 | 39.09 | 11.16 | −36.55 (−36.74 to −36.36) | −8.61 (−8.68 to −8.54) |
| Other laboratory, 23 °C | 4.16 | 38.94 | 11.21 | −34.78 (−35.52 to −34.03) | −7.05 (−7.54 to −6.56) |
| Other laboratory, 10 °C | 15.60 | 54.23 | 20.79 | −38.63 (−38.78 to −38.49) | −5.20 (−5.36 to −5.03) |
| Other laboratory, 45 °C | 11.47 | 28.87 | 12.77 | −17.40 (−18.10 to −16.70) | −1.30 (−1.53 to −1.08) |

At 23, 10 and 45 °C the equation had a smaller mean RMSE per cell than the last voltage and than the resistance on 54, 53 and 54 cells of the other laboratory, with 0, 1 and 0
unusable ones left out. These are the numbers of cells compared. The last voltage is an easy opponent here, because in about a quarter of the forecasts the current changes within the 10 s and the equation knows the
planned change. The resistance knows it too. It is one value for all temperatures, fitted like the equation at 23 °C on the development cells. At 10 and 45 °C
this is no comparison with a resistance measured there.

**At 45 °C the gain over the resistance depends on the offset.** A forecast every 10 s always has the same offset, the number of the sample at which it is made modulo 10, counted from 1. The pooled gain comes from offsets 1 to 5. At the other five the resistance is better on every
cell. Pooled, the equation is better on 50 of the 54.

| Offset at 45 °C | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Equation, mV | 10.41 | 13.11 | 12.21 | 11.84 | 10.78 | 9.94 | 12.09 | 11.61 | 11.18 | 10.78 |
| Resistance, mV | 9.14 | 18.45 | 15.95 | 14.50 | 13.41 | 12.50 | 11.51 | 10.83 | 10.21 | 9.66 |
| Cells on which the equation is better | 0 | 54 | 50 | 46 | 49 | 49 | 0 | 0 | 0 | 0 |

At 10 and 23 °C the equation has the smaller mean error at every offset, on at least 48 of 53 and 49 of 54 cells. The last voltage is worse on every cell at every offset and temperature.

No forecast failed. One cell was unusable at 10 °C and counts as not covered: its logged current was 0.95 A off the programme at the first sample after a switch, and 0.6 A are allowed. That sample comes 0.29 to 0.34 s after the switch in `INT`, 0.30 to 0.36 s in `HM` and 0.30 to 0.36 s in `SIE`. A second program scored all forecasts again, another one all comparisons, and nothing differed.

**Files.** In [`study`](study): plans, locks, equation, band, summaries, and tables per cell, visit and offset. `comparison_visits.csv` has the RMSE of every offset.

## Questions

Evidence: **unresolved**. Open questions.

1. **Coverage.** A 90 % band is fixed on some cells. How many cells that were never used does it cover?
2. **Transfer.** Do the same equation and band hold on cells of another laboratory, and at temperatures that were never used? Does the equation forecast better there than the last measured value?

A *unit* is one cell. The forecasts are of terminal voltage from the applied current. This says nothing about ageing,
safety or cells of another type.

## Recordings

Evidence: **unresolved**. From the article. We checked only the pulses used here, against the current that the article states.

F. Stroebl, R. Petersohn, B. Schricker, F. Schaeufl, O. Bohlen and H. Palm, *A multi-stage lithium-ion battery
aging dataset using various experimental design methodologies*, Scientific Data 2024,
[doi:10.1038/s41597-024-03859-z](https://doi.org/10.1038/s41597-024-03859-z). Archive
[doi:10.6084/m9.figshare.25975315.v1](https://doi.org/10.6084/m9.figshare.25975315.v1), 279 ZIP files. The article states CC BY 4.0. The
archive page names no licence. No recording is copied into this repository.

By the article all cells are of one type (Samsung INR21700-50E, 4.9 Ah). Three laboratories tested them with one protocol, `HM`, `INT` and `SIE`.
Every cell first went through the same test, before any ageing, at 10, 45 and 23 °C. It contains current pulses of 30 s at
a third, two thirds and all of the rated current in both directions, at several states of charge. The sampling interval is not stated.

## Roles

Evidence: **implemented**. `roles.jl` regenerates the table. The expected range is an exact calculation.

[`roles.jl`](roles.jl) assigns them from the file number and the laboratory alone and writes [`cells.csv`](cells.csv).
It orders the cells by the SHA-256 value of a fixed text with the file number.

| Role | Cells | Laboratories | Use |
|---|---:|---|---|
| Development | 6 | 5 `HM`, 1 `INT` | Read the format, choose the equations and scales |
| Calibration | 79 | 41 `HM`, 38 `INT` | Set the width of the band |
| Assessment | 140 | 77 `HM`, 63 `INT` | Question 1 |
| Transfer | 54 | `SIE` | Question 2 |

If all cells are alike, the band covers 113 to 136 of the 140 cells in 95 % of such studies.

```sh
julia experiments/cells/roles.jl experiments_meta.csv listing.json
```

## Order of work

1. This registration is committed and pushed.
2. Only the first test of the six development cells is opened, and of its pulses only those at 23 °C.
3. The protocol follows: exact pulses, sampling, horizon, equations, scales, limits and decisions. Extraction, runner and rescoring are tested on
   synthetic files and the development cells.
4. Two programs cut the visits of the other cells. They print names, clock values and defects, and nobody looks at a voltage.
5. The plans are locked and pushed. Then each study runs once.

The protocol of step 3 is [below](#protocol).

**Read by programs only until step 5, now spent:** all pulses of the calibration, assessment and transfer cells. **Closed for this study:** every recording after the
first test, the remaining parts of the first test, and the 10 and 45 °C pulses of all cells but the 54 for transfer.

A cell without a usable recording counts as not covered. The result is published whatever it is.

## Protocol

Evidence: **unresolved**. Written after the six development cells and before any other cell was opened. A separate check tried to refute the first version, and this one has its corrections. The [results](#results) are above.

**Visits.** At 50 % charge every cell gets six pulses: a third, two thirds and all of 4.9 A, first in one direction, then after
a rest of about 30.5 s in the other. Each is one visit of 90 samples, one per second. [`extract.py`](extract.py) takes the recorded row
nearest to each second, at most 0.12 s away, and copies the voltage as written. It averages and interpolates nothing. The samples start 0.9 s after the
current does. The first sample of the counter-pulse then comes about 0.3 s after that switch, and the last one of the first pulse 0.2 s before the current stops.
In all six development cells the former still has the largest error of the quadratic equation, 13 to 16 mV against 9 to 10 mV without it (computed separately). The band therefore
depends on how soon after a switch the voltage is read, and the clock values per laboratory are published with the result.

**Second extraction.** [`second_extraction.py`](second_extraction.py), written apart from the first, cuts every visit by other means and compares all samples. The plans are locked only when every cell with a usable visit was compared and no sample differs.

**Unusable visits.** A visit is unusable if a label is missing, its clock runs backwards or has a gap at a sample, a voltage is no number, or the
current is more than 0.1 A off the programme (0.6 A in the first sample after a switch, where the logged current of one tester
still settles). Its cell then counts against the band, in calibration and in assessment.

**What may still change in step 4.** Grid, tolerances, current limits and programme stay. Only the reading of a format may be repaired (header, separator,
encoding, time format, place of a label, clock or unreadable rows outside a visit), judged by names, clock, labels and current, for all cells of that format, and with a log entry
before the lock. No cell is excluded. With more than 7 unusable calibration cells no band exists. Then no row below is met, and that is the published result.
Eight cells had a repeated capacity measurement in this test by the article, `k08` to `k11` of stage 1, cells 01 and 04. They stay in.

**Forecast.** Voltage 10 s ahead, from the voltage and current of now and 5 s before, and the currents that the programme sets for 5 and 10 s later.
That plan is known in advance on a tester. In a vehicle it would not be. Positive current charges the cell.

**Equations.** Three candidates: affine without the older values, affine with them, and quadratic with them. The runner leaves out one development cell at a time and
keeps the one with the smallest squared error, which is the quadratic one. With the cell left out its RMSE on the six cells was 2.4 mV, that of the affine one with older values 2.8 mV.
On the same targets the last voltage had 39 mV and a resistance alone 11 mV.

**Band.** 90 %, from the largest error of each of the 79 calibration cells over all visits. The same equation and band serve all four plans.

**Comparisons.** With the last voltage, and with the last voltage plus a fixed resistance times the planned change of current. The resistance is
fitted on the development cells. [`compare.jl`](compare.jl) stores the RMSE of the three forecasts per cell, visit and offset, and says how many cells it could not use. One RMSE per cell enters the
interval. The intervals of a comparison hold together for the three temperatures. [`recheck.py`](recheck.py) computes all of it again.

**Decisions.** The plans run once each, in the order `coverage_23`, `transfer_23`, `transfer_10`, `transfer_45`, after all four are locked and pushed. A stopped run is only
resumed. All numbers are published in any case.

| Condition | Measure | Limit |
|---|---|---|
| 1. Cells covered of the 140 for assessment, 23 °C | lower end, 95 % Clopper-Pearson interval | at least 80 % |
| 2. Cells covered of the 54 of the other laboratory, per temperature | lower end, 95 % Clopper-Pearson interval | at least 75 % |
| 3. Mean RMSE per cell of the equation minus the last voltage, other laboratory, per temperature | upper end, 95 % simultaneous paired interval | below 0 mV |
| 4. Mean RMSE per cell of the equation minus the resistance, other laboratory, per temperature | upper end, 95 % simultaneous paired interval | below 0 mV |

If a condition is met, this sentence may be written, and no wider one:

1. "Of 140 new cells of this study, tested in the two laboratories of the calibration, n were covered in six pulses at 50 % charge and 23 °C (95 % interval a to b). If cells are independent, this supports a coverage of at least 80 % of such cells."
2. "Of 54 cells of a laboratory that the calibration did not use, n were covered in the same pulses at T °C (95 % interval a to b). If cells are independent, this supports a coverage of at least 75 % of such cells there."
3. and 4. "At T °C the equation had a smaller mean RMSE per cell than the last voltage (the resistance) on n cells of the other laboratory, with m unusable ones left out." One failed forecast means that the condition is not met.

**Chances.** If all cells are alike, usable and independent, the first condition is met with a chance of 79 % (122 of 140 cells), the second at 23 °C with 79 % (47 of 54), and both with 68 %. With 54 cells
a limit of 80 % would fail a sound band more often than not, so we chose 75 % before any of these cells was opened. With four unusable cells the
chances fall to 60 and 32 %. At 10 and 45 °C we expect the band to fail,
because resistance depends on temperature and the equation does not know it.

**What it cannot show.** Cells share test chambers, testers and batches. The intervals ignore that and can then be too narrow, so the covered cells are also
counted per laboratory, without a limit. One cell type, new cells, one state of charge.

**Published files.** Plans, locks, the summary, equation, band, tables per cell, visit and offset, and the SHA-256 values of the programs here, which are committed together with the locks. Not `forecasts.csv` and the visits, which hold the
recorded voltages. The commands below make them again.

**Reproduce.** With Python 3.11 or later and Julia, in this folder. The published locks belong to Julia 1.13.5 and the package at commit `2a22632`.

```sh
python fetch.py calibration DOWNLOADS        # and development, assessment, transfer
python extract.py DOWNLOADS STUDY/visits calibration 23        # and the other roles, transfer also at 10 and 45
python second_extraction.py DOWNLOADS STUDY/visits calibration 23        # the same list
python plans.py STUDY
julia --project=../.. ../../examples/physical_study.jl lock STUDY/coverage_23.toml
julia --project=../.. ../../examples/physical_study.jl run STUDY/coverage_23.toml
julia --project=../.. compare.jl STUDY/coverage_23.toml
python ../../examples/physical_rescore.py STUDY/coverage_23.toml
python recheck.py STUDY/coverage_23.toml
python rehearse.py FOLDER julia        # the whole chain with invented cells and planted faults
```
