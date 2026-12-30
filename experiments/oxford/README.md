# Voltage prediction under a new cell and load regime

**Closed and spent.** [The prospective comparison failed on all three
held cells](results.md). The following is the historical registration.

Evidence: **independent experimental validation**. One frozen assessment on three held cells, with a negative result. What follows is the registration.

## Stage 0 · prospective design and container inspection

Evidence: **unresolved**. Registered plan, no result in this section.

**Scope at this stage.** Inspect the ZIP directory only. No member may
be read. Future stages require separate recorded decisions. Consult
[the inventory](../../docs/assessment_inventory.md) before any work. The original
registration never reopens a spent or sealed stage.

### Question and provenance

Can an input–output equation learned on the dynamic drive of two cells
predict terminal voltage on **different cells** during both the drive
and a sustained high-current discharge? This is a prediction problem
on a cell cycler. It does not estimate available power, identify
electrochemical parameters or validate safe battery operation.

Use Experiment I only from A. Schommer and D. Domenico Sciortino,
Oxford Brookes University, [Experimental Investigation of Power Available
in Lithium-Ion Batteries, v1](https://doi.org/10.5281/zenodo.12543440)
(2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit the original authors for the recordings. Planned transformations
are unit and clock checks, lag construction, model fitting, prediction,
simulation and aggregation. Redistribute no recordings or per-sample
derivatives. No endorsement is implied.

[Schommer et al., Journal of Power Sources 618, 235168 (2024)](https://doi.org/10.1016/j.jpowsour.2024.235168),
sections 2.3, 2.4 and 3.1, describe five fresh Melasta 6.8 Ah pouch cells,
five replicates per cell, a shared cycler and a fixed test design. The
nominal conditions for Experiment I are 25 °C, 40 kPa, 20% initial state
of charge and a pulse at the neutral point of the drive (50 s). Current
is positive into the cell. The 30 s discharge pulse is nominally −68 A.
The paper gives a cycler voltage precision of 0.75 mV. Do not equate this
with an independent noise estimate or use it to remove observations.

These public design facts and the publisher's file metadata motivate
the split. The source paper discusses the original power study. We make
no replication claim and use no published outcome as a target for voltage
prediction. No raw file, header, response series or model comparison
was inspected to choose cells, windows, families or gates.

### Split, evidence and limits

- Require five unambiguous cell identities, each with five identifiable
  repetitions. Use the first two cells in ascending numeric ID order for
  development. If IDs are alphabetic, order the literal uppercase ASCII
  labels. Stop if the cell and repeat axes cannot be distinguished.
  Preserve all five repetitions. Never infer independence from file count.
- For the two development cells admit only the drive before the power
  pulse to fitting, scaling or baseline construction. Keep their pulse
  responses out of the analysis. Develop only on those cells. No
  identification from assessment prefixes.
- Hold out the other three **entire** cells. Report the dynamic drive as
  device transfer and the sustained pulse as the joint device and load
  change. Report the transition separately. Use the measured terminal
  voltage as the target and past measured current and voltage as history.
  No future measured current in issued forecasts. A free simulation
  conditional on recorded current must be labeled as a replay.
- Different specimens share one laboratory, procedure and drive. A
  repeated current program motivates a strong training-profile baseline
  on the shared portion. Preserve an affine lag model, a model with a
  fixed nonlinear term, persistence and a finite-difference extrapolation
  as minimum comparators everywhere. Account for any difference in
  available inputs. Test the sustained-pulse change separately from a
  change of instantaneous current range.
- The primary comparison is prospective rolling voltage RMSE on the
  pulse. Require the nonlinear model to beat every applicable comparator
  on RMSE with no larger p99 absolute error on **each** held cell,
  without a single failed forecast, before calling the change useful
  on this set. Report every run, horizon and offset, bias, tails,
  failed forecasts and free simulation even when the primary result is
  negative. No population inference from three cells or 15 repeats.
- This is a new electrical system and an independent physical device
  comparison. It cannot establish laboratory, chemistry or temperature
  transfer. Leave Experiment II closed. Neither the cell identity
  across the two experiments nor a new laboratory is established.

### Order of operations

1. Pin [the publisher's record](https://zenodo.org/records/12543440)
   and the exact file `Experiment-I.zip`, MD5
   `868129c8537b1163f8816e850b587a3f`. Acquire two opaque copies by
   different HTTPS clients. Require byte equality and the publisher
   digest, record SHA-256, and compare the two container directories
   with independent ZIP libraries. Only names, sizes, compression,
   flags, CRCs and structure are admissible. No decompression.
2. Commit the inventory outcome before any member read. If needed, allow
   only an explicitly named development file for schema and timing
   characterization, with no voltage outcomes or model fits. If structure
   fails to separate devices, require independent metadata or stop.
3. Before development model fitting, commit the exact signal map,
   clock, causal availability, split rules, pulse isolation, lag lengths,
   physical baselines, initialization, horizons, eligibility, tolerances
   and implementation after fabricated-data rehearsal. Verify on the
   development partition first. Do not infer sensor latency from fit
   quality. Stop or narrow the physical claim when it is unknown.
4. Freeze both independent paths, environment, training inputs,
   parameters and thresholds before releasing held data to a single
   sealed evaluation. Require independent parsing, prediction and scoring.
   A failed assessment is spent. No replacement, interpolation to repair
   a failed gate, cherry-picking offsets or retuning.

A provisional question can fail eligibility. The absence of a test score
is a different outcome from an unsuccessful predictive comparison.
