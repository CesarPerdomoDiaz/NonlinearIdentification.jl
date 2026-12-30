# Test a forecast on physical units

Evidence: **implemented**. Tests run the whole procedure on synthetic recordings. One study on battery cells has been run with it.

This runner turns recordings from real units into one result: did a forecast
band, fixed in advance, contain the outcome on new units? It also compares the
model with holding the last measured value. The numbers it prints for its demo are
synthetic and only show the procedure. A real one is the [study on battery cells](../experiments/cells/README.md).

A *unit* is what you want to generalize to, usually one device. Several visits
to the same device are one unit. A band that holds for new recordings of old
devices says nothing about new devices.

## Try it first

```sh
julia --project=. examples/physical_study.jl demo ../study
julia --project=. examples/physical_study.jl check ../study/plan.toml
julia --project=. examples/physical_study.jl lock ../study/plan.toml
julia --project=. examples/physical_study.jl run ../study/plan.toml
python examples/physical_rescore.py ../study/plan.toml
```

`demo` writes 130 short synthetic recordings and a complete `plan.toml`. Copy
that file and edit it for your own study.

## How many units

Evidence: **numerically verified**. Exact binomial calculations. Tests compare them with separately computed values.

| Role | Units | Why |
|---|---|---|
| Development | at least 2, better 4 to 6 | Chooses and fits the equation. Each unit is left out once. |
| Calibration | at least 9 for a 90% band, better 19 or more | Sets the width. With 9 the largest error of all decides it. |
| Assessment | 140 for an interval of about 84 to 94% | Measures coverage. Twenty units only give about 68 to 99%. |

The last row assumes that 90% of the assessment units are covered and gives the
exact 95% binomial interval.

That interval describes the one band you calibrated. The guarantee is an average
over calibration sets, so a single band can cover more or less than its level.
A valid study therefore often gives an interval that leaves the level out:

| Calibration units | Assessment units | Level | Interval leaves the level out | Covered units in 95% of studies |
|---:|---:|---:|---:|---:|
| 9 | 140 | 9/10 | 59% | 92 to 140 |
| 19 | 40 | 9/10 | 20% | 28 to 40 |
| 19 | 140 | 9/10 | 44% | 102 to 139 |
| 99 | 140 | 9/10 | 16% | 114 to 135 |

So do not judge the method by whether the interval contains the level. The last
column answers that question. It is exact if all units are alike. More
calibration units narrow it. For your own numbers:

```sh
julia --project=. examples/physical_study.jl design 19 140 9/10
```

## Steps

1. **Record.** One CSV file per visit, with a header, a time column in seconds
   and one column per signal. Every visit has the same number of samples. Do not
   resample or fill gaps. Add a column with the unit and the date. Two short recordings from a
   coarse sensor can otherwise have the same content, and the runner refuses copies.
2. **Write the plan** before looking at any calibration or assessment recording.
   Assign each unit to one role by a rule that ignores the outcome, for example
   the order of serial numbers from a random list. Fix the horizon, the level,
   the candidate equations and the scale of each output from the application.
3. **`check`** as often as needed. It shows ranges for development recordings
   only. Compare signs, units and delays with your notes. For calibration and
   assessment files it says which ones have a wrong header, row count, clock or
   cell, and prints no value from them. Repair a broken export now. After
   `lock` a file that the lock lists cannot be repaired any more.
4. **`lock`** stores a SHA-256 value of the plan, every recording, the runner and
   the package source, and the Julia version. Assessment recordings may still be
   missing. Commit `plan.toml`, `plan.lock.toml` and `.gitattributes`, or send the
   printed value to a second person. `lock` adds the line `* -text` to
   `.gitattributes` in the folder of the plan, because Git for Windows would
   otherwise change line endings and with them every SHA-256 value. The line applies
   to every file in that folder, so give the study a folder of its own. If your
   recordings lie outside it, add the same line there.
5. **`run`** once. It refuses to start if anything changed, if a visit is missing
   or unreadable or if a file is a copy of another. Files recorded after the lock
   can still be repaired. It then fits and calibrates, stores the model and the
   band, writes the `.opened` markers, and only then compares forecasts with the
   assessment. It needs write permission in the folders of the plan and the
   recordings. If it stops before it has written `summary.toml`, use the same
   command again on the same computer. It finishes the study with the stored
   band, as long as every recording still has its content and its name. Leave the
   results folder as it is. If the message names a damaged file, see
   [If a file is damaged](#if-a-file-is-damaged). A run that stops before it
   writes the markers has compared no forecast with the assessment. Repair only what
   the message names and use the same command again. If the plan itself is
   the cause, for example because no finite band is possible, state the first plan and its lock in the
   report. Do not write another plan because you did not like the band. The narrowest band of
   several plans covers fewer units than its level says.
6. **Rescore** with `physical_rescore.py`, if possible on another computer by a
   second person. It needs Python 3.11 and not this package. It compares all files
   with the lock and says how many assessment files were recorded or emptied after it. About
   those the lock says nothing. It checks that the stored equation is the
   candidate of that name, reads only values that had arrived and starts at the first
   possible origin. It evaluates the equation, and derives the scaling from the development
   files, the band from the calibration files with a margin from the development files, and every
   score from the assessment files. It needs the
   `.opened` file next to the plan. It cannot check the fit itself, with the rank,
   the condition and the stop in `model.toml`, or the interval of the RMSE difference. Its
   last line lists what it does not check. The second person compares the printed lock value with the one received before the run.
7. **Report** the whole results folder, with the units that could not be used.

For a visit that will never have a usable recording, put an empty file in its
place, in either role. The unit then counts against the band. The runner never
does this for you. A calibration file that the lock lists can no longer be emptied, an
assessment file can.

### Number format

`check` and `lock` accept a cell of a column that the plan uses only if it is a
plain decimal number such as `-0.25`, `12` or `1.5e-3`, with a point and without
quotes. Hexadecimal numbers, `NaN`, `Inf` and numbers too large for double
precision are refused. A cell of another column may hold any text. If it starts
with a quote, it must end with one and contain no comma. Both programs read files
by these rules.

A logger that writes a huge number for "no value" passes this check, up to the
largest double precision number near 1.797e308. The unit is then judged like any other. If
its RMSE is too large for double precision, the comparison with the last value
leaves the unit out and says so.

### If a file is damaged

The runner writes the equation, the band, the markers and the summary under
another name and renames them, so a stop of the program leaves a complete file or
none. It writes the tables again when it finishes. A power cut can still leave a
file empty or full of zeros, because Julia's standard library has no function that
forces a file onto the disk. The runner then names the file. This was tested by
emptying the files and filling them with zeros, not with a real power cut.

- If the damaged file is in the results folder or is a marker of this plan, copy
  that folder and the markers of this plan to another place. Then delete the
  originals and use `run` again. If every recording existed at the lock and is
  unchanged, this can only give the same result. An assessment file emptied in the meantime
  changes it, and the second program counts such files. If some were made after
  the lock, only the marker recorded their content, so compare them with the
  acquisition log. Say in the report that you did this.
- If it is the marker of another study, restore it from a copy. Without it the
  runner cannot tell which recordings that study has spent.
- If it is `plan.lock.toml`, restore it from the commit.

### When do two numbers agree?

Evidence: **synthetic evidence**. Simulated studies, most of them with coarse sensors, by the tests and by a separate check.

The two programs round differently. The second one computes, for each forecast,
the largest rounding error that a correct program can make with that equation and
those recordings, and carries it through to the scores, the band and the counts. A number
that lies outside its range is reported. An extreme reading in one file does not
loosen the check of another, except that a development file enters the scaling of the equation
and the margin below. There are two fixed tolerances. The intervals of the coverage may
differ by 1e-8, because each program finds them by its own search. The mean
in the scaling may differ by 1e-12 of the largest reading, and the spread by that and 1e-9 of itself. For a small signal on a
large offset, 1 mm at 1.7 million km for example, this check says little. In the example above a
forecast can typically differ by about 1e-14 of the half width before the program
says so.

With a coarse sensor or few input settings several units often have exactly the
error that sets the band. Rounding alone would then decide which of them are covered. So
the runner adds a small margin to the half width of each output: a billionth of the half
width and 10⁻¹² of a large reading. That is the size that 99% of this output's
development readings do not exceed. For a position near 4,200,000 m it is 0.004 mm. The
margin can only raise the coverage. `frozen.toml` lists the calibration error and
the half widths with their margin, so the `score` of a covered unit can exceed
that error by the margin. In the same way a forecast fails only beyond `limit` by more
than a billionth, so a full tank may lie exactly at the limit.

A unit can still lie within rounding of that edge, for example if its readings are many
times larger than this large reading. The program then
prints the coverage with such units counted either way, says that they could not be
checked and ends with exit code 2 instead of 0. It does the same if rounding decides
whether a calibration forecast failed, because two bands are possible then. Report
this with the result.

The program may also say that in some forecasts rounding could hide a change of
more than 1% of the half width. One overload reading, for example 9.9e37, is enough
for that, because it makes the terms of its forecasts huge. The message does not change
the coverage: units whose coverage rounding decides are counted on their own line.

## What the lock does not protect

- Recordings made after the lock. Their SHA-256 values appear in `visits.csv`,
  but nothing shows that they are the first ones made. Someone could run the
  study, delete the marker, replace the units that missed and run again. Both
  programs would accept it. If you can, make all recordings before `lock`, since
  `check` shows no value from them. Otherwise keep the acquisition log.
- A recording that is saved again in another format. The runner knows copies by
  their content.
- Files edited by hand, such as the `.opened` marker. It lists each recording by
  name with its SHA-256 value, so two files that trade places are noticed as long as
  the marker is left alone. The lock value sent to a second person protects the
  plan and the files that the lock lists, but not recordings made after the lock.
- A study copied to another folder. The markers stay in the first one, so the copy
  runs again.

An opened assessment is spent, and so are the units that fitted or calibrated the
band. If the markers are in place, the runner refuses a new plan that lists one of
those files for assessment. It knows files, not units: new recordings of an old
unit are your responsibility. A second study needs new units.

## The plan file

| Field | Meaning |
|---|---|
| `name` | Title of the study, repeated in the summary |
| `clock` | How the time column was made, for example "controller tick" or "logger arrival time" |
| `period_s`, `time_tolerance_s` | Sample period and the largest accepted timing error, in seconds |
| `samples`, `visits` | Samples per visit, visits per calibration and assessment unit |
| `horizon` | Samples between the forecast origin and the target |
| `level` | Wanted share of covered units, as a fraction such as `9/10` |
| `limit` | A forecast beyond this absolute value, by more than a billionth of it, counts as failed |
| `time`, `outputs`, `inputs` | Column names, with one entry in `output_units`, `input_units` and `scales` each |
| `output_positive`, `input_positive` | What a positive value means, for example "shaft turns forward" |
| `output_delay`, `input_delay` | Samples that pass before a value is available to the forecaster. A candidate that uses a newer one is refused, and the last value is the last one that has arrived. |
| `candidates` | `outputs_back` and `inputs_back` count samples before the origin, 0 is the newest. `degree` is the polynomial degree. |
| `records` | One entry per file with `unit`, `visit`, `role` and `condition`, the operating condition in words |

Paths in `records` are relative to the plan.

## What the result means

A unit is covered if **every** forecast in all its visits lies within the band.
If calibration and assessment units come from the same population and are treated
alike, the expected share of covered units is at least the level. This is an
average over calibration sets and units. It does not hold for one operating
condition or after the units change.

Unusable recordings follow the same rule in both roles. Before the lock you can
repair the file or replace it by an empty one. After it, that holds only for files
that were still missing at the lock, and an assessment file may still be emptied.
A calibration unit with an empty
file counts as an infinite error, which widens the band. An assessment unit with
an empty file counts as not covered. The first figure is about all planned units.
If some were unusable, the share among the usable ones follows.

| File | Content |
|---|---|
| `summary.toml` | Counts, intervals, the expected range, visits per condition, RMSE differences with their interval |
| `units.csv` | One row per unit and output with its status and errors |
| `visits.csv` | One row per visit, output and offset, with the SHA-256 value of the file |
| `forecasts.csv` | Every forecast with the measured and the last value |
| `frozen.toml`, `model.toml` | The band and the equation, stored before the assessment was opened |

An *offset* is the position of the origin within one horizon, `origin % horizon` with samples counted
from 1. [`cadence_report`](src/grouped.md) numbers them `mod(origin - 1, stride)`: with a horizon of 4, its
offset 3 is offset 0 here. If you repeat a
forecast only every `horizon` samples, your error is the one of a single offset.

The comparison with the last value uses one RMSE per unit and a
[paired interval](src/validation.md). It leaves out units without a complete
forecast and units with an RMSE too large for double precision, and says how many
of each. These units still count for the coverage. The interval of the difference and the one of the
coverage answer different questions, so report both.

The [tests](../test/physical_study.jl) compare the runner with calls made by hand
and with a regression written without the package. They also try to break it with
empty and damaged files, copies, late changes, exchanged files, stops at several
points, damaged files, folders without write access and a second plan. For the second
program they change, remove or add one entry at a time in every results file: counts,
intervals, scores, forecasts, names and status, in one row of each status. In
these tests it misses only what its last line names.
