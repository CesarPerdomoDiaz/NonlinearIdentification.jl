# Contributing

Everyone is welcome to use this package, to change it and to test it. We have not validated every model yet. We are bringing the package into
our own research and will validate it little by little. What it needs most is people who do the same with their own systems.

Evidence: **implemented**. CI or a contributor runs these commands. Sections with results give their own level.

**Validate a model on your own hardware.** This helps most. Record a motor, a pump, a battery, a heater or whatever you work with, or take public
recordings with clear terms of use. Decide before you look which runs are held back, what you compare with and what counts as a success. Then
[open a validation report](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/issues/new?template=validation.md), also if the model lost.
[Test a forecast on physical units](docs/physical_study.md) has a plan that you can follow, [other tests](docs/RESULTS.md) shows what was tried so far, and
[the inventory](docs/assessment_inventory.md) lists the recordings that are used up.

**Use it in your research or project.** Tell us where you got stuck, what was missing and what was wrong. A small example with made-up
data is enough for a [bug report](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/issues/new?template=numerical.md).

**Add or improve something.** A method, a test, an example or a clearer page. For a new method see [below](#adding-an-identification-method). For
larger changes open an issue first, so that nobody does the work twice.

**Check the mathematics.** No person outside the project has reviewed the derivations yet. [This table](#where-the-mathematics-is) says which pages and which
source files belong together.

By contributing you agree that your work is published under the [MIT license](LICENSE).

## Reproducing changes

Record Julia and BLAS versions, threads, data checksums, loss definitions, random seeds and trial IDs. Preserve a minimal failing example before correcting a numerical issue. Add a regression test that fails under the old behavior. Keep the network optional for all ordinary tests.

## Local checks

Evidence: **implemented**. Times from `perf/first_use.jl` on a Ryzen 5 5500 with Windows 11, Julia 1.10.14 and 1.13.5.

Run from the root, preferably in a fresh checkout. For each experiment choose a new output directory. Review large generated files separately.
Start a branch from `main`, in your own fork, and open the pull request against `main`. While you work, run the tests that your change
touches by name: `julia --project=. test/runtests.jl records prediction` runs `test/records.jl` and `test/prediction.jl` in a minute or two. For a small change these, `test/fresh.jl` and
`docs/check_claims.jl` are enough before the pull request. The complete suite, `test/runtests.jl` without names, takes about half an hour, and the hosted checks run it for you.

```sh
julia --project=. test/fresh.jl
julia --project=. test/runtests.jl
julia --project=. -e 'using Pkg; Pkg.test(coverage=true)'
julia --project=. docs/replay.jl
julia --startup-file=no docs/check_claims.jl
julia --project=. test/doc_snippets_test.jl
julia --project=. test/doc_snippets.jl --check
julia --project=. test/check_doc_links.jl
julia --project=. test/check_doc_links_test.jl
julia --project=. test/maturity_smoke.jl
julia --project=. examples/five_minutes.jl
julia --project=. examples/saturation.jl
julia --project=. examples/units.jl
julia --project=. test/trials.jl
julia --project=. examples/delay_study.jl
julia --project=. examples/residual_band.jl
julia --project=. examples/offset_table.jl --check
julia --project=. examples/forecast_information.jl
julia --project=. docs/figures.jl ../figures
julia --project=. examples/innovation_study.jl ../innovations
julia --project=. comparisons/run.jl ../local-comparison --offline
julia --project=. examples/kite/test.jl
julia --project=. benchmarks/runtests.jl
julia --project=. benchmarks/refit_allowance.jl
julia --threads=1 --project=. perf/run.jl ../performance
```

The smoke test also works against a fresh empty depot. On Linux or macOS run `JULIA_DEPOT_PATH="$(mktemp -d)" JULIA_PKG_OFFLINE=true julia --startup-file=no --project=. test/fresh.jl`. In PowerShell, set `$env:JULIA_DEPOT_PATH` to an unused directory for that session and `$env:JULIA_PKG_OFFLINE="true"` before the command. Do not copy a manifest from an incompatible Julia minor version. On hosts that disallow precompilation subprocesses, use `--compiled-modules=no`.

Every change of a source file repeats the precompilation of `src/precompile.jl`, one to two minutes. In later sessions loading takes about a second, and the first fit, prediction and scores less than another. With `--compiled-modules=no` loading takes 5 to 7 s and the first fit 32 to 39 s. `perf/first_use.jl` measured this on a Ryzen 5 5500 while other programs ran, so an idle computer is faster.

## Pinned installation

Check that the package installs from Git at an exact commit. Run this from a
full clone and choose a new analysis directory. The command installs the
commit at the tip of `main` on GitHub and then runs the actuator tutorial
against the installed copy.

```sh
git fetch origin main
julia --startup-file=no test/install.jl https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl.git "$(git rev-parse origin/main)" ../trial-analysis
```

To test local commits before pushing, replace the URL with the absolute file
URL of your clone and use `git rev-parse HEAD`. Set `JULIA_DEPOT_PATH` to an
unused directory for an independent install. On Julia 1.13 you can also set
`JULIA_PKG_OFFLINE=true` with a file URL.

A second install from the same clone can stop with `object is not a committish`. Then another program keeps
a ref to a file tree in the clone, and libgit2 cannot update it. Use an unused depot
or the GitHub URL, which has no such ref.

The [tutorial](docs/src/trials.md) describes the forecast inputs and explains
which project files to preserve.

## Documentation and optional dependencies

The following isolated projects require cached dependencies or a working registry.

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
julia --project=test/quality -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=test/quality test/quality.jl
julia --project=test/quality test/plots.jl
julia --project=test/quality test/tables.jl tables-first
julia --project=test/quality test/tables.jl package-first
julia --project=comparisons/control -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=comparisons/control comparisons/control/roundtrip.jl
julia --project=comparisons/control -e 'import ControlSystemIdentification; include("comparisons/control/roundtrip.jl")'
```

The HTML build has no deployment step. Open `docs/build/index.html` to read it. Source links need a Git checkout. `docs/make.jl --html-only` skips native doctests for restricted hosts. `docs/replay.jl` independently executes the trusted local REPL examples and checks their displayed values. Review changes to examples before running them.

`test/doc_snippets.jl --check` executes the reviewed Julia code blocks in
the README and manual. Run `--index` to inspect changed blocks and supporting
scripts. Review the code, its setup and its expected result before updating
`test/doc_sessions.jl`. Installation examples run separately against Git.
To test table imports and render the plot, create a separate environment
from the repository root. Set `GKSwstype=100` for headless GR rendering.

```sh
julia --project=../manual-optional -e 'using Pkg; Pkg.develop(path="."); Pkg.add(["Tables","Plots"])'
julia --project=../manual-optional test/doc_snippets.jl --optional
```

The [comparator guide](comparisons/README.md) explains separate JuliaControl, SciML and CompressedSensing environments. The [benchmark guide](benchmarks/README.md) covers the experimental suite, offline cache, checksums and Python interoperability. Use the independent scoring script on the actual stored predictions. A separate solver fit has different numerical tolerances. The reserved flight segment has been used. Keep future tuning separate from the archived result.

## Independent development replay

Use Python 3.13 in a separate environment. Only dependency installation needs the network. The replay uses the checked-in development cycles. Run it in new output directories and retain any failed attempts.

```sh
python -m pip install -r benchmarks/requirements-verifier.txt
python -B benchmarks/test_verify.py
python -B benchmarks/test_compare_linux.py
julia --project=. examples/kite/first_fit.jl
julia --project=. examples/kite/run.jl pilot outputs/pilot
python -B examples/kite/verify.py outputs/replay --julia outputs/pilot
python -B examples/kite/check_sensitivity.py outputs/replay/sensitivity.csv
```

Leave out `examples/kite/explore.py` and `test_explorer.js`. They also show the stored scores of the cycles that are
closed. Those may be cited, and never used to choose or change a method, see the [inventory](docs/assessment_inventory.md).

## Adding an identification method

Evidence: **numerically verified**. The pass rates in step 6 are exact binomial sums, computed twice.

1. Write down the equation, the estimand and the signals available at
   each origin. State the reset, missing-data and failure rules. Explain
   which use case is unsupported by the existing estimators.
2. Implement the smallest complete example. A specialised solver can
   live in a comparison environment. Use an extension for a stable
   optional interface. Keep the core usable with standard libraries.
3. Build a deterministic recovery test and a negative control. Check a
   hand-derived or independently computed design, perturb future inputs
   and test held-out groups. Include small, ill-conditioned and large
   cases. Justify tolerances in the units of the prediction or parameter.
4. Preserve identifiers, units, timing evidence and error status through
   selection, prediction, simulation and storage where supported. Test
   method ambiguities, loading order and a fresh process. Add a worked
   example, an API entry and a limitations paragraph.
5. For a new empirical claim, record the design before collecting results.
   Check the [assessment inventory](docs/assessment_inventory.md) first. For
   recordings of real units use the [physical study runner](docs/physical_study.md).
   Record the exact revision, rights, checksums, splits, seed, baselines,
   failed trials and independent replay on a page of the study, and add a row to the [other tests](docs/RESULTS.md).
   A changed method needs fresh evidence for a new claim.
6. Judge a rate by its confidence limits, not by the observed fraction. Fix the
   number of repetitions from a power calculation and state the gate with a 95%
   Wilson interval. For a nominal 5% test, require both limits between 2% and 8%.
   With 1,024 null panels that means 30 to 64 rejections, which a test of true
   size 5% passes 96.8% of the time and one of true size 8% passes 2.0% of the time.
   For power, require a lower limit above the target. Earlier studies that gated
   on the observed fraction keep their published grades.
7. State the conditions of a study on its page in one table, before the run, and decide by this table alone. A share needs a two-sided
   Wilson or Clopper-Pearson interval of 95 % or more. Give each percentage with its count and interval, as in
   `23 of 4,703, 0.49 % (0.33 to 0.73 %)`. Date a later note.

   | Condition | Measure | Limit |
   |---|---|---|
   | Bad fits with the warning | lower end, 95 % Wilson interval | above 95 % |
   | Wrong gains without a warning | count in 60,000 cases | 0, upper end below 0.01 % |
   | Time for 10,000 rows | value | at most 2 s |

## Review standards

Preserve sample masks and input availability across comparisons. Reject silent resampling, information leakage across trials, fitted transforms using test labels, and silent removal of unstable trajectories. A new basis needs a trusted function key and a round-trip test. Report rights and attribution with each external dataset.

## Where the mathematics is

A person with a background in identification or numerical analysis can check one row in a few hours. Please give the commit, the parts that you read, and each
finding with its place. Tell us also which statement you tried hardest to refute.

| Part | Pages | Code |
|---|---|---|
| Least squares, rank, ridge, forward selection | [Equations](docs/src/equations.md), [basics](docs/src/introduction.md) | `terms.jl`, `fitting.jl`, `wide_blocks.jl`, `rank_refinement.jl`, `record_precision.jl`, `record_weights.jl`, `blocked_refinement.jl`, `scaling.jl`, `design_report.jl` |
| Extended least squares, nonlinear parameters, instruments | [Innovations](docs/src/innovations.md), [physical equations](docs/src/optimization.md), [instruments](docs/src/instrument_diagnostics.md) | `innovations.jl`, `optimization.jl`, `instruments.jl` |
| Standard errors, scores, choice of a model, paired intervals, forecast bands | [Inference](docs/src/linear_inference.md), [validation](docs/src/validation.md), [incomplete visits](docs/src/calibration_safety.md) | `linear_inference.jl`, `validation.jl`, `scorecard.jl`, `cadence.jl`, `uncertainty.jl`, `run_calibration.jl` |
| Records, clocks, online fits, prediction, direct forecasts | [Records](docs/src/records.md), [streaming](docs/src/streaming.md), [prediction](docs/src/prediction.md), [direct forecasts](docs/src/direct.md) | `records.jl`, `online.jl`, `prediction.jl`, `forecasting.jl`, `direct.jl`, `direct_workflow.jl` |

All files are in `src`. The others there hold no numerical method.
