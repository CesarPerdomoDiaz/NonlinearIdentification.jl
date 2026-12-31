# Contributing

Everyone is welcome to use this package, to change it and to test it. We have not validated every model yet, and we are bringing the package into our own research to
validate it little by little. What it needs most is people who do the same with their own systems.

**Try it on your own hardware.** This helps most. Record a motor, a pump, a battery, a heater or whatever you work with. Decide before you look at the results which runs are held
back, which simple forecast you compare with, and what counts as a success. Then
[tell us how it went](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/issues/new?template=validation.md), also if the model lost.
[Other tests](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/results/) shows what was tried so far.

**Tell us where you got stuck.** A small example with made-up data is enough for a
[bug report](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/issues/new?template=bug.md). An unclear page or error message is a bug too.

**Add or improve something:** a method, a test, an example, a clearer page. For larger changes open an issue first, so that nobody does the work twice.

**Check the mathematics.** Nobody outside the project has reviewed the derivations yet. The files in `src` are named after their subject, and
[Numerical notes](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/background/numerics/) links to the derivations.

By contributing you agree that your work is published under the [MIT license](LICENSE).

## Work on the code

```sh
git clone https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl
cd NonlinearIdentification.jl
julia --project -e 'using Pkg; Pkg.test(test_args=["records", "prediction"])'   # the named files in `test`
julia --project -e 'using Pkg; Pkg.test()'                                      # the group `core`, about ten minutes
```

Two more groups check the iterative fits and results at the limits of the number types, see `test/runtests.jl`. GitHub runs all of them on Linux, Windows and macOS, so for a small change the files that you
touched are enough.

Build the manual with

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

and open `docs/build/index.html`. The build runs every example, so an outdated page cannot hide.

[Runic](https://github.com/fredrikekre/Runic.jl) formats the code. Install it once in an environment of its own, then run it before a commit:

```sh
julia --project=@runic -e 'using Pkg; Pkg.add("Runic")'
julia --project=@runic -e 'using Runic; exit(Runic.main(ARGS))' -- --inplace src ext test docs/make.jl examples
```

### Where things are

| Files in `src` | What they do |
|:--|:--|
| `records`, `terms` | A recording (`Experiment`), the import with gaps, and the terms of an equation |
| `fitting` | Least squares and the selection `FROLS`. A fit goes through `fit`, `_fit`, `_matrix`, `_estimate` and `_solve`. |
| `record_precision`, `rank_refinement`, `blocked_refinement`, `wide_blocks`, `record_weights` | Decide which terms the data can separate, in spite of rounding |
| `innovations` | Noise terms and `ELS`. It fits by least squares first, then with Newton steps, then by likelihood. |
| `volterra`, `smooth_kernels` | Volterra series: what the user calls, and the numbers behind it |
| `blocks`, `curve_memory` | A curve and a memory: what the user calls, and the numbers behind it |
| `input_models`, `input_model_output` | What the models share that read only the inputs: predictions, printing and files |
| `optimization`, `instruments`, `online` | `fitmap` and `refine`, `fitiv`, and the live fit |
| `prediction`, `forecasting`, `direct` | One step ahead, free run, input plans, and direct forecasts |
| `validation`, `scorecard`, `cadence`, `direct_workflow`, `uncertainty` | Scores, `tune` and tests on held-out runs |
| `linear_inference`, `run_calibration`, `design_report` | Standard errors, bands around forecasts, and what the data can tell |
| `scaling`, `persistence` | Standardized channels and saved models |
| `reports`, `summaries`, `display`, `hints` | What the console shows, and hints in error messages |

## What a change should bring

- A test that fails without it.
- For a new method: a case with a known answer, a case in which it must refuse or warn, and a page or paragraph that says when *not* to use it.
- For a claim about quality: how it was measured, and one of the five
  [levels of evidence](https://cesarperdomodiaz.github.io/NonlinearIdentification.jl/dev/results/#What-the-levels-mean).
- The core needs only the standard libraries, StatsAPI.jl and PrecompileTools.jl. Connections to other packages belong into `ext`.

Larger studies with data and protocols go to the branch [`research`](https://github.com/CesarPerdomoDiaz/NonlinearIdentification.jl/tree/research), so that the package stays small.
