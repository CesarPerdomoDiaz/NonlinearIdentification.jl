# A hidden actuator under changed excitation

The [protocol](PROTOCOL.md) compares a linear lag model, a saturation-aware
NARX and a two-state JuliaControl prediction-error estimator. Only a
synthetic generator is used. Each method fits three scalars, with unequal
computation and noise assumptions. The two-state estimator receives the
correct process and observation covariances. Its nonlinear dynamics are
correct only in the saturation arm.

Evidence: **synthetic evidence**. 20 simulated devices with paired arms.

**Closed and spent.** [Results and a read-only summary](results.md) cover all 20 paired devices. Do not generate the registered panel again.

## Check the implementation without drawing study devices

Evidence: **numerically verified**. A separate Python program recomputes the 768 fixture outputs.

Use an isolated checkout of the recorded revision. The local
[project](Project.toml) and [resolved environment](control-lock.toml)
are for Julia 1.13.5. Copy the lock file to `Manifest.toml` in this
directory in the isolated checkout. The relative package path points
to the checkout root. Keep the main project first on the load path.
These shell commands assume one thread and an environment with NumPy.

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
julia --project=experiments/latent -e 'using Pkg; Pkg.instantiate()'
export JULIA_LOAD_PATH="@:$PWD/experiments/latent:@stdlib"
julia --project=. -O1 experiments/latent/checks.jl
python -B experiments/latent/test_verify.py
julia --project=. -O1 experiments/latent/panel.jl --fixture "$PWD/example-ledger"
python -B experiments/latent/check_fixture.py "$PWD/example-ledger"
```

On Windows use a semicolon between Julia load-path entries. The fixed
fixture contains 64 scored samples per path. Two fits use JuliaControl.
The Python check reconstructs the six routes and 768 output values.
The standard Julia checks can also run without the optional project.
The fitted saturation coefficient and measured state lags describe
prediction in sensor coordinates. Their individual values need not
recover mechanical parameters in the presence of sensor noise.

## Audit a registered result

The registered mode ran once on the frozen source. The coordinator that the protocol names is a [step inside this project](../../docs/EVIDENCE.md).
The generation command takes `--registered NEW_ABSOLUTE_DIRECTORY SEED`
in place of the fixture arguments. Preserve the attempt file, fit digest,
fit and score tables, trajectories and complete log. The following command documents the original full check with NumPy.
It requires the original trajectory ledger and reconstructs both records
in memory. The two retained tables in this repository support the
separate summary above. They cannot reproduce a trace-level comparison.

```sh
python -B experiments/latent/verify.py --seed "$SEED" --run "$RUN"
```

The verifier exits 0 on consistency, 1 on numerical or decision
disagreement and 2 on invalid evidence. A failed trajectory receives
infinite loss. A complete prefix never substitutes for the full horizon.
