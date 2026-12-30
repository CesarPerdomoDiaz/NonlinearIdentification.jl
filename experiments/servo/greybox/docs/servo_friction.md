# Learn a friction curve from a position-controlled stage

**Working question.** A drive engineer knows the mass, spring, clock and controller. The encoder records position. The force transducer records what the actuator actually delivered. Can a fitted low-speed friction term recover a meaningful force curve and help predict the response to a reference under different feedback?

This is a training-only comparison. The [registered protocol](servo_friction_protocol.md) specifies the test of that question, and the [verifier contract](servo_verifier.md) what the second program may know. Keep the candidate opt-in. No dependency, solver default, neural correction or production controller changes.

Evidence: **synthetic evidence**. Four simulated training records, scored on the same records. The later test on 16 simulated devices, three of them failures, is in the [results](../../results.md).

## Start with the information available at deployment

| Stage | Available | Withheld |
|---|---|---|
| Calibration | Four complete measured position and applied-force records, known mechanics and clock | Velocity, true friction and noise, future trials |
| Closed-loop issuance | Seven encoder readings and seven measured forces through the origin, known gains, saturation and a scheduled reference after the origin | Every subsequent applied force, sensor measurement and latent state |
| Offline diagnostic | Identical initial history plus all recorded forces | Later observed positions during propagation |
| Scoring | Immutable forecasts and separately released targets | Any further fitting or choice of model |

Actual force and controller request have different roles. Force after saturation drives the fitted plant. At issuance the last measured force is already available. Every later command is recomputed from **model-generated** positions and the reference. If that future reference is also unknown, this is a scenario simulation. Feeding actual future commands into a closed-loop forecast would leak future output information through the controller.

A conventional static-law comparator includes viscous, smooth Coulomb **and quadratic drag** terms. The compact grey box extends exactly that model with a positive decaying shoulder. The two tabulated comparators fit the whole odd force law at eight speed supports, one constrained to dissipate energy and one allowed to inject it. They share the mechanical balance, measurements, initial state estimator, objective and starts for the common parameterization. This comparison tests representation of a constitutive function. It gives no ranking against a completely unstructured model or a neural method.

## Using the workflow on a compatible rig

1. **Check the channels and clock.** The position at k is read before uₖ is applied. The force sample is the force during the following 20 ms, after limiting. The controller assumes an ideal, calibrated force actuator and no extra delay. An unknown gain, filter or lag can be mistaken for part of D. If only a request is logged, revisit the actuator model before interpreting a force curve.
2. **Inspect excitation by speed and direction.** Include reversals and sustained motion at multiple speeds on both sides of zero. Compare visits to the same speed during acceleration and deceleration. Systematic discrepancies can indicate memory, asymmetry or timing error. Counts of noisy differences are coverage diagnostics. Never use them as true velocities in the fit.
3. **Fit once per device.** For this clock, mass and spring, load `examples/servo_friction.jl` and pass `ServoFriction.train(records)` a vector of named tuples `(id, y, u)` with N positions and N−1 applied forces per run. Inspect `status`, the separate optimizer `runs`, singular values and bound flags before using any `law`. The strict comparison wrapper also enforces four particular calibration lengths. The general plant module accepts unequal run lengths above seven samples.
4. **Separate deployment from diagnosis.** Decide which runs will be held out before fitting. Freeze the models before opening a held run. Call `ServoFriction.forecast(law, origin, controller, planned)` with `Origin(y[1:7], u[1:7])` and `Controller(kp, kd)` from the same module. For H targets starting at sample 8, `planned` contains H−1 references starting at 8. Afterward compare with `ServoFriction.replay(law, origin, u[8:end])` and report divergent runs. A large gap calls for checking feedback timing, gain, disturbances and saturation as well as the plant.

## What is actually learned

Evidence: **implemented**. The code generates and fits the simulated records as described. Real friction can behave differently.

The training generator integrates a continuous, saturated servo from four distinct unknown starting states. Its mechanical equations are q′ = v and m v′ = u − Kq − D(v), with m = 1 kg, K = 8 N/m. Sampling is every 20 ms. The development force is

```text
D(v) = .28v + .08|v|v + (.25 + .55 / (1 + (v/.20)²)) v / hypot(v,.040).
```

The controller uses noisy measured positions and a backward difference. Each measured force is held for one interval. In calibration the reference and the encoder ripple share a phase parameter. The reference is planned, but the phase design supplies no independence guarantee for instrumental variables. This exercise estimates a simulation model using the measured forces. The four deterministic waveforms, noise, initial conditions and classical RK4 integrator live in [servo_training.jl](../examples/servo_training.jl). The estimator sees only position and applied force. The fitted force has a different formula and a different time discretization from the generator. Real friction can also have internal state and hysteresis. This is deliberately a kinetic approximation with D(0)=0.

The [identification module](../examples/servo_friction.jl) places each law in the same centered momentum balance. Let h be the period, v₋=(qₖ−qₖ₋₁)/h, v₊=(qₖ₊₁−qₖ)/h, v̄=(v₊+v₋)/2 and ū=(uₖ₋₁+uₖ)/2. Solve

```text
m (v₊ − v₋)/h + K qₖ + D(v̄) = ū .
```

Averaging the two adjacent held forces accounts for the two intervals in the position second difference. This is exact for a free mass under piecewise constant force. Spring and nonlinear friction introduce approximation error. A bracketed scalar solve gives qₖ₊₁. The package can therefore use a scalar `ParametricMap` with regressors `Y(1), Y(2), U(1), U(2)` and seven samples of warm-up. No continuously reset velocity estimate or numerical acceleration target is used.

Fit by free simulation with recorded forces, averaging the four per-record MSEs. At each record set q̂₆ = y₆ and q̂₇ = y₇. This pair fixes the discrete plant state. The inferred interval velocity is (y₇−y₆)/h. Use y₇ for controller memory. Retain the full seven measurements for a common cutoff and audits. Jointly estimating hidden states or unknown gains would change the problem. Position noise also enters the actuator through feedback. A low simulation loss is no consistency proof for the force law.

## Initial velocity can change the conclusion

Evidence: **synthetic evidence**. Four simulated development prefixes.

The [prefix check](../test/servo_prefix.py) compares the last two readings with a quadratic least-squares fit to all seven. A third option first subtracts the double sum of the known acceleration (average applied force minus measured spring force, divided by mass), fits a quadratic and adds the known displacement back. Its approximation is constant friction over the prefix. Each initializer uses only the measured prefix. Known latent states are used for diagnostics after initialization.

| Initializer | Origin RMS (mm) | Interval speed RMS (mm/s) | Speed RMS with ripple removed (mm/s) | Conditional speed ripple bound (mm/s) |
|---|---:|---:|---:|---:|
| Last pair | .145 | 1.366 | 0 | 11.337 |
| Quadratic | .266 | 15.201 | 9.505 | 8.564 |
| Force-corrected quadratic | .182 | 7.237 | 2.365 | 8.547 |

These are four development prefixes. The speed target is the **mean** over the last interval. For each linear estimator with speed weights cᵢ the conditional bound is .00016 times the sum of the magnitudes of its responses at 41 and 83 rad/s, weighting the second response by .42. The measured forces stay fixed. Removing measurement ripple here leaves any changes it caused in the actual motion intact. The bound covers arbitrary phases of observation ripple at those frequencies. It is not a bound for an altered feedback loop or other noise spectrum.

The raw pair introduces no noiseless bias in the discrete state. Its ripple bound is larger. The comparison uses that pair throughout because rapidly changing acceleration distorted the polynomial estimates and the raw pair needs no local friction approximation. The four phases happen to give small errors for the raw pair. Under different noise or a shorter sample period, check a state observer on calibration runs before deciding how to initialize.

## What passivity buys

Evidence: **numerically verified**. An algebraic identity. The test compares stored energy with work to 2e-13.

For E(a,b)=m((b−a)/h)²/2 + Kab/2, multiplying the discrete balance by h v̄ yields

```text
E(qₖ,qₖ₊₁) − E(qₖ₋₁,qₖ) = h v̄ ū − h v̄ D(v̄).
```

Writing a and b in terms of their mean and difference shows this storage is positive definite for K>0 and Kh²<4m. Here Kh²=.0032 and 4m=4. With vD(v)≥0 and both adjacent forces zero the stored energy cannot grow in exact arithmetic. Negative differential friction is compatible with this property. The signed table can violate it, as the adverse test demonstrates. This identity concerns averaged force and centered speed. It certifies neither exact continuous-time work, closed-loop stability for arbitrary controllers, nor reliable extrapolation. Saturation, the 1.5 m divergence guard and energy balance serve different purposes.

## Development evidence only

Evidence: **synthetic evidence**. In-sample errors on four simulated training records. The ranking is fragile.

Four training records have lengths 211, 253, 237 and 281, giving 954 scored positions and 978 applied forces. There were 68 saturated force samples. The table reuses the fitted records for **both** simulations. Position RMSE is the square root of the average of four run MSEs. The force columns compare analytic curves at the indicated fixed positive speeds. These errors are accessible only because this fixture has known truth.

| Method | Parameters | Logged-force RMSE (mm) | Recomputed-loop RMSE (mm) | Force RMSE, .04:.04:1.20 (N) | Force RMSE, 1.4:.1:2.4 (N) | Sensitivity min/max |
|---|---:|---:|---:|---:|---:|---:|
| Viscous | 1 | 43.279 | 19.815 | .26534 | .46639 | 1 |
| Dry plus drag | 3 | 6.698 | 3.130 | .08749 | .02066 | .04443 |
| Weakening | 5 | 0.970 | 0.788 | .01344 | .00423 | .02005 |
| Passive table | 8 | 1.029 | 0.876 | .01343 | .03851 | .08440 |
| Signed table | 8 | 1.029 | 0.876 | .01343 | .03851 | .08440 |

**Engineering interpretation.** The compact and tabulated laws recovered the main-grid force almost equally well. The compact law was closer on the upper grid. With the raw origin it also had slightly smaller in-training trajectory errors. With the original seven-point quadratic initialization, the table had a small advantage in recomputed-loop RMSE (1.051 versus 1.069 mm). This reversal makes a ranking from these four runs fragile. A feedback controller can mask plant error. For example, recomputing the controller reduced the viscous model’s position error from 43.279 to 19.815 mm while leaving its force law unchanged. Both table fits selected the same positive heights. These records establish no benefit of enforcing positivity in the optimizer. The dry fit put its linear viscous coefficient at zero. An active constraint and correlated force terms warrant caution even when local numerical rank is full.

The fitted compact parameters (b,c,d,s,w) were (.21350,.33109,.09505,.40904,.24398). They are effective coefficients. The true shape is outside this family. The tests separately recover an exactly representable five-parameter law from deterministic forces using independent bisection. The zero-shoulder case makes w disappear, the idle record is uninformative, and constant slip cannot establish a full speed-dependent curve. An SVD of the box-scaled response Jacobian flags local ambiguity. It cannot certify global or physical recovery.

Centered measured speeds span about −2.639 to +2.444 m/s. Absolute-speed bin counts, cut at the eight support points, were 76, 95, 93, 134, 122, 145, 135, 145 and 9. The upper force grid is sparsely supported at its top. Only nine estimates reached 2.35 m/s. At 3 m/s the compact law gives 1.827 N while the table remains at 1.425 N. These are different extrapolations without any new speed trial. Do not equate reference amplitude, actuator clipping and coverage of the requested speed range.

**Development change before locking.** The first sharp linear tables with seven points ending at 1.35 m/s stalled at both starts. Their support was also too narrow. The retained design extends to 2.35, widens the force box and averages the linear interpolant over ±.020 m/s. This gives continuously differentiable joins. All nine fixed starts then converged without changing solver tolerances. More than one design choice changed, so the improvement cannot be attributed solely to smoothing. The sharp and rounded results and the earlier polynomial initialization outputs are retained in the scratch logs outside this repository. No assessment data informed this development.

## Prior work and scope

The local `comparisons/physical_map` illustrates solver interoperability with a known held-input thermal recurrence. This comparison adds a partially observed mechanical state, different candidate functions, nonzero measurement errors, active feedback and separate identification and deployment information sets.

- [Noël, Schoukens and Kerschen, 2015](https://doi.org/10.1016/j.ifacol.2015.12.230) motivate representing mechanical nonlinearities with a limited set of output measurements. The estimator here uses a scalar implicit recurrence and time-domain simulation loss.
- [Waiboer and collaborators](https://research.utwente.nl/en/publications/velocity-dependence-of-joint-friction-in-robotic-manipulators-wit/) studied friction across a broad velocity range. [Canudas de Wit et al., 1995](https://doi.org/10.1109/9.376053) address dynamic effects including hysteresis and stiction, which this static comparison omits.
- [Forssell and Ljung, 1999](https://doi.org/10.1016/S0005-1098(99)00022-9) explain the role of dynamics, controller and error assumptions in closed-loop identification. Here feedback-driven training commands are measured and future actions are regenerated.
- [Celledoni and Høiseth](https://arxiv.org/abs/1706.08621) provide background on preserving a discrete passivity relation. The specific two-position energy identity above follows directly from this example's balance.

These papers motivate the design. The numerical results, synthetic distributions and proposed engineering thresholds belong to this example.
