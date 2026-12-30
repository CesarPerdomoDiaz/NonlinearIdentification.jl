# What happened on the reserved cycles

**The first frozen evaluation is complete.** The 22 adjacent cycles 66–87 come from one flight, with measured apparent speed and steering available throughout. The coefficients were fitted on 1–40 and retained for every family. The range 41–55 served as development data. Cycles 56–65 supplied a final forward validation check. Further redesign based on these results is exploratory.

![The speed-scaled finite impulse response and eight-term model by cycle](figures/final-cycles.svg)

## Mean cycle RMSE in rad/s

| Model | One step | 5 steps | 10 steps | 20 steps | Free simulation |
|---|---:|---:|---:|---:|---:|
| Persistence | 0.18194 | 0.28436 | 0.46717 | 0.75605 | 1.44913 |
| Steering | 0.20640 | 0.20628 | 0.20663 | 0.20731 | 0.20640 |
| Speed and delayed steering | 0.19719 | 0.19672 | 0.19682 | 0.19724 | 0.19719 |
| ARX | 0.15943 | 0.25222 | 0.34855 | 0.41731 | 0.42583 |
| Nonlinear ARX | 0.15918 | 0.25012 | 0.34071 | 0.39937 | 0.40378 |
| Linear FIR, ten lags | 0.18695 | 0.18675 | 0.18691 | 0.18664 | 0.18695 |
| Speed-scaled FIR, ten lags | 0.16784 | 0.16738 | 0.16753 | 0.16725 | 0.16784 |
| Eight-term bilinear | 0.16401 | 0.16350 | 0.16356 | 0.16333 | 0.16401 |
| Eight-term NFIR | 0.15841 | 0.15816 | 0.15832 | 0.15848 | 0.15841 |
| Simulation-refined nonlinear ARX | 0.37130 | 0.16714 | 0.20577 | 0.17788 | 0.17752 |
| Ten-term NFIR chosen in early blocks | 0.15766 | 0.15740 | 0.15758 | 0.15778 | 0.15766 |

The ten-term variant had the lowest average error. The prespecified eight-term model beat the speed-scaled FIR on 22 of 22 cycles, by an average of 0.00943 rad/s (5.62%). Against the equally sized bilinear model it won 20 of 22, by 0.00559 rad/s on average. For the speed-scaled comparison, the paired 95% moving-block interval for NFIR minus FIR was [−0.01236, −0.00720] at length three. The two- and five-cycle intervals were [−0.01223, −0.00739] and [−0.01201, −0.00695]. The 5,000 resamples use seed 39587. Intervals describe sensitivity to blocks of this particular sequence.

![Observed and simulated heading rate on cycle 66](figures/final-trace.svg)

None of the 1,210 model, cycle and horizon combinations diverged. The simulation-refined model reached the ten-iteration limit without convergence. Its result describes that iterate. Longer horizons lose additional initial rows for every competitor. The common free-run total was 17,538 samples after 220 initialization samples. An additional 9,901 source rows were outside traction.

For the eight-term model the mean cycle RMSE was 0.17649 rad/s in left turns, 0.17634 in right turns and 0.12668 along straight sections. The slow, middle and fast training-defined speed bins gave 0.16120, 0.15644 and 0.16339 rad/s. Mean lag-one residual correlation was 0.368 and mean cycle circular heading RMSE after integration was 0.626 rad. Useful rate reconstruction leaves substantial uncertainty in the accumulated heading.

The geometric sign check favored the recorded sign in every episode. Two discrepancies above 0.00001 rad occurred in cycles 83 and 86 (peak deviations +0.09320 and −0.10069 rad). No rows were removed in response. Steering is endogenous and the reference frame moves. Transfer, causation and safety have not been established.

## Integrity

- Source revision for this one evaluation was `a416af2ab615fe01fee6a3a5f1954b81db251524` with Julia 1.13.5. Later numerical fixes have separate tests. The evidence bundle preserves that source and the original measurements of error.
- Frozen manifest SHA-256 `c430405b1ceba6e536bbc5eea46b50e875274c990a0c2c8f366876d8c0512656`.
- Final manifest SHA-256 `2741221260fd2751d8a9a13e4970723ad24f82a654786fd1dd71d94def3566ea`.
- [Per-cycle scores including all failures](final-cycle-scores.csv). [Data attribution and usage](ATTRIBUTION.md) apply to this page, plots and scores. The source is the [8 October 2019 flight](https://doi.org/10.4121/19376174) of TU Delft and [Kitepower](https://thekitepower.com/) under CC BY 4.0. The calculations select traction, difference heading and replay estimated models.
