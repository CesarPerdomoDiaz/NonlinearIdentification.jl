# Two-visit calibration under clustered forecast failures

Evidence: **synthetic evidence**. 1,024 simulated panels. No coverage evidence for physical equipment.

## Protocol fixed before scoring

Use 1,024 synthetic panels, xorshift32 seed 418122. For each panel draw six
development units, nineteen calibration units and one assessment unit.
Each unit has two visits sharing one gain. Follow the generator and
candidate order in [the earlier single-run protocol](run_calibration_check.md).
Draw one gain, then two successive independent noise and input paths with
that gain. Keep the two-sample alignment and margin 0.001. After generating
all records draw twenty independent uniforms in calibration then assessment
order. Reuse those uniforms only to flag a unit-wide acquisition fault.

Select by leaving out one entire development unit, averaging the two
visit RMSEs, then refit. Use a fixed forecast limit of 3 in every arm.
Score three 90% procedures with identical development data.

1. Clean clustered. Rank the nineteen maxima over two visits and every
   target at index 18. Require marginal two-visit coverage within
   four null standard errors of 0.9.
2. Clean visit-level negative control. Use index 36 of the 38 visit
   maxima with the same fit. Evaluate both visits together. This arm
   has no nominal two-visit guarantee.
3. Clustered failures. When the uniform is below 0.05, replace the
   last eligible input of each of the two visits with 1000, leaving the
   stored response unchanged. That models a corrupt reading, not a change
   to plant dynamics. Require forecast failure on the corrupted origin and
   score the entire unit at infinity. Rank as in arm 1, withhold when the
   rank is infinite, and retain every such panel in the denominator.
   Report issuance, hits per panel and among issued, failed fresh paths
   and mean finite half-width. No conditional coverage threshold.

Use separate closed-form cell means and Julia package fits. Require
agreement of all selection counts, hits, issuance and failure totals and
mean finite half-widths within 1e-10. Report Monte Carlo standard errors.
No tuning, replacement of failed units or physical coverage claims.

## Results

Evidence: **synthetic evidence**. 1,024 simulated panels. Julia and an independent cell-mean calculation agreed on every count.

Protocol commit `7ec7f25fc224633dac469d005709d64b16f4f4a8`. Run from the package root.

```sh
node examples/cluster_reference.js
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no examples/cluster_check.jl
```

The independent cell-mean calculation and Julia agreed on all counts
and mean half-widths to within 5e-16. The affine law was selected in
213 panels and the quadratic in 811. Every procedure used the same
training units. The table gives Monte Carlo standard errors in parentheses.
Coverage is the joint hit fraction across all 1,024 assessment units.
Widths are averaged over finite bands.

| Procedure | Issued | Hits | Coverage | Half-width |
|---|---:|---:|---:|---:|
| Clean, one score per unit | 1,024 | 912 | 0.89063 (0.00976) | 0.32640 (0.00103) |
| Clean, one score per visit | 1,024 | 896 | 0.87500 (0.01034) | 0.31756 (0.00097) |
| Unit-wide reading faults | 754 | 657 | 0.64160 (0.01499) | 0.33713 (0.00127) |

The clean clustered arm passed the prespecified marginal check. The
visit-level procedure targets a different event, so the smaller joint
fraction cannot diagnose its single-visit calibration. In the fault arm,
two or more failed calibration units made rank 18 infinite in 270 panels.
Issuance was 0.73633 (0.01378). Of 59 failed fresh units, 40 occurred
with a finite band. Both visits failed in each affected unit, giving
118 failed fresh paths overall and 80 among issued bands. The hit fraction
among issued bands was 657/754 or 0.87135 (0.01220). This is a descriptive
conditional result. Removing withheld panels would conceal the operational
cost of the failures.

This simulation holds the number of visits fixed. It assumes independent
units and reproduces the same fault mechanism in calibration and deployment.
It supplies no coverage evidence for physical equipment, missing visits,
common outages across units or changes in acquisition policy.
