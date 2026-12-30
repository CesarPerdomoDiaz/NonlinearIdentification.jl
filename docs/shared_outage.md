# A fixed visit roster under shared outages

Evidence: **synthetic evidence**. 1,024 simulated panels with visits removed independently of their values. No physical coverage claim.

## Protocol locked before scoring

Use 1,024 new synthetic panels, xorshift32 seed 418123. Follow
[the clustered protocol](cluster_check.md) at commit
`58f367b9625a9cfb79d4279fc73d866fef37c240` through generation of 26
two-visit units. Keep the six-unit grouped selection, refit, forecast limit
3 and rank 18 of 19. Replace the former fault flags with 20 uniforms per
panel after generation. Flag entries below 0.05. Reuse the same draws
and records across four paired arms. A flag removes the second visit.

| Arm | Calibration mask | Fresh mask |
| --- | --- | --- |
| Independent | Flags 1 through 19 | Flag 20 |
| Common | Flag 1 for all | Flag 1 |
| Separate batches | Flag 1 for all | Flag 20 |
| Deployment shift | No losses | Flag 20 |

The independent and common masks are exchangeable across all twenty
units. The separate batches share the same marginal loss rate but break
exchangeability. Deployment shift changes the loss rate. Draws are
independent of the plant. Keep the roster fixed before masking. Withhold
the band if any calibration visit is absent. If the second assessment
visit is missing, record an incomplete assessment even if no band was
issued. Count only complete issued joint hits in the operational numerator.
Never substitute a shorter path or drop an affected unit.

Report selection counts, incomplete assessment counts, issued counts,
joint hits per panel and among issued, and mean issued half-width.
Report Monte Carlo errors across panels. For q = 0.95 and continuous
clean scores, prespecified probabilities of issuance are q^19, q, q, 1
in table order. Joint hit probabilities per panel are respectively
0.9 q^20, 0.9 q, 0.9 q^2, 0.9 q. Compare each to within four binomial
standard errors of its prediction. Check selection and all counts
exactly and mean widths to 1e-10 against an independent cell-mean
implementation. These are simulation checks under independent masking
of clean scores, with no nominal claim conditional on issuance and no
physical coverage claim. Do not select an arm from these results.

## Results

Evidence: **synthetic evidence**. 1,024 simulated panels. Julia and the Node.js reference agreed on all counts.

Protocol commit `1a65bad10f1232df3b49ec575c3d776b8d4494ec`. Reproduce from
the package root with the following commands.

```sh
node examples/shared_outage_reference.js
OPENBLAS_NUM_THREADS=1 julia --project=. --startup-file=no examples/shared_outage.jl
```

Julia 1.10.14 and the Node.js reference selected 209 affine and 815
quadratic models. All counts agreed. The maximum absolute difference in
mean issued half-widths was below 7e-16. Issuance and hits per panel passed
all analytic checks, including deterministic issuance under deployment
shift. Parentheses give Monte Carlo standard errors. The rows use the
same underlying panels and should not be treated as independent samples.

| Arm | Issued | Incomplete fresh units (among issued) | Joint hits | Mean half-width |
| --- | ---: | ---: | ---: | ---: |
| Independent | 391 | 45 (12) | 345 | 0.32761 (0.00170) |
| Common | 974 | 50 (0) | 869 | 0.32628 (0.00109) |
| Separate batches | 974 | 45 (41) | 831 | 0.32628 (0.00109) |
| Deployment shift | 1,024 | 45 (45) | 873 | 0.32645 (0.00106) |

| Arm | Issued per panel | Hits per panel | Hits among issued |
| --- | ---: | ---: | ---: |
| Independent | 0.38184 (0.01519) | 0.33691 (0.01478) | 0.88235 (0.01631) |
| Common | 0.95117 (0.00674) | 0.84863 (0.01121) | 0.89220 (0.00994) |
| Separate batches | 0.95117 (0.00674) | 0.81152 (0.01223) | 0.85318 (0.01135) |
| Deployment shift | 1.00000 (0.00000) | 0.85254 (0.01109) | 0.85254 (0.01109) |

Common and separate outages led to exactly the same calibration sets and
widths. In the separate arm, 41 issued bands encountered a missing second
visit. Of these, 38 had covered both visits under the common mask, a
paired loss of 38/1,024 or 3.71 percentage points (SE 0.59 points).
Even independent losses of 5% per unit make a complete calibration
roster unlikely because all 19 units must survive. Counting only issued
bands hides 633 withheld panels in that arm.

The example checks identities against an external visit roster before
using grouped calibration. It reuses one fit for identical complete
calibration records. Incomplete assessment is a distinct operational
outcome, not a measured forecast error. The package cannot detect
an entirely missing unit from the surviving rows alone. This study
leaves development intact and removes visits independently of their
values. Next test informative loss under a separately locked protocol.
Independent physical units remain necessary to assess field performance.
