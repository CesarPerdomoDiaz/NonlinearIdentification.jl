# How far apart may two refits be?

Two correct solvers do not return the same bits. This page fixes how large a
difference between two refits of the same data is explained by rounding. It
applies to comparisons made after 23 December 2026. The historical tanks gate
keeps its limit and stays failed, see the [audit](README.md).

Evidence: **numerically verified**. Refits of synthetic records are compared with exact solutions.

## Allowance

Evidence: **numerically verified**. Refits of synthetic records were compared with exact solutions, see Result.

A stable least-squares solver returns the exact solution of a slightly changed
problem. Its design has columns `a_j + e_j` and its response is `y + f`, with
`|e_j| <= g |a_j|` and `|f| <= g |y|` in the 2-norm. To first order the
predictions on a design `X` with `m` rows then move by at most

    g ( |X A⁺| (|y| + Σ |b_j| |a_j|) + √p |X (AᵀA)⁻¹ D| |r| )

where `A` is the training design with `p` columns, `D = diag(|a_j|)`, `b` the
coefficients and `r` the training residual. Dividing by `√m` gives an RMS.
Storing the coefficients and evaluating the products and the sum adds at most
`g rms(Σ_j |b_j x_j|)`. The allowance for two refits is twice the sum of both
parts, with

    g = p n eps(T)

for a fit of `p` columns to `n` rows. This is the form of the worst-case bound for
Householder QR (Higham, *Accuracy and Stability of Numerical Algorithms*, 2002,
theorem 20.3). The theorem has a small constant that it does not specify. Here it is set to
two half-units in the last place, so the allowance is a rule and not a proof.

Compare the RMS of the difference between the two predicted signals with the
allowance. By the triangle inequality it also bounds the difference between the
two RMSE scores, for any measured output. By this rule a difference above the
allowance needs another explanation than rounding. A difference below it does not
prove that the two programs are equivalent. If the
allowance is larger than the difference that matters to you, the design is too
ill-conditioned to compare refits, so compare saved predictions instead.

The allowance limits predictions, not coefficients. On an ill-conditioned design
coefficients can move a lot along the weakest direction and still pass, because
the predictions hardly change.

The rule applies to linear least squares at full rank and to predictions from
measured regressors. It does not cover free simulation, where a difference can
grow, or a rank-deficient design.

It also assumes a solver whose error in each column is proportional to that column.
Householder QR has this property. A singular value decomposition of the raw
columns does not: its error follows the largest column. `numpy.linalg.lstsq`
works that way, so in raw SI units a correct refit can exceed the allowance by
hundreds of times. Divide each column by its norm before such a solver, and the
coefficients by the same norm afterwards. The check below covers records of 300
rows and more with up to 13 terms, not shorter ones.

## Result

Evidence: **numerically verified**. Exact rational or 256-bit solutions are the reference.

Run at `76e113c` on 23 December 2026 with Julia 1.13.5 under Windows. **Every part
of the check passed.** RMS differences in output units, on six designs of 864
training rows:

| Condition number | Allowance | Worst pair of refits | Worst refit from the exact solution | Largest coefficient off by 10⁻⁶ | Normal equations |
|---:|---:|---:|---:|---:|---:|
| 3.0 × 10⁶ | 8.36e-7 | 1.14e-12 | 1.09e-12 | 4.11e-4 | 1.45e-7 |
| 2.7 × 10⁷ | 7.00e-6 | 9.83e-12 | 6.05e-12 | 9.16e-3 | 4.03e-5 |
| 3.5 × 10⁹ | 9.37e-4 | 3.26e-11 | 2.69e-11 | 2.03e-1 | 7.91e-4 |
| 2.3 × 10¹¹ | 6.20e-2 | 1.05e-8 | 7.90e-9 | 5.64e1 | 3.08e-3 |
| 2.2 × 10¹¹ | 7.03e-2 | 6.93e-9 | 5.48e-9 | 4.98e1 | 1.76e-3 |
| 1.8 × 10¹² | 5.14e-1 | 5.15e-8 | 4.55e-8 | 3.07e2 | 1.31e-3 |

Long noisy records, worst of 8 seeds, dense against blocked against online. All 48
stay within the allowance:

| Rows | Terms | Allowance | Worst pair of refits |
|---:|---:|---:|---:|
| 10,000 | 2 | 1.71e-10 | 1.77e-14 |
| 10,000 | 3 | 2.67e-10 | 2.10e-14 |
| 100,000 | 2 | 1.68e-9 | 5.25e-14 |
| 100,000 | 3 | 2.65e-9 | 4.98e-14 |
| 1,000,000 | 2 | 1.68e-8 | 1.19e-13 |
| 1,000,000 | 3 | 2.65e-8 | 1.04e-13 |

A plant at rest, 16 seeds per row, all 64 pass:

| Rows | Set points | Worst pair of refits / allowance | A coefficient off by 10⁻⁶ / allowance, smallest |
|---:|---:|---:|---:|
| 1,000,000 | 3 | 0.0024 | 368 |
| 1,000,000 | 10 | 0.0013 | 371 |
| 1,000,000 | 30 | 0.0009 | 370 |
| 3,000,000 | 10 | 0.0010 | 124 |

Raw SI units, run on 26 December 2026. Largest distance from the exact
solution over 20 seeds, divided by half the allowance. All 40 records pass:

| Record | Package | `gelsd`, scaled columns | `gelsd`, raw columns |
|---|---:|---:|---:|
| Pressure to flow | 0.0008 | 0.0018 | 1381 |
| Voltage to strain | 0.0010 | 0.0040 | 199 |

**For these solvers the rule is safe and coarse.** Every difference between the package's own refits is at
least 400 times smaller than the allowance, so a solver can lose that much
accuracy without exceeding it. On the most ill-conditioned design the allowance is half an output unit. Use
the rule to accept a harmless difference, not to show that two solvers are equally good.

## Earlier factors that failed

Evidence: **numerically verified**. Separate checks on synthetic records found these cases.

Both failures were found on synthetic data. The rule was replaced each time and
the new check was committed before it ran.

| Factor | Where it failed |
|---|---|
| `p eps(T)`, called a worst-case bound | It rejected correct refits of long records. On well-conditioned designs of 300,000 and 1,000,000 rows, 11 of 16 pairs of the package's own dense and blocked fits exceeded it, by up to 2.8 times. |
| `p √n eps(T)`, assuming independent rounding errors ([Higham and Mary, 2019](https://doi.org/10.1137/18M1226312)) | It rejected correct refits of a plant at rest. With 3 or 10 set points held for a long time, 3 of 8 pairs at 1,000,000 rows and 2 of 5 at 3,000,000 exceeded it, by up to 1.6 times. The same numbers are added thousands of times, so the errors do not average out. |

The check of the second factor also failed as registered. It expected normal
equations to exceed the allowance on four designs with a condition number above
10⁹, and on two they did not. The present factor is larger, so it will accept
normal equations on more designs. That part is therefore no longer a check. The
allowance does not test how good a solver is.

## Check fixed before the run

Six FIR designs with an intercept and twelve lags, condition numbers from about
10⁶ to 10¹², generated from slow synthetic inputs with seed 4. The
training rows form three records.

- Four refits per design: dense, blocks of 32 rows, reversed record order and
  `method=:svd`. Every pair must stay within the allowance, and each refit within
  half of it from the exact rational solution.
- A copy with the largest coefficient changed by one part in 10⁶ must exceed it.

Long records of 10⁴, 10⁵ and 10⁶ rows, 2 and 3 terms, seeds 1 to 8:

- Dense, blocked and [`OnlineQR`](../../docs/src/streaming.md) refits must stay
  within the allowance of each other.

A plant at rest: a first-order response that a 12 bit converter reads, 3, 10 or 30 set
points, 10⁶ rows, and 10 set points with 3 × 10⁶ rows. Seeds 1 to 8 are those of
the check that found the failure, seeds 101 to 108 are new:

- Dense, blocked and online refits must stay within the allowance of each other,
  and each within half of it from the exact line.
- A change of the largest coefficient by one part in 10⁶ must exceed it.

Any miss counts as a failure of the rule.

Added on 24 December 2026 and committed before it ran: columns in raw SI units. Both
outcomes had already been seen with NumPy. A pressure near
1 bar with changes of 50 Pa drives a flow of 10⁻⁵ m³/s, and a voltage drives a strain
of 10⁻⁶. Three terms, 300 rows, seeds 1 to 20:

- The package's dense fit and LAPACK's `gelsd` on columns divided by their norm
  must each stay within half the allowance of the exact rational solution.
- `gelsd` on the raw columns is printed for comparison and has no pass criterion.

Run

```sh
julia --project=. --threads=4 benchmarks/refit_allowance.jl
```
