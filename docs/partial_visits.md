# Two forecast horizons when a scheduled visit ends early

**Registered and spent.** The protocol and both implementations were
committed at `8e6c2301e145d35d8310b51db1cae677726eb930`. The first run
at `5f6f5d8` is [reported in full](partial_results.md). The following
seed is retained for reproduction only.

Assessment seed = 98e7c54b4f092a5e2d4e19d9c8d3b247ae3648b0118a8d29474a19bdcdd26b36

Evidence: **unresolved**. This page fixes the design. The outcome is reported on the results page.

## Question and prediction event

Evidence: **unresolved**. The clean levels assume exchangeable rigs and finite scores. This page does not measure them.

A rig has two scheduled visits. At each eligible origin, forecast a single
output one and two samples ahead from the measurements through that origin.
Does protecting each horizon separately also protect every target on both
visits? How do missing suffixes affect issuance and operational success?

The primary event requires **all** eligible rolling forecasts across both
horizons, all origins and both visits of **one** new rig to cover their
respective targets. A single miss fails the whole event. The history
refreshes at each origin. This event differs from a trajectory issued
open-loop at time zero.

For a frozen development fit let `S[i,h]` be the largest absolute forecast
error on rig `i` across both visits and all origins at horizon `h`.
All errors use the same physical output scale. Each rig contributes one
pair of scores, regardless of the total target count. Take the following
order statistics among the 19 calibration rigs. Include ties at the cutoff.

| Procedure | Calibration rule | Clean interpretation |
|---|---|---|
| Joint | Rank 18 of `max(S[i,1], S[i,2])`, one common half-width | At least 90% simultaneous coverage |
| Separate | Rank 18 of each column | At least 90% at each horizon individually |
| Bonferroni | Rank 19 of each column | At least 95% individually and at least 90% simultaneously |

The clean interpretation assumes finite scores and exchangeability of
calibration and fresh rigs conditional on development. Given that fit,
a tie-free fresh rank is uniform among 20 positions. With ties, inclusive
comparisons are conservative. For the adjusted pair, the probability of
either miss is at most the sum of the two 5% allowances. Independence
between horizons is unnecessary. The same calculation for the two 90%
bands allows up to 20% joint misses. None of these probabilities conditions
on a particular calibration sample, new rig, history or successful issuance.

The maximum follows the split conformal construction in
[Diquigiovanni, Fontana and Vantini, sections 2–3](https://arxiv.org/pdf/2106.01792).
For the adjustment across horizons see
[Stankevičiūtė, Alaa and van der Schaar, equations 6–8](https://papers.neurips.cc/paper/2021/file/312f1ba2a72318edaaa995a67835fad5-Paper.pdf).
Here each column already aggregates the rolling errors from both visits.
A discrete rank argument over rigs is enough for the stated clean bounds.

## Check the roster before using a measurement

The [Julia example](../examples/partial_visits.jl) fixes rig numbers,
two visit slots per rig and an exact sample count before reading records.
The last rig is always fresh. Each row has an independent rig label,
visit number and an `Experiment` with ID `rig-i-v`. The ID must agree with
both labels even on a short record. Row order is immaterial. The example
requires a single Float64 output and measured input, unit sample period,
a zero-based clock, default channel names and empty units.

`inventory` returns the complete schedule. Inspect `status` for each visit
and `complete` for each rig. An unobserved slot is `:absent`, a proper
prefix is `:short` and only the planned length is `:complete`. Duplicate
or unexpected slots, changed layout, longer records and incomplete
development stop the analysis. Even losing **both** visits retains a
calibration rig's original rank position. Labels cannot detect a logger
that reassigns both the ID and the provenance, or prove independence.

Run this example from the package root. The fixture has three development
rigs, four calibration rigs and one mock fresh rig. Its reduced level
`3//5` permits both rank 3 and adjusted rank 4. Remove all of rig 4 and
the second visit of rig 8. The training fit sees the six development
records only.

```julia
include("examples/partial_visits.jl")
V = PartialVisits
p, input = V.fixture()
rows = filter(r -> r.unit != 4 && (r.unit,r.visit) != (8,2), input.rows)
a = V.inventory(p, rows)
@assert a.status[4,:] == [:absent,:absent]
@assert a.status[8,:] == [:complete,:absent]
frozen = V.freeze(p, a)
result = V.evaluate(p, a, frozen.models)
# Rows are joint, separate and Bonferroni. Columns are strict and padded.
@assert all(r -> r.incomplete && !r.hit, result)
@assert !any(r -> r.issued, result[:,1])
@assert [r.issued for r in result[:,2]] == [true,true,false]
```

The example is intentionally specific to this experiment. For a live
prefix, `run_interval` can issue a forecast before its target arrives.
Assessing a complete unit still requires the entire registered roster.
Never shorten the target window after an interruption.

## Assessment design to freeze before drawing

Use 1,024 paired panels. In every panel draw 26 new rigs. Rigs 1–6 are
development, 7–25 are calibration and 26 is the fresh rig. Use two visits
of 48 samples per rig. Every rig draws its own gain `g = 0.4 + 0.4 G`,
shared only by its two visits. For each visit set `y[1] = e[1] = 0`.
For `t = 1:47`, use the following equations and set the unused `u[48] = 0`.

```text
u[t]   = 2 A[t] - 1
e[t+1] = 0.7 e[t] + 0.12 (B[t] - 0.5)
y[t+1] = 0.5 y[t] + g u[t] + 0.035 u[t]^2 + e[t+1]
```

The probability model uses independent uniforms for each new gain, each
visit's inputs and innovations, and one independent outage flag uniform
per nondevelopment rig. Rig numbers are local to the panel. Never pool
visits across panels by that number. Within a visit the state and disturbances are
serially dependent. The masks and three procedures share the same latent
records in a panel. Only distinct panels supply independent replications
for sampling uncertainty.

**Reproducible driver convention.** Use Float64 throughout. Hash the ASCII
string `partial-visits/v1/SEED/PANEL/RIG/VISIT/T` with SHA-256, with no
newline. Use the registered 64 lowercase hexadecimal seed characters and
ordinary unpadded decimal indices, starting panels and rigs at 1.
Interpret the first two eight-byte blocks as unsigned big-endian integers.
Discard the bottom 11 bits of each, then divide by `2^53`. Use the first
value at `(VISIT,T)=(0,0)` for the rig gain, both values at `(1 or 2,t)`
for `A[t],B[t]`, and the first value at `(0,1)` for the outage flag.
This fixes addresses independently of loop order. A truncated visit
cannot shift the input stream of another rig. Deterministic pseudorandom
draws approximate the stated stochastic model. They do not prove physical
independence.

## Full development and evaluation pipeline

1. Fit one direct model at each horizon. For `h=1,2` use all origins
   `1:48-h` within each visit, giving 47 and 46 targets respectively.
   The first candidate has an intercept, `Y(1)` and `U(1)`. The second
   adds `U(1)^2`. Both signal terms refer to the current measured origin.
   No future input, gain or mask enters selection.
2. Hold out a whole development rig per fold. Learn channel means and
   population standard deviations from all samples of the remaining visits
   within that fold. Fit unpenalized least squares with equal row weights.
   Average physical-unit RMSE over the two validation visits and then over
   the six rigs. Prefer the affine candidate within 0.001 of the minimum.
   Learn scaling again and refit the winner on all development visits.
   Require a successful full-rank fit. No finite forecast limit is imposed.
3. Exercise grouped `calibrate_runs` on the complete roster. Verify the
   calibration order and scores and compare `assess_unit` with membership
   in every fresh `run_interval` for the separate procedure. Freeze both
   development models. Only the models and raw-coordinate verification
   coefficients are needed to score the masked arms. Recompute from the
   observed records alone, skipping incomplete rigs before forecasting.
   With incomplete calibration supplied directly, `freeze` calls grouped
   `compare_direct` on development without attempting complete calibration.
4. Retain the clean roster. Apply each of two alternative masks separately
   to calibration and fresh rigs. For independent loss, flag a rig when
   its outage uniform is below 0.05. For informative loss, flag when
   `abs(g-0.6) > 0.19`. Each flag keeps samples 1–24 only on visit two.
   Check the actual IDs, slots and lengths before and after each mask.
   Use the same rule for all 20 rigs. The informative mask uses privileged
   simulator information solely to induce loss.
5. Under the strict policy withhold both bands for any incomplete
   calibration rig. Under padding, replace both of that rig's scores by
   infinity. Keep the original ranks in both policies. Withhold the pair
   if either required width is nonfinite. Never issue one horizon only.
   An incomplete fresh rig is recorded even if the pair was withheld.
   An operational joint hit requires issuance, both complete fresh visits
   and all targets covered at both horizons. Hidden targets never enter
   the numerator. The clean arm is a separate paired comparison.

## Independent checks and reporting

Rebuild every development design in raw coordinates by explicit target
indices. Solve by thin SVD, requiring the smallest singular value to exceed
`max(nrows,ncols)*eps(Float64)` times the largest. With the intercept and
linear terms present, affine standardization preserves the span even for
the candidate with a squared input. Independently check fold membership,
scaling, visit losses, average losses, selected model and final predictions
on every eligible complete calibration and fresh target. Compare finite
values with `abs(actual-reference) <= 1e-10*(1+abs(reference))`. The two
paths share generated records. The raw SVD and rank-count checks are
independent arithmetic in the same process, not an external reproduction.

Reconstruct each order statistic as the smallest candidate with at least
the required count at or below it. A prospective score is covered exactly
when fewer than the required count lie strictly below it. Check all
issuance decisions, hits, mask positions, ranks and labels exactly.
Check that strict issuance implies identical padded widths and hits.
Any unexpected fit or forecast failure, rank deficiency, nonfinite output
on a complete rig or disagreement stops qualification. Preserve the panel
number, seed and error. Never drop or replace an affected panel.

Report affine and quadratic selections by horizon. For each of 18
mask × procedure × policy combinations report attempted,
issued, withheld, incomplete calibration rig counts, incomplete and
issued-incomplete fresh counts, failed fresh paths and joint hits. Report
issuance, operational hits per attempted panel, hits among issued panels,
each horizon's operational hit count and fraction, and mean issued physical
half-width per horizon. Incomplete fresh rigs contribute zero operational
hits. Keep the denominators explicit. Estimate a panel mean's Monte Carlo
SE by the sample standard deviation divided by the square root of its
sample size. For summaries restricted to issuance use the issued count.
An empty denominator gives a missing estimate. Fewer than two observations
give a missing SE.

For both issuance and joint hits report paired differences with a paired
SE and both discordant counts. Compare each mask with clean, each method
with joint and padded with strict, holding the other two axes fixed.
A positive difference favors the named left-hand event. Conditional
frequencies describe this protocol only.

**Prespecified checks.** With continuous, finite clean scores check the
joint event of the joint method and each individual event of separate
bands against 0.9. Under independent rig draws each truncation mechanism
has survival probability `q=0.95`. Check issuance against 1 for clean
data, `q^19` for strict or adjusted bands under truncation, and
`q^19 + 19*(1-q)*q^18` for rank 18 with padding. The latter tolerates
one affected calibration rig. Compare each rate with its prediction
`p` to within `4sqrt(p*(1-p)/1024)`, requiring exact agreement for
deterministic issuance. These are individual simulation checks without a
familywise error interpretation. No superiority gate, masked coverage
threshold or claim of 90% coverage conditional on issuance is specified.
This study supplies no evidence about physical equipment or regime shifts.

## CSV contract for independent replay

The human-readable report stays on standard output. The required path after
`--assess` names a **new** file in an existing writable directory. Exclusive
creation before the first draw prevents replacement, including an empty
file or an interrupted earlier attempt. The writer emits one header, then
one 18-row block per completed panel. Use UTF-8 without a BOM, comma
separators, LF line endings, no comments or quoting, and this exact header.

```text
panel,winner1,winner2,mask,method,policy,issued,incomplete,hit1,hit2,hit,width1,width2,lost,failed
```

| Fields | Meaning |
|---|---|
| `panel` | One-based integer 1 through 1,024. |
| `winner1`, `winner2` | Development choices for horizons 1 and 2, each `affine` or `quadratic`. Constant within a panel. |
| `mask`, `method`, `policy` | In outer-to-inner loop order, `clean`, `independent`, `informative` × `joint`, `separate`, `bonferroni` × `strict`, `padded`. Policy varies fastest. |
| `issued` | 1 if both required half-widths were issued. |
| `incomplete` | 1 if either fresh visit was absent or short, even on a withheld panel. |
| `hit1`, `hit2` | Operational horizon hits. Both are 0 if withheld or incomplete. Otherwise compare that horizon's maximum across both visits with its corresponding half-width, including equality. |
| `hit` | Logical AND of `hit1` and `hit2`. |
| `width1`, `width2` | Physical half-widths in horizon order. Round-trip Float64 decimal text with a dot and optional exponent. Both are `Inf` when withheld. Finite widths remain recorded if the fresh rig is incomplete. |
| `lost` | Count of incomplete calibration rigs, 0 through 19. Count each affected rig once, excluding the fresh rig. |
| `failed` | 1 for a failed complete fresh forecast path. Missing visits alone never set this flag. Under the finite simulation checks a numerical forecast failure stops qualification. |

All flags are integer 0 or 1. A full table has 18,432 data rows with
one distinct `(panel,mask,method,policy)` key per row. Compare all
identifiers, choices, counts and flags exactly. Compare finite half-widths
by the tolerance above and require matching positive infinities. Count
winners once per panel. Within each combination, sum the flags and `lost`
across panels. Subset by `issued` for the two width summaries and the
conditional hit fraction, retaining issued-incomplete misses. Pair by
panel number for contrasts. A partial CSV diagnoses a failure and cannot
qualify the study. A complete CSV can still accompany a failed statistical
check. Preserve the exit status and console report alongside the CSV.

## Reproduction and clearance

Evidence: **implemented**. The tests check known coefficients, model choices and a small formal roster. They supply no coverage evidence.

Use a single Julia thread and one BLAS thread. From the package root run
these development commands before registration.

```sh
julia --project=. --startup-file=no -O1 examples/partial_visits.jl
julia --project=. --startup-file=no -O1 test/partial_visits.jl
```

The tests include two algebraic checks. With a held input and zero
disturbance, the two-step coefficients on the intercept, current output,
input and squared input must be `(0,0.25,0.9,0.0525)` at gain 0.6.
With a separate one-step law `y[t+1] = 0.25 y[t] + 0.75 u[t]` and
`u[t+1] = 2 u[t]^2 - 1`, the respective winners must be affine and
quadratic. These deterministic checks supply no coverage evidence.

The tests also enumerate a formal roster of 20 score pairs. Use the
integers 1–20 and twice that vector shifted circularly by zero, one or
two positions. With each rig held out once, the separate rank-18 bands
miss two rigs apiece. Their joint hit count equals 16 plus the overlap
of the two missed sets. These permutations reuse one roster and carry
no Monte Carlo SE.

Commit the plan and the programs first, then
register a fresh seed on the field above and record the revision and hashes. After that run the following
from the package root with a new destination. In PowerShell, with Julia
on the path, the complete invocation is

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:JULIA_NUM_THREADS = '1'
julia --project=. --startup-file=no -O1 --compiled-modules=no examples/partial_visits.jl --assess "partial-visits.csv"
```

The command checks registration and runs the development fixture first.
The only assessment syntax is `--assess OUTPUT.csv`. No seed or panel-count
override is accepted. Archive the complete output,
including failed checks. Record the first run and
retire the seed even after a failure. No tuning or extension on these
panels. Verify the complete assessment independently using
[the NumPy replay](../examples/verify_partial_visits.py) and the pinned
Python packages in `benchmarks/requirements-verifier.txt`. With one
BLAS thread, run the following from the checkout.

```sh
python -I -B examples/verify_partial_visits.py
python -I -B examples/verify_partial_visits.py --replay partial-visits.csv
```

The first command exercises invented data and malformed ledger fields
without consulting the seed. The second requires every one of the
18,432 Julia rows in order. It regenerates addressed inputs and errors
independently, refits in raw units with QR and a triangular solve, and
reconstructs the two winners, incomplete counts, original ranks,
issuance, individual and joint hits. Require exact agreement on identities
and decisions, and the same absolute-plus-relative tolerance of 1e−10
on each finite width. Refuse a finite width on a withheld panel.
This is replay of one simulation, not new independent evidence.
