# When does a two-horizon band help a new rig?

On complete records, a single band calibrated for **all** rolling
forecasts covered 924 of 1,024 new simulated rigs (90.2%). Calibrating each
horizon separately at the same nominal level covered both on only
843 rigs (82.3%). Simultaneous protection changes the question you must
ask during calibration.

Evidence: **synthetic evidence**. 1,024 simulated panels from one registered seed. No physical measurements.

## What if a rig misses part of its second visit?

Evidence: **synthetic evidence**. The same simulated panels. No coverage guarantee conditional on issuance was tested.

With loss triggered by extreme gain, strict joint calibration issued
377 bands and delivered 315 complete successes. Padding missing scores
with infinity increased issuance to 787 and complete successes to 684.
Of those 787, 42 new rigs still had incomplete visits. They count as
misses. Keeping only complete visits would silently change the target.

A rank-18 band tolerates one padded calibration rig. The Bonferroni
procedure uses rank 19 out of 19 per horizon and therefore tolerates
none. It delivered 926 complete successes without loss and only 319
under gain-dependent loss, with either policy. Its narrower first-horizon
band on complete panels came at an availability cost under missingness.

**Decision.** All prespecified simulation and replay checks passed.
Use the joint score when the decision requires both horizons. This
experiment does not establish a universal preference between simultaneous
methods. No coverage guarantee conditional on issuance was tested.
The setup masks calibration and fresh rigs by the same mechanism. It
does not represent a new plant population, asymmetric dropout or
physical measurements.

## Design and verification

Evidence: **numerically verified**. NumPy reconstructed all 18,432 records from the same draw and agreed on every decision.

Follow the [registered protocol](partial_visits.md) including the Julia
command and NumPy replay. The development fit chooses a model separately
at each horizon. In 1,024 panels, affine models won 750 and 983 times
at horizons one and two. Quadratic models won 274 and 41 times.
No panel was replaced and no complete forecast failed. The 18 rows
within a panel share data. The independent sampling unit for uncertainty
is the panel.

The clean joint hit rate and the two separate marginal rates were
0.9023, 0.8770 and 0.9023, inside the individual four-standard-error
limits around 0.9. Clean issuance was exactly one. Under either mask
the predicted issuance probabilities were 0.37735 (no loss tolerated)
and 0.75471 (one loss tolerated). Both masks passed their individual
limits. The clean first-horizon hit rate of 1 for the common width is
an observed outcome in this generator, with zero estimated Monte Carlo
SE. It provides no guarantee of perfect future coverage.

First execution at `5f6f5d81f5cf5b86af380a879b7f51f951e82ac9`
on 2026-12-15 at 22:30:52 UTC. Julia 1.13.5 on Windows x86-64, one
Julia thread and one BLAS thread. The registered seed is **spent**.
Python 3.13.5 with NumPy 2.4.6 independently reconstructed the raw
design and QR fits, masks, ranks and events. Every one of 18,432 records
agreed on identities and decisions. The largest finite half-width
difference was 1.39 × 10⁻¹⁵. This checks one draw with two implementations.

| First-run artifact | SHA-256 |
|---|---|
| Ordered CSV | `2c119ff9a15aa13ba35fd45f0bf582f130274277d8aeff8f584a5ec3159c6b11` |
| Julia console log | `437d4dece2c314305475292a5c083214289f35db46c875015cf1a73017ca9d20` |
| Independent console log | `f400d4d751dd4c487a2b3b6257b4cc55ab99fb42f1544c9e1fa426bb34625737` |

The hashes identify the retained local outputs. Compare numbers using
the protocol tolerance across different platforms and BLAS builds.

## All panels

Evidence: **synthetic evidence**. 1,024 simulated attempts per row. The 18 rows within a panel share data.

Read each row code from left to right.

| Position | Codes |
|---|---|
| Loss | C complete, I independent, G gain-dependent |
| Method | J joint, S separate, B Bonferroni |
| Policy | s strict, p padded |

Each row has 1,024 attempts. Lost calibration rigs are counted across
19 × 1,024 scheduled rigs per row. Fresh losses and their issued subset
are counts of new rigs with a shortened second visit. H1 and H2 are
operational hits at each horizon. Both requires both events.

| Code | Issued | Withheld | Lost calibration | Fresh losses | Of which issued | H1 | H2 | Both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CJs | 1024 | 0 | 0 | 0 | 0 | 1024 | 924 | 924 |
| CJp | 1024 | 0 | 0 | 0 | 0 | 1024 | 924 | 924 |
| CSs | 1024 | 0 | 0 | 0 | 0 | 898 | 924 | 843 |
| CSp | 1024 | 0 | 0 | 0 | 0 | 898 | 924 | 843 |
| CBs | 1024 | 0 | 0 | 0 | 0 | 959 | 972 | 926 |
| CBp | 1024 | 0 | 0 | 0 | 0 | 959 | 972 | 926 |
| IJs | 368 | 656 | 1001 | 48 | 14 | 354 | 320 | 320 |
| IJp | 769 | 255 | 1001 | 48 | 34 | 735 | 679 | 679 |
| ISs | 368 | 656 | 1001 | 48 | 14 | 310 | 320 | 292 |
| ISp | 769 | 255 | 1001 | 48 | 34 | 663 | 679 | 630 |
| IBs | 368 | 656 | 1001 | 48 | 14 | 333 | 335 | 320 |
| IBp | 368 | 656 | 1001 | 48 | 14 | 333 | 335 | 320 |
| GJs | 377 | 647 | 978 | 53 | 19 | 358 | 315 | 315 |
| GJp | 787 | 237 | 978 | 53 | 42 | 745 | 684 | 684 |
| GSs | 377 | 647 | 978 | 53 | 19 | 308 | 315 | 286 |
| GSp | 787 | 237 | 978 | 53 | 42 | 675 | 684 | 638 |
| GBs | 377 | 647 | 978 | 53 | 19 | 329 | 337 | 319 |
| GBp | 377 | 647 | 978 | 53 | 19 | 329 | 337 | 319 |

### Estimates and Monte Carlo uncertainty

Evidence: **synthetic evidence**. 1,024 simulated panels per row, with Monte Carlo standard errors.

Parentheses give the Monte Carlo SE. The first two rates include
withheld panels. The last column divides joint hits by issued panels.

| Code | Issuance | Both per attempt | Both per issue |
|---|---:|---:|---:|
| CJs | 1.0000 (0.0000) | 0.9023 (0.0093) | 0.9023 (0.0093) |
| CJp | 1.0000 (0.0000) | 0.9023 (0.0093) | 0.9023 (0.0093) |
| CSs | 1.0000 (0.0000) | 0.8232 (0.0119) | 0.8232 (0.0119) |
| CSp | 1.0000 (0.0000) | 0.8232 (0.0119) | 0.8232 (0.0119) |
| CBs | 1.0000 (0.0000) | 0.9043 (0.0092) | 0.9043 (0.0092) |
| CBp | 1.0000 (0.0000) | 0.9043 (0.0092) | 0.9043 (0.0092) |
| IJs | 0.3594 (0.0150) | 0.3125 (0.0145) | 0.8696 (0.0176) |
| IJp | 0.7510 (0.0135) | 0.6631 (0.0148) | 0.8830 (0.0116) |
| ISs | 0.3594 (0.0150) | 0.2852 (0.0141) | 0.7935 (0.0211) |
| ISp | 0.7510 (0.0135) | 0.6152 (0.0152) | 0.8192 (0.0139) |
| IBs | 0.3594 (0.0150) | 0.3125 (0.0145) | 0.8696 (0.0176) |
| IBp | 0.3594 (0.0150) | 0.3125 (0.0145) | 0.8696 (0.0176) |
| GJs | 0.3682 (0.0151) | 0.3076 (0.0144) | 0.8355 (0.0191) |
| GJp | 0.7686 (0.0132) | 0.6680 (0.0147) | 0.8691 (0.0120) |
| GSs | 0.3682 (0.0151) | 0.2793 (0.0140) | 0.7586 (0.0221) |
| GSp | 0.7686 (0.0132) | 0.6230 (0.0152) | 0.8107 (0.0140) |
| GBs | 0.3682 (0.0151) | 0.3115 (0.0145) | 0.8462 (0.0186) |
| GBp | 0.3682 (0.0151) | 0.3115 (0.0145) | 0.8462 (0.0186) |

Horizon rates use all attempts. Half-widths in simulated output units
use all issued panels, including incomplete fresh rigs.

| Code | H1 rate | H2 rate | H1 half-width | H2 half-width |
|---|---:|---:|---:|---:|
| CJs | 1.0000 (0.0000) | 0.9023 (0.0093) | 0.8743 (0.0014) | 0.8743 (0.0014) |
| CJp | 1.0000 (0.0000) | 0.9023 (0.0093) | 0.8743 (0.0014) | 0.8743 (0.0014) |
| CSs | 0.8770 (0.0103) | 0.9023 (0.0093) | 0.2800 (0.0010) | 0.8743 (0.0014) |
| CSp | 0.8770 (0.0103) | 0.9023 (0.0093) | 0.2800 (0.0010) | 0.8743 (0.0014) |
| CBs | 0.9365 (0.0076) | 0.9492 (0.0069) | 0.3036 (0.0011) | 0.9174 (0.0016) |
| CBp | 0.9365 (0.0076) | 0.9492 (0.0069) | 0.3036 (0.0011) | 0.9174 (0.0016) |
| IJs | 0.3457 (0.0149) | 0.3125 (0.0145) | 0.8763 (0.0024) | 0.8763 (0.0024) |
| IJp | 0.7178 (0.0141) | 0.6631 (0.0148) | 0.8959 (0.0019) | 0.8959 (0.0019) |
| ISs | 0.3027 (0.0144) | 0.3125 (0.0145) | 0.2789 (0.0017) | 0.8763 (0.0024) |
| ISp | 0.6475 (0.0149) | 0.6631 (0.0148) | 0.2920 (0.0013) | 0.8959 (0.0019) |
| IBs | 0.3252 (0.0146) | 0.3271 (0.0147) | 0.3027 (0.0018) | 0.9203 (0.0027) |
| IBp | 0.3252 (0.0146) | 0.3271 (0.0147) | 0.3027 (0.0018) | 0.9203 (0.0027) |
| GJs | 0.3496 (0.0149) | 0.3076 (0.0144) | 0.8651 (0.0024) | 0.8651 (0.0024) |
| GJp | 0.7275 (0.0139) | 0.6680 (0.0147) | 0.8861 (0.0018) | 0.8861 (0.0018) |
| GSs | 0.3008 (0.0143) | 0.3076 (0.0144) | 0.2733 (0.0017) | 0.8651 (0.0024) |
| GSp | 0.6592 (0.0148) | 0.6680 (0.0147) | 0.2851 (0.0013) | 0.8861 (0.0018) |
| GBs | 0.3213 (0.0146) | 0.3291 (0.0147) | 0.2966 (0.0018) | 0.9063 (0.0027) |
| GBp | 0.3213 (0.0146) | 0.3291 (0.0147) | 0.2966 (0.0018) | 0.9063 (0.0027) |

### All prespecified paired differences

Evidence: **synthetic evidence**. Paired differences over the same 1,024 simulated panels.

Gains/losses count discordant panels, with a gain meaning success only
for the left code. Each difference divides gains minus losses by 1,024.
The SE uses the paired indicator differences.

| Contrast | Issuance gains/losses | Issuance change | Both gains/losses | Both change |
|---|---:|---:|---:|---:|
| CJp − CJs | 0/0 | 0.0000 (0.0000) | 0/0 | 0.0000 (0.0000) |
| CSs − CJs | 0/0 | 0.0000 (0.0000) | 0/81 | -0.0791 (0.0084) |
| CSp − CJp | 0/0 | 0.0000 (0.0000) | 0/81 | -0.0791 (0.0084) |
| CSp − CSs | 0/0 | 0.0000 (0.0000) | 0/0 | 0.0000 (0.0000) |
| CBs − CJs | 0/0 | 0.0000 (0.0000) | 39/37 | 0.0020 (0.0085) |
| CBp − CJp | 0/0 | 0.0000 (0.0000) | 39/37 | 0.0020 (0.0085) |
| CBp − CBs | 0/0 | 0.0000 (0.0000) | 0/0 | 0.0000 (0.0000) |
| IJs − CJs | 0/656 | -0.6406 (0.0150) | 0/604 | -0.5898 (0.0154) |
| IJp − CJp | 0/255 | -0.2490 (0.0135) | 20/265 | -0.2393 (0.0147) |
| IJp − IJs | 401/0 | 0.3916 (0.0153) | 359/0 | 0.3506 (0.0149) |
| ISs − CSs | 0/656 | -0.6406 (0.0150) | 0/551 | -0.5381 (0.0156) |
| ISs − IJs | 0/0 | 0.0000 (0.0000) | 0/28 | -0.0273 (0.0051) |
| ISp − CSp | 0/255 | -0.2490 (0.0135) | 27/240 | -0.2080 (0.0146) |
| ISp − IJp | 0/0 | 0.0000 (0.0000) | 0/49 | -0.0479 (0.0067) |
| ISp − ISs | 401/0 | 0.3916 (0.0153) | 338/0 | 0.3301 (0.0147) |
| IBs − CBs | 0/656 | -0.6406 (0.0150) | 0/606 | -0.5918 (0.0154) |
| IBs − IJs | 0/0 | 0.0000 (0.0000) | 11/11 | 0.0000 (0.0046) |
| IBp − CBp | 0/656 | -0.6406 (0.0150) | 0/606 | -0.5918 (0.0154) |
| IBp − IJp | 0/401 | -0.3916 (0.0153) | 11/370 | -0.3506 (0.0156) |
| IBp − IBs | 0/0 | 0.0000 (0.0000) | 0/0 | 0.0000 (0.0000) |
| GJs − CJs | 0/647 | -0.6318 (0.0151) | 0/609 | -0.5947 (0.0153) |
| GJp − CJp | 0/237 | -0.2314 (0.0132) | 7/247 | -0.2344 (0.0137) |
| GJp − GJs | 410/0 | 0.4004 (0.0153) | 369/0 | 0.3604 (0.0150) |
| GSs − CSs | 0/647 | -0.6318 (0.0151) | 0/557 | -0.5439 (0.0156) |
| GSs − GJs | 0/0 | 0.0000 (0.0000) | 0/29 | -0.0283 (0.0052) |
| GSp − CSp | 0/237 | -0.2314 (0.0132) | 15/220 | -0.2002 (0.0136) |
| GSp − GJp | 0/0 | 0.0000 (0.0000) | 0/46 | -0.0449 (0.0065) |
| GSp − GSs | 410/0 | 0.4004 (0.0153) | 352/0 | 0.3438 (0.0148) |
| GBs − CBs | 0/647 | -0.6318 (0.0151) | 0/607 | -0.5928 (0.0154) |
| GBs − GJs | 0/0 | 0.0000 (0.0000) | 17/13 | 0.0039 (0.0054) |
| GBp − CBp | 0/647 | -0.6318 (0.0151) | 0/607 | -0.5928 (0.0154) |
| GBp − GJp | 0/410 | -0.4004 (0.0153) | 17/382 | -0.3564 (0.0160) |
| GBp − GBs | 0/0 | 0.0000 (0.0000) | 0/0 | 0.0000 (0.0000) |
