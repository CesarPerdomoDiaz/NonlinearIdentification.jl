# Online QR service time and garbage collection

Evidence: **implemented**. Service times of synthetic streams on a shared virtual host. No claim about real-time suitability follows.

## Prospective protocol

Measure whether service times above **1,000,000 ns** coincide with a
change in Julia's cumulative process garbage collection (GC) time. Count
how often the remaining elapsed time still exceeds the same threshold.
Keep every run, including long pauses. These are observational thresholds,
independent of any hardware deadline. No performance threshold gates CI.

Run once in a fresh process with GC enabled, one Julia thread and one
OpenBLAS thread. Use the existing [benchmark](online_benchmark.md) signals,
seed, three-step input-only direct dictionary and timestamped updates.
Use automatic least squares with no forgetting. Run five repetitions in
one process. In each repetition use 2,048, 32,768 and 262,144 samples in
that order. Use delivery blocks 1 then 32 on odd repetitions and the
reverse on even repetitions. The repeated streams are identical synthetic
inputs. This design does not supply independent equipment trials.

```sh
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. --threads=1 examples/online_profile.jl
```

For each case warm both passes on the first 256 samples in separate states.
Use new states for the timed and then allocation passes. In each pass ingest
128 samples before measurement. Retain the delivery schedule and snapshot
origins 144, 176, …, n−16. Check the delivered row count at each snapshot.
Time complete deliveries, fit and forecast separately. A snapshot comprises
the adjacent fit and forecast intervals. Its counts overlap both components
and must never be added to them. Record per-call elapsed nanoseconds with
`time_ns()` and GC deltas with `Base.gc_time_ns()`. At the fit/forecast
boundary share one GC read and one wall clock read. Measure allocation
bytes separately with `@allocated` on delivery, fit and forecast. Snapshot
bytes are the sum of the latter two. Exclude summary calculations, input
generation and dense references from the timing intervals.

For each kernel classify times strictly above the threshold by positive
or zero GC delta. Compute a residual per event as max(0, elapsed − GC)
and count GC deltas above elapsed separately. Report residual exceedances,
wall and residual nearest-rank p99 and maxima, total GC time and mean
allocated bytes per call. Pool counts and maxima within each length,
block and kernel across five repeats. Summarize p99 by the median of
the five per-run p99 values. Report the long run in detail, shorter runs
as counts. A process GC counter cannot isolate solver CPU time, identify
the allocation that triggered a collection or separate host scheduling
from GC pauses. Instrumentation changes the timings. No claim about
real-time suitability or causal speedup follows.

Abort on incomplete delivery, different predictions between the two
passes, or absolute discrepancy above 1e−9 from dense least squares at
the first, middle (rounded up) and last snapshots using only delivered
responses, or in any final coefficient. Include deterministic tests of
strict thresholds, GC clipping and residuals. Record the runtime and
host with the results.

## Results after locking the protocol at 66a85c4e

Evidence: **implemented**. One run on a virtual host with other jobs in parallel. 22 of 81,880 long-run snapshots exceeded 1 ms.

The study ran once on Julia 1.10.14 with ILP64 OpenBLAS on a shared virtual machine with
Linux x86_64. Other validation
jobs ran in parallel. One-minute load averages at the start and end were
2.31 and 2.87 with nine visible logical CPUs. These readings cannot
quantify interference. The separate short suite
passed 64 assertions. Across the 30 cases the worst absolute forecast
and coefficient discrepancies were 5.26e−15 and 9.40e−15, respectively.

At 262,144 samples, **22 of 81,880 snapshots exceeded 1 ms**. Thirteen
coincided with a positive GC delta. Nine remained over 1 ms after
subtraction, all in the block-32 runs. The largest snapshot, 128.333 ms,
included a GC delta of 128.240 ms. The largest residual was 7.085 ms
on a different call. Snapshot counts by repeat were 1, 2, 1, 2, 1 for
single deliveries and 4, 1, 1, 1, 8 for bursts. Seven of the nine residual
snapshot exceedances occurred in the last repeat.

Each long-series row summarizes 40,940 calls except single-sample
delivery, with 1,310,080 calls. The three count columns concern wall
times above 1 ms with and without a GC delta, then residuals above 1 ms.
One burst still exceeded 1 ms after a positive GC delta was subtracted.
Every positive delta in this study occurred on a call above 1 ms.
No GC delta exceeded its wall interval.

| Block | Kernel | Wall p99 µs | Residual p99 µs | Wall max ms | Residual max ms | Total GC ms | With GC | Without GC | Residual | Bytes/call |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | delivery | 0.982 | 0.982 | 4.629 | 4.629 | 8.748 | 3 | 8 | 8 | 127.98 |
| 1 | fit | 32.348 | 32.348 | 3.981 | 0.862 | 17.512 | 6 | 0 | 0 | 6224.00 |
| 1 | forecast | 2.604 | 2.604 | 3.809 | 0.479 | 3.733 | 1 | 0 | 0 | 1056.00 |
| 1 | snapshot | 35.362 | 35.362 | 3.994 | 0.865 | 21.245 | 7 | 0 | 0 | 7280.00 |
| 32 | delivery | 43.945 | 43.945 | 21.282 | 7.536 | 36.214 | 4 | 18 | 19 | 4095.25 |
| 32 | fit | 30.845 | 30.845 | 7.062 | 7.062 | 11.704 | 3 | 6 | 6 | 6224.00 |
| 32 | forecast | 2.944 | 2.944 | 128.320 | 1.927 | 133.410 | 3 | 2 | 2 | 1056.00 |
| 32 | snapshot | 33.449 | 33.449 | 128.333 | 7.085 | 145.114 | 6 | 9 | 9 | 7280.00 |

At 2,048 samples one of 300 bursts exceeded 1 ms with GC. No other kernel
crossed the threshold. At 32,768 samples one of 163,200 single deliveries
and one of 5,100 bursts exceeded 1 ms, both with GC. Each mode had one
fit and its enclosing snapshot above 1 ms in 5,100 calls. Only the
single-delivery fit and snapshot had zero GC delta and remained over.
Allocation per snapshot stayed at 7,280 bytes in every case. The mean
delivery bytes per sample at the three lengths were 124.80, 127.81
and 127.98.

Fitting accounts for 85.5% of measured snapshot allocation. Profile the
construction of the detached model before attempting changes to numerical
solves. Repeat on dedicated hardware with scheduler traces to investigate
the residual tail. A collection observed during a forecast can reclaim
memory allocated elsewhere.

## Detached snapshots and delayed delivery, 15 December 2026

Evidence: **numerically verified**. Snapshots were compared with dense fits. An independent NumPy calculation agreed on all 24 cases. The allocated bytes are measurements on one computer.

At `58f367b9625a9cfb79d4279fc73d866fef37c240`, a warmed fit of the
2,048-sample stream allocated 6,224 bytes. Julia's allocation profiler
(`Profile.Allocs.@profile sample_rate=1.0 fit(state)`) showed a matrix
and response copy at the call to the least-squares estimator, a growth
buffer when appending the first equation, and further allocations in
singular-value screening, term copying and metadata construction.

The revised implementation reads the complete compressed design and
response through views, sizes the equation array up front and declares
the exact channel layout type already produced from `Experiment`.
Subset fits still gather their columns. Rank screening, QR, SVD, ridge
and term semantics are unchanged. Views expire with the solve. Each
snapshot owns the returned coefficients, selected indices, term vectors
and channel metadata. As before, a user-supplied basis function can
itself close over mutable state. Concurrent push and fit remain unsupported.

The short regression retains all 12 snapshots per delivery mode through
the end of the 512-sample stream and checks all against dense fits.
It edits a further snapshot and checks the live factors, earlier nested
terms and fresh fit. Separate checks edit all five metadata vectors for
both Float32 and Float64 templates. An independent NumPy 2.3.5 check
used exported Julia signals, origins 144 to 496 by 32 and zero-based
target rows `k = 5, …, floor(origin/block)*block - 1`. It called
`numpy.linalg.lstsq` with `rcond=None` on rows
`[1,u[k-3],u[k-4],u[k-5]**2]` against `y[k]` and forecast at
`k = origin + 2`. Maximum absolute coefficient and forecast differences
over all 24 cases were 8.89e−16 and 1.23e−15 or less.

### Repeat of the fixed 30 cases

Evidence: **implemented**. One repeat on the same host class. The changes in tail counts cannot establish a causal speedup.

Using the same command, host class, Julia version, thread settings
and synthetic streams as above, every warmed delivery in the allocation
pass measured **zero bytes**. This applies to the timestamped scalar
signals and fixed dictionary here. It does not cover arbitrary callbacks.
Fit and snapshot allocation fell by 816 bytes each, respectively 13.1%
and 11.2%. Forecast allocation was unchanged. For 2,048 samples, numeric
storage remained 536 bytes while Julia's reachable-size estimate rose
from 2,484 to 2,524 bytes. Maximum absolute forecast and coefficient
discrepancies across the profile remained 5.26e−15 and 9.40e−15 or less.

At 262,144 samples, 11 of 81,880 snapshots exceeded 1 ms. All coincided
with a GC delta and none remained above 1 ms after subtraction. Counts
and percentile aggregation follow the protocol above.

| Block | Kernel | Wall p99 µs | Residual p99 µs | Wall max ms | Residual max ms | Total GC ms | With GC | Without GC | Residual | Bytes/call |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | delivery | 0.511 | 0.511 | 0.390 | 0.390 | 0 | 0 | 0 | 0 | 0 |
| 1 | fit | 29.315 | 29.315 | 4.417 | 0.478 | 17.977 | 6 | 0 | 0 | 5408 |
| 1 | forecast | 2.223 | 2.223 | 0.326 | 0.326 | 0 | 0 | 0 | 0 | 1056 |
| 1 | snapshot | 35.173 | 35.173 | 4.428 | 0.481 | 17.977 | 6 | 0 | 0 | 6464 |
| 32 | delivery | 31.167 | 31.167 | 0.500 | 0.500 | 0 | 0 | 0 | 0 | 0 |
| 32 | fit | 20.281 | 20.281 | 17.093 | 0.689 | 25.660 | 4 | 0 | 0 | 5408 |
| 32 | forecast | 2.183 | 2.183 | 2.627 | 0.373 | 2.523 | 1 | 0 | 0 | 1056 |
| 32 | snapshot | 24.918 | 24.918 | 17.108 | 0.703 | 28.183 | 5 | 0 | 0 | 6464 |

At 2,048 samples no interval crossed 1 ms. At 32,768 samples two
single-mode snapshots crossed with GC, including the worst observed
pause of **104.886 ms**. Two burst-mode snapshots crossed, one with
GC and one without. These four crossings all included an over-threshold
fit. One burst delivery also exceeded 1 ms without GC. Both that delivery
and the burst-mode snapshot without GC remained over after subtraction.
No GC delta exceeded its measured interval. Shared-host scheduling and
GC timing vary between runs, so these changes in tail counts cannot
establish a causal speedup. Next isolate the remaining solver workspace
cost and repeat with a declared budget on the target device.
