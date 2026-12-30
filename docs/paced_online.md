# Prospective paced host study

The unpaced [profile](online_profile.md) separates kernel costs. Its
120 aggregate rows cannot identify queueing or individual deadlines.
Run `node examples/check_online_profile.js` for arithmetic and consistency
checks on that CSV. The single delivery mode had 0/1,482,880 calls over
1 ms. The burst mode had 1/46,340 (3.941049 ms, trial 4, n=32768, no
observed GC). Across both modes 15/92,680 snapshots crossed the same
threshold, 14 with GC. The snapshots exclude delivery. No inference
about sample deadlines or the cause of long calls follows.

Evidence: **unresolved**. A schedule fixed before measurement, plus counts from the unpaced profile. No inference about sample deadlines follows.

## Frozen schedule before measurement

Use OnlineBenchmark.signals (seed 20261221, midway gain reversal),
SPEC, no forgetting, the first 128 samples as history, a separate
256-sample warm-up, one Julia and one OpenBLAS thread, GC enabled.
Use lengths 2048, 32768 and 262144 in that order, five repeats, B=1
then 32 on odd repeats and reverse on even repeats. Start a fresh state
per case. Retain the separate unpaced allocation pass and check every
forecast and final coefficient against it. Check first, middle and last
forecast and final coefficients against the original dense references
at absolute tolerance 1e−9. A numerical failure invalidates the run.

Set P=1,000,000 ns as a synthetic host stress period. Retain model time
in sample units. Preallocate traces before setting monotonic epoch E.
Acquisition A(k)=E+(k−128)P, block release R(k)=A(B ceil(k/B)).
Commands are available at acquisition. One FIFO worker executes by
scheduled release, delivery first on ties. Wait until due. Never shift
the schedule, skip, coalesce or use later labels when behind.
Record delivery start, each push completion C(k), block completion,
snapshot start, forecast publication F(t) for t=144:32:n−16, GC
increments and model row counts. Require B floor(t/B)−5 rows at each
snapshot. Keep all raw traces and unsuccessful attempts. A failed
attempt cannot contribute a pass or be silently dropped.

Report queue time (start minus release), age C−A, response C−R, block
finish minus release, and publication latency F−A(t). Report p50,
p95, p99 and worst by nearest rank. Count strict crossings and longest
consecutive streaks at P for response, queue, block and publication,
BP for age, and 3P for forecasts past their target. Also report age at
P as a buffering control. Equality is on time. Per case there are
n−128 samples, (n−128)/B blocks and (n−128)/32 snapshots. Recompute
from integer timestamps independently and reject missing, reordered,
noncausal or duplicated events. Preserve the observed GC time.

This instrumented protocol changes the work per event. It cannot
establish a device deadline. Target review requires a named authorized
board, the actual sampling period and budgets, clock alignment or an
offset bound, OS, CPU, load and thread settings, and device traces.

## Execution and independent replay

Evidence: **implemented**. Three fabricated traces exercise the checker. They are unit checks, not latency measurements.

Use a fresh output directory name. Capture stderr alongside it for
machine details and failed attempts. The worker uses a spin wait.
Allow about 49 minutes on one CPU thread for the full wall schedule.

```sh
node examples/test_paced_online.js
OPENBLAS_NUM_THREADS=1 julia --threads=1 --project=. examples/paced_online.jl "$TRACE"
node examples/check_paced_online.js "$TRACE"
```

Per case, CSV times are relative to the case epoch. Kind 0 records each
push with a common block start, cumulative block GC, and model row count
after the push. The final push defines the block finish. Kind 1 records
a publication and its own GC increment. The process GC counter is read
just after the completion time. Do not infer causation or subtract it.
Keep the directory even if the final numerical check fails. An interruption
inside a case can leave its in-memory trace unavailable. The start log
identifies the incomplete case.

After every case passes numerical verification, the worker finishes a
30-line `verified` manifest in schedule order. Each line contains a SHA-256
digest of the raw CSV, two spaces and the exact filename. The analyzer
checks and parses the same bytes and buffers summaries until every case
passes. Changes in line endings invalidate the digest. Empty legacy markers
cannot establish which bytes were checked. Preserve any such runs separately.
The manifest detects accidental replacement and does not authenticate a
writer. The fixtures include a syntactically valid publication delay that
changes one target miss, a reordered manifest and an absent final trace.

Three fabricated traces test exact threshold ties, late publications,
overlapping demands, buffering and streaks spanning two blocks. In the
third, a single 18 ms stall in the first burst gives one late block,
32 late responses, 17 ages above 32 ms, and one late publication despite
zero publication service time. These are unit checks only. See the [measured host results](paced_windows.md)
for distinct Julia measurements and the independent Python replay,
including every observed threshold crossing and consecutive streak.
