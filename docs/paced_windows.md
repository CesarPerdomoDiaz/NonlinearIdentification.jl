# Paced online identification on a Windows workstation

Can an estimator publish each forecast before its target arrives if the
host releases measurements on a fixed clock? A fast update in isolation
cannot answer this. [The registered protocol](paced_online.md) uses a
synthetic 1 ms period P, a three-period forecast horizon and a FIFO
worker. B is the number of labels released together. Every acquisition
keeps its original due time even if earlier work ran late.

Evidence: **implemented**. Two sessions on this computer, which missed both the publication budget and the target deadline. No target device was measured.

**Decision.** This host missed both the publication budget and the
target deadline. Retain the misses. The results describe these desktop
sessions only. No target board or application deadline was supplied.

## Environment and reproduction

Windows 11, AMD Ryzen 5 5500 (6 cores, 12 logical
processors), 16 GB installed memory, Julia 1.13.5 for Windows x86-64,
one Julia thread, one ILP64 OpenBLAS thread and GC enabled. No affinity
or priority adjustment. Node 24.16.0 and CPython 3.13.5 ran the checks.
Keep the load context with each run. Repeats share a machine and reuse
the same generated input. No independence or statistical comparison
between load conditions is assumed.

Use the [worker commands](paced_online.md) at the measured revision,
then run the checks below from the checkout containing the verifier.
Keep the manifest, original bytes and Julia console log together.
The verifier rejects incomplete and altered schedules. A new measurement
will have different timestamps and digests.

```sh
node examples/check_paced_online.js "$TRACE" > results.jsonl
python -B examples/test_verify_paced.py
python -B examples/verify_paced.py "$TRACE" --compare results.jsonl --table case-summary.csv
```

The optional `--table` path must be new. GC increments appear only on
the block and publication rows, once per case for each event family.
The raw timestamps establish event ordering and the measured latencies.
Only the Julia checks establish numerical agreement with its reference.

## Windows host at `269c419`

Evidence: **implemented**. One session on this computer under load. Node and Python agreed on every summary field.

Single deliveries produced 3,277 past-target publications. In bursts
of 32 the count was 3,268. Both included a run of 19. The longest
response streak was 371 pushes for singles and 832 for bursts.

Revision `269c419b69db5af6d3455169d3d0f160c8dad704`, started 2026-12-15 22:00:44 UTC.
Concurrent development included Julia, Python and Node workloads.
The preflight CPU reading was 100%, with about 1.9 GiB of physical
memory free. These were point readings, not a continuous load trace.
The instrumented Julia process took 3,007.34 s overall.
All 30 scheduled cases passed Julia's allocation-pass equivalence and
dense-reference checks. The Node and Python implementations independently
replayed the same 30 SHA-256-bound raw CSVs and agreed on every summary
field. Each mode contains 1,482,880 pushes and 46,340 publications.

### Strict threshold crossings

Evidence: **implemented**. Counts for this computer and session only. Every event class exceeded its limit at least once.

Totals sum events over the five repeats and all lengths per delivery mode.
Runs reset at each case. The median range and highest p99 are extrema of
15 **per-case** quantiles. The worst is the largest individual observation.
Times are milliseconds. Use the [full table](results/paced-269c419.csv)
for each p50, p95, p99, worst, longest run, limit, count and the two
observed GC totals per case in nanoseconds.

| B | Event | Count | Over | Longest | Median range | Highest p99 | Worst |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Delivery queue | 1,482,880 | 195,573 | 371 | 0.0000–0.0000 | 33.1422 | 370.3317 |
| 1 | Age, BP | 1,482,880 | 196,876 | 371 | 0.0032–0.0058 | 33.1426 | 370.3375 |
| 1 | Age, P | 1,482,880 | 196,876 | 371 | 0.0032–0.0058 | 33.1426 | 370.3375 |
| 1 | Response | 1,482,880 | 196,876 | 371 | 0.0032–0.0058 | 33.1426 | 370.3375 |
| 1 | Delivery block | 1,482,880 | 196,876 | 371 | 0.0032–0.0058 | 33.1426 | 370.3375 |
| 1 | Snapshot queue | 46,340 | 6,137 | 19 | 0.0028–0.0069 | 27.1021 | 339.3501 |
| 1 | Publication | 46,340 | 6,805 | 19 | 0.0651–0.0985 | 28.1075 | 371.3314 |
| 1 | Publication, 3P | 46,340 | 3,277 | 19 | 0.0651–0.0985 | 28.1075 | 371.3314 |
| 32 | Delivery queue | 46,340 | 5,875 | 25 | 0.0000–0.0000 | 45.0860 | 547.9617 |
| 32 | Age, BP | 1,482,880 | 35,605 | 548 | 15.9280–18.3190 | 65.7839 | 578.9650 |
| 32 | Age, P | 1,482,880 | 1,442,580 | 863 | 15.9280–18.3190 | 65.7839 | 578.9650 |
| 32 | Response | 1,482,880 | 191,689 | 832 | 0.0131–0.0205 | 45.0959 | 547.9761 |
| 32 | Delivery block | 46,340 | 6,040 | 26 | 0.0180–0.0275 | 45.1022 | 547.9761 |
| 32 | Snapshot queue | 46,340 | 5,853 | 23 | 0.0004–0.0010 | 37.4100 | 531.9762 |
| 32 | Publication | 46,340 | 6,500 | 23 | 0.0658–0.1195 | 37.5374 | 563.9610 |
| 32 | Publication, 3P | 46,340 | 3,268 | 19 | 0.0658–0.1195 | 37.5374 | 563.9610 |

Age at P isolates the cost of waiting for a full block. It is the same
age vector tested against a different limit. A past-target forecast is
a publication strictly later than three periods after its origin.

| B | Length | Responses over P | Responses | Publications over P | Past target | Publications |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,048 | 1,164 | 9,600 | 46 | 24 | 300 |
| 1 | 32,768 | 16,454 | 163,200 | 601 | 229 | 5,100 |
| 1 | 262,144 | 179,258 | 1,310,080 | 6,158 | 3,024 | 40,940 |
| 32 | 2,048 | 880 | 9,600 | 42 | 16 | 300 |
| 32 | 32,768 | 23,707 | 163,200 | 830 | 444 | 5,100 |
| 32 | 262,144 | 167,102 | 1,310,080 | 5,628 | 2,808 | 40,940 |

Recorded GC increments were 0 ns during single deliveries
and 652,703,700 ns during their publications. The corresponding
burst totals were 0 ns and 1,079,178,100 ns.
These increments cannot attribute a stall to a specific cause.

| Retained artifact | SHA-256 |
|---|---|
| Raw manifest | `eca91b3e9f8c6b11da86929ecdb755c3620b9596e752be57fdb80ab36c92a380` |
| Node and Python JSONL | `0b4c224840ee76202aba4eddf2021d428a442cc64a3257f02352b5d6ab22aaee` |

## Windows host at `e6b18c3`

Evidence: **implemented**. One session on this computer under load. It also missed both budgets.

The compensated update also missed both budgets. Publications passed
the target 2,565 times for single deliveries and 2,885 times for bursts.
Consecutive response misses reached 428 and 576 respectively. A
worst burst publication took 549.2043 ms from its due time. These
are observed tails under a changing shared load. Comparing counts
between revisions cannot isolate the cost of compensation.

Revision `e6b18c312ad4a23de19a96fa6518b05283fba599`, started 2026-12-15 22:57:40 UTC.
The load snapshot two seconds before the run reported 100% CPU use
and 4,100,400 KiB of free physical memory. Other Julia, Python and
Node processes were present. The Julia worker took 3,021.36 s.
All 30 scheduled cases passed Julia's allocation-pass equivalence and
dense-reference checks. The Node and Python implementations independently
replayed the same 30 SHA-256-bound raw CSVs and agreed on every summary
field. Each mode contains 1,482,880 pushes and 46,340 publications.

### Strict threshold crossings

Evidence: **implemented**. Counts for this computer and session only. Every event class exceeded its limit at least once.

Totals sum events over the five repeats and all lengths per delivery mode.
Runs reset at each case. The median range and highest p99 are extrema of
15 **per-case** quantiles. The worst is the largest individual observation.
Times are milliseconds. Use the [full table](results/paced-e6b18c3.csv)
for each p50, p95, p99, worst, longest run, limit, count and the two
observed GC totals per case in nanoseconds.

| B | Event | Count | Over | Longest | Median range | Highest p99 | Worst |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Delivery queue | 1,482,880 | 159,239 | 428 | 0.0000–0.0000 | 32.8868 | 427.6928 |
| 1 | Age, BP | 1,482,880 | 160,375 | 428 | 0.0025–0.0058 | 32.9414 | 427.6956 |
| 1 | Age, P | 1,482,880 | 160,375 | 428 | 0.0025–0.0058 | 32.9414 | 427.6956 |
| 1 | Response | 1,482,880 | 160,375 | 428 | 0.0025–0.0058 | 32.9414 | 427.6956 |
| 1 | Delivery block | 1,482,880 | 160,375 | 428 | 0.0025–0.0058 | 32.9414 | 427.6956 |
| 1 | Snapshot queue | 46,340 | 4,986 | 24 | 0.0027–0.0061 | 32.2009 | 396.7091 |
| 1 | Publication | 46,340 | 5,548 | 25 | 0.0579–0.0865 | 33.0189 | 428.6923 |
| 1 | Publication, 3P | 46,340 | 2,565 | 20 | 0.0579–0.0865 | 33.0189 | 428.6923 |
| 32 | Delivery queue | 46,340 | 5,744 | 18 | 0.0000–0.0000 | 60.5206 | 533.2051 |
| 32 | Age, BP | 1,482,880 | 27,177 | 533 | 15.0413–18.0139 | 73.4134 | 564.2091 |
| 32 | Age, P | 1,482,880 | 1,442,492 | 607 | 15.0413–18.0139 | 73.4134 | 564.2091 |
| 32 | Response | 1,482,880 | 188,682 | 576 | 0.0137–0.0251 | 60.5339 | 533.2205 |
| 32 | Delivery block | 46,340 | 5,952 | 18 | 0.0194–0.0283 | 60.5358 | 533.2205 |
| 32 | Snapshot queue | 46,340 | 5,782 | 23 | 0.0006–0.0135 | 56.2367 | 517.2206 |
| 32 | Publication | 46,340 | 6,458 | 23 | 0.0570–0.1437 | 64.6477 | 549.2043 |
| 32 | Publication, 3P | 46,340 | 2,885 | 18 | 0.0570–0.1437 | 64.6477 | 549.2043 |

Age at P isolates the cost of waiting for a full block. It is the same
age vector tested against a different limit. A past-target forecast is
a publication strictly later than three periods after its origin.

| B | Length | Responses over P | Responses | Publications over P | Past target | Publications |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,048 | 1,049 | 9,600 | 27 | 16 | 300 |
| 1 | 32,768 | 15,335 | 163,200 | 491 | 216 | 5,100 |
| 1 | 262,144 | 143,991 | 1,310,080 | 5,030 | 2,333 | 40,940 |
| 32 | 2,048 | 1,171 | 9,600 | 39 | 20 | 300 |
| 32 | 32,768 | 24,698 | 163,200 | 814 | 392 | 5,100 |
| 32 | 262,144 | 162,813 | 1,310,080 | 5,605 | 2,473 | 40,940 |

Recorded GC increments were 0 ns during single deliveries
and 724,070,700 ns during their publications. The corresponding
burst totals were 0 ns and 752,302,700 ns.
These increments cannot attribute a stall to a specific cause.

| Retained artifact | SHA-256 |
|---|---|
| Raw manifest | `717e21346e97ec5f2463d4de4012625d3d547bbb9f22e2e67bf12eb50bf0fc71` |
| Node and Python JSONL | `e6cffee79004935ce7473c327d24ec46d6515e94891e74e426698facf6f13256` |
