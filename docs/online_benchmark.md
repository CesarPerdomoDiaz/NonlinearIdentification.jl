# Measuring online QR with delayed measurements

Run from the repository root in a fresh Julia process. The first optional
argument is a sample count, at least 256 and divisible by 32. The second
is a positive observation threshold in nanoseconds, defaulting to 1 ms.

Evidence: **implemented**. Timings of synthetic streams on one shared virtual machine. They cannot establish real-time performance.

```sh
julia --startup-file=no --project=. --threads=1 examples/online_benchmark.jl 262144 1000000
```

Record the revision, machine, operating system, Julia and BLAS details, power
mode and competing workloads. Repeat at least five times on the target machine.
Keep the per-run summaries. The largest observed service time is a sample
maximum. A hardware deadline requires separate end-to-end measurements.

## What is timed

Both cases use the same commands and correlated disturbances. The input gain
switches from 0.65 to −0.45 halfway through the run. The estimator gives
equal weight to all eligible rows, so its final coefficient averages across
regimes. This experiment measures numerical agreement with that objective.
For a separate forgetting-factor comparison see
[the delayed replay](../examples/delayed_online.jl).

- `delivery_ns` times all timestamped insertions for one delivery. Compare
  the burst tail with the time available when a block arrives. Dividing by 32
  gives a per-sample average that can hide an expensive burst.
- `snapshot_ns` includes the detached fit and three-step forecast every 32
  samples. Commands are current. At the first forecast, sample 144, label
  144 has arrived in the synchronous case and only labels through 128 have
  arrived in the block case. This dictionary uses inputs only.
- Each distribution contains nearest-rank percentiles and a maximum.
  Compilation warm-up, the first 128 observations and dense checks are
  excluded. Timer overhead, host preemption and garbage collection can
  contribute. Bytes allocated per sample and per snapshot come from a
  separate replay with identical predictions. Trace storage and reference
  calculations grow with record length.
- `over_budget` counts observations strictly above `budget_ns` for the
  corresponding kernel. One budget applies separately to a whole delivery
  and to a snapshot. These counts do not measure scheduling or combined
  deadline misses. Timing variability never causes a test failure.
- `retained_bytes.numeric` sums lag history, QR factors, scratch matrices
  and work rows. `retained_bytes.reachable` uses Julia's `Base.summarysize`
  on the estimator, including reachable metadata. It excludes the separate
  traces, dense matrices, snapshots and process overhead. Each replay checks
  both sizes after 128 samples and at the end. Neither figure measures peak
  memory. Object sizes can change across Julia versions.

## Acceptance checks

Evidence: **implemented**. The script compares snapshots with dense least squares and stops on errors above 1e-9.

With the default length expect 262,139 usable rows, 262,016 synchronous
deliveries or 8,188 bursts timed, and 8,188 snapshots per case. Check the
first, middle and last snapshots against dense least squares fitted only to
delivered labels, and all final coefficients against the full batch solution.
Absolute errors above 1e-9 abort the script. The short regression test also
perturbs an in-transit response and checks that it affects predictions only
after delivery.

For deployment, measure acquisition, transport, queuing and control work in
addition to the two kernels. Declare the end-to-end deadline and allowable
miss rate before testing. Repeat with the intended dictionary, sensor clocks,
dropouts and jitter. Synthetic in-order bursts alone cannot establish
real-time performance.

## Shared-host baseline, 15 December 2026

Evidence: **implemented**. Timings from one shared virtual machine with uncontrolled load. They support no hardware deadline.

The package source was based on `dd45a06b` with this benchmark revision.
It was a shared virtual machine with Linux
x86_64, Julia 1.10.14 and ILP64 OpenBLAS. Both Julia and OpenBLAS used
one thread. Host workload, preemption and power management were uncontrolled.
The 1 ms threshold was set before the timing runs as a diagnostic only.

Run the following in a fresh Julia process with the project active,
`--startup-file=no --threads=1` and `OPENBLAS_NUM_THREADS=1`. Repeats share
a process and use identical signals. Only the order of the two delivery
patterns alternates. These are repeated timing measurements of one
synthetic design.

```julia
include("examples/online_benchmark.jl")
for i in 1:5, n in (2048, 32768, 262144), block in (isodd(i) ? (1,32) : (32,1))
    r = OnlineBenchmark.bench(n,block; budget_ns=1_000_000)
    for (kernel,s) in (("delivery",r.delivery_ns),("snapshot",r.snapshot_ns))
        println(join((i,n,block,kernel,s.count,s.p50,s.p95,s.p99,s.worst,s.over_budget,
                      r.delivery_bytes_per_sample,r.bytes_per_snapshot,r.retained_bytes.numeric,
                      r.retained_bytes.reachable,maximum(r.forecast_errors),r.coefficient_error),","))
    end
end
```

Across all 30 cases the retained estimator occupied 536 numeric bytes and
2,484 reachable bytes both after warm-up and at completion. Snapshots
allocated 44,368 bytes each. The errors below are maxima across both
delivery patterns and all five repeats at the three forecast probes and
over the four final coefficients.

| Samples | Allocated bytes per sample | Forecast error | Coefficient error |
|---:|---:|---:|---:|
| 2,048 | 124.80 | 1.10e−15 | 8.05e−16 |
| 32,768 | 127.81 | 4.05e−15 | 4.41e−15 |
| 262,144 | 127.98 | 5.26e−15 | 9.40e−15 |

For 262,144 samples, each percentile column is the median of the five
run-level percentiles. The maximum spans all five runs. Counts pool all
observations and retain the individual exceedance counts in run order.

| Block | Kernel | p50 µs | p95 µs | p99 µs | Maximum ms | Above 1 ms | Counts per run |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Delivery | 0.521 | 0.711 | 0.931 | 1.440 | 1 / 1,310,080 | 0, 0, 0, 1, 0 |
| 1 | Snapshot | 13.059 | 16.815 | 48.201 | 128.864 | 42 / 40,940 | 9, 8, 9, 8, 8 |
| 32 | Delivery | 16.634 | 19.058 | 50.585 | 2.944 | 1 / 40,940 | 0, 1, 0, 0, 0 |
| 32 | Snapshot | 13.139 | 17.436 | 50.134 | 126.883 | 49 / 40,940 | 10, 10, 9, 9, 11 |

No observations crossed 1 ms in the 2,048-sample series. At 32,768
samples there were ten snapshot exceedances and one burst exceedance.
A separate 262,144-sample command-line check saw a 130.234 ms snapshot.
Low p99 service times therefore hide long pauses. To investigate, profile
allocations in snapshot fitting and forecasting separately, then repeat
on dedicated hardware with scheduling and garbage collection traces before
assigning causes.

## Reusing the triangular factor

Evidence: **implemented**. One dictionary, Julia version and host. The worst observed latency increased, and no causal timing improvement follows.

A warmed component check at sample 1,024 attributed 43,312 of the
44,368 allocated bytes to fitting. The full unregularized automatic
least-squares fit can reuse the existing triangular block after the
same rank and conditioning checks. Subsets, explicit pivoted QR,
ridge, rank-deficient and ill-conditioned cases retain the general
solver. The triangular method does not overwrite the live factor.

Three warmed measurements allocated 6,224 bytes per automatic fit
versus 43,312 for forced pivoted QR. Repeating the 30-case protocol
above gave 7,280 bytes per snapshot (83.6% lower), identical retained
sizes and maximum forecast and coefficient differences from dense
references of 5.26e-15 and 9.40e-15. These amounts apply to this
dictionary, Julia version and host. The 1 ms checks are descriptive.

| Block | Kernel | p50 µs | p95 µs | p99 µs | Maximum ms | Above 1 ms | Counts per run |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Delivery | 0.551 | 0.731 | 0.941 | 17.206 | 8 / 1,310,080 | 1, 5, 1, 1, 0 |
| 1 | Snapshot | 9.594 | 12.348 | 43.304 | 132.248 | 8 / 40,940 | 2, 2, 1, 1, 2 |
| 32 | Delivery | 17.415 | 19.559 | 50.705 | 137.890 | 5 / 40,940 | 2, 1, 1, 0, 1 |
| 32 | Snapshot | 9.494 | 11.777 | 35.091 | 141.241 | 5 / 40,940 | 1, 1, 0, 2, 1 |

The shorter series had two snapshot overruns at 32,768 and none at
2,048. Competing work varied across runs. In particular the worst
observed latency increased. Do not infer a deadline guarantee or a
causal timing improvement from these host measurements.
