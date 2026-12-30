# Can a new design detect the departure behind a slow actuator? Protocol

Written on 23 December 2026, before any draw from the registered seeds. An
independent author then wrote the second program from this text and criticised
it. The wording below includes the corrections, also made before any draw. The
first version is commit `5250463`. Results go to
`docs/slow_actuator_results.md`. This file does not change after the hashes are
recorded.

## Question

The earlier test of a +0.2 quadratic departure behind an actuator with pole
0.98 used four windows of 1,500 samples and held each reference level for 12 or
15 samples. Its best score detected 126 of 512 cases (24.6%), with a changing
sensor. That result stands:
**no tested score reached 80% at that budget.** This study asks whether a new
design and test can detect the same departure. It changes several things at once,
including longer holds, six times as many samples, 199 independent reassignments in
place of 20 synchronised rotations, a larger pilot, and the block that weights the
transition where the sensor changes. It cannot say which of them matters.

Planning already suggests a high detection rate, so this is a confirmation with
fresh draws and two programs, not a search. While checking the second program its
author also probed this design on other seeds: 492 of 512 detections in the
stationary case, 512 of 512 in the changing case, and 73 of 128 at a true pole of
0.99.

A pass supports one statement about simulated panels that follow the law below,
for a tester who knows the applied actuator signal without error, every other
coefficient, and the plant law used to build the predictor, including the true
value 0.08 of the tested coefficient.
The test is one-sided and looks only for a positive departure. A pass says nothing
about physical equipment.

## Law

One window has samples t = 1 to 1,500 and starts with x[1] = u[0] = 0.

- Reference r[t]: samples 1 to 60 are independent standard normal values. Then
  five blocks follow: 61–300 with four holds of 60 samples and standard
  deviation 1, and 301–600, 601–900, 901–1200 and 1201–1500 with four holds of
  75 samples each and standard deviation 0.1.
- Sensor error e[t] = s[t] q[t], where q is a stationary Gaussian AR(1)
  sequence with coefficient 0.8 and unit variance. In the *stationary* case
  s = 0.4. In the *changing* case s = 0.4 up to t = 300 and 0.04 afterwards.
  "Noise 25% larger" multiplies s by 1.25.
- Command c[t] = clip(r[t] − 0.55 (x[t] + e[t])) to [−1, 1].
- Actuator u[t] = 0.98 u[t−1] + 0.02 c[t].
- Plant x[t+1] = 0.65 x[t] + 0.7 u[t] + 0.08 u[t]².

Windows are independent. Their acquisition cost in the field includes a reset,
which this study does not price.

## Test

All sums run over transitions t = 84 to 1,499. The candidate residual at the
truth is E[t] = e[t+1] − 0.65 e[t]. At the departure it is E[t] − 0.2 u[t]².
The simulated records are the same for both.

1. **Weights.** In each window and for each candidate residual, the weight is
   the inverse mean square of that residual over 84–300, 301–600, 601–900,
   901–1200 and 1201–1499. A mean square below 10⁻⁴ of the window's mean square
   is raised to that value.
2. **Predictor.** From an assignment alone, f[t] = 0.98 f[t−1] + 0.02 clip(r[t]).
   The noise-free loop gives v[t] = 0.98 v[t−1] + 0.02 clip(r[t] − 0.55 m[t]) and
   m[t+1] = 0.65 m[t] + 0.7 v[t] + 0.08 v[t]², all starting at zero. The predictor is
   z = b₀ + b₁ f² + b₂ v². Its three coefficients come from a separate pilot of
   512 windows per sensor case: weighted least squares of 0.2 u² on [1, f², v²],
   with the inverse of the known variance of E[t] as weights, solved by the
   normal equations. That variance is
   s[t+1]² + 0.65² s[t]² − 2 · 0.65 · 0.8 s[t] s[t+1].
3. **Score.** Over the K = 24 windows of a panel, S = −Σ w z R / √(Σ w z²), where
   R is the candidate residual.
4. **Decision.** Recompute z and S for 199 random reassignments. Each permutes the
   four held levels inside every block, independently in every block and window.
   The residual and its weights stay fixed. The rank of the actual assignment is
   one plus the number of reassignments with a score at least as large. Reject
   when the rank is 10 or lower. Under the assignment law this rejects a true
   candidate with probability at most 5%.

## Sample size

| Item | Value |
| --- | --- |
| Windows per panel | 24, or 36,000 samples |
| Panels per sensor case | 2,048, each scored at the truth and at the departure |
| Pilot | 512 windows per sensor case |

The pilot simulates the known law. It is not part of the 36,000 samples, and a
field user would need the same model.

An independent reviewer planned the panel size with separate seeds (7310xxx) and
100 or 200 reassignments. For the stationary case the planned power is 97.5%
[93.7, 99.0] with known weights and 98.3% [95.8, 99.4] with estimated ones. It is
85% to 89% when the noise is 25% larger, its correlation is 0.9 or the departure
is 0.15. The changing case was at least 94% with 16 windows in every condition
tried. That plan proposed 1,024 panels. This protocol doubles the number because
an exact 5% test would miss the first gate below by chance in 3.2% of runs per
sensor case at 1,024 panels, and in 0.02% at 2,048.

## Gates

Both sensor cases must pass both gates.

- **False rejections.** The 95% Wilson interval lies inside 2% to 8%. The test
  is exact by construction, so this gate checks the software and the draws. It is
  not evidence of robustness.
- **Detection.** The lower end of the 95% Wilson interval is at least 80%.

If either gate fails, the slow actuator stays unsupported at this budget too.

Five more rows describe sensitivity, without a gate, in the stationary case
with 512 panels each: true pole 0.97, true pole 0.99, noise 25% larger, noise
correlation 0.9, and a departure of +0.15. The test still assumes the values
above and reuses the stationary pilot. The truth rows of these cases are not
evidence of robustness either, because the pole, the noise scale and the departure
leave decisions at the truth unchanged. Planning gave 67.5% [61.3, 73.1] at pole
0.99, so a low rate is expected there.

## Stopping rule

Both programs must first agree in every column of counts and rank sums on the
software seed. Their file hashes are then recorded in this repository, and the
registered run starts once with fixed sample sizes. No interim look, no
extension, no replacement seeds and no second attempt.

- If a program crashes, debugging uses only the software seed. Completed cases
  stand. Each program may run an unfinished case once more, even if the other
  program has printed it.
- If the two programs disagree on a count, the error must be shown from this text
  or on the software seed. One correction is allowed in total, with the same seeds,
  and the original and corrected counts are both published. Otherwise that case
  fails for good.
- Every result is published, whatever it shows.

## Draws

Two programs, written separately, must produce the same count in every cell.
Both use these integer draws, with all arithmetic modulo 2⁶⁴:

    G(a): a = a + 0x9E3779B97F4A7C15
          a = (a xor (a >> 30)) * 0xBF58476D1CE4E5B9
          a = (a xor (a >> 27)) * 0x94D049BB133111EB
          return a xor (a >> 31)
    key(seed, panel, window, stream) = G(G(G(G(seed) xor panel) xor window) xor stream)
    draw(key, i) = G(key + i * 0x9E3779B97F4A7C15)
    uniform(key, i) = (floor(draw(key, i) / 2^11) + 0.5) / 2^53
    normal(key, i) = sqrt(-2 log(uniform(key, 2i-1))) * cos(2 pi uniform(key, 2i))

Panels and windows count from 1. The pilot is panel 0 with windows 1 to 512.

- **Stream 1, reference.** normal(1) to normal(60) are samples 1 to 60. normal(61)
  to normal(80) are the held levels in time order, before scaling by 1 or 0.1.
- **Stream 2, sensor.** q[1] = normal(1) and q[t] = 0.8 q[t−1] + 0.6 normal(t).
  With another correlation a, replace 0.8 by a and 0.6 by √(1 − a²).
- **Stream 3, reassignments.** For reassignment j = 1 to 199 and block b = 1 to 5,
  start from p = [0, 1, 2, 3]. For i = 3, 2, 1 take
  k = draw(key, 3 (5 (j−1) + b−1) + 4 − i) mod (i+1) and swap p[i] and p[k]. Hold
  number h then receives level p[h].

| Seed | Use |
| --- | --- |
| 20271301 | Pilot, stationary sensor |
| 20271302 | Pilot, changing sensor |
| 20271303 | Panels, stationary sensor |
| 20271304 | Panels, changing sensor |
| 20271305 to 20271309 | Sensitivity rows, in the order listed |
| 20271399 | Software checks only, never reported as evidence |

Evidence level of any result: **synthetic evidence**.
