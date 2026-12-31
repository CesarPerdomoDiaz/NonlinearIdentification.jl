# Use recordings from a control loop

Many machines cannot run without their controller, so the recording was made in a loop: the controller sees the output and changes the input.
That makes identification harder, because the noise of the sensor also reaches the input.

## What goes wrong

```@example loop
using NonlinearIdentification, Random

function loop(seed; n=4000)      # x[k] = 0.7x[k-1] + u[k-1], controlled by u = r - y/2
    rng = Xoshiro(seed)
    r, x, y, u = randn(rng, n), zeros(n), zeros(n), zeros(n)
    for k in 1:n
        k > 1 && (x[k] = 0.7x[k-1] + u[k-1])
        y[k] = x[k] + 0.5randn(rng)            # a noisy sensor
        u[k] = r[k] - 0.5y[k]                  # the controller sees the noisy reading
    end
    Experiment(y, [u'; r'], 1.0; id="run $seed", unames=["input", "setpoint"])
end
d = loop(1)

fit(NARX([Y(1), U(1)]), d)
```

The true coefficients are 0.7 and 1. The first one is far off.

## Two ways out

**Model the noise.** With white noise in the sensor, `E(1)` and [`ELS`](@ref) work in a loop too:

```@example loop
fit(NARX([Y(1), U(1), E(1)]), d, ELS())
```

**Use the set point.** If somebody moved the set point independently of the noise, its past values tell which part of the input was *not* a reaction to noise. They
serve as instruments, and [`fitiv`](@ref) needs no model of the noise at all. The set point is input 2 here:

```@example loop
fitiv(NARX([Y(1), U(1)]), d; instruments=[U(1, 2), U(2, 2), U(3, 2)])
```

```@setup loop
@assert coef(fit(NARX([Y(1), U(1)]), d))[1] < 0.62
@assert abs(coef(fit(NARX([Y(1), U(1), E(1)]), d, ELS()))[1] - 0.7) < 0.03
@assert abs(coef(fitiv(NARX([Y(1), U(1)]), d; instruments=[U(1, 2), U(2, 2), U(3, 2)]))[1] - 0.7) < 0.05
```

You need at least as many instruments as coefficients. For a term like `U(1)^2` add the square of the set point too. `strength` tells how closely the
instruments follow the regressors, 1 being perfect, and `first_stage_F` also counts the samples. Below 10 the fit warns with `:weak_instruments`: the set point hardly moved the plant, and the coefficients can be far off. In simulations with a statistic below 2, the first coefficient was off by
more than 0.1 in over 160 of 200 fits. Above 10 they are right on average and can still scatter: with a statistic of 10 to 20, 42 % were off by more than 0.1. There are no standard errors, so fit several recordings and compare.

**No number can prove that an instrument is valid.** The set point must not react to the output in any way, also not through an operator who watches the
display.

## Which method for which disturbance?

Simulated for the loop above, with and without the controller. The numbers are the coefficients that each method approaches with more and more data. The truth is 0.70 and 1.00.

| Disturbance | Controller | Least squares | Free run (`refine`) |
|:--|:--|--:|--:|
| white, inside the process | no | **0.70, 1.00** | **0.70, 1.00** |
| white, inside the process | yes | **0.70, 1.00** | 0.63, 0.86 |
| white, in the sensor | no | 0.62, 1.00 | **0.70, 1.00** |
| white, in the sensor | yes | 0.57, 1.00 | **0.70, 1.00** |
| slow, in the sensor | no | 0.71, 1.00 | **0.70, 1.00** |
| slow, in the sensor | yes | 0.71, 1.00 | 0.64, 0.91 |

With slow noise and a controller neither is right. Use instruments there.

The table is for a *linear* equation. If the equation is curved, the free run is wrong for noise inside the process also without a controller: for ``x_k = 0.9\tanh(x_{k-1}) + u_{k-1}`` it gives 0.81 instead of 0.90. And do not use it for a plant that is
unstable by itself and only held by its controller. A free run from a stable start can then return a stable model, and it reports success.

## Practical advice

- **Record three signals:** the output, the input that really reached the plant (after all limits), and the set point.
- **Move the set point** often and irregularly while you record. A loop that only holds its value says little about the plant.
- **Hold back a run with other controller settings.** A model that only learned the habits of one controller fails there.
- **One step ahead can look perfect with wrong coefficients.** Judge by a run with another controller, not by the error.
- **A good replay does not prove that a new controller will be stable.** Designing one needs a plant model, margins and tests of its own.

!!! details "How well is this tested? (synthetic evidence)"
    One simulated linear loop. The table was computed from the spectra of the loop and agrees with 40 simulated records per row to within 0.003.
