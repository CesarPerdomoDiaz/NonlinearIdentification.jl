# How it works

This page explains the ideas behind the package. You need least squares, and nothing about control theory.

## An equation with memory

Press the accelerator of a car, and the speed does not jump. It depends on the speed a moment ago *and* on the pedal. A model of such a process therefore looks back:

```math
y_k = 0.9\, y_{k-1} + 2\, u_{k-1} - 0.05\, y_{k-1}^2 + e_k
```

Here ``y_k`` is the output at sample ``k``, ``u_k`` the input, and ``e_k`` everything that the equation misses. Such an equation is called **NARX**: nonlinear, autoregressive
(it uses its own past), with an exogenous input. The number of samples that a term looks back is its **lag**.

The equation bends with the signals, through squares, products or any function. But it is a plain sum in the unknown *coefficients*, and that makes the fit easy.

## The fit

Write one row for every sample, with the value of each term:

```math
\begin{pmatrix} y_2 \\ y_3 \\ \vdots \end{pmatrix} \approx
\begin{pmatrix} y_1 & u_1 & y_1^2 \\ y_2 & u_2 & y_2^2 \\ \vdots & \vdots & \vdots \end{pmatrix}
\begin{pmatrix} a \\ b \\ c \end{pmatrix}
```

Least squares finds the coefficients, without a first guess and without tuning. If no term is a copy of others, there is exactly one solution.

## The choice of terms

Two lags of one input and one output, with all products up to degree two, already make 15 terms. With all of them, the model fits the noise too, and its free run may explode. Forward
selection (**FROLS**) begins with an empty equation. For every candidate it asks how much of the remaining error it can explain that the chosen terms cannot, adds the best one, and
starts again ([Chen, Billings and Luo, 1989](https://doi.org/10.1080/00207178908953472)). The search is fast but greedy: two similar terms can swap places if the data change a little.

## Two ways to be tested

Give the model the measured output of the last sample, and ask for the next one. That is **one step ahead**, and it is easy, since little changes in a tenth of a second. Now give it
the first two readings and then only the input. It has to live on its own output, and errors can add up. That is a **free run**.

```@example basics
using NonlinearIdentification, Random, Plots

function tank(seed; n=300)
    rng = Xoshiro(seed)
    u = repeat(rand(rng, n ÷ 15), inner=15)
    y = zeros(n)
    for k in 2:n
        y[k] = y[k-1] + 0.3u[k-1] - 0.2sqrt(max(y[k-1], 0))      # a full tank empties faster
    end
    Experiment(y + 0.01randn(rng, n), u, 1.0; id="run $seed", ynames="level")
end
train, test = tank(1), tank(2)
model = fit(NARX(ylags=1:1, ulags=1:1), train)      # a linear model, which cannot be right

plot(simulate(model, test), test; label=["measured" "free run"], size=(760, 260))
plot!(predict(model, test), test; label=["" "1 step ahead"], seriescolor=[:gray60 2])
```

One step ahead the wrong model looks perfect. The free run shows that it is wrong. Which test is the right one depends on what you want to do with the model.

## What the data can teach

A valve that was always half open tells nothing about full flow. If the input took only two values, the data cannot tell `u` from `u²`. No method can recover what was not
in the experiment. Good recordings move every input often, irregularly and over the whole range that you care about. [`design_report`](@ref) shows what is missing.

## Why noise is a trap

Ordinary least squares assumes that the terms are known exactly and only the left side is noisy. Here the terms contain the *measured* past. If the sensor is noisy, the coefficients are wrong, those of the past outputs usually
too small, and more data does not help. The error of the last sample also sits in the next equation, so it can be used as a term, `E(1)`. Extended least squares
(**ELS**) estimates the model and these errors together. [Correct for a noisy sensor](@ref) shows it.

## Why the test run is sacred

Try enough equations, and one of them fits any recording by chance. The error on the data that chose the model is therefore always too good. An honest number needs a recording that no
choice has seen, neither the fit nor the lags, the terms, the units nor "just a quick look". Once you have used it, it is an ordinary recording.

## Further reading

- S. A. Billings, *Nonlinear System Identification: NARMAX Methods in the Time, Frequency, and Spatio-Temporal Domains*, Wiley, 2013. The book on this family of methods.
- J. Schoukens and L. Ljung, [Nonlinear System Identification: A User-Oriented Road Map](https://arxiv.org/abs/1902.00683), 2019. Which kind of model for which question.
- U. Forssell and L. Ljung, [Closed-loop identification revisited](https://doi.org/10.1016/S0005-1098(99)00022-9), 1999. Recordings under a controller.

!!! details "How well is this tested? (synthetic evidence)"
    The tank is simulated. The rest of the page explains ideas and reports no result.
