# Fit your own law

Sometimes you know the form of the equation, and only some numbers inside it are missing: a gain, a threshold, a time constant. If they sit inside a
function, a sum of terms cannot find them. [`fitmap`](@ref) can.

## An actuator that saturates

```math
y_k = a\, y_{k-1} + b \tanh(c\, u_{k-2})
```

Write the law as a function. The parameters come first, then the signals:

```@example law
using NonlinearIdentification, Random, Plots

law(p, y, u) = p[1]*y + p[2]*tanh(p[3]*u)
spec = ParametricMap(:actuator, law, [Y(1), U(2)])      # y is Y(1), u is U(2)

function actuator(id, seed; n=400)
    rng = Xoshiro(seed)
    u = repeat(3 .* randn(rng, n ÷ 8), inner=8)
    y = zeros(n)
    for k in 3:n
        y[k] = law((0.4, 1.4, 1.1), y[k-1], u[k-2]) + 0.02randn(rng)
    end
    Experiment(y, u, 0.05; id)
end
train, test = actuator("train", 1), actuator("test", 2)

found = fitmap(spec, train, [0.2, 1.0, 0.8]; lower=[0, 0, 0], upper=[1, 5, 5])
```

The third argument is a first guess, and the bounds keep the search among sensible values. The result stands in for a model:

```@example law
plot(simulate(found, test), test)
```

```@setup law
@assert maximum(abs, found.parameters .- [0.4, 1.4, 1.1]) < 0.05 && isempty(found.warnings)
```

## Can the data determine the numbers?

A good fit does not mean that every number is known. Suppose the law only contains the product of two gains:

```@example law
product = ParametricMap(:product, (p, y, u) -> p[1]*y + p[2]*p[3]*u, [Y(1), U(1)])
unclear = fitmap(product, train, [0.1, 1.0, 1.0])
```

```@example law
unclear.identifiability.unidentified
```

Parameters 2 and 3 cannot be told apart. The numbers above depend on the first guess and mean nothing one by one. Fix one of them with equal bounds
(`lower=[-1, 1, -9]`, `upper=[1, 1, 9]`), or estimate the product as a single parameter. The same warning appears if the data never reach a threshold or
never leave the straight part of a curve.

## If it does not settle

- **Try other first guesses:** `fitmap(...; starts=10)` with finite bounds draws them for you.
- **Choose units** in which the parameters are not far from 1, or pass their usual size with `typical=[...]`.
- **Fit one step ahead first,** which is the default, and use the result as the first guess for `objective=:simulation`.
- Read `found.reason`. `:maxiter` means that the steps ran out, `:diverged` that the free run grew without limit.

## One step or free run?

`objective=:prediction` is right if the disturbance acts inside the process, `objective=:simulation` if the noise is only in the sensor. The wrong choice gives wrong
numbers without a warning. [Use recordings from a control loop](@ref) has a table.

[`refine`](@ref) does the same for an ordinary model: it keeps the terms and adjusts the coefficients until the free run fits best.

## Good to know

- `fitmap` works for one output.
- The search is local. It can stop in a valley that is not the deepest.
- Your function must give the same answer for the same numbers. It may return `NaN` or throw a `DomainError` where it is not defined.
- To load a saved law, hand over the function again: `load_model(path; registry=Dict(:actuator => law))`.

!!! details "Evidence: numerically verified"
    An independent solver with 256-bit numbers continued 28,235 converged fits of known laws. In 1,130 of them it found a lower loss. Without a warning the loss was at most 0.06 %
    above the lowest one found. The example on this page is simulated.
