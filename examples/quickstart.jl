# The example of the README, word for word. Run it from the package root with
#   julia --project=. examples/quickstart.jl
using NonlinearIdentification, Random

# A simulated motor with a propeller. Its drag grows with the square of the speed.
function motor(id, seed; n=400)
    rng = Xoshiro(seed)
    throttle = repeat(rand(rng, 0:0.1:1, n ÷ 10), inner=10)     # a new setting every second
    speed = zeros(n)                                            # in 1000 rpm
    for k in 2:n
        speed[k] = 0.9speed[k-1] + 2throttle[k-1] - 0.05speed[k-1]^2
    end
    Experiment(speed + 0.05randn(rng, n), throttle, 0.1; id, ynames="speed", unames="throttle")
end
train, test = motor("train", 1), motor("test", 2)

# Offer 15 terms: two lags of speed and throttle, their squares and products. Keep the best three.
library = NARX(ylags=1:2, ulags=1:2, basis=PolynomialBasis(2))
model = fit(library, train, FROLS(max_terms=3))
println(equation(model; sigdigits=3))

# A new run. After the first readings the equation sees the throttle and never again the speed.
alone = simulate(model, test.u; history=prefix(test, model.warmup))
println("typical error ", round(only(metrics(alone, test)).rmse; digits=2))
