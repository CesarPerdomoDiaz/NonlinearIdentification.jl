# Which delay acts inside a nonlinear term? Run from the package root with
#   julia --project=. examples/delay_study.jl
# The data are synthetic and dimensionless. The command is fixed in advance.
module DelayStudy
using NonlinearIdentification, Random, Printf

const DELAYS = 1:6

# True law: response[k] = 0.5 y[k-1] + 0.8 u[k-3] + 0.32 y[k-1] u[k-3] + noise
function trial(i; constant_command=false)
    rng = Xoshiro(4100 + i)
    n = 170 + 3i
    u = constant_command ? fill(0.7, n) : 2 .* rand(rng, n) .- 1
    y = zeros(n)
    for k in 4:n
        y[k] = 0.50y[k-1] + 0.80u[k-3] + 0.32y[k-1]*u[k-3] + 0.01randn(rng)
    end
    Experiment(y, u, 0.1; id="trial-$i", ynames=:response, unames=:command,
               availability=:scheduled)
end

# One linear model with all delays, then one nonlinear model per delay.
linear() = (NARX([Y(1); [U(d) for d in DELAYS]]), LeastSquares())
nonlinear(d) = (NARX([Y(1), U(d), Y(1)*U(d)]), FROLS(max_terms=3))
const CANDIDATES = [linear(); nonlinear.(DELAYS)]
const LABELS = ["linear ARX"; ["delay $(round(0.1d; digits=1)) s" for d in DELAYS]]

# Trials recorded in the same session stay in the same fold.
search(trials) = tune(CANDIDATES, trials; groups=[:a,:a,:b,:b,:c,:c], objective=:simulation)

function study()
    development = trial.(1:6)
    cv = search(development)
    println("Mean simulation RMSE on held-out sessions")
    foreach((name, h) -> @printf("  %-11s %.6f\n", name, h.loss), LABELS, cv.history)
    println("Best: ", LABELS[cv.best], ", tied candidates: ", join(LABELS[cv.ties], ", "))

    # Refit the winner on all development trials. Only now use the new trial.
    winner = fit(cv.chosen[1], development, cv.chosen[2])
    baseline = fit(first(linear()), development, last(linear()))
    println(equation(winner))
    fresh = trial(7)
    rows = scorecard(["linear ARX" => baseline, "selected" => winner], fresh; horizons=(1, 5))
    println("\nNew trial, the same ", first(rows).n, " targets in every row")
    for r in rows
        what = r.evaluation === :simulation ? "free run" : "$(r.horizon)-step"
        @printf("  %-11s %-9s RMSE %.6f\n", r.model, what, r.rmse)
    end
    # One-step residuals should look random if no dynamics are missing.
    residuals = only(diagnostics(predict(winner, fresh), fresh; maxlag=3))
    @printf("  One-step residual autocorrelation at lags 1 to 3: %.2f, %.2f, %.2f\n", residuals.acf[2:4]...)

    # A constant command looks the same at every delay, so the losses tie.
    flat = search([trial(i; constant_command=true) for i in 1:6])
    println("\nConstant command, tied candidates: ", join(LABELS[flat.ties], ", "))
    return (; cv, winner, baseline, rows, residuals, flat)
end
end

abspath(PROGRAM_FILE) == @__FILE__() && DelayStudy.study()
