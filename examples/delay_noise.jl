# How often does a delay search find the true delay if the noise is in the sensor? Run from the package root with
#   julia --project=. examples/delay_noise.jl 160 40       the table of docs/src/delays.md, about one and a half hours
#   julia --project=. examples/delay_noise.jl              the first 40 repeats, from which the advice was drawn
#   julia --project=. examples/delay_noise.jl 160 40 7 8   the last two cases only
# The arguments are the number of repeats, the seed before the first one and the numbers of the cases.
# Synthetic. A slow process, x[k+1] = 0.95x[k] + 0.5u[k-4], so the delay is five samples. Six runs of
# 400 to 900 samples per repeat, and one candidate for each delay from one to eight.
module DelayNoise
using NonlinearIdentification, Random, Printf

const DELAY = 5
const CASES = (
    "noise in the equation, loop"      => (; equation=0.25),
    "sensor noise 0.1, loop"           => (; sensor=0.1),
    "sensor noise 0.25, loop"          => (; sensor=0.25),
    "sensor noise 0.5, loop"           => (; sensor=0.5),
    "sensor noise 0.5, no feedback"    => (; sensor=0.5, loop=false),
    "sensor noise 0.05, slow load"     => (; sensor=0.05, load=0.1, walk=0.004),
    "sensor noise 0.25, slow valve"    => (; sensor=0.25, valve=0.6),
    "sensor noise 0.25, slow sensor"   => (; sensor=0.25, probe=0.7),
)

# A PI controller follows a setpoint that jumps every 60 samples. Without the loop the
# command itself jumps. `load` is an unlogged offset per run, and `walk` lets it drift. `valve`
# and `probe` are the poles of a second, faster lag, before or behind the process.
function record(rng, id, n; equation=0.02, sensor=0.0, loop=true, load=0.0, walk=0.0, valve=0.0, probe=0.0)
    y, u = zeros(n), zeros(n)
    x, integral, setpoint, w = 0.0, 0.0, 0.0, load*randn(rng)
    opening = reading = 0.0
    for k in 1:n
        (k-1)%60 == 0 && (setpoint = 10*(2rand(rng)-1))
        reading = probe*reading+(1-probe)*x
        y[k] = reading+sensor*randn(rng)
        integral += 0.004*(setpoint-y[k])
        u[k] = loop ? 0.12*(setpoint-y[k])+integral : 0.1setpoint
        w += walk*randn(rng)
        opening = valve*opening+(1-valve)*(k >= DELAY ? u[k-DELAY+1] : 0.0)
        x = 0.95x+0.5opening+w+equation*randn(rng)
    end
    Experiment(y, u, 1.0; id)
end
records(seed; case...) = (rng = Xoshiro(15_000_000+seed); [record(rng,"run-$i",rand(rng,400:900); case...) for i in 1:6])

least_squares(d) = (NARX([constant(),Y(1),U(d)]), LeastSquares())
extended(d) = (NARX([constant(),Y(1),U(d),E(1)]), ELS())
two_lags(d) = (NARX([constant(),Y(1),Y(2),U(d),E(1),E(2)]), ELS())
const SEARCHES = (
    "least squares, free run" => (least_squares,:simulation),
    "least squares, one step" => (least_squares,:prediction),
    "ELS, free run"           => (extended,:simulation),
    "ELS, one step"           => (extended,:prediction),
    "ELS of order 2, one step" => (two_lags,:prediction),
)

# The delay that a search names, whether all six folds agree on it, and whether the
# one-step residuals of the refitted winner are correlated at lag one.
function search(trials, candidate, objective)
    cv = tune(candidate.(1:8), trials; objective, refit=true)
    (isnothing(cv.best) || isnothing(cv.model)) && return (delay=0, agree=false, correlated=true)
    winners = [argmin([h.folds[j].loss for h in cv.history]) for j in 1:6]
    beyond = count(trials) do d
        r = only(diagnostics(predict(cv.model,d),d; maxlag=1))
        abs(r.acf[2]) > r.band[2]
    end
    (delay=cv.best, agree=all(==(cv.best),winners), correlated=beyond >= 4)
end

function main(repeats=40, first_seed=0, cases...)
    println("Right delay in $repeats repeats | wrong with all six folds agreeing | wrong with uncorrelated residuals")
    for (name,case) in (isempty(cases) ? CASES : CASES[collect(cases)])
        found = [search(records(first_seed+s; case...),candidate,objective) for s in 1:repeats, (_,(candidate,objective)) in SEARCHES]
        println(name)
        for (j,(label,_)) in enumerate(SEARCHES)
            r = view(found,:,j)
            @printf("  %-24s %4d | %4d | %4d\n",label,count(x -> x.delay == DELAY,r),
                    count(x -> x.delay != DELAY && x.agree,r),count(x -> x.delay != DELAY && !x.correlated,r))
        end
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    DelayNoise.main(parse.(Int,ARGS)...)
end
