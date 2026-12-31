# Which training objective recovers the law under which disturbance?
# From the project root: julia --project=. examples/training_objectives.jl
# The linear loop is estimated twice: by the library on simulated records and,
# without records, by minimizing the expected loss from the loop's spectra.
using NonlinearIdentification, Printf, Random

const POLE, GAIN, NOISE = 0.7, 1.0, 0.5
const OBJECTIVES = (one=(;objective=:prediction), five=(;objective=:horizon,horizon=5),
                    free=(;objective=:simulation))
const DISTURBANCES = (equation="white equation noise", sensor="white sensor noise",
                      drift="slow sensor noise")

# x[k] = law(x[k-1]) + u[k-1] with noise inside the recursion or on the sensor,
# and the input u[k] = r[k] - feedback*y[k]. The slow noise has a pole of 0.8.
function record(law, kind, feedback, n, rng)
    x = drift = 0.0
    y, u = zeros(n), zeros(n)
    for k in 1:n
        e = NOISE*randn(rng)
        drift = 0.8drift + 0.6e
        x = law(x) + (k > 1 ? u[k-1] : 0.0) + (kind === :equation ? e : 0.0)
        y[k] = x + (kind === :sensor ? e : kind === :drift ? drift : 0.0)
        u[k] = randn(rng) - feedback*y[k]
    end
    Experiment(y, u, 1.0)
end

# Mean and Monte Carlo standard error of the coefficients for each objective.
function monte_carlo(law, terms, kind, feedback; runs=40, n=4000, case=1)
    records = [record(law, kind, feedback, n, Xoshiro(52000+1000case+i)) for i in 1:runs]
    map(OBJECTIVES) do options
        solutions = map(records) do d
            m = fit(NARX(terms), d)
            refine(m, d; options...)
        end
        p = stack([s.parameters for s in solutions])
        average = vec(sum(p; dims=2))/runs
        spread = sqrt.(vec(sum(abs2, p .- average; dims=2))/(runs-1))
        (; mean=average, error=spread/sqrt(runs), converged=count(s -> s.converged, solutions))
    end
end

# With G = z⁻¹/(1-0.7z⁻¹), y = G*u + d and u = r - F*y. The error y - Ĝ*u equals
# [(G-Ĝ)*r + (1+Ĝ*F)*d]/(1+G*F). An h-step forecast that restarts from the
# measured output filters this error by 1 - aʰz⁻ʰ, and a free run by one.
function expected_loss(a, b, kind, F, h)
    abs(a) < 1 || return Inf
    total = sum(range(0, 2pi; length=2049)[1:2048]) do w
        q = cis(-w)
        G, M = GAIN*q/(1-POLE*q), b*q/(1-a*q)
        D = NOISE * (kind === :equation ? 1/(1-POLE*q) : kind === :drift ? 0.6/(1-0.8q) : 1)
        abs2(1 - (isinf(h) ? 0 : (a*q)^Int(h))) *
            (abs2(G-M) + abs2((1+M*F)*D)) / abs2(1+G*F)
    end
    total/2048
end

# Compass search. The surface is smooth with two parameters.
function large_sample(kind, feedback, h)
    p, step = [POLE,GAIN], 0.1
    best = expected_loss(p..., kind, feedback, h)
    while step > 1e-6
        moved = false
        for move in ([1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,-1],[1,-1],[-1,1])
            q = p + step*move
            loss = expected_loss(q..., kind, feedback, h)
            loss < best && ((p, best, moved) = (q, loss, true))
        end
        moved || (step /= 2)
    end
    p
end

pair(p) = @sprintf("%.2f, %.2f", p...)

function objective_table(; runs=40, n=4000)
    println("Pole and gain, truth ", pair([POLE,GAIN]), ". ", runs, " records of ", n, " samples.")
    println("| Disturbance | Feedback | One step | Five steps | Free run |")
    println("|---|---|---:|---:|---:|")
    worst, failed, case = 0.0, 0, 0
    for (kind,label) in pairs(DISTURBANCES), feedback in (0.0,0.5)
        case += 1
        estimates = monte_carlo(x -> POLE*x, [Y(1),U(1)], kind, feedback; runs, n, case)
        println("| ", label, " | ", iszero(feedback) ? "no" : "yes", " | ",
                join((pair(e.mean) for e in estimates), " | "), " |")
        for (e,h) in zip(estimates,(1,5,Inf))
            limit = large_sample(kind, feedback, h)
            println("    large-sample value ", pair(limit), ", difference/standard error ",
                    round.((e.mean-limit) ./ e.error; digits=1), ", converged ", e.converged)
            worst = max(worst, maximum(abs, e.mean-limit))
            failed += runs - e.converged
        end
    end
    @printf("Largest distance from the large-sample value %.4f, unconverged fits %d\n\n", worst, failed)
    println("Saturating law x[k] = 0.9tanh(x[k-1]) + u[k-1], no feedback.")
    for kind in (:equation,:sensor)
        case += 1
        terms = [basis(:tanh,tanh,Y(1)),U(1)]
        for (name,e) in pairs(monte_carlo(x -> 0.9tanh(x), terms, kind, 0.0; runs, n, case))
            println(rpad(DISTURBANCES[kind],22), rpad(name,6), round.(e.mean;digits=3),
                    " standard errors ", round.(e.error;digits=4), " converged ", e.converged)
        end
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && objective_table()
