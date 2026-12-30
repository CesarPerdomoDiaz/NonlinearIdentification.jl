# Only basis functions of supplied scalar regressors are exposed to the estimator.
speedoffset(v) = v - 18
oddterm(s,v) = v*s*abs(s)
const FUNCTIONS = Dict{Symbol,Function}(:vcenter=>speedoffset, :vss=>oddterm)
const REFERENCES = (:steering,:speed_steering,:arx2,:nonlinear_arx2,:fir10,
                    :speed_fir10,:selected_nfir)
const HORIZONS = (1,5,10,20,0) # 0 denotes simulation
const LIMIT = 1e6             # report runaway trajectories rather than clip
const SEED = 39587

function dictionary(family; delay=1, speedlag=0, guard=GUARD)
    s, v = U(delay,1), U(speedlag,2)
    centered = basis(:vcenter, speedoffset, v)
    curve(s) = basis(:vss, oddterm, s, v)
    if family == :steering
        terms, names = Term[constant(),s], ["1","s"]
    elseif family == :speed_steering
        terms, names = Term[v,v*s], ["v","v*s"]
    elseif family in (:arx2,:nonlinear_arx2)
        terms, names = Term[constant(),s,centered], ["1","s","v-18"]
        if family == :nonlinear_arx2
            append!(terms,Term[v*s,curve(s)])
            append!(names,["v*s","v*s*abs(s)"])
        end
        append!(terms, Term[Y(1),Y(2)])
        append!(names,["y1","y2"])
    elseif family in (:fir10,:speed_fir10,:selected_nfir,:bilinear8)
        terms, names = family == :fir10 ? (Term[constant(),centered], ["1","v-18"]) :
                                          (Term[v], ["v"])
        for d in 1:10
            a = U(d,1)
            if family != :fir10
                push!(terms,v*a)
                push!(names,"v*s$d")
            end
            if family == :selected_nfir
                push!(terms,curve(a))
                push!(names,"v*s$d*abs(s$d)")
            end
            if family != :speed_fir10
                push!(terms,a)
                push!(names,"s$d")
            end
        end
    elseif family == :persistence
        terms, names = Term[Y(1)], ["y1"]
    else
        error("unknown model family $family")
    end
    return NARX(terms; contemporaneous=speedlag==0 ? [2] : Int[], warmup=guard), names
end

function estimate(family, train; delay=1, budget=8, speedlag=0, guard=GUARD)
    spec, labels = dictionary(family; delay, speedlag, guard)
    if family == :persistence
        m = fitted(spec, train, [1.0])
    else
        method = family in (:selected_nfir,:bilinear8) ?
            FROLS(max_terms=budget,forced=[1,2]) : LeastSquares()
        m = fit(spec,train,method; weighting=:rows)
    end
    eq = m.equations[1]
    @assert eq.rank == length(eq.terms) || family == :persistence
    names = family == :persistence ? labels : labels[eq.selected]
    return (;m, names, delay)
end

# The simulation API receives only measured inputs and a bounded prefix.
roll(m, d) = simulate(m, d.u; history=prefix(d,m.warmup), limit=LIMIT)
avg(x) = sum(x)/length(x)
rms(x) = sqrt(sum(abs2,x)/length(x))
function loss(m, trials)
    err = Float64[]
    for d in trials
        p = roll(m,d)
        p.status == :ok || return Inf
        push!(err,rms(p.values[1,m.warmup+1:end] .- d.y[1,m.warmup+1:end]))
    end
    return avg(err)
end

function fitreferences(train)
    models = Dict{Symbol,NamedTuple}()
    attempts = NamedTuple[]
    for family in REFERENCES
        best = Inf
        delays = family in REFERENCES[1:4] ? (1:10) : (1:1)
        for delay in delays
            candidate = estimate(family, train; delay)
            score = loss(candidate.m,train)
            push!(attempts, (;family, delay, score))
            if score < best
                best = score
                models[family] = candidate
            end
        end
        isfinite(best) || error("all candidates diverged in training for $family")
    end
    return models, attempts
end

# No final or forward-validation observations are accepted by this function.
function comparators!(models, train, out)
    models[:persistence] = estimate(:persistence,train)
    models[:bilinear8] = estimate(:bilinear8,train)
    base = models[:nonlinear_arx2]
    refined = refine(base.m, train; objective=:simulation, maxiter=10, limit=LIMIT)
    models[:sim_narx] = merge(base, (m=refined.model,))
    open(joinpath(out,"refinement.csv"),"w") do io
        println(io,"iteration,simulation_loss,converged,termination")
        for r in refined.trace
            println(io,join((r.iteration,r.loss,refined.converged,refined.reason),','))
        end
    end
    # Evaluate support stability and tune a separate budget inside the first 40 cycles.
    # Earlier blocks do not change the predefined eight-term reference.
    budgets = [6,8,10]
    risks = zeros(length(budgets))
    open(joinpath(out,"early_blocks.csv"),"w") do io
        println(io,"fit_last,dev_first,dev_last,terms,rmse,condition,ordered_support")
        for n in (20,30), (i,budget) in enumerate(budgets)
            a = estimate(:selected_nfir,train[1:n]; budget)
            score = loss(a.m,train[n+1:n+10])
            risks[i] += score/2
            println(io,join((n,n+1,n+10,budget,score,a.m.equations[1].condition,join(a.names,"|")),','))
        end
    end
    budget = budgets[argmin(risks)]
    models[:tuned_nfir] = estimate(:selected_nfir,train; budget)
end

function checkpilot(models, train, dev, results)
    target = TOML.parsefile(joinpath(@__DIR__,"targets.toml"))
    @assert sum(length(d)-GUARD for d in train) == target["scored_train_rows"]
    @assert sum(length(d)-GUARD for d in dev) == target["scored_dev_rows"]
    differences = Float64[]
    function compare(x,y)
        @assert length(x) == length(y)
        Δ = maximum(abs.(x .- y))
        @assert Δ <= 1e-8 "pilot mismatch ($Δ)"
        push!(differences,Δ)
    end
    for family in REFERENCES
        a, t = models[family], target["models"][String(family)]
        @assert a.delay == get(t,"delay_samples",1)
        @assert a.names == t["features"]
        compare(a.m.equations[1].coefficients, t["coef"])
        if family == :selected_nfir
            compare([r.err for r in selectionpath(a.m) if !r.forced],t["err"])
        end
        compare([loss(a.m,train)],[t["train_mean_rmse"]])
        sims = [r.rmse for r in results if r.family == family && r.horizon == 0]
        ones = [r.rmse for r in results if r.family == family && r.horizon == 1]
        compare(sims,t["dev_by_cycle"])
        compare([avg(sims),avg(ones)],[t["dev_mean_rmse"],t["dev_one_step_rmse"]])
    end
    println("Seven reference fits and 105 cycle errors verified. Max absolute difference = ",
            maximum(differences))
    return maximum(differences)
end

function sensitivity(records,out)
    # Construct adjacent delayed columns separately inside each training cycle.
    X = reduce(vcat, [hcat([e.s[11-d:end-d] for d in 1:10]...) for e in records[1:40]])
    centered = X .- sum(X,dims=1) ./ size(X,1)
    condition = cond(X)
    writetable(joinpath(out,"collinearity.csv"),[
        (; lag=d,next_lag=d+1,correlation=dot(normalize(centered[:,d]),normalize(centered[:,d+1])),
           steering_matrix_condition=condition) for d in 1:9])

    open(joinpath(out,"sensitivity.csv"),"w") do io
        println(io,"variant,speed_lag,guard,mean_cycle_rmse,ordered_support")
        for (variant,lag) in ((:raw,0),(:raw,1),(:delayed_steering,0),(:smooth,0))
            data = [trial(e; variant) for e in records]
            a = estimate(:selected_nfir,data[1:40]; speedlag=lag,guard=11)
            score = loss(a.m,data[41:55])
            println(io,join((variant,lag,11,score,join(a.names,"|")),','))
        end
    end
end
