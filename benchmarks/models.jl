using LinearAlgebra
const LIMIT = 1e12
const BUDGETS = (4,8)
const STANDARD_MODELS = ("mean","arx","fir12","polynomial","selected_prediction",
                         "selected_simulation","domain")
const DOMAIN = Dict(
    "silverbox" => "ARX(2,2) and cubic feedback y[k-1]^3",
    "tanks" => "ARX(2,6) with quadratic level and level-input interaction",
    "emps" => "ARX(2,2) and cubic products of the two lagged positions",
    "wiener_hammerstein" => "FIR(32) with intercept",
    "mirror" => "MIMO FIR(24) with intercept")
avg(v) = sum(v)/length(v)

function dictionary(s,kind)
    c = s == "mirror" ? 3 : 1
    kind=="mean" && return Term[constant()]
    nu = kind=="fir12" ? 12 : kind=="domain" ?
         get(Dict("mirror"=>24,"wiener_hammerstein"=>32,"tanks"=>6),s,2) : 2
    inputs = Term[U(l,j) for l in 1:nu for j in 1:c]
    nu>=12 && return vcat(Term[constant()],inputs)
    out = Term[Y(l,j) for l in 1:2 for j in 1:c]
    terms = vcat(Term[constant()],out,inputs)
    if kind=="domain"
        if s=="silverbox"
            push!(terms,Y(1)^3)
        elseif s=="tanks"
            append!(terms,Term[Y(1)^2,Y(1)*U(1)])
        elseif s=="emps"
            append!(terms,Term[Y(1)^3,Y(1)^2*Y(2),Y(1)*Y(2)^2,Y(2)^3])
        end
    elseif kind!="arx"
        # Mirror keeps all linear couplings but limits quadratic products to lag 1.
        vars = c==1 ? terms[2:end] : vcat(out[1:c],inputs[1:c])
        append!(terms,Term[vars[i]*vars[j] for i in eachindex(vars) for j in i:length(vars)])
    end
    terms
end

function fitkind(s,kind,train,budget=0)
    n = RULES[s].n
    spec = NARX(dictionary(s,kind); warmup=n)
    if kind=="compressed"
        return compressedfit(spec,train,n,budget)
    end
    solver = budget==0 ? LeastSquares() : FROLS(max_terms=budget)
    fit(spec,train,solver)
end

function validation(s,train)
    fitset,holdout = folds(train)
    scores = map(BUDGETS) do budget
        timed = @timed fitkind(s,"selected",fitset,budget)
        m = timed.value
        loss(f) = avg([z.rmse for d in holdout for z in metrics(f(d),d)])
        pred = loss(d -> predict(m,d; limit=LIMIT))
        sim = loss(d -> simulate(m,d.u; history=prefix(d,RULES[s].n), limit=LIMIT))
        (; budget,pred,sim,seconds=timed.time,bytes=timed.bytes)
    end
    # Ties choose the smaller budget. A completely failed sweep remains visible.
    pred = scores[argmin([r.pred for r in scores])]
    sim = scores[argmin([r.sim for r in scores])]
    (scores,Dict("selected_prediction"=>pred.budget,"selected_simulation"=>sim.budget))
end

function blind_simulation(m,d,n)
    simulate(m,d.u; history=prefix(d,n),limit=LIMIT)
end

function checkpoison(m,records,n)
    state = deepcopy([q.coefficients for q in m.equations])
    before = blind_simulation(m,first(records),n)
    for d in records
        a = blind_simulation(m,d,n)
        poisoned = copy(d.y)
        poisoned[:,n+1:end] .= 1e20
        altered = Experiment(poisoned,d.u,d.Ts; id=d.id,yunits=d.yunits)
        b = blind_simulation(m,altered,n)
        @assert isequal(a.values,b.values) && a.status==b.status && a.first_invalid==b.first_invalid
    end
    # An unrelated call with another prefix must leave the first record unchanged.
    d = last(records)
    perturbed = copy(d.y)
    perturbed[:,n] .+= 1.0
    blind_simulation(m,Experiment(perturbed,d.u,d.Ts; id="perturbed",yunits=d.yunits),n)
    @assert isequal(before.values,blind_simulation(m,first(records),n).values)
    @assert state == [q.coefficients for q in m.equations]
end

