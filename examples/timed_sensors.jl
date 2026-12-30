# Requires the optional Tables.jl package. Every run has its own clock.
module TimedSensors
using Tables, NonlinearIdentification, Random, LinearAlgebra

const Ts = 0.01
function recording(i;n=1200)
    rng = MersenneTwister(i)
    t = collect(0:n-1) .* Ts
    u = randn(rng,n)
    # The sensor acquires the forcing at t but delivers it asynchronously.
    # A packet is known at t only if it has arrived by t.
    arrival = t .+ (0.25 .+ 2 .* rand(rng,n)) .* Ts
    a = align_input(t,t,u;received_at=arrival,max_age=2.5Ts)
    @assert all(ismissing(j) || arrival[j] <= t[k]
                for (k,j) in enumerate(a.source))
    y = [0.;0.9 .* u[1:end-1] .+ 0.2 .* u[1:end-1].^2] + 0.05 .* randn(rng,n)
    # Match the deliberately invalid baseline to exactly the same rows.
    [(run=i,t=t[k],sensor=a.values[k],source=a.source[k],age=a.age[k],
      premature=ismissing(a.values[k]) ? missing : u[k],output=y[k]) for k in 1:n]
end

function study(;runs=8)
    table = reduce(vcat,recording.(1:runs))
    function evaluate(key)
        a = split_gaps(table,Ts;run=:run,time=:t,outputs=:output,inputs=key,
                       id="logger",yunits="V",uunits="N",min_samples=4)
        train = findall(!=(runs),a.groups)
        held = findall(==(runs),a.groups)
        choices = (constant=NARX([constant()]),linear=NARX([constant(),U(1)]),
                   quadratic=NARX([constant(),U(1),U(1)^2]))
        r = compare_direct(choices,a.records[train];horizon=1,preprocess=:standardize,
                           groups=a.groups[train],margin=0.005,blockrows=128)
        @assert length(r.history.linear.folds)==runs-1
        model = mktempdir() do dir
            file = joinpath(dir,"identified.toml")
            save_model(file,r.model)
            load_model(file)
        end
        # Pool squared errors on the original raw targets of the new run.
        targets = Int[]
        errors = Float64[]
        for i in held
            d = a.records[i]
            p = predict(model,d)
            @assert p.status === :ok && all(p.valid[2:end])
            @assert isequal(p.values,predict(r.model,d).values)
            append!(targets,a.ranges[i][2:end])
            append!(errors,p.values[1,2:end] .- d.y[1,2:end])
        end
        @assert !isempty(errors) && all(j -> table[j].run==runs,targets)
        (;targets,selected=r.chosen,fragments=length(a.records),
          dropped=length(a.dropped),rmse=norm(errors)/sqrt(length(errors)))
    end
    available = evaluate(:sensor)
    premature = evaluate(:premature)
    @assert available.targets == premature.targets
    @assert available.rmse > 0.7 && premature.rmse < 0.1
    println("Held-out run ",runs,", matched targets ",length(available.targets),
            ", all fragments ",available.fragments,", dropped rows ",available.dropped)
    println("Available on time ",available.selected," RMSE (V) ",available.rmse)
    println("Invalid early access ",premature.selected," RMSE (V) ",premature.rmse)
    (;available,premature)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    TimedSensors.BLAS.set_num_threads(1)
    TimedSensors.study()
end
