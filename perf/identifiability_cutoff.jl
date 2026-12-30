# Does the cutoff behind `:unidentified` bound the error of the singular values?
# julia --project=. perf/identifiability_cutoff.jl
# Synthetic records, nine laws, both objectives, short and long records, three
# units of the last parameter, Float32 and Float64 data, two seeds. Reference
# derivatives are central differences of step 1e-30 in 256-bit arithmetic.
using LinearAlgebra, NonlinearIdentification, Printf, Random, Statistics

const LAWS = [
    ("linear", (p,y,u)->p[1]*y + p[2]*u, [0.7,1.0]),
    ("tanh", (p,y,u)->p[1]*y + p[2]*tanh(p[3]*u), [0.6,1.2,0.9]),
    ("slow pole", (p,y,u)->p[1]*y + p[2]*tanh(p[3]*u), [0.995,0.05,0.9]),
    ("offset", (p,y,u)->p[1]*y + p[2]*u + p[3], [0.9,0.3,100.0]),
    ("time constant", (p,y,u)->(a = exp(-1/p[1]); a*y + (1-a)*(p[2]*u + p[3]*u^2)), [4.0,2.0,0.3]),
    ("small signal", (p,y,u)->p[1]*y + p[2]*tanh(p[3]*u/300), [0.6,1.2,0.9]),
    ("hyperbolic", (p,y,u)->p[1]*y + p[2]*abs(u)/(p[3] + abs(u)), [0.5,1.0,0.4]),
    ("product", (p,y,u)->p[1]*y + p[2]*p[3]*u, [0.6,1.0,2.0]),
    ("sum", (p,y,u)->p[1]*y + (p[2]+p[3])*u, [0.6,0.4,3e-4])]

function reference(law, d, p, units, objective)
    Y, U, q = big.(vec(d.y)), big.(vec(d.u)), big.(p)
    function path(q)
        z = zeros(BigFloat, length(d))
        past = Y[1]
        for k in 2:length(d)
            z[k] = law(q, past, U[k-1])
            past = objective === :simulation ? z[k] : Y[k]
        end
        z[2:end]
    end
    J = map(eachindex(q)) do j
        h = zeros(BigFloat, length(q))
        h[j] = max(abs(q[j]), big(units[j])*1e-6)*big(1e-30)
        c = Float64.((path(q+h) - path(q-h)) ./ 2h[j])
        iszero(c) ? c : c/norm(c)
    end
    svdvals(reduce(hcat, J))
end

function study()
    ratios = Float64[]
    println("law, fits, smallest exact value, cutoff, warnings")
    for (i,(name,law,truth)) in enumerate(LAWS)
        smallest, cutoffs, seen = Float64[], Float64[], Dict{Vector{Symbol},Int}()
        for objective in (:prediction,:simulation), n in (60,3000), unit in (1.0,1e-9,1e7),
            T in (Float64,Float32), seed in 1:2
            rng = Xoshiro(1000i + 10seed + (n > 60))
            u, y = 1.2 .* randn(rng,n), zeros(n)
            name == "offset" && (y[1] = 1000.0)
            for k in 2:n
                y[k] = law(truth, y[k-1], u[k-1]) + 0.02randn(rng)
            end
            units = [ones(length(truth)-1); unit]
            f(p,y,u) = law(ntuple(j -> p[j]/units[j], length(p)), y, u)
            d = Experiment(T.(y), T.(u), 1.0)
            r = fitmap(ParametricMap(:law,f,[Y(1),U(1)]), d, 1.1 .* truth .* units; objective)
            a = r.identifiability
            exact = reference(f, d, r.parameters, units, objective)
            push!(ratios, maximum(abs, a.singular_values - exact)/a.cutoff)
            push!(smallest, last(exact))
            push!(cutoffs, a.cutoff)
            seen[r.warnings] = get(seen, r.warnings, 0) + 1
        end
        @printf("%-13s %d  %.1e to %.1e  %.1e to %.1e  %s\n", name, length(smallest),
                extrema(smallest)..., extrema(cutoffs)..., join(("$k: $v" for (k,v) in seen), ", "))
    end
    @printf("%d fits. Largest error / cutoff %.3f, median %.3f, above one: %d\n",
            length(ratios), maximum(ratios), median(ratios), count(>(1), ratios))
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && study()
