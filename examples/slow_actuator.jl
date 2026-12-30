# Registered study in docs/slow_actuator_protocol.md. Synthetic records only.
#   julia --startup-file=no --threads=4 examples/slow_actuator.jl check
#   julia --startup-file=no --threads=4 examples/slow_actuator.jl run
# `check` uses the software seed. `run` uses the registered seeds, once.
# examples/slow_actuator.py is the second program, written from the protocol alone.
module SlowActuator

const N = 1500
const FIRST, LAST = 84, 1499
const K = 24
const M = 199
const BLOCKS = ((61, 60, 1.0), (301, 75, 0.1), (601, 75, 0.1), (901, 75, 0.1), (1201, 75, 0.1))
const SCORED = ((84, 300), (301, 600), (601, 900), (901, 1200), (1201, 1499))
const GOLDEN = 0x9E3779B97F4A7C15

function mix(a::UInt64)
    a += GOLDEN
    a = (a ⊻ (a >> 30)) * 0xBF58476D1CE4E5B9
    a = (a ⊻ (a >> 27)) * 0x94D049BB133111EB
    a ⊻ (a >> 31)
end
key(seed, panel, window, stream) =
    mix(mix(mix(mix(UInt64(seed)) ⊻ UInt64(panel)) ⊻ UInt64(window)) ⊻ UInt64(stream))
draw(k, i) = mix(k + UInt64(i) * GOLDEN)
uniform(k, i) = (Float64(draw(k, i) >> 11) + 0.5) / 2.0^53
normal(k, i) = sqrt(-2log(uniform(k, 2i-1))) * cos(2pi * uniform(k, 2i))
unit(x) = clamp(x, -1.0, 1.0)

Base.@kwdef struct Law
    changing::Bool = false
    pole::Float64 = 0.98
    correlation::Float64 = 0.8
    noise::Float64 = 1.0
    departure::Float64 = 0.2
end

# Sensor scale at sample t of the declared law, without the sensitivity factor.
scale(law, t) = law.changing && t > 300 ? 0.04 : 0.4

struct Buffers
    level::Matrix{Float64}      # 20 held levels by assignment
    prefix::Vector{Float64}
    u::Vector{Float64}
    e::Vector{Float64}
    residual::Matrix{Float64}   # truth, departure
    weight::Matrix{Float64}
    f::Vector{Float64}
    v::Vector{Float64}
    m::Vector{Float64}
end
Buffers(lanes) = Buffers(zeros(lanes, 20), zeros(60), zeros(N), zeros(N), zeros(N, 2), zeros(N, 2),
                         zeros(lanes), zeros(lanes), zeros(lanes))

# Records under the actual assignment, both candidate residuals and their weights.
function acquire!(b, law, seed, panel, window)
    k = key(seed, panel, window, 1)
    for t in 1:60
        b.prefix[t] = normal(k, t)
    end
    for h in 1:20
        b.level[1, h] = normal(k, 60 + h) * BLOCKS[cld(h, 4)][3]
    end
    k = key(seed, panel, window, 2)
    a = law.correlation
    fresh = a == 0.8 ? 0.6 : sqrt(1 - a^2)
    q = 0.0
    for t in 1:N
        q = t == 1 ? normal(k, 1) : a*q + fresh*normal(k, t)
        b.e[t] = scale(law, t) * law.noise * q
    end
    x = u = 0.0
    for t in 1:N
        u = law.pole*u + (1 - law.pole)*unit(reference(b, 1, t) - 0.55*(x + b.e[t]))
        b.u[t] = u
        x = 0.65x + 0.7u + 0.08u^2
    end
    for t in FIRST:LAST
        E = b.e[t+1] - 0.65b.e[t]
        b.residual[t, 1] = E
        b.residual[t, 2] = E - law.departure*b.u[t]^2
    end
    for c in 1:2
        total = sum(abs2, view(b.residual, FIRST:LAST, c)) / (LAST - FIRST + 1)
        for (i, j) in SCORED
            square = sum(abs2, view(b.residual, i:j, c)) / (j - i + 1)
            b.weight[i:j, c] .= 1 / max(square, 1e-4total)
        end
    end
end

hold(t) = (c = findlast(s -> t >= s[1], BLOCKS); 4(c-1) + 1 + (t - BLOCKS[c][1]) ÷ BLOCKS[c][2])
const HOLD = [t <= 60 ? 0 : hold(t) for t in 1:N]
reference(b, lane, t) = t <= 60 ? b.prefix[t] : b.level[lane, HOLD[t]]

function reassign!(b, seed, panel, window)
    k = key(seed, panel, window, 3)
    for j in 1:size(b.level, 1)-1, c in 1:5
        p = (0, 1, 2, 3)
        for i in 3:-1:1
            s = Int(draw(k, 3(5(j-1) + c - 1) + 4 - i) % UInt64(i + 1))
            p = Base.setindex(Base.setindex(p, p[s+1], i+1), p[i+1], s+1)
        end
        for h in 0:3
            b.level[j+1, 4(c-1) + h + 1] = b.level[1, 4(c-1) + p[h+1] + 1]
        end
    end
end

# Advance the assignment-only filter and the noise-free loop one sample, all lanes.
function advance!(b, t)
    f, v, m = b.f, b.v, b.m
    if t <= 60
        r = b.prefix[t]
        @inbounds @simd for j in eachindex(f)
            f[j] = 0.98f[j] + 0.02unit(r)
            v[j] = 0.98v[j] + 0.02unit(r - 0.55m[j])
            m[j] = 0.65m[j] + 0.7v[j] + 0.08v[j]^2
        end
    else
        h = HOLD[t]
        level = b.level
        @inbounds @simd for j in eachindex(f)
            r = level[j, h]
            f[j] = 0.98f[j] + 0.02unit(r)
            v[j] = 0.98v[j] + 0.02unit(r - 0.55m[j])
            m[j] = 0.65m[j] + 0.7v[j] + 0.08v[j]^2
        end
    end
end
reset!(b) = (fill!(b.f, 0); fill!(b.v, 0); fill!(b.m, 0))

function pilot(law, seed; windows=512)
    b = Buffers(1)
    G, g = zeros(3, 3), zeros(3)
    for window in 1:windows
        acquire!(b, law, seed, 0, window)
        reset!(b)
        for t in 1:LAST
            advance!(b, t)
            t < FIRST && continue
            s, n = scale(law, t), scale(law, t+1)
            w = 1 / (n^2 + 0.65^2*s^2 - 2*0.65*0.8*s*n)
            row = (1.0, b.f[1]^2, b.v[1]^2)
            for i in 1:3
                g[i] += w * row[i] * 0.2b.u[t]^2
                for j in 1:3
                    G[i, j] += w * row[i] * row[j]
                end
            end
        end
    end
    G \ g
end

# Ranks of the actual assignment at the truth and at the departure.
function ranks(b, law, beta, seed, panel; windows=K)
    lanes = size(b.level, 1)
    top, bottom = zeros(lanes, 2), zeros(lanes, 2)
    for window in 1:windows
        acquire!(b, law, seed, panel, window)
        reassign!(b, seed, panel, window)
        reset!(b)
        for t in 1:LAST
            advance!(b, t)
            t < FIRST && continue
            for c in 1:2
                w, wr = b.weight[t, c], b.weight[t, c]*b.residual[t, c]
                f, v = b.f, b.v
                @inbounds @simd for j in 1:lanes
                    z = beta[1] + beta[2]*f[j]^2 + beta[3]*v[j]^2
                    top[j, c] -= wr*z
                    bottom[j, c] += w*z^2
                end
            end
        end
    end
    score = top ./ sqrt.(bottom)
    all(isfinite, score) || error("nonfinite score in panel $panel")
    ntuple(c -> 1 + count(j -> score[j, c] >= score[1, c], 2:lanes), 2)
end

function study(law, beta, seed, panels)
    result = Matrix{Int}(undef, panels, 2)
    Threads.@threads for part in 1:Threads.nthreads()
        b = Buffers(M + 1)
        for panel in part:Threads.nthreads():panels
            result[panel, :] .= ranks(b, law, beta, seed, panel)
        end
    end
    result
end

function wilson(x, n; z=1.959963984540054)
    p = x/n
    center, half = p + z^2/2n, z*sqrt(p*(1-p)/n + z^2/4n^2)
    (center - half)/(1 + z^2/n), (center + half)/(1 + z^2/n)
end

function report(io, name, seed, beta, result)
    n = size(result, 1)
    for (c, candidate) in enumerate(("truth", "departure"))
        x = count(<=(10), view(result, :, c))
        lo, hi = wilson(x, n)
        println(io, join((name, seed, candidate, x, n, round(lo; digits=5), round(hi; digits=5),
                          sum(result[:, c]), beta...), ','))
    end
end
const HEADER = "case,seed,candidate,rejections,panels,wilson_low,wilson_high,rank_sum,b0,b1,b2"

const SENSITIVITY = (("pole 0.97", Law(pole=0.97)), ("pole 0.99", Law(pole=0.99)),
                     ("noise +25%", Law(noise=1.25)), ("correlation 0.9", Law(correlation=0.9)),
                     ("departure 0.15", Law(departure=0.15)))

# Case name, law, panel seed, pilot seed and panels of the registered run.
cases() = (("stationary", Law(), 20271303, 20271301, 2048),
           ("changing", Law(changing=true), 20271304, 20271302, 2048),
           ((name, law, 20271304 + i, 20271301, 512) for (i, (name, law)) in enumerate(SENSITIVITY))...)

function main(args)
    if args == ["check"]
        println(HEADER)
        for (name, law, _, _, _) in cases()
            beta = pilot(Law(changing=law.changing), 20271399; windows=16)
            report(stdout, "check " * name, 20271399, beta, study(law, beta, 20271399, 24))
        end
    elseif !isempty(args) && args[1] == "run"
        # Name cases only to finish a run that crashed, as the protocol allows.
        wanted = length(args) > 1 ? args[2:end] : [c[1] for c in cases()]
        issubset(wanted, [c[1] for c in cases()]) || error("unknown case")
        println(HEADER)
        for (name, law, seed, pilot_seed, panels) in cases()
            name in wanted || continue
            beta = pilot(Law(changing=law.changing), pilot_seed)
            report(stdout, name, seed, beta, study(law, beta, seed, panels))
            flush(stdout)
        end
    else
        error("usage: slow_actuator.jl check | run [CASE...]")
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
end
