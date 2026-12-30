# Fixed 6000-sample budget. See docs/dwell_control.md for the frozen design.
# julia --project=. examples/feedback_budget.jl
if !isdefined(@__MODULE__, :DwellControl)
    include("dwell_control.jl")
end

module FeedbackBudget
using LinearAlgebra, NonlinearIdentification
import ..DwellControl as DC
import ..FeedbackAssignment as FA
import ..FeedbackLatency as FL
import ..FeedbackSaturation as FS

const WINDOWS = (1:1500,1501:3000,3001:4500,4501:6000)
const ORIGINS = reduce(vcat,[first(w)+83:last(w)-1 for w in WINDOWS])
const SHIFTS = [vcat(1:60,FL.shifted(collect(61:1500),j)) for j in 0:19]
const CELLS = ((:iid,:both),(:iid,:reference),(:step,:both),(:step,:reference))

function sample(rng)
    r,innovation = zeros(6000),zeros(6000)
    for t in eachindex(r)
        g = sqrt(-2*log1p(-FA.uniform!(rng)))
        a = 2*pi*FA.uniform!(rng)
        r[t] = g*cos(a)*(mod1(t,1500)<=300 ? 1. : .1)
        innovation[t] = .4*g*sin(a)
    end
    r,innovation
end

function record(r,innovation,schedule,reset::Bool,pole=.75)
    pole in (.75,.98) || throw(ArgumentError("unexpected actuator pole"))
    schedule in (:both,:reference) && length(r)==length(innovation)==6000 ||
        throw(ArgumentError("need four complete windows and a declared schedule"))
    y,u,e,cmd = zeros(6000),zeros(6000),zeros(6000),zeros(6000)
    # A reset creates four independent records. In the other arm even
    # unscored end-of-window commands affect the next window.
    for segment in (reset ? WINDOWS : (1:6000,))
        x = act = noise = 0.
        for t in segment
            noise = t==first(segment) ? innovation[t] : .8*noise+.6*innovation[t]
            e[t] = schedule===:both && mod1(t,1500)>300 ? .1*noise : noise
            y[t] = x+e[t]
            cmd[t] = clamp(r[t]-.55*y[t],-1.,1.)
            u[t] = act = pole*act+(1-pole)*cmd[t]
            x = .65*x+.7*act+.08*act^2
        end
    end
    # Only the very first prefix can select the lag. Residual scales
    # are local to each candidate and acquisition window in either arm.
    lag = FL.pilot(r[1:60],cmd[1:60])
    E = reduce(vcat,[FS.residuals(Experiment(y[w],u[w],1.)) for w in WINDOWS])
    @assert maximum(abs,E[:,1]-(e[ORIGINS .+ 1]-.65*e[ORIGINS])) < 1e-12
    sigma = similar(E)
    for k in 1:2, block in 1:4
        rows = (block-1)*1416+1:block*1416
        sigma[rows,k] = FL.scales(view(E,rows,k))
    end
    effect = sum(abs2,.2 .* u[ORIGINS].^2)
    sat = count(==(1.),abs.(cmd[ORIGINS]))
    (;lag,E,sigma,effect,sat,u,y,e)
end

# Rotate every suffix by the same index, preserving the prefix and
# reconstructing the assignment-only filter for the full history.
function instrument!(dest,r,perm,reset::Bool,pole=.75)
    pole in (.75,.98) || throw(ArgumentError("unexpected instrument pole"))
    state = 0.
    for window in WINDOWS
        reset && (state = 0.)
        offset = first(window)-1
        for i in eachindex(perm)
            z = clamp(r[offset+perm[i]],-1.,1.)
            state = pole*state+(1-pole)*z
            dest[offset+i] = state^2
        end
    end
    dest
end

function scores(r,data,reset::Bool,pole=.75)
    filtered = zeros(6000)
    times = ORIGINS .- data.lag
    values = zeros(20,2)
    x = zeros(length(times))
    response = data.E ./ data.sigma
    for (j,perm) in enumerate(SHIFTS)
        instrument!(filtered,r,perm,reset,pole)
        for k in 1:2
            # One-column orthogonal projection over all four windows.
            @views x .= filtered[times] ./ data.sigma[:,k]
            d = norm(x)
            isfinite(d) && d>0 || throw(ArgumentError("unexcited assignment"))
            values[j,k] = abs2(dot(x,view(response,:,k))/d)
        end
    end
    values
end

function study(;panels=512,slow=false,matched=true)
    !slow && !matched && throw(ArgumentError("mismatch control is defined for the slow plant only"))
    plant = slow ? .98 : .75
    instrument = matched ? plant : .75
    panels isa Integer && panels>=2 || throw(ArgumentError("need paired panels"))
    rng = Ref(UInt64(slow ? 20270127 : 20270126))
    decisions = falses(panels,2,2,4)
    sizes,saturated = zeros(2,4),zeros(Int,2,4)
    # Descriptive follow-up on the same panels. Compare the first applied
    # input and the input at the first scored origin in each later window.
    boundary = zeros(2,4)
    previous = zeros(2,3)
    for i in 1:panels
        base,innovation = sample(rng)
        held = reduce(vcat,[DC.held(base[w],:step) for w in WINDOWS])
        for (c,(mode,schedule)) in enumerate(CELLS)
            r = mode===:iid ? base : held
            for (a,reset) in enumerate((true,false))
                data = record(r,innovation,schedule,reset,plant)
                for (j,w) in enumerate(WINDOWS[2:end]), (k,t) in enumerate((first(w),first(w)+83))
                    if reset
                        previous[k,j] = data.u[t]
                    else
                        boundary[k,c] += abs2(previous[k,j]-data.u[t])
                    end
                end
                decisions[i,:,a,c] .= FA.ranks(scores(r,data,reset,instrument)) .== 1
                sizes[a,c] += data.effect
                saturated[a,c] += data.sat
            end
        end
    end
    total = panels*length(ORIGINS)
    (;counts=dropdims(sum(decisions;dims=1);dims=1),
      boundary_rms=sqrt.(boundary ./ (3*panels)),
      rms=sqrt.(sizes ./ total),saturation=saturated ./ total,
      discordant=[count(decisions[:,k,1,c] .!= decisions[:,k,2,c]) for k in 1:2, c in 1:4],
      paired=[DC.paired(decisions[:,2,1,c],decisions[:,2,2,c]) for c in 1:4])
end

# The slow actuator contrast is a distinct, preregistered experiment.
# Its independent scalar reference is examples/feedback_slow.js.
function validate_slow()
    matched = study(slow=true)
    mismatch = study(slow=true,matched=false)
    @assert matched.counts[:,1,:] == [28 23 32 29; 29 24 67 40]
    @assert matched.counts[:,2,:] == [28 23 32 28; 29 25 67 40]
    @assert matched.discordant == [0 0 0 1; 0 1 0 0]
    for arm in 1:2
        @assert mismatch.counts[:,arm,:] == [26 21 26 28; 26 22 21 27]
    end
    @assert all(iszero,mismatch.discordant)
    @assert matched.boundary_rms == mismatch.boundary_rms
    @assert matched.rms == mismatch.rms && matched.saturation == mismatch.saturation
    @assert matched.paired[2].change == -1/512 && matched.paired[2].se ≈ 1/512
    println("Slow actuator, matched filter ",matched)
    println("Slow actuator, mismatched filter ",mismatch)
    true
end

# Frozen scalar JS reference. Parity and sensitivity are separate outcomes.
function validate()
    s = study()
    expected = [25 28 27 30; 53 131 175 371]
    effect = [0.007655471258118801 0.008551408178224775 0.02373238944660232 0.024100361585378472;
              0.007655471258118587 0.008551408178224572 0.023732389446562377 0.024100361585339132]
    clipped = [0.05101366635769774,0.05101366635769774,0.024116817840748588,0.024143714689265537]
    for a in 1:2
        @assert s.counts[:,a,:] == expected
        @assert s.saturation[a,:] == clipped
    end
    @assert maximum(abs,s.rms-effect) < 1e-15
    @assert all(x -> x.change==0 && x.se==0,s.paired)
    println("Cell order ",CELLS,". Arm order reset then continuous. ",s)
    println("Empirical null gate ",all(x -> .02<=x/512<=.08,s.counts[1,:,:]),
            ", detection gate ",all(x -> x/512>=.8,s.counts[2,:,:]))
    true
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    FeedbackBudget.BLAS.set_num_threads(1)
    FeedbackBudget.validate()
end
