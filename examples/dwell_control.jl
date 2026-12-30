# Synthetic controls for feedback_saturation.jl. Run with
# julia --project=. examples/dwell_control.jl
if !isdefined(@__MODULE__, :FeedbackSaturation)
    include("feedback_saturation.jl")
end

module DwellControl
using LinearAlgebra, NonlinearIdentification
import ..FeedbackAssignment as FA
import ..FeedbackLatency as FL
import ..FeedbackSaturation as FS

const MODES = (:iid, :three, :step)

function held(r,mode)
    length(r)==1500 && all(isfinite,r) && mode in MODES ||
        throw(ArgumentError("need a finite record and a declared dwell schedule"))
    out = copy(r)
    # Condition on the pilot. Only the suffix changes, in complete groups
    # that divide the rotation step in each assignment block.
    for (block,step) in ((61:300,12),(301:1500,15))
        width = mode === :step ? step : mode === :three ? 3 : 1
        for i in first(block):width:last(block)
            out[i:i+width-1] .= r[i]
        end
    end
    out
end

function replay(base,mode,pole)
    pole in (0.,.75) || throw(ArgumentError("undeclared actuator pole"))
    r = held(base.logged,mode)
    e = base.e
    y,u,command = zeros(1500),zeros(1500),zeros(1500)
    x = previous = 0.
    for i in eachindex(r)
        y[i] = x+e[i]
        command[i] = clamp(r[i]-.55*y[i],-1.,1.)
        previous = u[i] = pole*previous + (1-pole)*command[i]
        x = .65*x + .7*u[i] + .08*u[i]^2
    end
    d = Experiment(y,u,1.)
    effect = .2 .* u[84:1499].^2
    saturated = count(==(1.),abs.(command[84:1499]))/1416
    (;r,e,d,command,effect,saturated)
end

# Ratio of pooled RMS values, never the average of recordwise ratios.
function multiplier(schedule)
    state = Ref(UInt64(20270123))
    sums = zeros(2)
    for i in 1:64
        base = FA.trial(state;schedule)
        for (k,pole) in enumerate((0.,.75))
            sums[k] += sum(abs2,replay(base,:iid,pole).effect)
        end
    end
    sqrt(sums[1]/sums[2])
end

function scores(data,ratio=nothing)
    lag = FL.pilot(data.r[1:60],data.command[1:60])
    E = FS.residuals(data.d)
    @assert maximum(abs,E[:,1]-(data.e[85:end]-.65*data.e[84:end-1])) < 1e-12
    if !isnothing(ratio)
        isfinite(ratio) && ratio>0 || throw(ArgumentError("invalid pilot ratio"))
        E = hcat(E,E[:,1]-ratio*data.effect)
    end
    FS.orbit(data.r,lag,E,:memory)
end

function rejected(values)
    # Rows are candidates, columns are clip 1, clip .5, filtered, maximum.
    permutedims(reduce(hcat,[FA.ranks(x).==1 for x in eachslice(values;dims=3)]))
end

function paired(a,b)
    delta = Int.(a)-Int.(b)
    n = length(delta)
    change = sum(delta)/n
    (;change,se=norm(delta .- change)/sqrt(n*(n-1)))
end

function study(schedule; panels=512)
    schedule in (:both,:reference) && panels isa Integer && panels>=2 ||
        throw(ArgumentError("expected shared or stationary noise and at least two records"))
    ratio = multiplier(schedule)
    effect_rng = Ref(UInt64(20270124))
    dwell_rng = Ref(UInt64(20270125))
    matched = falses(panels,5,4)
    dwell = falses(panels,2,4,3)
    sizes = zeros(2)
    held_sizes,saturation = zeros(3),zeros(3)
    for i in 1:panels
        base = FA.trial(effect_rng;schedule)
        a,b = replay(base,:iid,0.),replay(base,:iid,.75)
        matched[i,:,:] = vcat(rejected(scores(a)),rejected(scores(b,ratio)))
        sizes .+= (sum(abs2,a.effect),sum(abs2,b.effect))
        # Same base assignment and sensor innovations across all dwell modes.
        source = FA.trial(dwell_rng;schedule)
        for (k,mode) in enumerate(MODES)
            data = replay(source,mode,.75)
            dwell[i,:,:,k] = rejected(scores(data))
            held_sizes[k] += sum(abs2,data.effect)
            saturation[k] += data.saturated
        end
    end
    rms = sqrt.(sizes ./ (1416*panels))
    (;ratio,matched_rms=[rms[1],rms[2],ratio*rms[2]],
      matched_counts=dropdims(sum(matched;dims=1);dims=1),
      matched_changes=[paired(matched[:,5,k],matched[:,j,k]) for j in (2,4), k in 1:4],
      dwell_rms=sqrt.(held_sizes ./ (1416*panels)),saturation=saturation ./ panels,
      dwell_counts=dropdims(sum(dwell;dims=1);dims=1),
      filtered_changes=[paired(dwell[:,2,3,k],dwell[:,2,3,1]) for k in 2:3])
end

# Frozen NumPy counts from feedback_effect_size.py and feedback_dwell.py.
# Reproducing weak power is a success for parity, never for detection.
function validate()
    for schedule in (:both,:reference)
        result = study(schedule)
        println(schedule," ",result)
        shared = schedule === :both
        m = shared ?
            [27 22 23 25; 412 469 48 360; 27 22 23 25; 33 26 35 39; 249 214 392 389] :
            [25 20 27 26; 492 425 37 452; 25 20 27 26; 34 30 58 54; 261 179 466 464]
        d = shared ?
            cat([28 18 28 26; 33 21 33 34],[26 15 29 30; 60 49 62 69],
                [27 21 27 29; 103 76 101 112];dims=3) :
            cat([35 26 23 23; 37 28 54 53],[30 26 28 28; 71 52 94 104],
                [21 27 22 22; 139 85 134 141];dims=3)
        @assert result.matched_counts == m
        @assert result.dwell_counts == d
        @assert abs(result.matched_rms[3]/result.matched_rms[1]-1) <= .05
        @assert all(x -> .02 <= x/512 <= .08,result.dwell_counts[1,:,:])
    end
    true
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    DwellControl.BLAS.set_num_threads(1)
    DwellControl.validate()
end
