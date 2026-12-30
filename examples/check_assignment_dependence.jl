# Explicit two-language replay of the spent assessment at 319cecf.
# julia --startup-file=no --project=. -O1 examples/check_assignment_dependence.jl --replay
if !isdefined(@__MODULE__, :AssignmentDependence)
    include("assignment_dependence.jl")
end

module CheckAssignmentDependence
import ..AssignmentDependence as A

# Truth by arm in S Q D D² L² H² order, then shifted clean S Q.
const COUNTS = [15,13,12,17,12,17, 83,53,256,256,5,10, 1,41,0,256,7,18, 231,231]
# Four within-arm contrasts per arm, six against clean per intervention,
# then shifted Q minus S. Changes are determined by the paired counts.
const DISCORDANT = [14,11,27,30, 32,0,251,246, 42,256,249,238,
                    70,50,244,239,15,15, 14,42,12,239,19,11, 0]

# Run the independent implementation first, passing no Julia values to it.
function node_rows()
    code = raw"""
    const A=require(process.argv[1]);
    const r=A.replay(20270211,(p,arms)=>{
        arms.forEach((v,i)=>console.log([p,i+1,...v.moments,...v.bits.map(Number),
                                         ...v.values.flat()].join(",")));
    });
    const rates=r.truth.flatMap(a=>a.rates).concat(r.power);
    const pairs=r.truth.flatMap(a=>a.contrasts).concat(r.changes,r.shifted_Q_minus_S);
    console.log([...rates.map(x=>x.count),...pairs.map(x=>x.discordant)].join(","));
    """
    node = get(ENV,"NODE","node")
    script = joinpath(@__DIR__,"assignment_dependence.js")
    readlines(`$node -e $code $script`)
end

function check(lines)
    length(lines)==769 || error("expected three arms per panel and one summary")
    parse.(Int,split(lines[end],','))==vcat(COUNTS,DISCORDANT) || error("Node summary mismatch")
    state = Ref(UInt64(20270211))
    beta = A.SB.calibrate()[2]
    bits,alt,means = falses(256,6,3),falses(256,2),zeros(256,4,3)
    maxscore = maxmoment = first_error = 0.
    for i in 1:256
        base,noise = A.B.sample(state)
        plan = A.design(base,beta)
        for (k,arm) in enumerate(A.ARMS)
            shock = A.innovations(base,noise,arm)
            record = A.B.record(plan.r,shock,:reference,true,.75)
            if k==1
                @assert maximum(abs,record.E[:,1]-.2 .* record.u[A.B.ORIGINS].^2-record.E[:,2]) < 1e-12
            end
            result = A.scores(plan,record.E,k==1)
            scores = result.values
            if i==1
                ref = A.scalar(base,noise,arm,beta,shock)
                first_error = max(first_error,A.audit(scores,ref))
            end
            values = parse.(Float64,split(lines[3*(i-1)+k],','))
            n = k==1 ? 8 : 6
            @assert length(values)==6+21*n && values[1:2]==[i,k] && all(isfinite,values)
            other = transpose(reshape(values[7+n:end],n,20))
            diff = abs.(other-scores)
            @assert all(diff .<= 1e-8 .* (1 .+ abs.(scores)))
            maxscore = max(maxscore,maximum(diff))
            hits = A.B.FA.ranks(scores).==1
            @assert hits==values[7:6+n]==(A.B.FA.ranks(other).==1)
            bits[i,:,k] .= hits[1:6]
            k==1 && (alt[i,:] .= hits[7:8])
            means[i,:,k] .= result.moments
            maxmoment = max(maxmoment,maximum(abs,means[i,:,k]-values[3:6]))
        end
    end
    @assert maxmoment<=1e-8
    summary = A.summarize(bits,alt,means)
    counts = [v.count for arm in summary.truth for v in arm.rates]
    append!(counts,[v.count for v in summary.power])
    discordant = [v.discordant for arm in summary.truth for v in arm.contrasts]
    append!(discordant,[v.discordant for v in summary.changes])
    push!(discordant,summary.shifted_Q_minus_S.discordant)
    @assert counts==COUNTS && discordant==DISCORDANT
    (;counts,discordant,maxscore,maxmoment,first_error,summary)
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    ARGS==["--replay"] || error("pass --replay to verify the spent assessment")
    println(CheckAssignmentDependence.check(CheckAssignmentDependence.node_rows()))
end
