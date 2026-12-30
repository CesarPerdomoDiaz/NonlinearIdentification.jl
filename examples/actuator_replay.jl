# Extend the 32-record rank checks to the published 512-record counts.
# No seed, panel count or search options. Defaults to a deterministic fixture.
if !isdefined(@__MODULE__, :FeedbackSaturation)
    include(joinpath(@__DIR__,"feedback_saturation.jl"))
end

module ActuatorReplay
using LinearAlgebra
import ..FeedbackSaturation as FS
const N = 512

# The published table. Each row gives the entire null
# vector, then departures. Memory appends request null and departure.
const CLIP = [
    26 27 24 26 20 20   81 80 80 80 84 85
    18 15 17 13 21 22   229 219 230 219 194 182
    26 27 29 28 29 29   273 267 391 388 456 454
    18 15 20 18 26 23   415 416 482 482 425 424
]
const AGG = [
    20 22 21 24 21   116 102 108 115 112
    17 17 14 18 17   242 200 231 231 237
    27 22 28 27 28   373 455 390 413 452
    26 24 25 24 23   489 425 466 483 483
]
const MEMORY = [
    26 22 22 27   403 453 42 345   26 22 22 27    403 453 42 345
    26 22 22 27   37 29 37 33      71 108 19 44   313 284 29 229
    30 23 22 24   489 431 27 452   30 23 22 24    489 431 27 452
    30 23 22 24   37 32 54 47      86 61 34 65    427 322 49 346
]
const TABLES = ((:clip,20270120,CLIP),(:aggregate,20270121,AGG),(:memory,20270122,MEMORY))

function setting(mode,i)
    mode in (:clip,:aggregate,:memory) && 1<=i<=4 || throw(ArgumentError("unknown cell"))
    memory = mode === :memory
    (;scale=memory || i>2 ? 1. : .35, pole=memory && iseven(i) ? .75 : 0.,
      schedule=(memory ? i<=2 : isodd(i)) ? :both : :reference)
end

function check(rows,expected)
    ranks = reduce(hcat,rows)
    size(ranks)==(1+length(expected),N) || error("incomplete cell")
    all(x -> x in FS.FL.DELAYS, ranks[1,:]) || error("unknown pilot lag")
    all(x -> 1<=x<=20, ranks[2:end,:]) || error("invalid rank")
    bits = ranks[2:end,:] .== 1
    counts = vec(sum(bits;dims=2))
    counts==expected || error("count mismatch $counts vs $expected")
    (;counts,bits,lag0=count(iszero,ranks[1,:]))
end

function contrast(a,b)
    d = Int.(a) .- Int.(b)
    avg = sum(d)/length(d)
    avg,norm(d .- avg)/sqrt(length(d)*(length(d)-1))
end

function replay(io=stdout)
    for (mode,seed,table) in TABLES, i in axes(table,1)
        options = setting(mode,i)
        rows = FS.study(mode,seed;panels=N,options...)
        (;counts,bits,lag0) = check(rows,table[i,:])
        if mode === :memory
            @assert lag0==N
            iszero(options.pole) && @assert bits[1:8,:]==bits[9:16,:]
        end
        width = mode===:clip ? 6 : mode===:aggregate ? 5 : 4
        # Same paired changes as the original NumPy reports, including
        # the matching intercept convention for both raw baselines.
        pairs = [(width+k,width+(mode===:clip ? mod1(k,2) : 1)) for k in 1:width]
        mode===:memory && append!(pairs,[(8+k,k) for k in 1:4])
        effects = [contrast(bits[a,:],bits[b,:]) for (a,b) in pairs]
        println(io,join((mode,i,lag0,counts...,first.(effects)...,last.(effects)...),","))
        flush(io)
    end
    true
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    if ARGS==["--replay"]
        ActuatorReplay.BLAS.set_num_threads(1)
        logdir = joinpath(@__DIR__,"..","outputs","closed_loop")
        mkpath(logdir)
        open(ActuatorReplay.replay,joinpath(logdir,"actuator_native.csv"),"w")
        println("Verified 152 counts on the three spent actuator studies")
    elseif isempty(ARGS)
        @assert ActuatorReplay.contrast([true,false],[false,true]) == (0.,1.)
        println("Paired fixture passed. Use --replay to verify the published counts.")
    else
        error("only --replay is supported")
    end
end
