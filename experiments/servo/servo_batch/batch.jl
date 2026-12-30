include("ServoBatch.jl")
module CoordinatorOnly
import ..ServoBatch as B
if !isnothing(B.REGISTERED)
    B.authorization()
    include("registered.jl")
end

function command(args)
    if args==["fingerprint"]
        f=B.fingerprints()
        print(B.line("code",f.code),B.line("environment",f.environment),
              B.line("protocol",last(B.FROZEN[1])),B.line("contract",last(B.FROZEN[2])))
        return
    end
    # The lock is checked before interpreting any purported paths or secret material.
    B.authorization()
    B.check(length(args)>=4,"stage registration vault input required")
    stage,reg,dir,prev=args[1:4]
    b=B.Batch(reg)
    pin=if stage=="prepare"
        B.check(length(args)==4,"expected private file path")
        prepare_private(reg,dir,prev)
    elseif stage=="commit"
        B.check(length(args)==8 && all(B.validsha,args[6:8]),"expected committed optimizer packet")
        writer=B.line("servo-writer-v1",args[7],args[8])
        B.advance(b,dir,stage,prev;incoming=args[5],incoming_sha=args[6],writer)
    elseif stage=="compare"
        B.check(length(args)==6,"expected fixed-model packet")
        B.advance(b,dir,stage,prev;incoming=args[5],incoming_sha=args[6])
    elseif stage=="score" && length(args)==6
        B.check(isabspath(args[5]) && isfile(args[5]) && !islink(args[5]),"absolute review file required")
        B.advance(b,dir,stage,prev;decision=read(args[5],String),decision_sha=args[6])
    else
        B.check(stage in ("fit","release","issue","score") && length(args)==4,"invalid stage arguments")
        B.advance(b,dir,stage,prev)
    end
    print(B.line("stage",stage,pin))
    i=B.stepnumber(stage)
    pins=B.chain(b,dir,i,pin)
    for name in B.PACKS[i]
        print(B.line("pack",name,pins[name]))
    end
    if stage=="compare"
        print(B.fetchpack(dir,pins,"comparison")["state.tsv"])
    end
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    CoordinatorOnly.command(ARGS)
end
