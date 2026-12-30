module ServoBatch
using SHA, LinearAlgebra, NonlinearIdentification

const HERE = @__DIR__
const SEALED = normpath(joinpath(HERE,"..","greybox"))
const FROZEN = (
    "docs/servo_friction_protocol.md"=>"6ff7351ba1849ad48ef782a876a8285b0a904c080348f2374ba31969c8aed828",
    "docs/servo_verifier.md"=>"403014db000a1af833d590639333a760788424cdc0bb2a42ad40e41fef643329",
    "examples/servo_exchange.jl"=>"324b1e7fa5351ecb01621aeaf6c71450cf31d4bee2fec621d9781c1f22214bd2",
    "examples/servo_friction.jl"=>"c93204df2f83ed4cbdf6921b1599bbaeb4906261448d275d406fe9924a30bb68",
    "examples/servo_scores.jl"=>"fbecc3c8dd90ab6106beb661acf7c8fef3baedec2dc61e650f665de709d64270",
    "examples/servo_training.jl"=>"56a7684197aa8571aa83ed767c0b910a052b7de5fd4363b4fa86651df08eb12a",
)
sha(s::AbstractString) = bytes2hex(sha256(codeunits(s)))
filehash(path) = open(io->bytes2hex(sha256(io)),path,"r")
check(ok,message) = ok || throw(ArgumentError(message))
function verify_sources()
    for (path,pin) in FROZEN
        check(filehash(joinpath(SEALED,path))==pin,"sealed source changed: $path")
    end
end
verify_sources()
include(joinpath(SEALED,"examples","servo_scores.jl"))
const S = ServoFriction
const X = ServoExchange
const R = ServoScores
const METHODS = S.METHODS
const ARMS = ("A","B","C","D")
const NAMES = ("ServoBatch.jl","batch.jl","packets.jl","calibration.jl","comparison.jl",
               "mechanics.jl","metrics.jl","stages.jl","registered.jl","fabricated.jl",
               "test.jl","blind_pack.py","check_fabricated.py","BLIND.md","README.md")
include("anchor.jl")
include("packets.jl")
include("calibration.jl")
include("comparison.jl")
include("mechanics.jl")
include("metrics.jl")
include("stages.jl")
end
