# Actual two-solver interchange on duplicated public development records.
# No key or registered stage can enter this driver.
using Test
include("servo_batch/fabricated.jl")
const B = ServoBatch

function writer(python, args...)
    file = joinpath(@__DIR__, "servo_independent", "blind_writer.py")
    reply = readchomp(`$python -I -B $file $args`)
    println(reply)
    Dict(m[1]=>String(m[2]) for m in eachmatch(r"\"(\w+)\":\s*\"([a-f0-9]{64})\"",reply))
end

function rehearsal(python, root)
    isnothing(B.REGISTERED) || error("development only")
    isabspath(root) && !ispath(root) || error("choose a new absolute scratch directory")
    mkdir(root)
    b = B.Batch()
    vault = joinpath(root,"mock")
    p1 = B.prepare(Fabricated.inputs,b,vault)
    p2 = B.advance(b,vault,"fit",p1)
    pins = B.chain(b,vault,2,p2)
    src = joinpath(@__DIR__,"servo_independent","freeze","implementation.tsv")
    common = ["--train",joinpath(vault,"train"),pins["train"],"--writer",B.filehash(src)]
    first = joinpath(root,"first")
    a = writer(python,"pyfit",common...,"--out",first)
    p3 = B.advance(b,vault,"commit",p2;incoming=joinpath(first,"pyfit"),
                   incoming_sha=a["pyfit"],writer=read(src,String))
    p4 = B.advance(b,vault,"release",p3)
    p5 = B.advance(b,vault,"issue",p4)
    fixed = B.chain(b,vault,5,p5)["fixed"]
    second = joinpath(root,"second")
    z = writer(python,"pyissue",common...,"--first",first,a["pyfit"],a["private_index"],
               "--fixed",joinpath(vault,"fixed"),fixed,"--out",second)
    p6 = B.advance(b,vault,"compare",p5;incoming=joinpath(second,"pyissue"),
                   incoming_sha=z["pyissue"])
    comparison = B.fetchpack(vault,B.chain(b,vault,6,p6),"comparison")
    println(comparison["state.tsv"])
    @test comparison["state.tsv"] in (B.line("servo-comparison-v1","agree"),
                                      B.line("servo-comparison-v1","review"))
    @test !ispath(joinpath(vault,"results"))
end

@testset "Public training only, no assessment" begin
    rehearsal(ARGS...)
end
