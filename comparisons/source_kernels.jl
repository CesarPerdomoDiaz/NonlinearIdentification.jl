# Run the pinned numerical methods in isolation when full environments cannot resolve.
# Use the separate control, forward and sparse projects for package-level tests.
using TOML, SHA
length(ARGS) in (1,2) || error("Usage: source_kernels.jl SOURCE_CACHE [NEW_OUTPUT_DIRECTORY]")
const CACHE = abspath(popfirst!(ARGS))
const PINS = TOML.parsefile(joinpath(@__DIR__, "kernel_sources.toml"))
const SOURCE = Dict{String,String}()

# All files are verified before any includes. Never accept a missing or altered blob.
for (key,p) in sort(collect(PINS); by=first)
    path = joinpath(CACHE,p["repo"],p["path"])
    raw = read(path)
    blob = bytes2hex(sha1([codeunits("blob $(length(raw))\0"); raw]))
    blob == p["blob"] || error("Git blob mismatch: $path")
    SOURCE[key] = path
    println("verified ", blob, " ", p["repo"], " ", p["ref"], " ", p["path"])
end

function excerpt(key, ranges...)
    lines = readlines(SOURCE[key]; keep=true)
    path = joinpath(mkpath(joinpath(CACHE,"excerpts")),key*".jl")
    open(path,"w") do io
        for r in ranges
            for line in lines[r]
                write(io,line)
            end
        end
    end
    return path
end

module ControlKernels
using LinearAlgebra
import ..excerpt
include(excerpt("utils",1:12))
include(excerpt("arx",22:40,536:543))
end

module ForwardKernels
using LinearAlgebra, SparseArrays
import ..excerpt, ..SOURCE
include(SOURCE["uq"])
using .UpdatableQRFactorizations
include(excerpt("cs",10:10,22:23))
include(excerpt("mp",1:1,152:176))
include(excerpt("util",2:2,118:126))
include(SOURCE["fr"])
end

module SparseKernels
using LinearAlgebra, Printf
import ..excerpt, ..SOURCE
include(SOURCE["stats"])
include(SOURCE["unp"])
using .StatsAPI: StatisticalModel, aicc, coef, dof, nobs, rss
using .UnPack: @unpack
include(excerpt("dd",151:151))
include(excerpt("dds",73:73,92:92,116:116,141:141,144:192,215:215,232:232,245:245,254:254))
include(excerpt("prox",1:13,36:47))
include(excerpt("solver",26:41,57:118))
include(excerpt("stl",48:140))
end

include("common.jl")
using .Matched

function compare_sources()
    rs = records()
    X, y = pool(rs)
    println("Isolated tagged source kernels. No complete package imports.")
    println("X=",size(X)," target=",length(y)," test=243")
    blocks = [ControlKernels.getARXregressor(r.y, hcat(r.u,r.v), 2,[2,1];
              inputdelay=[1,1]) for r in rs[1:2]]
    z = reduce(vcat,first.(blocks))
    M = reduce(vcat,last.(blocks))
    @assert z == y && expand(M) == X
    linear = ControlKernels.ls(M,z)
    evaluate("kernel_control_arx", [linear;zeros(6)], rs[3]; exact=false)
    evaluate("kernel_control_expanded", ControlKernels.ls(expand(M),z),rs[3])

    previous = Int[]
    rss = sum(abs2,y)
    b = zeros(size(X,2))
    for k in 1:5
        b .= collect(ForwardKernels.fr(X,y; sparsity=k))
        support = findall(!iszero,b)
        @assert length(support) == k
        added = only(setdiff(support,previous))
        rss = verify_step(X,y,b,added,k,rss)
        previous = support
    end
    verify_final(b)
    evaluate("kernel_forward", b, rs[3])

    alg = SparseKernels.STLSQ([0.05],0.0)
    solver = SparseKernels.SparseLinearSolver(alg,1e-10,1e-10,100,false,false,SparseKernels.aicc)
    result, threshold, iterations = only(solver(permutedims(X),permutedims(y)))
    @assert iterations < 100 && threshold == 0.05
    println("STLSQ threshold=",threshold," iterations=",iterations)
    beta = vec(SparseKernels.coef(result))
    verify_final(beta)
    evaluate("kernel_stlsq", beta, rs[3])
    return nothing
end
compare_sources()
