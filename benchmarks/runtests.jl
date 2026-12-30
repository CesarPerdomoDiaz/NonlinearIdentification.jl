using Test, Random
include("run.jl")

@testset "Benchmark provenance" begin
    @test source_revision(@__DIR__) == "unavailable" # Nested directory, never an ancestor's SHA.
    revision = source_revision()
    if ispath(joinpath(dirname(@__DIR__), ".git"))
        @test occursin(r"^[0-9a-f]{40}$", revision)
    else
        @test revision == "unavailable"
    end
end

@testset "Benchmark format and boundaries" begin
    @test_throws ErrorException checkbytes(UInt8[0,1],"SNLS80mV.mat")
    @test_throws ErrorException matarrays(zeros(UInt8,150))
    @test_throws ErrorException npyarray(zeros(UInt8,30),3)
    @test_throws ErrorException rowvariable(Dict("a"=>zeros(3,2)),"a",3)
    @test_throws ErrorException matelement(IOBuffer(UInt8[1,0,0,0,50,0,0,0]))
    @test_throws ErrorException matelement(IOBuffer(UInt8[1,0,5,0,0,0,0,0]))
    @test length(dictionary("silverbox","polynomial"))==15
    @test length(dictionary("mirror","polynomial"))==34
    @test length(dictionary("mirror","domain"))==73
    @test length(dictionary("emps","domain"))==9
    @test length(dictionary("wiener_hammerstein","domain"))==33
    d = Experiment(collect(1.:100.),ones(100),1.0; id="train")
    a,b = folds([d])
    @test length(only(a))==80 && length(only(b))==20
    @test only(a).y[end]==80 && only(b).y[1]==81
    @test folds(collect(1:12))==(collect(1:6),collect(7:12))
end

@testset "Synthetic experiment plumbing" begin
    rng = MersenneTwister(197)
    x = randn(rng,800)
    y = zeros(length(x))
    for k in 3:length(x)
        y[k] = 0.4*y[k-1] + x[k-1] + 0.3*x[k-2]^2
    end
    train = [Experiment(y,x,4.0;id="train",yunits=["V"])]
    scores,budgets = validation("tanks",train)
    @test length(scores)==2
    @test maximum(r.sim for r in scores)<1e-8
    for name in STANDARD_MODELS
        m = fitkind("tanks",name,train,get(budgets,name,0))
        @test m.warmup==50
        checkpoison(m,train,50)
    end
    trials = [Experiment(randn(rng,3,200),randn(rng,3,200),1/6400;
               id="trial$i",yunits=fill("micrometre",3)) for i in 1:12]
    m = fitkind("mirror","arx",trials)
    checkpoison(m,trials,100)
    @test all(d->size(blind_simulation(m,d,100).values)==(3,200),trials)
end

if !isempty(ARGS)
    root = only(ARGS)
    @testset "Pinned experimental loaders" begin
        for s in SYSTEMS, amp in amplitudes(s)
            tr,ts = (loadsplit(root,s,k,amp) for k in ("train","test"))
            @test all(r->length(r.d)>RULES[s].n,vcat(tr,ts))
            @test length(tr)==(s=="mirror" ? 12 : 1)
            @test length(ts)==(s=="mirror" ? 6 : s=="silverbox" ? 3 : 1)
            if s=="silverbox"
                @test ts[2].d.y[:,1:32000] == ts[3].d.y
                @test ts[2].d.u[:,1:32000] == ts[3].d.u
            end
        end
    end
end


# Also run the synthetic timing comparison in this coverage-free process.
isempty(ARGS) && include("online_subsets.jl")
