using Test, LinearAlgebra
include("forecast.jl")
const C = CellForecast

function invented(id, train; narrow=false)
    time = collect(0:850)./10
    time[2:2:end] .+= 0.001
    amp = [15sin(0.013k^2+id)+6cos(0.15k-id) for k in eachindex(time)]
    step = ifelse.(time .< 55,16,17)
    amp[step .== 17] .= -68.
    voltage = [3.7+0.02sin(0.123k+id)+0.001amp[k]+(narrow ? 0. : 0.009cos(0.007k^2+id)) for k in eachindex(time)]
    train && resize!(voltage,findfirst(==(17),step)-1)
    (;time,amp,voltage,step)
end

@testset "Fabricated interrupted-clock fixture" begin
    sample(i,tr) = C.grid_record("rig$i",values(invented(i,tr))...;training=tr)
    ds = [sample(i,true) for i in 1:3]
    test = sample(4,false)
    # Removing the current term leaves a lone sinusoid. Three of its
    # shifted copies span only two directions.
    narrow = [C.grid_record("rig$i",values(invented(i,true;narrow=true))...;training=true) for i in 1:3]
    @test_throws ErrorException C.estimate(narrow)
    f = C.estimate(ds)
    @test_throws ArgumentError C.estimate([ds;test])
    @test_throws ArgumentError C.trajectories(f,ds[1])
    @test_throws DimensionMismatch C.grid_record("x",values(invented(5,false))...;training=true)
    bad = invented(6,false)
    bad.time[10] = bad.time[9]
    @test_throws ArgumentError C.grid_record("x",values(bad)...;training=false)
    paths = C.trajectories(f,test)
    @test length(paths) == 14
    broken = deepcopy(f)
    broken.profile[7] = 9.
    only(broken.models[1,:affine].model.equations).coefficients[1] += 10.
    stop = C.trajectories(broken,test;report=true)
    @test stop.replay_first[:profile] == 7
    @test stop.replay_first[:affine] == 7
    @test all(isnan,stop.paths[0,:profile])
    @test all(isnan,stop.paths[0,:affine])
    @test stop.replay_first[:hold] === nothing
    @test length(test.source) == 425
    @test test.source == 3:2:851
    @test length(ds[1].source) == 274
    for h in C.LEADS
        for (name,q) in ((:affine,false),(:quadratic,true))
            function row(r,o)
                y,u = vec(r.d.y),vec(r.d.u)
                b = [1.,y[o],y[o-1],y[o-5],u[o],u[o-1],u[o-5]]
                q ? [b;u[o]^2;u[o]*y[o];u[o]*u[o-1]] : b
            end
            A = reduce(vcat, [row(r,o)' for r in ds for o in 6:length(r.d)-h])
            b = [r.d.y[1,o+h] for r in ds for o in 6:length(r.d)-h]
            coef = pinv(A)*b
            expected = [dot(row(test,k-h),coef) for k in 11:length(test.d)]
            @test maximum(abs.(expected-paths[h,name])) <= 1e-8
        end
        shifted = deepcopy(test)
        shifted.d.y[:,101:end] .+= 0.15
        shifted.d.u[:,101:end] .+= 1
        check = C.trajectories(f,shifted)
        for name in C.METHODS
            @test check[h,name][1:90+h] == paths[h,name][1:90+h]
        end
    end
end
