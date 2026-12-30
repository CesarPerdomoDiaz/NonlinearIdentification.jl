using Test
include(joinpath(@__DIR__,"..","examples","actuator_replay.jl"))
@testset "Actuator count contract" begin
    A = ActuatorReplay
    @test sum(length(row[3]) for row in A.TABLES)==152
    @test A.setting(:memory,2)==(scale=1.,pole=.75,schedule=:both)
    @test A.setting(:aggregate,2)==(scale=.35,pole=0.,schedule=:reference)
    @test_throws ArgumentError A.setting(:memory,5)
    @test_throws ArgumentError A.setting(:bad,1)
    @test A.contrast([true,false],[false,true])==(0.,1.)
    # Rank 20 (all tied) is never rejected.
    rows = [[0,20,i==1 ? 1 : 2] for i in 1:512]
    @test A.check(rows,[0,1]).counts==[0,1]
    @test_throws ErrorException A.check(rows,[1,1])
    @test_throws ErrorException A.check(rows[1:end-1],[0,1])
    rows[2][2]=0
    @test_throws ErrorException A.check(rows,[0,1])
end
