using Test
include(joinpath(@__DIR__,"..","examples","shared_outage.jl"))
include(joinpath(@__DIR__,"..","examples","informative_outage.jl"))
@testset "Fixed-roster outage accounting" begin
    visits = [(;id) for id in SharedOutage.ROSTER]
    dev = [(;id) for id in SharedOutage.DEVELOPMENT]
    cal,fresh = visits[1:38],visits[39:40]
    @test isnothing(SharedOutage.checkroles(dev,cal,fresh))
    swapped = copy(cal)
    swapped[2],swapped[4] = swapped[4],swapped[2]
    @test SharedOutage.inventory([swapped;fresh]).issued
    @test_throws ArgumentError SharedOutage.checkroles(dev,swapped,fresh)
    @test_throws ArgumentError SharedOutage.checkroles(reverse(dev),cal,fresh)
    @test_throws ArgumentError SharedOutage.checkroles(dev,cal,[fresh[1],cal[end]])
    @test_throws ArgumentError SharedOutage.checkroles(dev,cal,fresh[1:1])
    @test SharedOutage.inventory(reverse(visits)).cal == visits[1:38]
    @test !SharedOutage.inventory(visits[3:end]).issued
    @test !SharedOutage.inventory(visits[2:end]).issued
    @test SharedOutage.inventory(visits[1:38]).incomplete
    @test SharedOutage.inventory(visits[1:39]).issued
    @test SharedOutage.inventory(visits[1:39]).incomplete
    @test_throws ArgumentError SharedOutage.inventory([visits;first(visits)])
    @test_throws ArgumentError SharedOutage.inventory([visits;(id="27-1",)])
    @test_throws DimensionMismatch SharedOutage.masks(falses(19))
    @test count.(SharedOutage.masks([true;falses(19)])) == (1,20,19,0)
    @test count.(SharedOutage.masks([falses(19);true])) == (1,0,1,1)
    @test count.(SharedOutage.masks([falses(1);true;falses(18)])) == (1,0,0,0)
end

@testset "Incomplete visits cannot become operational hits" begin
    for issued in (false,true), incomplete in (false,true), covered in (false,true)
        p = InformativeOutage.policy(issued,incomplete,covered,2.0)
        @test (p.hit,p.latent) == (issued && !incomplete && covered,issued && incomplete && covered)
        @test p.incomplete == incomplete && p.radius == (issued ? 2.0 : Inf)
    end
end
