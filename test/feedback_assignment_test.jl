include(joinpath(@__DIR__,"..","examples","feedback_assignment.jl"))

@testset "Fixed-vector reference assignments" begin
    F = FeedbackAssignment
    data = F.trial(Ref(UInt64(20270108));schedule=:both)
    m = F.aligned(data)
    @test size(m.E) == (1497,2)
    @test F.ranks(ones(20,2)) == [20,20]
    @test_throws ArgumentError F.ranks(ones(19,2))
    @test_throws ArgumentError F.ranks(fill(NaN,20,2))
    @test_throws ArgumentError F.orbit(zeros(1500),m.E,300)
    @test_throws ArgumentError F.orbit(data.logged,m.E,75)
    @test_throws ArgumentError F.orbit(data.logged[2:end],m.E,300)
    r = collect(1:1500)
    @test F.rotate(r,1,300)[[1,300,301,600]] == [286,285,586,585]
    @test F.instruments(F.rotate(r,1,300))[299,1:3] == [586,285,284]
    o = F.orbit(data.logged,m.E,300)
    for j in 0:19
        @test F.orbit(F.rotate(data.logged,j,300),m.E,300) ≈ circshift(o,(-j,0)) atol=1e-11
    end
    for (a,rho) in ((.65,.8),(.7,0.),(-.3,.95),(0.,-.4))
        eye = Matrix{Float64}(I,32,32)
        D = eye[2:end,:]-a*eye[1:end-1,:]
        C = .4^2 * [rho^abs(i-j) for i in 1:32,j in 1:32]
        L = cholesky(Symmetric(D*C*D')).L
        @test F.whiten(Matrix{Float64}(I,31,31);a,rho)*L ≈ I atol=1e-12
    end

    # First 32 panels from the independent dense NumPy experiments.
    mid(v) = sum(sort(v)[16:17])/2
    function sensor(scale,limit,contamination,expected,counts)
        state = Ref(UInt64(20270105))
        z = [F.sensor_checks(F.trial(state;scale,limit,contamination)) for _ in 1:32]
        @test [mid([t.ls for t in z]),mid([t.iv for t in z])] ≈ expected atol=1e-9 rtol=0
        @test reduce(+, [Int.(t.reject) for t in z]) == counts
    end
    sensor(1,4,0,[.02585752900046,.01043455102839],[1,32,5,32])
    sensor(1,1,0,[.04833014992514,.02096524794229],[1,32,5,32])
    for limit in (4,1)
        sensor(.01,limit,0,[.63497981990671,.95747784252236],[1,1,5,8])
    end
    sensor(1,1,2,[.04833014992514,.09576736229942],[1,32,32,32])
    @test F.study(20270107;scale=1,contamination=0)[:,1:2] == hcat(
        [16, 1, 2, 13, 16, 3, 4, 1, 3, 5, 5, 19, 20, 15, 5, 6, 3, 18, 7, 2, 6, 6, 5, 13, 19, 15, 20, 5, 8, 5, 5, 9],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    @test F.study(20270107;scale=0.01,contamination=0)[:,1:2] == hcat(
        [16, 1, 2, 13, 16, 3, 4, 1, 3, 5, 5, 19, 20, 15, 5, 6, 3, 18, 7, 2, 6, 6, 5, 13, 19, 15, 20, 5, 8, 5, 5, 9],
        [16, 1, 2, 10, 14, 1, 4, 1, 3, 6, 4, 19, 20, 15, 4, 6, 1, 19, 6, 2, 6, 6, 8, 13, 19, 15, 20, 4, 8, 5, 5, 10])
    @test F.study(20270107;scale=1,contamination=2)[:,1:2] == hcat(
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    @test F.study(20270108;schedule=:constant) == hcat(
        [14, 20, 6, 19, 2, 11, 7, 14, 17, 3, 11, 18, 20, 15, 4, 13, 16, 9, 2, 11, 15, 20, 6, 14, 4, 12, 9, 17, 17, 15, 4, 12],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [14, 19, 6, 20, 3, 9, 9, 10, 14, 2, 8, 19, 20, 16, 11, 14, 17, 7, 2, 8, 12, 19, 15, 14, 4, 9, 5, 14, 13, 15, 6, 10],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    @test F.study(20270108;schedule=:reference) == hcat(
        [20, 13, 5, 6, 13, 9, 15, 19, 11, 8, 17, 6, 6, 6, 10, 15, 2, 9, 19, 6, 15, 9, 5, 3, 7, 7, 19, 18, 18, 12, 5, 4],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [17, 12, 8, 2, 7, 19, 17, 18, 6, 11, 19, 8, 1, 3, 17, 14, 3, 6, 19, 2, 19, 9, 11, 1, 2, 10, 14, 16, 18, 20, 2, 7],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    @test F.study(20270108;schedule=:both) == hcat(
        [2, 1, 1, 1, 2, 4, 4, 6, 1, 2, 6, 1, 1, 1, 4, 4, 1, 2, 7, 1, 5, 1, 3, 1, 1, 2, 4, 6, 4, 5, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [13, 11, 8, 2, 8, 15, 17, 20, 3, 11, 19, 10, 1, 2, 20, 15, 3, 6, 20, 2, 19, 9, 14, 1, 4, 12, 14, 18, 16, 20, 2, 6],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
end
