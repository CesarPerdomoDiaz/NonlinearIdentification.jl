using NonlinearIdentification, Test, Random

@testset "Align one input by its arrival history" begin
    t = collect(0.0:6.0)
    x = Union{Float32, Missing}[1, 2, missing, 4, 5]
    acquisition = [0.0, 1.0, 2.0, 3.0, 4.0]
    arrivals = [nextfloat(0.0), 4.0, 2.0, 4.0, 4.0]
    a = align_input(t, acquisition, x; received_at = arrivals, max_age = 1)
    @test isequal(a.source, [missing, 1, 3, 3, 5, 5, 5])
    @test isequal(a.age, [missing, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0])
    @test a.status == [:unavailable, :ok, :invalid, :invalid, :ok, :ok, :stale]
    @test isequal(a.values, [missing, 1.0, missing, missing, 5.0, 5.0, missing])
    @test eltype(a.values) == Union{Missing, Float32}
    @test all(ismissing, align_input(t, [], []; received_at = [], max_age = 0.0).values)
    @test isempty(align_input([], t, t; received_at = t, max_age = 1).values)
    @test only(align_input([0.0], [0.0], [NaN]; received_at = [0.0], max_age = 0.0).status) == :invalid
    t0 = 1.7e9
    b = align_input([t0, nextfloat(t0)], [t0], [10]; received_at = [nextfloat(t0)], max_age = 1.0)
    @test b.status == [:unavailable, :ok]
    @test_throws ArgumentError align_input([2^53 + 1], [0.0], [1]; received_at = [0.0], max_age = 0)
    @test_throws ArgumentError align_input(t, t, t; received_at = t, max_age = Inf)
    @test_throws ArgumentError align_input(reverse(t), t, t; received_at = t, max_age = 1)
    @test_throws ArgumentError align_input(t, [0, 0], [1, 2]; received_at = [1, 2], max_age = 1)
    @test_throws ArgumentError align_input(t, t, t; received_at = t .- 1, max_age = 1)
    @test_throws ArgumentError align_input(t, t, t; received_at = fill(NaN, 7), max_age = 1)
    @test_throws ArgumentError align_input(t, t, fill("a", 7); received_at = t, max_age = 1)
    @test_throws DimensionMismatch align_input(t, t, t; received_at = t[2:end], max_age = 1)
    # Independent exhaustive search at each decision, including packet reordering.
    rng = MersenneTwister(78)
    times = cumsum(rand(rng, 800))
    received = times .+ 6 .* rand(rng, length(times))
    grid = collect(0.0:0.3:450.0)
    signal = randn(rng, length(times))
    align(z) = align_input(grid, times, z; received_at = received, max_age = 3.0)
    result = align(signal)
    oracle = [findlast(<=(s), received) for s in grid]
    @test all(isequal(i, something(j, missing)) for (i, j) in zip(result.source, oracle))
    @test all(
        isequal(v, isnothing(j) || g - times[j] > 3 ? missing : signal[j])
            for (v, g, j) in zip(result.values, grid, oracle)
    )
    later = copy(signal)
    later[received .> 200] .+= 1000
    @test isequal(align(later).values[grid .<= 200], result.values[grid .<= 200])
end

@testset "Keep fragments in their original run" begin
    y = [1.0, 2.0, NaN, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    labels = [:a, :a, :a, :a, :a, :b, :b, :a, :a]
    a = split_gaps(y, nothing, 1.0; runs = labels)
    @test a.ranges == [1:2, 4:5, 6:7, 8:9]
    @test a.groups == [:a, :a, :b, :a]
    @test a.breaks == [(index = 6, reason = :run_change), (index = 8, reason = :run_change)]
    @test only(a.dropped).index == 3
    labels[1] = :c
    @test first(a.groups) == :a
    @test isempty(split_gaps(y, nothing, 1.0; runs = labels, min_samples = 3).groups)
    @test_throws ArgumentError split_gaps(y, nothing, 1.0; runs = fill(missing, 9))
    @test_throws ArgumentError split_gaps(y, nothing, 1.0; runs = fill("", 9))
    @test_throws DimensionMismatch split_gaps(y, nothing, 1.0; runs = [1, 2])
end

@testset "Run boundaries use distinct assessment names" begin
    ids = Any[true, true, 1, 1, false, false, 0, 0]
    a = split_gaps(1.0:8.0, nothing, 1.0; runs = ids)
    @test a.ranges == [1:2, 3:4, 5:6, 7:8]
    @test [s.run for s in a.source_runs] == ["true", "1", "false", "0"]
    @test [s.record for s in a.source_runs] == [d.id for d in a.records]
    @test isempty(split_gaps([NaN], nothing, 1.0; runs = [:A]).source_runs)
    @test !hasproperty(split_gaps(1.0:8.0, nothing, 1.0), :source_runs)
end

@testset "A slow sensor beside a log with lost rows" begin
    # Counting rows shifts every later input. Taking each age by time does not.
    rng = Xoshiro(5520207); n = 600; heater = cumsum(randn(rng, n))
    keep = trues(n); keep[[37, 38, 205, 411]] .= false
    t, logged = (0.0:(n - 1))[keep], heater[keep]; times = collect(0.0:5:(n - 1))
    age(a) = align_input(times .- a, t, logged; received_at = t, max_age = 2.0)
    inputs = reduce(vcat, [permutedims(age(a).values) for a in 0:4])
    for (k, s) in enumerate(times), a in 0:4
        at = Int(s) - a + 1
        if at < 1
            @test ismissing(inputs[a + 1, k])
        else
            # The row before, or the one before that where two were lost.
            @test isequal(inputs[a + 1, k], heater[something(findlast(@view keep[1:at]))])
        end
    end
    @test count(logged[1:5:end][1:(length(times) - 1)] .!= heater[1:5:end][1:(length(times) - 1)]) > 50
    # The first reading has no complete history of inputs and is dropped.
    cut = split_gaps(collect(1.0:length(times)), inputs, 5.0; timestamps = times)
    @test only(cut.dropped).index == 1 && length(only(cut.records)) == length(times) - 1
end
