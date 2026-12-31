# Run explicitly with julia --threads=4 --project=. test/threaded_online.jl
# The ordinary single-thread suite also checks cooperative re-entry.
using Test, LinearAlgebra, NonlinearIdentification
BLAS.set_num_threads(1)
Threads.nthreads(:default) >= 2 || error("start Julia with at least two default threads")

function collide()
    entered = Channel{Int}(1)
    resume = Channel{Nothing}(1)
    function isolated(x)
        if x == 4
            put!(entered, Threads.threadid())
            take!(resume)
        end
        return sqrt(x)
    end
    s = NARX([basis(:root, isolated, U(0))]; contemporaneous = [1])
    state = OnlineQR(s, Experiment([0.0], [0.0], 1.0))
    push!(state, 2.0, 1.0; timestamp = 0)
    before = fit(state)
    writer = Threads.@spawn push!(state, 4.0, 4.0; timestamp = 1)
    id = take!(entered)
    try
        # Always release a blocked call, including after a failed assertion.
        for _ in 1:32
            @test_throws ArgumentError push!(state, 6.0, 9.0; timestamp = 1)
            @test_throws ArgumentError reset_history!(state)
            @test_throws ArgumentError fit(state)
        end
    finally
        put!(resume, nothing)
        fetch(writer)
    end
    @test state.nrows == 2 && state.last_time == 1
    @test only(only(before.equations).coefficients) == 2
    @test only(only(fit(state).equations).coefficients) ≈ 2
    return id
end

@testset "Concurrent online access" begin
    # Hold a read reservation on every worker simultaneously. Static
    # scheduling gives each iteration its own physical Julia thread.
    a = OnlineQR(NARX([U(0)]; contemporaneous = [1]), Experiment([0.0], [0.0], 1.0))
    push!(a, 2.0, 1.0)
    n = Threads.nthreads(:default)
    ready = Threads.Atomic{Int}(0)
    ids = zeros(Int, n)
    values = zeros(n)
    rejected = zeros(Int, n)
    Threads.@threads :static for i in 1:n
        NonlinearIdentification._online_access(a, false) do
            ids[i] = Threads.threadid()
            Threads.atomic_add!(ready, 1)
            while ready[] < n
                yield()
            end
            try
                push!(a, 4.0, 2.0)
            catch err
                rejected[i] = err isa ArgumentError
            end
            values[i] = only(only(fit(a).equations).coefficients)
        end
    end
    @test length(unique(ids)) == n
    @test all(isone, rejected)
    @test all(==(2), values)
    @test a.nrows == 1
    push!(a, 4.0, 2.0)
    @test a.nrows == 2
    for _ in 1:10
        collide()
    end
end
