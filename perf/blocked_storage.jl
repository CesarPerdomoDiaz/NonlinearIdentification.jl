# Storage accounting for the blocked fit. These are allocation counts,
# not peak RSS. The original arrays, compiler and LAPACK scratch are separate.
using NonlinearIdentification, LinearAlgebra, Test
BLAS.set_num_threads(1)
@assert BLAS.get_num_threads() == Threads.nthreads() == 1
const NI = NonlinearIdentification

function confirm(ds,spec,blockrows)
    lists,w = NI._resolve(spec,first(ds))
    ts = only(lists)
    powers = zeros(Int,2)
    p = length(ts)+1
    budget = (blockrows+p)*p*sizeof(Float64)
    X,y = NI._matrix(ts,ds,w,1;blockrows,max_bytes=budget,powers)
    buffer = parent(X)
    @test parent(y) === buffer && sizeof(buffer)==budget
    @test NI._probe_signal(Float64,first(ds).u).data === first(ds).u
    replay=(;ts,ds,w,output=1,weighting=:rows,errors=nothing,powers)
    before = copy(buffer)
    e = NI._estimate(X,y,ts,LeastSquares();replay)
    @test e.rank==2 && isinf(e.condition)
    @test e.coefficients ≈ [0.,0.5,0.5] atol=2e-12
    @test buffer !== before && buffer != before
    @test parent(X) === parent(y) === buffer
    @test_throws ArgumentError fit(spec,ds;blockrows,max_bytes=budget-1)
    fit(spec,ds;blockrows,max_bytes=budget)
    bytes = @allocated fit(spec,ds;blockrows,max_bytes=budget)
    (;rows=sum(length,ds),blockrows,buffer=sizeof(buffer),dense=sum(length,ds)*p*8,cumulative=bytes)
end
function example(T,n,id)
    x = repeat(T[1,-1,1,-1],n÷4)
    Experiment(x,permutedims([x x]),1.;id)
end
@testset "bounded block storage" begin
    s=NARX([constant(),U(0),U(0,2)];contemporaneous=[1,2])
    for n in (1024,8192,65536), b in (16,256)
        ds=[example(Float32,n÷2,"A"),example(Float64,n÷2,"B")]
        println(confirm(ds,s,b))
    end
end
