module IssuedForecastTests
using Test, NonlinearIdentification
include(joinpath(@__DIR__,"..","examples","issued_forecasts.jl"))
const IF = IssuedForecasts

@testset "Preserve errors on predictions issued before an outage" begin
    x = IF.demo()
    (; m, y, input, rows, summary) = x
    @test summary.planned == 10 && summary.issued == 9
    @test summary.unavailable == [9] && isempty(summary.failed)
    @test summary.rmse ≈ 4.0
    @test [r.target for r in rows] == collect(3:12)
    @test rows[5].target == 7 && abs(rows[5].prediction-y[7]) ≈ 12
    @test rows[7].reason === :unknown_input
    @test sum(r.n for r in x.fragments) == 7
    @test maximum(r.rmse for r in x.fragments) < 1e-12
    for o in 1:10
        late = copy(input)
        late[o+1:end] .= missing
        other = copy(y)
        other[o+1:end] .+= 100
        @test isequal(IF.issue(m,other,late)[1:o],rows[1:o])
    end
    @test isequal(rows,IF.issue(m,y,input;age=2))
    @test_throws ArgumentError IF.reconcile(m,rows[2:end],y)
    @test_throws ArgumentError IF.reconcile(m,reverse(rows),y)
    @test_throws ArgumentError IF.reconcile(m,[rows[1]; rows[1:end-1]],y)
    @test isinf(IF.reconcile(m,IF.issue(m,y,input;limit=3),y).rmse)
    none = copy(input)
    none .= missing
    @test ismissing(IF.reconcile(m,IF.issue(m,y,none),y).rmse)
end
end
