# Rounding differences between refits stay within the allowance derived in
# benchmarks/audit/REFIT.md, and a wrong coefficient does not.
module RefitAllowanceTests
using Test
include("../benchmarks/refit_allowance.jl")

@testset "Refit differences explained by rounding" begin
    rows = RefitAllowance.check()
    @test length(rows) == 6
    @test maximum(r -> r.condition,rows) > 1e12
    for r in rows
        @test r.refits <= r.limit
        @test r.exact <= r.limit/2
        @test r.changed > r.limit
    end
    for r in RefitAllowance.long_check(;rows=(10^5,),seeds=1:2)
        @test r.refits <= r.limit
    end
    # A plant at rest, where the errors of one sum all have the same sign.
    for r in RefitAllowance.steady_check(;cases=((10^6,3),),seeds=(8,101))
        @test r.refits <= r.limit && r.exact <= r.limit/2 && r.changed > r.limit
    end
end

@testset "Raw SI units need a solver that treats each column alike" begin
    for r in RefitAllowance.units_check(;seeds=(1,2,21))
        @test r.package <= 1 && r.scaled <= 1
        # A correct refit by the singular values of the raw columns is rejected.
        @test r.raw > 2
    end
end
end
