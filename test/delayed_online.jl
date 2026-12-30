using NonlinearIdentification, Test
include(joinpath(@__DIR__,"..","examples","delayed_online.jl"))

@testset "Delivery clock and online direct QR" begin
    # Short-reference results from examples/verify_delayed_online.py.
    cases = ((1,1.,0x6abe2614da3a2139,[0.028584543575606,0.67072236421447,0.54243167138324]),
             (1,0.98,0x3db26d26d28526f0,[0.028564243190348,0.26384664195879,0.029937389971354]),
             (32,1.,0xecea7aa2b82e77cf,[0.028610172346078,0.67221922629301,0.54343160354462]),
             (32,0.98,0xfca24051c285e1ce,[0.029601086413632,0.34031181126444,0.031052165741809]))
    for (block,decay,digest,errors) in cases
        short = DelayedOnline.replay(4096,block,decay)
        @test short.rows == 8182 && short.counted == [736,16,240]
        @test short.checksum == digest
        @test short.rmse ≈ errors rtol=0 atol=1e-10
        long = DelayedOnline.replay(65536,block,decay)
        @info "delayed replay" long
        @test long.rows == 131062 && long.counted == [12256,16,4080]
        @test all(isfinite,long.rmse)
        @test long.qr_bytes == short.qr_bytes == (decay < 1 ? 784 : 704)
        @test long.replay_bytes == short.replay_bytes
    end
end
