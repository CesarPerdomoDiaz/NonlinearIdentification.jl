# Run in a fresh process with one Julia and one BLAS thread. Includes
# the returned table in allocations. Timing is descriptive host evidence.
using NonlinearIdentification, LinearAlgebra, Random, Test

function measure(training, probe, spec, blockrows, preprocess, probe_leverage)
    run() = design_report(spec,training;probe,blockrows,preprocess,probe_leverage)
    report = run()
    bytes = @allocated run()
    elapsed = minimum(@elapsed(run()) for _ in 1:3)
    println((;blockrows,preprocess,probe_leverage,rank=report.rank,
             n=length(report.probes),retained=Base.summarysize(report.probes),
             allocated=bytes,best_seconds=elapsed))
    report.probes
end

function check_probes()
    println((;julia=VERSION,cpu=Sys.CPU_NAME,os=Sys.KERNEL,
             threads=Threads.nthreads(),blas_threads=BLAS.get_num_threads()))
    rng = MersenneTwister(100)
    train = Experiment(randn(rng,800),randn(rng,800),1.)
    probe = Experiment(randn(rng,50001),randn(rng,50001),1.)
    spec = NARX(ylags=1:2,ulags=1:2,basis=PolynomialBasis(2))
    @testset "Probe row identity and full-rank geometry" begin
        for preprocess in (:none,:standardize), lev in (false,true)
            dense = measure(train,probe,spec,0,preprocess,lev)
            streamed = measure(train,probe,spec,64,preprocess,lev)
            @test length(dense) == length(streamed) == length(probe)-2
            @test all(zip(dense,streamed)) do (a,b)
                a.trial == b.trial && a.target == b.target &&
                    !a.unseen_column && !b.unseen_column &&
                    max(a.relative_residual,b.relative_residual) < 1e-12
            end
            if lev
                @test all(zip(dense,streamed)) do (a,b)
                    isapprox(a.leverage,b.leverage;rtol=1e-11,atol=1e-14)
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_probes()
end
