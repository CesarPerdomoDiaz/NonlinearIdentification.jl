# julia --startup-file=no --project=. -O1 perf/bartlett_windows.jl
# Stress bandwidth much longer than most of the records. The long
# reference record is silent. Every other record contains one score.
# This isolates window accumulation from regression and factorization.
using NonlinearIdentification, LinearAlgebra, Test
BLAS.set_num_threads(1)
println((version=VERSION, os=Sys.KERNEL, arch=Sys.ARCH, processor=Sys.CPU_NAME,
         threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads()))

function measure_hac(n; repeats=5)
    counts = [n+1;fill(1,n)]
    lags = n
    scores = zeros(2,sum(counts))
    for j in 1:n
        scores[1,n+1+j] = isodd(j) ? 1.0 : -1.0
        scores[2,n+1+j] = j % 4 < 2 ? 0.25 : -0.25
    end
    f = () -> NonlinearIdentification._bartlett_covariance(scores,counts,lags)
    C = f()
    times = sort([(@elapsed f()) for i in 1:repeats])
    reference = Diagonal([n, n/16])
    @test Symmetric(C) ≈ reference rtol=4eps()
    println((;n, targets=sum(counts), lag=lags, records=length(counts),
             maxrel=maximum(abs,C-reference)/n, median_seconds=times[cld(repeats,2)],
             allocated=@allocated(f())))
end

for n in (256,1024,4096)
    measure_hac(n)
end
