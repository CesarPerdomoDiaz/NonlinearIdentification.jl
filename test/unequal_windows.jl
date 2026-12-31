using Test, LinearAlgebra, NonlinearIdentification

@testset "Bartlett windows on unequal records" begin
    # Window advances past a large score before the other component starts.
    # No high/low pair with the first row is admissible. The five admissible
    # weights around the center of row five have total 1 + 2*(2/3 + 1/3) = 3.
    d = 2.0^-54
    scores = [1.0 d d d d d d; 0 0 0 0 1.0 0 0]
    c = NonlinearIdentification._bartlett_covariance(scores, [7], 2)
    @test c[1, 2] ≈ 3d rtol = 4eps()

    # Thousands of singletons and a single long silent run. Within-run
    # lag products are all zero. A long bandwidth changes no diagonal.
    for n in (16, 256, 1024)
        counts = [n + 1;fill(1, n)]
        A = zeros(2, sum(counts))
        for j in 1:n
            A[1, n + 1 + j] = isodd(j) ? 1.0 : -1.0
            A[2, n + 1 + j] = j % 4 < 2 ? 0.25 : -0.25
        end
        expected = Diagonal([n, n / 16])
        for lag in (1, 7, n - 1, n)
            G = NonlinearIdentification._bartlett_covariance(A, counts, lag)
            @test Symmetric(G) ≈ expected rtol = 4eps()
        end
    end

    # Compare against a separately constructed rational Toeplitz kernel.
    # In particular check both sides of record length = L+1.
    counts = [1, 2, 7, 3, 1, 13, 16, 2]
    A = BigInt[
        i == 1 ? (-1)^j : ((17i * j + j^2) % 31 - 15)
            for i in 1:4, j in 1:sum(counts)
    ]
    for L in 0:(maximum(counts) - 1)
        W = zeros(BigInt, sum(counts), sum(counts))
        k = 0
        for n in counts
            for i in 1:n, j in 1:n
                W[k + i, k + j] = max(0, L + 1 - abs(i - j))
            end
            k += n
        end
        reference = A * W * A'
        C = NonlinearIdentification._bartlett_covariance(A, counts, L; normalize = false)
        @test Symmetric(C) == reference
        G = NonlinearIdentification._bartlett_covariance(Float64.(A), counts, L)
        @test Symmetric(G) ≈ Float64.(reference .// (L + 1)) rtol = 8eps()
    end
end
