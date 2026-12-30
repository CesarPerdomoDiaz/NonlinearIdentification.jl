# When does storing a design in Float32 spoil its standard errors? Synthetic designs only.
# julia --project=. perf/stored_design.jl
# Reference: classical standard errors of the design before it was rounded,
# from a QR factorization in 256-bit arithmetic without the package.
using LinearAlgebra, NonlinearIdentification, Printf, Random

function reference(X, y)
    A = BigFloat.(X)
    F = qr(A)
    R = F.R[1:size(A,2),:]
    r = y - A*(R\(Matrix(F.Q)'*y))
    Float64.(sqrt.(sum(abs2,inv(UpperTriangular(R));dims=2)[:]).*norm(r)./sqrt(big(size(A,1)-size(A,2))))
end
worst(X, y, truth) = maximum(abs.(ols_uncertainty(Float32.(X),y;rtol=size(X,1)*eps()).stderr./truth .- 1))
accepted(X, y) = try ols_uncertainty(Float32.(X),y); "accepted" catch err; err isa ArgumentError || rethrow(); "refused" end
ratio(X) = (A = Float64.(Float32.(X)); s = svdvals(A./norm.(eachcol(A))'); last(s)/first(s)/size(X,2)/eps(Float32))

setprecision(256) do
    println("Columns x and x + g*z")
    for n in (200,2000), g in (1e-5,1e-6,1e-7,3e-8,1e-8)
        errors = map(4431:4440) do seed
            rng = Xoshiro(seed)
            x, z, y = 1 .+ rand(rng,n), randn(rng,n), randn(rng,n)
            X = [x x .+ g.*z]
            worst(X,y,reference(X,y)), accepted(X,y)
        end
        e = sort(first.(errors))
        @printf("  n=%-5d g=%.0e  error %.1e to %.1e  %s\n",n,g,first(e),last(e),join(unique(last.(errors)),", "))
    end
    println("Regressors in other units, 400 rows, stored in Float32")
    rng = Xoshiro(4441)
    w, o, y = rand(rng,400), ones(400), randn(rng,400)
    T, rpm, P = 280 .+ 40w, 1000 .+ 5000w, 9e4 .+ 2e4w
    for (name,X) in ("1, T, T^2 in K" => [o T T.^2], "1, rpm, rpm^2" => [o rpm rpm.^2], "1, P, P^2 in Pa" => [o P P.^2],
                     "1, 100 nm in m" => [o 1e-7.*randn(rng,400)], "1, 20 MHz in Hz" => [o 2e7 .+ 1e6w])
        @printf("  %-16s error %.1e, singular value %.0f times the threshold  %s\n",name,worst(X,y,reference(X,y)),ratio(X),accepted(X,y))
    end
    println("Long records in other units, default tolerance, error of the standard errors")
    for n in (400,2000,20_000,100_000)
        w, o, y = rand(rng,n), ones(n), randn(rng,n)
        P, C = 9e4 .+ 2e4w, 1e-11 .* (1 .+ 0.05randn(rng,n))
        for (name,X) in ("1, P, P^2 in Pa" => [o P P.^2], "1, 10 pF in F" => [o C]), T in (Float64,Float32)
            truth = reference(T.(X),y)
            @printf("  n=%-7d %-16s %-8s %.1e\n",n,name,T,maximum(abs.(ols_uncertainty(T.(X),y).stderr./truth .- 1)))
        end
    end
end
println("3,000 random designs with columns in units from 1e-15 to 1e15, against the same design without units")
let rng = Xoshiro(4442), error = 0.0, refused = 0
    for _ in 1:3000
        n, p = rand(rng,(30,200)), rand(rng,2:5)
        X, y, units = randn(rng,n,p)*(I+2randn(rng,p,p)), randn(rng,n), 10.0.^(30rand(rng,p).-15)
        a = ols_uncertainty(X,y)
        b = try ols_uncertainty(X.*units',y) catch err; err isa ArgumentError || rethrow(); refused += 1; continue end
        error = max(error,maximum(abs.(b.stderr.*units./a.stderr .- 1)))
    end
    @printf("  refused %d, standard errors within %.1e\n",refused,error)
end
