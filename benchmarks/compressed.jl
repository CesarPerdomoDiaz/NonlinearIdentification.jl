# Optional. Rebuild the design independently, with identical row masks.
push!(LOAD_PATH,joinpath(@__DIR__,"..","comparisons","forward"))
import CompressedSensing as CS
pkgversion(CS) == v"1.0.1" || error("Instantiate comparisons/forward as documented.")

function independent_design(d,n)
    linear = hcat([v[j,n+1-l:end-l] for v in (d.y,d.u) for l in 1:2 for j in axes(v,1)]...)
    k = size(d.u,1)==3 ? [1,2,3,7,8,9] : [1,2,3,4]
    pairs = [linear[:,i] .* linear[:,j] for i in k for j in k if i<=j]
    hcat(ones(length(d)-n),linear,pairs...),permutedims(d.y[:,n+1:end])
end

function compressedfit(spec,train,n,budget)
    blocks = independent_design.(train,n)
    X = reduce(vcat,first.(blocks))
    Yout = reduce(vcat,last.(blocks))
    # Avoid a quadratic row-sized Givens buffer in the upstream solver.
    b = map(eachcol(Yout)) do y
        R = qr!(hcat(X,y)).R
        B,z = R[:,1:end-1],R[:,end]
        coef = collect(CS.fr(B,z; sparsity=budget))
        @assert isapprox(norm(X*coef-y),norm(B*coef-z);rtol=1e-8,atol=1e-9)
        coef
    end
    fitted(spec,train,length(b)==1 ? only(b) : b)
end

