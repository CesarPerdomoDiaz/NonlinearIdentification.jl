include("../common.jl")
using .Matched
import CompressedSensing as CS
println("CompressedSensing ", pkgversion(CS))

function forward(X,y)
    previous = Int[]
    rss = sum(abs2, y)
    b = zeros(size(X,2))
    for k in 1:5
        b .= collect(CS.fr(X, y; sparsity=k))
        support = findall(!iszero, b)
        @assert length(support) == k
        added = only(setdiff(support, previous))
        rss = verify_step(X, y, b, added, k, rss)
        previous = support
    end
    verify_final(b)
    return b
end

rs = records()
X, y = pool(rs)
evaluate("compressed_forward", forward(X, y), rs[3])
