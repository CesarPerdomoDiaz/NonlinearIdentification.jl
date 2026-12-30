include("common.jl")
using .Matched

rs = records()
X, y = pool(rs)
evaluate("linear_ls", [X[:,1:5] \ y; zeros(6)], rs[3]; exact=false)
evaluate("full_ls", X \ y, rs[3])
evaluate("exhaustive", oracle(X, y), rs[3])
println("Standalone arithmetic oracle only. External adapters run separately.")
