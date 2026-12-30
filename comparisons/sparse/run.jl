include("../common.jl")
using .Matched
import DataDrivenSparse as DDS
println("DataDrivenSparse ", pkgversion(DDS))
rs = records()
X, y = pool(rs)
# Direct matrix API expects features by observations. No default basis transform.
B, thresholds, iterations = DDS.STLSQ([0.05],0.0)(permutedims(X), permutedims(y))
println("thresholds=", thresholds, " iterations=", iterations)
b = vec(B)
evaluate("sciml_stlsq", b, rs[3])
verify_final(b)
