include("../common.jl")
using .Matched
import ControlSystemIdentification as CSI
println("ControlSystemIdentification ", pkgversion(CSI))
rs = records()
X, y = pool(rs)
ds = [CSI.iddata(r.y, permutedims(hcat(r.u,r.v)), 1.0) for r in rs[1:2]]
G = CSI.arx(ds, 2, [2,1]; inputdelay=[1,1])
w = first(CSI.params(G))
@assert w ≈ (X[:,1:5] \ y)
evaluate("juliacontrol_arx", [w; zeros(6)], rs[3]; exact=false)

# The six extra columns and the recursive replay are user-written glue.
blocks = [CSI.getARXregressor(d,2,[2,1]; inputdelay=[1,1]) for d in ds]
z = reduce(vcat, first.(blocks))
A = reduce(vcat, [expand(last(pair)) for pair in blocks])
@assert A == X && z == y
evaluate("juliacontrol_expanded_ls", A \ z, rs[3])
