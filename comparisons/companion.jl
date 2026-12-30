include("common.jl")
using .Matched
import NonlinearIdentification as NI

function compare()
    rs = records()
    ds = [NI.Experiment(r.y, permutedims(hcat(r.u,r.v)), 1.0; id="trial-$i")
          for (i,r) in enumerate(rs)]
    y1,y2,u1,u2,v1 = NI.Y(1),NI.Y(2),NI.U(1),NI.U(2),NI.U(1,2)
    terms = NI.Term[y1,y2,u1,u2,v1,u2*v1,y1*v1,y1*u1,u1^2,v1^2,NI.constant()]
    m = NI.fit(NI.NARX(terms), ds[1:2], NI.FROLS(max_terms=5))
    X, y = pool(rs)
    b = zeros(length(terms))
    indices = Int[]
    rss = sum(abs2,y)
    for (k,step) in enumerate(NI.selectionpath(m))
        push!(indices, step.index)
        b[indices] = step.coefficients
        prev = rss
        rss = verify_step(X,y,b,step.index,k,prev)
        @assert abs(step.rss-rss) < 1e-10
        @assert abs(step.err-(prev-rss)/sum(abs2,y)) < 1e-10
    end
    verify_final(b)
    evaluate("companion", b, rs[3])
    # Check the package's simulation separately from the common independent replay.
    test = ds[3]
    pred = NI.simulate(m, test.u; history=NI.prefix(test,2))
    @assert pred.status == :ok
    @assert only(NI.metrics(pred,test)).rmse < 1e-10
    println(NI.equation(m))
end
compare()
