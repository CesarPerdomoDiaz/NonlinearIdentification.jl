# Cross-language replay of docs/paired_studies.md.
if !isdefined(@__MODULE__, :WeightedPilot)
    include("weighted_pilot.jl")
end
module WeightedAblation
using LinearAlgebra
import ..WeightedPilot as W
import ..FeedbackPilot as P

# SK, QK, SR, QR at truth and departure, then discordant detections
# for SK-QK, SR-QR, SR-SK, QR-QK. Fast then slow within each cell.
const EXPECTED = [
    26 34 21 19 219 191 78 51 28 29 177 174
    21 28 26 24 25 29 32 22 18 26 43 43
    26 34 21 19 219 191 78 51 28 29 177 174
    21 28 26 24 25 29 32 22 18 26 43 43
    24 23 25 24 182 153 186 156 31 32 14 15
    17 25 19 25 21 23 24 25 24 25 9 8
    24 23 25 24 182 153 186 156 31 32 14 15
    17 25 19 25 21 23 24 25 24 25 9 8
    21 31 29 36 484 484 278 261 0 17 222 239
    24 27 17 28 126 108 72 53 22 23 114 101
    21 31 29 36 484 484 278 261 0 17 222 239
    25 27 17 28 126 108 72 53 22 23 114 101
    22 23 22 23 468 468 469 469 0 0 3 3
    22 25 25 25 67 56 71 55 25 30 12 9
    22 23 22 23 468 468 469 469 0 0 3 3
    23 26 25 25 68 57 71 55 25 30 13 10
]
const COMPARISONS = ((1,2),(3,4),(3,1),(4,2))

function scores(Z,data,w)
    result = Matrix{Float64}(undef,20,8)
    for k in 1:2
        e = view(data.E,:,k)
        for (i,weights) in enumerate((w,inv.(abs2.(view(data.sigma,:,k)))))
            j = 4*(k-1)+2*i-1
            v = (Z.^2)'*weights
            all(x -> isfinite(x) && x>0,v) || error("invalid assignment norm")
            result[:,j] = -(Z'*(weights.*e)) ./ sqrt.(v)
            result[:,j+1] = abs2.(view(result,:,j))
        end
    end
    all(isfinite,result) || error("invalid assignment score")
    result
end

function replay()
    beta = W.calibrate()
    bits = falses(512,8,16)
    P.panels!(20270201,512) do i,c,r,reset,fast,slow
        w = W.weights(P.CELLS[c][2])
        for (a,data) in enumerate((fast,slow))
            Z = W.projections(r,reset,W.POLES[a],beta[c,a])
            M = scores(Z,data,w)
            k = 2*(c-1)+a
            for j in 1:8
                bits[i,j,k] = M[1,j] > maximum(view(M,2:20,j))
            end
        end
    end
    counts = [count(view(bits,:,j,k)) for k in 1:16,j in 1:8]
    @assert counts == EXPECTED[:,1:8]
    contrasts = [P.contrast(bits[:,4+a,k],bits[:,4+b,k]) for k in 1:16,(a,b) in COMPARISONS]
    @assert map(x->x.discordant,contrasts) == EXPECTED[:,9:12]
    reset = [P.contrast(bits[:,4+j,k],bits[:,4+j,k+2]) for k in (1,2,5,6,9,10,13,14),j in 1:4]
    @assert all(reset[i,j].discordant == (i==8 && j<=2 ? 1 : 0) for i in 1:8,j in 1:4)
    null_pass = map(x->0.02<=x/512<=0.08,counts[:,1:4])
    power_pass = counts[:,5:8] ./ 512 .>= 0.8
    @assert all(null_pass) && count(power_pass)==12 && !any(power_pass[2:2:end,:])
    (;counts,contrasts,reset,null_pass,power_pass,intervals=P.wilson.(counts,512))
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    WeightedAblation.BLAS.set_num_threads(1)
    println(WeightedAblation.replay())
end
