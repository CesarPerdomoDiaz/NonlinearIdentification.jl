using Test, NonlinearIdentification

@testset "Overlapping direct errors and repeated units" begin
    # Four visits, two per unit. Two-step errors share consecutive shocks.
    # Within-unit duplication deliberately violates independent records.
    shock = [0, 1, 1, 1, 0]
    err = shock[1:4] + shock[2:5]
    signs = [1, -1, 1, -1]
    units = [:A, :B, :A, :B]
    types = (Float32, Float64, Float64, Float32)
    visits = [Experiment(types[i].([0;0;signs[i] * err]), nothing, 1.0; id = "v$i") for i in 1:4]
    influence = [(s * x) // 16 for s in signs, x in err]
    # Explicit dense pair sum, independent of the moving-window implementation.
    function exact_bartlett(L)
        sum(
            influence[r, i] * influence[r, j] * (max(0, L + 1 - abs(i - j)) // (L + 1))
                for r in 1:4, i in 1:4, j in 1:4
        )
    end
    ref = exact_bartlett.((0, 1, 2, 3))
    @test ref == (5 // 32, 9 // 32, 35 // 96, 53 // 128)
    for L in 0:3
        h = hac_uncertainty(NARX([constant()]), visits; horizon = 2, lags = L)
        @test (h.nrows, h.dof, h.warmup, h.horizon) == (16, 15, 2, 2)
        @test abs(only(h.coefficients)) <= 16eps(Float64)
        @test only(h.covariance) ≈ Float64(ref[L + 1]) rtol = 64eps(Float64)
        @test only(h.stderr) ≈ sqrt(Float64(ref[L + 1])) rtol = 64eps(Float64)
    end
    visit_sum = vec(sum(influence; dims = 2))
    by_visit = sum(abs2, visit_sum)
    by_unit = sum(sum(visit_sum[units .== u])^2 for u in unique(units))
    @test (by_visit, by_unit) == (9 // 16, 9 // 8)
    @test maximum(ref) < by_visit < by_unit
    println("Bartlett L=0:3 ", ref, ", CR0 by visit ", by_visit, ", CR0 by unit ", by_unit)
end

@testset "Grouped run scores with a changed arithmetic policy" begin
    # A single fixed candidate. Only the first input in each visit contributes.
    train = [
        Experiment(Float32[0, 0, 1, 0], Float32[s, 0, 0, 0], 1.0; id = "t$i")
            for (i, s) in enumerate((1, -1, 1, -1))
    ]
    visit(T, id, x) = Experiment(zeros(T, 4), T[x, 0, 0, 0], 1.0; id)
    cal = [
        visit(Float32, "a1", 4097), visit(Float32, "b1", 1),
        visit(Float32, "a2", 1), visit(Float64, "b2", 4097),
    ]
    b = calibrate_runs(
        (square = NARX([U(1)^2]),), train, cal; horizon = 2,
        training_units = ["T", "U", "T", "U"],
        calibration_units = ["A", "B", "A", "B"], visits = 2, level = 1 // 3
    )
    beta = only(only(b.selection.model.model.equations).coefficients)
    @test beta isa Float32 && beta > 0
    x32 = Float64(beta * (4097.0f0^2))
    x64 = Float64(beta) * (4097.0^2)
    @test b.scores == [x32, x64]
    @test b.rank == 1 && b.radius == x32 < x64
    @test b.score_units == ["A", "B"] && b.visits == 2
    narrow = run_interval(b, visit(Float32, "live32", 4097); origin = 1, unit = "C")
    wide = run_interval(b, visit(Float64, "live64", 4097); origin = 1, unit = "D")
    @test narrow.status === wide.status === :ok
    @test (only(narrow.values), only(wide.values)) == (x32, x64)
    @test only(narrow.lower) <= 0 < only(wide.lower)
    println(
        "Grouped scores ", b.scores, ", coefficient ", beta, ", radius ", b.radius,
        ", lower bounds ", (only(narrow.lower), only(wide.lower))
    )
end
