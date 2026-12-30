using LinearAlgebra
using Test

include("score.jl")
using .OxfordScoring

@assert Threads.nthreads() == BLAS.get_num_threads() == 1
println("Fabricated scoring checks on Julia ", VERSION)

# These are test doubles for the return contract, not acquisition or forecast code.
const methods = (:hold, :secant, :profile, :affine, :quadratic)
function fake(cell=3, run=1; n=22, pulse_at=14)
    y = fill(3.0, 1, n)
    age = zeros(n)
    age[[2, 9, 14, 19]] .= (0.05, 0.02, 0.01, 0.03)
    d = (; y, id="ID$(cell)_$(run)")
    r = (; d, age, source=collect(2:2:2n), times=collect(1:n) ./ 5 .- age,
         pulse=collect(1:n) .>= pulse_at, training=false)
    paths = Dict((h,m) => fill(3.5, n-10) for h in (0,1,5) for m in methods
                 if h != 0 || m !== :secant)
    paths[0,:hold] .= 3.0
    paths[5,:quadratic] .= 3.0
    paths[5,:quadratic][1:3] .= 5.0 # deliberately poor drive
    paths[1,:quadratic] .= 5.0     # deliberately poor secondary lead
    if run == 5
        paths[5,:quadratic][4:end] .= 3.25
        paths[5,:quadratic][end] = 3.5
    end
    replay_first = Dict{Symbol,Union{Nothing,Int}}(
        :hold => nothing, :profile => nothing, :affine => nothing, :quadratic => nothing)
    (; cell, run, r, paths, replay_first)
end

panel() = [fake(c, j; n=j == 5 ? 24 : 22) for c in 3:5 for j in 1:5]
reportof(e) = (; paths=e.paths, replay_first=e.replay_first)
panelentry(e) = (; e.cell, e.run, e.r, report=reportof(e))
scorefixture(e) = score_run(e.r, reportof(e); cell=e.cell, run=e.run)
function row(t; cell=3, run=1, h=5, method=:quadratic, phase=:pulse, offset=-1)
    only(a for a in t.rows if (a.cell, a.run, a.h, a.method, a.phase, a.offset) ==
                              (cell, run, h, method, phase, offset))
end
failure(t, h, m) = only(a for a in t.failures if a.h == h && a.method === m)

@testset "Oxford scorer, fabricated arrays only" begin
    @testset "Origin offsets, phase boundaries, sign, type 7 and clock" begin
        e = fake()
        e.paths[5,:quadratic] .= 3 .+ [0,0,0,-1,2,-3,4,-5,6,-7,8,-9] ./ 16
        t = scorefixture(e)
        @test isnothing(t.decision) && t.replay_complete
        @test length(t.rows) == 220 && length(t.failures) == 14
        @test only(t.timing).age_max == 0.05 && only(t.timing).ticks == 22
        p = row(t)
        @test (p.n, p.valid, p.failed) == (9, 9, 0)
        @test p.rmse ≈ sqrt(285/9)/16 && p.bias ≈ -5/144
        @test p.p99 ≈ 8.92/16 && p.maxabs == 9/16
        @test (p.valid_min, p.valid_max, p.valid_minabs, p.valid_maxabs) == (-9/16, 8/16, 1/16, 9/16)
        @test p.age_min == 0 && p.age_max == 0.03
        @test p.lead_min ≈ 0.98 && p.lead_max ≈ 1.01
        @test row(t; h=1).lead_min ≈ 0.17 && row(t; h=1).lead_max ≈ 0.23
        @test [row(t; phase=a).n for a in (:drive,:transition,:sustained,:pulse,:all)] == [3,5,4,9,12]
        @test [row(t; h=1, phase=a).n for a in (:drive,:transition,:sustained)] == [3,1,8]
        @test [row(t; h=0, phase=a).n for a in (:drive,:transition,:sustained)] == [3,1,8]
        @test ismissing(row(t; h=0).lead_min)
        @test [row(t; offset=i).n for i in 0:4] == [2,2,1,2,2]
        @test [row(t; phase=:transition, offset=i).bias for i in 0:4] == [-3,4,-5,-1,2] ./ 16
        @test row(t; phase=:transition, offset=3).p99 == 1/16
        emptyrow = row(t; phase=:drive, offset=4)
        @test emptyrow.n == emptyrow.failed == 0
        @test all(ismissing, (emptyrow.rmse, emptyrow.bias, emptyrow.p99, emptyrow.maxabs,
                              emptyrow.lead_max, emptyrow.valid_min))
        @test row(t; h=1, offset=0).n == row(t; h=1).n
        @test all(a -> a.n == a.valid+a.failed && a.failed == a.nonfinite+a.outside+a.stopped, t.rows)
    end

    @testset "Rolling failures can recover. Replay failures are absorbing" begin
        e = fake()
        e.paths[5,:affine][4:7] = [NaN, Inf, 0, 6]
        e.paths[0,:affine][6:end] .= NaN
        e.replay_first[:affine] = 16
        e.paths[0,:quadratic] .= NaN
        e.replay_first[:quadratic] = 11
        t = scorefixture(e)
        a = row(t; method=:affine)
        @test (a.valid,a.failed,a.outside,a.nonfinite,a.stopped) == (5,4,2,2,0)
        @test isinf(a.rmse) && isinf(a.p99) && ismissing(a.bias)
        @test failure(t, 5, :affine).first_failure == 14 && failure(t, 5, :affine).last_scored == 17
        @test failure(t, 5, :affine).nonfinite_ticks == [14,15]
        @test failure(t, 5, :affine).outside_ticks == [16,17]
        @test isnothing(failure(t, 5, :affine).stopped_from)
        @test row(t; method=:affine, phase=:sustained).rmse == 0.5
        replay = row(t; h=0, method=:affine)
        @test (replay.valid,replay.failed,replay.nonfinite,replay.stopped) == (2,7,1,6)
        @test failure(t, 0, :affine).first_failure == 16 && isinf(replay.rmse)
        @test failure(t, 0, :affine).stopped_from == 17
        @test row(t; h=0, method=:affine, phase=:drive).valid == 3
        f = failure(t, 0, :quadratic)
        @test t.replay_complete && f.evidence === :exact && f.first_failure == 11
        @test f.first_scored == 11 && f.failed == 12
        early = fake()
        early.paths[0,:quadratic] .= NaN
        early.paths[0,:profile] .= NaN
        early.replay_first[:quadratic] = 8
        early.replay_first[:profile] = 9
        for x in (0.0,6.0)
            edge = fake()
            edge.replay_first[:profile] = 11
            edge.paths[0,:profile][1] = x
            edge.paths[0,:profile][2:end] .= NaN
            a = row(scorefixture(edge);h=0,method=:profile,phase=:all)
            @test (a.outside,a.nonfinite,a.stopped) == (1,0,11)
            @test isinf(a.rmse)
        end
        known = scorefixture(early)
        @test known.replay_complete && failure(known,0,:quadratic).first_failure == 8
        @test failure(known,0,:profile).first_failure == 9
        @test failure(known,0,:quadratic).stopped_from == 11
        @test isempty(failure(known,0,:quadratic).nonfinite_ticks)
        @test row(known; h=0, phase=:all).stopped == 12
        @test row(known; h=0, method=:profile, phase=:all).stopped == 12
        @test_throws ArgumentError score_run(early.r,early.paths;cell=3,run=1)
        @test score_run(early.r,early.paths;cell=3,run=1,replay_first=early.replay_first).replay_complete
        @test_throws ArgumentError score_run(e.r, e.paths; cell=3,run=1,replay_first=Dict(:profile=>nothing))
    end

    @testset "Reported stops before, at and after the first scored tick" begin
        for (m, tick) in ((:profile,7), (:affine,10), (:quadratic,11), (:profile,12), (:affine,22))
            e = fake()
            e.replay_first[m] = tick
            e.paths[0,m][max(1,tick-10):end] .= NaN
            t = scorefixture(e)
            f = failure(t,0,m)
            a = row(t; h=0, method=m, phase=:all)
            @test t.replay_complete && f.first_failure == tick && f.evidence === :exact
            @test f.first_scored == max(11,tick) && f.last_scored == 22
            @test a.failed == 23-max(11,tick) && a.stopped == a.failed-Int(tick>=11)
            @test a.nonfinite == Int(tick>=11) && isinf(a.rmse)
        end
        bad = fake()
        bad.replay_first[:profile] = 7
        @test_throws ArgumentError scorefixture(bad) # stop missing from the mask
        bad.paths[0,:profile] .= NaN
        bad.paths[0,:profile][3] = 3.0
        @test_throws ArgumentError scorefixture(bad) # resumed suffix
        bad.paths[0,:profile][3] = NaN
        bad.replay_first[:profile] = 12
        @test_throws ArgumentError scorefixture(bad) # mask too early
        bad.replay_first[:profile] = nothing
        @test_throws ArgumentError scorefixture(bad) # false clean report
        bad.replay_first[:profile] = 6
        @test_throws ArgumentError scorefixture(bad) # initialization is outside replay
        bad.replay_first[:profile] = 23
        @test_throws ArgumentError scorefixture(bad) # outside record
        partial = fake()
        delete!(partial.replay_first, :hold)
        @test_throws ArgumentError scorefixture(partial)
        @test_throws ArgumentError score_run(partial.r, (; paths=partial.paths); cell=3, run=1)
        @test_throws ArgumentError score_panel([(; x.cell, x.run, x.r, x.paths) for x in panel()])
        invalidhold = fake()
        invalidhold.replay_first[:hold] = 12
        invalidhold.paths[0,:hold][2:end] .= NaN
        @test_throws ArgumentError scorefixture(invalidhold)
        conflict = panel()
        @test_throws ArgumentError score_panel([merge(x,(;report=reportof(x))) for x in conflict])
    end

    @testset "Pool samples before taking roots or quantiles" begin
        e = panel()
        e[1].paths[0,:affine][4:end] .= NaN
        e[1].replay_first[:affine] = 14
        e[10].paths[0,:profile] .= NaN
        e[10].replay_first[:profile] = 7
        t = score_panel(panelentry.(reverse(e)))
        @test t.replay_complete && count(a -> a.evidence === :exact, t.failures) == 2
        @test only(a.first_failure for a in t.failures if a.cell == 4 && a.evidence === :exact) == 7
        @test row(t;cell=4,run=0,h=0,method=:profile,phase=:all).stopped == 14
        @test length(t.rows) == 19*220 && length(t.timing) == 19 && length(t.failures) == 210
        @test t.decision.pass && t.decision.missed == 0 && length(t.decision.comparisons) == 12
        @test all(a -> a.win, t.decision.comparisons)
        @test [a.cell for a in t.decision.cells] == [3,4,5]
        @test all(a -> a.n == 47 && a.complete && a.pass, t.decision.cells)
        a = row(t; run=0)
        @test a.scope === :cell && a.n == 47 && a.bias ≈ 3/47
        @test a.rmse ≈ sqrt((10/16+1/4)/47) && a.p99 ≈ 0.385
        @test row(t; cell=0, run=0).n == 141 && row(t; cell=0, run=0).p99 == 0.5
        @test row(t; run=0, phase=:transition).n == 25
        @test [row(t; run=0,offset=i).n for i in 0:4] == [10,10,6,11,10]
        @test [row(t; cell=0,run=0,offset=i).n for i in 0:4] == [30,30,18,33,30]
        @test isinf(row(t; run=0, method=:affine, h=0).rmse)
        @test row(t; run=0, h=1).rmse > row(t; run=0, h=1, method=:hold).rmse
        @test row(t; run=0, phase=:drive).rmse > row(t; run=0, phase=:drive, method=:hold).rmse
    end

    @testset "Every cell, every comparator, both losses" begin
        tie = panel()
        for e in tie[11:15]
            e.paths[5,:profile] .= e.paths[5,:quadratic]
        end
        t = score_panel(tie)
        @test !t.decision.pass && t.decision.status === :no_win
        @test [a.primary_pass for a in t.decision.cells] == [true, true, false]
        @test [(a.cell,a.method) for a in t.decision.comparisons if !a.win] == [(5,:profile)]
        tail = panel()
        tail[6].paths[5,:quadratic][4] = 4.0 # one transition target
        v = score_panel(tail)
        @test !v.decision.pass
        @test all(a -> a.rmse_win && !a.tail_ok, filter(a -> a.cell == 4, v.decision.comparisons))
        @test row(v; cell=4,run=0,phase=:sustained).p99 < 0.5
        equality = panel()
        equality[1].paths[5,:quadratic][4] = 3.5
        q = score_panel(equality)
        @test q.decision.pass && row(q;run=0).p99 == row(q;run=0,method=:hold).p99
        absent = panel()
        absent[1].paths[5,:hold][6] = NaN
        gate = score_panel(absent).decision
        @test !gate.pass && !gate.primary_complete && gate.status === :rolling_miss
        secondary = panel()
        secondary[2].paths[1,:quadratic][1] = Inf
        g = score_panel(secondary).decision
        @test g.primary_pass && !g.pass && g.status === :rolling_miss
        @test [a.missed for a in g.cells] == [1,0,0]
        outside = panel()
        outside[2].paths[5,:quadratic][5] = 6.0
        h = score_panel(outside).decision
        @test h.outside == 1 && !h.pass && h.status === :rolling_miss
        @test [a.outside for a in h.cells] == [1,0,0]
        # A miss by a secondary comparator in the drive vetoes an otherwise clean win.
        veto = panel()
        veto[15].paths[1,:secant][2] = 0.0
        result = score_panel(veto)
        @test result.decision.primary_pass && result.decision.pass === false
        @test [a.pass for a in result.decision.cells] == [true,true,false]
        @test row(result; cell=5, run=5, h=1, method=:secant, phase=:drive).valid == 2
        @test row(result; cell=5, run=5, h=1, method=:secant, phase=:pulse).failed == 0
    end

    @testset "One TSV header, fixed width, join keys and lossless finite scores" begin
        es = panel()
        es[1].paths[1,:secant][[1,3]] = [0.0,6.0]
        es[1].paths[1,:secant][2] = NaN
        es[2].replay_first[:profile] = 8
        es[2].paths[0,:profile] .= NaN
        p = score_panel(panelentry.(es))
        io = IOBuffer()
        @test write_panel(io, p) === nothing
        lines = split(chomp(String(take!(io))), '\n')
        header = split(first(lines), '\t')
        @test length(lines) == 4181 && count(==(first(lines)), lines) == 1
        @test length(header) == 46 && allunique(header)
        @test header[1:8] == ["scope","cell","run","id","h","method","phase","offset"]
        rows = [split(line, '\t'; keepempty=true) for line in lines[2:end]]
        @test all(r -> length(r) == length(header), rows)
        @test allunique(Tuple(r[1:8]) for r in rows)
        ix = Dict(k => i for (i,k) in enumerate(header))
        @test all(r -> r[ix["panel_missed"]] == "3" && r[ix["panel_pass"]] == "0" &&
                       r[ix["panel_status"]] == "rolling_miss", rows)
        @test count(r -> !isempty(r[ix["evidence"]]), rows) == 210
        @test count(r -> r[ix["win"]] == "1", rows) == 12
        @test all(r -> r[ix["scope"]] != "cell" ||
                       r[ix["cell_pass"]] == (r[ix["cell"]] == "3" ? "0" : "1"), rows)
        @test all(zip(rows, p.rows)) do pair
            r, a = pair
            all((:rmse,:bias,:p99,:maxabs,:valid_min,:valid_max,:valid_minabs,
                 :valid_maxabs,:age_min,:age_max,:lead_min,:lead_max)) do k
                v = getproperty(a, k)
                field = r[ix[String(k)]]
                ismissing(v) ? isempty(field) : isequal(parse(Float64,field), v)
            end
        end
        b = only(r for r in rows if r[1:8] == ["run","3","1","ID3_1","1","secant","all","-1"])
        @test b[ix["outside_ticks"]] == "11,13" && b[ix["nonfinite_ticks"]] == "12"
        @test b[ix["rmse"]] == "Inf" && isempty(b[ix["bias"]])
        a = only(r for r in rows if r[1:8] == ["run","3","2","ID3_2","0","profile","all","-1"])
        @test a[ix["first_failure"]] == "8" && a[ix["stopped_from"]] == "11"
        @test_throws ArgumentError write_panel(io, scorefixture(fake()))
        @test position(io) == 0
    end

    @testset "Malformed fixtures cannot produce a panel decision" begin
        e = fake()
        @test_throws ArgumentError scorefixture(merge(e, (; cell=1)))
        for id in ("id3_1", "ID3_01", "ID3_1 ", "ID3_2", "ID4_1", "ID3_1.mat", :ID3_1)
            wrong = merge(e.r, (; d=merge(e.r.d, (; id))))
            @test_throws ArgumentError scorefixture(merge(e, (; r=wrong)))
        end
        @test_throws ArgumentError scorefixture(merge(e, (; r=merge(e.r, (; training=true)))))
        @test_throws ArgumentError scorefixture(merge(e, (; r=merge(e.r, (; pulse=falses(22))))))
        bad = fake()
        bad.paths[1,:hold] = [3.]
        @test_throws DimensionMismatch scorefixture(bad)
        missingpath = fake()
        delete!(missingpath.paths, (0,:hold))
        @test_throws ArgumentError scorefixture(missingpath)
        duplicate = panel()
        @test_throws ArgumentError score_panel(duplicate[1:14])
        duplicate[2] = duplicate[1]
        @test_throws ArgumentError score_panel(duplicate)
        duplicateid = panel()
        duplicateid[2] = merge(duplicateid[2], (; r=duplicateid[1].r))
        @test_throws ArgumentError score_panel(duplicateid)
    end
end
