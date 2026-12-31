# Fragments of one interrupted run must not become separate validation
# groups in silence.
module FragmentGroupTests
using Test, Random, NonlinearIdentification

const CANDIDATES = (mean = NARX([constant()]), driven = NARX([constant(), U(1)]))
const PAIRS = [(spec, LeastSquares()) for spec in values(CANDIDATES)]
const SHARED = r"pieces of the same run.*optimistic|pieces of the same run.*holdout"

# A run with its own gain loses one sample after every 12.
function interrupted(rng, id; parts = 3)
    n = 13parts - 1
    u = randn(rng, n)
    y = [0.0;(1 + randn(rng)) .* u[1:(end - 1)]] .+ 0.1randn(rng, n)
    y[13:13:end] .= NaN
    return split_gaps(y, u, 1.0; id).records
end

# Every function that turns records into groups or units on its own.
calls(records; kw...) = (
    () -> tune(PAIRS, records; kw...),
    () -> compare_direct(CANDIDATES, records; horizon = 1, kw...),
    () -> selection_stability(CANDIDATES, records; horizon = 1, draws = 3, kw...),
    () -> calibrate_runs(CANDIDATES, records, whole; horizon = 1, level = 1 // 2, kw...),
    () -> assess_direct(
        CANDIDATES, records; horizon = 1,
        holdout = haskey(kw, :groups) ? last(kw[:groups]) : last(records).id, kw...
    ),
)

const whole = [Experiment(randn(Xoshiro(i), 12), randn(Xoshiro(100 + i), 12), 1.0; id = "whole-$i") for i in 1:3]

@testset "Fragmented runs warn without groups and stay quiet with them" begin
    rng = Xoshiro(5520200)
    for repetition in 1:20
        runs = ["run $i" for i in 1:3]
        records = reduce(vcat, interrupted(rng, id) for id in runs)
        shuffle!(rng, records)
        groups = [first(split(d.id, '[')) for d in records]
        for f in calls(records)
            @test_logs (:warn, SHARED) f()
        end
        for f in calls(records; groups)
            @test_logs f()
        end
    end
end

@testset "Only shared split_gaps sources raise the warning" begin
    rng = Xoshiro(5520201)
    record(id, n = 12) = Experiment(randn(rng, n), randn(rng, n), 1.0; id)
    quiet(records) = @test_logs compare_direct(CANDIDATES, records; horizon = 1)
    warns(records) = @test_logs (:warn, SHARED) compare_direct(CANDIDATES, records; horizon = 1)
    # One fragment per run, ordinary IDs, and brackets that are no row range
    # of the record.
    quiet([record("A[1-12]"), record("B[1-12]"), record("C[14-25]")])
    quiet([record("trial-1"), record("trial-2"), record("trial-3")])
    quiet([record("rig[1]"), record("rig[2]")])
    quiet([record("rig[1-2]"), record("rig[3-4]")])
    quiet([record("rig[0-11]"), record("rig[25-14]")])
    # A piece cut from a fragment has fewer rows than its ID says.
    warns([record("A[1-20]"), record("A[22-40]"), record("B[1-12]")])
    quiet([record("A[1-20]"), record("B[22-40]"), record("C[1-11]")])
    quiet([record("rig[1-99999999999999999999]"), record("rig[2-99999999999999999999]")])
    # The two visits have one fragment each. Their own IDs contain ranges.
    quiet([record("rig[1-2][1-12]"), record("rig[3-4][1-12]")])
    warns([record("A[1-12]"), record("A[14-25]"), record("B[1-12]")])
    warns([record("rig[1-2][1-12]"), record("rig[1-2][14-25]")])
    warns([record("[x][1-12]"), record("[x][14-25]")])
    warns([record("two\nlines[1-12]"), record("two\nlines[14-25]")])
    # A source name can end in a range that holds one fragment but not the other.
    warns([record("rig[1-20][1-15]", 15), record("rig[1-20][17-60]", 44)])
    # These two may be nested splits of "rig". The names alone cannot tell.
    warns([record("rig[1-20][1-15]", 15), record("rig[21-40][1-15]", 15)])
    # Splitting a fragment again nests the ranges.
    y = randn(rng, 60)
    y[[13, 31, 45]] .= NaN
    outer = split_gaps(y, y, 1.0; id = "log").records
    z = copy(vec(outer[4].y))
    z[8] = NaN
    inner = split_gaps(z, z, 1.0; id = outer[4].id).records
    @test first(inner).id == "log[46-60][1-7]"
    warns([outer[1], first(inner)])
    # A piece carries the label of its run. Whole runs from one table share nothing, pieces of one run do.
    audit = split_gaps(randn(rng, 48), randn(rng, 48), 1.0; runs = repeat([:A, :B, :C]; inner = 16))
    quiet(audit.records)
    warns(split_gaps(randn(rng, 48), [randn(rng, 20);NaN;randn(rng, 27)], 1.0; runs = repeat([:A, :B, :C]; inner = 16)).records)
    @test_logs compare_direct(CANDIDATES, audit.records; audit.groups, horizon = 1)
    @test_logs tune(PAIRS, outer[2]; split = :chronological, cutoffs = 9)
    @test_logs assess_direct(CANDIDATES, audit; holdout = :C, horizon = 1)
end

@testset "Calibration units need their own check" begin
    rng = Xoshiro(5520202)
    a, b, c = (interrupted(rng, id; parts = 4) for id in ("a", "b", "c"))
    calibrate(train, cal; kw...) = calibrate_runs(CANDIDATES, train, cal; horizon = 1, level = 1 // 2, kw...)
    unit = r"same run.*Calibration units"
    # Two fragments of one run are no independent calibration units, and a
    # run cannot supply both training and calibration.
    @test_logs (:warn, unit) calibrate(whole, a)
    @test_logs (:warn, unit) calibrate([a[1], b[1]], [a[2], c[1]])
    @test_logs (:warn, unit) calibrate([a[1], a[2], b[1]], c[1:2]; groups = [:a, :a, :b])
    @test_logs (:warn, unit) (:warn, SHARED) match_mode = :any calibrate([a[1], a[2], b[1]], [a[3], c[1]])
    @test_logs calibrate([a[1], b[1]], [c[1], whole[1]])
    # Two pieces of one run beside two whole runs are no like units.
    labels = (training_units = [:a, :a, :b, :b], calibration_units = [:c, :c, :w, :w], visits = 2)
    @test_logs (:warn, r"start at different samples of their runs, from 1 to 14") calibrate([a[1:2];b[1:2]], [c[1:2];whole[1:2]]; labels...)
    d = interrupted(rng, "d"; parts = 4)
    @test_logs calibrate([a[1:2];b[1:2]], [c[1:2];d[[2, 1]]]; labels...)
end

@testset "A band holds for the part of a run that it scored" begin
    # A piece after a gap is a later part of its run, and a run can change with time.
    rng = Xoshiro(5520206); lost(id, k) = (y = randn(rng, 40); y[k] = NaN; split_gaps(y, randn(rng, 40), 1.0; id).records)
    first12(id, k) = Experiment(first(lost(id, k)), 1:12); last12(id, k) = Experiment(last(lost(id, k)), 1:12)
    train = [Experiment(randn(rng, 12), randn(rng, 12), 1.0; id = "t$i") for i in 1:3]
    calibrate(cal; kw...) = calibrate_runs(CANDIDATES, train, cal; horizon = 1, level = 1 // 2, kw...)
    differ = r"start at different samples of their runs, from 1 to 6\. .*cut by the same rule"
    @test last12("x", 5).id == "x[6-40][1-12]"
    @test_logs (:warn, differ) calibrate([first12("a", 30), last12("b", 5)])
    @test_logs (:warn, differ) calibrate([whole[1], last12("b", 5)])
    units = (training_units = 1:3, calibration_units = [4, 5], visits = 1)
    @test_logs (:warn, differ) calibrate([first12("a", 30), last12("b", 5)]; units...)
    # All pieces from one sample on, whichever it is, and then a record from another one.
    late, early = r"starts at sample 6 of its run, those of the calibration at 1\.", r"starts at sample 1 of its run, those of the calibration at 6\."
    # Another name does not change where a piece starts, and a scaling neither.
    @test_logs (:warn, differ) calibrate([whole[1], Experiment(last(lost("b", 5)), 1:12; id = "new name")])
    s = fit_scaling(train); @test apply_scaling(s, last12("b", 5)).origin.start == 6 == undo_scaling(s, apply_scaling(s, last12("b", 5))).origin.start
    for (cal, same, other, message) in (
            (whole[1:2], first12("n", 30), last12("m", 5), late),
            (last12.(["a", "b"], 5), last12("n", 5), first12("m", 30), early),
            ([Experiment(d, 1:12) for d in last12.(["a", "b"], 5)], last12("n", 5), whole[3], early),
        )
        band = @test_logs calibrate(cal)
        @test_logs assess_run(band, same)
        @test_logs run_interval(band, same; origin = 5)
        @test_logs (:warn, message) assess_run(band, other)
        @test_logs (:warn, message) run_interval(band, other; origin = 5)
        grouped = @test_logs calibrate(cal; units...)
        @test_logs assess_unit(grouped, [same]; unit = 6)
        @test_logs (:warn, message) assess_unit(grouped, [other]; unit = 6)
    end
    # A loop over the origins of a record gets one warning.
    band = calibrate(whole[1:2]); piece = last12("m", 5)
    @test_logs (:warn, late) foreach(o -> run_interval(band, piece; origin = o), 2:11)
    # The growing prefix of one run counts as one record, another band and another run do not.
    long = last(lost("live", 5)); prefixes(d, band) = foreach(o -> run_interval(band, Experiment(d, 1:o)), 2:11)
    @test_logs (:warn, late) prefixes(long, band)
    other = calibrate(whole[2:3]); @test_logs (:warn, late) (:warn, late) (prefixes(long, band); prefixes(long, other))
    @test_logs (:warn, late) (:warn, late) (prefixes(long, band); prefixes(last(lost("next", 5)), band))
    # Units that start differently were named at the calibration. A start between theirs can come from the same rule.
    mixed = @test_logs (:warn, r"from 4 to 9") calibrate([last12("a", 3), last12("b", 8)])
    for k in (3, 5, 8)
        d = last12("p$k", k); @test_logs (assess_run(mixed, d); run_interval(mixed, d; origin = 5))
    end
    for (d, k) in ((whole[3], 1), (last12("r", 9), 10)), use in (d -> assess_run(mixed, d), d -> run_interval(mixed, d; origin = 5))
        @test_logs (:warn, Regex("starts at sample $k of its run, those of the calibration at 4 to 9. The band holds for new runs that are cut by the same rule")) use(d)
    end
    # Each visit has a range of its own: first visits from the start of their runs, second ones after a gap of any place.
    piece(id, k) = k == 1 ? first12(id, 30) : last12(id, k - 1)
    twice(rig, k) = [piece("$rig-1", 1), piece("$rig-2", k)]
    spread_ = @test_logs (:warn, r"from 1 to 9") calibrate([twice("old1", 6);twice("old2", 9)]; training_units = [4, 4, 5], calibration_units = [1, 1, 2, 2], visits = 2)
    @test_logs assess_unit(spread_, twice("new", 7); unit = 3)
    @test_logs assess_run(spread_, piece("q7", 7); unit = 3)
    for (visits_, said) in (([piece("n1", 1), piece("n2", 1)], "1"), ([piece("n3", 7), piece("n4", 8)], "7 and 8"))
        @test_logs (:warn, Regex("starts at sample $said of its run, those of the calibration at 1 and 6 to 9")) assess_unit(spread_, visits_; unit = 3)
    end
    @test_logs (:warn, r"starts at sample 4 of its run, those of the calibration at 1 and 6 to 9") assess_run(spread_, piece("q4", 4); unit = 3)
    # Runs from one table share a source, and each gets its warning.
    later = split_gaps(randn(rng, 60), randn(rng, 60), 1.0; runs = repeat([:A, :B, :C]; inner = 20)).records; parts = [Experiment(d, 6:17) for d in later]
    @test_logs (:warn, late) (:warn, late) (:warn, late) foreach(d -> foreach(o -> run_interval(band, Experiment(d, 1:o)), 2:11), parts)
    # Two early parts are no early and late one.
    visits(rig, ks) = [k == 1 ? first12("$rig-$i", 30) : last12("$rig-$i", 5) for (i, k) in enumerate(ks)]
    pairs = @test_logs calibrate(visits("old", (1, 6, 1, 6)); training_units = [4, 4, 5], calibration_units = [1, 1, 2, 2], visits = 2)
    @test_logs assess_unit(pairs, visits("new", (6, 1)); unit = 3)
    @test_logs (:warn, r"starts at sample 1 of its run, those of the calibration at 1 and 6") assess_unit(pairs, visits("new", (1, 1)); unit = 3)
    @test_logs assess_run(pairs, last12("q", 5); unit = 3)
    # Runs from one table start at different rows of it. Names with brackets are no pieces.
    table = split_gaps(randn(rng, 48), randn(rng, 48), 1.0; runs = repeat([:A, :B, :C, :D]; inner = 12))
    @test [d.origin.start for d in table.records] == [1, 1, 1, 1]
    band = @test_logs calibrate(table.records[1:2]; units...)
    @test_logs assess_unit(band, table.records[3:3]; unit = 6)
    @test_logs calibrate([Experiment(randn(rng, 12), randn(rng, 12), 1.0; id) for id in ("rig[10-90]", "oven[20-100]", "rig[7]")])
    y = randn(rng, 120); y[[5, 65, 97]] .= NaN; runs = repeat([:A, :B, :C]; inner = 40)
    table = split_gaps(y, randn(rng, 120), 1.0; runs, min_samples = 12)
    @test [(d.id, d.origin.start) for d in table.records] == [("A[6-40]", 6), ("B[41-64]", 1), ("B[66-80]", 26), ("C[81-96]", 1), ("C[98-120]", 18)]
    cut(k) = Experiment(table.records[k], 1:12)
    @test_logs (:warn, differ) calibrate([cut(1), cut(2)]; units...)
    @test_logs (:warn, r"from 1 to 6\.") calibrate([cut(1), whole[1]])
    band = @test_logs calibrate([cut(2), cut(4)]; units...)
    @test_logs (:warn, late) assess_unit(band, [cut(1)]; unit = 6)
end

@testset "Where in its run a piece starts" begin
    n = 40; y, u = sin.(1:n), cos.(1:n); starts(a) = [d.origin.start for d in a.records]
    gone(k) = (z = copy(y); z[k] .= NaN; z)
    @test starts(split_gaps(gone([1]), u, 1.0)) == [2] && starts(split_gaps(gone(10:12), u, 1.0)) == [1, 13]
    # Rows that are missing altogether count by the clock, also under a time zone's offset or before a trigger.
    t = [0.0:9;25.0:44;60.0:69]
    for shift in (0, -7.0, 1.7e9)
        @test starts(split_gaps(y, u, 1.0; timestamps = t .+ shift)) == [1, 26, 61]
    end
    @test starts(split_gaps(y, u, 0.1; timestamps = 0.1 .* t, atol = 0.01)) == [1, 26, 61]
    # A clock that starts again is a new run, and so is a new label. One that comes back goes on.
    @test starts(split_gaps(y, u, 1.0; timestamps = [0.0:9;0.0:29])) == [1, 1]
    labels = [fill(:A, 10);fill(:B, 10);fill(:A, 20)]
    @test starts(split_gaps(y, u, 1.0; runs = labels)) == [1, 1, 21]
    @test starts(split_gaps(y, u, 1.0; runs = Any[fill(true, 10);fill(1, 30)])) == [1, 1]
    # A time that nobody knows leaves the rows to count.
    lost = Union{Missing, Float64}[t .* 1;]; lost[1:3] .= missing
    @test starts(split_gaps(y, u, 1.0; timestamps = lost)) == [4, 26, 61]
    far = copy(t); far[31:end] .+= 1.0e300; @test starts(split_gaps(y, u, 1.0; timestamps = far))[1:2] == [1, 26]
    # A clock that is set back, a time written twice, a wild time and midnight start no new run, with labels or without.
    base = collect(0.0:(n - 1)); one = fill(:A, n)
    back = copy(base); back[20:end] .-= 5; twice = copy(base); twice[21:end] .-= 1
    wild = copy(base); wild[20] = 1.0e6; midnight = base .+ 86380; midnight[21:end] .-= 86400
    for (t, cut) in ((back, 20), (twice, 21), (wild, 21), (midnight, 21)), kw in ((;), (; runs = one))
        a = split_gaps(y, u, 1.0; timestamps = t, kw...)
        @test last(a.records).origin.start == cut == first(last(a.ranges))
        # A later loss counts from the start as well.
        @test last(starts(split_gaps(gone([30]), u, 1.0; timestamps = t, kw...))) == 31
    end
    @test starts(split_gaps(y, u, 1.0; timestamps = [0.0:19;0.0:19], runs = one)) == [1, 21]
    @test starts(split_gaps(y, u, 1.0; timestamps = [0.0:19;0.0:19], runs = [fill(1, 20);fill(2, 20)])) == [1, 1]
    # Lost rows count by the clock also after it was set back.
    late = copy(back); late[30:end] .+= 7; @test last(starts(split_gaps(y, u, 1.0; timestamps = late))) == 37
    d = Experiment(y, u, 1.0)
    @test d.origin.start == 1 && Experiment(Experiment(d, 5:30), 3:9).origin.start == 7
end

@testset "Pieces cut to one length are still fragments" begin
    # Gaps leave pieces of unlike length, and the message of calibrate_runs says how to cut them.
    rng = Xoshiro(5520204)
    function gappy(id)
        n = 80; u = randn(rng, n); y = [0.0;(1 + randn(rng)) .* u[1:(end - 1)]] .+ 0.1randn(rng, n)
        y[[17, 40, 61]] .= NaN
        split_gaps(y, u, 1.0; id).records
    end
    runs = [gappy("rig$i") for i in 1:3]; pieces = reduce(vcat, runs)
    @test_throws "Experiment(d, 1:16). Take one piece of each run, from the same sample on" calibrate_runs(CANDIDATES, whole, pieces; horizon = 1, level = 1 // 2)
    cut = [Experiment(d, 1:16) for d in pieces]
    @test_logs (:warn, r"same run.*Calibration units") calibrate_runs(CANDIDATES, whole, cut; horizon = 1, level = 1 // 2)
    for f in calls(cut)[[1, 2, 3, 5]]
        @test_logs (:warn, SHARED) f()
    end
    band = @test_logs calibrate_runs(CANDIDATES, whole, [Experiment(first(r), 1:16) for r in runs]; horizon = 1, level = 1 // 2)
    @test_logs (:warn, r"fresh run must be independent") assess_run(band, cut[2])
    @test_logs (:warn, r"fresh run must be independent") run_interval(band, cut[2]; origin = 5)
end

@testset "A run is no stranger to a piece of itself" begin
    # Until a cut got an ID of its own, these calls were refused as duplicates.
    rng = Xoshiro(5520205); piece(d) = Experiment(d, 1:12)
    runs = [Experiment(randn(rng, 24), randn(rng, 24), 1.0; id = "run $i") for i in 1:4]
    calibrate(train, cal) = calibrate_runs(CANDIDATES, train, cal; horizon = 1, level = 1 // 2)
    same = r"pieces of the same run \(\"run 1\"\)"
    @test_logs (:warn, same) tune(PAIRS, [runs[1:2];piece(runs[1])])
    @test_logs (:warn, same) compare_direct(CANDIDATES, [runs[1:2];piece(runs[1])]; horizon = 1)
    @test_logs (:warn, same) assess_direct(CANDIDATES, [runs[1:3];piece(runs[1])]; horizon = 1, holdout = "run 1[1-12]")
    @test_logs (:warn, same) selection_stability(CANDIDATES, runs[1:3]; horizon = 1, draws = 3, probe = piece(runs[1]))
    @test_logs (:warn, same) calibrate(runs[1:2], piece.(runs[[1, 3]]))
    band = @test_logs calibrate(runs[1:2], piece.(runs[3:4]))
    for used in (piece(runs[1]), Experiment(runs[3], 13:24)), f in (d -> assess_run(band, d), d -> run_interval(band, d; origin = 5))
        @test_logs (:warn, r"pieces of the same run.*fresh run must be independent") f(used)
    end
    whole_band = @test_logs calibrate(runs[1:2], runs[3:4])
    @test_logs (:warn, r"fresh run must be independent") assess_run(whole_band, Experiment(runs[3], 1:24))
    @test_logs assess_run(band, Experiment(Experiment(randn(rng, 24), randn(rng, 24), 1.0; id = "run 5"), 1:12))
    # Nor to a later piece of a piece.
    @test_logs (:warn, same) compare_direct(CANDIDATES, [runs[2], Experiment(runs[1], 1:20), Experiment(Experiment(runs[1], 3:22), 2:14)]; horizon = 1)
end

@testset "A fragment of a used run is no fresh run" begin
    rng = Xoshiro(5520203)
    a, b, c, e = (interrupted(rng, id; parts = 3) for id in ("a", "b", "c", "e"))
    band = calibrate_runs(CANDIDATES, [a[1], b[1]], [c[1], whole[1]]; horizon = 1, level = 1 // 2)
    fresh = r"same run.*fresh run must be independent"
    for used in (a[2], b[3], c[2])
        @test_logs (:warn, fresh) assess_run(band, used)
        @test_logs (:warn, fresh) run_interval(band, used; origin = 5)
    end
    for new in (e[1], whole[2])
        @test_logs assess_run(band, new)
        @test_logs run_interval(band, new; origin = 5)
    end
    # Unit labels are taken as given. They do not say which part of the run a piece is.
    grouped = calibrate_runs(
        CANDIDATES, [a[1], b[1]], [c[1], whole[1]]; horizon = 1, level = 1 // 2,
        training_units = [:a, :b], calibration_units = [:c, :w], visits = 1
    )
    @test_logs assess_run(grouped, Experiment(a[1], 1:12; id = "a[1-12][1-12]"); unit = :new)
    @test_logs assess_unit(grouped, [e[1]]; unit = :new)
    @test_logs (:warn, r"starts at sample 14 of its run") assess_run(grouped, a[2]; unit = :new)
    stability(probe) = selection_stability(CANDIDATES, [a[1], b[1], c[1]]; horizon = 1, draws = 3, probe)
    @test_logs (:warn, r"same run.*probe must be independent") stability(a[2])
    @test_logs stability(e[1])
end
end
