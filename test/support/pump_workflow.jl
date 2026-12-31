# A complete workflow on a simulated log: gaps, late packets, three machines. The tutorial of the manual shows a shorter one.
module FieldWorkflow
    using NonlinearIdentification

    const Ts = 0.25
    const horizon = 2
    const rig = Dict("A1" => :A, "A2" => :A, "B1" => :B, "B2" => :B, "C1" => :C, "C2" => :C)
    const header = "run\tt_ms\tready_ms\tdrive_V\tinlet_Pa\tpressure_Pa\tflow_mL_s"

    # A synthetic, fixed-format logger. Only the inlet sensor has delivery latency.
    function write_log(path)
        return open(path, "w") do io
            println(io, header)
            for (i, id) in enumerate(("C1", "A1", "B1", "A2", "C2", "B2"))
                drive(t) = 2.5 + 1.4sin((1.1 + 0.09i) * t) + 0.55cos(4t + i)
                inlet(t) = 95 + 4cos(0.7t - i) + 2sin(3t)
                for k in 1:72
                    interrupted = id in ("B2", "C2")
                    ms = 250(k - 1) + (interrupted && k >= 43 ? 500 : 0)
                    # Packet 13 overtakes 12. The first reading after a restart is immediate.
                    ready = ms + (k == 12 ? 630 : 75)
                    interrupted && k == 43 && (ready = ms)
                    t = ms / 1000
                    x, old, supply = drive(t - 0.5), drive(t - 0.75), inlet(t - 0.75)
                    p = 10 + 1.2x^2 + 0.5old + 0.6supply + 0.08sin(7t + i)
                    q = 1 + 0.19x^2 + 0.3old + 0.035(supply - 95) + 0.009cos(8t - i)
                    if (id in ("A1", "C1") && k == 34) || (id == "C1" && k == 36)
                        p = NaN
                    end
                    println(io, join((id, ms, ready, drive(t), 1000inlet(t), 1000p, q / 0.06), '\t'))
                end
            end
        end
    end

    function read_log(path)
        lines = readlines(path)
        first(lines) == header || error("Unexpected columns or units")
        rows = split.(lines[2:end], '\t')
        all(r -> length(r) == 7, rows) || error("Malformed logger row")
        column(j) = parse.(Float64, getindex.(rows, j))
        # Convert known units once. These conversions need no training samples.
        return (;
            run = String.(first.(rows)), t = column(2) ./ 1000, ready = column(3) ./ 1000,
            drive = column(4), inlet = column(5) ./ 1000, pressure = column(6) ./ 1000, flow = column(7) .* 0.06,
        )
    end

    function prepare(raw)
        # No packet can travel between runs, even if the logger restarts at zero.
        Set(raw.run) == Set(keys(rig)) || error("Check missing or unexpected acquisitions")
        available = Vector{Union{Missing, Float64}}(missing, length(raw.t))
        source = Vector{Union{Missing, Int}}(missing, length(raw.t))
        status = similar(raw.run, Symbol)
        for id in unique(raw.run)
            ix = findall(==(id), raw.run)
            last(ix) - first(ix) + 1 == length(ix) || error("Disjoint blocks for run $id")
            t = raw.t[ix]
            a = align_input(t, t, raw.inlet[ix]; received_at = raw.ready[ix], max_age = 0.375)
            available[ix] = a.values
            source[ix] = [ismissing(j) ? missing : ix[j] for j in a.source]
            status[ix] = a.status
        end
        audit = split_gaps(
            hcat(raw.pressure, raw.flow), hcat(raw.drive, available), Ts;
            orientation = :samples, timestamps = raw.t, runs = raw.run, id = "pump",
            ynames = (:pressure, :flow), yunits = ("kPa", "L/min"),
            unames = (:drive, :inlet), uunits = ("V", "kPa"), min_samples = 2 + horizon
        )
        Set(audit.groups) == Set(keys(rig)) || error("An entire acquisition was dropped")
        groups = [rig[id] for id in audit.groups]
        return (; audit, groups, source, status)
    end

    function identify(data)
        # U(1,2) is the inlet reading available at the origin. U(2,1) is the prior drive.
        terms = [constant(), U(1, 1), U(1, 2)]
        choices = (linear = NARX(terms), dynamic = NARX([terms; U(2, 1); U(1, 1)^2]))
        development = data.audit.records[data.groups .!= :C]
        report = design_report(choices.dynamic, development; horizon, preprocess = :standardize)
        report.full_rank || error("Development runs cannot separate all proposed terms")
        result = assess_direct(
            choices, data.audit; groups = data.groups, holdout = :C, horizon,
            scales = [1.0, 0.2], margin = 0.02, preprocess = :standardize
        )
        return (; report, result)
    end

    function study(dir)
        isempty(readdir(dir)) || error("Use an empty example directory")
        log = joinpath(dir, "pump.tsv")
        write_log(log)
        raw = read_log(log)
        data = prepare(raw)
        a = data.audit
        println(length(raw.t), " rows, ", length(a.dropped), " dropped, ", length(a.records), " fragments")
        println(
            "Inlet readings unavailable ", count(==(:unavailable), data.status),
            ", stale ", count(==(:stale), data.status)
        )
        report, result = identify(data)
        cv = result.comparison
        println("Development rank ", report.rank, "/", report.nterms, " on ", report.nrows, " targets")
        for candidate in cv.summary
            println(
                candidate.name, " mean scaled RMSE ", round(candidate.loss; digits = 4),
                ", failed folds ", candidate.failed_folds
            )
        end
        result.status === :scored || error("Assessment stopped with $(result.status). Inspect identify(data).result")
        println("Chosen ", cv.chosen, " at ", horizon * Ts, " s")
        model_path = joinpath(dir, "direct.toml")
        save_model(model_path, cv.model)
        model = load_model(model_path)

        # Reproduce every assessment row after reload. Match persistence to its targets.
        held = findall(p -> p.held_out, result.partition)
        replay = scorecard(cv.chosen => model, a.records[held])
        isequal(replay, result.scores) || error("Reload changed the scores")
        rows = map(replay) do row
            i = only(filter(i -> a.records[i].id == row.record, held))
            j = only(findall(==(row.output), a.records[i].ynames))
            targets = a.ranges[i][row.first_target:row.last_target]
            y = a.records[i].y
            baseline = sqrt(sum((y[j, k - horizon] - y[j, k])^2 for k in row.first_target:row.last_target) / row.n)
            println(
                a.groups[i], " rows ", targets, " ", row.output, " RMSE ",
                round(row.rmse; digits = 4), " vs persistence ", round(baseline; digits = 4), " ", row.unit
            )
            (; run = a.groups[i], targets, baseline, row)
        end
        return (; raw, data, report, result, rows, model)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) ? mktempdir(FieldWorkflow.study) : FieldWorkflow.study(mkdir(only(ARGS)))
end
