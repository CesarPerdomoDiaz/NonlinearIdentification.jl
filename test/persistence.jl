using Test, TOML, NonlinearIdentification

@testset "Portable model file and clean process" begin
    mktempdir() do dir
        path = joinpath(dir, "model.toml")
        u = [1.0 0 -1 0 1 0 -1 0; 2.0 1 3 2 1 2 3 2]
        d = Experiment(
            zeros(2, 8), u, 0.05; id = "private trial label",
            ynames = ["angle", "rate"], yunits = ["rad", "rad/s"],
            unames = ["steering", "speed"], uunits = ["%", "m/s"],
            availability = [:scheduled, :measured]
        )
        spec = NARX(
            [
                [Y(1), U(1) * U(0, 2), basis(:sat, tanh, U(2))],
                [Y(1, 2), Y(2), constant()],
            ]; contemporaneous = [2], warmup = 3
        )
        m = Model(spec, d, [[0.35, 0.2, 0.4], [0.4, 0.1, -0.05]])
        @test save_model(path, m) == path
        @test !occursin("private trial label", read(path, String))
        @test_throws ArgumentError load_model(path)
        @test_throws ArgumentError load_model(path; registry = Dict(:other => tanh))
        registry = Dict(:sat => tanh)
        loaded = load_model(path; registry)
        @test equation(m) == equation(loaded)
        @test loaded.warmup == 3 && loaded.Ts == 0.05
        @test loaded.contemporaneous == [2]
        @test loaded.ynames == d.ynames && loaded.unames == d.unames
        @test loaded.yunits == d.yunits && loaded.uunits == d.uunits
        @test loaded.availability == d.availability
        @test isequal(predict(m, d).values, predict(loaded, d).values)
        expected = simulate(m, u; history = prefix(d, 3))
        @test expected.status === :ok
        @test isequal(expected.values, simulate(loaded, u; history = prefix(d, 3)).values)
        # A decoder should only resolve the callable. It cannot evaluate it
        # until the owner actually requests a prediction.
        sentinel = x -> error("callback executed while loading")
        @test load_model(path; registry = Dict(:sat => sentinel)) isa Model

        script = joinpath(dir, "reload.jl")
        out = joinpath(dir, "sim.bin")
        write(
            script, raw"""
            using NonlinearIdentification
            model = load_model(ARGS[1]; registry=Dict(:sat=>tanh))
            u = [1.0 0 -1 0 1 0 -1 0; 2.0 1 3 2 1 2 3 2]
            d = Experiment(zeros(2,3), u[:,1:3], 0.05;
                           ynames=["angle","rate"], yunits=["rad","rad/s"],
                           unames=["steering","speed"], uunits=["%","m/s"],
                           availability=[:scheduled,:measured])
            y = simulate(model, u; history=prefix(d,3))
            @assert y.status === :ok
            write(ARGS[2], y.values)
            """
        )
        run(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $script $path $out`)
        @test isequal(reinterpret(Float64, read(out)), vec(expected.values))

        # Each independent mutation must fail before any trajectory is run.
        original = TOML.parsefile(path)
        for edit in [
                x -> x["schema_version"] = 2,
                x -> x["numeric_type"] = "Float16",
                x -> x["warmup"] = 1,
                x -> x["warmup"] = true,
                x -> x["Ts"] = Inf,
                x -> x["availability"][1] = "unknown",
                x -> x["contemporaneous"] = Int[],
                x -> x["unames"][1] = "rate",
                x -> x["transform"] = "execute",
                x -> x["source"] = "unexpected",
                x -> x["equations"][1]["coefficients"][2] = NaN,
                x -> x["equations"][1]["selected"] = [1, 1, 2],
                x -> x["equations"][1]["stop"] = "unknown",
                x -> x["equations"][1]["terms"][1]["lag"] = 0,
                x -> x["equations"][1]["terms"][1]["channel"] = 3,
                x -> x["equations"][1]["terms"][1]["kind"] = "eval",
                x -> x["equations"][1]["terms"][3]["key"] = "unregistered",
                x -> pop!(x["equations"][1]["coefficients"]),
                x -> pop!(x["equations"][1], "rank"),
            ]
            changed = deepcopy(original)
            edit(changed)
            open(io -> TOML.print(io, changed), path, "w")
            @test_throws ArgumentError load_model(path; registry)
        end
        write(path, "[broken")
        @test_throws ArgumentError load_model(path)
    end
end

@testset "Selection paths and numerical types" begin
    mktempdir() do dir
        path = joinpath(dir, "regression.toml")
        for T in (Float32, Float64)
            u = T[sin(i / 3) + cos(0.9 * i) for i in 1:80]
            y = zeros(T, length(u))
            for i in 2:length(u)
                y[i] = 0.4 * y[i - 1] + 0.3 * u[i - 1]^2
            end
            d = Experiment(y, u, 0.1)
            m = fit(NARX([Y(1), U(1)^2, U(1)]), d, FROLS(max_terms = 2, forced = [1]))
            save_model(path, m)
            z = load_model(path)
            @test typeof(z) === typeof(m)
            @test only(z.equations).coefficients == only(m.equations).coefficients
            @test only(z.equations).selected == only(m.equations).selected
            @test only(z.equations).stop === only(m.equations).stop
            @test !isempty(selectionpath(z))
            @test isequal(selectionpath(z), selectionpath(m))
            @test isequal(predict(m, d).values, predict(z, d).values)
            noise = Model(NARX([Y(1), E(1) * U(1)]), d, T[0.4, 0.2])
            @test innovations(noise, d) == innovations(load_model(save_model(path, noise)), d)
        end
        autonomous = Experiment(zeros(10), 0.1)
        empty_support = fit(NARX([Y(1)]), autonomous, FROLS(max_terms = 1))
        z = load_model(save_model(path, empty_support))
        @test isempty(only(z.equations).terms) && isempty(z.unames)
    end
end

# Stands for a disk that fills up after the first bytes.
struct HalfWritten end
Base.write(io::IO, ::HalfWritten) = (write(io, "half"); error("no space left"))

@testset "A failed save keeps the earlier file" begin
    mktempdir() do dir
        path = joinpath(dir, "model.toml")
        d = Experiment(randn(20), randn(20), 1.0)
        a, b = (Model(NARX([U(1)]), d, [c]) for c in (1.0, 2.0))
        coefficient() = only(only(load_model(path).equations).coefficients)
        save_model(path, a)
        @test_throws ErrorException NonlinearIdentification._replace_file(path, HalfWritten())
        @test coefficient() == 1 && readdir(dir) == ["model.toml"]
        @test_throws ErrorException NonlinearIdentification._replace_file(joinpath(dir, "new.toml"), HalfWritten())
        @test readdir(dir) == ["model.toml"]
        save_model(path, b)
        @test coefficient() == 2 && readdir(dir) == ["model.toml"]
        # A file that must not be written stays, unless the user may write everything.
        chmod(path, 0o444)
        writable = try
            close(open(path, "r+")); true
        catch
            false
        end
        writable || @test_throws SystemError save_model(path, a)
        @test coefficient() == 2 && readdir(dir) == ["model.toml"]
        chmod(path, 0o644)
        cd(() -> save_model("model.toml", a), dir)
        @test coefficient() == 1
        @test_throws Exception save_model(dir, a)
        @test readdir(dir) == ["model.toml"]
        if !Sys.iswindows()
            link = joinpath(dir, "link.toml")
            symlink(path, link)
            save_model(link, b)
            @test islink(link) && coefficient() == 2
        end
    end
end

# The limits in docs/src/persistence.md. A model beyond one of them is refused
# when it is saved, and so is a file that somebody else wrote.
@testset "Limits of the format" begin
    mktempdir() do dir
        path = joinpath(dir, "limits.toml")
        inside = tanh
        nested(levels) = foldl((t, _) -> basis(:f, inside, t), 2:levels; init = U(1))
        wide(n) = basis(:g, (x...) -> sum(x), (U(i) for i in 1:n)...)
        d = Experiment(zeros(1100), ones(1100), 1.0)
        for (allowed, refused, registry) in ((nested(32), nested(33), Dict(:f => inside)), (wide(1024), wide(1025), nothing))
            registry = something(registry, Dict(:g => allowed.f))
            m = Model(NARX([allowed]), d, [1.0])
            z = load_model(save_model(path, m); registry)
            @test isequal(predict(z, d).values, predict(m, d).values)
            kept = read(path)
            @test_throws ArgumentError save_model(path, Model(NARX([refused]), d, [1.0]))
            @test read(path) == kept                       # the earlier file survives
        end
        # A file beyond 64 MiB is refused before it is parsed.
        open(io -> truncate(io, 64 * 1024^2 + 1), path, "w")
        message = try
            load_model(path); ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("64 MiB", message)
    end
end
