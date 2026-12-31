module StreamWindowTests
using Test, LinearAlgebra
using ..NonlinearIdentification

@testset "Only the delivered direct window is read" begin
    d = Experiment([sin(i / 7) for i in 1:55], [cos(i / 4) for i in 1:55], 1.0)
    calls = Ref(0)
    tagged(x) = (calls[] += 1; x)
    spec = NARX([constant(), U(1), U(2) * basis(:tag, tagged, Y(3))])
    a = OnlineQR(spec, d; horizon = 3)
    push!(a, d)
    model = fit(a)
    for T in (Float32, Float64)
        y, u = T.(d.y), T.(d.u)
        # Strided views and conversion to a Float64 online snapshot.
        x, z = view(y, :, 1:2:55), view(u, :, 1:2:55)
        prior = forecast(model, x, z)
        saved = copy(prior.values)
        calls[] = 0
        available = forecast(model, view(x, :, 1:26), z; output_age = 2)
        @test available == prior && calls[] == 1
        calls[] = 0
        unavailable = forecast(model, view(x, :, 1:25), z; output_age = 3)
        @test unavailable.status === :unavailable && unavailable.reason === :output_not_delivered
        @test all(isnan, unavailable.values) && calls[] == 0
        x[1, 27:28] .= NaN
        @test forecast(model, view(x, :, 1:26), z; output_age = 2) == prior
        available.values[1] = 0
        @test isequal(prior.values, saved)
    end
end

@testset "One deterministic forecast copies only the required history" begin
    for T in (Float32, Float64)
        y = T[mod(i, 9) / 8 for i in 1:67]
        u = T[mod(i, 13) / 16 for i in 1:67]
        d = Experiment(y, u, 0.5; id = "one")
        spec = NARX([Y(1), U(1), Y(3) * U(2)])
        a = OnlineQR(spec, d)
        push!(a, d)
        m = fit(a)
        b = only(m.equations).coefficients
        future = T[0.375, -0.25, 0.5]
        plan = InputPlan([(; origin = 67, issued_at = last(d.timestamps), values = future)], 0.5; id = d.id)
        path = forecast(m, d, plan; horizon = 4)
        @test eltype(path.values) === Float64 && path.status === :ok
        @test path.valid == [falses(67);trues(4)] && all(isnan, path.values[:, 1:67])
        v = Float64.(y)
        x = Float64.([u;future])
        for i in 68:71
            push!(v, b[1] * v[i - 1] + b[2] * x[i - 1] + b[3] * (v[i - 3] * x[i - 2]))
        end
        @test path.values[1, 68:71] ≈ v[68:71] rtol = 8eps()
        before = copy(path.values)
        original = copy(path.timestamps)
        d.y[1, 1:64] .= NaN
        d.u[1, 1:64] .= NaN
        @test isequal(forecast(m, d, plan; horizon = 4).values, before)
        d.y .= 100
        d.u .= -1
        d.timestamps .= 0
        plan.blocks[1] .= NaN
        @test isequal(path.values, before) && path.timestamps == original
    end

    # A full-precision model with a Float32 record must widen rows before products.
    d = Experiment(zeros(Float32, 3), fill(1.0f20, 3), 1.0)
    template = Experiment(zeros(3), ones(3), 1.0)
    m = Model(NARX([U(1)^2]), template, [1.0e-40])
    p = forecast(m, d; horizon = 1)
    @test p.status === :ok && p.values[1, end] ≈ 1.0e-40 * Float64(1.0f20)^2

    # Filtering requires earlier measured inputs. Preserve it in mixed precision.
    d = Experiment(Float32[1, 2, -1, 3], Float32[1, 2, 4, 0], 1.0)
    m = Model(NARX([Y(1), U(1), E(1)]), template, [0.25, 0.125, -0.5])
    e = 0.0
    for i in 2:4
        e = d.y[i] - (0.25 * d.y[i - 1] + 0.125 * d.u[i - 1] - 0.5 * e)
    end
    @test forecast(m, d; horizon = 1).values[1, end] == 0.25 * d.y[end] + 0.125 * d.u[end] - 0.5 * e
end

@testset "Rejected plan messages keep the decision origin" begin
    d = Experiment(ones(4), ones(4), 1.0; id = "packet")
    m = Model(NARX([U(1)]), d, [0.5])
    for (o, t, v, needle) in (
            (3, 2.0, [2.0], "no issue"), (4, nextfloat(3.0), [2.0], "issued at"),
            (4, 3.0, [missing], "lacks"),
        )
        plan = InputPlan([(; origin = o, issued_at = t, values = v)], 1.0; id = d.id)
        err = try
            forecast(m, d, plan; horizon = 2)
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("origin 4 of record packet", sprint(showerror, err))
        @test occursin(needle, sprint(showerror, err))
    end
end
end
