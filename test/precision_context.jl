@testset "Ambient scalar precision" begin
    u = collect(-16.:16.)
    y = exp(0.25).*u
    d = Experiment([0.;y],[u;0.],1.)
    s = NARX([U(1)])
    estimate(v) = only(only(v.equations).coefficients)
    ordinary() = estimate(fitiv(s,d;instruments=[U(1)]).model)
    delicate() = estimate(fitiv(s,d;instruments=[U(1)],min_strength=1).model)
    extreme = Experiment([exp(.25)*1e100],[1e-100],1.)
    ridged(d) = estimate(fit(NARX([U(0)];contemporaneous=[1]),d,LeastSquares(ridge=1.)))
    imbalance() = ridged(extreme)
    # Beyond the range that the penalized solve covers in Float64.
    farther = Experiment([exp(.25)*1e160],[1e-160],1.)
    mean_large() = NonlinearIdentification._validation_mean(T->T(1e308)*2,2)
    base = ordinary()
    @test base ≈ exp(.25) rtol=2eps()
    settings = (precision(BigFloat),rounding(BigFloat))
    for bits in (24,72,128,256)
        setprecision(BigFloat,bits) do
            @test ordinary() === base
            @test imbalance() ≈ exp(.25) rtol=2eps()
            if bits < 128
                @test_throws ArgumentError delicate()
                @test_throws ArgumentError ridged(farther)
                @test_throws ArgumentError mean_large()
            else
                @test delicate() ≈ exp(.25) rtol=2eps()
                @test ridged(farther) ≈ exp(.25) rtol=2eps()
                @test mean_large() == 1e308
            end
            @test precision(BigFloat) == bits
        end
    end
    setrounding(BigFloat,RoundDown) do
        @test ordinary() === base
        @test imbalance() ≈ exp(.25) rtol=2eps()
        @test_throws ArgumentError delicate()
        @test_throws ArgumentError ridged(farther)
        @test_throws ArgumentError mean_large()
    end
    @test (precision(BigFloat),rounding(BigFloat)) == settings

    # Compare against a separately scaled product and ratio, including
    # subnormal inputs, shifts on either side of the exponent range,
    # and combinations where either direct operation overflows.
    restore = NonlinearIdentification._iv_restore
    probes = (nextfloat(0.),floatmin(),1e-275,exp(.25),1e275,floatmax())
    setprecision(BigFloat,256) do
        for a in probes, b in probes, c in probes, shift in (-1074,-1,0,1,1024)
            ref = Float64(ldexp(-BigFloat(a)*b/c,shift))
            if isfinite(ref) && !iszero(ref)
                @test restore(-a,b,c,shift) === ref
            else
                problem = try
                    restore(-a,b,c,shift)
                catch err
                    err
                end
                @test problem isa EstimationError
                @test problem.reason === (iszero(ref) ? :underflow : :overflow)
            end
        end
    end
    @test restore(0.,1.,nextfloat(0.),1024) == 0.
    @test restore(1.,0.,nextfloat(0.),1024) == 0.
end
