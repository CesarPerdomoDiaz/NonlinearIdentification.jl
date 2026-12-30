# Change both signal scales together so the three true gains stay fixed.
# This deliberately tests a well-excited, noiseless system. It cannot
# establish identifiability or robustness under general measurement errors.
using NonlinearIdentification, Test

function check_units()
    u = [0.43*cos(i/7) + sin(i/21) - 0.2*sin(2.2i) for i in 1:241]
    y = zeros(length(u))
    truth = [0.72, 0.21, -0.07]
    for i in 3:length(y)
        y[i] = truth[1]*y[i-1] + truth[2]*u[i-1] + truth[3]*u[i-2]
    end
    spec = ParametricMap(:actuator, (p, z, a, b) -> p[1]*z + p[2]*a + p[3]*b,
                         [Y(1), U(1), U(2)])
    println("scale,objective,max_parameter_error,normalized_loss,stop")
    @testset "Noiseless gain recovery after a common change of units" begin
        for scale in 10.0 .^ (-12:3:12)
            d = Experiment(y .* scale, u .* scale, 0.02)
            for objective in (:prediction, :simulation)
                m = fitmap(spec, d, zeros(3); objective,
                           upper=[0.99, 1.0, 1.0], lower=[-0.99, -1.0, -1.0])
                err = maximum(abs, m.parameters - truth)
                println(join((scale, objective, err, m.loss/scale^2, m.reason), ","))
                @test m.converged
                @test err < 1e-6
            end
        end
    end
end
check_units()
