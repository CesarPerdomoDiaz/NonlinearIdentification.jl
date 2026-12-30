# How long does the first use take, and how much disk does the compiled package need?
# julia --project=. perf/first_use.jl
# The depot is new, so everything compiles once. Run it on an idle computer.
const ROOT = normpath(joinpath(@__DIR__,".."))
const SESSION = """
t0 = time(); @eval using NonlinearIdentification; t1 = time()
@eval begin
    u = sin.(1:300); d = Experiment([0.0;0.5 .* u[1:299]],u,1.0)
    m = fit(NARX([Y(1),U(1)]),d); p = predict(m,d); show(devnull,MIME"text/plain"(),m); metrics(p,d)
end
println("  loading ",round(t1-t0;digits=1)," s, first fit, prediction and metrics ",round(time()-t1;digits=1)," s")
"""
session(depot,flags...;code=SESSION) =
    run(addenv(`$(Base.julia_cmd()) --startup-file=no --project=$ROOT $flags -e $code`,
               "JULIA_DEPOT_PATH" => depot*(Sys.iswindows() ? ";" : ":"),"JULIA_LOAD_PATH" => nothing))
mktempdir() do depot
    seconds = @elapsed session(depot;code="using NonlinearIdentification")
    size = sum(filesize(joinpath(d,f)) for (d,_,files) in walkdir(joinpath(depot,"compiled")) for f in files)
    println("Julia $VERSION, first using ",round(Int,seconds)," s, ",round(Int,size/1e6)," MB on disk")
    println("Later sessions"); foreach(_ -> session(depot),1:3)
    println("Other first fits in a session of their own")
    for (name,T,solver) in (("FROLS","Float64","FROLS(max_terms=4)"),("ELS","Float64","ELS()"),("Float32 record","Float32","LeastSquares()"))
        terms = solver == "ELS()" ? "NARX([Y(1),U(1),E(1)])" : "NARX(ylags=1:2,ulags=1:3,basis=PolynomialBasis(2))"
        session(depot;code="""using NonlinearIdentification
            u = $T.(sin.((1:300)./5)); y = zeros($T,300); for k in 2:300; y[k] = $T(0.7)*y[k-1]+$T(0.4)*u[k-1]+$T(0.1)*sin(k^2); end
            d = Experiment(y,u,1.0); t = @elapsed @eval fit($terms,d,$solver); println("  $name ",round(t;digits=1)," s")""")
    end
    println("With --compiled-modules=no"); foreach(_ -> session(depot,"--compiled-modules=no"),1:3)
end
