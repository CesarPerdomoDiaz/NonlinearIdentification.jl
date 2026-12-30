# Start with the saved equation, initial position and scheduled commands only.
using NonlinearIdentification, TOML
dir = only(ARGS)
model = load_model(joinpath(dir, "model.toml"))
packet = TOML.parsefile(joinpath(dir, "forecast.toml"))
commands = packet["command_V"]
initial = Experiment([packet["position0_mm"]], commands[1:1], packet["Ts"];
                     unames=:command, uunits="V", availability=:scheduled,
                     ynames=:position, yunits="mm")
result = simulate(model, commands; history=prefix(initial, 1))
result.status == :ok || error("Simulation failed at sample $(result.first_invalid)")
open(joinpath(dir, "positions_mm.txt"), "w") do io
    foreach(x -> println(io, x), result.values[1,2:end])
end
