module DevSignals

import Main.Latent.LatentPlant as Plant

# Fixed engineering fixtures only. No seeds, panel loops or assessment draws.
const PARAMETERS = (0.76, 0.31, 0.18)
const N = 66

function fixture(band; arm=:saturation, noisy=true)
    phases = band === :train ? (0.10,0.31,0.64) : (0.23,0.06,0.48)
    u = Plant.command(band,phases,N)
    ξ = zeros(3,N-2)
    if noisy
        # Small deterministic disturbances for path checks, not Gaussian draws.
        t = band === :train ? 0.0 : 0.37
        for j in axes(ξ,2), i in axes(ξ,1)
            ξ[i,j] = sqrt(2.0)*sinpi(sqrt(i+1.5)*(j+t)^2 + i/7)
        end
    end
    Plant.generate(PARAMETERS,u,ξ;arm)
end

end
