# Download the recordings from 4TU.ResearchData (148 MB, CC BY-SA 4.0) and check them.
#
#     julia --project=. fetch.jl NEW_FOLDER
using SHA: sha256
import Downloads, p7zip_jll

const DATASET = "https://data.4tu.nl/ndownloader/items/b6dc643b-ecc6-437c-8a8a-1681650ec3fe/versions/1"
const DIGEST = "2278429b1f15f15448e6f101d395a5587d58ac23d32052fd42f8b33a894c0afa"

folder = mkpath(only(ARGS))
archive = joinpath(folder, "F16GVT_Files.zip")
if !isfile(archive)
    outer = Downloads.download(DATASET, joinpath(folder, "dataset.zip"))
    run(pipeline(`$(p7zip_jll.p7zip()) x -y -o$folder $outer F16GVT_Files.zip`; stdout = devnull))
    rm(outer)
end
bytes2hex(open(sha256, archive)) == DIGEST || error("$archive is not the file that this study used")
println("Ready: ", archive)
