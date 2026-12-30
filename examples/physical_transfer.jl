# Replay the spent public records only. No raw records in this repository.
# julia --project=. examples/physical_transfer.jl SILVERBOX_DIR NMC_DIR
module PhysicalTransfer
using NonlinearIdentification, LinearAlgebra, SHA

function blob(dir,name,expected)
    bytes = read(joinpath(dir,name))
    header = codeunits("blob $(length(bytes))\0")
    bytes2hex(sha1(vcat(collect(header),bytes)))==expected || error("wrong blob $name")
    bytes
end

function silver(dir,transfer)
    file,hash,rows = transfer ?
        ("Schroeder80mV.csv","f20f65d95a4d9dc49cd75f76ad74f30173dc3f5c",10585:11608) :
        ("SNLS80mV.csv","e2da84aacb3ec60959274bbe1fd8e47be66ff0b2",40987:49178)
    lines = readlines(IOBuffer(blob(dir,file,hash)))
    if transfer
        @assert lines[1]=="\"Ovld2\",\"Ovld1\",\"V1\",\"V2\"," && startswith(lines[2],"0,0,")
    else
        @assert lines[1]=="\"V1\",\"V2\","
    end
    u,y = zeros(length(rows)),zeros(length(rows))
    for (i,k) in enumerate(rows)
        fields = split(lines[k+1],',';keepempty=true)
        @assert isempty(last(fields)) && length(fields)==(transfer ? 5 : 3)
        if transfer
            @assert isempty(fields[1]) && isempty(fields[2])
        end
        u[i],y[i] = parse.(Float64,fields[end-2:end-1])
    end
    Experiment(y,u,1/610.35;id=file,yunits="V",uunits="V")
end

function battery(dir,transfer)
    file,hash,n = transfer ?
        ("validation_data.npy","5ab441e79501df14c15e3493751972e0eafc5a74",14900) :
        ("identification_data.npy","60f9178d00cc09fb4d75a12853d98bef7496cf75",33900)
    b = blob(dir,file,hash)
    @assert length(b)==547+24*n && b[320:321]==codeunits("f8") && b[340]==0x3c
    # Fixed little-endian numeric blocks only. Offsets are zero-based.
    function channel(name,k,p)
        @assert b[k+1:k+length(name)]==codeunits(name)
        m = p-(name=="time" ? 61 : 14)
        @assert b[m+1]==0x4d && ltoh(reinterpret(UInt16,b[m+2:m+3])[1])==n
        @assert b[p-4]==0x42 && ltoh(reinterpret(UInt32,b[p-3:p])[1])==8*n
        words = reinterpret(UInt64,b[p+1:p+8*n])
        a = reinterpret(Float64,ltoh.(words))
        @assert all(isfinite,a)
        collect(a)
    end
    t = channel("time",280,367)
    @assert all(==(1.),diff(t))
    u = channel("current",378+8*n,421+8*n)
    y = channel("voltage",432+16*n,475+16*n)
    Experiment(y,u,1.;id=file,yunits="V",uunits="A")
end

# Rows pooled then phases 0:3. Column blocks in protocol model order.
const CIRCUIT_REFERENCE = (
    [0.017504514760984292,6.3513882413847025,-10.435795208695106,6.461209578652591,-2.791975729348656,-0.09483539639443132,-0.12243279704245605],
    [0.017971310747904187,6.535488590500377,-10.725264919080981,6.647010423239926,-2.875155467279956,-0.09489582650650157,-0.1274105954760888,1.5145146393674414],
)
const CIRCUIT = [
    105.55421217 468.60000000 212.61011938 913.15000000 35.44427243 87.72228991 35.46827951 89.40857811
    88.55587067 301.61000000 253.90954637 954.00200000 34.59262255 74.94148676 34.89960986 76.22645785
    126.26106058 484.09000000 248.88545775 988.65000000 30.31174625 63.86000626 30.74657896 64.04847661
    120.33245732 512.43000000 159.78886120 701.38600000 32.54384053 74.87478403 31.61666643 65.15759869
    79.47238040 361.29000000 169.67583256 573.84825000 43.02171044 156.66506919 43.23429736 157.82023760
]
const CELL_REFERENCE = (
    [0.002908650790006224,0.8473877538415174,0.3013142787611676,-0.15014853406465814,-0.038928518824508845,0.021785097378272236,-0.006880306122385625],
    [0.0031805855439486557,0.8448297398186594,0.30128461254019306,-0.14763879908020025,-0.032235691466213766,0.021039325915396853,-0.007013608913884161,-0.012294543536779626],
)
const CELL = [
    21.64307897 12.58403516 74.95683862 25.22928592 13.37259264 87.15771512 22.40998409 13.27253818 82.33385234 22.60546565 13.42626019 83.79206347
    21.41306273 12.53850840 73.16566633 24.46612399 13.06599415 91.27376886 22.25868919 13.20215446 80.78033017 22.45485814 13.35273430 83.39134728
    21.37771544 12.55934892 75.08353516 25.85553164 13.31600085 86.55432286 22.18988857 13.24916250 82.18093613 22.39844241 13.41442341 84.51376818
    21.78461856 12.57885578 76.96972985 26.04094989 13.54537373 91.40996764 22.47632255 13.28001675 82.98206548 22.66640324 13.42767204 83.16677372
    21.99087425 12.65943978 74.32177223 24.51217754 13.56308419 82.70274814 22.71136033 13.35883791 82.30834829 22.89876458 13.51023074 83.80106392
]

# Independent raw-feature references from silverbox_transfer.js (Givens)
# and nmc_transfer.js (Jacobi SVD). Test each forecast before pooling.
function check_predictions(values,d,cell,nonlinear)
    beta = (cell ? CELL_REFERENCE : CIRCUIT_REFERENCE)[nonlinear ? 2 : 1]
    tol = cell ? 1e-7 : 1e-8
    y,u = vec(d.y),vec(d.u)
    @assert length(values)==length(d)-7
    for t in 4:length(d)-4
        expected = beta[1] + beta[2]*y[t] + beta[3]*y[t-1] + beta[4]*y[t-2] +
                   beta[5]*u[t-1] + beta[6]*u[t-2] + beta[7]*u[t-3]
        if nonlinear
            expected += beta[8]*(cell ? u[t-1]*abs(u[t-1]) : y[t]^3)
        end
        abs(values[t-3]-expected) <= tol || error("forecast mismatch at origin $t in $(d.id)")
    end
    values
end

function replay(dir,reader)
    cell = reader===battery
    train = reader(dir,false)
    @assert length(train)==(cell ? 33900 : 8192)
    terms = [constant(),Y(1),Y(2),Y(3),U(2),U(3),U(4)]
    extra = cell ? basis(:signed_square,x->x*abs(x),U(2)) : Y(1)^3
    function checked_fit(dict)
        model = fitdirect(NARX(dict),train,LeastSquares(method=:qr);horizon=4)
        @assert model.warmup==4 && only(model.model.equations).rank==length(dict)
        model
    end
    models = (checked_fit(terms),checked_fit([terms;extra]))
    function fitted_values(d,j)
        p = predict(models[j],d)
        @assert p.status===:ok && all(isnan,p.values[1,1:7])
        check_predictions(p.values[1,8:end],d,cell,j==2)
    end
    if cell
        for j in 1:2
            fitted_values(train,j)
        end
    end
    test = reader(dir,true)
    @assert length(test)==(cell ? 14900 : 1024)
    y = vec(test.y)
    current = y[4:end-4]
    predictions = (current,current .+ 4 .* (current .- y[3:end-5]),
                   fitted_values(test,1),fitted_values(test,2))
    expected = cell ? CELL : CIRCUIT
    result = similar(expected)
    for (i,phase) in enumerate(-1:3)
        idx = phase==-1 ? eachindex(current) : (1+phase:4:length(current))
        @assert length(idx)==(cell ? (14893,3724,3723,3723,3723) : (1017,255,254,254,254))[i]
        result[i,:] = reduce(vcat,map(predictions) do pred
            err = sort!(1000 .* abs.(pred[idx] .- y[idx .+ 7]))
            n = length(err)
            rms,tail = sqrt(sum(abs2,err)/n),err[cld(99*n,100)]
            cell ? [rms,sum(err)/n,tail] : [rms,tail]
        end)
    end
    @assert maximum(abs,result-expected) < 1e-5 # mV
    result
end

function check(dirs)
    length(dirs)==2 || error("supply Silverbox and NMC directories")
    (;silverbox=replay(dirs[1],silver),nmc=replay(dirs[2],battery))
end
end

if abspath(PROGRAM_FILE)==@__FILE__
    PhysicalTransfer.BLAS.set_num_threads(1)
    println(PhysicalTransfer.check(ARGS))
end
