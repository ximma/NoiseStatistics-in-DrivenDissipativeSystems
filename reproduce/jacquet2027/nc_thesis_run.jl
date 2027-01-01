# What could lower the covariance of the thesis far from the turning point: pinhole at −k displaced or of another size, iris, disorder of the sample. Fluid of nc_thesis_fit.jl (η = 0.19,
# interaction × 0.59, first point at 1.073 times the power of the turning point), at the fluxes deduced from the data. One file per path in NC_CACHE/thesis.
include("nc_study.jl")
using Random
const ηT = 0.19; const ST = 0.59; const RT = 1.073 .* DATA.P ./ DATA.P[1]; const UT = ST / ηT .* detected_power()[1] .* 1e3
"""Random potential of rms `σ` (GHz) and correlation length `ℓ` (µm) on the grid of the spot."""
function rough(σ, ℓ, seed; N=66, L=132.0)
    rng = Xoshiro(seed); x = ((1:N) .- 0.5 .- N / 2) .* (L / N); n = randn(rng, N + 40, N + 40); w = [exp(-(a^2 + b^2) * (L / N)^2 / ℓ^2) for a in -10:10, b in -10:10]
    V = [sum(w .* n[i+10:i+30, j+10:j+30]) for i in 1:N, j in 1:N]; V .-= mean(V); V ./= std(V); 2π * σ * 1e-3 .* V[:]
end
nmat(o) = (o.S - Diagonal(o.I)) ./ sqrt.(o.I * o.I')
"""Noise behind the pinholes: in place, and with the one at −k displaced along x, or smaller."""
function detections(s)
    p = s.p; d = pins(p); out = Any[]
    for (lab, d1, d2) in (("in place", d, d), [("−k displaced by $x", d, PlanarPinhole(p; q=QPIN, iris=IRIS, shift=(x, 0.0))) for x in (0.0375, 0.075, 0.1)]..., ("both q = 0.025", (z = PlanarPinhole(p; q=0.025, iris=IRIS); z), z),
                          ("−k q = 0.025", d, PlanarPinhole(p; q=0.025, iris=IRIS)), ("iris 25", (y = PlanarPinhole(p; q=QPIN, iris=25.0); y), y))
        o = planar_noise(p, s.a, s.ω, d1, d2); push!(out, (; lab, N=nmat(o), I=o.I, slow=o.slow ./ sqrt.(o.I * o.I')))
    end; out
end
function tpath(up, Pj; V=nothing, is=6:-1:1, kw...)
    out = Any[]; prev = nothing
    for i in is
        P = RT[i] * Pj; s = prev === nothing ? tuned(P, 0.2, UT[i]; a0=up(P), V, kw...) : tuned(P, 0.2, UT[i]; prev, V, kw...); s === nothing && break
        push!(out, (; i, r=RT[i], ω=s.ω, share=share(s), det=V === nothing ? detections(s) : [(o = planar_noise(s.p, s.a, s.ω, pins(s.p)); (; lab="in place", N=nmat(o), I=o.I, slow=o.slow ./ sqrt.(o.I * o.I')))])); prev = s
    end; out
end
if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1); dir = mkpath(joinpath(ENV["NC_CACHE"], "thesis")); Ps, st = branch(; β=1.84); Pj = Ps[end]; up(P) = st[argmin(abs.(Ps .- P))]; jobs = Any[("clean", () -> tpath(up, Pj))]
    for σ in (2.0, 4.0, 8.0), seed in 1:3; push!(jobs, ("rough_$(σ)_$seed", () -> tpath(up, Pj; N=54, V=rough(σ, 4.0, seed; N=54)))); end
    Threads.@threads :greedy for (name, f) in jobs
        file = joinpath(dir, name * ".jls"); isfile(file) && continue; t = @elapsed r = try f() catch e; println(name, ": ", sprint(showerror, e)[1:min(end, 300)]); continue end; serialize(file, r); GC.gc(false); println("== $name, $(round(Int, t)) s")
        for q in r, o in q.det; @printf("  point %d r %.3f %-22s e_k %6.2f e_-k %6.2f cov %6.2f (slow part %6.2f) ratio %.1f share %.2f\n", q.i, q.r, o.lab, ηT * o.N[1, 1], ηT * o.N[2, 2], ηT * o.N[1, 2], ηT * o.slow[1, 2], o.I[1] / o.I[2], q.share); end; flush(stdout)
    end
end
