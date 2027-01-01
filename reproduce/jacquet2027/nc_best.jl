# Best setting for a noise reduction that the photodiodes can show (Thorlabs PDB450A), from the states of nc_study_run.jl (maps). The photocurrents of the two beams are recorded
# separately and subtracted with the best weights. Noise matrix in units of the shot noise of each beam: 1 + ηN + D, with D the electronic noise (noise-equivalent power) and the
# intensity noise of the pump laser in N. The lowest eigenvalue is the noise of the best difference, the electronic noise included: below 1, the correlation is quantum.
include("nc_study_table.jl")
const QE = 0.53 * PHOTON / 1.602e-19                                  # 0.53 A/W at the peak
const NEPS = (low=3.3e-12, mid=28.9e-12, high=123e-12)                 # W/√Hz for the bandwidths of 4, 45 and 150 MHz
const OUT = 0.25 * 0.95; const FRONT = 0.75 * 0.95                     # share of the light on the photodiodes: from the output mirror, from the front mirror; optics 0.95
dark(P; nep=NEPS.low) = nep^2 * QE / (2PHOTON * P)                     # P: power on the photodiode (W)
"""Noise matrix of the state `r` (interaction `S`, share `o` of the light on the photodiodes)."""
function detected(N, r, S, o; nep=NEPS.low)
    F = r.u / S * 1e-6; Diagonal([1 + dark(o * F; nep), 1 + dark(o * F * r.i21; nep)]) + o * QE .* N
end
"""Map k → r → list of states at the fluxes u."""
function states(β=1.84)
    D = Dict{Tuple{Float64,Float64},Vector{Any}}()
    for f in readdir(joinpath(ENV["NC_CACHE"], "study")); m = match(r"^(up|best)_([\d.]+)_([\d.]+)_([\d.]+)\.jls$", f); m === nothing && continue; parse(Float64, m[2]) == β || continue
        for r in deserialize(joinpath(ENV["NC_CACHE"], "study", f)); push!(get!(D, (r.k, round(r.r, digits=3)), Any[]), r); end; end
    for v in values(D); sort!(v; by=r -> r.u); unique!(r -> r.u, v); end; D
end
"""State at the flux `u`, interpolated in log u (N, ratio and response to the pump)."""
function interpolated(v, u)
    us = [r.u for r in v]; (u < us[1] * 0.999 || u > us[end] * 1.001) && return nothing; length(v) == 1 && return v[1]
    i = clamp(searchsortedlast(us, u), 1, length(us) - 1); a, b = v[i], v[i+1]; w = (u - a.u) / (b.u - a.u); mix(x, y) = (1 - w) .* x .+ w .* y        # N is nearly affine in u
    (; a.r, a.k, u, N=mix(a.N, b.N), i21=mix(a.i21, b.i21), T=mix(a.T, b.T), share=mix(a.share, b.share))
end
noise_dB(v, u, S, o; rin=-150, nep=NEPS.low) = (r = interpolated(v, u); r === nothing ? NaN : 10log10(eigmin(Symmetric(detected(withpump(r, S; rin=from_dB(rin)), r, S, o; nep)))))
function optimum(v, S, o; kw...)
    us = 10 .^ range(log10(v[1].u), log10(v[end].u), 60); x = [noise_dB(v, u, S, o; kw...) for u in us]; j = argmin(x); (x[j], us[j] / S)
end
if abspath(PROGRAM_FILE) == @__FILE__
    D = states(); ks = sort(unique(first.(keys(D)))); rs = sort(unique(last.(keys(D)))); rs = filter(r -> r >= 1 && count(k -> haskey(D, (k, r)), ks) > 4 || r > 1.5, rs)
    @printf("quantum efficiency %.3f; detected fraction: output mirror %.3f, front mirror %.3f\n", QE, OUT * QE, FRONT * QE)
    for S in (0.2, 1.0), (lab, o) in (("output mirror", OUT), ("front mirror", FRONT)), rin in (-150,)
        println("\ninteraction × $S, $lab, pump laser $rin dB/Hz: lowest noise in dB (power radiated at k, µW)"); println("   r   ", join([@sprintf("   k=%.2f       ", k) for k in ks]))
        for r in rs; println(@sprintf("%.3f ", r), join([haskey(D, (k, r)) && length(D[(k, r)]) > 1 ? (b = optimum(D[(k, r)], S, o; rin); @sprintf("%6.2f (%6.1f)", b...)) : "      -       " for k in ks], " ")); end
    end
end
