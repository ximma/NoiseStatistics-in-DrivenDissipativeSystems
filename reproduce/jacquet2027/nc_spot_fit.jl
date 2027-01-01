# Fit of the six points of Figs. 6.10(c) and 6.11(b) with the 100 µm spot. Unknown: position r0 of the turning point (first point at r0 times
# the power of the turning point), detected fraction η, interaction g × s, fraction l of the leaked pump light that passes (1: perfect optics
# and the pump profile assumed; less with a smoother edge).
# `floor`: constant noise (mW) added to the photodiode at −k, uncorrelated with the light; fitted analytically.
# Scaling with s at fixed blueshift and probe flux: probe–probe part of the slow noise ∝ s, probe–leak ∝ 1, leak–leak and leaked flux ∝ 1/s.
include("nc_spot_scan.jl")
const SC = (c=0.1 .* covariance() .+ 0.03, k=0.1 .* DATA.excess_k .+ 0.05, m=0.1 .* DATA.excess_mk .+ 0.15)
const R0S = [1.0, 1.01, 1.02, 1.03, 1.045, 1.06, 1.08, 1.11, 1.15, 1.2, 1.26, 1.33]
"""Density of the probe's light in the fluid (both modes) over that of the fluid, averaged inside the iris."""
probe_fraction(s) = (w = DDN.radial_weights(s.rs.grid) .* (s.rs.grid.r .< IRIS); sum(w .* (abs2.(s.f[1]) .+ abs2.(s.f[2]))) / s.nθ / sum(w .* abs2.(s.ψ0)))
a_flux(s, det) = DDN._γrad(s) * sum(abs2, DDN._pinhole_matrix(det, s.rs.grid, s.nθ, 1) * vec(s.f[1]))
"""Pieces of the noise at unit radiated probe flux for the six pump powers."""
function pieces(Ps, st, r; β, det=PinholePair(KP, QPIN; iris=IRIS), T=4.0, pkw=(;), kw...)
    i = argmin(abs.(Ps .- r * Ps[end])); s = probed(Ps[i], st[i]; β, T, pkw..., kw...)
    a = spot_noise(s, det; flux=1.0); b = spot_noise(s, det; flux=1.0, leak=true); c = spot_noise(s, det; flux=1e-12, leak=true)
    sh = Diagonal(c.leak); (; i21=a.I[2], pairs=a.pairs, mm=a.slow, ll=c.slow - sh, ml=b.slow - a.slow - c.slow, leak=c.leak, Tm=a.T_pump .* a.I, Tl=b.T_pump .* b.I .- a.T_pump .* a.I,
        s90=sum(a.channels[ℓ][1, 2] * cos(ℓ * π / 2) for ℓ in keys(a.channels)), ρ=probe_fraction(s) / a_flux(s, det))
end
"""Excess noises, covariance and ratio of the powers for a detected flux `Ik` (probe and leak) in the beam at +k."""
function prediction(p, Ik, η, s, l; rin=0.0)
    F = Ik / η - l * p.leak[1] / s; F > 0 || return nothing
    I0 = F .* [1, p.i21] .+ l / s .* p.leak; y = F .* p.Tm .+ l / s .* p.Tl
    S = F .* p.pairs .+ s * F^2 .* p.mm .+ sqrt(l) * F .* p.ml .+ l / s .* (p.ll + Diagonal(p.leak)) .+ DDN._two_sided(rin, 0.0) .* (y * y')
    b = beam_statistics((; I=η .* I0, S=η^2 .* S .+ η * (1 - η) .* Diagonal(I0))); (b.excess..., b.covariance, I0[1] / I0[2], p.ρ * F * s, η * s * F * p.s90 / sqrt(p.i21))   # …, probe/fluid density, covariance of the probe at kx with the conjugate of a second probe along y (control of Fig. 6.9b)
end
const SQLM = SLOPE .* detected_power()[2]                               # shot noise (mW) of the beam at −k
function chi(o; ratio=false, floor=false)
    d = DATA.excess_mk .- getindex.(o, 2); u = 1 ./ SQLM; Δ = floor ? max(0.0, sum(d .* u ./ SC.m .^ 2) / sum(abs2, u ./ SC.m)) : 0.0
    c = sum(abs2, (getindex.(o, 1) .- DATA.excess_k) ./ SC.k) + sum(abs2, (d .- Δ .* u) ./ SC.m) + sum(abs2, (getindex.(o, 3) .- covariance()) ./ SC.c)
    (c + (ratio ? sum(x -> abs2(log(x[4] / 16.6) / 0.2), o) : 0.0), Δ)
end
ccontrol(o, Δ, i) = o[i][6] / sqrt((1 + o[i][1]) * (1 + o[i][2] + Δ / SQLM[i]))
function best(tab; ls=0.0, ratio=false, floor=false, rin=0.0, ρmax=Inf, control=false, ηs=(0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45), ss=10 .^ (-2:0.1:0.7))
    Pk = photons_per_ps.(detected_power()[1]); B = (Inf,)
    for (r0, ps) in tab, η in ηs, s in ss, l in ls
        o = [prediction(ps[i], Pk[i], η, s, l; rin) for i in 1:6]; any(isnothing, o) && continue; maximum(x -> x[5], o) > ρmax && continue
        c, Δ = chi(o; ratio, floor); control && (c += abs2((ccontrol(o, Δ, 3) - 0.01) / 0.02)); c < B[1] && (B = (c, r0, η, s, l, Δ, [(x[1], x[2] + Δ / SQLM[i], x[3], x[4], x[5], ccontrol(o, Δ, i)) for (i, x) in enumerate(o)]))
    end
    B
end
brief(lab, B) = B[1] == Inf ? println("  ", lab, ": none") : @printf("  %s: χ² %.0f, r0 = %.3f, η = %.3f, g × %.2f, leak %.3f, added noise at −k %.1e mW (dark noise %.1e)\n", lab, B[1:6]..., lin(DARK))
show_best(lab, B) = (brief(lab, B); B[1] == Inf || for (n, j) in (("e_k", 1), ("e_−k", 2), ("cov", 3), ("ratio", 4), ("probe/fluid", 5), ("C control", 6)); println("      ", rpad(n, 12), join([@sprintf("%7.2f", x[j]) for x in B[7]])); end)
table(; β, kind=:flat, w=50.0, kw...) = ((Ps, st) = branch(; β, kind, w, P0=kind === :gauss ? 4.0 : 3.2); Dict(r0 => [pieces(Ps, st, r0 * P / DATA.P[1]; β, kind, w, kw...) for P in DATA.P] for r0 in R0S))
if abspath(PROGRAM_FILE) == @__FILE__
    println("measured"); for (n, v) in (("e_k", DATA.excess_k), ("e_−k", DATA.excess_mk), ("cov", covariance())); println("      ", rpad(n, 12), join([@sprintf("%7.2f", x) for x in v])); end
    LS = [0.0; 10 .^ (-3:0.5:0.0)]
    for (lab, kw) in (("β = 0.49", (; β=0.49)), ("β = 1.84", (; β=1.84)), ("β = 3.2", (; β=3.2)), ("β = 1.84, Gaussian pump, waist 60 µm", (; β=1.84, kind=:gauss, w=60.0)), ("β = 3.2, Gaussian pump, waist 60 µm", (; β=3.2, kind=:gauss, w=60.0)),
        ("β = 1.84, Gaussian probe, waist 50 µm", (; β=1.84, pkw=(; probe=:gauss))), ("β = 1.84, pinhole 0.05 µm⁻¹", (; β=1.84, det=PinholePair(KP, 0.05; iris=IRIS))), ("β = 1.84, iris 35 µm", (; β=1.84, det=PinholePair(KP, QPIN; iris=35.0))),
        ("β = 1.84, 0.3 K", (; β=1.84, T=0.3)), ("β = 1.84, 2 K", (; β=1.84, T=2.0)))
        println("\n", lab); t = table(; kw...); serialize(joinpath(get(ENV, "NC_CACHE", tempdir()), replace(lab, r"[^0-9a-zA-Z]+" => "_") * ".jls"), t)
        full = lab in ("β = 0.49", "β = 1.84", "β = 3.2") || occursin("pump", lab)
        full && show_best("any probe strength", best(t; ls=LS, floor=true))
        show_best("probe ≤ 10 % of the fluid", best(t; ls=LS, floor=true, ρmax=0.1))
        full || continue
        show_best("probe ≤ 10 %, with the two-probe control at the third point", best(t; ls=LS, floor=true, ρmax=0.1, control=true))
        show_best("probe ≤ 10 %, no added noise, no leak", best(t; ρmax=0.1))
        brief("probe ≤ 10 %, pump at −145 dB/Hz", best(t; ls=LS, floor=true, ρmax=0.1, rin=from_dB(-145)))
    end
end
