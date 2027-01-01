# Noise of the two beams for the 100 µm spot against the pump power: pairs, slow noise, light of the pump in the pinholes.
include("nc_spot.jl")
const IRIS = 43.0; const QPIN = 0.075                                   # radii read on Fig. 6.4: 43 µm, 0.075 µm⁻¹
"""States on the higher branch from P = 4 (uniform turning point = 1) down to the turning point; returns the powers and the states."""
function branch(; β, step=0.997, P0=3.2, kw...)
    ψ, ok, _ = upper(P0; β, kw...); ok || error("no higher branch"); Ps = P0 .* step .^ (0:900); st = follow(Ps, ψ; β, kw...)
    Ps[1:length(st)], st
end
"""Probe with the flat profile of the pump (`:flat`) or Gaussian, tuned to the maximum of the detected light at +k."""
function probed(P, ψ; β, T=4.0, probe=:flat, wp=50.0, kw...)
    s = spot(P; β, kw...); f = profile(probe, wp); x = (1 + β) * s.pol.g * abs2(ψ[1]) / δ0; gn = x * δ0 / (1 + β)
    ω0 = bogoliubov_frequency(fluid(x; β)[1], gn); E = DDN._pinhole_matrix(PinholePair(KP, QPIN; iris=IRIS), s.grid, 96, 1)
    mk(ω) = ProbedSpot(s, ψ, ω, (r, θ) -> f(r) * cis(KP * r * cos(θ)); gr_ratio=1 / X02, bath=T === nothing ? nothing : PhononBath(; T))
    ωs = ω0 .* (0.7:0.1:1.5); q = [sum(abs2, E * vec(mk(ω).f[1])) for ω in ωs]; i = clamp(argmax(q), 2, length(ωs) - 1)
    a, b, c = q[i-1], q[i], q[i+1]; mk(ωs[i] + 0.1ω0 * clamp((a - c) / (2 * (a - 2b + c)), -1, 1))
end
if abspath(PROGRAM_FILE) == @__FILE__
    Pk, _ = detected_power(); η = 0.2; d = PinholePair(KP, QPIN; iris=IRIS)
    for β in (1.84, 0.49, 3.2), kind in (:flat,)
        Ps, st = branch(; β, kind); w = radial_weights(spot(1.0; β).grid); N(ψ) = sum(w .* abs2.(ψ))
        @printf("\nβ = %.2f, %s spot: turning point at P = %.3f of the uniform turning point\nP/P_TP   x(0)  ω/2π ratio | pairs: e e cov | + slow (30 µW): e e cov C | T_pump | leaked µW(η) k,-k | + leak: e e cov C | slow e_k by |ℓ| = 0..6\n", β, kind, Ps[end])
        for r in (1.0, 1.01, 1.03, 1.07, 1.155, 1.302, 1.437, 1.557, 1.656)
            i = argmin(abs.(Ps .- r * Ps[end])); ψ = st[i]; s = probed(Ps[i], ψ; β, kind)
            F = photons_per_ps(0.03) / η; o = spot_noise(s, d; flux=F); l = spot_noise(s, d; flux=F, leak=true)
            a, b, c = spot_statistics(o, η; slow=0.0), spot_statistics(o, η), spot_statistics(l, η)
            @printf("%.3f  %.3f  %5.1f %5.1f | %.2f %.2f %.2f | %.2f %.2f %.2f %.2f | %.2f %.2f | %.1f %.1f | %.2f %.2f %.2f %.2f | %s\n", Ps[i] / Ps[end], (1 + β) * s.rs.pol.g * abs2(ψ[1]) / δ0,
                s.ω / 2π * 1e3, o.I[1] / o.I[2], a.excess..., a.covariance, b.excess..., b.covariance, b.C, o.T_pump..., (l.leak .* η ./ photons_per_ps(1e-3))...,
                c.excess..., c.covariance, c.C, join([@sprintf("%.2f", η * o.channels[ℓ][1, 1] / F) for ℓ in 0:6], " "))
        end
    end
end
