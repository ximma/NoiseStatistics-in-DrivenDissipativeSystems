# States and noise of the fluid with its probe (src/probed_planar.jl) along the loop, at any probe wavevector. Shared by the nc_study_*.jl scripts.
# The linear noise N = S/√(II) − 1 depends on the interaction S × nominal and on the radiated flux F only through u = S·F: states are computed for S = 1 and the flux u (in µW,
# `uW`), and N, with every radiated photon detected, is that of any S at the flux u/S. With the efficiency η the excess noises and the covariance are ηN.
include("nc_spot_scan.jl")
using Statistics
const MW = photons_per_ps(1e-3)                                        # photons/ps per µW
const PINS = Dict{Any,PlanarPinhole}(); const PLOCK = ReentrantLock()
"""Spot at the pump power `P` (units of nc_spot.jl). `V`: potential on the grid (ps⁻¹)."""
function plane(P, k; β=1.84, N=66, L=132.0, T=4.0, H=2, δ=δ0, γ=γ0, kw...)
    pol = spot_pol(; γ); f = profile(:flat, 50.0); F0 = sqrt(P * turning(; β, δ=δ0, γ=γ0)[2] / pol.g)
    ProbedPlane(; N, L, δ, γ, D=DDN._radD(pol), g=pol.g, β, gr_ratio=1 / X02, F=r -> F0 * f(r), probe=f, k, H, bath=T === nothing ? nothing : PhononBath(; T), kw...)
end
pins(p; q=QPIN, iris=IRIS) = lock(() -> get!(() -> PlanarPinhole(p; q, iris), PINS, (p.N, p.N * p.dx, p.even, q, iris)), PLOCK)
const WLO = 16.0                                                       # waist of the Gaussian local oscillators (µm): intensity ∝ exp(−2r²/w²)
"""Gaussian local oscillators of waist `w` at the wavevectors of the two beams, their centres at ±`d` along the probe (+d for the beam at k): harmonics −1, 0, 1, for `shape`."""
gaussian_lo(p; w=WLO, d=0.0) = (g(x0) = ComplexF64[exp(-((x - x0)^2 + y^2) / w^2) for x in p.x, y in p.y][:]; [g(-d), zeros(ComplexF64, p.N * p.M), g(d)])
"""Displacement ±d (µm) of the local oscillators for the probe wavevector `k`: the one that gives the largest entanglement far from the turning point (nc_modes_run.jl, `align`)."""
function lo_shift(k)
    f = joinpath(ENV["NC_CACHE"], "modes", "align.jls"); isfile(f) || error("run nc_modes_run.jl align first"); T = deserialize(f); i = findfirst(q -> abs(q.k - k) < 1e-6, T); i === nothing ? error("no alignment for k = $k") : T[i].d
end
"""Envelopes of the fluid alone from the radial state `ψ`."""
function envelopes(p, ψ; H=p.H)
    gr = RadialGrid(110.0; dr=0.5); itp(x) = (y = x / gr.dr + 0.5; k = clamp(floor(Int, y), 1, gr.N - 1); ψ[k] + (ψ[k+1] - ψ[k]) * (y - k))
    a0 = ComplexF64[itp(hypot(a, b)) for a in p.x, b in p.y][:]; [h == 0 ? a0 : zero(a0) for h in -H:H]
end
harmonics(a, H) = (h0 = length(a) ÷ 2; [abs(h) > h0 ? zero(a[1]) : a[h+h0+1] for h in -H:H])
"""State with the flux `u` (photons/ps) behind the pinhole at k, from the state `a` and the probe amplitude `A`."""
function atflux(p, a, ω, A, u; d=pins(p), cache=Ref{Any}(nothing))
    for _ in 1:8
        a, ok = solve_plane(p, a, ω, A; cache); ok || return nothing; I = planar_flux(p, d, a, 1); I > 0 || return nothing; abs(I / u - 1) < 1e-3 && return a, A; A *= sqrt(u / I)
    end
    nothing
end
"""[`_tuned`](@ref) with the memory of the factorisations given back at the end."""
tuned(a...; kw...) = (c = (Ref{Any}(nothing), Ref{Any}(nothing)); try _tuned(a...; caches=c, kw...) finally foreach(DDN._drop!, c) end)
center(p, a) = mean((p.g.*(abs2.(a[length(a)÷2+1])))[[hypot(x, y) < 25 for x in p.x, y in p.y][:]])
"""Resonance of the uniform fluid with the density of the centre: negative where the polariton is below the laser."""
guess(p, a) = (gn = center(p, a); A = p.D * p.k^2 - p.δ + 2gn + p.gr * p.γin / p.γr * gn / p.g; (A < 0 ? -1 : 1) * sqrt(max(A^2 - gn^2, 0.0)))
lightin(p, a) = DDN._κ0(p) * p.dx^2 * DDN._fold(p) * sum([hypot(x, y) < IRIS for x in p.x, y in p.y][:] .* abs2.(a[length(a)÷2+1]))
"""
State tuned to the maximum of the light at k for the pump power `P` and the flux `u` (µW): scan of the frequency of the probe from that of `prev` (or the estimate) by steps of 1.2 GHz,
then a parabola. Returns (; p, a, ω, A), or `nothing` if the branch of `prev` (or of the fluid alone `a0`) does not exist any more (light changed by more than `jump` in logarithm).
"""
function _tuned(P, k, u; caches, a0=nothing, prev=nothing, jump=0.35, step=2π * 1.2e-3, kw...)
    q = plane(P, k; kw..., H=1); d = pins(q); b = prev === nothing ? envelopes(q, a0) : harmonics(prev.a, 1); ω = prev === nothing ? guess(q, b) : prev.ω; A = prev === nothing ? nothing : prev.A; lo = 2π * 1.5e-3; cache = caches[1]; l0 = lightin(q, b)
    if A === nothing                                         # amplitude from the response to a tiny probe
        t = solve_plane(q, b, ω, 1e-3; cache); t[2] || return nothing; A = 1e-3 * sqrt(u * MW / planar_flux(q, d, t[1], 1)); b = t[1]; l0 = lightin(q, b)
        for c in (0.3, 0.7); t = solve_plane(q, b, ω, c * A; cache); t[2] || return nothing; b = t[1]; end
    end
    s = atflux(q, b, ω, A, u * MW; d, cache); s === nothing && return nothing; b, A = s; abs(log(lightin(q, b) / l0)) < jump || return nothing
    seen = Dict{Float64,Any}(); sg = ω < 0 ? -1 : 1; f(w) = get!(() -> (t = solve_plane(q, b, w, A; tol=1e-6, cache); t[2] && abs(log(lightin(q, t[1]) / l0)) < jump ? planar_flux(q, d, t[1], 1) : 0.0), seen, w); ω = sg * max(abs(ω), lo)
    for _ in 1:20
        x, y, z = f(ω - step), f(ω), f(ω + step); y >= x && y >= z && (ω = ω + step * clamp((x - z) / (2 * (x - 2y + z)), -1, 1); break); n = x > z ? ω - step : ω + step; sg * n < lo && (ω = sg * lo; break); ω = n
    end
    ω = sg * max(sg * ω, lo); p = plane(P, k; kw...); s = atflux(p, harmonics(b, p.H), ω, A, u * MW; d, cache=caches[2]); s === nothing && return nothing
    abs(log(lightin(p, s[1]) / l0)) < jump ? (; p, a=s[1], ω, A=s[2], P, k, u) : nothing
end
"""Covariance (units of the shot noise) of the beam at k with the conjugate of a second, independent probe at the angle `φ` (degrees) from the first: the slow fluctuations only."""
function control(p, o, φ)
    full(x) = (y = reshape(x, p.N, p.M) ./ DDN._fold(p); p.even ? hcat(reverse(y; dims=2), y) : y); c, s = cosd(φ), sind(φ); tot = 0.0; g(i) = (i - 0.5 - p.N / 2) * p.dx
    for (f1, f2) in zip(o.forms[1], o.forms[2])
        F1, F2 = full(f1), full(f2)
        for j in 1:p.N, i in 1:p.N
            x, y = g(i), g(j); X, Y = (c * x + s * y) / p.dx + p.N / 2 + 0.5, (-s * x + c * y) / p.dx + p.N / 2 + 0.5; a, b = floor(Int, X), floor(Int, Y); (1 <= a < p.N && 1 <= b < p.N) || continue; u, v = X - a, Y - b
            tot += real(F1[i, j] * conj((1 - u) * (1 - v) * F2[a, b] + u * (1 - v) * F2[a+1, b] + (1 - u) * v * F2[a, b+1] + u * v * F2[a+1, b+1]))
        end
    end
    tot / p.dx^2 / sqrt(o.I[1] * o.I[2])
end
share(s) = (p = s.p; h = p.H; m = [hypot(x, y) < IRIS for x in p.x, y in p.y][:]; sum(m .* (abs2.(s.a[h]) .+ abs2.(s.a[h+2]))) / sum(m .* abs2.(s.a[h+1])))
"""Noise of a state: N at the frequencies `fs` (GHz), its slow part, response to the pump T = d ln I/d ln P, ratio of the beams, control at `φs`."""
function summary(s; fs=(1.5e-3, 1.0), φs=(90,))
    os = [planar_noise(s.p, s.a, s.ω, pins(s.p); f=f * 1e9) for f in fs]; nm(o, S) = S ./ sqrt.(o.I * o.I'); o = os[1]
    (; s.P, s.k, s.u, ω=s.ω / 2π * 1e3, N=[nm(x, x.S - Diagonal(x.I)) for x in os], slow=[nm(x, x.slow) for x in os], T=o.T_pump ./ o.I, i21=o.I[2] / o.I[1], ctl=[control(s.p, o, φ) for φ in φs], share=share(s), light=lightin(s.p, s.a) / MW)
end
"""N with the intensity noise of the pump (one-sided, 1/Hz) for the flux F = u/S."""
withpump(r, S; rin=from_dB(-150), i=1) = r.N[i] .+ DDN._two_sided(rin, 0.0) * r.u * MW / S .* [1, sqrt(r.i21)] .* [1, sqrt(r.i21)]' .* (r.T * r.T')
