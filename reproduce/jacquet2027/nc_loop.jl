# Bistability loop of the 100 µm spot against Fig. 6.10(a). Shared functions: quasi-static ramps in time on the radial grid.
include("nc_spot.jl"); include("nc_loop_data.jl")
using SparseArrays, Statistics
"""Ramp of the pump through the powers `Ps` (uniform turning point at δ0 = 1), `t` ps at each. Returns the light of the fluid at each power.
Implicit in the kinetic energy, the losses and the density extrapolated to half a step; the reservoir follows the fluid (β)."""
function ramp(Ps; β=1.84, δ=δ0, γ=γ0, kind=:flat, w=50.0, V=0.0, t=3000.0, dt=0.1, R=90.0, dr=0.75, tol=1e-7, keep=false, start=nothing)
    pol = spot_pol(; γ); gr = RadialGrid(R; dr); _, Pt = turning(; β, δ=δ0, γ=γ0); f = profile(kind, w).(gr.r); Vr = V isa Function ? V.(gr.r) : fill(V, gr.N)
    rs = radial_setup(pol, gr; C=0, δ0=δ, β, γ, V=Vr, F=0.0, absorber=RadialAbsorber(0.3, R - 20.0)); H = DDN._radH(rs, 0) - im * spdiagm(0 => rs.κ)
    L = Tridiagonal(Matrix(H)); ψ = start === nothing ? zeros(ComplexF64, gr.N) : copy(start); wt = radial_weights(gr); out = Float64[]; st = Vector{ComplexF64}[]; Gn = (1 + β) * pol.g
    for P in Ps
        F = sqrt(P * Pt / pol.g) .* f; n1 = abs2.(ψ); N0 = 0.0
        for k in 1:round(Int, t / dt)
            n0 = abs2.(ψ); U = Gn .* (1.5 .* n0 .- 0.5 .* n1); n1 = n0; A = Tridiagonal(im * dt / 2 .* L.dl, 1 .+ im * dt / 2 .* (L.d .+ U), im * dt / 2 .* L.du)
            ψm = A \ (ψ .- im * dt / 2 .* F); ψ = 2 .* ψm .- ψ
            if k % 1000 == 0; N1 = sum(wt .* abs2.(ψ)); abs(N1 - N0) < tol * N1 && break; N0 = N1; end
        end
        push!(out, sum(wt .* abs2.(ψ))); keep && push!(st, copy(ψ))
    end
    keep ? (out, st) : out
end
"""Powers of the lower turning point and the turning point and the two branches, steps of 2 %."""
function loop(; Pmin=0.35, Pmax=3.6, step=1.02, kw...)
    Ps = Pmin .* step .^ (0:round(Int, log(Pmax / Pmin) / log(step))); n = ramp([Ps; reverse(Ps)]; kw...); K = length(Ps)
    up, dn = n[1:K], reverse(n[K+1:end]); j(x) = argmax(diff(log.(x))); (; Ps, up, dn, Pup=sqrt(Ps[j(up)] * Ps[j(up)+1]), Pdown=sqrt(Ps[j(dn)] * Ps[j(dn)+1]), sup=maximum(diff(log.(up))), sdn=maximum(diff(log.(dn))))
end
