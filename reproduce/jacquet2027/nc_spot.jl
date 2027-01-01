# Axisymmetric fluid of the 100 µm spot: pump profiles and bistability loop. Shared by the nc_spot_*.jl scripts.
include("nc_common.jl")
const DDN = DrivenDissipativeNoise
spot_pol(; γ=γ0) = Polariton(; ħ=0.6582, m=MASS / 1.0546e-34 * 0.6582, γ, g=ħg / 0.6582, ω0=0.0)
"""Pump amplitude profiles of unit maximum: `:gauss`, intensity waist w (1/e² radius); `:flat`, super-Gaussian of order 8, radius w."""
profile(kind, w) = kind === :gauss ? (r -> exp(-r^2 / w^2)) : (r -> exp(-(r / w)^8))
"""Setup whose pump has the intensity P at the centre, in units of the turning point of the uniform fluid."""
function spot(P; β, kind=:flat, w=50.0, R=110.0, dr=0.5, δ=δ0, γ=γ0)
    pol = spot_pol(; γ); gr = RadialGrid(R; dr); _, Pt = turning(; β, δ, γ); f = profile(kind, w)
    F0 = sqrt(P * Pt / pol.g)
    radial_setup(pol, gr; C=0, δ0=δ, β, γ, F=r -> F0 * f(r), absorber=RadialAbsorber(0.3, R - 25.0))
end
"""Stationary states for the increasing or decreasing list `Ps`; `nothing` where the branch followed no longer exists."""
function follow(Ps, start; jump=0.3, kw...)
    ψ = start; out = Any[]
    for P in Ps
        s = spot(P; kw...)
        φ, ok, _ = DDN._radnewton(s, copy(ψ), 1.0; tol=1e-11, maxiter=40, verbose=false)
        w = radial_weights(s.grid); n(x) = sum(w .* abs2.(x))
        if !ok || abs(log(n(φ) / n(ψ))) > jump; break; end
        push!(out, φ); ψ = φ
    end
    out
end
upper(P; kw...) = (s = spot(P; kw...); DDN._radnewton(s, DDN._radguess(s, 1.0), 1.0; tol=1e-11, maxiter=100, verbose=false))
