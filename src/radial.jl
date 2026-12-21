# Radial solver for axisymmetric stationary states and their Bogoliubov modes.
#
# Units as in the rest of the package: µm, ps, meV, frequencies in ps⁻¹ in the frame rotating
# at the pump frequency. In two dimensions the field ψ is in µm⁻¹ (|ψ|² is an areal density),
# g is in µm² ps⁻¹ (energy ħ g n), and pump amplitudes F are in ps⁻¹ µm⁻¹.
#
# Mean field. The stationary state is ψ₀(r) e^{iCθ}, with
#
#   0 = [−D Δ_C − δ₀ + V(r) + (1+β) g |ψ₀|² − iκ(r)] ψ₀ + F(r),
#   Δ_ℓ = ∂_r² + (1/r)∂_r − ℓ²/r²,   D = ħ/2m = kinetic(pol, 1),
#
# for a pump F(r) e^{iCθ} (package convention i∂ₜψ = … + F). κ(r) = γ/2 + η(r) is the
# amplitude damping, η the absorbing layer, and β g |ψ|² the frozen exciton reservoir
# (g_r n_r = β g n, as in `design.jl`).
#
# Bogoliubov modes. δψ = u(r) e^{i(C+m)θ} e^{−iωt} + v*(r) e^{i(C−m)θ} e^{+iω*t} gives
#
#   ω u =  A_{C+m} u + g ψ₀² v
#   ω v = −A*_{C−m} v − g ψ₀*² u,   A_ℓ = −D Δ_ℓ − δ₀ + V + (2+β) g |ψ₀|² − iκ,
#
# the lab-frame form (u carries the lab-frame orbital angular momentum C+m). The reservoir
# is static on Bogoliubov time scales: it enters A as the potential β g n and not B. Uniform
# losses shift every eigenvalue by −iγ/2.
#
# Discretisation. Cell-centred grid r_j = (j − ½)δr, j = 1…N, with the conservative (finite
# volume) stencil
#
#   (Δ_ℓ f)_j = [r_{j+½}(f_{j+1} − f_j) − r_{j−½}(f_j − f_{j−1})]/(r_j δr²) − ℓ² f_j/r_j².
#
# The axis is a cell face, r_{½} = 0, so no boundary condition is imposed there and none is
# needed: the flux through r = 0 vanishes identically, which selects the regular solution
# (f'(0) = 0 for ℓ = 0, f ∝ r^|ℓ| otherwise), and no point sits at the singular r = 0. The
# stencil is symmetric for the weight r_j δr, so the discrete Bogoliubov operator keeps the
# exact σ₃ pseudo-Hermiticity of the continuum one with the norm Σ 2π r_j δr (|u|² − |v|²).
# The outer wall is Dirichlet at R = r_{N+1} = (N + ½)δr (or Neumann, zero flux through
# r_{N+½}). The scheme is second order in δr.

using SparseArrays: SparseMatrixCSC, spdiagm
import KrylovKit

"""
    RadialGrid(R, N)
    RadialGrid(R; dr)

Cell-centred radial grid on 0 < r < R (µm): `r[j] = (j − ½) dr`, `j = 1…N`, with the
outer wall at `R = (N + ½) dr` (the next cell centre). With `dr` given, `N` is rounded
and `dr` adjusted so that the wall sits exactly at `R`.
"""
struct RadialGrid{T<:AbstractFloat}
    R::T
    N::Int
    dr::T
    r::Vector{T}
end
function RadialGrid(R::Real, N::Integer)
    T = float(typeof(R))
    dr = T(R) / (N + T(1) / 2)
    RadialGrid{T}(T(R), Int(N), dr, [(j - T(1) / 2) * dr for j in 1:N])
end
RadialGrid(R::Real; dr::Real) = RadialGrid(R, max(1, round(Int, R / dr - 1 / 2)))
Base.show(io::IO, g::RadialGrid) = print(io, "RadialGrid(R=$(g.R) µm, N=$(g.N), dr=$(g.dr) µm)")

"""Quadrature weights 2π r_j δr (µm²) of the grid: Σ w |f|² ≈ ∫ d²r |f e^{iℓθ}|²."""
radial_weights(g::RadialGrid) = 2π .* g.r .* g.dr

"""
    radial_laplacian(grid, ℓ; outer=:dirichlet)

Sparse N × N matrix of Δ_ℓ = ∂_r² + (1/r)∂_r − ℓ²/r² (µm⁻²), second-order conservative
stencil (see the header of `radial.jl`). `outer = :dirichlet` puts f = 0 at r = R;
`:neumann` sets zero flux through r = N δr.
"""
function radial_laplacian(g::RadialGrid{T}, ℓ::Real; outer::Symbol=:dirichlet) where {T}
    N, dr, r = g.N, g.dr, g.r
    outer in (:dirichlet, :neumann) || throw(ArgumentError("outer must be :dirichlet or :neumann"))
    up = [j * dr / (r[j] * dr^2) for j in 1:N-1]               # r_{j+½}/(r_j δr²)
    lo = [(j - 1) * dr / (r[j] * dr^2) for j in 2:N]           # r_{j−½}/(r_j δr²)
    d = [-((j - 1) + (j < N || outer === :dirichlet ? j : 0)) * dr / (r[j] * dr^2) - ℓ^2 / r[j]^2 for j in 1:N]
    spdiagm(-1 => lo, 0 => d, 1 => up)
end

"""
    RadialAbsorber(η0, ra)

Absorbing layer η(r) = η0((r − ra)/(R − ra))² for r > ra (ps⁻¹), added to the amplitude
damping: γ → γ + 2η.
"""
struct RadialAbsorber{T}
    η0::T
    ra::T
end
RadialAbsorber(η0::Real, ra::Real) = (T = promote_type(float(typeof(η0)), float(typeof(ra))); RadialAbsorber{T}(T(η0), T(ra)))
_radabsorber(a::RadialAbsorber, g::RadialGrid) = [r > a.ra ? a.η0 * ((r - a.ra) / (g.R - a.ra))^2 : zero(r) for r in g.r]

"""
    RadialSetup

Axisymmetric geometry: polariton parameters `pol`, grid, vortex charge `C`, detuning
`δ0 = ω_p − ω_0` (ps⁻¹), real potential `V(r)` (ps⁻¹), amplitude damping `κ(r)` (ps⁻¹,
γ/2 and absorber included), pump radial profile `F(r)` (ps⁻¹ µm⁻¹; the pump is
F(r) e^{iCθ}), frozen-reservoir ratio `β`, and the outer boundary condition. Build it with
[`radial_setup`](@ref).
"""
struct RadialSetup{T<:AbstractFloat}
    pol::Polariton{T}
    grid::RadialGrid{T}
    C::Int
    δ0::T
    V::Vector{T}
    κ::Vector{T}
    F::Vector{Complex{T}}
    β::T
    outer::Symbol
end

"""
    radial_setup(pol, grid; C, δ0, F=0, V=0, β=0, γ=pol.γ, absorber=nothing, outer=:dirichlet)

Assemble a [`RadialSetup`](@ref). `F` and `V` are vectors on the grid, functions of r, or
constants. `absorber` is a [`RadialAbsorber`](@ref) (or `nothing`). The dispersion must be
parabolic (D = ħ/2m = `kinetic(pol, 1)`).
"""
function radial_setup(pol::Polariton{T}, grid::RadialGrid{T}; C::Integer, δ0::Real, F=0, V=0, β::Real=0,
    γ::Real=pol.γ, absorber=nothing, outer::Symbol=:dirichlet) where {T}
    _radD(pol)
    prof(x, S) = x isa AbstractVector ? Vector{S}(x) : x isa Function ? S[x(r) for r in grid.r] : fill(S(x), grid.N)
    κ = fill(T(γ) / 2, grid.N)
    absorber === nothing || (κ .+= _radabsorber(absorber, grid))
    RadialSetup{T}(pol, grid, Int(C), T(δ0), prof(V, T), κ, prof(F, Complex{T}), T(β), outer)
end

function _radD(pol::Polariton)
    D = kinetic(pol, 1.0)
    isapprox(kinetic(pol, 2.0), 4D; rtol=1e-12) ||
        throw(ArgumentError("the radial solver needs the parabolic dispersion (finite-difference Laplacian)"))
    D
end

# real part of the linear operator: −D Δ_ℓ − δ0 + V + diag(extra)
_radH(rs::RadialSetup, ℓ, extra=0) = -_radD(rs.pol) .* radial_laplacian(rs.grid, ℓ; outer=rs.outer) +
                                       spdiagm(0 => -rs.δ0 .+ rs.V .+ extra)

# ---------------------------------------------------------------------------------------
# Stationary state

"""
    radial_residual(rs, ψ; s=1)

Residual [−DΔ_C − δ0 + V + (1+β)g|ψ|² − iκ]ψ + sF of the radial stationary GPE (ps⁻¹ µm⁻¹).
"""
function radial_residual(rs::RadialSetup, ψ::AbstractVector; s::Real=1)
    G = (1 + rs.β) * rs.pol.g
    _radH(rs, rs.C) * ψ .+ (G .* abs2.(ψ) .- im .* rs.κ) .* ψ .+ s .* rs.F
end

function _radnewton(rs::RadialSetup{T}, ψ::Vector{Complex{T}}, s; tol, maxiter, verbose) where {T}
    N = rs.grid.N
    G = (1 + rs.β) * rs.pol.g
    Hr = _radH(rs, rs.C)
    Hi = spdiagm(0 => -rs.κ)
    res(ψ) = Hr * ψ .+ (G .* abs2.(ψ) .- im .* rs.κ) .* ψ .+ s .* rs.F
    scale(ψ) = norm(s .* rs.F) + norm(G .* abs2.(ψ) .* ψ) + norm(Hr * ψ) + eps(T)
    ρ = res(ψ); nr = norm(ρ)
    for it in 1:maxiter
        rel = nr / scale(ψ)
        verbose && println("  newton s=$s it=$it |res|/scale=$rel")
        rel < tol && return ψ, true, it
        a, b = real.(ψ), imag.(ψ)
        J = [Hr+spdiagm(0 => G .* (3a .^ 2 .+ b .^ 2)) -Hi+spdiagm(0 => 2G .* a .* b)
             Hi+spdiagm(0 => 2G .* a .* b) Hr+spdiagm(0 => G .* (a .^ 2 .+ 3b .^ 2))]
        δ = J \ vcat(real.(ρ), imag.(ρ))
        dψ = complex.(δ[1:N], δ[N+1:2N])
        λ = one(T)
        while true
            ψn = ψ .- λ .* dψ
            ρn = res(ψn); nn = norm(ρn)
            if nn < (1 - λ / 4) * nr || λ < 1 / 256
                ψ, ρ, nr = ψn, ρn, nn
                break
            end
            λ /= 2
        end
        all(isfinite, ψ) || return ψ, false, it
    end
    ψ, nr / scale(ψ) < tol, maxiter
end

"""
Local homogeneous upper-branch guess: the largest root n of
|F|² = n[(δ_eff − (1+β)g n)² + κ²], δ_eff = δ0 − V − D(k² + C²/r²), with k the local
phase gradient of F, and ψ = −F/(−δ_eff + (1+β)g n − iκ).
"""
function _radguess(rs::RadialSetup{T}, s) where {T}
    D = _radD(rs.pol); G = (1 + rs.β) * rs.pol.g; r = rs.grid.r; N = rs.grid.N
    F = s .* rs.F
    ψ = zeros(Complex{T}, N)
    for j in 1:N
        abs(F[j]) == 0 && continue
        jp, jm = min(j + 1, N), max(j - 1, 1)
        k = (jp == jm) ? zero(T) : angle(F[jp] / F[jm]) / (r[jp] - r[jm])
        δe = rs.δ0 - rs.V[j] - D * (k^2 + rs.C^2 / r[j]^2)
        κ = rs.κ[j]
        # cubic in x = G n: x³ − 2δe x² + (δe² + κ²) x − G|F|² = 0
        c = (1.0, -2δe, δe^2 + κ^2, -G * abs2(F[j]))
        x = maximum(real(z) for z in _radcubic(c...) if abs(imag(z)) < 1e-8 * (1 + abs(z)))
        ψ[j] = -F[j] / (-δe + x - im * κ)
    end
    ψ
end
function _radcubic(a, b, c, d)                     # roots of a x³ + b x² + c x + d (companion matrix)
    eigvals([0 0 -d/a; 1 0 -c/a; 0 1 -b/a])
end

"""
    radial_steady_state(rs; guess=:upper, s_hi=1.5, nramp=10, tol=1e-12, maxiter=50, verbose=false)

Stationary radial GPE (see the header of `radial.jl`) solved by Newton–Raphson in
(Re ψ, Im ψ) with the sparse 2N × 2N Jacobian and a backtracking line search. Returns ψ₀(r)
(µm⁻¹), the radial part of ψ₀(r) e^{iCθ}.

- `guess = :upper` (default): the pump is first scaled to `s_hi·F`, where Newton starts
  from the local homogeneous upper-branch solution, and then continued in amplitude down to
  `F` in `nramp` steps (steps are halved if Newton fails). Starting above the bistability
  window and lowering the pump keeps the fluid on the upper branch, as a pump ramped up from
  below would in time.
- `guess = ψ` (a vector): Newton at the nominal pump from `ψ` (no continuation). Use this
  for F = 0 problems (e.g. a conservative vortex at fixed chemical potential δ0).

The relative residual |res|/(|F| + |g n ψ| + |Hψ|) is below `tol` on return (an error is
thrown otherwise).
"""
function radial_steady_state(rs::RadialSetup{T}; guess=:upper, s_hi::Real=1.5, nramp::Integer=10,
    tol::Real=1e-12, maxiter::Integer=50, verbose::Bool=false) where {T}
    if guess isa AbstractVector
        ψ, ok, _ = _radnewton(rs, Vector{Complex{T}}(guess), one(T); tol, maxiter, verbose)
        ok || error("radial_steady_state: Newton did not converge from the given guess")
        return ψ
    end
    guess === :upper || throw(ArgumentError("guess must be :upper or a vector"))
    s = T(s_hi)
    ψ, ok, _ = _radnewton(rs, _radguess(rs, s), s; tol, maxiter, verbose)
    ok || error("radial_steady_state: Newton did not converge at s = $s from the upper-branch guess")
    ds = (s - 1) / nramp
    while s > 1
        st = max(s - ds, one(T))
        ψn, ok, _ = _radnewton(rs, copy(ψ), st; tol, maxiter, verbose)
        if ok
            ψ, s = ψn, st
        else
            ds /= 2
            ds < 1e-6 * s_hi && error("radial_steady_state: continuation stalled at s = $s (fold of the upper branch?)")
        end
    end
    ψ
end

"""
    radial_profiles(rs, ψ0)

Local hydrodynamic profiles of ψ₀(r) e^{iCθ}: density `n = |ψ₀|²` (µm⁻²), radial velocity
`vr = (ħ/m) Im(ψ₀* ∂_r ψ₀)/n` (µm/ps, centred differences), azimuthal velocity
`vθ = ħC/(m r)`, the velocity scale `cs = √(ħ g n/m)` (µm/ps, polariton interaction only), and the phase `S = arg ψ₀`.
"""
function radial_profiles(rs::RadialSetup, ψ::AbstractVector)
    g = rs.grid; N = g.N; D = _radD(rs.pol)
    dψ = similar(ψ)
    for j in 1:N
        jp, jm = min(j + 1, N), max(j - 1, 1)
        dψ[j] = (ψ[jp] - ψ[jm]) / (g.r[jp] - g.r[jm])
    end
    n = abs2.(ψ)
    vr = [n[j] > 0 ? 2D * imag(conj(ψ[j]) * dψ[j]) / n[j] : zero(n[j]) for j in 1:N]
    (; r=copy(g.r), n, vr, vθ=2D * rs.C ./ g.r, cs=sqrt.(2D * rs.pol.g .* n), S=angle.(ψ))
end

"""
    radial_local_dispersion(rs, prof, j, p, m; branch=+1)

Local (WKB) Bogoliubov frequency Re ω_B^±(p) at r_j (ps⁻¹, uniform −iγ/2 dropped) for
radial wavevector `p` relative to the flow (µm⁻¹) and azimuthal number `m`:

    ω_B^± = 2DmC/r² + v_r p ± √([D(p² + m²/r²) − δ(v) + (2+β)gn]² − (gn)²),
    δ(v) = δ0 − V − v²/(4D),  v² = v_r² + v_θ².
"""
function radial_local_dispersion(rs::RadialSetup, prof, j::Integer, p, m; branch::Integer=+1)
    D = _radD(rs.pol); r = prof.r[j]; gn = rs.pol.g * prof.n[j]
    δv = rs.δ0 - rs.V[j] - (prof.vr[j]^2 + prof.vθ[j]^2) / (4D)
    a = D * (p^2 + m^2 / r^2) - δv + (2 + rs.β) * gn
    2D * m * rs.C / r^2 + prof.vr[j] * p + branch * real(sqrt(complex(a^2 - gn^2)))
end

"""
    ergoradius(rs, ψ0; ms=-40:40, pmax=4, np=2001, rmax=rs.grid.R)

Ergosurface radius r_e (µm): the outermost r ≤ `rmax` at which
min_{m∈ms} min_{|p|≤pmax} ħ Re ω_B^+(p, r; m) changes sign (negative inside), with ω_B^+ from
[`radial_local_dispersion`](@ref). The minimum over p
is a scan of `np` points refined by a parabola; r_e is linearly interpolated between grid
points. Returns `(; re, m, Vmin)` with the minimising m at r_e and the profile
Vmin(r) = min_{m,p} Re ω_B^+ (ps⁻¹). `rmax` excludes the outer low-density region.
"""
function ergoradius(rs::RadialSetup, ψ::AbstractVector; ms=-40:40, pmax::Real=4.0, np::Integer=2001, rmax::Real=rs.grid.R)
    prof = radial_profiles(rs, ψ)
    ps = range(-pmax, pmax; length=np); dp = step(ps)
    J = findall(<=(rmax), prof.r)
    Vmin = fill(Inf, length(J)); marg = zeros(Int, length(J))
    for (i, j) in enumerate(J), m in ms
        f = [radial_local_dispersion(rs, prof, j, p, m) for p in ps]
        k = argmin(f)
        v = f[k]
        if 1 < k < np                                   # parabolic refinement
            c = f[k-1] - 2f[k] + f[k+1]
            c > 0 && (v = f[k] - (f[k+1] - f[k-1])^2 / (8c))
        end
        v < Vmin[i] && (Vmin[i] = v; marg[i] = m)
    end
    r = prof.r[J]
    k = findlast(i -> Vmin[i] < 0 && Vmin[i+1] >= 0, 1:length(J)-1)
    k === nothing && return (; re=NaN, m=0, Vmin, r)
    re = r[k] - Vmin[k] * (r[k+1] - r[k]) / (Vmin[k+1] - Vmin[k])
    (; re, m=marg[k], Vmin, r)
end

# ---------------------------------------------------------------------------------------
# Bogoliubov operator, modes, driven response

"""
    RadialBogoliubov(rs, ψ0, m)
    radial_bogoliubov(rs, ψ0, m)

Sparse 2N × 2N Bogoliubov operator of azimuthal channel `m` around ψ₀(r) e^{iCθ}, acting on
(u, v) with u ∝ e^{i(C+m)θ} and v* ∝ e^{i(C−m)θ} (lab frame):

    M = [A_{C+m}  gψ₀²; −gψ₀*²  −A*_{C−m}],  A_ℓ = −DΔ_ℓ − δ0 + V + (2+β)g|ψ₀|² − iκ   (ps⁻¹).

Eigenvalues include the loss shift −iγ/2 (and the absorber). Particle–hole symmetry maps
(m, ω, u, v) to (−m, −ω*, v*, u*).
"""
struct RadialBogoliubov{T}
    rs::RadialSetup{T}
    ψ0::Vector{Complex{T}}
    m::Int
    M::SparseMatrixCSC{Complex{T},Int}
end
function radial_bogoliubov(rs::RadialSetup{T}, ψ0::AbstractVector, m::Integer) where {T}
    g = rs.pol.g; n = abs2.(ψ0); ψ0 = Vector{Complex{T}}(ψ0)
    extra = (2 + rs.β) * g .* n
    Au = _radH(rs, rs.C + m, extra) - im * spdiagm(0 => complex.(rs.κ))
    Av = _radH(rs, rs.C - m, extra) - im * spdiagm(0 => complex.(rs.κ))
    B = spdiagm(0 => g .* ψ0 .^ 2)
    M = [Au B; -conj.(B) -conj.(Av)]
    RadialBogoliubov{T}(rs, ψ0, Int(m), M)
end
RadialBogoliubov(rs::RadialSetup, ψ0::AbstractVector, m::Integer) = radial_bogoliubov(rs, ψ0, m)

"""
    RadialModes

Eigenpairs of a [`RadialBogoliubov`](@ref) operator: complex frequencies `ω` (ps⁻¹, −iγ/2
included), mode functions `u`, `v` as columns, normalised to Σ 2π r δr (|u|² + |v|²) = 1,
the symplectic norm `norm` = Σ 2π r δr (|u|² − |v|²) ∈ [−1, 1], the residuals
‖Mx − ωx‖/‖x‖, the grid radii `r` and the channel `m`.
"""
struct RadialModes{T}
    ω::Vector{Complex{T}}
    u::Matrix{Complex{T}}
    v::Matrix{Complex{T}}
    norm::Vector{T}
    residual::Vector{T}
    r::Vector{T}
    m::Int
end

function _radmodes(b::RadialBogoliubov{T}, ω, X) where {T}
    N = b.rs.grid.N; w = radial_weights(b.rs.grid)
    u = X[1:N, :]; v = X[N+1:2N, :]
    res = [norm(b.M * X[:, j] .- ω[j] .* X[:, j]) / norm(X[:, j]) for j in axes(X, 2)]
    nu = vec(sum(w .* abs2.(u); dims=1)); nv = vec(sum(w .* abs2.(v); dims=1)); tot = nu .+ nv
    u ./= sqrt.(tot'); v ./= sqrt.(tot')
    RadialModes{T}(Vector{Complex{T}}(ω), u, v, (nu .- nv) ./ tot, res, copy(b.rs.grid.r), b.m)
end

"""
    radial_eigen(b)

All 2N eigenpairs by dense diagonalisation (small N only, e.g. N ≲ 2000). Returns
[`RadialModes`](@ref) sorted by Re ω.
"""
function radial_eigen(b::RadialBogoliubov)
    F = eigen(Matrix(b.M))
    p = sortperm(F.values; by=real)
    _radmodes(b, F.values[p], F.vectors[:, p])
end

"""
    radial_eigs(b, σ; howmany=6, krylovdim=max(40, 3howmany), tol=1e-12, x0=nothing)

The `howmany` eigenpairs closest to the complex target `σ` (ps⁻¹; include −iγ/2), by
shift-invert Arnoldi (KrylovKit) on (M − σ)⁻¹ with a sparse LU factorisation. Returns
[`RadialModes`](@ref) sorted by |ω − σ|.
"""
function radial_eigs(b::RadialBogoliubov{T}, σ::Number; howmany::Integer=6, krylovdim::Integer=max(40, 3howmany),
    tol::Real=1e-12, x0=nothing, maxiter::Integer=300) where {T}
    n = size(b.M, 1)
    Flu = lu(b.M - Complex{T}(σ) * I)
    x0 = x0 === nothing ? randn(Random.Xoshiro(1), Complex{T}, n) : Vector{Complex{T}}(x0)
    λ, V, info = KrylovKit.eigsolve(x -> Flu \ x, x0, howmany, :LM;
        krylovdim, tol, maxiter, ishermitian=false)
    info.converged < howmany && @warn "radial_eigs: $(info.converged)/$howmany eigenpairs converged"
    k = min(howmany, length(λ))
    ω = σ .+ 1 ./ λ[1:k]
    X = reduce(hcat, V[1:k])
    p = sortperm(ω; by=z -> abs(z - σ))
    _radmodes(b, ω[p], X[:, p])
end

"""
    radial_weight(modes, j, r1, r2)

Fraction of the weight Σ 2π r δr (|u|² + |v|²) of mode `j` in r1 ≤ r ≤ r2.
"""
function radial_weight(md::RadialModes, j::Integer, r1, r2)
    w = md.r .* (abs2.(md.u[:, j]) .+ abs2.(md.v[:, j]))
    sum(w[(md.r .>= r1) .& (md.r .<= r2)]) / sum(w)
end

"""
    classify_modes(modes; zero_norm=0.1)

`:positive`, `:negative` or `:zero` for each mode, from its symplectic norm η
(|η| < `zero_norm` is zero norm: complex-frequency pairs, quasinormal modes).
"""
classify_modes(md::RadialModes; zero_norm::Real=0.1) =
    [abs(η) < zero_norm ? :zero : η > 0 ? :positive : :negative for η in md.norm]

"""
    radial_response(b, f, ω)

Stationary response (u, v) to a probe f(r) e^{i(C+m)θ} e^{−iωt} acting on the u component only
(package convention i∂ₜψ = … + F): solves (ω − M)(u, v) = (f, 0) by sparse LU. `f` in
ps⁻¹ µm⁻¹, ω real (ps⁻¹, pump frame), u and v in µm⁻¹. Returns `(; u, v, residual)` with
the relative residual of the solve.
"""
function radial_response(b::RadialBogoliubov{T}, f::AbstractVector, ω::Real) where {T}
    N = b.rs.grid.N
    A = Complex{T}(ω) * I - b.M
    rhs = vcat(Vector{Complex{T}}(f), zeros(Complex{T}, N))
    x = lu(A) \ rhs
    (; u=x[1:N], v=x[N+1:2N], residual=norm(A * x - rhs) / norm(rhs))
end

"""
    radial_box_probe(grid; A, r_pr, d_pr, k=0)

Box probe f(r) = A Π(r) e^{ikr} of width `d_pr` centred at `r_pr` (µm), amplitude `A`
(ps⁻¹ µm⁻¹) and radial wavevector `k` (µm⁻¹).
"""
radial_box_probe(g::RadialGrid; A, r_pr, d_pr, k=0.0) =
    [abs(r - r_pr) <= d_pr / 2 ? A * cis(k * r) : zero(complex(float(A))) for r in g.r]
