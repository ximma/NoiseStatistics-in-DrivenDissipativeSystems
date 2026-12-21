# Exciton–photon (two-component) model and the dynamic exciton reservoir.
#
# In the frame rotating at the pump frequency ω_p, with every coefficient an angular frequency
# (ps⁻¹), the fields ψ_X (exciton) and ψ_C (photon) and the reservoir density n_r obey
#
#   i∂t ψ_X = [ω_X − ω_p + V_X(r) + g0(|ψ_X|² + n_r) − iγ_X'/2] ψ_X + Ω ψ_C
#   i∂t ψ_C = [ω_C(−i∇) − ω_p + U_C(r) − i(γ_C' + v_γ(r))/2] ψ_C + Ω ψ_X + F(r, t)
#   ∂t n_r  = γ_in(|ψ_X|² + |ψ_C|²) − γ_r n_r                      (dynamic reservoir only)
#
# This is the model of the ddGPE code (github.com/Quantum-Optics-LKB/ddGPE), reimplemented here. The photon dispersion is
# ω_C(k) = ω_C0 √(1 + k²/k_z²) (ddGPE's) or the parabola ω_C0 + ħk²/2m_C; the exciton is flat.
# γ_X' = γ_X + γ_in and γ_C' = γ_C + γ_in when the reservoir is fed by both components (ddGPE).
# V_X is a static exciton potential, e.g. a frozen reservoir g0 n_r(r). Units: µm, ps; in D
# dimensions ψ is in µm^{-D/2}, g0 in µm^D ps⁻¹, n_r in µm^{-D}, F in ps⁻¹ µm^{-D/2}.
#
# Time stepping: GGP's Strang splitting with the 2×2 linear matrix H(k) in the dispersion
# (exponentiated exactly in k by GGP), the potentials and losses V_X, U_C − iv_γ/2 in the
# potential, g0|ψ_X|² in the nonlinearity and the drive on the photon. `propagator=:ddgpe`
# replaces H by ddGPE's H' = U diag(λ₋, λ₊) U, with U the lossless Hopfield vectors and λ∓ the
# complex eigenvalues of H: same eigenvalues, different eigenvectors.
#
# The dynamic reservoir is a symmetric half-step R(dt/2) G(dt) R(dt/2) around each GGP step G.
# During R the densities |ψ_X|², |ψ_C|² are constant (R only rotates the phase of the target
# field), so R is integrated exactly: n_r relaxes exponentially to γ_in S/γ_r and the target
# field turns by g_r ∫ n_r dt. The scheme stays second order. The same reservoir can drive the
# single-component lower-polariton model (∂t n_r = γ_in|ψ|² − γ_r n_r, shift g_r n_r on ψ), see
# `reservoir_stepper`. The frozen reservoir (`Setup.Vres`, or `V_X` here) stays the default.

using StaticArrays: SVector, SMatrix

# ---------------------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------------------

"""
    ExcitonPhoton(; ħ, ωX, ωC0, Ω, g0, γX, γC, kz=Inf, mC=nothing, γin=0, γr=γX)

Exciton–photon parameters (all rates are angular frequencies, ps⁻¹):

| field | meaning | unit |
|-------|---------|------|
| `ħ`   | reduced Planck constant, used only to convert to meV and for masses | meV ps |
| `ωX`  | exciton frequency (flat dispersion) | ps⁻¹ |
| `ωC0` | photon frequency at k = 0 | ps⁻¹ |
| `Ω`   | exciton–photon coupling; the Rabi splitting is 2ħΩ | ps⁻¹ |
| `kz`  | photon dispersion ω_C0 √(1 + k²/k_z²); `Inf` selects the parabola | µm⁻¹ |
| `mC`  | photon mass of the parabola ω_C0 + ħk²/2m_C; default ħk_z²/ω_C0 (same curvature) | meV ps² µm⁻² |
| `g0`  | exciton–exciton interaction (energy ħ g0 n_X) | µm^D ps⁻¹ |
| `γX`, `γC` | intensity loss rates of exciton and photon (amplitudes decay at γ/2) | ps⁻¹ |
| `γin` | reservoir conversion rate (ddGPE's `gamma_res`) | ps⁻¹ |
| `γr`  | reservoir decay rate (ddGPE: the input γ_X) | ps⁻¹ |

`photon` is `:sqrt` (ddGPE's ω_C0√(1 + k²/k_z²)) or `:parabolic`. With `kz` finite and
`photon=:parabolic`, m_C defaults to ħk_z²/ω_C0. See [`ddgpe_sample`](@ref) for the sample of
ddGPE's `examples/physical_constants.py` and [`lp_reduction`](@ref) for the lower polariton.
"""
struct ExcitonPhoton{T<:AbstractFloat}
    ħ::T
    ωX::T
    ωC0::T
    Ω::T
    kz::T
    mC::T
    photon::Symbol
    g0::T
    γX::T
    γC::T
    γin::T
    γr::T
end
function ExcitonPhoton(; ħ=0.654, ωX, ωC0, Ω, g0, γX, γC, kz=Inf, mC=nothing, photon=nothing, γin=0.0, γr=γX)
    photon = photon === nothing ? (isinf(kz) ? :parabolic : :sqrt) : photon
    photon in (:sqrt, :parabolic) || throw(ArgumentError("photon must be :sqrt or :parabolic"))
    photon === :sqrt && isinf(kz) && throw(ArgumentError("photon = :sqrt needs a finite kz"))
    mC = mC === nothing ? (isinf(kz) ? throw(ArgumentError("give mC or kz")) : ħ * kz^2 / ωC0) : mC
    T = float(promote_type(typeof.((ħ, ωX, ωC0, Ω, g0, γX, γC, kz, mC, γin, γr))...))
    ExcitonPhoton{T}(T(ħ), T(ωX), T(ωC0), T(Ω), T(kz), T(mC), photon, T(g0), T(γX), T(γC), T(γin), T(γr))
end

"""
    ddgpe_sample(; ħ=0.654, keep_rates=false, E_X=1484.44, E_C=1482.76, rabi_splitting=5.07, g0=0.01,
                 hγX=0.0015, hγC=0.07/0.6571, kz=27, β=0.49, hγ_in=nothing, photon=:sqrt)

The sample of ddGPE's `examples/physical_constants.py` (commit 1b880df) as an
[`ExcitonPhoton`](@ref). Inputs in meV (`g0` in meV µm²); the rates are computed in the order of
that file (`rabi = 5.07/2/ħ`, `g0 = 0.01/ħ`, …), so that with ħ = 0.654 they are identical to
ddGPE's, bit for bit. The reservoir rate is `γ_in = β X₀² γ_X` (ddGPE, β = 0.49), or
`hγ_in/ħ` if given; its decay rate `γ_r` is γ_X.

`keep_rates=true` keeps ddGPE's rates (computed with ħ = 0.654) whatever `ħ`: `ħ` then only sets
the masses and meV conversions (m = ħ·(m/ħ), m/ħ being the invariant).
"""
function ddgpe_sample(; ħ=0.654, keep_rates::Bool=false, E_X=1484.44, E_C=1482.76, rabi_splitting=5.07, g0=0.01,
    hγX=0.0015, hγC=0.07 / 0.6571, kz=27.0, β=0.49, hγ_in=nothing, photon::Symbol=:sqrt)
    hb = keep_rates ? 0.654 : float(ħ)
    rabi = rabi_splitting / 2 / hb
    g = g0 / hb
    γX, γC = hγX / hb, hγC / hb
    ωX, ωC = E_X / hb, E_C / hb
    δcx = ωC - ωX
    X02 = 0.5 * (1 + δcx / (δcx^2 + 4 * rabi^2)^0.5)
    γin = hγ_in === nothing ? β * X02 * γX : hγ_in / hb
    ExcitonPhoton(; ħ=float(ħ), ωX, ωC0=ωC, Ω=rabi, g0=g, γX, γC, kz=float(kz), photon, γin, γr=γX)
end

Base.show(io::IO, ep::ExcitonPhoton) = print(io, "ExcitonPhoton(ħωX=$(ep.ħ*ep.ωX) meV, ħωC0=$(ep.ħ*ep.ωC0) meV, ",
    "2ħΩ=$(2ep.ħ*ep.Ω) meV, kz=$(ep.kz) µm⁻¹ ($(ep.photon)), ħg0=$(ep.ħ*ep.g0), ħγX=$(ep.ħ*ep.γX) meV, ħγC=$(ep.ħ*ep.γC) meV)")

"""Photon frequency ω_C(k) (ps⁻¹) at |k|² = `k2` (µm⁻²)."""
photon_frequency(ep::ExcitonPhoton, k2) = ep.ωC0 + _photon_kinetic(ep, k2)
# ω_C(k) − ω_C0, without cancellation (√(1 + x) − 1 = x/(√(1 + x) + 1))
_photon_kinetic(ep::ExcitonPhoton, k2) = ep.photon === :sqrt ?
    ep.ωC0 * (k2 / ep.kz^2) / (sqrt(1 + k2 / ep.kz^2) + 1) : ep.ħ * k2 / (2ep.mC)

"""
    hopfield(ep, k2)

Lossless Hopfield coefficients `(X, C)` at |k|² = `k2` (µm⁻²), as ddGPE computes them:
C² = (√(d² + 4Ω²) − d)/(2√(d² + 4Ω²)), d = ω_C(k) − ω_X, X = √(1 − C²). The lower polariton is
ψ_LP = −X ψ_X + C ψ_C and the upper ψ_UP = C ψ_X + X ψ_C (in k space).
"""
function hopfield(ep::ExcitonPhoton, k2)
    d = (ep.ωC0 - ep.ωX) + _photon_kinetic(ep, k2)
    C2 = _hopC2(d, ep.Ω)
    sqrt(1 - C2), sqrt(C2)
end
_hopC2(d, Ω) = (s = sqrt(d^2 + 4Ω^2); (s - d) / (2s))

# propagated loss rates: γ_in is added to the components that feed the reservoir
_lossrates(ep::ExcitonPhoton, ::Nothing) = (ep.γX, ep.γC)
_lossrates(ep::ExcitonPhoton, r) = (ep.γX + (r.loss ? r.γin : zero(r.γin)),
    ep.γC + (r.loss && r.feed === :both ? r.γin : zero(r.γin)))
_lossrates(ep::ExcitonPhoton, b::Bool) = b ? _lossrates(ep, ddgpe_reservoir(ep)) : _lossrates(ep, nothing)
_lossrates(ep::ExcitonPhoton, s::Symbol) = s === :ddgpe ? _lossrates(ep, true) : throw(ArgumentError("reservoir must be nothing, true, :ddgpe or a DynamicReservoir"))

# linear 2×2 matrix (H11, H21, H12, H22) from the detunings εX = ωX − ωp, εC = ωC(k) − ωp
@inline function _ep_matrix(εX, εC, γX, γC, Ω, ddgpe::Bool)
    a = complex(εX, -γX / 2)
    b = complex(εC, -γC / 2)
    ddgpe || return (a, complex(Ω), complex(Ω), b)
    d = εC - εX                                   # lossless Hopfield vectors (ddGPE)
    C2 = _hopC2(d, Ω)
    X2 = 1 - C2
    XC = sqrt(X2) * sqrt(C2)
    root = sqrt((b - a)^2 + 4Ω^2)                 # λ∓ = (a + b ∓ root)/2
    λm, λp = (a + b - root) / 2, (a + b + root) / 2
    (X2 * λm + C2 * λp, XC * root, XC * root, C2 * λm + X2 * λp)
end

"""
    ep_linear_matrix(ep, ωp, k2; propagator=:exact, reservoir=nothing)

The 2×2 linear matrix (ps⁻¹, an `SMatrix`, basis (ψ_X, ψ_C)) at |k|² = `k2` in the frame rotating
at `ωp`: H = [[ω_X − ω_p − iγ_X'/2, Ω], [Ω, ω_C(k) − ω_p − iγ_C'/2]], or ddGPE's
H' = U diag(λ₋, λ₊) U for `propagator=:ddgpe`. `reservoir` (`nothing`; `true` or `:ddgpe` for ddGPE's;
or a [`DynamicReservoir`](@ref)) adds γ_in to the losses.
"""
function ep_linear_matrix(ep::ExcitonPhoton, ωp, k2; propagator::Symbol=:exact, reservoir=nothing)
    γX, γC = _lossrates(ep, reservoir)
    h = _ep_matrix(ep.ωX - ωp, (ep.ωC0 - ωp) + _photon_kinetic(ep, k2), γX, γC, ep.Ω, _isddgpe(propagator))
    SMatrix{2,2}(h...)
end
_isddgpe(p::Symbol) = p === :ddgpe ? true : p === :exact ? false : throw(ArgumentError("propagator must be :exact or :ddgpe"))

"""
    ep_eigenvalues(ep, k2; reservoir=nothing)

Complex eigenfrequencies `(λ₋, λ₊)` (ps⁻¹, lab frame) of the linear exciton–photon problem at
|k|² = `k2`: lower and upper polariton, Im λ = −γ/2. They are the same for H and ddGPE's H'.
"""
function ep_eigenvalues(ep::ExcitonPhoton, k2; reservoir=nothing)
    γX, γC = _lossrates(ep, reservoir)
    a = complex(ep.ωX, -γX / 2)
    b = complex(photon_frequency(ep, k2), -γC / 2)
    root = sqrt((b - a)^2 + 4ep.Ω^2)
    (a + b - root) / 2, (a + b + root) / 2
end

"""Lower-polariton intensity loss rate γ_LP(k) = −2 Im λ₋(k) (ps⁻¹)."""
lp_loss(ep::ExcitonPhoton, k; reservoir=nothing) = -2imag(ep_eigenvalues(ep, k^2; reservoir)[1])

"""Lossless lower-polariton kinetic frequency ε_LP(k) − ε_LP(0) (ps⁻¹)."""
function lp_kinetic(ep::ExcitonPhoton, k)
    ε(k2) = (ep.ωX + photon_frequency(ep, k2)) / 2 - sqrt((photon_frequency(ep, k2) - ep.ωX)^2 + 4ep.Ω^2) / 2
    ε(k^2) - ε(zero(k))
end

"""
    lp_reduction(ep; reservoir=false)

Lower-polariton reduction of the exciton–photon model at k = 0.
Returns a NamedTuple:

- `X02`, `C02`, `X0`, `C0`: lossless Hopfield fractions and amplitudes at k = 0;
- `ω_LP0` (ps⁻¹): lossless LP frequency at k = 0, the reference of ddGPE's detuning;
- `ω_LP` (ps⁻¹): the lossy LP resonance Re λ₋(0). The unequal losses push it above ω_LP0
  (by 1.78e-4 ps⁻¹, 0.12 µeV, for the ddGPE sample), so the LP detuning is δ = ω_p − ω_LP, not Δ;
- `γ_LP` (ps⁻¹): −2 Im λ₋(0), with γ_in added if `reservoir`;
- `g_LP = g0 X₀⁴` and `g_r = g0 X₀²` (µm^D ps⁻¹);
- `m_over_ħ = k_z²/(C₀² ω_C0)` (ps µm⁻², exact LP curvature at k = 0) and `m_LP = ħ·m_over_ħ`
  (meV ps² µm⁻²); `mC_over_ħ` the photon's;
- `F_LP_over_F = C₀`: the LP pump is C_k F̃(k);
- `C_eff` (complex): the drive coupling of the lossy model as seen in the lossless projection
  ψ_LP = −X₀ψ_X + C₀ψ_C, C_eff = [(−X₀, C₀)·v] v_C, with v the LP eigenvector of the lossy H
  (vᵀv = 1). For the ddGPE sample C_eff/C₀ = 1 + 3.2e-5 + 3.37e-3i: the LP model pumped with
  C_eff F reproduces the linear response exactly at k = 0;
- `nr_over_n = γ_in/γ_r` and `β = γ_in/(γ_r X₀²)`, the reservoir/coherent blueshift ratio;
- `pol`: the [`Polariton`](@ref) with ω0 = ω_LP, γ = γ_LP, g = g_LP, m = m_LP (non-parabolic LP
  with ΩR = 2Ω, Δxc = ω_C0 − ω_X). It is the k → 0, n → 0 limit of the exciton–photon model.
"""
function lp_reduction(ep::ExcitonPhoton; reservoir::Bool=false)
    d = ep.ωC0 - ep.ωX
    C02 = _hopC2(d, ep.Ω)
    X02 = 1 - C02
    ω_LP0 = (ep.ωX + ep.ωC0) / 2 - 0.5 * sqrt((ep.ωX - ep.ωC0)^2 + 4ep.Ω^2)
    λ = ep_eigenvalues(ep, zero(ep.ωX); reservoir)[1]
    ω_LP, γ_LP = real(λ), -2imag(λ)
    γXp, _ = _lossrates(ep, reservoir)
    v = (complex(ep.Ω), λ - complex(ep.ωX, -γXp / 2))           # right = left eigenvector (H complex symmetric)
    v = v ./ sqrt(v[1]^2 + v[2]^2)
    v = real(v[2]) < 0 ? .-v : v
    C_eff = (-sqrt(1 - C02) * v[1] + sqrt(C02) * v[2]) * v[2]
    mC_over_ħ = ep.photon === :sqrt ? ep.kz^2 / ep.ωC0 : ep.mC / ep.ħ
    m_over_ħ = mC_over_ħ / C02
    g_LP = ep.g0 * X02^2
    pol = Polariton(; ħ=ep.ħ, m=ep.ħ * m_over_ħ, γ=γ_LP, g=g_LP, ω0=ω_LP, ΩR=2ep.Ω, Δxc=d)
    (; X02, C02, X0=sqrt(X02), C0=sqrt(C02), ω_LP0, ω_LP, γ_LP, g_LP, g_r=ep.g0 * X02, m_over_ħ, m_LP=ep.ħ * m_over_ħ,
        mC_over_ħ, F_LP_over_F=sqrt(C02), C_eff, nr_over_n=ep.γin / ep.γr, β=ep.γin / (ep.γr * X02), pol)
end

# ---------------------------------------------------------------------------------------
# homogeneous steady states, bistability and Bogoliubov spectrum
# ---------------------------------------------------------------------------------------

# reduced coefficients of a homogeneous state at wavevector kp: (c + g0 n_X) ψ_X = H12 F/H22,
# ψ_C = −(H21 ψ_X + F)/H22, with c = H11 + V_X − H12 H21/H22
function _homog_coeffs(ep, ωp, kp, propagator, reservoir, VX)
    H = ep_linear_matrix(ep, ωp, kp^2; propagator, reservoir)
    c = H[1, 1] + VX - H[1, 2] * H[2, 1] / H[2, 2]
    H, c
end

"""
    ep_pump_intensity(ep, ωp, nX; kp=0, propagator=:exact, reservoir=nothing, VX=0)

Pump intensity |F|² (ps⁻² µm^{-D}) of the homogeneous steady state with exciton density `nX`
and wavevector `kp` (µm⁻¹): |F|² = n_X |c + g0 n_X|² |H22/H12|², with c = H11 + V_X − H12H21/H22.
For H this is |F|² = n_X |ab/Ω − Ω|², a = ω_X − ω_p − iγ_X/2 + g0 n_X, b = ω_C(k_p) − ω_p − iγ_C/2.
`VX` is a static exciton shift (ps⁻¹), e.g. a frozen reservoir g0 n_r.
"""
function ep_pump_intensity(ep::ExcitonPhoton, ωp, nX; kp=0.0, propagator::Symbol=:exact, reservoir=nothing, VX=0.0)
    H, c = _homog_coeffs(ep, ωp, kp, propagator, reservoir, VX)
    nX * abs2(c + ep.g0 * nX) * abs2(H[2, 2] / H[1, 2])
end

"""
    ep_homogeneous_states(ep, ωp, F; kp=0, propagator=:exact, reservoir=nothing, VX=0)

All homogeneous steady states `(X=ψ_X, C=ψ_C)` (amplitudes of e^{i kp x}) for the pump
F e^{i kp x} on the photon, ordered by increasing exciton density (one or three states). The
reservoir, if any, only adds its loss here; a frozen shift goes in `VX` (ps⁻¹).
"""
function ep_homogeneous_states(ep::ExcitonPhoton, ωp, F; kp=0.0, propagator::Symbol=:exact, reservoir=nothing, VX=0.0)
    H, c = _homog_coeffs(ep, ωp, kp, propagator, reservoir, VX)
    g, K = ep.g0, abs2(H[1, 2] * F / H[2, 2])
    # g² n³ + 2 g c_r n² + |c|² n − K = 0
    rts = eigvals([-(2g * real(c)) / g^2 -(abs2(c)) / g^2 K / g^2; 1 0 0; 0 1 0])
    ns = sort([real(r) for r in rts if abs(imag(r)) < 1e-8 * max(abs(r), 1) && real(r) > 0])
    out = NamedTuple{(:X, :C),Tuple{ComplexF64,ComplexF64}}[]
    for n in ns
        for _ in 1:3                              # Newton polish
            f = n * abs2(c + g * n) - K
            df = abs2(c + g * n) + 2g * n * real(c + g * n)
            n -= f / df
        end
        ψX = H[1, 2] * F / H[2, 2] / (c + g * n)
        push!(out, (X=ψX, C=-(H[2, 1] * ψX + F) / H[2, 2]))
    end
    out
end

"""
    ep_turning_points(ep, ωp; kp=0, propagator=:exact, reservoir=nothing, VX=0)

Turning points of the homogeneous bistability loop: `(nX=(n₁, n₂), F=(F_up, F_down))`, with
n₁ < n₂ the exciton densities where d|F|²/dn_X = 0, n = (−2c_r ∓ √(c_r² − 3c_i²))/(3g0). F_up is
the end of the lower branch (jump up), F_down the end of the upper branch. `nothing` if there
is no loop.
"""
function ep_turning_points(ep::ExcitonPhoton, ωp; kp=0.0, propagator::Symbol=:exact, reservoir=nothing, VX=0.0)
    H, c = _homog_coeffs(ep, ωp, kp, propagator, reservoir, VX)
    disc = real(c)^2 - 3imag(c)^2
    (disc < 0 || real(c) > 0) && return nothing
    n1, n2 = (-2real(c) - sqrt(disc)) / (3ep.g0), (-2real(c) + sqrt(disc)) / (3ep.g0)
    Fn(n) = sqrt(ep_pump_intensity(ep, ωp, n; kp, propagator, reservoir, VX))
    (; nX=(n1, n2), F=(Fn(n1), Fn(n2)))
end

"""
    ep_bogoliubov(ep, ωp, ψX, ψC, q; kp=0, propagator=:exact, reservoir=nothing, VX=0)

The four Bogoliubov frequencies (ps⁻¹, frame of the pump, sorted by real part) of a homogeneous
state ψ e^{i kp x} for fluctuations u e^{i(kp+q)x − iωt} + v* e^{i(kp−q)x + iω*t} along x: the
eigenvalues of [[H(kp+q) + D, B], [−B*, −(H(kp−q) + D)*]], D = diag(V_X + 2g0|ψ_X|², 0),
B = diag(g0 ψ_X², 0). They contain the LP and UP branches and their negative-frequency partners.
"""
function ep_bogoliubov(ep::ExcitonPhoton, ωp, ψX, ψC, q; kp=0.0, propagator::Symbol=:exact, reservoir=nothing, VX=0.0)
    Hp = Matrix(ep_linear_matrix(ep, ωp, (kp + q)^2; propagator, reservoir))
    Hm = Matrix(ep_linear_matrix(ep, ωp, (kp - q)^2; propagator, reservoir))
    D = [VX+2ep.g0*abs2(ψX) 0; 0 0]
    B = [ep.g0*ψX^2 0; 0 0]
    L = [Hp+D B; -conj(B) -conj(Hm + D)]
    sort(eigvals(L); by=real)
end

# ---------------------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------------------

"""
    PhotonDrive(F, f=nothing)

One term F(r) f(t) of the photon drive (ps⁻¹ µm^{-D/2}): a static profile `F` (complex array of
the grid's shape) times a time dependence `f(t)` (complex, t in ps, frame of the pump); `nothing`
is f = 1. A monochromatic probe at ω (ps⁻¹, above the pump for ω > 0) is
`PhotonDrive(Fp, t -> cis(-ω * t))`.
"""
struct PhotonDrive{A<:AbstractArray,F}
    F::A
    f::F
end
PhotonDrive(F) = PhotonDrive(F, nothing)
_drive_value(::Nothing, t) = one(ComplexF64)
_drive_value(f, t) = ComplexF64(f(t))

"""
    DynamicReservoir(; γin, γr, gr, feed=:both, loss=true)

Parameters of a dynamic reservoir, ∂t n_r = γ_in S − γ_r n_r with shift g_r n_r on the exciton
(exciton–photon model) or on ψ (LP model):

- `γin` (ps⁻¹): conversion rate; `γr` (ps⁻¹): decay rate; `gr` (µm^D ps⁻¹): coupling;
- `feed`: the source S. `:both` is ddGPE's |ψ_X|² + |ψ_C|²; `:exciton` is |ψ_X|². In the LP model
  S = |ψ|² (use `:both`, the default);
- `loss=true`: the feeding components lose γ_in (intensity rate), as in ddGPE.

[`ddgpe_reservoir`](@ref) gives ddGPE's. The homogeneous stationary density is
n_r = γ_in S/γ_r; in the LP model the blueshift ratio is β = g_r γ_in/(g γ_r).
"""
struct DynamicReservoir{T}
    γin::T
    γr::T
    gr::T
    feed::Symbol
    loss::Bool
end
function DynamicReservoir(; γin, γr, gr, feed::Symbol=:both, loss::Bool=true)
    feed in (:both, :exciton) || throw(ArgumentError("feed must be :both or :exciton"))
    γr > 0 || throw(ArgumentError("γr must be positive"))
    T = float(promote_type(typeof(γin), typeof(γr), typeof(gr)))
    DynamicReservoir{T}(T(γin), T(γr), T(gr), feed, loss)
end

"""ddGPE's reservoir for the sample `ep`: γ_in = `ep.γin`, γ_r = `ep.γr`, g_r = g0, fed by both components."""
ddgpe_reservoir(ep::ExcitonPhoton) = DynamicReservoir(; γin=ep.γin, γr=ep.γr, gr=ep.g0, feed=:both, loss=true)

"""
    ExcitonPhotonSetup

A complete exciton–photon geometry: parameters `ep`, grid, pump frequency `ωp` (ps⁻¹), exciton
potential `VX`, photon potential `UC`, photon absorber `vγ` (intensity rate, applied as
−i v_γ/2), all real arrays of the grid's shape (ps⁻¹), the photon drive terms (a tuple of
[`PhotonDrive`](@ref)), the linear `propagator` (`:exact` or `:ddgpe`) and the `reservoir`
(`nothing`, i.e. frozen in `VX`, or a [`DynamicReservoir`](@ref)). Build it with [`ep_setup`](@ref).
"""
struct ExcitonPhotonSetup{T,G<:AbstractGrid{T},A<:AbstractArray{T},D<:Tuple,R}
    ep::ExcitonPhoton{T}
    grid::G
    ωp::T
    VX::A
    UC::A
    vγ::A
    drives::D
    propagator::Symbol
    reservoir::R
end

"""
    ep_setup(ep, grid; ωp=nothing, Δ=nothing, drives=(), F=nothing, VX=0, UC=0, vγ=0,
             propagator=:exact, reservoir=nothing)

Assemble an [`ExcitonPhotonSetup`](@ref) on a 1D [`Grid`](@ref) or a [`Grid2D`](@ref).

- `ωp` (ps⁻¹), or `Δ` (ps⁻¹): the pump detuning from the lossless LP bottom, ω_p = ω_LP(0) + Δ
  (ddGPE's `detuning`);
- `drives`: [`PhotonDrive`](@ref)s; `F` is a shortcut for a static drive (a number for a
  homogeneous pump, an array, or a [`VortexPump`](@ref) on a 2D grid);
- `VX`, `UC`, `vγ`: numbers or arrays (ps⁻¹), see [`ExcitonPhotonSetup`](@ref);
- `propagator=:ddgpe`: ddGPE's linear step H' (lossless Hopfield vectors, complex eigenvalues);
- `reservoir`: `nothing` (default), `:ddgpe` ([`ddgpe_reservoir`](@ref)) or a
  [`DynamicReservoir`](@ref).
"""
function ep_setup(ep::ExcitonPhoton{T}, grid::AbstractGrid{T}; ωp=nothing, Δ=nothing, drives=(), F=nothing,
    VX=0.0, UC=0.0, vγ=0.0, propagator::Symbol=:exact, reservoir=nothing) where {T}
    (ωp === nothing) == (Δ === nothing) && throw(ArgumentError("give exactly one of ωp or Δ"))
    ωp = ωp === nothing ? lp_reduction(ep).ω_LP0 + Δ : ωp
    _isddgpe(propagator)
    sz = spatial_size(grid)
    arr(v) = v isa Number ? fill(T(v), sz) : (size(v) == sz ? Array{T}(v) : throw(DimensionMismatch("expected size $sz")))
    drives = drives isa PhotonDrive ? (drives,) : Tuple(drives)
    if F !== nothing
        Fa = F isa Number ? fill(Complex{T}(F), sz) : F isa AbstractArray ? Array{Complex{T}}(F) : pump_profile(grid, F)
        drives = (PhotonDrive(Fa), drives...)
    end
    drives = map(d -> PhotonDrive(Array{Complex{T}}(d.F), d.f), drives)
    all(d -> size(d.F) == sz, drives) || throw(DimensionMismatch("drive profiles must have size $sz"))
    res = reservoir === :ddgpe ? ddgpe_reservoir(ep) : reservoir
    res === nothing || res isa DynamicReservoir || throw(ArgumentError("reservoir must be nothing, :ddgpe or a DynamicReservoir"))
    ExcitonPhotonSetup(ep, grid, T(ωp), arr(VX), arr(UC), arr(vγ), drives, propagator, res)
end

# ---------------------------------------------------------------------------------------
# GGP terms
# ---------------------------------------------------------------------------------------

@inline function ep_dispersion(k, p)
    k2 = sum(abs2, k)
    δC = p.sqrtd ? p.ωC0 * (k2 * p.invkz2) / (sqrt(1 + k2 * p.invkz2) + 1) : p.ħ2mC * k2
    h = _ep_matrix(p.εX, p.εC0 + δC, p.γX, p.γC, p.Ω, p.ddgpe)
    SMatrix{2,2}(h...)
end
ep_potential(r, p) = (i = _idx(r, p); @inbounds SVector(complex(p.VX[i...]), complex(p.UC[i...], -p.vγ[i...] / 2)))
ep_nonlinearity(ψ, p) = SVector(p.g0 * abs2(ψ[1]), zero(p.g0))

function ep_param(s::ExcitonPhotonSetup, u0)
    R = real(eltype(u0))
    ep = s.ep
    γX, γC = _lossrates(ep, s.reservoir)
    (; εX=R(ep.ωX - s.ωp), εC0=R(ep.ωC0 - s.ωp), ωC0=R(ep.ωC0), sqrtd=ep.photon === :sqrt,
        invkz2=R(ep.photon === :sqrt ? 1 / ep.kz^2 : 0), ħ2mC=R(ep.ħ / (2ep.mC)), Ω=R(ep.Ω), γX=R(γX), γC=R(γC),
        ddgpe=_isddgpe(s.propagator), g0=R(ep.g0), invd=map(d -> R(1 / d), spacings(s.grid)),
        VX=_like(u0, s.VX), UC=_like(u0, s.UC), vγ=_like(u0, s.vγ))
end

"""
    EPPump(A, f, t_shift)

Photon drive in GGP's convention (i∂ₜu = … + iP, so P = (0, −iF)): F(r, t) = Σ_j A_j(r) f_j(t + t_shift).
The time loops pass the end of the step, hence `t_shift = −dt` (see [`PolaritonPump`](@ref)).
"""
struct EPPump{P<:Tuple,F<:Tuple}
    A::P
    f::F
    t_shift::Float64
    c::Vector{ComplexF64}
end
EPPump(A::Tuple, f::Tuple, t_shift) = EPPump(A, f, Float64(t_shift), zeros(ComplexF64, length(A)))
(p::EPPump)(r, param, t) = SVector(zero(ComplexF64), zero(ComplexF64))

function GGP.get_pump_buffer(p::EPPump, u, lengths, param, t)
    similar(first(u), SVector{2,eltype(first(u))}, size(first(u)))
end

function GGP.evaluate_pump!(prob::GGP.GrossPitaevskiiProblem{N,M,T1,T2,T3,T4,T5,<:EPPump}, dest, t) where {N,M,T1,T2,T3,T4,T5}
    p = prob.pump
    τ = Float64(t) + p.t_shift
    for j in eachindex(p.c)
        p.c[j] = _drive_value(p.f[j], τ)
    end
    _fill_ep_pump!(dest, p.A, p.c)
    nothing
end

function _fill_ep_pump!(dest::Array{SVector{2,C}}, A::Tuple, c) where {C}
    cc = ntuple(j -> C(c[j]), length(A))
    z = zero(C)
    body(i) = (s = z; for j in eachindex(cc); s += cc[j] * A[j][i]; end; SVector(z, -im * s))
    if length(dest) < 2^15
        @inbounds for i in eachindex(dest)
            dest[i] = body(i)
        end
    else
        Threads.@threads :static for ch in collect(Iterators.partition(eachindex(dest), cld(length(dest), Threads.nthreads())))
            @inbounds for i in ch
                dest[i] = body(i)
            end
        end
    end
end
function _fill_ep_pump!(dest::AbstractArray, A::Tuple, c)       # generic arrays (e.g. GPU): one broadcast
    C = eltype(eltype(dest))
    s = isempty(A) ? zero(C) : sum(C(c[j]) .* A[j] for j in eachindex(A))
    dest .= SVector.(zero(C), -im .* s)
end

# ---------------------------------------------------------------------------------------
# dynamic reservoir: state and exact half-step
# ---------------------------------------------------------------------------------------

"""
    ReservoirState(n, γin, γr, gr, src, tgt)

Run-time state of a dynamic reservoir inside the GGP parameters (field `res`): density `n`
(µm^{-D}, an array of the field's shape), rates (ps⁻¹), coupling `gr`, the indices `src` of the
components that feed it and `tgt` of the component it shifts. Each time step is
R(dt/2) G(dt) R(dt/2), with R the exact flow of {∂t n = γ_in S − γ_r n, i∂t ψ_tgt = g_r n ψ_tgt}.
"""
struct ReservoirState{A,T,K}
    n::A
    γin::T
    γr::T
    gr::T
    src::NTuple{K,Int}
    tgt::Int
end

function _step!(r::ReservoirState, iter, t, dt)
    _reservoir_half!(r, iter.u, dt / 2)
    GGP.step!(iter, t, dt)
    _reservoir_half!(r, iter.u, dt / 2)
end

# exact flow over h: n(h) = n0 e + S w, ∫₀ʰ n = n0 w + S v, with e = e^{−γr h},
# w = (1 − e)/γr, v = (h − w)/γr, S = γ_in Σ_src |ψ|²
function _reservoir_half!(r::ReservoirState, u, h)
    R = real(eltype(r.n))
    x = Float64(r.γr) * Float64(h)
    e = exp(-x)
    w = -expm1(-x) / r.γr
    v = x < 1e-3 ? h^2 * (1 / 2 - x / 6 + x^2 / 24) : (h - w) / r.γr
    e, w, v, γin, gr = R(e), R(w), R(v), R(r.γin), R(r.gr)
    _reservoir_kernel!(r.n, u, r.src, r.tgt, e, w, v, γin, gr)
end
function _reservoir_kernel!(n::Array, u, src, tgt, e, w, v, γin, gr)
    ψt = u[tgt]
    body(i) = @inbounds begin
        S = zero(eltype(n))
        for s in src
            S += abs2(u[s][i])
        end
        S *= γin
        n0 = n[i]
        n[i] = n0 * e + S * w
        ψt[i] *= cis(-gr * (n0 * w + S * v))
    end
    if length(n) < 2^15
        for i in eachindex(n)
            body(i)
        end
    else
        Threads.@threads :static for ch in collect(Iterators.partition(eachindex(n), cld(length(n), Threads.nthreads())))
            for i in ch
                body(i)
            end
        end
    end
    nothing
end
function _reservoir_kernel!(n::AbstractArray, u, src, tgt, e, w, v, γin, gr)       # generic arrays (e.g. GPU)
    S = γin .* sum(abs2.(u[s]) for s in src)
    u[tgt] .*= cis.(-gr .* (n .* w .+ S .* v))
    n .= n .* e .+ S .* w
    nothing
end

# ---------------------------------------------------------------------------------------
# problem, stepper, evolve, relax
# ---------------------------------------------------------------------------------------

_ep_u0(s::ExcitonPhotonSetup{T}, ::Nothing) where {T} = (zeros(Complex{T}, spatial_size(s.grid)), zeros(Complex{T}, spatial_size(s.grid)))
_ep_u0(s, u0::Tuple) = (complex(u0[1]), complex(u0[2]))
_ep_u0(s, u0::NamedTuple) = (complex(u0.X), complex(u0.C))

"""
    ep_problem(s, u0, dt; nr0=nothing)

The `GrossPitaevskiiProblem` of an [`ExcitonPhotonSetup`](@ref) for the exact time step `dt`
(ps), with fields `u0 = (ψ_X, ψ_C)` and, for a dynamic reservoir, the initial density `nr0`
(default zero).
"""
function ep_problem(s::ExcitonPhotonSetup, u0, dt; nr0=nothing)
    u = _ep_u0(s, u0)
    all(x -> size(x) == spatial_size(s.grid), u) || throw(DimensionMismatch("fields must have size $(spatial_size(s.grid))"))
    R = real(eltype(first(u)))
    param = ep_param(s, first(u))
    if s.reservoir !== nothing
        r = s.reservoir
        n = nr0 === nothing ? zeros(R, size(first(u))) : _like(first(u), nr0)
        src = r.feed === :both ? (1, 2) : (1,)
        param = Base.merge(param, (; res=ReservoirState(n, R(r.γin), R(r.γr), R(r.gr), src, 1)))
    end
    pump = EPPump(map(d -> _like(first(u), d.F), s.drives), map(d -> d.f, s.drives), -Float64(dt))
    GGP.GrossPitaevskiiProblem(u, map(R, lengths(s.grid)); dispersion=ep_dispersion, potential=ep_potential,
        nonlinearity=ep_nonlinearity, pump, param)
end

# a Stepper around a GGP problem, starting at t0 (the pump buffer is set to t0)
function _stepper(prob, t0, dt)
    R = real(eltype(first(prob.u0)))
    iter = GGP.init(prob, GGP.StrangSplitting(), (zero(R), R(dt)); dt=R(dt), nsaves=1, save_start=false, show_progress=false)
    @assert iter.dt == R(dt)
    GGP.evaluate_pump!(prob, iter.pump_buffer_next, Float64(t0) + dt)
    Stepper(iter, Float64(t0), R(dt))
end

"""
    ep_stepper(s, u0, t0; dt, nr0=nothing)

[`Stepper`](@ref) for an [`ExcitonPhotonSetup`](@ref): `advance!(st, n)` takes n steps of `dt`
(ps); [`ep_fields`](@ref) returns the current fields. `u0` is `(ψ_X, ψ_C)`, a NamedTuple with
`X`, `C`, or `nothing` (empty cavity).
"""
ep_stepper(s::ExcitonPhotonSetup, u0, t0; dt, nr0=nothing) = _stepper(ep_problem(s, u0, dt; nr0), t0, dt)

"""
    ep_fields(st)

Current state of a stepper as `(X=ψ_X, C=ψ_C, nr=n_r)` (views of the solver's buffers; `nr` is
`nothing` without a dynamic reservoir). For an LP-model [`reservoir_stepper`](@ref) it is
`(ψ=ψ, nr=n_r)`.
"""
function ep_fields(st::Stepper)
    u, r = st.iter.u, _reservoir(st.iter.prob.param)
    nr = r === nothing ? nothing : r.n
    length(u) == 2 ? (X=u[1], C=u[2], nr) : (ψ=u[1], nr)
end

"""
    ep_evolve(s, u0, tspan; dt, nsaves=1, save_start=false, nr0=nothing)

Integrate an [`ExcitonPhotonSetup`](@ref) over `tspan` (ps). Returns `(t, X, C, nr)` with the
fields saved along a trailing dimension (`nr` is `nothing` without a dynamic reservoir). The step
is adjusted to divide the save interval (see [`effective_dt`](@ref)).
"""
function ep_evolve(s::ExcitonPhotonSetup, u0, tspan; dt, nsaves::Integer=1, save_start::Bool=false, nr0=nothing)
    ΔT = (tspan[2] - tspan[1]) / nsaves
    dt_, nsub = effective_dt(dt, ΔT)
    st = ep_stepper(s, u0, tspan[1]; dt=dt_, nr0)
    _evolve_loop(st, nsaves, nsub, save_start, tspan[1])
end
function _evolve_loop(st, nsaves, nsub, save_start, t0)
    f = ep_fields(st)
    ks = keys(f)
    nsv = nsaves + save_start
    store = map(x -> x === nothing ? nothing : similar(x, size(x)..., nsv), values(f))
    save_at!(j) = (g = ep_fields(st); for (a, b) in zip(store, values(g)); a === nothing || copy!(selectdim(a, ndims(a), j), b); end)
    ts = Float64[]
    save_start && (save_at!(1); push!(ts, t0))
    for n in 1:nsaves
        advance!(st, nsub)
        save_at!(n + save_start)
        push!(ts, st.t)
    end
    NamedTuple{(:t, ks...)}((ts, store...))
end

"""
    ep_relax(s; dt=0.01, T_max=4000, Δt_check=10, tol=1e-9, t_min=0, u0=nothing, nr0=nothing, verbose=false)

Stationary state of an [`ExcitonPhotonSetup`](@ref), as [`relax`](@ref): noise-free evolution
checked every `Δt_check` (ps) until the relative change of every field (ψ_X, ψ_C and n_r) is
below `tol`, at t ≥ `t_min`, or `T_max` (ps). Returns `(; X, C, nr, t, change, converged, history, dt)`.
"""
function ep_relax(s::ExcitonPhotonSetup; dt=0.01, T_max=4000.0, Δt_check=10.0, tol=1e-9, t_min=0.0, u0=nothing,
    nr0=nothing, verbose::Bool=false)
    dt_, nsub = effective_dt(dt, Δt_check)
    _relax_loop(ep_stepper(s, u0, 0.0; dt=dt_, nr0), nsub, dt_, T_max, tol, t_min, verbose)
end
function _relax_loop(st, nsub, dt_, T_max, tol, t_min, verbose)
    fields() = filter(!isnothing, collect(values(ep_fields(st))))
    prev = copy.(fields())
    history = Tuple{Float64,Float64}[]
    converged = false
    while st.t < T_max - dt_ / 2
        advance!(st, nsub)
        cur = fields()
        δ = maximum(Float64(maximum(abs, c .- p) / max(maximum(abs, c), floatmin(real(eltype(c))))) for (c, p) in zip(cur, prev))
        push!(history, (st.t, δ))
        verbose && @info "relax: t = $(round(st.t, digits=2)) ps, relative change $δ"
        foreach(copyto!, prev, cur)
        if st.t >= t_min && δ < tol
            converged = true
            break
        end
    end
    Base.merge(map(x -> x === nothing ? nothing : copy(x), ep_fields(st)),
        (; t=st.t, change=isempty(history) ? NaN : last(history)[2], converged, history, dt=dt_))
end

# ---------------------------------------------------------------------------------------
# dynamic reservoir for the lower-polariton model
# ---------------------------------------------------------------------------------------

"""
    reservoir_stepper(s::Setup, u0, t0; dt, reservoir, nr0=nothing, probe=nothing, envelope=(A=0, τ=1), extra=nothing)

[`Stepper`](@ref) of the lower-polariton model of setup `s` with a dynamic reservoir
(a [`DynamicReservoir`](@ref)): ∂t n_r = γ_in|ψ|² − γ_r n_r, shift g_r n_r on ψ, and, with
`reservoir.loss`, the extra amplitude damping γ_in/2. The frozen potential `s.Vres` still acts
(set it to zero for a purely dynamic reservoir). The source uses |ψ|² as is, so use a
deterministic setup (`wigner_shift=false`). [`ep_fields`](@ref) gives `(ψ, nr)`. Matching
frozen model: `Vres = β g |ψ|²` with β = g_r γ_in/(g γ_r) and κ increased by γ_in/2.
"""
function reservoir_stepper(s::Setup, u0::AbstractArray, t0; dt, reservoir::DynamicReservoir, nr0=nothing, probe=nothing,
    envelope=(A=0.0, τ=1.0), extra=nothing)
    s2 = reservoir.loss ? remake(s; κ=s.κ .+ reservoir.γin / 2) : s
    prob = gpe_problem(s2, u0, dt; probe, envelope, extra)
    R = real(eltype(u0))
    u = first(prob.u0)
    n = nr0 === nothing ? zeros(R, size(u)) : _like(u, nr0)
    res = ReservoirState(n, R(reservoir.γin), R(reservoir.γr), R(reservoir.gr), (1,), 1)
    prob = GGP.GrossPitaevskiiProblem(prob.u0, prob.lengths; dispersion=prob.dispersion, potential=prob.potential,
        nonlinearity=prob.nonlinearity, pump=prob.pump, param=Base.merge(prob.param, (; res)))
    _stepper(prob, t0, dt)
end

"""
    dynamic_reservoir_relax(s::Setup; reservoir, dt=0.01, T_max=4000, Δt_check=10, tol=1e-9, t_min=0, u0=zeros,
                    nr0=nothing, envelope=(A=0, τ=1), verbose=false)

Stationary state of the LP model with a dynamic reservoir (see [`reservoir_stepper`](@ref)), as
[`relax`](@ref). Returns `(; ψ, nr, t, change, converged, history, dt)`.
"""
function dynamic_reservoir_relax(s::Setup; reservoir::DynamicReservoir, dt=0.01, T_max=4000.0, Δt_check=10.0, tol=1e-9, t_min=0.0,
    u0=zeros(Complex{eltype(s.grid.x)}, spatial_size(s.grid)), nr0=nothing, envelope=(A=0.0, τ=1.0), verbose::Bool=false)
    dt_, nsub = effective_dt(dt, Δt_check)
    _relax_loop(reservoir_stepper(s, complex.(u0), 0.0; dt=dt_, reservoir, nr0, envelope), nsub, dt_, T_max, tol, t_min, verbose)
end

# ---------------------------------------------------------------------------------------
# lower-polariton field of an exciton–photon state
# ---------------------------------------------------------------------------------------

"""
    hopfield_grid(ep, grid)

Lossless Hopfield coefficients `(X_k, C_k)` on the FFT grid (arrays of the grid's shape, FFT order).
"""
function hopfield_grid(ep::ExcitonPhoton, g::AbstractGrid)
    k2 = k2grid(g)
    XC = hopfield.(Ref(ep), k2)
    first.(XC), last.(XC)
end

"""
    lp_field(ep, grid, ψX, ψC)

Lower-polariton field ψ_LP = F⁻¹[−X_k F(ψ_X) + C_k F(ψ_C)] with the lossless, k-dependent Hopfield
coefficients (ddGPE's convention), on the spatial dimensions of the grid.
"""
function lp_field(ep::ExcitonPhoton, g::AbstractGrid, ψX, ψC)
    X, C = hopfield_grid(ep, g)
    dims = ntuple(identity, spatial_ndims(g))
    ifft(-X .* fft(ψX, dims) .+ C .* fft(ψC, dims), dims)
end
