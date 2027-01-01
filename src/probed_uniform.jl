# Uniform fluid at rest seeded by a probe: intensity noise of the beams at (k, ω) and (−k, −ω) and their correlation.
#
# The probe is a plane wave of wavevector k and frequency ω in the pump frame. Every field then depends on θ = kx − ωt
# only, so that the probed fluid is a stationary state of the harmonics ψ = Σ_h a_h e^{ihθ}, n_r = Σ_h ν_h e^{ihθ}:
#
#   da_h/dt = −i[h²ε_k − δ − hω] a_h − i(Uψ)_h − (γ/2) a_h + F_h,   U = G|ψ|² + G_r n_r + U_ph,
#   dν_h/dt = (ihω − γ_r) ν_h + γ_in (|ψ|²)_h,      F_0 the pump, F_1 the probe.
#
# a_h is the amplitude of one mode of area A, |a_h|² polaritons, and G = g/A. The probe may be strong: its action on the
# fluid, the light at ±2ω, … are kept (truncation |h| ≤ H). The fluctuations around this state obey dz/dt = Mz + Ξ with a
# matrix M that does not depend on time, z = (δψ_h, (δψ†)_h, δν_h), (δψ†)_h = (δa_{−h})†. All couplings between the probed
# beams and the slow fluctuations of the fluid at k = 0 and of the reservoir are therefore in M.
#
# Baths: every loss port (vacuum, or n_x at the non-radiative one); conversion into reservoir excitons, a loss port whose
# vacuum drives ψ and n_r together, and their Poissonian decay; lattice phonons, U_ph = ξ + response,
# with the local rate of phonons.jl at the frequency hω of each harmonic; classical noise of the pump and probe lasers.
#
# Detection: one mirror of rate κ = efficiency × γ_rad, A_h = √κ a_h − d; δI_h = √κ(a_h* δA_h + h.c.). The efficiency lumps
# the side of the cavity that is observed, the optics and the photodiode, since a beam splitter after the mirror is
# equivalent to a smaller mirror rate. The pump and the probe enter by another port than the detected one.

"""
    ProbedFluid(; δ, γ, G, εk, ω, β=0, lifetime=436, gr_ratio=1/0.32, H=3, nonradiative=0, n_x=0, bath=nothing)

Uniform fluid at rest with a probe at (k, ω). Rates in ps⁻¹: detuning `δ`, loss rate `γ`, interaction of two polaritons in
the area of the beam `G` = g/A, kinetic energy `εk` = ħk²/2m, probe frequency `ω` in the pump frame. `β` is the blueshift of
the reservoir over that of the fluid, `lifetime` (ps) that of the reservoir and `gr_ratio` = g_r/g. `nonradiative` is the
fraction of the losses (conversion excluded) that is not radiative, with input occupation `n_x`. `bath` is a
[`PhononBath`](@ref). `H` is the number of harmonics kept.
"""
Base.@kwdef struct ProbedFluid
    δ::Float64
    γ::Float64
    G::Float64
    εk::Float64
    ω::Float64
    β::Float64 = 0.0
    lifetime::Float64 = 436.0
    gr_ratio::Float64 = 1 / 0.32
    H::Int = 3
    nonradiative::Float64 = 0.0
    n_x::Float64 = 0.0
    bath::Union{Nothing,PhononBath} = nothing
end
_γr(p::ProbedFluid) = 1 / p.lifetime
_γin(p::ProbedFluid) = p.β * _γr(p) / p.gr_ratio
_γrad(p::ProbedFluid) = (1 - p.nonradiative) * (p.γ - _γin(p))

"""Frequency of the mode at k of the fluid whose interaction energy is `gn` (ps⁻¹), without probe nor losses."""
function bogoliubov_frequency(p::ProbedFluid, gn::Real)
    A = p.εk - p.δ + (2 + p.β) * gn                      # ω ≫ γ_r: the blueshift βgn of the reservoir is static
    sqrt(max(A^2 - gn^2, 0.0))
end

# (fg)_h and the multiplication operator f ↦ T[f], indices h = −H…H
_toeplitz(f) = (n = length(f); H = (n - 1) ÷ 2; [abs(i - j) <= H ? f[i-j+H+1] : zero(eltype(f)) for i in 1:n, j in 1:n])
_prod(f, g) = _toeplitz(f) * g
_cc(f) = conj.(reverse(f))                              # harmonics of f*

# response of the lattice to the density and noise of ξ_h, both per polariton
_ph_rate(p) = p.bath === nothing ? 0.0 : p.bath.strength * p.bath.ratio * p.G
_ph_response(p, Ω=0.0) = [p.bath === nothing ? 0.0im : -0.5im * _ph_rate(p) * _signed_shape(p.bath, h * p.ω + Ω) for h in -p.H:p.H]

function _probed_drift(p::ProbedFluid, a, ν, F)
    H = p.H; h = -H:H; n = _prod(_cc(a), a)
    U = p.G .* n .+ p.gr_ratio * p.G .* ν .+ _ph_response(p) .* n
    (-im .* ((h .^ 2 .* p.εk .- p.δ .- h .* p.ω) .* a .+ _prod(U, a)) .- p.γ / 2 .* a .+ F,
        (im .* h .* p.ω .- _γr(p)) .* ν .+ _γin(p) .* n)
end

# linearised drift at the slow frequency Ω (which enters the response of the lattice only)
function _probed_matrix(p::ProbedFluid, a, ν; Ω=0.0)
    H = p.H; N = 2H + 1; h = -H:H; Gr = p.gr_ratio * p.G
    n = _prod(_cc(a), a); U = p.G .* n .+ Gr .* ν .+ _ph_response(p) .* n
    Tψ, Tc = _toeplitz(a), _toeplitz(_cc(a)); χ = Diagonal(p.G .+ _ph_response(p, Ω)); I0 = Matrix{ComplexF64}(I, N, N)
    X, Y = Tψ * χ * Tc, Tψ * χ * Tψ                     # δU ψ = ψ χ (ψ*δψ + ψδψ†)
    Xc, Yc = Tc * χ * Tψ, Tc * χ * Tc
    M = zeros(ComplexF64, 3N, 3N); A, B, C = 1:N, N+1:2N, 2N+1:3N
    M[A, A] = -im .* (Diagonal(h .^ 2 .* p.εk .- p.δ .- h .* p.ω) + _toeplitz(U) + X) - p.γ / 2 * I0
    M[A, B] = -im .* Y; M[A, C] = -im * Gr .* Tψ
    M[B, B] = im .* (Diagonal(h .^ 2 .* p.εk .- p.δ .+ h .* p.ω) + _toeplitz(U) + Xc) - p.γ / 2 * I0
    M[B, A] = im .* Yc; M[B, C] = im * Gr .* Tc
    M[C, A] = _γin(p) .* Tc; M[C, B] = _γin(p) .* Tψ
    M[C, C] = Diagonal(im .* h .* p.ω .- _γr(p))
    M
end

"""
    ProbedState(p, gn, n1; tol=1e-11)

Stationary state of the probed fluid on the branch of high density. The pump is the one that gives the interaction energy
`gn` (ps⁻¹) without probe; the probe is the one that puts `n1` polaritons in the beam at (k, ω) in linear response. Pass the
pump and probe amplitudes `F0`, `F1` as keywords to impose them. Fields: `p`, `a`, `ν` (harmonics −H…H), `F`, `stable`.
"""
struct ProbedState
    p::ProbedFluid
    a::Vector{ComplexF64}
    ν::Vector{ComplexF64}
    F::Vector{ComplexF64}
    stable::Bool
end
function ProbedState(p::ProbedFluid, gn::Real, n1::Real; F0=nothing, F1=nothing, tol=1e-11)
    H = p.H; N = 2H + 1; z0 = H + 1
    a = zeros(ComplexF64, N); ν = zeros(ComplexF64, N); F = zeros(ComplexF64, N)
    a[z0] = sqrt(gn / p.G); ν[z0] = _γin(p) / _γr(p) * abs2(a[z0])
    F[z0] = F0 === nothing ? (im * ((1 + p.β) * gn - p.δ) + p.γ / 2) * a[z0] : F0
    a, ν = _probed_newton(p, a, ν, F, tol)
    if F1 === nothing
        e = zeros(ComplexF64, 3N); e[z0+1] = 1
        r = -(_probed_matrix(p, a, ν) \ e); F1 = sqrt(n1) / abs(r[z0+1])
    end
    for s in range(0, 1, 9)[2:end]                       # the probe is raised in steps
        F[z0+1] = s * F1
        a, ν = _probed_newton(p, a, ν, F, tol)
    end
    ProbedState(p, a, ν, F, maximum(real, eigvals(_probed_matrix(p, a, ν))) < 0)
end
function _probed_newton(p, a, ν, F, tol)
    N = length(a); scale = maximum(abs, F)
    for _ in 1:60
        f, f2 = _probed_drift(p, a, ν, F)
        max(maximum(abs, f), maximum(abs, f2) / abs(a[p.H+1])) < tol * scale && return a, ν
        d = -(_probed_matrix(p, a, ν) \ [f; _cc(f); f2])
        s = min(1.0, 0.3 * norm(a) / norm(d[1:N]))
        a = a .+ s .* d[1:N]; ν = ν .+ s .* d[2N+1:3N]
    end
    error("no stationary state of the probed fluid on this branch")
end

# symmetrised noise Q and commutators Qc of Ξ
function _probed_noise(st::ProbedState, Ω; baths=(:ports, :reservoir, :phonons))
    p, a, ν = st.p, st.a, st.ν; H = p.H; N = 2H + 1; A, B, C = 1:N, N+1:2N, 2N+1:3N; γin = _γin(p)
    Q = zeros(ComplexF64, 3N, 3N); Qc = zeros(ComplexF64, 3N, 3N); I0 = Matrix{ComplexF64}(I, N, N)
    Tψ, Tc = _toeplitz(a), _toeplitz(_cc(a))
    if :ports in baths
        o = p.nonradiative * (p.γ - γin)
        Q[A, A] = Q[B, B] = (p.γ / 2 + o * p.n_x) .* I0
        Qc[A, A] = p.γ .* I0; Qc[B, B] = -p.γ .* I0
    end
    if :reservoir in baths && γin > 0
        Q[C, C] = γin .* _toeplitz(_prod(_cc(a), a)) .+ _γr(p) .* _toeplitz(ν)
        Q[A, C] = -γin / 2 .* Tψ; Q[B, C] = -γin / 2 .* Tc; Q[C, A] = Q[A, C]'; Q[C, B] = Q[B, C]'
        Qc[A, C] = -γin .* Tψ; Qc[B, C] = γin .* Tc; Qc[C, A] = Qc[A, C]'; Qc[C, B] = Qc[B, C]'
    end
    if :phonons in baths && p.bath !== nothing
        r = _ph_rate(p); L = zeros(ComplexF64, 3N, N); L[A, :] = -im .* Tψ; L[B, :] = im .* Tc
        Q += L * Diagonal([r * _noise_shape(p.bath, h * p.ω + Ω) for h in -H:H]) * L'
        Qc += L * Diagonal([r * _signed_shape(p.bath, h * p.ω + Ω) for h in -H:H]) * L'
    end
    Q, Qc
end

"""
    LaserNoise(; pump_intensity=0, pump_frequency=0, probe_intensity=0, probe_frequency=0)

Classical noise of the pump and of the probe at the analysis frequency, one-sided: relative intensity noise (1/Hz, see
[`from_dB`](@ref)) and frequency noise (Hz²/Hz).
"""
Base.@kwdef struct LaserNoise
    pump_intensity::Float64 = 0.0
    pump_frequency::Float64 = 0.0
    probe_intensity::Float64 = 0.0
    probe_frequency::Float64 = 0.0
end
# drive vectors of z and their two-sided densities
function _laser_drives(st::ProbedState, l::LaserNoise, f)
    H = st.p.H; N = 2H + 1
    v(h, c) = (e = zeros(ComplexF64, 3N); e[h+H+1] = c * st.F[h+H+1]; e[N-h+H+1] = conj(c * st.F[h+H+1]); e)
    [(v(h, c), _two_sided(S, 0.0)) for (h, c, S) in ((0, 0.5, l.pump_intensity), (0, im, l.pump_frequency / f^2),
        (1, 0.5, l.probe_intensity), (1, im, l.probe_frequency / f^2)) if S > 0]
end

"""
    beam_noise(st, efficiency; f=1.5e6, beams=(1, −1), lasers=LaserNoise(), baths=(:ports, :reservoir, :phonons))

Detected fluxes `I` (photons/ps) of the beams at (hk, hω), h in `beams`, and symmetrised spectral matrix `S` of their
photocurrents at the analysis frequency `f` (Hz), the shot noise being `S = I`. `efficiency`: detected photons per photon
leaving the cavity by any mirror, a number or one per beam. Only `S` with all the baths is a physical spectrum.
"""
function beam_noise(st::ProbedState, efficiency; f=1.5e6, beams=(1, -1), lasers::LaserNoise=LaserNoise(), baths=(:ports, :reservoir, :phonons))
    p = st.p; H = p.H; N = 2H + 1; Ω = 2π * f * 1e-12; κ0 = _γrad(p); ηs = efficiency isa Real ? fill(efficiency, length(beams)) : collect(efficiency)
    W = zeros(ComplexF64, length(beams), 3N)
    for (j, h) in enumerate(beams)
        W[j, h+H+1] = sqrt(κ0) * conj(st.a[h+H+1]); W[j, N-h+H+1] = sqrt(κ0) * st.a[h+H+1]
    end
    R = (-im * Ω * I - _probed_matrix(p, st.a, st.ν; Ω)) \ Matrix{ComplexF64}(I, 3N, 3N); P = Diagonal([ones(2N); zeros(N)])
    Q, _ = _probed_noise(st, Ω; baths)
    Y = W * R; S = κ0 .* Y * Q * Y'
    :ports in baths && (S += W * P * W' ./ 2 - κ0 / 2 .* (Y * P * W' + (Y * P * W')'))
    for (v, s) in _laser_drives(st, lasers, f)
        y = sqrt(κ0) .* (Y * v); S += s .* y * y'
    end
    I1 = [κ0 * abs2(st.a[h+H+1]) for h in beams]         # all the radiated light; then one loss per beam
    S = [ηs[i] * ηs[j] * S[i, j] for i in eachindex(ηs), j in eachindex(ηs)] + Diagonal((:ports in baths) .* ηs .* (1 .- ηs) .* I1)
    (; I=ηs .* I1, S)
end

"""Largest error on the commutators of the output fields of the harmonics |h| ≤ `hmax` (exact value: δ_hh′)."""
function probed_commutator_error(st::ProbedState; f=1.5e6, hmax=1)
    p = st.p; H = p.H; N = 2H + 1; Ω = 2π * f * 1e-12; κ = _γrad(p)
    R = inv(-im * Ω * I - _probed_matrix(p, st.a, st.ν; Ω)); _, Qc = _probed_noise(st, Ω)
    σ = Diagonal([ones(N); -ones(N)]); r = 1:2N
    E = κ .* (R*Qc*R')[r, r] - κ .* (R[r, r] * σ + (R[r, r] * σ)')
    k = [i for i in r if abs(mod1(i, N) - H - 1) <= hmax]
    maximum(abs, E[k, k])
end

"""
    beam_transfer(st, v; f=1.5e6, beams=(1, −1))

Relative change of the intensity of each beam per relative change of the intensity of the pump (`v = :pump`) or of the
probe (`:probe`), d ln I_h/d ln I_laser, at the analysis frequency `f`.
"""
function beam_transfer(st::ProbedState, v::Symbol; f=1.5e6, beams=(1, -1))
    H = st.p.H; N = 2H + 1; Ω = 2π * f * 1e-12; l = v === :pump ? LaserNoise(pump_intensity=1.0) : LaserNoise(probe_intensity=1.0)
    z = (-im * Ω * I - _probed_matrix(st.p, st.a, st.ν; Ω)) \ _laser_drives(st, l, f)[1][1]
    [(conj(st.a[h+H+1]) * z[h+H+1] + st.a[h+H+1] * z[N-h+H+1]) / abs2(st.a[h+H+1]) for h in beams]
end

"""Excess noise `S/I − 1` of two beams, their normalised covariance `S₁₂/√(I₁I₂)` and their correlation `C`."""
function beam_statistics(r)
    S, I0 = real.(r.S), r.I
    (; excess=[S[1, 1] / I0[1] - 1, S[2, 2] / I0[2] - 1], covariance=S[1, 2] / sqrt(I0[1] * I0[2]), C=S[1, 2] / sqrt(S[1, 1] * S[2, 2]),
        difference=(S[1, 1] + S[2, 2] - 2S[1, 2]) / (I0[1] + I0[2]))
end
