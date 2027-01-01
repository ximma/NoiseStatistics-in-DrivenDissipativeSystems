# Finite axisymmetric spot at rest seeded by an oblique probe: intensity noise of the beams at (k, ω) and (−k, −ω) behind an
# iris and two pinholes in the Fourier plane. Counterpart of probed_uniform.jl, at lowest orders in the probe.
#
# The probe breaks the axial symmetry, but its linear response does not mix the azimuthal channels: the fields
# f = (δψ, δψ†, δn_r) at +ω are solved per channel and summed on a polar grid (r_i, θ_j). With Π_j the iris and pinhole seen from the fluid and
# the detected fields B, δI_j = 2Re ∫(Π_j B_j)* δA. At each slow frequency Ω the photocurrents contain
#
#   pairs   the fluctuations at ±ω + Ω, linear in the probe. Noise ∝ I.
#   slow    the fluctuations s of the fluid and of the reservoir at Ω, which modulate the response to the probe. With
#           λ_j† = w_j†(−i(ω ± Ω) − 𝓜)^{-1} the adjoint response of detector j and N₂ the part of the equations bilinear in s and f,
#           δI_j = 2Re ∫λ_j† N₂(s, f): one linear form on s per azimuthal channel ℓ of s. Noise ∝ I².
#   leak    the light of the pump that passes the pinholes, with its own shot noise and slow fluctuations (optional).
#
# Baths as in probed_uniform.jl. Left out: the action of the probe on the fluid (mean-field shift, modulated pair noise).

"""
    ProbedSpot(rs, ψ0, ω, probe; β, lifetime, gr_ratio, nonradiative, n_x, bath, nθ=96)

Response of the axisymmetric fluid `ψ0` of `rs` (no vortex) to the probe `probe[i, j]` at (r_i, θ_j = 2π(j−1)/nθ), or a function of
(r, θ), of frequency `ω` (ps⁻¹, pump frame). The reservoir and bath keywords are those of [`ProbedFluid`](@ref).
"""
struct ProbedSpot
    rs::RadialSetup{Float64}
    ψ0::Vector{ComplexF64}
    ω::Float64
    γr::Float64
    γin::Float64
    gr::Float64
    nonradiative::Float64
    n_x::Float64
    bath::Union{Nothing,PhononBath}
    nθ::Int
    f::NTuple{3,Matrix{ComplexF64}}
    lus::Vector{Any}                                     # factorised −iω − 𝓜 for |m| = 0, 1, …
end
_angles(nθ) = 2π .* (0:nθ-1) ./ nθ
_channels(nθ) = [j <= nθ ÷ 2 ? j : j - nθ for j in 0:nθ-1]   # FFT order
_mode_range(nθ) = nθ ÷ 2 - 1                             # the Nyquist channel is left out

# drift 𝓜 of (φ_m, φ†_{−m}, ν_m), dz/dt = 𝓜z + Ξ, with the response of the lattice at the frequency z
function _spot_drift(rs, ψ0, m, γr, γin, gr, bath, z)
    N = rs.grid.N; M = radial_bogoliubov(rs, ψ0, m).M
    if bath !== nothing
        c = (-im / 2 * _signed_shape(bath, z) * bath.strength * bath.ratio * rs.pol.g)
        n = abs2.(ψ0); p = ψ0 .^ 2
        M = M + [spdiagm(0 => c .* n) spdiagm(0 => c .* p); spdiagm(0 => -c .* conj.(p)) spdiagm(0 => -c .* n)]
    end
    S = -im .* M; D(x) = spdiagm(0 => ComplexF64.(x))
    [S [D(-im * gr .* ψ0); D(im * gr .* conj.(ψ0))]; [D(γin .* conj.(ψ0)) D(γin .* ψ0)] D(fill(-γr, N))]
end
_spot_lu(s::ProbedSpot, m, z) = _spot_lu(s.rs, s.ψ0, m, s.γr, s.γin, s.gr, s.bath, z)
_spot_lu(rs, ψ0, m, γr, γin, gr, bath, z) = lu(-im * z * I - _spot_drift(rs, ψ0, m, γr, γin, gr, bath, z))

function ProbedSpot(rs::RadialSetup{Float64}, ψ0::AbstractVector, ω::Real, probe; β::Real=rs.β, lifetime::Real=436.0, gr_ratio::Real=1 / 0.32,
    nonradiative::Real=0.0, n_x::Real=0.0, bath=nothing, nθ::Integer=96)
    rs.C == 0 || throw(ArgumentError("the fluid must be at rest, without vortex"))
    β == rs.β || throw(ArgumentError("β must be that of the stationary state"))
    iseven(nθ) || throw(ArgumentError("nθ must be even"))
    N = rs.grid.N; γr = 1 / lifetime; γin = β * γr / gr_ratio; gr = gr_ratio * rs.pol.g; ψ = Vector{ComplexF64}(ψ0)
    P = probe isa AbstractMatrix ? ComplexF64.(probe) : ComplexF64[probe(r, θ) for r in rs.grid.r, θ in _angles(nθ)]
    Pm = fft(P, 2) ./ nθ; mmax = _mode_range(nθ); ms = _channels(nθ)
    lus = Any[_spot_lu(rs, ψ, m, γr, γin, gr, bath, ω) for m in 0:mmax]
    F = ntuple(_ -> zeros(ComplexF64, N, nθ), 3)
    for (j, m) in enumerate(ms)
        abs(m) > mmax && continue
        x = lus[abs(m)+1] \ [Pm[:, j]; zeros(ComplexF64, 2N)]
        for c in 1:3; F[c][:, j] .= x[(c-1)*N+1:c*N]; end
    end
    ProbedSpot(rs, ψ, ω, γr, γin, gr, nonradiative, n_x, bath, nθ, map(f -> bfft(f, 2), F), lus)
end
_γrad(s::ProbedSpot) = (1 - s.nonradiative) * (s.rs.pol.γ - s.γin)

"""
    PinholePair(k, q; iris=Inf, nq=8)

Detection of the two beams: iris of radius `iris` (µm) in an image of the fluid, then pinholes of radius `q` (µm⁻¹) centred on
(k, 0) and (−k, 0) in its Fourier plane. `nq`: number of radii of the quadrature of a pinhole.
"""
struct PinholePair
    k::Float64
    q::Float64
    iris::Float64
    nq::Int
end
PinholePair(k::Real, q::Real; iris::Real=Inf, nq::Integer=8) = PinholePair(k, q, iris, nq)

# c = E A: amplitudes at the quadrature points of the pinhole centred on sgn·k, flux Σ|c|²
function _pinhole_matrix(d::PinholePair, g::RadialGrid, nθ, sgn)
    w = radial_weights(g) ./ nθ; θs = _angles(nθ)
    keep = [clamp((d.iris - r) / g.dr + 0.5, 0.0, 1.0) for r in g.r]     # fraction of the cell inside the iris
    pts = [(sgn * d.k + q * cos(φ), q * sin(φ), d.q / d.nq * q * 2π / (4d.nq)) for q in ((1:d.nq) .- 0.5) .* d.q ./ d.nq for φ in 2π .* ((1:4d.nq) .- 0.5) ./ (4d.nq)]
    X = [(r * cos(θ), r * sin(θ)) for r in g.r, θ in θs]
    E = Matrix{ComplexF64}(undef, length(pts), length(X))
    Threads.@threads for j in eachindex(X)
        i = mod1(j, g.N); a = w[i] * keep[i] / 2π
        for (p, (qx, qy, wt)) in enumerate(pts); E[p, j] = sqrt(wt) * a * cis(-(qx * X[j][1] + qy * X[j][2])); end
    end
    E
end

"""
    spot_noise(s, d::PinholePair; flux, f=1.5e6, leak=false, lasers=LaserNoise(), ℓmax=30)

Noise of the two beams when the detected flux of the beam at +k is `flux` (photons/ps) with efficiency 1 on the radiated light.
Returns the fluxes `I` and `leak` of the probe and of the pump in each pinhole, the spectral matrices `pairs` and `slow`
(shot noise of the probe's light in `pairs`, of the leaked light in `slow`), the transfer `T_pump` = d ln I/d ln I_pump, `channels`, the slow noise per |ℓ|, and
`forms`, the linear forms of the photocurrents on the slow sources of each ℓ (conjugated columns).
Combine them with [`spot_statistics`](@ref).
"""
function spot_noise(s::ProbedSpot, d::PinholePair; flux::Real, f::Real=1.5e6, leak::Bool=false, lasers::LaserNoise=LaserNoise(), ℓmax::Integer=30)
    g = s.rs.grid; N, nθ = g.N, s.nθ; w = radial_weights(g); Ω = 2π * f * 1e-12; κ0 = _γrad(s); ψ0 = s.ψ0; ms = _channels(nθ); mmax = _mode_range(nθ)
    Ep, Em = _pinhole_matrix(d, g, nθ, 1), _pinhole_matrix(d, g, nθ, -1); W = repeat(w ./ nθ, 1, nθ)
    proj(E, A) = reshape(E' * (E * vec(A)), N, nθ) ./ W    # Π A
    fa, fb, fc = s.f
    B1 = proj(Ep, sqrt(κ0) .* fa); B2 = conj.(proj(Em, sqrt(κ0) .* conj.(fb)))
    flux_in(E, A) = sum(abs2, E * vec(A))
    I1, I2 = flux_in(Ep, sqrt(κ0) .* fa), flux_in(Em, sqrt(κ0) .* conj.(fb)); c = sqrt(flux / I1)
    fa, fb, fc, B1, B2 = (c .* x for x in (fa, fb, fc, B1, B2)); fluxes = [flux, I2 * c^2]
    # pairs, and adjoint response λ
    w3 = [w; w; w]; Bh = (fft(B1, 2) ./ nθ, fft(B2, 2) ./ nθ)
    T = zeros(ComplexF64, 2, 2); sides = (1, -1)             # the fluctuations at ω + Ω and at ω − Ω both beat with the probe at Ω
    λh = map(sides) do σ
        z = s.ω + σ * Ω; h = [zeros(ComplexF64, N, nθ) for _ in 1:2, _ in 1:3]; lus = [_spot_lu(s, m, z) for m in 0:mmax]
        for (j, m) in enumerate(ms)
            abs(m) > mmax && continue
            R = zeros(ComplexF64, 3N, 2); R[1:N, 1] = w .* Bh[1][:, j]; R[N+1:2N, 2] = w .* Bh[2][:, j]
            Y = lus[abs(m)+1]' \ R                        # Y† = R†(−iz − 𝓜)^{-1}
            t = κ0 .* _spot_noise_form(s, Y, z) .- κ0 / 2 .* (Y' * (R ./ w3) .+ (Y' * (R ./ w3))'); T .+= σ > 0 ? t : conj.(t)
            for b in 1:2, a in 1:3; h[b, a][:, j] .= sqrt(κ0) .* Y[(a-1)*N+1:a*N, b] ./ w; end
        end
        h
    end
    pairs = real.(T) .+ Diagonal(fluxes)            # behind an iris Π_j is not a projector: the vacuum gives the detected flux
    # linear forms on the slow fluctuations: s, s*, potential
    gg = s.rs.pol.g; ψc = conj.(ψ0)
    forms = map(1:2) do b                                 # δI_b(Ω) = ∫ a₁ s + a₂ s* + d ξ
        (P₊, R₊, D₊), (P₋, R₋, D₋) = map(λh) do h
            la, lb, lc = (conj.(bfft(h[b, a], 2)) for a in 1:3)
            (@.(-im * la * (2gg * (ψc * fa + ψ0 * fb) + s.gr * fc) + im * lb * 2gg * ψc * fb + lc * s.γin * fb),
                @.(-im * la * 2gg * ψ0 * fa + im * lb * (2gg * (ψ0 * fb + ψc * fa) + s.gr * fc) + lc * s.γin * fa), @.(-im * la * fa + im * lb * fb))
        end
        (P₊ .+ conj.(R₋), R₊ .+ conj.(P₋), D₊ .+ conj.(D₋))
    end
    B0 = sqrt(κ0) .* repeat(ψ0, 1, nθ); L = leak ? [proj(Ep, B0), proj(Em, B0)] : [zeros(ComplexF64, N, nθ) for _ in 1:2]
    avg(x) = bfft(x, 2) ./ nθ                             # (1/nθ)Σ x e^{iℓθ}, ℓ in FFT order
    Cs, Cb, Dh = ([avg(x[a]) for x in forms] for a in 1:3)
    Ls, Lb = [avg(conj.(x)) for x in L], [avg(x) for x in L]
    slow = zeros(2, 2); Tp = zeros(2); chan = Dict{Int,Matrix{Float64}}(); lus = Dict(m => _spot_lu(s, m, Ω) for m in 0:min(ℓmax, mmax)); Ys = Dict{Int,Matrix{ComplexF64}}()
    for (j, ℓ) in enumerate(ms)
        haskey(lus, abs(ℓ)) || continue
        U = conj.(w .* [Dh[1][:, j] Dh[2][:, j]])          # columns: conjugates of the linear forms
        V = conj.([w .* Ls[1][:, j] w .* Ls[2][:, j]; w .* Lb[1][:, j] w .* Lb[2][:, j]; zeros(N, 2)])
        R = conj.([w .* Cs[1][:, j] w .* Cs[2][:, j]; w .* Cb[1][:, j] w .* Cb[2][:, j]; zeros(N, 2)]); R[2N+1:3N, :] .= s.gr .* U
        Y = lus[abs(ℓ)]' \ (R .+ sqrt(κ0) .* V); Ys[ℓ] = Y
        K = _spot_noise_form(s, Y, Ω; direct=U) .- sqrt(κ0) / 2 .* (Y' * (V ./ w3) .+ (Y' * (V ./ w3))')
        if ℓ == 0
            F = -im .* s.rs.F                             # i∂ₜψ = … + F
            Tp = real.(vec(Y' * [F ./ 2; conj.(F) ./ 2; zeros(N)]))
            yφ = Y' * [im .* F; -im .* conj.(F); zeros(N)]
            K = K .+ _two_sided(lasers.pump_intensity, 0.0) .* (Tp * Tp') .+ _two_sided(lasers.pump_frequency / f^2, 0.0) .* (yφ * yφ')
        end
        slow .+= real.(K); chan[abs(ℓ)] = get(chan, abs(ℓ), zeros(2, 2)) .+ real.(K)
    end
    leaks = leak ? [flux_in(Ep, B0), flux_in(Em, B0)] : zeros(2)
    (; I=fluxes, leak=leaks, pairs, slow=slow .+ Diagonal(leaks), T_pump=Tp ./ fluxes, channels=chan, forms=Ys)
end

# X†QX with the noise of the ports, of the reservoir and of the lattice; `direct`: conjugate of the direct linear form of the
# photocurrents on the slow lattice noise, added to the one that goes through the fluid
function _spot_noise_form(s::ProbedSpot, X, z; direct=0.0)
    N = s.rs.grid.N; w = radial_weights(s.rs.grid); ψ = s.ψ0; n = abs2.(ψ)
    d = (s.rs.κ .+ s.nonradiative * (s.rs.pol.γ - s.γin) * s.n_x) ./ w; h = s.γin / 2 ./ w
    a, b, c = X[1:N, :], X[N+1:2N, :], X[2N+1:3N, :]
    K = X' * [d .* a .- h .* ψ .* c; d .* b .- h .* conj.(ψ) .* c; 2s.γin .* n ./ w .* c .- h .* (conj.(ψ) .* a .+ ψ .* b)]
    s.bath === nothing && return K
    ξ = im .* conj.(ψ) .* a .- im .* ψ .* b .+ direct     # L†X, L = (−iψ, iψ*)
    K .+ ξ' * (s.bath.strength * s.bath.ratio * s.rs.pol.g * _noise_shape(s.bath, z) ./ w .* ξ)
end

"""
    spot_statistics(r, η)

Excess noises, normalised covariance and correlation `C` of the two beams ([`beam_statistics`](@ref)) for the efficiency `η` on the
radiated light, from the output `r` of [`spot_noise`](@ref), whose fluxes are those before the losses.
"""
function spot_statistics(r, η; slow=1.0)
    I0 = r.I .+ r.leak; S = r.pairs .+ slow .* r.slow
    beam_statistics((; I=η .* I0, S=η^2 .* S .+ η * (1 - η) .* Diagonal(I0)))
end
