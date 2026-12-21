# Weak monochromatic probes on 2D (or any-D) stationary flows: radial probe profiles with an
# azimuthal winding, an online demodulation at ±ω with exact tone separation, the polar
# projection onto the Bogoliubov channels u_{C+m}(r), v_{C−m}(r).
#
# Conventions (the same as `radial.jl`, lab-frame OAM, package convention i∂ₜψ = … + F,
# frequencies in the frame rotating at the pump frequency):
#
#   background   ψ₀(r) e^{iCθ}               (vortex pump F(r) e^{iCθ}, θ = atan2(y − y_c, x − x_c))
#   probe        f(r) e^{i(C+m)θ} e^{−iωt}    (`ring_probe(grid, f, C + m, ω)`)
#   response     δψ = u(r) e^{i(C+m)θ} e^{−iωt} + v*(r) e^{i(C−m)θ} e^{+iωt}
#
# so that u is the ℓ = C+m azimuthal component of the part of δψ oscillating as e^{−iωt}, and
# v* the ℓ = C−m component of the part oscillating as e^{+iωt}. These (u, v) are those of
# `radial_response(radial_bogoliubov(rs, ψ₀, m), f, ω)`. Units: f in ps⁻¹ µm⁻¹, u and v in µm⁻¹
# (2D), ω in ps⁻¹.

# ---------------------------------------------------------------------------------------
# radial probe profiles (callables f(r), r in µm; values in ps⁻¹ µm⁻¹)
# ---------------------------------------------------------------------------------------

"""
    AnnulusProfile(; A, r_pr, d_pr, edge=0, k=0)

Box annulus `f(r) = A Π(r) e^{ikr}` of width `d_pr` (µm) centred at `r_pr` (µm), amplitude `A`
(ps⁻¹ µm⁻¹ in 2D) and radial wavevector `k` (µm⁻¹). With `edge = 0`, Π is the sharp box
`|r − r_pr| ≤ d_pr/2`, exactly [`radial_box_probe`](@ref) (points assigned by their radius);
with `edge > 0` (µm) it is the smooth box ½[erf((r − r_a)/(√2 edge)) − erf((r − r_b)/(√2 edge))],
r_{a,b} = r_pr ∓ d_pr/2. Use the smooth form to compare 2D runs with the radial solver: a sharp
box is resolved only to first order in dx on a Cartesian grid.
"""
struct AnnulusProfile{T}
    A::T
    r_pr::Float64
    d_pr::Float64
    edge::Float64
    k::Float64
end
AnnulusProfile(; A, r_pr, d_pr, edge=0.0, k=0.0) = AnnulusProfile(float(A), Float64(r_pr), Float64(d_pr), Float64(edge), Float64(k))
function (f::AnnulusProfile)(r)
    a, b = f.r_pr - f.d_pr / 2, f.r_pr + f.d_pr / 2
    Π = iszero(f.edge) ? (abs(r - f.r_pr) <= f.d_pr / 2 ? one(float(r)) : zero(float(r))) :
        (erf_((r - a) / (sqrt(2) * f.edge)) - erf_((r - b) / (sqrt(2) * f.edge))) / 2
    f.A * Π * cis(f.k * r)
end

"""
    GaussianRingProfile(; A, r0, σ, k=0)

Gaussian ring `f(r) = A e^{−(r − r0)²/σ²} e^{ikr}`: radius `r0`, width `σ` (µm), amplitude `A`,
radial wavevector `k` (µm⁻¹).
"""
struct GaussianRingProfile{T}
    A::T
    r0::Float64
    σ::Float64
    k::Float64
end
GaussianRingProfile(; A, r0, σ, k=0.0) = GaussianRingProfile(float(A), Float64(r0), Float64(σ), Float64(k))
(f::GaussianRingProfile)(r) = f.A * exp(-(r - f.r0)^2 / f.σ^2) * cis(f.k * r)

"""
    DiskProfile(; A, R, edge=0, k=0)

Disk `f(r) = A Θ(R − r) e^{ikr}` of radius `R` (µm); with `edge > 0` the step is
½[1 + erf((R − r)/(√2 edge))]. For a winding ℓ ≠ 0, regularise the centre with the `core`
keyword of [`ring_probe`](@ref).
"""
struct DiskProfile{T}
    A::T
    R::Float64
    edge::Float64
    k::Float64
end
DiskProfile(; A, R, edge=0.0, k=0.0) = DiskProfile(float(A), Float64(R), Float64(edge), Float64(k))
function (f::DiskProfile)(r)
    Π = iszero(f.edge) ? (r <= f.R ? one(float(r)) : zero(float(r))) : (1 + erf_((f.R - r) / (sqrt(2) * f.edge))) / 2
    f.A * Π * cis(f.k * r)
end

"""
    ring_probe(grid::Grid2D, f, ℓ, ω; center=box_center(grid), core=0)

Probe `F(r, θ) e^{−iωt}` with `F = f(r) e^{iℓθ}` (lab-frame winding ℓ, i.e. ℓ = C + m for the
Bogoliubov channel m of a charge-C vortex) at frequency ω (ps⁻¹, pump frame), as an
[`ArrayProbe`](@ref). `f` is any callable of r (µm), e.g. an [`AnnulusProfile`](@ref),
[`GaussianRingProfile`](@ref) or [`DiskProfile`](@ref). With `core > 0` (µm), F is multiplied
by tanh^|ℓ|(r/core) to make it regular at the centre. The same `f` evaluated on a
[`RadialGrid`](@ref) (`f.(rg.r)`) is the source of [`radial_response`](@ref).
"""
function ring_probe(g::Grid2D{T}, f, ℓ::Integer, ω::Real; center=box_center(g), core::Real=0) where {T}
    r, θ = polar(g; center)
    F = Complex{T}[f(r[i]) * (core > 0 && ℓ != 0 ? tanh(r[i] / core)^abs(ℓ) : one(T)) * cis(ℓ * θ[i]) for i in eachindex(r)]
    ArrayProbe(reshape(F, size(r)), T(ω))
end

# ---------------------------------------------------------------------------------------
# protocol and online demodulation
# ---------------------------------------------------------------------------------------

"""
    Probe2DProtocol(; t_on=50, t_relax=300, nsamples=600, Δt=1, dt=0.02, window=:hann)

Timing of a 2D probe run from the stationary state (all times in ps):
- the probe amplitude is switched on smoothly as sin²(πt/2t_on) over `t_on`, then held
  constant (continuous wave);
- after `t_relax` (counted from t = 0, ≥ t_on), `nsamples` samples are taken every `Δt`;
- `window`: `:hann` (the symmetric Hann window of [`hann`](@ref), as in 1D) or `:rect` for the
  time weights of the demodulation;
- `dt`: the time step, adjusted to divide `Δt` (see [`effective_dt`](@ref)).

The demodulation window `nsamples Δt` should cover several periods 2π/ω, and `t_relax` several
damping times 2/γ, so that the switch-on transient has decayed. GGP's splitting gives driven
amplitudes a first-order error in dt (see `model.jl`): extrapolate in dt.
"""
Base.@kwdef struct Probe2DProtocol
    t_on::Float64 = 50.0
    t_relax::Float64 = 300.0
    nsamples::Int = 600
    Δt::Float64 = 1.0
    dt::Float64 = 0.02
    window::Symbol = :hann
end

"""
    probe_tones(s, ψss, probes; protocol=Probe2DProtocol(), T=Float64, array=identity)

Drive the stationary state `ψss` (an array of the grid's shape, 2D or 1D) with `probes` (an
[`ArrayProbe`](@ref) or a vector of them, run as one batch along the trailing dimension, each
with its own profile, winding and frequency ω_b), switched on smoothly (see
[`Probe2DProtocol`](@ref)), and demodulate δψ = ψ − ψss on the fly at the three tones e^{−iω_b t},
e^{+iω_b t} and 1. No snapshots are stored.

With time weights w_j at the sample times t_j, the sums D_a = Σ_j w_j δψ_j e^{iΩ_a t_j}/Σ_j w_j
(Ω = +ω, −ω, 0) are converted into the amplitudes c_b of δψ = Σ_b c_b e^{−iΩ_b t} by solving
the 3 × 3 system D_a = Σ_b K(Ω_a − Ω_b) c_b, K(Ω) = Σ_j w_j e^{iΩt_j}/Σ_j w_j: the separation is
exact for a stationary three-tone signal, whatever the window (ω ≠ 0 must be resolved from −ω
and 0, i.e. ω nsamples Δt ≳ 1; an error is thrown otherwise). Residual transients and the
O(F_p²) harmonics at ±2ω are not removed; keep the probe weak and `t_relax` long.

The time origin is that of the probe phase: the probe is F_b e^{−iω_b t} with t = 0 at the
start of the run.

Returns `(; plus, minus, static, K, t)`: `plus[…, b]` the amplitude of the component ∝ e^{−iω_b t}
(u-type), `minus[…, b]` that of the component ∝ e^{+iω_b t} (v*-type), `static[…, b]` the
time-independent shift, all of size `(size(ψss)..., B)` (µm⁻¹ in 2D), the overlaps
`K = [K(2ω_b), K(ω_b)]` per probe, and the window times `t`.

The switch-on mutates the probe amplitudes of the time stepper's pump in place (one array
operation per step during `t_on`).
"""
function probe_tones(s::Setup, ψss::AbstractArray, probes; protocol::Probe2DProtocol=Probe2DProtocol(),
    T::Type{<:AbstractFloat}=Float64, array=identity)
    pr = protocol
    pv = probes isa AbstractVector ? probes : [probes]
    B = length(pv)
    D = spatial_ndims(s.grid)
    ndims(ψss) == D || throw(DimensionMismatch("ψss must have the grid's shape $(spatial_size(s.grid))"))
    pr.t_relax >= pr.t_on || throw(ArgumentError("t_relax must be ≥ t_on"))
    dt, nsub = effective_dt(pr.dt, pr.Δt)
    ψ0 = array(Complex{T}.(ψss))
    u = repeat(ψ0, ntuple(_ -> 1, D)..., B)
    st = Stepper(s, u, 0.0; dt, probe=pv)
    pump = st.iter.prob.pump
    Fs0 = copy(pump.Fs)
    # smooth switch-on: amplitude sin²(πt/2t_on) at the middle of each step
    non = round(Int, pr.t_on / dt)
    for n in 1:non
        a = sinpi((n - 0.5) * dt / (2pr.t_on))^2
        pump.Fs .= Complex{T}(a) .* Fs0
        advance!(st, 1)
    end
    copyto!(pump.Fs, Fs0)
    advance!(st, round(Int, pr.t_relax / dt) - non)
    ω = Float64[p.ω for p in pv]
    w = pr.window === :hann ? hann(pr.nsamples) : pr.window === :rect ? ones(pr.nsamples) :
        throw(ArgumentError("window must be :hann or :rect"))
    Sw = sum(w)
    Dp, Dm, D0 = (fill!(similar(u), 0) for _ in 1:3)
    bshape = (ntuple(_ -> 1, D)..., B)
    ts = Float64[]
    for j in 1:pr.nsamples
        advance!(st, nsub)
        tj = st.t
        push!(ts, tj)
        ψ = state(st)
        php = array(reshape(Complex{T}.(w[j] / Sw .* cis.(ω .* tj)), bshape))
        phm = array(reshape(Complex{T}.(w[j] / Sw .* cis.(-ω .* tj)), bshape))
        w0 = T(w[j] / Sw)
        @. Dp += (ψ - ψ0) * php
        @. Dm += (ψ - ψ0) * phm
        @. D0 += (ψ - ψ0) * w0
    end
    # tone separation: [D+; D−; D0] = G [c+; c−; c0], G[a, b] = K(Ω_a − Ω_b), Ω = (ω, −ω, 0)
    Kf(Ω) = sum(w[j] * cis(Ω * ts[j]) for j in eachindex(ts)) / Sw
    plus, minus, static = similar(Dp), similar(Dp), similar(Dp)
    Ks = Matrix{ComplexF64}(undef, B, 2)
    for b in 1:B
        Ω = (ω[b], -ω[b], 0.0)
        G = [Kf(Ω[a] - Ω[c]) for a in 1:3, c in 1:3]
        cond(G) < 1e8 || throw(ArgumentError("probe $b: ω = $(ω[b]) ps⁻¹ is not resolved from −ω and 0 by the window; lengthen it"))
        Ks[b, :] .= (G[1, 2], G[1, 3])
        Gi = Complex{T}.(inv(G))
        dp, dm, d0 = selectdim(Dp, D + 1, b), selectdim(Dm, D + 1, b), selectdim(D0, D + 1, b)
        cp, cm, c0 = selectdim(plus, D + 1, b), selectdim(minus, D + 1, b), selectdim(static, D + 1, b)
        @. cp = Gi[1, 1] * dp + Gi[1, 2] * dm + Gi[1, 3] * d0
        @. cm = Gi[2, 1] * dp + Gi[2, 2] * dm + Gi[2, 3] * d0
        @. c0 = Gi[3, 1] * dp + Gi[3, 2] * dm + Gi[3, 3] * d0
    end
    (; plus, minus, static, K=Ks, t=ts)
end

# ---------------------------------------------------------------------------------------
# polar projection onto the Bogoliubov channels
# ---------------------------------------------------------------------------------------

"""
    PolarProjector(grid::Grid2D, rg::RadialGrid; rmax=rg.R, kw...)

Projector onto the rings at the cell centres `rg.r[j] ≤ rmax` of a radial grid, so that ring
profiles can be compared point by point with the radial solver. Keywords as for `PolarProjector(grid, rs)`.
"""
PolarProjector(g::Grid2D, rg::RadialGrid; rmax::Real=rg.R, kw...) = PolarProjector(g, rg.r[rg.r .<= rmax]; kw...)

"""
    ring_response(P, plus, minus, C, m)

Bogoliubov channel amplitudes on the rings of `P` (a [`PolarProjector`](@ref)) from the
demodulated tones of [`probe_tones`](@ref) for one probe (`plus`, `minus`: `Nx × Ny`):

    u(r) = [plus]_{ℓ = C+m}(r),   v(r) = conj([minus]_{ℓ = C−m}(r)),

with [ψ]_ℓ(r) = (1/nθ) Σ_j ψ(r, θ_j) e^{−iℓθ_j} (see [`azimuthal_modes`](@ref)). These are the
(u, v) of [`radial_response`](@ref) (u ∝ e^{i(C+m)θ} e^{−iωt}, v* ∝ e^{i(C−m)θ} e^{+iωt}).
Returns `(; r, u, v)` (µm, µm⁻¹, µm⁻¹).

    ring_response(P, tones, C, ms)

The same for every probe b of a batch, `ms[b]` its channel. Returns a vector of NamedTuples.
"""
function ring_response(P::PolarProjector, plus::AbstractMatrix, minus::AbstractMatrix, C::Integer, m::Integer)
    (; r=copy(P.rs), u=azimuthal_mode(P, plus, C + m), v=conj.(azimuthal_mode(P, minus, C - m)))
end
ring_response(P::PolarProjector, tones::NamedTuple, C::Integer, ms::AbstractVector{<:Integer}) =
    [ring_response(P, Array(view(tones.plus, :, :, b)), Array(view(tones.minus, :, :, b)), C, ms[b]) for b in eachindex(ms)]

# ---------------------------------------------------------------------------------------
# axisymmetric backgrounds on a Cartesian grid
# ---------------------------------------------------------------------------------------

"""
    radial_to_cartesian(grid::Grid2D, r, ψr, C; center=box_center(grid))

Field ψr(r) e^{iCθ} on the 2D grid, from radial samples `ψr` at the increasing radii `r` (µm),
by linear interpolation in r; below r[1] it is continued as ψr[1](ρ/r[1])^|C| and beyond r[end]
it is zero. Use it to start a 2D relaxation from a radial solution (an initial guess only).
"""
function radial_to_cartesian(g::Grid2D{T}, r::AbstractVector, ψr::AbstractVector, C::Integer; center=box_center(g)) where {T}
    ρ, θ = polar(g; center)
    out = zeros(Complex{T}, size(ρ))
    for i in eachindex(ρ)
        x = ρ[i]
        f = if x < r[1]
            ψr[1] * (x / r[1])^abs(C)
        elseif x >= r[end]
            zero(Complex{T})
        else
            k = searchsortedlast(r, x)
            t = (x - r[k]) / (r[k+1] - r[k])
            (1 - t) * ψr[k] + t * ψr[k+1]
        end
        out[i] = f * cis(C * θ[i])
    end
    out
end

"""
    absorber_profile(grid::Grid2D, a::RadialAbsorber, R; center=box_center(grid))

The radial absorbing layer η(r) = η0((r − ra)/(R − ra))² for r > ra (ps⁻¹) of
[`RadialAbsorber`](@ref), evaluated on the 2D grid (an `Nx × Ny` matrix); `R` (µm) is the wall
radius of the radial grid. Beyond R (the corners of the box) η keeps growing quadratically.
Add it to `s.κ` with [`remake`](@ref) to give a 2D run the absorber of a radial solve.
"""
function absorber_profile(g::Grid2D{T}, a::RadialAbsorber, R::Real; center=box_center(g)) where {T}
    ρ, _ = polar(g; center)
    T[x > a.ra ? a.η0 * ((x - a.ra) / (R - a.ra))^2 : zero(T) for x in ρ]
end

"""
    reservoir_relax(s; β, u0, dt=0.02, Δt_check=10, t_chunk=50, tol=1e-10, mix=0.5, maxiter=100,
                    verbose=false)

Stationary state with a frozen reservoir V_res = β g |ψ|² held self-consistently, for any
dimension: alternate [`relax`](@ref) runs of at most `t_chunk` ps (from the previous state)
with the mixed update V_res ← (1 − mix) V_res + mix β g |ψ|². It stops when, after a chunk, both
the relative change of ψ over the last `Δt_check` and the relative V_res update are below `tol`.
The 1D analogue is `reservoir_steady_state`. The iteration contracts when
|1 − mix(1 + ρ)| < 1, ρ = |β g ∂n/∂V| < β on the upper branch, so mix = 0.5 is safe for β < 3.

Returns `(; s, ψ, change, dV, iterations, t)`: the setup with `Vres` set, the state, the last
relative changes of ψ and V_res, the number of chunks and the total evolution time (ps).
"""
function reservoir_relax(s::Setup; β, u0, dt=0.02, Δt_check=10.0, t_chunk=50.0, tol=1e-10, mix=0.5,
    maxiter::Integer=100, verbose::Bool=false)
    ψ = complex.(u0)
    s = remake(s; Vres=β .* s.pol.g .* abs2.(ψ))
    δψ, δV, it, ttot = Inf, Inf, 0, 0.0
    while it < maxiter
        it += 1
        res = relax(s; dt, T_max=t_chunk, Δt_check, tol, u0=ψ)
        ψ, δψ, ttot = res.ψ, res.change, ttot + res.t
        Vn = β .* s.pol.g .* abs2.(ψ)
        δV = maximum(abs, Vn .- s.Vres) / maximum(abs, Vn)
        verbose && @info "reservoir_relax: chunk $it, t = $(round(ttot, digits=1)) ps, Δψ = $δψ, ΔV_res = $δV"
        δψ < tol && δV < tol && break
        s = remake(s; Vres=(1 - mix) .* s.Vres .+ mix .* Vn)
    end
    (δψ < tol && δV < tol) || @warn "reservoir_relax: not converged after $it chunks (Δψ = $δψ, ΔV_res = $δV)"
    (; s, ψ, change=δψ, dV=δV, iterations=it, t=ttot)
end

"""
    ring_profiles(s::Setup2D, ψ, P; C)

Hydrodynamic profiles of a 2D state on the rings of `P`, for comparison with
[`radial_profiles`](@ref) (parabolic dispersion, ħ/m = 2 kinetic(pol, 1)):
- `n`: the azimuthal mean of |ψ|² (µm⁻²);
- `vr`, `vθ`: azimuthal means of the current density j = (ħ/m) Im(ψ*∇ψ) (spectral gradient)
  projected on r̂ and θ̂, divided by `n` (µm/ps);
- `nonuniform`: max_θ |n(r, θ) − n(r)|/n(r);
- `leak`: the weight of the other azimuthal components, √(Σ_{ℓ≠C} |ψ_ℓ|²)/|ψ_C|.
Returns `(; r, n, vr, vθ, nonuniform, leak)`.
"""
function ring_profiles(s::Setup2D, ψ::AbstractMatrix, P::PolarProjector; C::Integer)
    g = s.grid
    twoD = 2kinetic(s.pol, 1.0)
    ψk = fft(ψ)
    ∂x = ifft(im .* g.kx .* ψk)
    ∂y = ifft(im .* transpose(g.ky) .* ψk)
    jx = twoD .* imag.(conj.(ψ) .* ∂x)
    jy = twoD .* imag.(conj.(ψ) .* ∂y)
    nθ = ring_values(P, complex.(abs2.(ψ)))
    jxθ, jyθ = real.(ring_values(P, complex.(jx))), real.(ring_values(P, complex.(jy)))
    c, sn = cos.(P.θ'), sin.(P.θ')
    n = vec(mean(real.(nθ); dims=2))
    vr = vec(mean(jxθ .* c .+ jyθ .* sn; dims=2)) ./ n
    vθ = vec(mean(-jxθ .* sn .+ jyθ .* c; dims=2)) ./ n
    nonuniform = vec(maximum(abs.(real.(nθ) .- n); dims=2)) ./ n
    ℓs, modes = azimuthal_modes(P, ψ)
    iC = findfirst(==(C), ℓs)
    leak = [sqrt(sum(abs2, modes[i, :]) - abs2(modes[i, iC])) / abs(modes[i, iC]) for i in axes(modes, 1)]
    (; r=copy(P.rs), n, vr, vθ, nonuniform, leak)
end
