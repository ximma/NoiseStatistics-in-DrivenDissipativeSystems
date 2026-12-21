# Building blocks of 2D geometries on a `Grid2D`: vortex pumps with radial envelopes, radial
# inflow, k-space low-pass, edge absorbers, Gaussian defects and the start-up overshoot.
#
# Positions are relative to the grid centre `box_center(grid)` (see `polar`, `cartesian`), except
# for the edge absorbers, which sit on the box edges. Units: µm, ps⁻¹; in 2D the pump F is
# in ps⁻¹ µm⁻¹.

# ---------------------------------------------------------------------------------------
# error function (no SpecialFunctions dependency)
# ---------------------------------------------------------------------------------------

"""
    erf_(x)

Error function, accurate to ≲ 1e-13 absolute: Taylor series for |x| ≤ 2.5 and the
continued fraction of erfc above (exact to double precision beyond |x| = 6).
"""
function erf_(x::Real)
    xf = Float64(x)
    ax = abs(xf)
    ax >= 6.0 && return sign(xf)
    if ax <= 2.5
        x2 = xf * xf
        term, s, n = xf, xf, 0
        while abs(term) > 1e-17 * abs(s)
            n += 1
            term *= -x2 / n
            s += term / (2n + 1)
        end
        return 2 / sqrt(π) * s
    end
    t = ax                                   # erfc(x) = e^{−x²}/√π / (x + ½/(x + 1/(x + 3/2/(x + …))))
    for k in 120:-1:1
        t = ax + (k / 2) / t
    end
    sign(xf) * (1 - exp(-ax^2) / (sqrt(π) * t))
end

# ---------------------------------------------------------------------------------------
# radial envelopes
# ---------------------------------------------------------------------------------------

"""Radial pump envelope: a callable `env(r)` (r in µm), dimensionless, 1 at the centre."""
abstract type RadialEnvelope end

"""`GaussianEnvelope(w)`: e^{−r²/w²}, waist `w` (µm). `w = Inf` gives a uniform pump."""
struct GaussianEnvelope{T} <: RadialEnvelope
    w::T
end
(e::GaussianEnvelope)(r) = isinf(e.w) ? one(float(r)) : exp(-r^2 / e.w^2)

"""
`TopHatEnvelope(R; edge=0)`: 1 for r < R and 0 outside (`edge = 0`, sharp; the value at
r = R is ½), or the smooth step ½[1 + erf((R − r)/(√2 edge))] of width `edge` (µm).
"""
struct TopHatEnvelope{T} <: RadialEnvelope
    R::T
    edge::T
end
TopHatEnvelope(R; edge=zero(R)) = TopHatEnvelope(promote(float(R), float(edge))...)
function (e::TopHatEnvelope)(r)
    iszero(e.edge) && return r < e.R ? one(float(r)) : r == e.R ? one(float(r)) / 2 : zero(float(r))
    (1 + erf_((e.R - r) / (sqrt(2) * e.edge))) / 2
end

# ---------------------------------------------------------------------------------------
# vortex pump
# ---------------------------------------------------------------------------------------

"""
    VortexPump(; F0, C=0, r_p=1, envelope=GaussianEnvelope(Inf), p=0, kc=Inf, center=nothing)

Coherent pump carrying a vortex of winding `C` (an integer, the orbital angular momentum of
the pump):

    F(r, θ) = F0 · tanh^|C|(r/r_p) · env(r) · e^{iCθ} · e^{ipr}

- `F0`: amplitude (ps⁻¹ µm⁻¹);
- `r_p`: core radius (µm) of the tanh^|C| factor (absent for C = 0);
- `envelope`: a [`RadialEnvelope`](@ref) ([`GaussianEnvelope`](@ref),
  [`TopHatEnvelope`](@ref)) or any callable `r -> env(r)`;
- `p`: radial wavevector (µm⁻¹) of the phase e^{ipr}. The pumped fluid flows radially at
  `kinetic_d1(pol, p)`: `p < 0` is an inflow towards the centre, `p > 0` an outflow;
- `kc`: if finite, the profile is low-pass filtered in k-space, keeping |k| < kc (µm⁻¹)
  (see [`lowpass`](@ref));
- `center`: `(x_c, y_c)` in box coordinates (µm); `nothing` is [`box_center`](@ref).

θ = atan2(y − y_c, x − x_c). [`pump_profile`](@ref) evaluates it on a grid.
"""
struct VortexPump{T,E}
    F0::T
    C::Int
    r_p::T
    envelope::E
    p::T
    kc::T
    center::Union{Nothing,NTuple{2,T}}
end
function VortexPump(; F0, C::Integer=0, r_p=1.0, envelope=GaussianEnvelope(Inf), p=0.0, kc=Inf, center=nothing)
    T = float(promote_type(typeof(F0), typeof(r_p), typeof(p), typeof(kc)))
    VortexPump{T,typeof(envelope)}(T(F0), Int(C), T(r_p), envelope, T(p), T(kc), center === nothing ? nothing : T.(Tuple(center)))
end

"""Pump amplitude of a [`VortexPump`](@ref) at polar coordinates (r, θ) about its centre."""
function pump_amplitude(pp::VortexPump, r, θ)
    core = pp.C == 0 ? one(float(r)) : tanh(r / pp.r_p)^abs(pp.C)
    pp.F0 * core * pp.envelope(r) * cis(pp.C * θ + pp.p * r)
end

"""
    pump_profile(grid::Grid2D, pump)

Static pump `F` (an `Nx × Ny` complex matrix, ps⁻¹ µm⁻¹) of a [`VortexPump`](@ref) on the
grid, low-pass filtered if `pump.kc` is finite.
"""
function pump_profile(g::Grid2D{T}, pp::VortexPump) where {T}
    r, θ = polar(g; center=pp.center === nothing ? box_center(g) : pp.center)
    F = Complex{T}[pump_amplitude(pp, r[i], θ[i]) for i in eachindex(r)]
    F = reshape(F, size(r))
    isfinite(pp.kc) ? lowpass(g, F, pp.kc) : F
end

"""
    lowpass(grid::Grid2D, F, kc)

Sharp k-space low-pass of a field: keeps the Fourier components with |k| < kc (µm⁻¹), as the
aperture of the optics that image the pump on the sample does.
"""
lowpass(g::Grid2D, F::AbstractMatrix, kc) = ifft(fft(F) .* (k2grid(g) .< kc^2))

"""
    plane_wave(grid::Grid2D, F0, (kx, ky))

Uniform plane wave `F0 e^{i(kx x + ky y)}` on the grid (an `Nx × Ny` matrix), e.g. a
homogeneous pump. Choose k on the FFT grid (multiples of 2π/Lx, 2π/Ly) for periodicity.
"""
plane_wave(g::Grid2D{T}, F0, k) where {T} = Complex{T}[F0 * cis(k[1] * x + k[2] * y) for x in g.x, y in g.y]

# ---------------------------------------------------------------------------------------
# losses and potentials
# ---------------------------------------------------------------------------------------

"""
    AxisAbsorber(axis, absorber::EdgeAbsorber)

A 1D [`EdgeAbsorber`](@ref) `κ e^{−(u − u0)²/w²}` applied along `axis` (1 = x, 2 = y) of a
2D grid, uniform along the other axis. `u0` is in box coordinates (µm, 0 ≤ u0 ≤ L).
"""
struct AxisAbsorber{T}
    axis::Int
    a::EdgeAbsorber{T}
end

"""
    edge_absorbers(grid::Grid2D; w, κ, sides=(:xmin, :xmax, :ymin, :ymax))

Absorbers on the box edges: one [`AxisAbsorber`](@ref) with the 1D shape
`κ e^{−(u − u_edge)²/w²}` (κ in ps⁻¹, w in µm) per side, centred on x = 0, x = Lx, y = 0 and
y = Ly. The contributions add, so κ doubles in the corners.
"""
function edge_absorbers(g::Grid2D{T}; w, κ, sides=(:xmin, :xmax, :ymin, :ymax)) where {T}
    pos = Dict(:xmin => (1, zero(T)), :xmax => (1, g.Lx), :ymin => (2, zero(T)), :ymax => (2, g.Ly))
    [AxisAbsorber(pos[sd][1], EdgeAbsorber(T(pos[sd][2]), T(w), T(κ))) for sd in sides]
end

"""Extra amplitude damping (ps⁻¹) of an absorber on a 2D grid, an `Nx × Ny` matrix."""
function absorber_profile(g::Grid2D{T}, ab::AxisAbsorber) where {T}
    a = ab.a
    ab.axis == 1 ? T[a.κ * gaussian(x, a.x0, a.w) for x in g.x, _ in g.y] :
    ab.axis == 2 ? T[a.κ * gaussian(y, a.x0, a.w) for _ in g.x, y in g.y] :
    throw(ArgumentError("axis must be 1 or 2"))
end

"""
    GaussianDefect2D(x0, y0, w, V0)

Real potential `V0 e^{−[(x − x0)² + (y − y0)²]/w²}` (`V0` in ps⁻¹, `w` in µm), centred at
`(x0, y0)` relative to the grid centre [`box_center`](@ref) (µm).
"""
struct GaussianDefect2D{T}
    x0::T
    y0::T
    w::T
    V0::T
end

"""Potential (ps⁻¹) of a 2D defect on the grid, an `Nx × Ny` matrix."""
function potential_profile(g::Grid2D{T}, d::GaussianDefect2D) where {T}
    X, Y = cartesian(g)
    T[d.V0 * exp(-((X[i] - d.x0)^2 + (Y[i] - d.y0)^2) / d.w^2) for i in CartesianIndices(X)]
end

"""
    make_setup(pol, grid::Grid2D; ωp, pump, defects=(), absorbers=(), wigner_shift=true, description="")

Assemble a 2D [`Setup`](@ref). `pump` is a [`VortexPump`](@ref) or an explicit `Nx × Ny`
matrix `F` (ps⁻¹ µm⁻¹); `defects` are [`GaussianDefect2D`](@ref)s and `absorbers`
[`AxisAbsorber`](@ref)s (e.g. from [`edge_absorbers`](@ref)). The damping is γ/2 plus the
absorbers. The Wigner shift is g/(dx dy).
"""
function make_setup(pol::Polariton{T}, grid::Grid2D{T}; ωp, pump, defects=(), absorbers=(),
    wigner_shift::Bool=true, description::AbstractString="") where {T}
    sz = spatial_size(grid)
    V = zeros(T, sz)
    for d in defects
        V .+= potential_profile(grid, d)
    end
    κ = fill(pol.γ / 2, sz)
    for a in absorbers
        κ .+= absorber_profile(grid, a)
    end
    F = pump isa AbstractArray ? Matrix{Complex{T}}(pump) : pump_profile(grid, pump)
    Setup{T}(pol, grid, T(ωp), V, κ, F, wigner_shift, pump, String(description))
end

# ---------------------------------------------------------------------------------------
# start-up: overshoot and relax to the working point
# ---------------------------------------------------------------------------------------

"""
    overshoot_envelope(; factor=3, τ=50)

Start-up envelope h(t) = 1 + (factor − 1) e^{−t/τ} (τ in ps) of the static pump, to pass to
`evolve`, `steady_state`, [`relax`](@ref) or `Stepper` as `envelope`. The pump starts at
`factor` times its working amplitude and relaxes back to it, which lands the fluid on the
upper branch of the bistability loop. This is the start-up boost of the 1D package
(`gildeoliveira2026_envelope`) with `A = factor − 1`. ddGPE's `to_turning_point` does the same
with a piecewise ramp (up to 3× the working amplitude, then back to 1); only the branch
reached matters, not the path.
"""
overshoot_envelope(; factor=3.0, τ=50.0) = (A=float(factor) - 1, τ=float(τ))

# ---------------------------------------------------------------------------------------
# explicit probe profiles (any dimension)
# ---------------------------------------------------------------------------------------

"""
    ArrayProbe(F, ω)

Weak monochromatic probe with an explicit profile: `F e^{−iωt}`, with `F` an array of the
grid's shape (ps⁻¹ µm^{−D/2}) and ω (ps⁻¹) in the frame rotating at the pump frequency. Pass
it, or a vector of them (one per batch member, along the trailing dimension), as `probe`
to `evolve` or `Stepper`.
"""
struct ArrayProbe{A<:AbstractArray,T}
    F::A
    ω::T
end

_probe_arrays(s, p::ArrayProbe, u0) = (p.F, p.ω)
function _probe_arrays(s, ps::AbstractVector{<:ArrayProbe}, u0)
    size(u0, ndims(u0)) == length(ps) && ndims(u0) == spatial_ndims(s.grid) + 1 ||
        throw(ArgumentError("one probe per batch member (trailing dimension of u0) is required"))
    stack(p.F for p in ps), [p.ω for p in ps]
end
