# Polar analysis of a Cartesian 2D field: sampling on rings and azimuthal decomposition.

"""
    PolarProjector(grid::Grid2D, rs; nθ, center=box_center(grid), upsample=1)

Precomputed bilinear interpolation of a field on `grid` onto the rings of radii `rs` (µm)
about `center` (box coordinates, µm), at the angles θ_j = 2π(j − 1)/nθ, j = 1…nθ. The default
`nθ` is the power of two ≥ 2π max(rs)/min(dx, dy), at least 16, so that the ring sampling is
no coarser than the grid. Apply it with [`ring_values`](@ref) and
[`azimuthal_modes`](@ref), repeatedly (e.g. on TWA samples) at the cost of 4 multiply–adds
per point. With `upsample = m > 1`, the field is first interpolated trigonometrically (FFT
zero-padding) onto the grid refined m times in x and y, and the bilinear interpolation
runs on that grid: its error falls by m², at the cost of two FFTs of the refined field per call.

**Accuracy.** Bilinear interpolation of a smooth field has an error bounded by
(h²/8)(|∂²ψ/∂x²| + |∂²ψ/∂y²|) + O(h²|∂²ψ/∂x∂y|), with h = dx/upsample, i.e. a relative error
≲ (q h)²/8 for a component of local wavevector q (q² ≈ |f″/f| + ℓ²/r² for f(r) e^{iℓθ}). On a
ring it shows up as (i) an error on ψ_ℓ(r) itself (mostly an attenuation) and (ii) leakage
into other ℓ′. On a square grid with the centre on a grid point, the interpolation commutes
with rotations by 90°, so the leakage only goes to ℓ′ ≡ ℓ (mod 4); the other components stay
at round-off (≲ 1e-15; with `upsample > 1`, at the level of the field's own periodicity
defect at the box edge). Measured for f(r) = (r/w)^|ℓ| e^{−r²/w²} with w/dx = 8, rings
r = 1…2w, |ℓ| ≤ 5 (test_twod.jl): error on ψ_ℓ 0.4 % (ℓ = 0) to 1.9 % (ℓ = 5) of max f and
leakage 0.08–0.4 % with `upsample = 1`; 0.03–0.13 % and ≤ 2e-4 with `upsample = 4`. Both scale
as h². The azimuthal transform itself is exact (an FFT of the ring samples).
"""
struct PolarProjector{T}
    rs::Vector{T}
    θ::Vector{T}
    center::NTuple{2,T}
    i00::Matrix{Int}            # linear indices of the 4 neighbours of each (r, θ) point
    i10::Matrix{Int}
    i01::Matrix{Int}
    i11::Matrix{Int}
    w00::Matrix{T}              # bilinear weights
    w10::Matrix{T}
    w01::Matrix{T}
    w11::Matrix{T}
    size::NTuple{2,Int}         # (Nx, Ny) of the grid
    upsample::Int
end

function PolarProjector(g::Grid2D{T}, rs; nθ::Integer=_default_ntheta(g, rs), center=box_center(g),
    upsample::Integer=1) where {T}
    rv = T.(collect(rs))
    θ = T[2π * (j - 1) / nθ for j in 1:nθ]
    Nr = length(rv)
    I = [zeros(Int, Nr, nθ) for _ in 1:4]
    W = [zeros(T, Nr, nθ) for _ in 1:4]
    m = Int(upsample)
    Nx, Ny, dx, dy = m * g.Nx, m * g.Ny, g.dx / m, g.dy / m         # (refined) interpolation grid
    Li = LinearIndices((Nx, Ny))
    for j in 1:nθ, i in 1:Nr
        # fractional 0-based grid coordinates of the point (x[1] = y[1] = 0)
        fx = (center[1] + rv[i] * cos(θ[j])) / dx
        fy = (center[2] + rv[i] * sin(θ[j])) / dy
        ix, iy = floor(Int, fx), floor(Int, fy)
        tx, ty = fx - ix, fy - iy
        a, b = mod(ix, Nx) + 1, mod(ix + 1, Nx) + 1       # periodic
        c, d = mod(iy, Ny) + 1, mod(iy + 1, Ny) + 1
        I[1][i, j], I[2][i, j], I[3][i, j], I[4][i, j] = Li[a, c], Li[b, c], Li[a, d], Li[b, d]
        W[1][i, j], W[2][i, j], W[3][i, j], W[4][i, j] = (1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty
    end
    PolarProjector{T}(rv, θ, (T(center[1]), T(center[2])), I..., W..., (g.Nx, g.Ny), m)
end

# trigonometric (FFT zero-padding) interpolation onto the grid refined m times in x and y;
# trailing dims are batch dims. The Nyquist bins of even N stay at −N/2.
function _fourier_upsample(ψ::AbstractArray, m::Integer)
    Nx, Ny = size(ψ, 1), size(ψ, 2)
    rest = size(ψ)[3:end]
    ψk = fft(ψ, (1, 2))
    out = zeros(complex(float(eltype(ψ))), m * Nx, m * Ny, rest...)
    jx(i, N) = mod(i <= cld(N, 2) ? i - 1 : i - 1 - N, m * N) + 1
    for iy in 1:Ny, ix in 1:Nx
        selectdim(selectdim(out, 1, jx(ix, Nx)), 1, jx(iy, Ny)) .= selectdim(selectdim(ψk, 1, ix), 1, iy)
    end
    ifft!(out, (1, 2))
    out .*= m^2
end
_default_ntheta(g, rs) = max(16, nextpow(2, ceil(Int, 2π * maximum(rs) / min(g.dx, g.dy))))

"""
    ring_values(P::PolarProjector, ψ)

Field `ψ` (`Nx × Ny`, or `Nx × Ny × B…` for a batch) interpolated on the rings: an
`Nr × nθ` array (`Nr × nθ × B…`), entry `[i, j]` at `(rs[i], θ[j])`.
"""
function ring_values(P::PolarProjector, ψ::AbstractArray)
    size(ψ)[1:2] == P.size || throw(DimensionMismatch("field of size $(size(ψ)) on a $(P.size) grid"))
    ψi = P.upsample == 1 ? ψ : _fourier_upsample(ψ, P.upsample)
    ψm = reshape(ψi, prod(size(ψi)[1:2]), :)
    out = similar(ψm, eltype(ψm), length(P.i00), size(ψm, 2))
    @inbounds for b in axes(ψm, 2), k in eachindex(P.i00)
        out[k, b] = P.w00[k] * ψm[P.i00[k], b] + P.w10[k] * ψm[P.i10[k], b] +
                    P.w01[k] * ψm[P.i01[k], b] + P.w11[k] * ψm[P.i11[k], b]
    end
    reshape(out, length(P.rs), length(P.θ), size(ψ)[3:end]...)
end

"""
    azimuthal_modes(P::PolarProjector, ψ)

Azimuthal components ψ_ℓ(r_i) = (1/nθ) Σ_j ψ(r_i, θ_j) e^{−iℓθ_j} of the field, so that
ψ(r, θ) = Σ_ℓ ψ_ℓ(r) e^{iℓθ}. Returns `(ℓ, modes)`: `ℓ` are the integers −nθ/2 … nθ/2 − 1 in
increasing order and `modes[i, n]` is ψ_{ℓ[n]}(rs[i]) (with trailing batch dimensions if ψ
has them). Invert with [`azimuthal_synthesis`](@ref).
"""
function azimuthal_modes(P::PolarProjector, ψ::AbstractArray)
    R = ring_values(P, ψ)
    nθ = length(P.θ)
    modes = fftshift(fft(R, 2), 2) ./ nθ
    ℓ = collect(-(nθ ÷ 2):(nθ - nθ ÷ 2 - 1))
    ℓ, modes
end

"""
    azimuthal_synthesis(P::PolarProjector, modes)

Ring samples Σ_ℓ ψ_ℓ(r_i) e^{iℓθ_j} from the output of [`azimuthal_modes`](@ref); it returns
`ring_values(P, ψ)` to round-off.
"""
azimuthal_synthesis(P::PolarProjector, modes::AbstractArray) = ifft(ifftshift(modes, 2), 2) .* length(P.θ)

"""
    azimuthal_mode(P::PolarProjector, ψ, ℓ)

Component ψ_ℓ(r) on the rings (a vector over `P.rs`) for a single integer `ℓ`, by direct
summation (no FFT).
"""
function azimuthal_mode(P::PolarProjector, ψ::AbstractMatrix, ℓ::Integer)
    R = ring_values(P, ψ)
    e = cis.(-ℓ .* P.θ) ./ length(P.θ)
    R * e
end
