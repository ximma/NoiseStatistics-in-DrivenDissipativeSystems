# Truncated-Wigner runs in 2D (any dimension), recorded through reduced observables.
#
# The noise is that of `model.jl`: √(κ/dV) ξ per cell, dV = dx dy, and the Wigner vacuum of
# `twa_batch` is ξ/√(2dV), so that ⟨|ψ|²⟩_W = 1/(2 dV) per cell in the vacuum, and
# [ψ(r), ψ†(r′)] = δ_{rr′}/dV on the grid.
#
# A full 2D moment matrix (Nx Ny)² is out of reach, so each batch of fields is mapped by a
# linear `Reduction` to a vector a = R ψ of n observables per trajectory. The moments of a,
# its normally ordered populations and g2 − 1 then follow from the 1D machinery of
# `correlations.jl`, with the commutator of the observables
#
#     [a_i, a_j†] = Σ_r R_{ir} R*_{jr} / dV = (R R† / dV)_{ij}.
#
# Reductions provided:
#   line cut at y0        a_x = ψ(x, y0)                    [a_x, a_x′†] = δ_{xx′}/(dx dy)
#   k_y = 0 mode          a_x = Σ_y ψ(x, y) dy/√Ly          [a_x, a_x′†] = δ_{xx′}/dx
#   azimuthal ring modes  a_{iℓ} = (1/nθ) Σ_j ψ(r_i, θ_j) e^{−iℓθ_j}, ψ(r_i, θ_j) the bilinear
#                         interpolation of `PolarProjector`: R from the interpolation weights.
# The k_y = 0 mode obeys the 1D equations of motion of a y-uniform state (for a field ψ₀ uniform
# in y, a₀ = √Ly ψ₀ and the 1D interaction constant is g/Ly), so its moments can be compared
# with 1D Bogoliubov/Lyapunov results.

using SparseArrays: sparse

"""
    Reduction(f, commutator; c0=nothing, axis=Float64[], label="")

Linear map from a batch of fields (`(spatial..., B)`) to the observables (`n × B`), with the
`n × n` commutator matrix `[a_i, a_j†]` (µm⁻ᴰ × units of the map). `c0` is set when the
commutator is `c0 · I` (cuts and k_y = 0 modes along x): `1/c0` is then the "dx" to pass to
[`momentum_commutators`](@ref) for windows on the observables. `axis` holds a coordinate per
observable (µm), e.g. x for cuts. Build one with [`line_cut`](@ref), [`ky0_mode`](@ref) or
[`ring_modes`](@ref), and pass it to `TWAAccumulator(s, red, window_pairs)`.
"""
struct Reduction{F,C}
    f::F
    commutator::C
    c0::Union{Nothing,Float64}
    axis::Vector{Float64}
    label::String
end
Reduction(f, commutator; c0=nothing, axis=Float64[], label::AbstractString="") =
    Reduction(f, commutator, c0 === nothing ? nothing : Float64(c0), Vector{Float64}(axis), String(label))
(red::Reduction)(X::AbstractArray) = red.f(X)
Base.length(red::Reduction) = size(red.commutator, 1)

"""
    line_cut(s::Setup2D; y0=0)

Observables a_x = ψ(x, y_j) along the grid row j nearest to `y0` (µm, relative to
[`box_center`](@ref)). Commutator δ_{xx′}/(dx dy) (µm⁻²).
"""
function line_cut(s::Setup2D; y0::Real=0.0)
    g = s.grid
    j = argmin(abs.(g.y .- (box_center(g)[2] + y0)))
    c0 = 1 / (g.dx * g.dy)
    Reduction(X -> X[:, j, :], Matrix{Float64}(c0 * I, g.Nx, g.Nx); c0, axis=g.x, label="line cut at y = $(g.y[j]) µm")
end

"""
    ky0_mode(s::Setup2D)

Observables a_x = Σ_y ψ(x, y) dy/√Ly (µm^{−1/2}), the k_y = 0 Fourier mode along y normalised
as a 1D field: [a_x, a_x′†] = (dy² Ny / Ly)/(dx dy) δ_{xx′} = δ_{xx′}/dx, as in 1D.
"""
function ky0_mode(s::Setup2D)
    g = s.grid
    c = g.dy / sqrt(g.Ly)
    Reduction(X -> dropdims(sum(X; dims=2); dims=2) .* c, Matrix{Float64}(I / g.dx, g.Nx, g.Nx); c0=1 / g.dx, axis=g.x,
        label="k_y = 0 mode")
end

"""
    ring_modes(s::Setup2D, P::PolarProjector, ℓs)

Observables a_{iℓ} = (1/nθ) Σ_j ψ(r_i, θ_j) e^{−iℓθ_j} for every ring r_i of `P` and every
winding ℓ in `ℓs` (index `i + (n − 1) Nr` for ℓ = ℓs[n]), with ψ(r_i, θ_j) the bilinear
interpolation of `P` (which must have `upsample = 1`). Writing a = R ψ with the sparse
interpolation-and-Fourier matrix R (each a_{iℓ} combines the four neighbours of each of the nθ
ring points), the commutator is R R†/(dx dy) (µm⁻²): it is not diagonal, since neighbouring
rings and windings share grid points; its diagonal is ≈ 0.7/(2π r_i dx) (measured for
r_i/dx = 4–16 on a square grid: the inverse area of the strip of cells the ring samples, times
the ≈ 2/3 norm of the bilinear footprint).
"""
function ring_modes(s::Setup2D, P::PolarProjector, ℓs)
    P.upsample == 1 || throw(ArgumentError("ring_modes needs a PolarProjector with upsample = 1"))
    P.size == spatial_size(s.grid) || throw(DimensionMismatch("projector built for another grid"))
    ℓv = collect(Int, ℓs)
    Nr, nθ, Nl = length(P.rs), length(P.θ), length(ℓv)
    I_, J_, V_ = Int[], Int[], ComplexF64[]
    for (n, ℓ) in enumerate(ℓv), j in 1:nθ, i in 1:Nr
        o = i + (n - 1) * Nr
        e = cis(-ℓ * P.θ[j]) / nθ
        for (idx, w) in ((P.i00, P.w00), (P.i10, P.w10), (P.i01, P.w01), (P.i11, P.w11))
            push!(I_, o); push!(J_, idx[i, j]); push!(V_, w[i, j] * e)
        end
    end
    Ng = prod(P.size)
    R = sparse(I_, J_, V_, Nr * Nl, Ng)
    C = Matrix(R * R') ./ cellvolume(s.grid)
    f = X -> R * reshape(X, Ng, :)
    Reduction(f, (C .+ C') ./ 2; axis=repeat(P.rs, Nl), label="azimuthal modes ℓ = $(ℓv) on $(Nr) rings")
end

"""
    commutators(red::Reduction, range=1:length(red))

`(c, c, C)` for [`populations`](@ref), [`g2m1`](@ref) and [`connected_G2`](@ref) of the
position-type moments of an accumulator built on `red` (`acc.position`, over the observables
`range`): `C = [a_i, a_j†]` and `c` its diagonal.
"""
function commutators(red::Reduction, range=1:length(red))
    C = red.commutator[range, range]
    c = real.(diag(C))
    (c, c, C)
end

"""
    momentum_commutators(red::Reduction, w1, w2)

[`momentum_commutators`](@ref) for windows on the observables of a cut-type reduction
(commutator c0·I): the 1D result with dx = 1/c0.
"""
function momentum_commutators(red::Reduction, w1::SpatialWindow, w2::SpatialWindow)
    red.c0 === nothing && throw(ArgumentError("momentum windows need a reduction with a diagonal commutator c0·I"))
    momentum_commutators(w1, w2, 1 / red.c0)
end

"""
    TWAAccumulator(s, red::Reduction, window_pairs=(); position=true, array=identity, T=Float64)

Online moments of the observables a = `red(ψ)` of each trajectory (any dimension): all n
observables (`position=true`), a range of them, or none (`false`), and the windowed transforms
of each `(w1, w2)` pair of [`SpatialWindow`](@ref)s applied along the observables. Use it with
[`twa_run!`](@ref), and [`commutators`](@ref) / `momentum_commutators(red, w1, w2)` for the
normal ordering.
"""
TWAAccumulator(s::Setup, red::Reduction, window_pairs=(); kw...) = _reduced_accumulator(red, window_pairs; kw...)
TWAAccumulator(s::Setup1D, red::Reduction, window_pairs=(); kw...) = _reduced_accumulator(red, window_pairs; kw...)
function _reduced_accumulator(red::Reduction, window_pairs; position=true, array=identity, T::Type=Float64)
    n = length(red)
    prange = position === true ? (1:n) : position === false ? nothing : position
    pos = prange === nothing ? nothing : Moments(length(prange), length(prange); array, T)
    mom = [Moments(length(a), length(b); array, T) for (a, b) in window_pairs]
    TWAAccumulator(pos, mom, [(a, b) for (a, b) in window_pairs], prange, Ref(0), Ref(0), red)
end
