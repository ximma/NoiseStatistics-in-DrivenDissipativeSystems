# Two-dimensional periodic grid and the dimension-generic grid accessors.
#
# In 2D the field ψ is in µm⁻¹ (|ψ|² is an areal density, µm⁻²), the pump F in ps⁻¹ µm⁻¹
# and the interaction constant g in µm² ps⁻¹ (energy ħ g n). All other units are as in 1D.

"""
    Grid2D(L, N)
    Grid2D((Lx, Ly), (Nx, Ny))

Periodic 2D grid of size `Lx × Ly` (µm) with `Nx × Ny` points, in the conventions of
GeneralizedGrossPitaevskii.jl (`direct_grid`, `reciprocal_grid`):
`x = 0, dx, …, Lx − dx` with `dx = Lx/Nx` (and likewise in y), and `kx`, `ky` in FFT order.
Arrays on the grid are laid out `(Nx, Ny)`, with x along dimension 1: `A[i, j]` is the value at
`(x[i], y[j])`. The FFT period is `Nx dx = Lx`.

Pumps, potentials and the polar coordinates of [`polar`](@ref) are centred on the grid
point [`box_center`](@ref) `(x[Nx÷2+1], y[Ny÷2+1])`: the box centre `(Lx/2, Ly/2)` for even
`Nx`, `Ny`, half a cell below it for odd ones. With odd `N` on a square grid, the offsets from
this centre are symmetric, so that rotations by 90° map the grid onto itself without wrapping
around the periodic edges.
"""
struct Grid2D{T<:AbstractFloat} <: AbstractGrid{T,2}
    Lx::T
    Ly::T
    Nx::Int
    Ny::Int
    dx::T
    dy::T
    x::Vector{T}
    y::Vector{T}
    kx::Vector{T}
    ky::Vector{T}
end
function Grid2D(L::Tuple{Real,Real}, N::Tuple{Integer,Integer})
    T = float(promote_type(typeof.(L)...))
    Lx, Ly = T(L[1]), T(L[2])
    Nx, Ny = Int(N[1]), Int(N[2])
    Grid2D{T}(Lx, Ly, Nx, Ny, Lx / Nx, Ly / Ny,
        collect(GeneralizedGrossPitaevskii.direct_grid(Lx, Nx)), collect(GeneralizedGrossPitaevskii.direct_grid(Ly, Ny)),
        collect(GeneralizedGrossPitaevskii.reciprocal_grid(Lx, Nx)), collect(GeneralizedGrossPitaevskii.reciprocal_grid(Ly, Ny)))
end
Grid2D(L::Real, N::Integer) = Grid2D((L, L), (N, N))
Base.show(io::IO, g::Grid2D) =
    print(io, "Grid2D(Lx=$(g.Lx) µm, Ly=$(g.Ly) µm, Nx=$(g.Nx), Ny=$(g.Ny), dx=$(g.dx) µm, dy=$(g.dy) µm)")

"""Number of spatial dimensions `D` of a grid."""
spatial_ndims(::AbstractGrid{T,D}) where {T,D} = D

"""Box lengths (µm), a `D`-tuple: the `lengths` argument of `GrossPitaevskiiProblem`."""
lengths(g::Grid) = (g.L,)
lengths(g::Grid2D) = (g.Lx, g.Ly)

"""Shape of a field on the grid: `(N,)` in 1D, `(Nx, Ny)` in 2D."""
spatial_size(g::Grid) = (g.N,)
spatial_size(g::Grid2D) = (g.Nx, g.Ny)

"""Grid spacings (µm), a `D`-tuple."""
spacings(g::Grid) = (g.dx,)
spacings(g::Grid2D) = (g.dx, g.dy)

"""
    cellvolume(g)

Volume of one grid cell: `dx` (µm) in 1D, exactly (so that 1D results stay bit-identical),
and `dx dy` (µm²) in 2D. It sets the white-noise normalisation √(κ/cellvolume) and the
Wigner shift g/cellvolume.
"""
cellvolume(g::Grid) = g.dx
cellvolume(g::Grid2D) = g.dx * g.dy

"""Coordinate axes (µm), a `D`-tuple of vectors."""
coordinates(g::Grid) = (g.x,)
coordinates(g::Grid2D) = (g.x, g.y)

"""Wavevector axes (µm⁻¹, FFT order), a `D`-tuple of vectors."""
wavevectors(g::Grid) = (g.k,)
wavevectors(g::Grid2D) = (g.kx, g.ky)

"""
    k2grid(g)

|k|² (µm⁻²) on the FFT grid, an array of `spatial_size(g)`: `k.^2` in 1D and
`kx² + ky²` (an `Nx × Ny` matrix) in 2D.
"""
k2grid(g::Grid) = g.k .^ 2
k2grid(g::Grid2D) = g.kx .^ 2 .+ transpose(g.ky) .^ 2

"""
Centre of the grid (box coordinates, µm): the grid point `(x[Nx÷2+1], y[Ny÷2+1])`, i.e.
`(Lx/2, Ly/2)` for even `Nx`, `Ny` and `(Lx/2 − dx/2, Ly/2 − dy/2)` for odd ones.
"""
box_center(g::Grid2D) = (g.x[g.Nx÷2+1], g.y[g.Ny÷2+1])

"""
    cartesian(g; center=box_center(g))

Coordinates relative to `center` (µm): two `Nx × Ny` matrices `(X, Y)`, `X[i, j] = x[i] − x_c`.
"""
function cartesian(g::Grid2D; center=box_center(g))
    X = [x - center[1] for x in g.x, _ in g.y]
    Y = [y - center[2] for _ in g.x, y in g.y]
    X, Y
end

"""
    polar(g; center=box_center(g))

Polar coordinates about `center`: two `Nx × Ny` matrices `(r, θ)` with r in µm and
θ = atan2(y − y_c, x − x_c) ∈ (−π, π].
"""
function polar(g::Grid2D; center=box_center(g))
    X, Y = cartesian(g; center)
    hypot.(X, Y), atan.(Y, X)
end
