# Radial (axisymmetric, per-m) mean field and Bogoliubov solver: src/radial.jl.
# Run alone with `julia --project test/test_radial.jl`.

using DrivenDissipativeNoise, Test, LinearAlgebra, Statistics


# Bessel J_m by the trapezoidal rule on the periodic integrand (exponentially accurate), and its zeros.
_besselj(m, x) = (n = 64 + 2ceil(Int, abs(x) + abs(m)); sum(cos(m * t - x * sin(t)) for t in (0:n-1) .* (2π / n)) / n)
function _besselzero(m, s)
    β = (s + m / 2 - 1 / 4) * π
    x = β - (4m^2 - 1) / (8β)                            # McMahon start
    for _ in 1:30
        x -= _besselj(m, x) / ((_besselj(m - 1, x) - _besselj(m + 1, x)) / 2)
    end
    x
end

@testset "radial solver" begin

    @testset "grid, Laplacian and homogeneous Bogoliubov limit" begin
        g = RadialGrid(10.0; dr=0.1)
        @test g.R ≈ (g.N + 0.5) * g.dr && g.r[1] ≈ g.dr / 2
        @test _besselzero(0, 1) ≈ 2.404825557695773 && _besselzero(4, 2) ≈ 11.064709488501185
        # Δ_ℓ is symmetric in the weight r δr (σ₃ pseudo-Hermiticity of the discrete operator)
        L = Matrix(radial_laplacian(g, 3))
        W = Diagonal(g.r)
        @test W * L ≈ (W * L)' rtol = 1e-14

        # uniform fluid in a disk (wall at R): eigenfrequencies at k = j_{ℓ,s}/R
        pol = Polariton(ħ=1.0, m=1.0, γ=0.0, g=1.0, ω0=0.0)   # healing units: ħ = m = gn = 1
        errs = Dict{Int,Float64}()
        for N in (200, 400)
            g = RadialGrid(50.0, N)
            rs = radial_setup(pol, g; C=0, δ0=1.0)
            for m in (0, 3)
                md = radial_eigen(radial_bogoliubov(rs, fill(1.0 + 0im, N), m))
                ε = [(_besselzero(m, s) / g.R)^2 / 2 for s in 1:6]
                ωa = sqrt.(ε .* (ε .+ 2))
                ω = sort(real.(md.ω[md.norm.>0]))[1:6]
                @test maximum(abs.(ω ./ ωa .- 1)) < (N == 200 ? 6e-4 : 1.5e-4)
                @test maximum(abs, imag.(md.ω)) < 1e-8 && all(md.norm[real.(md.ω).>1e-6] .> 0)
                N == 400 || (errs[m] = abs(ω[6] / ωa[6] - 1))
                N == 400 && @test errs[m] / abs(ω[6] / ωa[6] - 1) ≈ 4 rtol = 0.05    # second order in δr
            end
        end

        # driven-dissipative and gapped (δ0 ≠ gn): ω = −iγ/2 ± √((ε − δ0 + 2gn)² − (gn)²)
        polγ = Polariton(ħ=1.0, m=1.0, γ=0.2, g=1.0, ω0=0.0)
        g = RadialGrid(50.0, 400)
        rs = radial_setup(polγ, g; C=0, δ0=0.5)
        md = radial_eigen(radial_bogoliubov(rs, fill(1.0 + 0im, g.N), 2))
        @test all(imag.(md.ω) .≈ -0.1)
        ε = [(_besselzero(2, s) / g.R)^2 / 2 for s in 1:6]
        ωa = sqrt.((ε .+ 1.5) .^ 2 .- 1)
        @test sort(real.(md.ω[md.norm.>0]))[1:6] ≈ ωa rtol = 1e-4
    end

    @testset "stationary GPE: uniform pump, bistable upper branch" begin
        pol = Polariton(ħ=1.0, m=1.0, γ=0.2, g=1.0, ω0=0.0)
        δ0, F0 = 1.0, 0.3                         # δ0/γ = 5 > √3/2; F0 inside the bistable window [0.10, 0.39]
        g = RadialGrid(200.0; dr=0.2)
        rs = radial_setup(pol, g; C=0, δ0, F=F0, outer=:neumann)
        ψ = radial_steady_state(rs)
        @test norm(radial_residual(rs, ψ)) / norm(rs.F) < 1e-11
        n = abs2(ψ[end÷2])
        @test F0^2 ≈ n * ((δ0 - n)^2 + 0.1^2) rtol = 1e-8        # homogeneous intensity–density relation
        roots = filter(x -> abs(imag(x)) < 1e-9, eigvals([0 0 F0^2; 1 0 -(δ0^2 + 0.01); 0 1 2δ0]))
        @test n ≈ maximum(real, roots) rtol = 1e-8                  # upper branch
        @test maximum(abs.(abs2.(ψ) .- n)) < 1e-9                   # uniform (Neumann wall)
    end

    @testset "driven response: exact norm balance" begin
        # Σ 2πr δr κ (|u|² − |v|²) = Im Σ 2πr δr u* f holds to round-off for the discrete operator
        pol = Polariton(ħ=1.0, m=1.0, γ=0.2, g=1.0, ω0=0.0)
        g = RadialGrid(60.0; dr=0.1)
        F = [1.2 * tanh(r)^2 * exp(-(r / 30)^2) * cis(-0.3r) for r in g.r]
        rs = radial_setup(pol, g; C=2, δ0=1.0, F, absorber=RadialAbsorber(0.3, 45.0))
        ψ = radial_steady_state(rs)
        f = radial_box_probe(g; A=0.01, r_pr=20.0, d_pr=10.0, k=-0.5)
        w = 2π .* g.r .* g.dr
        for m in (-2, 2, 3), ω in (-0.3, 0.05, 0.4)
            x = radial_response(radial_bogoliubov(rs, ψ, m), f, ω)
            @test x.residual < 1e-12
            @test sum(w .* rs.κ .* (abs2.(x.u) .- abs2.(x.v))) ≈ imag(sum(w .* conj.(x.u) .* f)) rtol = 1e-9
        end
        # shift-invert eigenpairs agree with dense diagonalisation
        b = radial_bogoliubov(rs, ψ, 2)
        dense = radial_eigen(b)
        σ = 0.3 - 0.1im
        si = radial_eigs(b, σ; howmany=4)
        near = sort(dense.ω; by=z -> abs(z - σ))[1:4]
        @test si.ω ≈ near rtol = 1e-10
        @test maximum(si.residual) < 1e-10
        @test radial_eigs(radial_bogoliubov(rs, ψ, -2), -conj(si.ω[1]); howmany=1).ω[1] ≈ -conj(si.ω[1]) rtol = 1e-9  # particle–hole
    end

end
