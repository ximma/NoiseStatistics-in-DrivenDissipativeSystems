# TWA in 2D through reduced observables (src/twa2d.jl). Runs on
# its own (`julia --project test/test_twa2d.jl`) or from runtests.jl.
using DrivenDissipativeNoise, Test, Statistics, LinearAlgebra, Random
const DDN_twa2d = DrivenDissipativeNoise
const _SLOW_TWA2D = get(ENV, "SLOW", "false") == "true"

@testset "2D TWA (reduced observables)" begin
    # discrete-time vacuum of the splitting: ⟨|ψ|²⟩_W = (c/2)·κdt/(1 − e^{−κdt}) per mode of commutator c
    vacfac(κ, dt) = (κ * dt) / (1 - exp(-κ * dt))

    @testset "reductions: maps and commutators" begin
        pol = Polariton()
        g = Grid2D((12.0, 6.0), (24, 8))
        s = make_setup(pol, g; ωp=pol.ω0, pump=zeros(ComplexF64, 24, 8))
        X = randn(Xoshiro(1), ComplexF64, 24, 8, 3)
        lc = line_cut(s; y0=1.0)
        j = argmin(abs.(g.y .- (box_center(g)[2] + 1.0)))
        @test lc(X) == X[:, j, :] && lc.c0 == 1 / cellvolume(g) && commutators(lc)[3] == lc.c0 * I
        k0 = ky0_mode(s)
        @test k0(X) ≈ dropdims(sum(X; dims=2); dims=2) .* (g.dy / sqrt(g.Ly)) && commutators(k0)[1] ≈ fill(1 / g.dx, 24)
        P = PolarProjector(g, [1.0, 1.7, 2.5]; nθ=32)
        rm = ring_modes(s, P, -1:2)
        @test length(rm) == 12
        # a_{iℓ} = ψ_ℓ(r_i) of azimuthal_modes
        ls, modes = azimuthal_modes(P, X)
        @test rm(X) ≈ reshape(modes[:, indexin(-1:2, ls), :], 12, 3) rtol = 1e-12
        # commutator = R R†/dV, from the explicit matrix of the map
        R = reduce(hcat, (rm(reshape(Matrix{ComplexF64}(I, 24 * 8, 24 * 8)[:, n], 24, 8, 1)) for n in 1:24*8))
        @test commutators(rm)[3] ≈ R * R' ./ cellvolume(g) rtol = 1e-12
        @test_throws ArgumentError ring_modes(s, PolarProjector(g, [1.0]; upsample=2), 0:1)
        acc = TWAAccumulator(s, lc)
        @test_throws ArgumentError twa_run!(TWAAccumulator(burkhard2026(; N=32, L=20.0)), s, zeros(ComplexF64, 24, 8); ntraj=1)
        DDN_twa2d.update!(acc, X)
        @test acc.position.n == 3 && acc.position.μa ≈ vec(mean(abs2.(X[:, j, :]); dims=2))
    end

    @testset "vacuum: 1/(2dV) per cell, normally ordered n and G2 − n n vanish" begin
        p0 = Polariton(; g=0.0)
        g = Grid2D((16.0, 8.0), (16, 16))                     # dx = 1, dy = 0.5 µm
        s = make_setup(p0, g; ωp=p0.ω0 + 0.5, pump=zeros(ComplexF64, 16, 16))
        κ, dt = p0.γ / 2, 0.1
        pr = TWAProtocol(; T=20.0, dt, initial=:vacuum, nsamples=4, Δt_sample=20.0)
        P = PolarProjector(g, [2.0, 3.0, 4.5]; nθ=32)
        for red in (line_cut(s), ky0_mode(s), ring_modes(s, P, (-1, 0, 2)))
            acc = TWAAccumulator(s, red)
            twa_run!(acc, s, zeros(ComplexF64, 16, 16); ntraj=400, batch=200, protocol=pr, rng=Xoshiro(3))
            cm = commutators(red)
            nW = Array(acc.position.μa)
            # ⟨|a|²⟩_W = c/2 (× the discrete-time factor), to the statistical error (√2 c/2/√n per mode)
            @test mean(nW ./ (cm[1] ./ 2 .* vacfac(κ, dt))) ≈ 1 atol = 3 * sqrt(2 / (acc.position.n * length(red)))
            # normally ordered population and connected G2 vanish (ratio to the statistical scale)
            n_no = populations(acc.position, cm)[1] .- cm[1] ./ 2 .* (vacfac(κ, dt) - 1)
            @test maximum(abs.(n_no) ./ (cm[1] ./ sqrt(acc.position.n))) < 5
            G2c = connected_G2(acc.position, cm)
            @test maximum(abs, G2c) / (maximum(cm[1])^2 / sqrt(acc.position.n)) < 6
        end
    end

    @testset "coherent state (g = 0, pumped): normally ordered g2 − 1 = 0" begin
        # linear cavity: the Wigner state is the coherent state ψ0 plus vacuum noise, stationary
        # from the start; n = |F|²/(δ0² + γ²/4) = 54 µm⁻² ≫ 1/(2dV) = 0.5 µm⁻²
        p0 = Polariton(; g=0.0)
        g = Grid2D((16.0, 8.0), (16, 8))
        s = make_setup(p0, g; ωp=p0.ω0 + 0.02, pump=fill(0.3 + 0im, 16, 8), wigner_shift=false)
        ψ0 = relax(s; dt=0.1, T_max=2000.0, tol=1e-11).ψ
        red = line_cut(s)
        acc = TWAAccumulator(s, red)
        twa_run!(acc, s, ψ0; ntraj=400, batch=200, protocol=TWAProtocol(; T=10.0, dt=0.1, initial=:vacuum, nsamples=5, Δt_sample=30.0),
            rng=Xoshiro(4))
        cm = commutators(red)
        n = populations(acc.position, cm)[1]
        nW = acc.position.n
        # ⟨|a|²⟩_W − c/2 = |α|² ± √(2|α|² c)/√n
        @test maximum(abs.(n .- abs2.(ψ0[:, 1])) ./ sqrt.(2abs2.(ψ0[:, 1]) .* cm[1] ./ nW)) < 4.5
        # g2 − 1 = 0 for every pair: statistical scale √2 c/(|α|²√n) (the 4|α|²c/4… cross term dominates)
        g2 = g2m1(acc.position, cm)
        σ = sqrt(2) * cm[1][1] / (abs2(ψ0[1]) * sqrt(nW))
        @test maximum(abs, g2) < 5σ && abs(mean(g2)) < 5σ / 4
    end

    # g n ≈ 0.1 ps⁻¹ for any g2 (F0 ∝ 1/√g2): all Bogoliubov modes decay at γ/2
    function ky0_vs_lyapunov(; dt, ntraj, seed, g2=1.25e-3)
        p2 = Polariton(; g=g2)                                # D = 1.96 µm²/ps, γ = 0.0714 ps⁻¹
        Nx, Ny, Lx, Ly = 48, 4, 72.0, 4.0                     # dx = 1.5, dy = 1 µm
        g = Grid2D((Lx, Ly), (Nx, Ny))
        δ0, F0 = -0.02, 0.546 * sqrt(5e-3 / g2)
        s = make_setup(p2, g; ωp=p2.ω0 + δ0, pump=fill(complex(F0), Nx, Ny))
        ψ0 = relax(s; dt, T_max=3000.0, tol=1e-12).ψ
        g1 = Grid(Lx, Nx)
        p1 = Polariton(; g=g2 / Ly)
        s1 = make_setup(p1, g1; ωp=p1.ω0 + δ0, pump=fill(complex(F0 * sqrt(Ly)), Nx), wigner_shift=false)
        ψ1 = relax(s1; dt=0.01, T_max=3000.0, tol=1e-12).ψ
        fl = Fluctuations(s1, ψ1, stationary_covariance(s1, ψ1))
        w = SpatialWindow(ones(Nx), 1)
        Fw = window_matrix(w, Nx, g1.dx)
        nk = real.(diag(conj(Fw) * fl.N * transpose(Fw)))      # normally ordered ⟨δa_k† δa_k⟩ (Nx/dx × occupation)
        red = ky0_mode(s)
        acc = TWAAccumulator(s, red, [(w, w)]; position=false)
        twa_run!(acc, s, ψ0; ntraj, batch=400, protocol=TWAProtocol(; T=150.0, dt, nsamples=10, Δt_sample=30.0),
            rng=Xoshiro(seed))
        m = acc.momentum[1]
        nT = populations(m, momentum_commutators(red, w, w))[1]
        se = sqrt.(diag(Array(m.M2)) ./ m.n ./ m.n)              # samples 30 ps ≈ 1/γ apart: nearly independent
        (; nT, nk, se, ψ0, ψ1, Ly, uniform=maximum(abs, ψ0 .- ψ0[1]))
    end

    # Homogeneous pumped 2D fluid: the k_y = 0 mode a(x) = Σ_y ψ dy/√Ly obeys the 1D equations with
    # g1 = g/Ly and pump √Ly F. The TWA vacuum noise adds back the Wigner term g/dV of
    # g(|ψ|² − 1/dV) (docs/methods.md, §6.3), so the TWA ensemble is described by the linear
    # theory of the plain GPE (no shift), here the 1D Lyapunov covariance of that problem.
    # The TWA lies above linear theory for two reasons, both computed without adjusted parameter
    # and confirmed with 2.6e5 samples:
    # - the interaction between fluctuations, ∝ g/dV at fixed g n: 0.0030 on the lowest mode at g = 1.25e-3 µm²/ps;
    # - the time step, ∝ dt and independent of g: 0.0024–0.0030 for every mode at dt = 0.05.
    # Both are below the statistical error of this test (≈ 0.01 for each mode).
    @testset "homogeneous 2D fluid: k_y = 0 occupations = 1D Lyapunov" begin
        r = ky0_vs_lyapunov(; dt=0.05, ntraj=400, seed=5)
        @test r.uniform < 1e-12
        # condensate (k = 0): the plain-GPE density, not the deterministic Wigner-shifted one (0.5 % higher)
        nc_plain, nc_shift = abs2(sum(r.ψ1)), abs2(sum(r.ψ0[:, 1]) * sqrt(r.Ly))
        @test abs(r.nT[1] - nc_plain) < 5r.se[1] && abs(r.nT[1] - nc_shift) > 20r.se[1]
        z = (r.nT[2:end] .- r.nk[2:end]) ./ r.se[2:end]          # k ≠ 0
        @test maximum(abs, z) < 4.5 && abs(mean(z)) < 1.0
        @test all(r.nk[2:3] .> 5r.se[2:3])                         # the lowest occupations are resolved
    end
    _SLOW_TWA2D && @testset "homogeneous 2D fluid at dt = 0.025, 2.4e4 samples" begin
        r = ky0_vs_lyapunov(; dt=0.025, ntraj=2400, seed=9)
        z = (r.nT[2:end] .- r.nk[2:end]) ./ r.se[2:end]
        @test maximum(abs, z) < 4.5 && abs(mean(z)) < 0.8
        @test all(r.nk[2:5] .> 5r.se[2:5])
    end
end
