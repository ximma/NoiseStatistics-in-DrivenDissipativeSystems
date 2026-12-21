# 2D core, lower-polariton model. Runs on its own
# (`julia --project test/test_twod.jl`) or from runtests.jl. Longer checks need SLOW=true.
using DrivenDissipativeNoise, Test, FFTW, Statistics, LinearAlgebra, Random
const _SLOW2D = get(ENV, "SLOW", "false") == "true"

# rotation by +90° about the grid point c = N/2 + 1 of a periodic N × N array:
# A_rot(X, Y) = A(R⁻¹(X, Y)) = A(Y, −X)
rot90c(A) = (N = size(A, 1); c = N ÷ 2 + 1; [A[mod1(j, N), mod1(2c - i, N)] for i in 1:N, j in 1:N])
relerr(a, b) = maximum(abs, a .- b) / maximum(abs, b)

@testset "2D core (LP model)" begin
    pol = Polariton()

    @testset "grids and accessors" begin
        g1 = Grid(100.0, 256)
        @test g1 isa AbstractGrid{Float64,1} && cellvolume(g1) === g1.dx && lengths(g1) == (100.0,)
        @test spatial_size(g1) == (256,) && k2grid(g1) == g1.k .^ 2
        g = Grid2D((40.0, 20.0), (32, 16))
        @test g isa AbstractGrid{Float64,2} && spatial_size(g) == (32, 16) && lengths(g) == (40.0, 20.0)
        @test cellvolume(g) == (40 / 32) * (20 / 16) && g.x[2] == 40 / 32 && g.y[end] == 20 - 20 / 16
        @test g.kx == fftfreq(32, 2π * 32 / 40) && g.ky == fftfreq(16, 2π * 16 / 20)
        @test k2grid(g)[3, 5] == g.kx[3]^2 + g.ky[5]^2
        r, θ = polar(g)
        @test r[17, 9] == 0 && θ[20, 9] == 0 && θ[17, 12] ≈ π / 2 && θ[10, 9] ≈ π
        # a 2D setup has the grid's shape; the intrinsically 1D methods refuse it
        s = make_setup(pol, Grid2D(16.0, 8); ωp=pol.ω0 + 0.1, pump=fill(0.1 + 0im, 8, 8))
        @test s isa Setup2D && s isa Setup{Float64} && size(s.V) == (8, 8) && !(s isa Setup1D)
        @test burkhard2026(; N=64, L=50.0) isa Setup1D
        ψ = zeros(ComplexF64, 8, 8)
        for f in (() -> bogoliubov_matrix(s, ψ), () -> NoiseModel(s), () -> local_fluid(s, ψ, 0, 1),
            () -> profiles(s, ψ), () -> exact_pump(s, ψ), () -> TWAAccumulator(s))
            @test_throws MethodError f()
        end
    end

    @testset "(a) y-uniform 2D run = 1D run" begin
        s1 = burkhard2026(; N=256, L=100.0)
        Ny = 8
        g2 = Grid2D((100.0, Float64(Ny)), (256, Ny))            # dy = 1 µm: same Wigner shift g/dV as in 1D
        ext(a) = repeat(a, 1, Ny)
        s2 = Setup{Float64}(s1.pol, g2, s1.ωp, ext(s1.V), ext(s1.κ), ext(s1.F), true, nothing, "y-uniform")
        env = (A=2.0, τ=5.0)
        ψ1 = steady_state(s1; T=30.0, dt=0.005, envelope=env)
        ψ2 = steady_state(s2; T=30.0, dt=0.005, envelope=env)
        @test relerr(ψ2, ext(ψ1)) < 1e-11
        # probes: a 1D Gaussian probe and the same profile, uniform in y, as an ArrayProbe
        pr = burkhard2026_probe(s1, 0.3, 0.2; x0=50.0)
        _, a = evolve(s1, ψ1, (0.0, 5.0); dt=0.005, probe=pr)
        _, b = evolve(s2, ψ2, (0.0, 5.0); dt=0.005, probe=ArrayProbe(ext(probe_profile(s1.grid, pr)), pr.ω))
        @test relerr(b[:, :, end], ext(a[:, end])) < 1e-11
        # batched 2D probes (trailing dim) = independent runs
        prs = [ArrayProbe(ext(probe_profile(s1.grid, p)), p.ω) for p in (pr, burkhard2026_probe(s1, 0.35, 0.4; x0=50.0))]
        _, c = evolve(s2, stack((ψ2, ψ2)), (0.0, 5.0); dt=0.005, probe=prs)
        _, d = evolve(s2, ψ2, (0.0, 5.0); dt=0.005, probe=prs[2])
        @test relerr(c[:, :, 1, end], b[:, :, end]) < 1e-13 && relerr(c[:, :, 2, end], d[:, :, end]) < 1e-13
    end

    @testset "(b) homogeneous steady state on both branches of the bistability loop" begin
        g = Grid2D(16.0, 8)
        δ0 = 0.4 / pol.ħ
        s0 = make_setup(pol, g; ωp=pol.ω0 + δ0, pump=zeros(ComplexF64, 8, 8))
        δ = detuning_at_k(s0, 0.0)
        @test δ == detuning0(s0) + pol.g / (g.dx * g.dy)          # Wigner shift g/(dx dy)
        nl, nu = turning_points(pol, δ)
        F = (sqrt(pump_intensity(pol, δ, nl)) + sqrt(pump_intensity(pol, δ, nu))) / 2
        s = remake(s0; F=fill(complex(F), 8, 8))
        lower = steady_state(s; T=800.0, dt=0.005)
        upper = steady_state(s; T=800.0, dt=0.005, envelope=overshoot_envelope(; factor=3, τ=20.0))
        for (ψ, onbranch) in ((lower, n -> n < nl), (upper, n -> n > nu))
            n = mean(abs2, ψ)
            @test onbranch(n) && std(abs2.(ψ)) / n < 1e-12
            @test pump_intensity(pol, δ, n) ≈ F^2 rtol = 1e-5            # O((δ dt)²) splitting error
        end
        @test mean(abs2, upper) > 3mean(abs2, lower)
    end

    @testset "(c) rotating the pump by 90° rotates the state" begin
        N = 48
        g = Grid2D(48.0, N)
        pp = VortexPump(; F0=0.6, C=2, r_p=2.0, envelope=GaussianEnvelope(12.0))
        # generic, asymmetric geometry: rotate all arrays and compare
        sA = make_setup(pol, g; ωp=pol.ω0 + 0.3, pump=pp, defects=(GaussianDefect2D(5.0, 3.0, 2.0, 0.5),),
            absorbers=edge_absorbers(g; w=4.0, κ=1.0, sides=(:xmin, :ymax)))
        sB = remake(sA; F=rot90c(sA.F), V=rot90c(sA.V), κ=rot90c(sA.κ))
        ψA = steady_state(sA; T=100.0, dt=0.02)
        ψB = steady_state(sB; T=100.0, dt=0.02)
        @test relerr(ψB, rot90c(ψA)) < 1e-12
        # C-fold vortex pump: F(R⁻¹x) = e^{−iCπ/2} F(x), so ψ(R⁻¹x) = e^{−iCπ/2} ψ(x). Odd N: the
        # offsets from the centre are symmetric, so the rotation does not wrap around the edges.
        gC = Grid2D(47.0, 47)
        sC = make_setup(pol, gC; ωp=pol.ω0 + 0.3, pump=pp)
        @test relerr(rot90c(sC.F), cis(-pp.C * π / 2) .* sC.F) < 1e-14
        ψC = steady_state(sC; T=100.0, dt=0.02)
        @test relerr(rot90c(ψC), cis(-pp.C * π / 2) .* ψC) < 1e-12
        @test abs(ψC[24, 24]) < 1e-12 * maximum(abs, ψC)                        # vortex core
    end

    @testset "(d) weak plane-wave probe: Bogoliubov ω(|k|) in all directions" begin
        # homogeneous fluid at rest, gn > δ (monostable, real Bogoliubov frequencies)
        δ0, gn = 0.03, 0.15
        g = Grid2D(64.0, 32)
        s0 = make_setup(pol, g; ωp=pol.ω0 + δ0, pump=zeros(ComplexF64, 32, 32))
        δ = detuning_at_k(s0, 0.0)
        F = sqrt(pump_intensity(pol, δ, gn / pol.g))
        s = remake(s0; F=fill(complex(F), 32, 32))
        # uniform fixed point of the scheme, on a 2 × 2 grid with the same cell volume
        g2 = Grid2D((2g.dx, 2g.dy), (2, 2))
        s2 = make_setup(pol, g2; ωp=s.ωp, pump=fill(complex(F), 2, 2))
        ψ0 = steady_state(s2; T=1500.0, dt=0.01)[1]
        ψss = fill(ψ0, 32, 32)
        @test stationarity(s, ψss; t=1.0, dt=0.01) < 1e-13
        n = abs2(ψ0)
        f = LocalFluid(n, 0.0, δ, 0.0, pol)                   # the 1D LDA formulas, at |k|
        # A pulsed plane-wave probe ε e^{ik·r} at t = 0; the projection of δψ(t) on e^{ik·r} rings
        # at the two Bogoliubov frequencies ω±(k) − iγ/2, extracted by matrix pencil. GGP's
        # potential half-step uses |ψ|² from the start of the sub-step while the pump and κ change
        # it, so these frequencies carry a first-order error (≈ 4.5e-5 ps⁻¹ at dt = 0.01, see
        # model.jl), whereas the stationary state converges as dt²; a Richardson extrapolation
        # in dt removes it.
        Δt, nt = 0.25, 240
        ringdown_ω(e, dt) = begin
            _, ψ = evolve(s, ψss .+ 1e-6abs(ψ0) .* e, (0.0, nt * Δt); dt, nsaves=nt)
            c = [sum(conj.(e) .* (ψ[:, :, j] .- ψss)) / length(e) for j in 1:nt]
            sort(DrivenDissipativeNoise.matrix_pencil(c, Δt; nmodes=2)[1]; by=real)
        end
        ωx = nothing
        for m in ((3, 0), (0, 3), (2, 2), (4, 1))
            k = (m[1] * 2π / g.Lx, m[2] * 2π / g.Ly)
            e = plane_wave(g, 1.0, k)
            ω1, ω2 = ringdown_ω(e, 0.01), ringdown_ω(e, 0.005)
            kk = hypot(k...)
            ana = [lda_omega(f, kk, -1), lda_omega(f, kk, +1)] .- im * pol.γ / 2
            @test maximum(abs, ω1 .- ana) < 1e-4                         # first order in dt
            @test maximum(abs, (2 .* ω2 .- ω1) .- ana) < 1e-7             # extrapolated to dt → 0
            m == (3, 0) && (ωx = ω1)
            m == (0, 3) && @test maximum(abs, ω1 .- ωx) < 1e-10           # x and y: same to round-off
        end
    end

    @testset "(e) Strang splitting: steady-state error ∝ dt²" begin
        p1 = Polariton(; γ=1.0)                               # fast relaxation: converged in 50 ps
        g = Grid2D(32.0, 32)
        pp = VortexPump(; F0=1.5, C=1, r_p=2.0, envelope=GaussianEnvelope(8.0), p=-0.3)
        s = make_setup(p1, g; ωp=p1.ω0 + 0.5, pump=pp, absorbers=edge_absorbers(g; w=3.0, κ=1.0))
        ψs = [steady_state(s; T=50.0, dt) for dt in (0.04, 0.02, 0.01)]
        @test stationarity(s, ψs[3]; t=1.0, dt=0.01) < 1e-10
        e1, e2 = relerr(ψs[1], ψs[2]), relerr(ψs[2], ψs[3])
        @test 3.8 < e1 / e2 < 4.2 && e2 < 1e-3
    end

    @testset "(f) azimuthal decomposition of e^{iℓθ} f(r)" begin
        g = Grid2D(64.0, 128)                                 # dx = 0.5 µm
        r, θ = polar(g)
        w = 4.0                                               # w/dx = 8
        # tolerances: error on ψ_ℓ and leakage, for bilinear on the grid (upsample = 1) and on the
        # grid refined 4× by Fourier interpolation; both scale as (dx/upsample)²
        tol = Dict(1 => (2.5e-2, 5e-3), 4 => (1.5e-3, 3e-4))
        for up in (1, 2, 4)
            P = PolarProjector(g, 1.0:0.5:8.0; upsample=up)
            for ℓ in (0, 1, 2, -3, 5)
                fr(ρ) = (ρ / w)^abs(ℓ) * exp(-ρ^2 / w^2)
                ψ = fr.(r) .* cis.(ℓ .* θ)
                ls, modes = azimuthal_modes(P, ψ)
                iℓ = findfirst(==(ℓ), ls)
                ref = fr.(P.rs)
                err = maximum(abs, modes[:, iℓ] .- ref) / maximum(ref)
                leak = maximum(abs, modes[:, setdiff(eachindex(ls), iℓ)]) / maximum(ref)
                if haskey(tol, up)
                    @test err < tol[up][1] && leak < tol[up][2]
                else                                                           # h² scaling
                    P1 = PolarProjector(g, 1.0:0.5:8.0)
                    err1 = maximum(abs, azimuthal_mode(P1, ψ, ℓ) .- ref) / maximum(ref)
                    @test 3.5 < err1 / err < 4.5
                end
                others = [n for n in eachindex(ls) if mod(ls[n] - ℓ, 4) != 0]          # C4 grid: ℓ′ ≡ ℓ mod 4 only
                @test maximum(abs, modes[:, others]) / maximum(ref) < 1e-13
                @test azimuthal_mode(P, ψ, ℓ) ≈ modes[:, iℓ] rtol = 1e-12
                @test maximum(abs, azimuthal_synthesis(P, modes) .- ring_values(P, ψ)) < 1e-14
                ℓ == 1 && @test azimuthal_modes(P, stack((ψ, 2ψ)))[2][:, :, 2] ≈ 2modes rtol = 1e-13   # batch
            end
        end
    end

    @testset "geometry builders" begin
        g = Grid2D(64.0, 64)
        r, θ = polar(g)
        @test DrivenDissipativeNoise.erf_(1.0) ≈ 0.8427007929497149 rtol = 1e-14
        @test DrivenDissipativeNoise.erf_(3.0) ≈ 0.9999779095030014 rtol = 1e-14
        @test TopHatEnvelope(5.0)(4.9) == 1 && TopHatEnvelope(5.0)(5.1) == 0 && TopHatEnvelope(5.0; edge=1.0)(5.0) ≈ 0.5
        pp = VortexPump(; F0=2.0, C=-3, r_p=4.0, envelope=GaussianEnvelope(10.0), p=-0.2)
        F = pump_profile(g, pp)
        i = (33 + 6, 33 + 8)                                   # (X, Y) = (6, 8): r = 10
        @test F[i...] ≈ 2tanh(10 / 4)^3 * exp(-1) * cis(-3atan(8, 6) - 0.2 * 10)
        Fl = pump_profile(g, VortexPump(; F0=1.0, C=1, r_p=2.0, envelope=TopHatEnvelope(20.0), kc=1.0))
        @test all(abs.(fft(Fl))[k2grid(g) .>= 1.0] .< 1e-12)
        κ = absorber_profile(g, edge_absorbers(g; w=5.0, κ=2.0)[3])           # y = 0
        @test κ[10, 1] ≈ 2 && κ[1, 33] ≈ 2exp(-32^2 / 25) && all(κ[:, 5] .== κ[1, 5])
        V = potential_profile(g, GaussianDefect2D(3.0, -4.0, 2.0, 0.7))
        @test V[33 + 3, 33 - 4] == 0.7
        @test overshoot_envelope(; factor=3, τ=10) == (A=2.0, τ=10.0)
    end

    @testset "2D TWA vacuum normalisation: ⟨|ψ|²⟩_W = 1/(2 dx dy)" begin
        p0 = Polariton(; g=0.0)
        g = Grid2D((16.0, 8.0), (16, 16))
        s = make_setup(p0, g; ωp=p0.ω0 + 0.5, pump=zeros(ComplexF64, 16, 16))
        u = twa_batch(s, zeros(ComplexF64, 16, 16), 64; protocol=TWAProtocol(; T=20.0, dt=0.1, initial=:vacuum),
            rng=Random.Xoshiro(2))
        @test size(u) == (16, 16, 64)
        nexp = (p0.γ / 2 * 0.1 / 2) / (1 - exp(-p0.γ / 2 * 0.1)) / cellvolume(g)   # discrete-time vacuum
        @test mean(abs2, u) ≈ nexp rtol = 0.03
    end

    @testset "relax (2D stationary-state driver)" begin
        p1 = Polariton(; γ=1.0)
        g = Grid2D(32.0, 32)
        s = make_setup(p1, g; ωp=p1.ω0 + 0.5, pump=VortexPump(; F0=1.5, C=1, r_p=2.0, envelope=GaussianEnvelope(8.0)))
        res = relax(s; dt=0.02, T_max=200.0, Δt_check=5.0, tol=1e-10)
        @test res.converged && res.t < 200 && res.change < 1e-10
        @test relerr(res.ψ, steady_state(s; T=res.t, dt=0.02)) < 1e-9
    end

    @testset "(e′) spatial resolution: spectral convergence of the steady state" begin
        # The pump must vanish at the box edges: a pump that is not smooth across the periodic
        # boundary (e.g. waist 8 µm in a 32 µm box) limits the convergence to first order in dx.
        # The Wigner shift g/(dx dy) depends on the grid, so it is switched off here.
        p1 = Polariton(; γ=1.0)
        Ns = _SLOW2D ? (16, 32, 64, 128) : (16, 32, 64)
        ψs = map(Ns) do N
            g = Grid2D(32.0, N)
            pp = VortexPump(; F0=1.5, C=1, r_p=2.0, envelope=GaussianEnvelope(4.0))
            s = make_setup(p1, g; ωp=p1.ω0 + 0.5, pump=pp, absorbers=edge_absorbers(g; w=3.0, κ=1.0), wigner_shift=false)
            steady_state(s; T=50.0, dt=0.01)
        end
        sub(ψ, f) = ψ[1:f:end, 1:f:end]                        # points common to the grids
        e = [relerr(sub(ψs[i], 2^(i - 1)), sub(ψs[i+1], 2^i)) for i in 1:length(Ns)-1]
        @test e[1] < 1e-2 && e[2] < 1e-5 && e[2] < e[1] / 100
        _SLOW2D && @test e[3] < 1e-7
    end
end
