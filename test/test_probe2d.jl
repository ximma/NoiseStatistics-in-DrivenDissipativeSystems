# 2D ring probes, online demodulation and polar projection
# (src/probe2d.jl), checked against the radial solver (src/radial.jl). Runs on its own
# (`julia --project test/test_probe2d.jl`) or from runtests.jl.
using DrivenDissipativeNoise, Test, Statistics, LinearAlgebra, FFTW

@testset "2D probes" begin
    @testset "profiles and ring probes" begin
        rg = RadialGrid(40.0; dr=0.2)
        f = AnnulusProfile(; A=0.3, r_pr=20.0, d_pr=20.0, k=-0.1)
        @test f.(rg.r) == radial_box_probe(rg; A=0.3, r_pr=20.0, d_pr=20.0, k=-0.1)
        fs = AnnulusProfile(; A=1.0, r_pr=10.0, d_pr=4.0, edge=0.5)
        @test fs(10.0) ≈ DrivenDissipativeNoise.erf_(2 / (sqrt(2) * 0.5)) && abs(fs(8.0) - 0.5) < 1e-3
        @test GaussianRingProfile(; A=2.0, r0=5.0, σ=1.0)(6.0) ≈ 2exp(-1) && DiskProfile(; A=1.0, R=3.0, edge=0.2)(3.0) ≈ 0.5
        g = Grid2D(32.0, 64)
        pr = ring_probe(g, GaussianRingProfile(; A=1.0, r0=8.0, σ=2.0, k=0.3), 3, 0.1)
        @test pr isa ArrayProbe && pr.ω == 0.1 && size(pr.F) == (64, 64)
        P = PolarProjector(g, 6.0:1.0:10.0; upsample=4)
        ls, md = azimuthal_modes(P, pr.F)
        i3 = findfirst(==(3), ls)
        @test md[:, i3] ≈ GaussianRingProfile(; A=1.0, r0=8.0, σ=2.0, k=0.3).(P.rs) rtol = 2e-3
        @test maximum(abs, md[:, setdiff(eachindex(ls), i3)]) < 2e-3
    end

    @testset "tone separation on a linear cavity (g = 0)" begin
        # plane-wave probe on the empty, uniformly damped cavity: δψ = F e^{−iωt}/(ω − ε_k + δ0 + iγ/2),
        # nothing at −ω or 0; the splitting is exact for the free propagation and the window short
        p0 = Polariton(; g=0.0, γ=0.2)
        g = Grid2D((16.0, 8.0), (16, 8))
        s = make_setup(p0, g; ωp=p0.ω0 + 0.1, pump=zeros(ComplexF64, 16, 8), wigner_shift=false)
        k = (2π / 16, 0.0)
        ωs = [0.05, -0.12]
        probes = [ArrayProbe(plane_wave(g, 1e-3, k), ω) for ω in ωs]
        for window in (:hann, :rect)
            tones = probe_tones(s, zeros(ComplexF64, 16, 8), probes;
                protocol=Probe2DProtocol(; t_on=5.0, t_relax=300.0, nsamples=97, Δt=0.7, dt=0.005, window))
            for b in 1:2
                χ = 1 / (ωs[b] - kinetic(p0, k[1]) + 0.1 + im * p0.γ / 2)
                @test tones.plus[:, :, b] ≈ χ .* probes[b].F rtol = 2e-4
                @test maximum(abs, tones.minus[:, :, b]) < 1e-8 * abs(χ) * 1e-3
                @test maximum(abs, tones.static[:, :, b]) < 1e-8 * abs(χ) * 1e-3
            end
        end
    end

    # C = 2 vortex with radial inflow, frozen reservoir β = 0.5, radial absorber η(r) shared by both
    # solvers, strong enough (e⁻⁸ in amplitude at the box edge) that the 2D corners and the radial
    # wall are not seen. Measured at N = 64 (dx = 0.5 µm), dt = 0.02 against the radial solve at
    # δr = 0.05 µm (itself converged to 7e-5): Δn 7e-4, u 1e-3, v 1.4–2.4e-3 (first order in dt:
    # halving dt removes ≈ 0.5e-3); the residual at dt → 0 is spatial (∝ dx², mostly
    # the bilinear polar projection).
    @testset "C = 2 vortex: 2D ring probe = radial driven response" begin
        pol = Polariton(; ħ=0.6582, m=0.6582^2 / (2 * 0.52), γ=0.4, g=0.01, ω0=0.0)
        C, δ0, F0, rgw, r1, w, rp, p, β = 2, 0.3, 1.2, 8.0, 10.0, 1.0, 1.0, -0.3, 0.5
        ab = RadialAbsorber(5.0, 11.0)
        env(r) = exp(-r^2 / rgw^2) * TopHatEnvelope(r1; edge=w)(r)
        rgd = RadialGrid(16.0; dr=0.05)
        rs = radial_setup(pol, rgd; C, δ0, F=r -> F0 * tanh(r / rp)^C * env(r) * cis(p * r), β, absorber=ab)
        ψr = radial_steady_state(rs)
        g = Grid2D(32.0, 64)
        s = make_setup(pol, g; ωp=δ0, pump=VortexPump(; F0, C, r_p=rp, envelope=env, p), wigner_shift=false)
        s = remake(s; κ=s.κ .+ absorber_profile(g, ab, rgd.R))
        dt = 0.02
        bg = reservoir_relax(s; β, u0=radial_to_cartesian(g, rgd.r, ψr, C), dt, Δt_check=5.0, t_chunk=20.0, tol=1e-11)
        @test bg.change < 1e-11 && bg.dV < 1e-11
        @test bg.s.Vres ≈ β * pol.g .* abs2.(bg.ψ) rtol = 1e-10
        P = PolarProjector(g, rgd; rmax=11.0, upsample=4)
        J = 1:length(P.rs)
        prf = ring_profiles(bg.s, bg.ψ, P; C)
        prr = radial_profiles(rs, ψr)
        K = P.rs .> 1
        @test maximum(abs, prf.n .- prr.n[J]) / maximum(prr.n) < 1.5e-3
        @test maximum(abs, (prf.vr .- prr.vr[J])[K]) < 4e-3 && maximum(abs, (prf.vθ .- prr.vθ[J])[K]) < 5e-2
        @test maximum(prf.nonuniform[K]) < 2.5e-2
        f = AnnulusProfile(; A=1e-3, r_pr=6.0, d_pr=4.0, edge=0.5, k=-0.1)
        ms, ωs = [2, -2], [0.2, 0.35]
        probes = [ring_probe(g, f, C + m, ω) for (m, ω) in zip(ms, ωs)]
        tones = probe_tones(bg.s, bg.ψ, probes; protocol=Probe2DProtocol(; t_on=10.0, t_relax=50.0, nsamples=200, Δt=0.5, dt))
        resp = ring_response(P, tones, C, ms)
        for b in 1:2
            y = radial_response(radial_bogoliubov(rs, ψr, ms[b]), f.(rgd.r), ωs[b])
            @test maximum(abs, resp[b].u .- y.u[J]) / maximum(abs, y.u[J]) < 2.5e-3
            @test maximum(abs, resp[b].v .- y.v[J]) / maximum(abs, y.v[J]) < 4e-3
            @test maximum(abs, tones.static[:, :, b]) < 1e-2 * maximum(abs, tones.plus[:, :, b])
        end
    end

end
