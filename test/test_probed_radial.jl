# Finite spot seeded by an oblique probe: noise of the conjugate beams behind pinholes (src/probed_radial.jl).
using DrivenDissipativeNoise, LinearAlgebra, Test
const DDNs = DrivenDissipativeNoise

@testset "noise of the probed finite spot" begin
    ħ = 0.6582; δ = 2π * 0.035; γ = 0.075 / ħ; β = 1.0; k = 0.25
    pol = Polariton(; ħ, m=1.35e-34 / 1.0546e-34 * ħ, γ, g=0.005 / ħ, ω0=0.0); εk = kinetic(pol, k)
    function setup(; x=1.2, R0=25.0, R=55.0, dr=0.5, F=1.0, p=8)
        gn = x * δ / (1 + β); F0 = sqrt(gn / pol.g * (((1 + β) * gn - δ)^2 + γ^2 / 4))
        radial_setup(pol, RadialGrid(R; dr); C=0, δ0=δ, β, F=r -> F * F0 * exp(-(r / R0)^p), absorber=RadialAbsorber(0.5, R - 15)), gn
    end
    rs, gn = setup(); ψ0 = radial_steady_state(rs)
    ω = bogoliubov_frequency(ProbedFluid(; δ, γ, G=1e-6, εk, ω=1.0, β), gn)
    beam(x0=0.0; w=18.0) = (r, θ) -> (x = r * cos(θ) - x0; y = r * sin(θ); exp(-(x^2 + y^2) / w^2) * cis(k * x))
    kw = (; lifetime=40.0, gr_ratio=2.0, nθ=64); d = PinholePair(k, 0.12); di = PinholePair(k, 0.12; iris=22.0)

    @testset "detection" begin
        s = ProbedSpot(rs, ψ0, ω, beam(); kw...); g = rs.grid
        E = DDNs._pinhole_matrix(PinholePair(k, 0.3; nq=20), g, 96, 1)          # a Gaussian beam inside a wide pinhole: all of it passes
        A = [beam()(r, θ) for r in g.r, θ in DDNs._angles(96)]
        @test sum(abs2, E * vec(A)) ≈ π * 18.0^2 / 2 rtol = 5e-3
        A2 = DDNs._pinhole_matrix(d, g, 64, 1); r = spot_noise(s, d; flux=1.0); κ0 = DDNs._γrad(s)
        Am = DDNs._pinhole_matrix(d, g, 64, -1)
        @test r.I[2] / r.I[1] ≈ sum(abs2, Am * vec(conj.(s.f[2]))) / sum(abs2, A2 * vec(s.f[1])) rtol = 1e-10
    end

    @testset "no interaction: shot noise" begin
        p0 = Polariton(; ħ, m=pol.m, γ, g=1e-14, ω0=0.0)
        r0 = radial_setup(p0, rs.grid; C=0, δ0=δ, F=rs.F, absorber=RadialAbsorber(0.5, 40.0)); s = ProbedSpot(r0, radial_steady_state(r0), ω, beam(); kw...)
        r = spot_noise(s, di; flux=3.0, leak=true)
        @test r.pairs[1, 1] ≈ 3.0 rtol = 1e-8
        @test r.slow ≈ Diagonal(r.leak) rtol = 1e-6                    # coherent light of the pump
    end

    @testset "slow modulation = static change of the response" begin
        s = ProbedSpot(rs, ψ0, ω, beam(); kw...); e = 1e-4
        for leak in (false, true)
            r = spot_noise(s, di; flux=1.0, f=1.0, leak); E1, E2 = DDNs._pinhole_matrix(di, rs.grid, 64, 1), DDNs._pinhole_matrix(di, rs.grid, 64, -1)
            J(F) = (q = setup(; F)[1]; ψ = radial_steady_state(q; guess=ψ0); t = ProbedSpot(q, ψ, ω, beam(); kw...); a = 1 / sum(abs2, E1 * vec(s.f[1]));
                [a * sum(abs2, E1 * vec(t.f[1])), a * sum(abs2, E2 * vec(conj.(t.f[2])))] .+ (leak ? DDNs._γrad(s) .* [sum(abs2, E * repeat(ψ, 64)) for E in (E1, E2)] : 0))
            @test r.T_pump .* r.I ≈ (J(1 + e / 2) .- J(1 - e / 2)) ./ 2e rtol = 1e-3
        end
        # channels ℓ = ±1: moving the pump along x amounts to moving the probe the other way (pinholes are not sensitive to it)
        N = rs.grid.N; F = real.(rs.F); dF = [(F[min(i + 1, N)] - (i > 1 ? F[i-1] : F[1])) / (2rs.grid.dr) for i in 1:N]
        Jx(x0) = (t = ProbedSpot(rs, ψ0, ω, beam(x0; w=30.0); kw..., nθ=96); [sum(abs2, DDNs._pinhole_matrix(d, rs.grid, 96, 1) * vec(t.f[1])), sum(abs2, DDNs._pinhole_matrix(d, rs.grid, 96, -1) * vec(conj.(t.f[2])))])
        a = 4.0; off(x) = beam(a + x; w=30.0)                           # off-centre probe, so that the intensity depends on the position
        t = ProbedSpot(rs, ψ0, ω, off(0.0); kw..., nθ=96); Y = spot_noise(t, d; flux=1.0, f=1.0).forms
        src = -(-im) .* [dF ./ 2; -dF ./ 2; zeros(N)]                    # −∂ₓF = −F′(e^{iθ} + e^{−iθ})/2, in the equations of δψ and δψ*
        δI = sum(real.(vec(Y[ℓ]' * src)) for ℓ in (1, -1))
        h = 0.02; num = (Jx(a - h) .- Jx(a + h)) ./ (2h * Jx(a)[1])
        @test δI ≈ num rtol = 0.02
    end

    @testset "large spot = uniform fluid" begin
        G(A) = pol.g / A
        big, _ = setup(; R0=70.0, R=100.0, p=30, dr=0.5); ψb = radial_steady_state(big); wp = 24.0
        s = ProbedSpot(big, ψb, ω, (r, θ) -> exp(-r^2 / wp^2) * cis(k * r * cos(θ)); lifetime=436.0, gr_ratio=2.0, nθ=96)
        r = spot_noise(s, PinholePair(k, 0.16); flux=20.0)
        A = π * wp^2                                                     # (∫|B|²)²/∫|B|⁴ of a Gaussian beam
        u = ProbedFluid(; δ, γ, G=G(A), εk, ω, β, gr_ratio=2.0); st = ProbedState(u, gn, 1e-3); b = beam_statistics(beam_noise(st, 1.0))
        a = beam_statistics((; r.I, S=r.pairs))
        @test a.excess ≈ b.excess rtol = 0.05
        @test a.covariance ≈ b.covariance rtol = 0.05
        @test r.I[1] / r.I[2] ≈ /(beam_noise(st, 1.0).I...) rtol = 0.05
    end
end
