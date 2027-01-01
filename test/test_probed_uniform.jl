# Uniform fluid seeded by a probe: intensity noise of the beams at (k, ω) and (−k, −ω) (src/probed_uniform.jl).
using DrivenDissipativeNoise, LinearAlgebra, Test
const DDNp = DrivenDissipativeNoise

@testset "noise of the probed uniform fluid" begin
    δ = 2π * 0.035; γ = 0.08 / 0.6582; gn = 1.1δ / 1.49; εk = 0.03; G = 1e-6
    mk(; kw...) = (q = (; δ, γ, G, εk, ω=1.0, β=0.49, kw...); p = ProbedFluid(; q...); ProbedFluid(; q..., ω=bogoliubov_frequency(p, gn)))

    @testset "drift = linearised equations" begin
        st = ProbedState(mk(; G=1e-3, lifetime=30.0, bath=PhononBath()), gn, 8.0); p = st.p; N = 2p.H + 1
        @test maximum(abs, vcat(DDNp._probed_drift(p, st.a, st.ν, st.F)...)) < 1e-10
        b = randn(ComplexF64, N); r = randn(ComplexF64, N); r = r .+ DDNp._cc(r); h = 1e-5
        f(s) = DDNp._probed_drift(p, st.a .+ s .* b, st.ν .+ s .* r, st.F); (u, v), (u2, v2) = f(h), f(-h)
        d = DDNp._probed_matrix(p, st.a, st.ν) * [b; DDNp._cc(b); r]
        @test d[1:N] ≈ (u .- u2) ./ 2h rtol = 1e-6
        @test d[N+1:2N] ≈ DDNp._cc(d[1:N]) rtol = 1e-10
        @test d[2N+1:3N] ≈ (v .- v2) ./ 2h rtol = 1e-6
    end

    @testset "commutators of the output" begin
        for n1 in (1e-3, 0.01gn / 1e-3, 0.1gn / 1e-3), bath in (nothing, PhononBath())
            @test probed_commutator_error(ProbedState(mk(; G=1e-3, lifetime=40.0, bath), gn, n1); hmax=3) < 1e-11
        end
    end

    @testset "weak probe: the pair of the linear theory" begin
        p = mk(; β=0.0, G=1e-6); gn0 = 1.1δ; p = ProbedFluid(; δ, γ, G, εk, ω=bogoliubov_frequency(p, gn0)); st = ProbedState(p, gn0, 1e-3)
        A = εk - δ + 2gn0; M = [A-im*γ/2 gn0; -gn0 -A-im*γ/2]; Gm = inv(p.ω * I - M)
        for η in (1.0, 0.3)
            r = beam_noise(st, η); s = beam_statistics(r)
            # a = iG(√κ d₁ + √(γ−κ) d₂), out = √κ a − d₁, seeded through port 2
            κ = η * γ; O1 = im * κ .* Gm - I; O2 = im * sqrt(κ * (γ - κ)) .* Gm; b = κ < γ ? O2[:, 1] : Gm[:, 1]
            V = [conj(b[1]) .* [O1[1, :]; O2[1, :]] conj(b[2]) .* [O1[2, :]; O2[2, :]]]
            T = real.(transpose(V) * conj(V)); n = abs2.(b)
            @test r.I[1] / r.I[2] ≈ n[1] / n[2] rtol = 1e-4
            @test s.excess ≈ [T[1, 1] / n[1] - 1, T[2, 2] / n[2] - 1] rtol = 1e-3
            @test s.covariance ≈ T[1, 2] / sqrt(n[1] * n[2]) rtol = 1e-3
        end
    end

    @testset "limits" begin
        st = ProbedState(mk(; G=1e-9, β=0.0), 1e-9, 10.0)                # no interaction: coherent light
        s = beam_statistics(beam_noise(st, 0.4; beams=(1, 0)))
        @test s.excess ≈ [0, 0] atol = 1e-6
        @test s.covariance ≈ 0 atol = 1e-6
        # classical noise of the lasers: static change of the stationary state
        p = mk(); st = ProbedState(p, gn, 500.0); e = 1e-4; z = p.H + 1
        for (v, dF) in ((:pump, (1 + e / 2, 1.0)), (:probe, (1.0, 1 + e / 2)))
            s2 = ProbedState(p, gn, 1.0; F0=st.F[z] * dF[1], F1=st.F[z+1] * dF[2])
            @test real(beam_transfer(st, v; f=1.0)) ≈ [log(abs2(s2.a[z+h] / st.a[z+h])) / e for h in (1, -1)] rtol = 2e-3
            l = v === :pump ? LaserNoise(pump_intensity=1e-13) : LaserNoise(probe_intensity=1e-13)
            r0, r1 = beam_noise(st, 0.3), beam_noise(st, 0.3; lasers=l); T = beam_transfer(st, v)
            @test real(r1.S - r0.S) ≈ real([T[i] * conj(T[j]) * r0.I[i] * r0.I[j] for i in 1:2, j in 1:2]) .* 0.05 rtol = 1e-8
        end
        # reservoir (large g_r/g, so that its shot noise dominates): slow shift V of the fluid, density 2γ_in N (G_r/γ_r)², seen through d ln I/dV
        γr = 1e-5                                                        # slow, so that its noise at ±ω is small
        q = (; δ, γ, G=1e-5, εk, β=0.49, gr_ratio=1000.0, lifetime=1 / γr); ω = bogoliubov_frequency(ProbedFluid(; q..., ω=1.0), gn)
        p = ProbedFluid(; q..., ω); st = ProbedState(p, gn, 200.0); T = map((1, -1)) do h
            x = [log(abs2(ProbedState(ProbedFluid(; q..., δ=δ - s, ω), gn, 1.0; F0=st.F[z], F1=st.F[z+1]).a[z+h])) for s in (1e-5, -1e-5)]
            (x[1] - x[2]) / 2e-5
        end
        S = 2 * 0.49 * γr / 1000 * sum(abs2, st.a) * (1000 * 1e-5 / γr)^2
        # the noise of the reservoir at ±ω adds a part linear in the intensity, measured with a weak probe
        added(st) = (a = beam_noise(st, 1.0; f=1e3); (a.I, real(a.S - beam_noise(st, 1.0; f=1e3, baths=(:ports,)).S)))
        (I1, d), (I0, d0) = added(st), added(ProbedState(p, gn, 1e-4)); c = sqrt.(I1 ./ I0)
        @test d .- d0 .* (c * c') ≈ [T[i] * T[j] * I1[i] * I1[j] * S for i in 1:2, j in 1:2] rtol = 0.03
    end

    @testset "losses after the cavity" begin
        st = ProbedState(mk(), gn, 500.0); a, b = beam_noise(st, 0.4), beam_noise(st, (0.4, 0.1))
        @test b.S[2, 2] / b.I[2] - 1 ≈ (a.S[2, 2] / a.I[2] - 1) / 4 rtol = 1e-9
        @test a.S[1, 1] ≈ b.S[1, 1]
    end
end
